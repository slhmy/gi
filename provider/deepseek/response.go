package deepseek

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"slices"
	"strings"

	"charm.land/fantasy"
	"charm.land/fantasy/providers/openai"
	sdk "github.com/charmbracelet/openai-go"
	"github.com/slhmy/gi"
)

type toolInput struct {
	index    int
	raw      strings.Builder
	complete bool
}

type response struct {
	message                    gi.Message
	update                     func(gi.Update)
	text, thinking             int
	textBuffer, thinkingBuffer strings.Builder
	tools                      map[string]*toolInput
	toolPositions              map[string]int64
	waiting                    map[int64][]fantasy.StreamPart
	nextTool                   int64
}

// Retain the wire finish reason (the SDK can infer one after a disconnect)
// and the original DeepSeek usage, including cache hits and misses.
func (s *response) observeChunk(c sdk.ChatCompletionChunk, state map[string]any, m fantasy.ProviderMetadata) (fantasy.Usage, fantasy.ProviderMetadata) {
	if c.ID != "" {
		s.message.ResponseID = c.ID
	}
	if c.Model != "" {
		s.message.ResponseModel = c.Model
	}
	if raw := c.Usage.RawJSON(); raw != "" && raw != "null" {
		s.message.Usage = json.RawMessage(raw)
	}
	for _, choice := range c.Choices {
		for _, delta := range choice.Delta.ToolCalls {
			if delta.ID != "" {
				s.toolPositions[delta.ID] = delta.Index
			}
		}
		if choice.FinishReason != "" {
			s.message.RawStopReason = choice.FinishReason
		}
	}
	return openai.DefaultStreamUsageFunc(c, state, m)
}

func (s *response) emit(kind string, i int, delta string) {
	if s.update != nil {
		m := s.message
		m.Content = slices.Clone(m.Content)
		s.update(gi.Update{Type: kind, ContentIndex: i, Delta: delta, Partial: m})
	}
}

func (s *response) appendBlock(b gi.Block) int {
	i := len(s.message.Content)
	s.message.Content = append(s.message.Content, b)
	return i
}

func (s *response) consume(ctx context.Context, stream fantasy.StreamResponse) error {
	s.emit("start", 0, "")
	defer func() {
		for _, t := range s.tools {
			if !t.complete {
				setArguments(&s.message.Content[t.index], t.raw.String())
				s.message.Content[t.index].ArgumentsError = "incomplete tool call"
			}
		}
	}()
	for p := range stream {
		if err := ctx.Err(); err != nil {
			return err
		}
		switch p.Type {
		case fantasy.StreamPartTypeTextStart:
			s.text = s.appendBlock(gi.Text(""))
			s.textBuffer.Reset()
			s.emit("text_start", s.text, "")
		case fantasy.StreamPartTypeTextDelta:
			s.textBuffer.WriteString(p.Delta)
			s.message.Content[s.text].Text = s.textBuffer.String()
			s.emit("text_delta", s.text, p.Delta)
		case fantasy.StreamPartTypeTextEnd:
			s.emit("text_end", s.text, "")
		case fantasy.StreamPartTypeReasoningStart:
			s.thinking = s.appendBlock(gi.Block{Type: "thinking"})
			s.thinkingBuffer.Reset()
			s.emit("thinking_start", s.thinking, "")
		case fantasy.StreamPartTypeReasoningDelta:
			s.thinkingBuffer.WriteString(p.Delta)
			s.message.Content[s.thinking].Thinking = s.thinkingBuffer.String()
			s.emit("thinking_delta", s.thinking, p.Delta)
		case fantasy.StreamPartTypeReasoningEnd:
			s.emit("thinking_end", s.thinking, "")
		case fantasy.StreamPartTypeToolInputStart, fantasy.StreamPartTypeToolInputDelta:
			if err := s.toolPart(p); err != nil {
				return err
			}
		case fantasy.StreamPartTypeToolCall:
			if s.message.RawStopReason != "tool_calls" {
				continue
			}
			t := s.tools[p.ID]
			if t == nil {
				return fmt.Errorf("deepseek: missing preceding tool call for %q", p.ID)
			}
			setArguments(&s.message.Content[t.index], t.raw.String())
			t.complete = true
			s.emit("toolcall_end", t.index, "")
		case fantasy.StreamPartTypeError:
			return fmt.Errorf("deepseek: %w", p.Error)
		case fantasy.StreamPartTypeFinish:
			return s.finish()
		}
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return io.ErrUnexpectedEOF
}

// Parallel calls can arrive in a different order from their wire indices.
// Hold later calls until earlier ones have started so the content index in
// every update also identifies that block in the committed transcript.
func (s *response) toolPart(p fantasy.StreamPart) error {
	position, ok := s.toolPositions[p.ID]
	if !ok || position < 0 {
		return fmt.Errorf("deepseek: missing wire ID or index for tool call %q", p.ID)
	}
	if position > s.nextTool {
		s.waiting[position] = append(s.waiting[position], p)
		return nil
	}
	if err := s.applyToolPart(p); err != nil {
		return err
	}
	if position == s.nextTool {
		s.nextTool++
		for len(s.waiting[s.nextTool]) > 0 {
			for _, part := range s.waiting[s.nextTool] {
				if err := s.applyToolPart(part); err != nil {
					return err
				}
			}
			delete(s.waiting, s.nextTool)
			s.nextTool++
		}
	}
	return nil
}

func (s *response) applyToolPart(p fantasy.StreamPart) error {
	t := s.tools[p.ID]
	if p.Type == fantasy.StreamPartTypeToolInputStart {
		if t != nil || p.ToolCallName == "" {
			return fmt.Errorf("deepseek: invalid tool call ID or name in %q", p.ID)
		}
		i := s.appendBlock(gi.Block{Type: "toolCall", ID: p.ID, Name: p.ToolCallName})
		s.tools[p.ID] = &toolInput{index: i}
		s.emit("toolcall_start", i, "")
		return nil
	}
	if t == nil {
		return fmt.Errorf("deepseek: delta for unopened tool call %q", p.ID)
	}
	t.raw.WriteString(p.Delta)
	s.emit("toolcall_delta", t.index, p.Delta)
	return nil
}

func (s *response) finish() error {
	if len(s.waiting) > 0 {
		return fmt.Errorf("deepseek: missing tool call at index %d", s.nextTool)
	}
	switch s.message.RawStopReason {
	case "":
		return fmt.Errorf("deepseek: stream closed before finish_reason: %w", io.ErrUnexpectedEOF)
	case "stop":
		if len(s.tools) != 0 {
			return fmt.Errorf("deepseek: received tool calls with finish_reason stop")
		}
		s.message.StopReason = gi.Stop
	case "length":
		s.message.StopReason = gi.Length
	case "tool_calls":
		if len(s.tools) == 0 {
			return fmt.Errorf("deepseek: finish_reason tool_calls without a tool call")
		}
		for id, t := range s.tools {
			if !t.complete {
				return fmt.Errorf("deepseek: incomplete tool call %q", id)
			}
		}
		s.message.StopReason = gi.ToolUse
	default:
		return fmt.Errorf("deepseek: completion ended with finish_reason %q", s.message.RawStopReason)
	}
	return nil
}

func setArguments(b *gi.Block, raw string) {
	if json.Valid([]byte(raw)) {
		b.Arguments = json.RawMessage(raw)
		return
	}
	// Keep malformed input replayable in the transcript. Gi returns the
	// argument error to the model without executing the tool.
	b.Arguments, _ = json.Marshal(raw)
	b.ArgumentsError = "tool arguments are not valid JSON"
}
