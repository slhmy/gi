package deepseek

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"

	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/packages/ssestream"
	"github.com/slhmy/gi"
)

type toolInput struct {
	id, name string
	block    int // -1 until all preceding wire indices have a block
	raw      strings.Builder
	pending  []string
}

type response struct {
	message gi.Message
	update  func(gi.Update)
	active  string // text or thinking
	buffer  strings.Builder
	tools   map[int64]*toolInput
	toolIDs map[string]bool
	opened  int64
}

func (s *response) emit(kind string, i int, delta string) {
	if s.update != nil {
		m := s.message
		m.Content = slices.Clone(m.Content)
		s.update(gi.Update{Type: kind, ContentIndex: i, Delta: delta, Partial: m})
	}
}

func (s *response) consume(ctx context.Context, stream *ssestream.Stream[openai.ChatCompletionChunk]) error {
	s.emit("start", 0, "")
	defer func() {
		if s.message.StopReason != gi.ToolUse {
			for i := range s.opened {
				t := s.tools[i]
				b := &s.message.Content[t.block]
				setArguments(b, t.raw.String())
				b.ArgumentsError = "incomplete tool call"
			}
		}
	}()
	for stream.Next() {
		if err := ctx.Err(); err != nil {
			return err
		}
		c := stream.Current()
		if c.ID != "" {
			s.message.ResponseID = c.ID
		}
		if c.Model != "" {
			s.message.ResponseModel = c.Model
		}
		if c.JSON.Usage.Valid() {
			s.message.Usage = json.RawMessage(c.Usage.RawJSON())
		}
		for _, choice := range c.Choices {
			if choice.Index != 0 {
				return fmt.Errorf("deepseek: unexpected choice index %d", choice.Index)
			}
			if s.message.RawStopReason != "" {
				return errors.New("deepseek: received another choice after finish_reason")
			}
			if err := s.applyDelta(choice.Delta); err != nil {
				return err
			}
			if choice.FinishReason != "" {
				s.message.RawStopReason = choice.FinishReason
				s.endText()
			}
		}
	}
	if err := stream.Err(); err != nil {
		return streamError(err)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	return s.finish()
}

func (s *response) applyDelta(d openai.ChatCompletionChunkChoiceDelta) error {
	// Extension fields have raw JSON but no SDK type to validate against.
	if raw := d.JSON.ExtraFields["reasoning_content"].Raw(); raw != "" && raw != "null" {
		var thinking string
		if err := json.Unmarshal([]byte(raw), &thinking); err != nil {
			return fmt.Errorf("deepseek: invalid reasoning_content: %w", err)
		}
		// An explicitly empty initial reasoning block must replay as "".
		if thinking != "" || (len(s.message.Content) == 0 && d.Content == "" && len(d.ToolCalls) == 0) {
			s.addText("thinking", thinking)
		}
	}
	if d.Content != "" {
		s.addText("text", d.Content)
	}
	if len(d.ToolCalls) != 0 {
		s.endText()
	}
	for _, delta := range d.ToolCalls {
		if err := s.addTool(delta); err != nil {
			return err
		}
	}
	return nil
}

func (s *response) addText(kind, delta string) {
	if s.active != kind {
		s.endText()
		s.active = kind
		s.buffer.Reset()
		s.message.Content = append(s.message.Content, gi.Block{Type: kind})
		s.emit(kind+"_start", len(s.message.Content)-1, "")
	}
	if delta == "" {
		return
	}
	i := len(s.message.Content) - 1
	s.buffer.WriteString(delta)
	if kind == "thinking" {
		s.message.Content[i].Thinking = s.buffer.String()
	} else {
		s.message.Content[i].Text = s.buffer.String()
	}
	s.emit(kind+"_delta", i, delta)
}

func (s *response) endText() {
	if s.active != "" {
		s.emit(s.active+"_end", len(s.message.Content)-1, "")
		s.active = ""
	}
}

func (s *response) addTool(d openai.ChatCompletionChunkChoiceDeltaToolCall) error {
	if !d.JSON.Index.Valid() || d.Index < 0 || (d.Type != "" && d.Type != "function") {
		return errors.New("deepseek: expected an indexed function call")
	}
	t := s.tools[d.Index]
	if t == nil {
		t = &toolInput{block: -1}
		s.tools[d.Index] = t
	}
	if d.ID != "" && d.ID != t.id {
		if t.id != "" {
			return fmt.Errorf("deepseek: conflicting tool IDs at index %d", d.Index)
		}
		if s.toolIDs[d.ID] {
			return fmt.Errorf("deepseek: duplicate tool call ID %q", d.ID)
		}
		s.toolIDs[d.ID] = true
		t.id = d.ID
	}
	if d.Function.Name != "" {
		t.name += d.Function.Name
		if t.block >= 0 {
			s.message.Content[t.block].Name = t.name
		}
	}
	s.openReadyTools()
	if fragment := d.Function.Arguments; fragment != "" {
		t.raw.WriteString(fragment)
		if t.block < 0 {
			t.pending = append(t.pending, fragment)
		} else {
			s.emit("toolcall_delta", t.block, fragment)
		}
	}
	return nil
}

// Delay out-of-order starts so ContentIndex identifies the same tool in
// live updates and in the committed transcript.
func (s *response) openReadyTools() {
	for {
		t := s.tools[s.opened]
		if t == nil || t.id == "" || t.name == "" {
			return
		}
		t.block = len(s.message.Content)
		s.message.Content = append(s.message.Content, gi.Block{Type: "toolCall", ID: t.id, Name: t.name})
		s.opened++
		s.emit("toolcall_start", t.block, "")
		for _, fragment := range t.pending {
			s.emit("toolcall_delta", t.block, fragment)
		}
		t.pending = nil
	}
}

func (s *response) finish() error {
	if s.message.RawStopReason == "" {
		return fmt.Errorf("deepseek: stream closed before finish_reason: %w", io.ErrUnexpectedEOF)
	}
	if s.opened != int64(len(s.tools)) {
		return fmt.Errorf("deepseek: missing tool index, ID or name at index %d", s.opened)
	}
	switch s.message.RawStopReason {
	case "stop":
		if len(s.tools) != 0 {
			return errors.New("deepseek: received tool calls with finish_reason stop")
		}
		s.message.StopReason = gi.Stop
	case "length":
		s.message.StopReason = gi.Length
	case "tool_calls":
		if s.opened == 0 {
			return errors.New("deepseek: finish_reason tool_calls without a tool call")
		}
		for i := range s.opened {
			t := s.tools[i]
			setArguments(&s.message.Content[t.block], t.raw.String())
			s.emit("toolcall_end", t.block, "")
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
