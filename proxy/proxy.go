// Package proxy adapts Pi's POST /api/stream SSE protocol to gi.StreamFunc.
package proxy

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"slices"
	"strings"
	"time"

	"github.com/slhmy/gi"
)

// Client can be shared by concurrent sessions. Endpoint is the full URL,
// including /api/stream. Token, if set, supplies the proxy's bearer token.
type Client struct {
	Endpoint string
	HTTP     *http.Client
	Token    func(context.Context) (string, error)
}

func (c Client) Stream(ctx context.Context, r gi.Request, update func(gi.Update)) (gi.Message, error) {
	var partial gi.Message
	model := r.Model.Definition
	if len(model) == 0 {
		model, _ = json.Marshal(map[string]string{"id": r.Model.ID, "provider": r.Model.Provider, "api": r.Model.API})
	}
	// Only Pi's serializable stream options cross this boundary. The request's
	// provider API key and the proxy credential belong to different transports.
	var supplied map[string]json.RawMessage
	if len(r.Options) > 0 {
		if err := json.Unmarshal(r.Options, &supplied); err != nil {
			return partial, err
		}
	}
	options := map[string]any{}
	for _, key := range strings.Fields("temperature samplingParams maxTokens reasoning cacheRetention sessionId disableContinuation headers metadata transport thinkingBudgets maxRetryDelayMs") {
		if value, ok := supplied[key]; ok {
			options[key] = value
		}
	}
	if r.SessionID != "" {
		options["sessionId"] = r.SessionID
	}
	if r.ThinkingLevel != "" {
		if r.ThinkingLevel == "off" {
			delete(options, "reasoning")
		} else {
			options["reasoning"] = r.ThinkingLevel
		}
	}
	payload, err := json.Marshal(map[string]any{"model": model, "context": map[string]any{"messages": r.Messages}, "options": options})
	if err != nil {
		return partial, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.Endpoint, bytes.NewReader(payload))
	if err != nil {
		return partial, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	if c.Token != nil {
		token, err := c.Token(ctx)
		if err != nil {
			return partial, err
		}
		if token != "" {
			req.Header.Set("Authorization", "Bearer "+token)
		}
	}
	client := c.HTTP
	if client == nil {
		client = http.DefaultClient
	}
	res, err := client.Do(req)
	if err != nil {
		return partial, err
	}
	defer res.Body.Close()
	if res.StatusCode < 200 || res.StatusCode >= 300 {
		var reply struct{ Error string }
		_ = json.NewDecoder(io.LimitReader(res.Body, 64<<10)).Decode(&reply)
		return partial, fmt.Errorf("proxy returned %s: %s", res.Status, reply.Error)
	}
	state := decoder{
		msg: gi.Message{
			Role: gi.Assistant, Timestamp: time.Now().UnixMilli(), Content: []gi.Block{},
			Model: r.Model.ID, Provider: r.Model.Provider, API: r.Model.API,
		},
		buffers: map[int]*strings.Builder{},
	}
	err = readEvents(res.Body, func(data []byte) (bool, error) { return state.event(data, update) })
	return state.msg, err
}

const maxFrame = 16 << 20

// Read SSE records, including CRLF, comments, split data lines, and a final
// unterminated record. An EOF without a terminal event is a failed model turn.
func readEvents(r io.Reader, consume func([]byte) (bool, error)) error {
	s := bufio.NewScanner(r)
	s.Buffer(make([]byte, 4096), maxFrame)
	var frame bytes.Buffer
	flush := func() (bool, error) {
		if frame.Len() == 0 {
			return false, nil
		}
		done, err := consume(bytes.TrimSpace(frame.Bytes()))
		frame.Reset()
		return done, err
	}
	for s.Scan() {
		line := s.Text()
		if line == "" {
			if done, err := flush(); done || err != nil {
				return err
			}
			continue
		}
		data, ok := strings.CutPrefix(line, "data:")
		if !ok {
			continue
		}
		data = strings.TrimPrefix(data, " ")
		if frame.Len()+len(data)+1 > maxFrame {
			return errors.New("proxy SSE event exceeds 16 MiB")
		}
		frame.WriteString(data)
		frame.WriteByte('\n')
	}
	if err := s.Err(); err != nil {
		return err
	}
	if done, err := flush(); done || err != nil {
		return err
	}
	return errors.New("proxy stream closed before its terminal event")
}

type decoder struct {
	msg     gi.Message
	buffers map[int]*strings.Builder
}
type wireEvent struct {
	Type          string          `json:"type"`
	ContentIndex  int             `json:"contentIndex"`
	Delta         string          `json:"delta"`
	ID            string          `json:"id"`
	ToolName      string          `json:"toolName"`
	Signature     string          `json:"contentSignature"`
	ToolCall      gi.Block        `json:"toolCall"`
	Reason        string          `json:"reason"`
	Usage         json.RawMessage `json:"usage"`
	ThinkingLevel string          `json:"providerThinkingLevel"`
	ErrorMessage  string          `json:"errorMessage"`
}

func (d *decoder) event(data []byte, update func(gi.Update)) (bool, error) {
	var e wireEvent
	if err := json.Unmarshal(data, &e); err != nil {
		return false, fmt.Errorf("invalid proxy event: %w", err)
	}
	switch e.Type {
	case "done", "error":
		switch e.Reason {
		case gi.Stop, gi.Length, gi.ToolUse:
			if e.Type != "done" {
				return false, errors.New("error event has a success reason")
			}
		case gi.Aborted, gi.Failed:
			if e.Type != "error" {
				return false, errors.New("done event has an error reason")
			}
		default:
			return false, fmt.Errorf("unexpected terminal reason %q", e.Reason)
		}
		if e.Type == "done" && e.Reason != gi.Length && len(d.buffers) > 0 {
			return false, errors.New("proxy completed with unfinished content blocks")
		}
		d.msg.StopReason = e.Reason
		d.msg.ErrorMessage = e.ErrorMessage
		d.msg.Usage = e.Usage
		d.msg.ProviderThinkingLevel = e.ThinkingLevel
		return true, nil
	case "start":
		d.msg.StopReason = "pending"
	default:
		if err := d.block(e); err != nil {
			return false, err
		}
	}
	if update != nil {
		snapshot := d.msg
		snapshot.Content = slices.Clone(snapshot.Content)
		update(gi.Update{Type: e.Type, ContentIndex: e.ContentIndex, Delta: e.Delta, Partial: snapshot})
	}
	return false, nil
}

func (d *decoder) block(e wireEvent) error {
	kind, phase, ok := strings.Cut(e.Type, "_")
	if !ok {
		return fmt.Errorf("unexpected proxy event %q", e.Type)
	}
	switch kind {
	case "toolcall":
		kind = "toolCall"
	case "text", "thinking":
	default:
		return fmt.Errorf("unknown proxy content type %q", kind)
	}
	i := e.ContentIndex
	if phase == "start" {
		if i != len(d.msg.Content) {
			return fmt.Errorf("unexpected start index %d", i)
		}
		d.msg.Content = append(d.msg.Content, gi.Block{Type: kind, ID: e.ID, Name: e.ToolName})
		d.buffers[i] = &strings.Builder{}
		if kind == "toolCall" {

			d.msg.Content[i].Arguments = json.RawMessage("{}")
		}
		return nil
	}
	if i < 0 || i >= len(d.msg.Content) || d.buffers[i] == nil || d.msg.Content[i].Type != kind {
		return fmt.Errorf("%s has no matching open block at %d", e.Type, i)
	}
	b := &d.msg.Content[i]
	switch phase {
	case "delta":
		buf := d.buffers[i]
		buf.WriteString(e.Delta)
		switch kind {
		case "text":
			b.Text = buf.String()
		case "thinking":
			b.Thinking = buf.String()
		case "toolCall":

			// Keep unfinished JSON in the delta. Publish complete arguments as
			// soon as they form a valid object; toolcall_end is authoritative.
			if strings.HasSuffix(strings.TrimSpace(e.Delta), "}") {
				raw := json.RawMessage(buf.String())
				if json.Valid(raw) {
					b.Arguments = raw
				}
			}
		}
	case "end":
		delete(d.buffers, i)
		switch kind {
		case "text":
			b.TextSignature = e.Signature
		case "thinking":
			b.ThinkingSignature = e.Signature
		case "toolCall":
			if e.ToolCall.Type != "toolCall" || e.ToolCall.ID == "" || e.ToolCall.Name == "" {
				return errors.New("incomplete final tool call")
			}
			*b = e.ToolCall

		}
	default:
		return fmt.Errorf("unknown proxy event %q", e.Type)
	}
	return nil
}
