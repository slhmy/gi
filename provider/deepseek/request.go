package deepseek

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"charm.land/fantasy"
	"charm.land/fantasy/providers/openaicompat"
	"github.com/slhmy/gi"
)

func prepare(r gi.Request) (fantasy.Call, error) {
	var call fantasy.Call
	if len(r.Options) > 0 {
		var options struct {
			MaxTokens *int64 `json:"max_tokens"`
		}
		dec := json.NewDecoder(bytes.NewReader(r.Options))
		dec.DisallowUnknownFields()
		if !json.Valid(r.Options) {
			return call, errors.New("deepseek: options must be valid JSON")
		}
		if err := dec.Decode(&options); err != nil {
			return call, fmt.Errorf("deepseek: invalid options: %w", err)
		}
		if options.MaxTokens != nil && *options.MaxTokens < 1 {
			return call, errors.New("deepseek: max_tokens must be positive")
		}
		call.MaxOutputTokens = options.MaxTokens
	}
	extra := map[string]any{}
	switch r.ThinkingLevel {
	case "":
	case "off":
		extra["thinking"] = map[string]string{"type": "disabled"}
	case "minimal", "low", "medium", "high", "xhigh", "max", "ultra":
		extra["thinking"] = map[string]string{"type": "enabled"}
		extra["reasoning_effort"] = effectiveEffort(r.ThinkingLevel)
	default:
		return call, fmt.Errorf("deepseek: unsupported thinking level %q", r.ThinkingLevel)
	}
	call.ProviderOptions = openaicompat.NewProviderOptions(&openaicompat.ProviderOptions{ExtraBody: extra})

	// PrepareRequest can replace the executable tool set for just this turn.
	for _, spec := range r.Tools.Specs() {
		var schema map[string]any
		d := json.NewDecoder(bytes.NewReader(spec.Parameters))
		d.UseNumber()
		if err := d.Decode(&schema); err != nil || schema == nil {
			return call, fmt.Errorf("deepseek: tool %q requires a JSON Schema object", spec.Name)
		}
		call.Tools = append(call.Tools, fantasy.FunctionTool{Name: spec.Name, Description: spec.Description, InputSchema: schema})
	}
	if base := gi.SystemBaseline(r.Messages); base != nil {
		var parts []string
		if prompt := base.Content[0].Text; prompt != "" {
			parts = append(parts, prompt)
		}
		for _, section := range base.Sections {
			if section.Text != nil && *section.Text != "" {
				parts = append(parts, *section.Text)
			}
		}
		if len(parts) > 0 {
			call.Prompt = append(call.Prompt, fantasy.Message{Role: fantasy.MessageRoleSystem,
				Content: []fantasy.MessagePart{fantasy.TextPart{Text: strings.Join(parts, "\n\n")}}})
		}
	}
	for i, m := range r.Messages {
		if m.Role == gi.System || (m.Role == gi.Assistant && (m.StopReason == gi.Failed || m.StopReason == gi.Aborted)) {
			continue
		}
		msg, err := convertMessage(m)
		if err != nil {
			return call, fmt.Errorf("deepseek: message %d: %w", i, err)
		}
		call.Prompt = append(call.Prompt, msg)
	}
	return call, nil
}

func effectiveEffort(level string) string {
	switch level {
	case "", "medium", "xhigh":
		return "high"
	case "minimal":
		return "low"
	case "ultra":
		return "max"
	default:
		return level
	}
}

func convertMessage(m gi.Message) (fantasy.Message, error) {
	msg := fantasy.Message{Role: fantasy.MessageRole(m.Role)}
	if m.Role == gi.ToolResultRole {
		var parts []string
		for _, b := range m.Content {
			if b.Type != "text" {
				return msg, fmt.Errorf("tool result %q contains unsupported block %q", m.ToolCallID, b.Type)
			}
			parts = append(parts, b.Text)
		}
		msg.Role = fantasy.MessageRoleTool
		text := strings.Join(parts, "\n")
		if m.IsError {
			text = "Tool error: " + text
		}
		msg.Content = []fantasy.MessagePart{fantasy.ToolResultPart{ToolCallID: m.ToolCallID,
			Output: fantasy.ToolResultOutputContentText{Text: text}}}
		return msg, nil
	}
	if m.Role != gi.User && m.Role != gi.Assistant {
		return msg, fmt.Errorf("unsupported role %q", m.Role)
	}
	for _, b := range m.Content {
		var part fantasy.MessagePart
		switch {
		case b.Type == "text":
			part = fantasy.TextPart{Text: b.Text}
		case m.Role == gi.Assistant && b.Type == "thinking":
			if m.Provider != "deepseek" || b.Redacted {
				continue
			}
			part = fantasy.ReasoningPart{Text: b.Thinking}
		case m.Role == gi.Assistant && b.Type == "toolCall":
			input := string(b.Arguments)
			if input == "" {
				input = "{}"
			} else if b.ArgumentsError != "" && b.Arguments[0] == '"' {
				// Malformed wire arguments are persisted as a JSON string.
				if err := json.Unmarshal(b.Arguments, &input); err != nil {
					return msg, err
				}
			}
			part = fantasy.ToolCallPart{ToolCallID: b.ID, ToolName: b.Name, Input: input}
		case m.Role == gi.User && b.Type == "image":
			switch b.MIMEType {
			case "image/jpeg", "image/png", "image/gif", "image/webp":
			default:
				return msg, fmt.Errorf("unsupported image type %q", b.MIMEType)
			}
			data, err := base64.StdEncoding.DecodeString(b.Data)
			if err != nil {
				return msg, fmt.Errorf("invalid base64 image: %w", err)
			}
			part = fantasy.FilePart{MediaType: b.MIMEType, Data: data}
		default:
			return msg, fmt.Errorf("%s contains unsupported block %q", m.Role, b.Type)
		}
		msg.Content = append(msg.Content, part)
	}
	return msg, nil
}
