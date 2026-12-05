package deepseek

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/shared"
	"github.com/slhmy/gi"
)

func prepare(r gi.Request) (openai.ChatCompletionNewParams, error) {
	call := openai.ChatCompletionNewParams{StreamOptions: openai.ChatCompletionStreamOptionsParam{IncludeUsage: openai.Bool(true)}}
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
		if options.MaxTokens != nil {
			if *options.MaxTokens < 1 {
				return call, errors.New("deepseek: max_tokens must be positive")
			}
			call.MaxTokens = openai.Int(*options.MaxTokens)
		}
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
	call.SetExtraFields(extra)

	// PrepareRequest can replace the executable tool set for just this turn.
	for _, spec := range r.Tools.Specs() {
		var schema map[string]any
		d := json.NewDecoder(bytes.NewReader(spec.Parameters))
		d.UseNumber()
		if err := d.Decode(&schema); err != nil || schema == nil {
			return call, fmt.Errorf("deepseek: tool %q requires a JSON Schema object", spec.Name)
		}
		call.Tools = append(call.Tools, openai.ChatCompletionFunctionTool(shared.FunctionDefinitionParam{
			Name: spec.Name, Description: openai.String(spec.Description), Parameters: schema, Strict: openai.Bool(false),
		}))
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
			call.Messages = append(call.Messages, openai.SystemMessage(strings.Join(parts, "\n\n")))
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
		if msg.OfUser != nil || msg.OfAssistant != nil || msg.OfTool != nil {
			call.Messages = append(call.Messages, msg)
		}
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

func convertMessage(m gi.Message) (openai.ChatCompletionMessageParamUnion, error) {
	var empty openai.ChatCompletionMessageParamUnion
	switch m.Role {
	case gi.User:
		if len(m.Content) == 1 && m.Content[0].Type == "text" {
			return openai.UserMessage(m.Content[0].Text), nil
		}
		var parts []openai.ChatCompletionContentPartUnionParam
		for _, b := range m.Content {
			switch b.Type {
			case "text":
				parts = append(parts, openai.TextContentPart(b.Text))
			case "image":
				switch b.MIMEType {
				case "image/jpeg", "image/png", "image/gif", "image/webp":
				default:
					return empty, fmt.Errorf("unsupported image type %q", b.MIMEType)
				}
				data, err := base64.StdEncoding.DecodeString(b.Data)
				if err != nil {
					return empty, fmt.Errorf("invalid base64 image: %w", err)
				}
				url := "data:" + b.MIMEType + ";base64," + base64.StdEncoding.EncodeToString(data)
				parts = append(parts, openai.ImageContentPart(openai.ChatCompletionContentPartImageImageURLParam{URL: url}))
			default:
				return empty, fmt.Errorf("user message contains unsupported block %q", b.Type)
			}
		}
		if len(parts) == 0 {
			return empty, nil
		}
		return openai.UserMessage(parts), nil
	case gi.ToolResultRole:
		var parts []string
		for _, b := range m.Content {
			if b.Type != "text" {
				return empty, fmt.Errorf("tool result %q contains unsupported block %q", m.ToolCallID, b.Type)
			}
			parts = append(parts, b.Text)
		}
		text := strings.Join(parts, "\n")
		if m.IsError {
			text = "Tool error: " + text
		}
		return openai.ToolMessage(text, m.ToolCallID), nil
	case gi.Assistant:
		return assistantMessage(m)
	default:
		return empty, fmt.Errorf("unsupported role %q", m.Role)
	}
}

func assistantMessage(m gi.Message) (openai.ChatCompletionMessageParamUnion, error) {
	var msg openai.ChatCompletionAssistantMessageParam
	var text, reasoning []string
	for _, b := range m.Content {
		switch b.Type {
		case "text":
			text = append(text, b.Text)
		case "thinking":
			if m.Provider == "deepseek" && !b.Redacted {
				reasoning = append(reasoning, b.Thinking)
			}
		case "toolCall":
			input := string(b.Arguments)
			if input == "" {
				input = "{}"
			} else if b.ArgumentsError != "" && b.Arguments[0] == '"' {
				// Malformed wire arguments are persisted as a JSON string.
				if err := json.Unmarshal(b.Arguments, &input); err != nil {
					return openai.ChatCompletionMessageParamUnion{}, err
				}
			}
			msg.ToolCalls = append(msg.ToolCalls, openai.ChatCompletionMessageToolCallUnionParam{
				OfFunction: &openai.ChatCompletionMessageFunctionToolCallParam{
					ID: b.ID, Function: openai.ChatCompletionMessageFunctionToolCallFunctionParam{Name: b.Name, Arguments: input},
				},
			})
		default:
			return openai.ChatCompletionMessageParamUnion{}, fmt.Errorf("assistant message contains unsupported block %q", b.Type)
		}
	}
	if len(text) == 0 && len(msg.ToolCalls) == 0 {
		return openai.ChatCompletionMessageParamUnion{}, nil
	}
	if len(text) > 0 {
		msg.Content.OfString = openai.String(strings.Join(text, "\n"))
	}
	if len(reasoning) > 0 {
		msg.SetExtraFields(map[string]any{"reasoning_content": strings.Join(reasoning, "\n")})
	}
	return openai.ChatCompletionMessageParamUnion{OfAssistant: &msg}, nil
}
