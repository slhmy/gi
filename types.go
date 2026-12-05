// Package gi runs model and tool calls inside a Go application. The host
// supplies a model adapter and tools and can subscribe to streaming events.
// An Agent owns one conversation. RunLoop and ContinueLoop use caller-owned
// transcripts, so the host can load and save history between runs.
package gi

import (
	"context"
	"encoding/json"
	"errors"
	"slices"
	"time"
)

const (
	System         = "system"
	User           = "user"
	Assistant      = "assistant"
	ToolResultRole = "toolResult"

	Stop    = "stop"
	Length  = "length"
	ToolUse = "toolUse"
	Aborted = "aborted"
	Failed  = "error"
)

// Block is an ordered item in a message: text, thinking, image, or toolCall.
type Block struct {
	Type              string          `json:"type"`
	Text              string          `json:"text,omitempty"`
	Thinking          string          `json:"thinking,omitempty"`
	Data              string          `json:"data,omitempty"`
	MIMEType          string          `json:"mimeType,omitempty"`
	ID                string          `json:"id,omitempty"`
	Name              string          `json:"name,omitempty"`
	Arguments         json.RawMessage `json:"arguments,omitempty"`
	Namespace         string          `json:"namespace,omitempty"`
	TextSignature     string          `json:"textSignature,omitempty"`
	ThinkingSignature string          `json:"thinkingSignature,omitempty"`
	ArgumentsError    string          `json:"argumentsError,omitempty"`
	ThoughtSignature  string          `json:"thoughtSignature,omitempty"`
	Redacted          bool            `json:"redacted,omitempty"`
}

func Text(s string) Block { return Block{Type: "text", Text: s} }

// Message is the durable transcript record. Data holds application-defined
// payloads for custom roles. Timestamps and durations are in milliseconds.
type Message struct {
	Role                  string          `json:"role"`
	Content               []Block         `json:"content"`
	Timestamp             int64           `json:"timestamp"`
	Sections              Sections        `json:"sections,omitempty"`
	ToolsAdded            []ToolSpec      `json:"toolsAdded,omitempty"`
	ToolsRemoved          []ToolRef       `json:"toolsRemoved,omitempty"`
	StopReason            string          `json:"stopReason,omitempty"`
	ErrorMessage          string          `json:"errorMessage,omitempty"`
	ToolCallID            string          `json:"toolCallId,omitempty"`
	ToolName              string          `json:"toolName,omitempty"`
	IsError               bool            `json:"isError,omitempty"`
	DurationMS            *int64          `json:"durationMs,omitempty"`
	Model                 string          `json:"model,omitempty"`
	Provider              string          `json:"provider,omitempty"`
	API                   string          `json:"api,omitempty"`
	ResponseModel         string          `json:"responseModel,omitempty"`
	RawStopReason         string          `json:"rawStopReason,omitempty"`
	EndTurn               *bool           `json:"endTurn,omitempty"`
	Diagnostics           json.RawMessage `json:"diagnostics,omitempty"`
	Deferred              json.RawMessage `json:"deferred,omitempty"`
	NestedCalls           json.RawMessage `json:"nestedCalls,omitempty"`
	ResponseID            string          `json:"responseId,omitempty"`
	ThinkingLevel         string          `json:"thinkingLevel,omitempty"`
	ProviderThinkingLevel string          `json:"providerThinkingLevel,omitempty"`
	Usage                 json.RawMessage `json:"usage,omitempty"`
	Details               json.RawMessage `json:"details,omitempty"`
	Data                  json.RawMessage `json:"data,omitempty"`
}

func UserMessage(text string, images ...Block) Message {
	return Message{Role: User, Content: append([]Block{Text(text)}, images...), Timestamp: time.Now().UnixMilli()}
}

func (m Message) clone() Message {
	m.Content = cloneBlocks(m.Content)
	m.Diagnostics, m.Deferred, m.NestedCalls = slices.Clone(m.Diagnostics), slices.Clone(m.Deferred), slices.Clone(m.NestedCalls)
	if m.EndTurn != nil {
		v := *m.EndTurn
		m.EndTurn = &v
	}
	m.Sections = m.Sections.clone()
	m.ToolsAdded = cloneSpecs(m.ToolsAdded)
	m.ToolsRemoved = slices.Clone(m.ToolsRemoved)
	m.Data, m.Usage, m.Details = slices.Clone(m.Data), slices.Clone(m.Usage), slices.Clone(m.Details)
	if m.DurationMS != nil {
		d := *m.DurationMS
		m.DurationMS = &d
	}
	return m
}

func cloneBlocks(src []Block) []Block {
	dst := slices.Clone(src)
	for i := range dst {
		dst[i].Arguments = slices.Clone(dst[i].Arguments)
	}
	return dst
}

func cloneMessages(src []Message) []Message {
	dst := slices.Clone(src)
	for i := range dst {
		dst[i] = dst[i].clone()
	}
	return dst
}

// Model identifies the provider/model pair. Definition can carry the full model
// descriptor for adapters that need capabilities, pricing, or a base URL.
type Model struct {
	ID         string
	Provider   string
	API        string
	Definition json.RawMessage
}

type RequestContext struct {
	Model         Model
	ThinkingLevel string
	Tools         *ToolSet
	Messages      []Message
}

func (r RequestContext) clone() RequestContext {
	r.Model.Definition = slices.Clone(r.Model.Definition)
	r.Messages = cloneMessages(r.Messages)
	return r
}

// Request is a per-turn provider snapshot. APIKey is resolved just before
// streaming. Adapters choose which provider-specific Options to forward.
type Request struct {
	RequestContext
	SessionID string
	APIKey    string `json:"-"`
	Options   json.RawMessage
}

// Update contains the current assistant snapshot plus the delta that produced it.
type Update struct {
	Type         string  `json:"type"`
	ContentIndex int     `json:"contentIndex"`
	Delta        string  `json:"delta,omitempty"`
	Partial      Message `json:"partial"`
}

// StreamFunc emits progress synchronously and returns the final assistant
// message. It must honor ctx and finish all calls to update before returning.
// An adapter may also return just a final message, without progress updates.
type StreamFunc func(ctx context.Context, request Request, update func(Update)) (Message, error)

type EventType string

const (
	AgentStart    EventType = "agent_start"
	AgentEnd      EventType = "agent_end"
	TurnStart     EventType = "turn_start"
	TurnEnd       EventType = "turn_end"
	MessageStart  EventType = "message_start"
	MessageUpdate EventType = "message_update"
	MessageEnd    EventType = "message_end"
	ToolStart     EventType = "tool_execution_start"
	ToolUpdate    EventType = "tool_execution_update"
	ToolEnd       EventType = "tool_execution_end"
)

type Event struct {
	Type          EventType       `json:"type"`
	Message       *Message        `json:"message,omitempty"`
	Update        *Update         `json:"assistantMessageEvent,omitempty"`
	Messages      []Message       `json:"messages,omitempty"`
	ToolResults   []Message       `json:"toolResults,omitempty"`
	ToolCallID    string          `json:"toolCallId,omitempty"`
	ToolName      string          `json:"toolName,omitempty"`
	Args          json.RawMessage `json:"args,omitempty"`
	Result        *ToolResult     `json:"result,omitempty"`
	PartialResult *ToolResult     `json:"partialResult,omitempty"`
	IsError       bool            `json:"isError,omitempty"`
	DurationMS    *int64          `json:"durationMs,omitempty"`
}

// Sink receives ordered, read-only events. Return from the callback before
// waiting on the same run. Slow consumers apply backpressure to producers.
type Sink func(context.Context, Event)

type Turn struct {
	Message     Message
	ToolResults []Message
	Context     RequestContext
	NewMessages []Message
}

type Decision string

const (
	Automatic Decision = ""
	EndRun    Decision = "end"
	NextTurn  Decision = "continue"
)

// Hooks run at turn boundaries. PrepareRequest and PrepareNextTurn may
// replace request-local state without rewriting committed session history.
type Hooks struct {
	PrepareRequest   func(context.Context, *RequestContext) error
	TransformContext func(context.Context, []Message) ([]Message, error)
	ConvertToLLM     func(context.Context, []Message) ([]Message, error)
	GetAPIKey        func(context.Context, Model) (string, error)
	BeforeToolCall   func(context.Context, ToolInput) (*BlockCall, error)
	AfterToolCall    func(context.Context, ToolInput, *ToolResult) error
	FinishTurn       func(context.Context, Turn) (Decision, error)
	PrepareNextTurn  func(context.Context, Turn, *RequestContext) ([]Message, error)
}

type QueueMode string

const (
	OneAtATime QueueMode = "one-at-a-time"
	All        QueueMode = "all"
)

type ExecutionMode string

const (
	Parallel   ExecutionMode = "parallel"
	Sequential ExecutionMode = "sequential"
)

type Config struct {
	Stream        StreamFunc
	Model         Model
	SystemPrompt  string
	Messages      []Message
	Tools         *ToolSet
	ThinkingLevel string
	SessionID     string
	Options       json.RawMessage
	ToolExecution ExecutionMode
	SteeringMode  QueueMode
	FollowUpMode  QueueMode
	Hooks         Hooks
}

var (
	ErrBusy          = errors.New("gi: session already has an active run")
	ErrNoInput       = errors.New("gi: no messages to continue")
	ErrAssistantTail = errors.New("gi: continuing an assistant tail requires queued input")
)

func (c Config) check() error {
	if c.Stream == nil {
		return errors.New("gi: a stream function is required")
	}
	if c.ToolExecution != "" && c.ToolExecution != Parallel && c.ToolExecution != Sequential {
		return errors.New("gi: unknown tool execution mode")
	}
	for _, m := range []QueueMode{c.SteeringMode, c.FollowUpMode} {
		if m != "" && m != OneAtATime && m != All {
			return errors.New("gi: unknown queue mode")
		}
	}
	return nil
}
