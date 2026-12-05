package deepseek_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/slhmy/gi"
	"github.com/slhmy/gi/provider/deepseek"
)

func endpoint(t *testing.T, handler http.HandlerFunc) deepseek.Client {
	t.Helper()
	s := httptest.NewTLSServer(handler)
	t.Cleanup(s.Close)
	return deepseek.Client{APIKey: "client-key", BaseURL: s.URL, HTTPClient: s.Client()}
}

func chunk(w io.Writer, delta, finish string) {
	fmt.Fprintf(w, "data: {\"id\":\"resp-1\",\"model\":\"served-model\",\"choices\":[{\"index\":0,\"delta\":%s,\"finish_reason\":%s}]}\n\n", delta, finish)
}

func callDelta(index int, id, name, args string) string {
	data, _ := json.Marshal(map[string]any{"tool_calls": []any{map[string]any{
		"index": index, "id": id, "type": "function", "function": map[string]string{"name": name, "arguments": args},
	}}})
	return string(data)
}

type wireMessage struct {
	Role      string
	Content   json.RawMessage
	Reasoning *string `json:"reasoning_content"`
	ToolID    string  `json:"tool_call_id"`
	ToolCalls []struct {
		ID       string
		Function struct{ Name, Arguments string }
	} `json:"tool_calls"`
}

type wireRequest struct {
	Model         string
	Stream        bool
	StreamOptions struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options"`
	Thinking  struct{ Type string }
	Effort    string `json:"reasoning_effort"`
	MaxTokens int    `json:"max_tokens"`
	Tools     []struct {
		Function struct {
			Name       string
			Parameters json.RawMessage
		}
	}
	Messages []wireMessage
}

func TestRunLoopWithDeepSeek(t *testing.T) {
	t.Setenv("OPENAI_CUSTOM_HEADERS", "X-Private-Tenant: another-provider")
	t.Setenv("OPENAI_ORG_ID", "another-org")
	t.Setenv("OPENAI_PROJECT_ID", "another-project")
	var turns atomic.Int32
	requests := make(chan wireRequest, 2)
	client := endpoint(t, func(w http.ResponseWriter, r *http.Request) {
		turn := turns.Add(1)
		if r.Method != http.MethodPost || r.URL.Path != "/chat/completions" || r.Header.Get("Accept") != "text/event-stream" ||
			r.Header.Get("Authorization") != fmt.Sprintf("Bearer key-%d", turn) || r.Header.Get("X-Private-Tenant") != "" ||
			r.Header.Get("OpenAI-Organization") != "" || r.Header.Get("OpenAI-Project") != "" {
			t.Errorf("incorrect endpoint, method or credential on turn %d", turn)
		}
		var req wireRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		switch turn {
		case 1:
			requests <- req
			chunk(w, `{"reasoning_content":"Check "}`, "null")
			chunk(w, `{"reasoning_content":"both."}`, "null")
			chunk(w, callDelta(1, "b", "lookup", `{"id":`), "null")
			chunk(w, callDelta(0, "a", "lookup", `{"id":`), "null")
			chunk(w, callDelta(1, "", "", "2}"), "null")
			chunk(w, callDelta(0, "", "", "1}"), "null")
			chunk(w, "{}", `"tool_calls"`)
		case 2:
			requests <- req
			chunk(w, `{"reasoning_content":null,"content":"Both "}`, "null")
			chunk(w, `{"content":"shipped."}`, "null")
			chunk(w, "{}", `"stop"`)
		default:
			t.Errorf("unexpected turn %d", turn)
			chunk(w, "{}", `"stop"`)
		}
		fmt.Fprint(w, "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":9,\"prompt_cache_hit_tokens\":3,\"completion_tokens\":4,\"total_tokens\":13}}\n\ndata: [DONE]\n\n")
	})
	var ids []string
	schema := json.RawMessage(`{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]}`)
	tools, err := gi.NewTools(gi.Tool{
		ToolSpec: gi.ToolSpec{Name: "lookup", Description: "Look up an order", Parameters: schema},
		Execute: func(_ context.Context, id string, args gi.Arguments, _ func(gi.ToolResult)) (gi.ToolResult, error) {
			ids = append(ids, id)
			return gi.TextResult(fmt.Sprint("status ", args["id"])), nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	keyNumber := 0
	section := "Use the lookup tool."
	cfg := gi.Config{
		Stream: client.Stream, Model: gi.Model{ID: "custom-model"}, Tools: tools, ToolExecution: gi.Sequential,
		ThinkingLevel: "medium", Options: json.RawMessage(`{"max_tokens":400}`),
		Hooks: gi.Hooks{GetAPIKey: func(context.Context, gi.Model) (string, error) {
			keyNumber++
			return fmt.Sprintf("key-%d", keyNumber), nil
		}},
	}
	var updates []gi.Update
	input := []gi.Message{
		{Role: gi.System, Content: []gi.Block{gi.Text("Help with orders.")}, Sections: gi.Sections{{Name: "tools", Text: &section}}},
		gi.UserMessage("Orders 1 and 2?"),
	}
	added, err := gi.RunLoop(t.Context(), cfg, input, gi.Queues{}, func(_ context.Context, e gi.Event) {
		if e.Type == gi.MessageUpdate {
			updates = append(updates, *e.Update)
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	if turns.Load() != 2 || !slices.Equal(ids, []string{"a", "b"}) {
		t.Fatalf("turns=%d calls=%v", turns.Load(), ids)
	}
	first, second := <-requests, <-requests
	for _, r := range []wireRequest{first, second} {
		if r.Model != "custom-model" || !r.Stream || !r.StreamOptions.IncludeUsage || r.MaxTokens != 400 ||
			r.Thinking.Type != "enabled" || r.Effort != "high" || len(r.Tools) != 1 || r.Tools[0].Function.Name != "lookup" ||
			!strings.Contains(string(r.Tools[0].Function.Parameters), `"required":["id"]`) {
			t.Fatalf("incorrect request options or tools: %+v", r)
		}
	}
	if len(first.Messages) != 2 || string(first.Messages[0].Content) != `"Help with orders.\n\nUse the lookup tool."` {
		t.Fatalf("system prompt: %+v", first.Messages)
	}
	if len(second.Messages) != 5 {
		t.Fatalf("second request: %+v", second.Messages)
	}
	assistant := second.Messages[2]
	if assistant.Role != "assistant" || assistant.Reasoning == nil || *assistant.Reasoning != "Check both." ||
		len(assistant.ToolCalls) != 2 || assistant.ToolCalls[0].Function.Arguments != `{"id":1}` || assistant.ToolCalls[1].Function.Arguments != `{"id":2}` {
		t.Fatalf("assistant replay: %+v", assistant)
	}
	for i, id := range ids {
		m := second.Messages[3+i]
		if m.Role != "tool" || m.ToolID != id || string(m.Content) != fmt.Sprintf(`"status %d"`, i+1) {
			t.Fatalf("tool result %d: %+v", i, m)
		}
	}
	last := added[len(added)-1]
	if last.Content[0].Text != "Both shipped." || last.StopReason != gi.Stop || last.RawStopReason != "stop" || last.ResponseID != "resp-1" ||
		last.Model != "custom-model" || last.ResponseModel != "served-model" || last.Provider != "deepseek" || last.ProviderThinkingLevel != "high" ||
		!strings.Contains(string(last.Usage), `"prompt_cache_hit_tokens":3`) {
		t.Fatalf("last message: %+v", last)
	}
	var fragments []string
	for _, u := range updates {
		if u.Type == "toolcall_delta" {
			fragments = append(fragments, fmt.Sprintf("%s:%s", u.Partial.Content[u.ContentIndex].ID, u.Delta))
		}
		if u.Type == "text_delta" && u.Delta == "Both " && u.Partial.Content[u.ContentIndex].Text != "Both " {
			t.Fatal("mutated partial update")
		}
	}
	if !slices.Equal(fragments, []string{`b:{"id":`, `a:{"id":`, "b:2}", "a:1}"}) {
		t.Fatalf("tool deltas: %v", fragments)
	}
}

func TestIncompleteCallsNeverExecute(t *testing.T) {
	for _, tc := range []struct {
		name, args, finish, stop string
		wantErr                  bool
	}{
		{"unfinished JSON at EOF", `{"id":`, "", gi.Failed, true},
		{"complete JSON at EOF", `{"id":1}`, "", gi.Failed, true},
		{"token limit", `{"id":`, "length", gi.Length, false},
		{"content filter", "{}", "content_filter", gi.Failed, true},
		{"provider resource limit", "{}", "insufficient_system_resource", gi.Failed, true},
		{"unconfirmed call", "{}", "stop", gi.Failed, true},
		{"invalid JSON", `{"id":`, "tool_calls", gi.ToolUse, false},
		{"missing arguments", "", "tool_calls", gi.ToolUse, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			client := endpoint(t, func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				chunk(w, callDelta(0, "call", "lookup", tc.args), "null")
				if tc.finish != "" {
					chunk(w, "{}", fmt.Sprintf("%q", tc.finish))
					fmt.Fprint(w, "data: [DONE]\n\n")
				}
			})
			tools, err := gi.NewTools(gi.Tool{ToolSpec: gi.ToolSpec{Name: "lookup", Parameters: json.RawMessage(`{"type":"object"}`)}, Execute: func(context.Context, string, gi.Arguments, func(gi.ToolResult)) (gi.ToolResult, error) {
				t.Error("executed incomplete tool call")
				return gi.ToolResult{}, nil
			}})
			if err != nil {
				t.Fatal(err)
			}
			cfg := gi.Config{Stream: client.Stream, Tools: tools, Hooks: gi.Hooks{FinishTurn: func(context.Context, gi.Turn) (gi.Decision, error) { return gi.EndRun, nil }}}
			ms, err := gi.RunLoop(t.Context(), cfg, []gi.Message{gi.UserMessage("lookup")}, gi.Queues{}, nil)
			if (err != nil) != tc.wantErr {
				t.Fatalf("error = %v", err)
			}
			if tc.finish == "" && !errors.Is(err, io.ErrUnexpectedEOF) {
				t.Fatalf("missing EOF: %v", err)
			}
			if _, err := json.Marshal(ms); err != nil {
				t.Fatal(err)
			}
			m := ms[2]
			if m.StopReason != tc.stop || len(m.Content) != 1 || m.Content[0].ArgumentsError == "" {
				t.Fatalf("incomplete message: %+v", m)
			}
			if tc.wantErr && len(ms) != 3 || !tc.wantErr && (len(ms) != 4 || !ms[3].IsError) {
				t.Fatalf("tool results: %+v", ms)
			}
		})
	}
}

func TestCancellationKeepsPartialText(t *testing.T) {
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	closed := make(chan struct{})
	client := endpoint(t, func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		w.Header().Set("Content-Type", "text/event-stream")
		chunk(w, `{"content":"partial"}`, "null")
		w.(http.Flusher).Flush()
		<-r.Context().Done()
		close(closed)
	})
	ms, err := gi.RunLoop(ctx, gi.Config{Stream: client.Stream}, []gi.Message{gi.UserMessage("hello")}, gi.Queues{}, func(_ context.Context, e gi.Event) {
		if e.Type == gi.MessageUpdate && e.Update.Type == "text_delta" {
			cancel()
		}
	})
	last := ms[len(ms)-1]
	if !errors.Is(err, context.Canceled) || last.StopReason != gi.Aborted || len(last.Content) != 1 || last.Content[0].Text != "partial" {
		t.Fatalf("error=%v message=%+v", err, last)
	}
	select {
	case <-closed:
	case <-time.After(3 * time.Second):
		t.Fatal("upstream request still active")
	}
}

func TestCredentialsAndAPIErrors(t *testing.T) {
	t.Setenv("DEEPSEEK_API_KEY", "env-key")
	client := endpoint(t, func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer env-key" {
			t.Error("wrong credential")
		}
		var req wireRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
		}
		if req.Model != deepseek.DefaultModel || req.Thinking.Type != "" || req.Effort != "" {
			t.Errorf("incorrect defaults: %+v", req)
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusUnauthorized)
		fmt.Fprint(w, `{"error":{"message":"invalid credentials"}}`)
	})
	client.APIKey = ""
	_, err := client.Stream(t.Context(), gi.Request{}, nil)
	var apiErr *deepseek.APIError
	if !errors.As(err, &apiErr) || apiErr.StatusCode != 401 || apiErr.Message != "invalid credentials" {
		t.Fatalf("error = %v", err)
	}
	t.Setenv("DEEPSEEK_API_KEY", "")
	_, err = client.Stream(t.Context(), gi.Request{}, nil)
	if err == nil || !strings.Contains(err.Error(), "DEEPSEEK_API_KEY") {
		t.Fatalf("error = %v", err)
	}
}

func TestReasoningAndTextInSameChunk(t *testing.T) {
	client := endpoint(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		chunk(w, `{"reasoning_content":""}`, "null")
		chunk(w, `{"reasoning_content":"done","content":"answer"}`, "null")
		chunk(w, `{"reasoning_content":null}`, `"stop"`)
	})
	var events []string
	m, err := client.Stream(t.Context(), gi.Request{}, func(u gi.Update) { events = append(events, u.Type) })
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"start", "thinking_start", "thinking_delta", "thinking_end", "text_start", "text_delta", "text_end"}
	if !slices.Equal(events, want) || len(m.Content) != 2 || m.Content[0].Thinking != "done" || m.Content[1].Text != "answer" {
		t.Fatalf("events=%v content=%+v", events, m.Content)
	}
}

func TestInvalidToolIdentity(t *testing.T) {
	for _, tc := range []struct {
		name   string
		deltas []string
	}{
		{"missing index", []string{`{"tool_calls":[{"id":"a","function":{"name":"lookup","arguments":"{}"}}]}`}},
		{"missing earlier call", []string{callDelta(1, "b", "lookup", "{}")}},
		{"conflicting IDs", []string{callDelta(0, "a", "lookup", "{"), callDelta(0, "b", "", "}")}},
		{"duplicate ID", []string{callDelta(0, "a", "lookup", "{}"), callDelta(1, "a", "lookup", "{}")}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			client := endpoint(t, func(w http.ResponseWriter, r *http.Request) {
				w.Header().Set("Content-Type", "text/event-stream")
				for _, delta := range tc.deltas {
					chunk(w, delta, "null")
				}
				chunk(w, "{}", `"tool_calls"`)
			})
			m, err := client.Stream(t.Context(), gi.Request{}, func(u gi.Update) {
				if u.Type == "toolcall_end" {
					t.Error("completed malformed call")
				}
			})
			if err == nil || m.StopReason == gi.ToolUse {
				t.Fatalf("message=%+v err=%v", m, err)
			}
		})
	}
}
