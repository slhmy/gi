package deepseek_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/slhmy/gi"
	"github.com/slhmy/gi/provider/deepseek"
)

func TestReplayAndImages(t *testing.T) {
	requests := make(chan wireRequest, 1)
	client := endpoint(t, func(w http.ResponseWriter, r *http.Request) {
		var req wireRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
		}
		requests <- req
		if r.Header.Get("Authorization") != "Bearer client-key" {
			t.Error("client key did not override environment")
		}
		w.Header().Set("Content-Type", "text/event-stream")
		chunk(w, `{"content":"done"}`, `"stop"`)
	})
	t.Setenv("DEEPSEEK_API_KEY", "env-key")
	messages := []gi.Message{
		gi.UserMessage("Question"),
		{Role: gi.Assistant, Provider: "deepseek", Content: []gi.Block{{Type: "thinking", Thinking: "Prior reasoning"}, gi.Text("Answer")}},
		{Role: gi.Assistant, Provider: "elsewhere", Content: []gi.Block{{Type: "thinking", Thinking: "Other provider"}, gi.Text("Another answer")}},
		{Role: gi.Assistant, StopReason: gi.Aborted, Content: []gi.Block{{Type: "toolCall", Name: "lookup", ID: "aborted"}}},
		gi.UserMessage("Describe the image", gi.Block{Type: "image", MIMEType: "image/png", Data: "cG5n"}),
	}
	req := gi.Request{RequestContext: gi.RequestContext{Messages: messages, ThinkingLevel: "off"}}
	if _, err := client.Stream(t.Context(), req, nil); err != nil {
		t.Fatal(err)
	}
	got := <-requests
	if got.Thinking.Type != "disabled" || got.Effort != "" || len(got.Messages) != 4 {
		t.Fatalf("thinking options or message count: %+v", got)
	}
	if got.Messages[1].Reasoning == nil || *got.Messages[1].Reasoning != "Prior reasoning" || got.Messages[2].Reasoning != nil {
		t.Fatalf("replayed reasoning: %+v", got.Messages)
	}
	if !strings.Contains(string(got.Messages[3].Content), "data:image/png;base64,cG5n") {
		t.Fatalf("image input: %s", got.Messages[3].Content)
	}
}

func TestValidationBeforeHTTP(t *testing.T) {
	client := endpoint(t, func(w http.ResponseWriter, r *http.Request) { t.Error("sent invalid request") })
	for _, r := range []gi.Request{
		{RequestContext: gi.RequestContext{ThinkingLevel: "fast"}},
		{Options: json.RawMessage(`{"max_tokens":0}`)},
		{Options: json.RawMessage(`{"unrecognized":true}`)},
		{RequestContext: gi.RequestContext{Messages: []gi.Message{gi.UserMessage("", gi.Block{Type: "image", MIMEType: "image/png", Data: "invalid!"})}}},
		{RequestContext: gi.RequestContext{Messages: []gi.Message{{Role: gi.ToolResultRole, Content: []gi.Block{{Type: "image"}}}}}},
	} {
		if _, err := client.Stream(t.Context(), r, nil); err == nil {
			t.Errorf("accepted invalid request: %+v", r)
		}
	}
}

func TestInStreamError(t *testing.T) {
	client := endpoint(t, func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		chunk(w, `{"content":"partial"}`, "null")
		fmt.Fprint(w, "data: {\"error\":{\"message\":\"busy\",\"code\":\"overloaded\"}}\n\n")
	})
	m, err := client.Stream(t.Context(), gi.Request{}, nil)
	var apiErr *deepseek.APIError
	if !errors.As(err, &apiErr) || apiErr.StatusCode != 0 || apiErr.Message != "busy" ||
		len(m.Content) != 1 || m.Content[0].Text != "partial" {
		t.Fatalf("err=%v message=%+v", err, m)
	}
}
