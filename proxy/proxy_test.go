package proxy_test

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/slhmy/gi"
	"github.com/slhmy/gi/proxy"
)

func TestProxyToolTurn(t *testing.T) {
	round := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/api/stream" || r.Method != "POST" || r.Header.Get("Authorization") != "Bearer local-token" {
			t.Errorf("unexpected request")
		}
		var req struct {
			Model   map[string]any
			Context struct{ Messages []gi.Message }
			Options map[string]any
		}
		body, err := io.ReadAll(r.Body)
		if err != nil {
			t.Error(err)
			return
		}
		if strings.Contains(string(body), "never-forward") {
			t.Errorf("local key in request")
		}
		if err := json.Unmarshal(body, &req); err != nil {
			t.Error(err)
			return
		}
		if req.Model["contextWindow"] != float64(2048) || req.Options["sessionId"] != "demo" || req.Options["reasoning"] != "high" {
			t.Errorf("bad options %#v", req)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		round++
		if round == 1 {
			if len(req.Context.Messages[0].ToolsAdded) != 1 {
				t.Error("missing tool declaration")
			}
			io.WriteString(w, ": keepalive\r\n\r\n")
			for _, line := range []string{
				`{"type":"start"}`,
				`{"type":"thinking_start","contentIndex":0}`,
				`{"type":"thinking_delta","contentIndex":0,"delta":"think"}`,
				`{"type":"thinking_end","contentIndex":0,"contentSignature":"sig"}`,
				`{"type":"toolcall_start","contentIndex":1,"id":"c","toolName":"read"}`,
				`{"type":"toolcall_delta","contentIndex":1,"delta":"{\"n\":"}`,
				`{"type":"toolcall_delta","contentIndex":1,"delta":"1}"}`,
				`{"type":"toolcall_end","contentIndex":1,"toolCall":{"type":"toolCall","name":"read","id":"c","arguments":{"n":1},"namespace":"ns"}}`,
				`{"type":"done","reason":"toolUse","usage":{"input":1}}`,
			} {
				io.WriteString(w, "data: "+line+"\r\n\r\n")
			}
		} else {
			last := req.Context.Messages[len(req.Context.Messages)-1]
			if last.Role != gi.ToolResultRole || last.ToolCallID != "c" || last.Content[0].Text != "found" {
				t.Errorf("bad history %#v", last)
			}
			io.WriteString(w, "data: {\"type\":\"text_start\",\"contentIndex\":0}\n\ndata: {\"type\":\"text_delta\",\ndata: \"contentIndex\":0,\"delta\":\"Shipped ✓\"}\n\ndata: {\"type\":\"text_end\",\"contentIndex\":0}\n\ndata: {\"type\":\"done\",\"reason\":\"stop\",\"providerThinkingLevel\":\"high\"}")
		}
	}))
	defer server.Close()
	client := proxy.Client{HTTP: server.Client(), Endpoint: server.URL + "/api/stream", Token: func(context.Context) (string, error) { return "local-token", nil }}
	set, err := gi.NewTools(gi.Tool{ToolSpec: gi.ToolSpec{Name: "read", Parameters: json.RawMessage(`{"type":"object"}`)}, Execute: func(_ context.Context, _ string, a gi.Arguments, _ func(gi.ToolResult)) (gi.ToolResult, error) {
		if a["n"] != json.Number("1") {
			t.Errorf("got %v", a)
		}
		return gi.TextResult("found"), nil
	}})
	if err != nil {
		t.Fatal(err)
	}
	cfg := gi.Config{Stream: client.Stream, Tools: set, Model: gi.Model{ID: "m", Definition: json.RawMessage(`{"id":"m","contextWindow":2048}`)}, SessionID: "demo", ThinkingLevel: "high", Options: json.RawMessage(`{"apiKey":"never-forward"}`), Hooks: gi.Hooks{GetAPIKey: func(context.Context, gi.Model) (string, error) { return "never-forward", nil }}}
	messages, err := gi.RunLoop(context.Background(), cfg, []gi.Message{gi.UserMessage("find")}, gi.Queues{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(messages) != 5 || messages[2].Content[1].Namespace != "ns" || messages[2].Content[0].ThinkingSignature != "sig" || messages[4].Content[0].Text != "Shipped ✓" || messages[4].ProviderThinkingLevel != "high" {
		t.Fatal(messages)
	}
}

func TestProxyFailure(t *testing.T) {
	for _, tc := range []struct {
		name, body string
		status     int
	}{
		{"truncated", "data: {\"type\":\"start\"}", 200},
		{"bad index", "data: {\"type\":\"text_delta\",\"contentIndex\":5}", 200},
		{"incomplete tool", "data: {\"type\":\"toolcall_start\",\"contentIndex\":0}\n\ndata: {\"type\":\"done\",\"reason\":\"toolUse\"}", 200},
		{"malformed", "data: {", 200},
		{"http error", `{"error":"quota"}`, 429},
		{"terminal error", `data: {"type":"error","reason":"error","errorMessage":"quota"}`, 200},
	} {
		t.Run(tc.name, func(t *testing.T) {
			s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) { w.WriteHeader(tc.status); io.WriteString(w, tc.body) }))
			defer s.Close()
			cfg := gi.Config{Stream: proxy.Client{Endpoint: s.URL, HTTP: s.Client()}.Stream}
			got, err := gi.RunLoop(context.Background(), cfg, []gi.Message{gi.UserMessage("go")}, gi.Queues{}, nil)
			if err == nil || len(got) != 2 || got[1].StopReason != gi.Failed {
				t.Fatalf("%v %#v", err, got)
			}
		})
	}
}

func TestProxyCancellation(t *testing.T) {
	started := make(chan struct{})
	s := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		io.Copy(io.Discard, r.Body)
		io.WriteString(w, "data: {\"type\":\"start\"}\n\n")
		w.(http.Flusher).Flush()
		close(started)
		<-r.Context().Done()
	}))
	defer s.Close()
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	defer cancel()
	cfg := gi.Config{Stream: proxy.Client{Endpoint: s.URL, HTTP: s.Client()}.Stream}
	done := make(chan error, 1)
	go func() {
		_, err := gi.RunLoop(ctx, cfg, []gi.Message{gi.UserMessage("go")}, gi.Queues{}, nil)
		done <- err
	}()
	select {
	case <-started:
		cancel()
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	if err := <-done; !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
}
