package gi

import (
	"context"
	"encoding/json"
	"errors"
	"reflect"
	"slices"
	"sync/atomic"
	"testing"
	"time"
)

func answer(s string) Message {
	return Message{Role: Assistant, Content: []Block{Text(s)}, StopReason: Stop}
}
func call(id, name string) Block {
	return Block{Type: "toolCall", ID: id, Name: name, Arguments: json.RawMessage(`{"n":1}`)}
}
func asks(calls ...Block) Message {
	return Message{Role: Assistant, Content: calls, StopReason: ToolUse}
}
func toolbox(t *testing.T, ts ...Tool) *ToolSet {
	t.Helper()
	s, err := NewTools(ts...)
	if err != nil {
		t.Fatal(err)
	}
	return s
}
func makeTool(name string, f func(context.Context, string, Arguments, func(ToolResult)) (ToolResult, error)) Tool {
	return Tool{ToolSpec: ToolSpec{Name: name, Parameters: json.RawMessage(`{"type":"object","required":["n"],"properties":{"n":{"type":"integer"}}}`)}, Execute: f}
}
func replies(t *testing.T, ms ...Message) StreamFunc {
	t.Helper()
	i := 0
	return func(context.Context, Request, func(Update)) (Message, error) {
		if i >= len(ms) {
			t.Errorf("unexpected model turn %d", i)
			return Message{}, errors.New("unexpected request")
		}
		m := ms[i]
		i++
		return m, nil
	}
}
func equal[T any](t *testing.T, want, got T) {
	t.Helper()
	if !reflect.DeepEqual(want, got) {
		t.Fatalf("want %#v\n got %#v", want, got)
	}
}
func newAgent(t *testing.T, c Config) *Agent {
	t.Helper()
	a, err := New(c)
	if err != nil {
		t.Fatal(err)
	}
	return a
}
func deadline(t *testing.T) context.Context {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 4*time.Second)
	t.Cleanup(cancel)
	return ctx
}

func TestParallelOrderAndStateBarrier(t *testing.T) {
	bDone := make(chan struct{})
	preflight := []string{}
	ends := []string{}
	committed := []string{}
	var a *Agent
	tool := makeTool("lookup", func(ctx context.Context, id string, args Arguments, update func(ToolResult)) (ToolResult, error) {
		update(TextResult("reading " + id))
		if id == "A" {
			select {
			case <-bDone:
			case <-ctx.Done():
				return ToolResult{}, ctx.Err()
			}
		}
		return TextResult(id), nil
	})
	set := toolbox(t, tool)
	var reqs [][]Message
	model := replies(t, asks(call("A", "lookup"), call("B", "lookup")), answer("done"))
	cfg := Config{Tools: set, Stream: func(ctx context.Context, r Request, u func(Update)) (Message, error) {
		reqs = append(reqs, r.Messages)
		return model(ctx, r, u)
	}}
	cfg.Hooks.BeforeToolCall = func(_ context.Context, i ToolInput) (*BlockCall, error) {
		history := a.State().Messages
		equal(t, Assistant, history[len(history)-1].Role)
		preflight = append(preflight, i.Call.ID)
		return nil, nil
	}
	a = newAgent(t, cfg)
	a.Subscribe(func(_ context.Context, e Event) {
		switch e.Type {
		case ToolEnd:
			ends = append(ends, e.ToolCallID)
			if e.ToolCallID == "B" {
				close(bDone)
			}
		case MessageEnd:
			if e.Message.Role == ToolResultRole {
				committed = append(committed, e.Message.ToolCallID)
			}
		}
	})
	ms, err := a.Prompt(deadline(t), UserMessage("both"))
	if err != nil {
		t.Fatal(err)
	}
	equal(t, []string{"A", "B"}, preflight)
	equal(t, []string{"B", "A"}, ends)
	equal(t, []string{"A", "B"}, committed)
	equal(t, "A", reqs[1][3].ToolCallID)
	equal(t, "B", reqs[1][4].ToolCallID)
	equal(t, 5, len(ms))
	ms[0].Content[0].Text = "changed"
	equal(t, "both", a.State().Messages[1].Content[0].Text)
}

func TestSequentialOverrideAndLateUpdates(t *testing.T) {
	var late func(ToolResult)
	run := func(_ context.Context, id string, _ Arguments, progress func(ToolResult)) (ToolResult, error) {
		if late != nil {
			late(TextResult("late"))
		}
		late = progress
		progress(TextResult(id))
		r := TextResult(id)
		r.Terminate = true
		return r, nil
	}
	first, second := makeTool("one", run), makeTool("two", run)
	second.Mode = Sequential
	cfg := Config{Tools: toolbox(t, first, second), Stream: replies(t, asks(call("A", "one"), call("B", "two")))}
	var got []string
	_, err := RunLoop(deadline(t), cfg, []Message{UserMessage("go")}, Queues{}, func(_ context.Context, e Event) {
		switch e.Type {
		case ToolStart, ToolUpdate, ToolEnd:
			got = append(got, string(e.Type)+e.ToolCallID)
		case MessageEnd:
			if e.Message.Role == ToolResultRole {
				got = append(got, "commit"+e.Message.ToolCallID)
			}
		}
	})
	if err != nil {
		t.Fatal(err)
	}
	late(TextResult("too late"))
	equal(t, []string{"tool_execution_startA", "tool_execution_updateA", "tool_execution_endA", "commitA", "tool_execution_startB", "tool_execution_updateB", "tool_execution_endB", "commitB"}, got)
}

func TestValidationHooksAndTruncation(t *testing.T) {
	var executed, after int
	tool := makeTool("x", func(_ context.Context, _ string, args Arguments, _ func(ToolResult)) (ToolResult, error) {
		executed++
		if args["n"] != json.Number("9007199254740993") {
			t.Fatal(args)
		}
		return ToolResult{}, errors.New("lookup failed")
	})
	set := toolbox(t, tool)
	h := Hooks{BeforeToolCall: func(_ context.Context, i ToolInput) (*BlockCall, error) {
		if i.Call.ID == "blocked" {
			return &BlockCall{Reason: "denied", Terminate: true}, nil
		}
		i.Args["n"] = json.Number("9007199254740993")
		return nil, nil
	}, AfterToolCall: func(_ context.Context, i ToolInput, r *ToolResult) error {
		after++
		equal(t, true, r.IsError)
		r.Terminate = true
		return nil
	}}
	rc := RequestContext{Tools: set}
	valid := call("ok", "x")
	invalid := call("invalid", "x")
	invalid.Arguments = json.RawMessage(`{"n":"1"}`)
	for _, c := range []Block{invalid, call("x", "missing"), call("blocked", "x"), valid} {
		r := RunToolCall(deadline(t), rc, asks(c), c, h, nil)
		if !r.IsError {
			t.Fatal(c, r)
		}
		equal(t, c.ID == "ok" || c.ID == "blocked", r.Terminate)
	}
	equal(t, 1, executed)
	equal(t, 1, after)
	m := asks(valid)
	m.StopReason = Length
	cfg := Config{Tools: set, Hooks: h, Stream: replies(t, m, answer("retried"))}
	ms, err := RunLoop(deadline(t), cfg, []Message{UserMessage("go")}, Queues{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	equal(t, true, ms[len(ms)-2].IsError)
	equal(t, 1, executed)
}

func TestPreparingAndFinishingRequests(t *testing.T) {
	var order []string
	var a *Agent
	cfg := Config{SessionID: "s", Stream: func(_ context.Context, r Request, _ func(Update)) (Message, error) {
		order = append(order, "model")
		equal(t, "s", r.SessionID)
		equal(t, "rotated", r.APIKey)
		equal(t, "custom mapped", r.Messages[0].Content[0].Text)
		return answer("ok"), nil
	}}
	turns := 0
	cfg.Hooks = Hooks{
		PrepareRequest: func(_ context.Context, r *RequestContext) error {
			order = append(order, "prepare")
			r.Messages = []Message{{Role: "custom"}}
			if turns == 0 {
				a.Steer(UserMessage("later"))
			}
			return nil
		},
		TransformContext: func(_ context.Context, ms []Message) ([]Message, error) {
			order = append(order, "transform")
			return ms, nil
		},
		ConvertToLLM: func(_ context.Context, ms []Message) ([]Message, error) {
			order = append(order, "convert")
			equal(t, "custom", ms[0].Role)
			return []Message{UserMessage("custom mapped")}, nil
		},
		GetAPIKey: func(context.Context, Model) (string, error) { order = append(order, "key"); return "rotated", nil },
		FinishTurn: func(_ context.Context, turn Turn) (Decision, error) {
			order = append(order, "finish")
			turns++
			if turns == 1 {
				return NextTurn, nil
			}
			a.FollowUp(UserMessage("retained"))
			return EndRun, nil
		},
		PrepareNextTurn: func(_ context.Context, _ Turn, _ *RequestContext) ([]Message, error) {
			order = append(order, "between")
			return []Message{UserMessage("prepared")}, nil
		},
	}
	a = newAgent(t, cfg)
	ms, err := a.Prompt(deadline(t), UserMessage("one"))
	if err != nil {
		t.Fatal(err)
	}
	equal(t, []string{"prepare", "transform", "convert", "key", "model", "finish", "between", "prepare", "transform", "convert", "key", "model", "finish"}, order)
	equal(t, []string{"one", "ok", "prepared", "later", "ok"}, texts(ms))
	equal(t, "retained", a.PeekQueued()[0].Content[0].Text)
}

func texts(ms []Message) []string {
	var ss []string
	for _, m := range ms {
		if len(m.Content) > 0 {
			ss = append(ss, m.Content[0].Text)
		}
	}
	return ss
}

func TestAbortDuringPreflightAnswersEveryCall(t *testing.T) {
	for _, mode := range []ExecutionMode{Parallel, Sequential} {
		t.Run(string(mode), func(t *testing.T) {
			var a *Agent
			tool := makeTool("x", func(context.Context, string, Arguments, func(ToolResult)) (ToolResult, error) {
				t.Fatal("executed after abort")
				return ToolResult{}, nil
			})
			cfg := Config{Tools: toolbox(t, tool), ToolExecution: mode, Stream: replies(t, asks(call("a", "x"), call("b", "x")))}
			cfg.Hooks.BeforeToolCall = func(context.Context, ToolInput) (*BlockCall, error) { a.Abort(); return nil, nil }
			a = newAgent(t, cfg)
			ms, err := a.Prompt(deadline(t), UserMessage("go"))
			if !errors.Is(err, context.Canceled) {
				t.Fatal(err)
			}
			equal(t, 4, len(ms))
			equal(t, "a", ms[2].ToolCallID)
			equal(t, "b", ms[3].ToolCallID)
			if !ms[2].IsError || !ms[3].IsError || len(a.State().PendingToolCalls) != 0 {
				t.Fatal(ms)
			}
		})
	}
}

func TestStreamingFailureAndSubscriptionBarrier(t *testing.T) {
	ctx := deadline(t)
	entered, release := make(chan struct{}), make(chan struct{})
	var seen []EventType
	var finish atomic.Int32
	cfg := Config{Stream: func(ctx context.Context, _ Request, update func(Update)) (Message, error) {
		update(Update{Type: "text_delta", Delta: "hi", Partial: answer("hi")})
		return Message{}, errors.New("stream disconnected")
	}}
	cfg.Hooks.FinishTurn = func(context.Context, Turn) (Decision, error) { finish.Add(1); return NextTurn, nil }
	a := newAgent(t, cfg)
	a.Subscribe(func(_ context.Context, e Event) {
		seen = append(seen, e.Type)
		if e.Type == AgentEnd {
			close(entered)
			select {
			case <-release:
			case <-ctx.Done():
			}
		}
	})
	done := make(chan error, 1)
	go func() { _, err := a.Prompt(ctx, UserMessage("hello")); done <- err }()
	select {
	case <-entered:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	state := a.State()
	equal(t, true, state.Running)
	equal(t, Failed, state.Messages[1].StopReason)
	equal(t, "hi", state.Messages[1].Content[0].Text)
	equal(t, ErrBusy, a.Reset())
	_, err := a.Continue(ctx)
	equal(t, ErrBusy, err)
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	equal(t, context.Canceled, a.WaitForIdle(cancelled))
	close(release)
	if err := <-done; err == nil {
		t.Fatal("lost request error")
	}
	if err := a.WaitForIdle(ctx); err != nil {
		t.Fatal(err)
	}
	equal(t, false, a.State().Running)
	equal(t, int32(1), finish.Load())
	equal(t, []EventType{AgentStart, TurnStart, MessageStart, MessageEnd, MessageStart, MessageUpdate, MessageEnd, TurnEnd, AgentEnd}, seen)
}

func TestQueueModesAndContinuation(t *testing.T) {
	for _, mode := range []QueueMode{OneAtATime, All} {
		t.Run(string(mode), func(t *testing.T) {
			var seen [][]string
			cfg := Config{SystemPrompt: "base", SteeringMode: mode, FollowUpMode: mode}
			cfg.Stream = func(_ context.Context, r Request, _ func(Update)) (Message, error) {
				users := slices.DeleteFunc(r.Messages, func(m Message) bool { return m.Role != User })
				seen = append(seen, texts(users))
				return answer("ok"), nil
			}
			a := newAgent(t, cfg)
			a.Steer(UserMessage("s1"), UserMessage("s2"))
			a.FollowUp(UserMessage("f1"), UserMessage("f2"))
			_, err := a.Continue(deadline(t))
			equal(t, ErrNoInput, err)
			if err := a.ReplaceMessages([]Message{answer("previous")}); err != nil {
				t.Fatal(err)
			}
			_, err = a.Continue(deadline(t))
			if err != nil {
				t.Fatal(err)
			}
			if mode == All {
				equal(t, 2, len(seen))
				equal(t, []string{"s1", "s2"}, seen[0])
			} else {
				equal(t, 4, len(seen))
				equal(t, []string{"s1"}, seen[0])
			}
			equal(t, []string{"s1", "s2", "f1", "f2"}, seen[len(seen)-1])
			_, err = a.Continue(deadline(t))
			equal(t, ErrAssistantTail, err)
		})
	}
}

func TestToolPanicClosesProgress(t *testing.T) {
	var late func(ToolResult)
	tool := makeTool("x", func(_ context.Context, _ string, _ Arguments, progress func(ToolResult)) (ToolResult, error) {
		late = progress
		panic("broken lookup")
	})
	cfg := Config{Tools: toolbox(t, tool), Stream: replies(t, asks(call("bad", "x")), answer("handled"))}
	events := 0
	ms, err := RunLoop(deadline(t), cfg, []Message{UserMessage("go")}, Queues{}, func(context.Context, Event) { events++ })
	if err != nil {
		t.Fatal(err)
	}
	equal(t, true, ms[len(ms)-2].IsError)
	before := events
	late(TextResult("stale"))
	equal(t, before, events)
}
