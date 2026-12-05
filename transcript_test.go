package gi

import (
	"context"
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

func TestReplaySystemPatchesAndToolChanges(t *testing.T) {
	var history []Message
	wire := `[{"role":"system","content":"base","sections":{"z":"first","a":"second"}},{"role":"user","content":"old"},{"role":"system","content":"patch","sections":{"a":null,"z":"updated","c":"third"}}]`
	if err := json.Unmarshal([]byte(wire), &history); err != nil {
		t.Fatal(err)
	}
	base := SystemBaseline(history)
	equal(t, "base\n\npatch", base.Content[0].Text)
	sections, err := json.Marshal(base.Sections)
	if err != nil {
		t.Fatal(err)
	}
	equal(t, `{"z":"updated","c":"third"}`, string(sections))
	tool := makeTool("old", func(context.Context, string, Arguments, func(ToolResult)) (ToolResult, error) {
		return TextResult("ok"), nil
	})
	history[0].ToolsAdded = []ToolSpec{tool.ToolSpec}
	tool.Name = "new"
	a := newAgent(t, Config{Messages: history, Stream: replies(t, answer("ok"))})
	if err := a.SetTools(toolbox(t, tool)); err != nil {
		t.Fatal(err)
	}
	patch := Message{Role: System, ToolsAdded: []ToolSpec{{Name: "phantom"}}}
	ms, err := a.Prompt(deadline(t), patch, UserMessage("new request"))
	if err != nil {
		t.Fatal(err)
	}
	equal(t, "new", ms[0].ToolsAdded[0].Name)
	equal(t, "old", ms[0].ToolsRemoved[0].Name)
	if err := a.Reset(); err != nil {
		t.Fatal(err)
	}
	got := a.State().Messages
	equal(t, 1, len(got))
	equal(t, "new", got[0].ToolsAdded[0].Name)
	equal(t, "base\n\npatch", got[0].Content[0].Text)
	equal(t, "phantom", patch.ToolsAdded[0].Name)
}

func TestStatelessStoreAndContinue(t *testing.T) {
	ctx := deadline(t)
	cfg := Config{SystemPrompt: "base", Stream: replies(t, answer("first"))}
	initial, err := RunLoop(ctx, cfg, []Message{UserMessage("one")}, Queues{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	blob, err := json.Marshal(initial)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(blob, &cfg.Messages); err != nil {
		t.Fatal(err)
	}
	cfg.Messages = append(cfg.Messages, UserMessage("two"))
	cfg.SystemPrompt = "unused after restore"
	cfg.Stream = func(_ context.Context, r Request, _ func(Update)) (Message, error) {
		equal(t, []string{"base", "one", "first", "two"}, texts(r.Messages))
		r.Messages[0].Content[0].Text = "private"
		return answer("second"), nil
	}
	continued, err := ContinueLoop(ctx, cfg, Queues{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	equal(t, []string{"second"}, texts(continued))
	equal(t, "base", cfg.Messages[0].Content[0].Text)
}

func TestContinuationOnFailureAndExplicitRequest(t *testing.T) {
	ctx := deadline(t)
	count := 0
	cfg := Config{Stream: replies(t, answer("one"), answer("two"))}
	cfg.Hooks.FinishTurn = func(context.Context, Turn) (Decision, error) {
		count++
		if count == 1 {
			return NextTurn, nil
		}
		return Automatic, nil
	}
	_, err := RunLoop(ctx, cfg, []Message{UserMessage("go")}, Queues{}, nil)
	if err != nil {
		t.Fatal(err)
	}
	equal(t, 2, count)

	count = 0
	cfg.Hooks.PrepareRequest = func(context.Context, *RequestContext) error { return errors.New("store unavailable") }
	added, err := RunLoop(ctx, cfg, []Message{UserMessage("go")}, Queues{}, nil)
	if err == nil {
		t.Fatal("missing preparation error")
	}
	equal(t, 1, count)
	equal(t, Failed, added[1].StopReason)
}

func TestWireValuesAndInvalidArguments(t *testing.T) {
	msg := Message{Role: ToolResultRole, Content: []Block{Text("")}}
	data, err := json.Marshal(msg)
	if err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{`"text":""`, `"isError":false`} {
		if !strings.Contains(string(data), want) {
			t.Fatal(string(data))
		}
	}
	tool := makeTool("x", func(context.Context, string, Arguments, func(ToolResult)) (ToolResult, error) {
		t.Fatal("executed invalid call")
		return ToolResult{}, nil
	})
	tool.Parameters = json.RawMessage(`{"type":"object"}`)
	c := call("c", "x")
	c.Arguments = json.RawMessage("{}")
	c.ArgumentsError = "malformed original JSON"
	r := RunToolCall(deadline(t), RequestContext{Tools: toolbox(t, tool)}, asks(c), c, Hooks{}, nil)
	equal(t, true, r.IsError)
	equal(t, c.ArgumentsError, r.Content[0].Text)
}
