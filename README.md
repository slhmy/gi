# Gi

Gi is a Go library for building applications that use models and tools. Supply a model adapter and a set of Go functions as tools. Gi streams the model's response, executes the tools it requests, and feeds their results into the next turn. Your application owns the user interface and chooses where conversation history lives.

Gi is inspired by [Pi](https://github.com/earendil-works/pi) and it does follow almost the same philosophy because Pi is in a great shape and it's a great reference for every agentic application.

## Why Gi

Currently most of the agent loop is implemented in Node.js, it's making sense since everyone has a Node.js server and most of the harness things are written in Node.js. While on the other hand, if we just think about the core loop, every language can do that, and I see huge potential in Go for building agentic applications (both in server and command line).

In 2026, client side agents are over-digged that took a lot of attention and leave other kind of agents unnoticed. But actually, with the core loop, agents can be everywhere(in server, workflows etc.), in this point of view, I think Go is a great language for building agentic applications.

## Install and try it

From a Go module using Go 1.22 or later, install Gi and run the order lookup example.

```sh
go get github.com/slhmy/gi
go test github.com/slhmy/gi -run '^ExampleRunLoop$' -v
```

The example uses a local model adapter to request an order lookup, read its result, and reply `Order 42 has shipped.` Import `"github.com/slhmy/gi"` to use the same loop in your application. [Runnable example](example_test.go)

## Choose how to run a conversation

| Host | Entry point | Integration |
| --- | --- | --- |
| CLI or terminal UI | `gi.New` and `Agent.Prompt` | Keep an agent for the session. Pass each line of input to `Prompt` and render streaming events with `Subscribe`. |
| Go backend for a web UI | `gi.RunLoop` | Load the transcript for the request, pass the HTTP request context to the loop, and send events to the client. Append the returned messages to the transcript. |
| Background job or container worker | `gi.RunLoop` or `gi.ContinueLoop` | Pass the job context so calls honor its deadline. Use `ContinueLoop` when the latest input or tool result is already in the stored transcript. |

An `Agent` owns its transcript and allows one active run. An overlapping run returns `gi.ErrBusy`. With a caller-owned transcript, the host serializes runs for each session or checks the transcript version when saving. To call a single tool from application code or another tool, use `gi.RunToolCall`. It applies the same validation and hooks as a model-initiated call.

For example, a terminal application can route text deltas to its output and cancel the context when the user interrupts the command.

```go
func prompt(ctx context.Context, agent *gi.Agent, out io.Writer, input string) error {
    unsubscribe := agent.Subscribe(func(_ context.Context, event gi.Event) {
        if event.Type == gi.MessageUpdate && event.Update.Type == "text_delta" {
            fmt.Fprint(out, event.Update.Delta)
        }
    })
    defer unsubscribe()

    _, err := agent.Prompt(ctx, gi.UserMessage(input))
    return err
}
```

In an HTTP handler, pass the request context to `gi.RunLoop` so cancellation reaches the model and tools. Here, `streamModel` is the application's `gi.StreamFunc`, and `orderTools` is a tool set built with `gi.NewTools`.

```go
cfg := gi.Config{
    Stream:       streamModel,
    Tools:        orderTools,
    SystemPrompt: "Help customers track their orders.",
    Messages:     history,
    SessionID:    sessionID,
}
added, runErr := gi.RunLoop(r.Context(), cfg,
    []gi.Message{gi.UserMessage("Has order 42 shipped?")},
    gi.Queues{}, onEvent)
```

Append `added` to the stored transcript. For a new session, the first batch includes the configured system prompt and tool declarations. Check both `added` and `runErr` because a model failure or cancellation can still produce messages worth saving. When retrying, account for side effects a tool may already have performed.

For an in-memory session, call `a.Subscribe(onEvent)` to receive events. Use `a.Steer(...)` to inject input after the current turn, or `a.FollowUp(...)` to queue input for when the loop would otherwise stop. Each queue can deliver one message at a time or a whole batch. If the transcript is empty or contains only system messages, `Agent.Continue` returns `ErrNoInput` and leaves both queues intact. If the last message is from the assistant, `Agent.Continue` uses queued steering input first, then falls back to follow-up input.

## Tools, events, and cancellation

- **Argument validation.** Tool registration compiles the JSON Schema. For each call, the loop runs `PrepareArguments`, validates the arguments, then invokes `BeforeToolCall`. Tools receive JSON numbers as `json.Number`. If a tool returns a Go error, the loop records it as that call's result for the next model turn.
- **Execution order.** By default, the loop prepares calls in the order the model issued them, then runs them in parallel. Subscribers receive `tool_execution_end` events in completion order. The transcript and `turn_end` list results in the model's original order. If any tool in a batch specifies `Sequential`, the whole batch runs sequentially. If the model hits its output length limit, the loop records an error for each requested tool call and skips execution.
- **Tool results.** `AfterToolCall` can modify the final result. When replacing text, update any corresponding `StructuredContent`. The loop skips the automatic follow-up model call when every result in the batch sets `Terminate`. Queued input or a `FinishTurn` decision can still start another turn.
- **Subscribers.** A run invokes subscription callbacks serially in registration order. Treat events as read-only. A callback can inspect `State()`, enqueue input, or call `Abort()`. Call `WaitForIdle` outside callbacks. It waits for the last `agent_end` callback to return. A slow subscriber makes the event producer wait.
- **Cancellation.** Pass the request's `context.Context` to the loop and propagate it to I/O in model adapters and tools. Cancellation is cooperative. The batch settles once running tools return. Parallel tools and their `AfterToolCall` hooks can run in different goroutines.
- **Turn hooks.** Before each model request, the loop runs `PrepareRequest`, transforms the context, converts messages for the model, and resolves credentials. After committing tool results and before emitting `turn_end`, it runs `FinishTurn`. The hook can end the run, use the default scheduling rules, or request one more model call. Between turns, `PrepareNextTurn` can reload history, switch models, or replace the tool set.

## Model adapters

A `StreamFunc` receives a snapshot of the request for one turn. It can call `update(gi.Update{...})` with a delta and the current assistant message, then return the final message or an error. An adapter can also return the final message directly. Each run takes an explicit adapter, so one service can use different models and credentials across sessions. The host chooses the provider SDK, credential management, and model catalog.

For DeepSeek, import `github.com/slhmy/gi/provider/deepseek`, set `DEEPSEEK_API_KEY`, and use `gi.Config{Stream: deepseek.Client{}.Stream}`. The optional provider module requires Go 1.27.4. It includes a runnable order lookup example. [DeepSeek setup and example](provider/README.md)

For an existing Pi streaming proxy, set `Config.Stream` to `proxy.Client{Endpoint: proxyURL + "/api/stream", Token: getProxyToken}.Stream`. Supply the full model descriptor in `Model.Definition` if the proxy needs it. The client handles text, thinking, tool argument deltas, signatures, usage, and stop reasons. `Update.Delta` carries raw argument fragments. `Block.Arguments` contains complete arguments once they can be parsed, and `toolcall_end` supplies the final values. The proxy uses its own bearer token.

## Tests

```sh
go test ./...
go test -race ./...
go vet ./...
```

The tests cover tool completion and transcript ordering, queue scheduling, cancellation, and transcript recovery. Proxy tests use a local HTTP server to exercise streamed fragments and interrupted connections.

## Origins and compatibility

Gi's initial loop behavior was based on Pi's `packages/agent` at commit `800bd827`. The optional `proxy` package implements Pi's streaming protocol. [Upstream source](https://github.com/earendil-works/pi/tree/800bd82733d8ef7bbface0d9dc687b9bb857af19/packages/agent) · [License](LICENSE)

Five reference traces were recorded with `@earendil-works/pi-agent-core@1.8.0`. They cover parallel execution, forced sequential execution, early termination of a tool batch, truncated output, and queue scheduling. The Go tests compare lifecycle events, message roles and tool call IDs in each request, and final history. To regenerate the traces, run the generator in a Node project with the matching Pi package installed. [Reference traces](testdata/pi/traces.json) · [Parity tests](parity_test.go) · [Trace generator](testdata/pi/generate.mjs)
