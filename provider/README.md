# Gi model providers

The `github.com/slhmy/gi/provider` module supplies model adapters for Gi. It requires Go 1.26 or later. Applications that import only the core module can use Go 1.22.

## DeepSeek

```sh
go get github.com/slhmy/gi/provider/deepseek
```

Set `DEEPSEEK_API_KEY` in your environment. The zero-value client uses the official OpenAI Go SDK to call DeepSeek's public Chat Completions endpoint with the `deepseek-flash` model.

```go
cfg := gi.Config{
    Stream: deepseek.Client{}.Stream,
    Tools:  orderTools,
}
messages, err := gi.RunLoop(ctx, cfg,
    []gi.Message{gi.UserMessage("Has order 42 shipped?")}, gi.Queues{}, nil)
```

To try it from a checkout, run the following command in the repository root. The example gives the model a local order lookup tool and prints its streamed reply. Ctrl-C cancels the upstream request. [Example source](examples/deepseek/main.go)

```sh
cd provider
go run ./examples/deepseek
```

### Configuration

| Setting | Behavior |
| --- | --- |
| Model | Set `gi.Config.Model.ID` to select another model, such as `deepseek-v4-pro`. |
| Credentials | A key returned by `gi.Hooks.GetAPIKey` takes precedence over `deepseek.Client.APIKey`, followed by `DEEPSEEK_API_KEY`. The hook runs on each turn. |
| Thinking | Leave `gi.Config.ThinkingLevel` empty for the service default. Use `off` to disable thinking, or select `low`, `high`, or `max`. DeepSeek effort aliases are also accepted. |
| Output limit | Set `gi.Config.Options` to JSON such as `{"max_tokens":1024}` to limit a completion. |
| Network | Use an HTTPS `BaseURL` for a trusted DeepSeek gateway and `HTTPClient` to supply your application's transport. For local development the SDK also accepts HTTP on loopback and connects directly using its own transport. |

The adapter streams text, thinking, and tool argument fragments through Gi updates. It saves DeepSeek thinking blocks in the transcript and replays them during tool use. User messages can include inline images for vision-capable models. Tool results currently accept text blocks. [Thinking and tool calls](https://api-docs.deepseek.com/guides/thinking_mode/) · [Image inputs](https://api-docs.deepseek.com/guides/vision/)

`Message.Usage` contains the provider's original usage JSON, including cache token counts when available. Use `errors.As` with `*deepseek.APIError` to inspect an HTTP status such as 429. On cancellation or a broken connection, `gi.RunLoop` returns the partial transcript and an error. A tool turn requires an explicit upstream `tool_calls` finish reason before Gi can execute the calls.

### Tests

Run `go test -race ./...` and `go vet ./...` from this directory. The tests use a local HTTP server and exercise the same streaming client as the example.
