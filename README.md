# gi

`gi` 是面向 Go 服务的 Agent 内核。它把消息发给模型，消费流式响应，执行模型请求的工具，再把结果带入下一轮。业务系统提供模型、工具和会话存储。订单查询、客服和 coding agent 可以共用同一个循环。

实现对照 Pi `packages/agent` 的提交 `800bd827`。测试中的五组事件轨迹由上游发行包 `@earendil-works/pi-agent-core@1.8.0` 实际运行生成。[Pi 参考源码](https://github.com/earendil-works/pi/tree/800bd82733d8ef7bbface0d9dc687b9bb857af19/packages/agent)

## 选用入口

| 入口 | 适用场景 | 历史与并发 |
| --- | --- | --- |
| `gi.New` → `Agent.Prompt` / `Continue` | 长连接或由一个进程管理的会话 | 每个实例持有一份历史。同一实例只接受一个活动运行，重入返回 `gi.ErrBusy` |
| `gi.RunLoop` / `gi.ContinueLoop` | HTTP 请求、后台作业、已有会话存储的服务 | 传入已提交的 `Config.Messages`，返回本次新增消息。调用方负责同一会话的串行化或版本检查 |
| `gi.RunToolCall` | 业务代码或一个工具需要调用另一个工具 | 复用相同的参数校验和执行钩子，由调用方决定如何记录结果 |

## 运行订单查询示例

需要 Go 1.22 或更高版本。在仓库根目录运行以下命令，可执行一次完整的“提问 → 查订单 → 模型读取工具结果 → 回答”。示例使用确定性的本地模型适配器。

```sh
go test -run '^ExampleRunLoop$' -v
```

完整示例见 [example_test.go](example_test.go)。已有 Go 服务可以这样调用，其中 `streamModel` 为业务提供的 `gi.StreamFunc`，`orderTools` 是通过 `gi.NewTools` 编译的工具集合。

```go
cfg := gi.Config{
    Stream:       streamModel,
    Tools:        orderTools,
    SystemPrompt: "帮助客户查询订单状态。",
    Messages:     history,
    SessionID:    sessionID,
}
added, runErr := gi.RunLoop(r.Context(), cfg,
    []gi.Message{gi.UserMessage("订单 42 发货了吗？")},
    gi.Queues{}, onEvent)
```

`added` 可直接追加到原有历史。新会话的首批记录包含系统提示和工具声明。模型错误或取消也可能产生需要保存的消息，因此同时检查 `added` 和 `runErr`。工具可能已经产生业务副作用，重试策略由工具实现与存储层共同决定。

对于由进程管理的会话，可用 `a.Subscribe(onEvent)` 接收事件，`a.Steer(...)` 在当前轮结束时插入输入，`a.FollowUp(...)` 在循环原本要停止时追加输入。两类队列分别支持逐条和整批消费。空历史或只有系统消息时，`Continue` 返回 `ErrNoInput` 并保留队列。已有 assistant 尾消息时，`Agent.Continue` 优先使用排队的 steering，其次使用 follow-up。

## 工具、事件和取消

- 工具注册时编译 JSON Schema，调用时先运行 `PrepareArguments`，再校验参数，随后进入 `BeforeToolCall`。业务工具通过 Go 的 `error` 报告失败，错误会作为对应调用的工具结果进入下一轮。JSON 数字以 `json.Number` 交给工具。
- 默认按模型顺序完成工具预检，再并行执行。订阅者按实际完成顺序收到 `tool_execution_end`，历史和 `turn_end` 中的结果保持模型调用顺序。批次中任意工具指定 `Sequential`，整批就逐个执行。输出因长度限制被截断时，循环会为每个工具调用记录错误。
- `AfterToolCall` 可以直接修改最终结果。替换文本时，同时更新与它相关的 `StructuredContent`。只有整批结果都标记 `Terminate` 才跳过自动工具后续轮。排队输入和 `FinishTurn` 仍可发起下一轮。
- 同一运行的订阅回调串行执行，按注册顺序返回，事件视为只读。回调可读取 `State()`、排队或调用 `Abort()`。在回调外使用 `WaitForIdle`，它会等到最后一个 `agent_end` 回调返回。慢订阅者会使生产者等待。
- 把请求的 `context.Context` 传给循环，模型适配器和工具应把它传给下游 I/O。取消是协作式的，正在执行的工具返回后才会结算该批。并行工具及其执行后钩子可能在不同 goroutine 运行。
- `PrepareRequest` 在每次模型请求前运行，其后依次执行上下文变换、模型消息转换和凭证解析。`FinishTurn` 在工具结果提交后、`turn_end` 前运行，可选择结束、按默认规则调度，或确保再调用一次模型。`PrepareNextTurn` 可在两轮之间重新加载历史、切换模型或更换工具集。

## 模型接入

`StreamFunc` 接收单轮的请求快照，用 `update(gi.Update{...})` 发布增量和当前 assistant 消息，最后返回完整消息或错误。只返回最终消息的适配器也能运行。每次运行显式绑定适配器，方便同一服务使用不同模型与凭证。供应商 SDK、凭证管理和模型目录由宿主选择。

已有 Pi 流式代理时，可把 `proxy.Client{Endpoint: proxyURL + "/api/stream", Token: getProxyToken}.Stream` 传给 `Config.Stream`。`Model.Definition` 接收代理需要的完整模型描述。代理客户端支持文本、thinking、工具参数增量、签名、用量及终止原因。增量工具参数的原始片段在 `Update.Delta`，可解析的完整参数出现在 `Block.Arguments`，以 `toolcall_end` 为准。代理使用独立的 bearer token。

## 验证

```sh
go test ./...
go test -race ./...
go vet ./...
```

[参考轨迹](testdata/pi/traces.json)覆盖并行、强制串行、整批提前终止、输出截断和队列调度。[对照测试](parity_test.go)分别比较生命周期事件、每次请求携带的消息角色和工具调用标识、最终历史。日常 Go 测试可直接读取轨迹。更新上游时，可把[生成脚本](testdata/pi/generate.mjs)放到安装了对应版本 Pi 的 Node 项目内运行，重新取得参考值。代理测试使用本地 HTTP 服务模拟分片、断流和取消。

当前模块路径为 `gi`。另一个本地 Go 项目可用 `go mod edit -require=gi@v0.0.0 -replace=gi=../gi` 指向这个仓库，然后在引入 `gi` 后执行 `go mod tidy`。
