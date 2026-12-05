package gi_test

import (
	"context"
	"encoding/json"
	"fmt"
	"log"

	"github.com/slhmy/gi"
)

// A support service supplies its existing order lookup and its model adapter.
// This deterministic adapter keeps the example executable without credentials.
func ExampleRunLoop() {
	lookup := gi.Tool{
		ToolSpec: gi.ToolSpec{
			Name:        "order_status",
			Description: "Look up an order by ID",
			Parameters:  json.RawMessage(`{"type":"object","properties":{"id":{"type":"string"}},"required":["id"]}`),
		},
		Execute: func(ctx context.Context, callID string, args gi.Arguments, progress func(gi.ToolResult)) (gi.ToolResult, error) {
			return gi.TextResult(fmt.Sprintf("Order %s has shipped.", args["id"])), nil
		},
	}
	tools, err := gi.NewTools(lookup)
	if err != nil {
		log.Fatal(err)
	}
	model := func(ctx context.Context, r gi.Request, update func(gi.Update)) (gi.Message, error) {
		last := r.Messages[len(r.Messages)-1]
		if last.Role == gi.ToolResultRole {
			return gi.Message{Role: gi.Assistant, Content: last.Content, StopReason: gi.Stop}, nil
		}
		return gi.Message{
			Role: gi.Assistant, StopReason: gi.ToolUse,
			Content: []gi.Block{{Type: "toolCall", Name: "order_status", ID: "call-1", Arguments: json.RawMessage(`{"id":"42"}`)}},
		}, nil
	}
	cfg := gi.Config{Stream: model, Tools: tools, SystemPrompt: "Help customers track their orders."}
	// In a request handler, pass r.Context() and load cfg.Messages from storage.
	added, err := gi.RunLoop(context.Background(), cfg, []gi.Message{gi.UserMessage("Where is order 42?")}, gi.Queues{}, nil)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(added[len(added)-1].Content[0].Text)
	// Output: Order 42 has shipped.
}
