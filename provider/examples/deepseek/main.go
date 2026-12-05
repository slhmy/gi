// Command deepseek runs a two-turn order lookup against the DeepSeek API.
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"os"
	"os/signal"
	"time"

	"github.com/slhmy/gi"
	"github.com/slhmy/gi/provider/deepseek"
)

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	ctx, cancel := context.WithTimeout(ctx, 2*time.Minute)
	defer cancel()

	tools, err := gi.NewTools(gi.Tool{
		ToolSpec: gi.ToolSpec{
			Name: "order_status", Description: "Look up the current status of an order by ID.",
			Parameters: json.RawMessage(`{"type":"object","properties":{"id":{"type":"string"}},"required":["id"]}`),
		},
		Execute: func(_ context.Context, _ string, args gi.Arguments, _ func(gi.ToolResult)) (gi.ToolResult, error) {
			if args["id"] != "42" {
				return gi.ToolResult{}, fmt.Errorf("unknown order %v", args["id"])
			}
			return gi.TextResult("Order 42 shipped on Monday."), nil
		},
	})
	if err != nil {
		return err
	}
	cfg := gi.Config{
		Stream: deepseek.Client{}.Stream, Tools: tools,
		SystemPrompt: "Use order_status to answer questions about an order. Answer in one sentence.",
	}
	_, err = gi.RunLoop(ctx, cfg, []gi.Message{gi.UserMessage("Has order 42 shipped?")}, gi.Queues{},
		func(_ context.Context, e gi.Event) {
			if e.Type == gi.MessageUpdate && e.Update.Type == "text_delta" {
				fmt.Print(e.Update.Delta)
			}
		})
	fmt.Println()
	return err
}
