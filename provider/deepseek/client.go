// Package deepseek connects Gi to the DeepSeek Chat Completions API.
package deepseek

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"os"
	"strings"
	"time"

	"github.com/openai/openai-go/v4"
	"github.com/openai/openai-go/v4/option"
	"github.com/openai/openai-go/v4/packages/ssestream"
	"github.com/slhmy/gi"
)

// DefaultModel is used when the turn has no model ID.
const DefaultModel = "deepseek-flash"

// Client configures a DeepSeek stream. Its zero value reads DEEPSEEK_API_KEY
// and calls the public endpoint. A configured client can be shared by sessions.
type Client struct {
	APIKey     string `json:"-"`
	BaseURL    string
	HTTPClient *http.Client
}

// Stream implements gi.StreamFunc. A per-turn key from gi.Hooks.GetAPIKey
// takes precedence over APIKey, then DEEPSEEK_API_KEY.
func (c Client) Stream(ctx context.Context, r gi.Request, update func(gi.Update)) (gi.Message, error) {
	s := response{
		message: gi.Message{
			Role:                  gi.Assistant,
			Provider:              "deepseek",
			API:                   "chat-completions",
			Model:                 cmp.Or(r.Model.ID, DefaultModel),
			Timestamp:             time.Now().UnixMilli(),
			ThinkingLevel:         r.ThinkingLevel,
			ProviderThinkingLevel: effectiveEffort(r.ThinkingLevel),
		},
		update:  update,
		tools:   make(map[int64]*toolInput),
		toolIDs: make(map[string]bool),
	}
	if err := ctx.Err(); err != nil {
		return s.message, err
	}
	key := cmp.Or(r.APIKey, c.APIKey, os.Getenv("DEEPSEEK_API_KEY"))
	if key == "" {
		return s.message, errors.New("deepseek: set DEEPSEEK_API_KEY or supply an API key")
	}
	params, err := prepare(r)
	if err != nil {
		return s.message, err
	}
	params.Model = s.message.Model
	options := []option.RequestOption{
		option.WithBaseURL(cmp.Or(c.BaseURL, "https://api.deepseek.com")),
		option.WithAPIKey(key),
		option.WithHTTPClient(cmp.Or(c.HTTPClient, http.DefaultClient)),
		option.WithMaxRetries(0),
		option.WithHeader("Accept", "text/event-stream"),
		option.WithHeader("User-Agent", "gi-deepseek"),
	}
	if strings.HasPrefix(c.BaseURL, "http://") {
		// The SDK limits plaintext credentials to direct loopback connections.
		options = append(options, option.WithUnsafeAllowHTTP())
	}
	// Construct the service directly to keep ambient OPENAI_* credentials
	// and custom headers out of DeepSeek requests.
	service := openai.NewChatCompletionService(options...)
	stream := service.NewStreaming(ctx, params)
	defer stream.Close()
	err = s.consume(ctx, stream)
	if ctx.Err() != nil {
		return s.message, ctx.Err()
	}
	return s.message, err
}

// APIError describes an HTTP or in-stream error reported by DeepSeek.
// StatusCode is zero for errors delivered inside a successful HTTP stream.
type APIError struct {
	StatusCode int
	Message    string
}

func (e *APIError) Error() string {
	if e.StatusCode == 0 {
		return "deepseek: " + e.Message
	}
	return fmt.Sprintf("deepseek: HTTP %d: %s", e.StatusCode, e.Message)
}

// Expose the status and server message without retaining request headers.
func streamError(err error) error {
	var httpErr *openai.Error
	if errors.As(err, &httpErr) {
		return &APIError{StatusCode: httpErr.StatusCode, Message: cmp.Or(httpErr.Message, http.StatusText(httpErr.StatusCode))}
	}
	var eventErr *ssestream.StreamError
	if errors.As(err, &eventErr) {
		var body struct{ Error struct{ Message string } }
		_ = json.Unmarshal(eventErr.Event.Data, &body)
		return &APIError{Message: cmp.Or(body.Error.Message, eventErr.Message)}
	}
	return fmt.Errorf("deepseek: %w", err)
}
