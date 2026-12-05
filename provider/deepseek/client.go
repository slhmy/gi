// Package deepseek connects Gi to the DeepSeek Chat Completions API.
package deepseek

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"net/http"
	"os"
	"time"

	"charm.land/fantasy"
	"charm.land/fantasy/providers/openai"
	"charm.land/fantasy/providers/openaicompat"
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
		update:        update,
		tools:         make(map[string]*toolInput),
		toolPositions: make(map[string]int64),
		waiting:       make(map[int64][]fantasy.StreamPart),
	}
	if err := ctx.Err(); err != nil {
		return s.message, err
	}
	key := cmp.Or(r.APIKey, c.APIKey, os.Getenv("DEEPSEEK_API_KEY"))
	if key == "" {
		return s.message, errors.New("deepseek: set DEEPSEEK_API_KEY or supply an API key")
	}
	call, err := prepare(r)
	if err != nil {
		return s.message, err
	}
	provider, err := openaicompat.New(
		openaicompat.WithBaseURL(cmp.Or(c.BaseURL, "https://api.deepseek.com")),
		openaicompat.WithAPIKey(key),
		openaicompat.WithHTTPClient(transport{cmp.Or(c.HTTPClient, http.DefaultClient), key}),
		openaicompat.WithLanguageModelOptions(openai.WithLanguageModelStreamUsageFunc(s.observeChunk)),
	)
	if err != nil {
		return s.message, err
	}
	// Release the upstream request even when a malformed event ends iteration early.
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	model, err := provider.LanguageModel(ctx, s.message.Model)
	if err != nil {
		return s.message, err
	}
	stream, err := model.Stream(ctx, call)
	if err != nil {
		return s.message, err
	}
	err = s.consume(ctx, stream)
	if ctx.Err() != nil {
		return s.message, ctx.Err()
	}
	// The SDK error may retain a full HTTP request. Expose the status and
	// server message so callers can handle failures without retaining headers.
	var upstream *fantasy.ProviderError
	if errors.As(err, &upstream) && (upstream.StatusCode != 0 || len(upstream.ResponseBody) != 0) {
		err = &APIError{StatusCode: upstream.StatusCode, Message: upstream.Message}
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

// The compatible SDK also reads OPENAI_CUSTOM_HEADERS and organization
// settings. Forward only headers owned by this provider to the HTTP client.
type transport struct {
	client *http.Client
	key    string
}

func (t transport) Do(r *http.Request) (*http.Response, error) {
	req := r.Clone(r.Context())
	req.Header = make(http.Header)
	req.Header.Set("Authorization", "Bearer "+t.key)
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "text/event-stream")
	req.Header.Set("User-Agent", "gi-deepseek")
	return t.client.Do(req)
}
