package gi

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"sync"
	"time"

	"github.com/santhosh-tekuri/jsonschema/v5"
)

type ToolSpec struct {
	Name                string          `json:"name"`
	Description         string          `json:"description"`
	Parameters          json.RawMessage `json:"parameters"`
	ConstrainedSampling json.RawMessage `json:"constrainedSampling,omitempty"`
}
type ToolRef struct {
	Name string `json:"name"`
}

// Arguments contains schema-validated JSON values. Numbers use json.Number
// to preserve integer precision. A before hook can edit this map in place.
type Arguments map[string]any

type Tool struct {
	ToolSpec
	Mode             ExecutionMode
	PrepareArguments func(json.RawMessage) (json.RawMessage, error)
	Execute          func(context.Context, string, Arguments, func(ToolResult)) (ToolResult, error)
}

type ToolResult struct {
	Content           []Block         `json:"content"`
	Details           json.RawMessage `json:"details,omitempty"`
	StructuredContent json.RawMessage `json:"structuredContent,omitempty"`
	Usage             json.RawMessage `json:"usage,omitempty"`
	IsError           bool            `json:"isError,omitempty"`
	Terminate         bool            `json:"terminate,omitempty"`
	DurationMS        *int64          `json:"durationMs,omitempty"`
}

func TextResult(s string) ToolResult { return ToolResult{Content: []Block{Text(s)}} }

func (r ToolResult) clone() ToolResult {
	r.Content = cloneBlocks(r.Content)
	r.Details, r.StructuredContent, r.Usage = slices.Clone(r.Details), slices.Clone(r.StructuredContent), slices.Clone(r.Usage)
	if r.DurationMS != nil {
		d := *r.DurationMS
		r.DurationMS = &d
	}
	return r
}
func failedTool(err error) ToolResult {
	r := TextResult(err.Error())
	r.IsError = true
	return r
}

type compiledTool struct {
	Tool
	schema *jsonschema.Schema
}

// ToolSet is an immutable registry. It can be shared by multiple sessions.
// Schemas are compiled during construction; local JSON Schema references work.
type ToolSet struct {
	entries map[string]*compiledTool
	specs   []ToolSpec
}

func NewTools(tools ...Tool) (*ToolSet, error) {
	set := &ToolSet{entries: make(map[string]*compiledTool, len(tools))}
	for _, t := range tools {
		if t.Name == "" || t.Execute == nil {
			return nil, errors.New("gi: tool needs a name and Execute")
		}
		if _, ok := set.entries[t.Name]; ok {
			return nil, fmt.Errorf("gi: duplicate tool %q", t.Name)
		}
		if t.Mode != "" && t.Mode != Parallel && t.Mode != Sequential {
			return nil, fmt.Errorf("gi: invalid execution mode for %q", t.Name)
		}
		t.Parameters = slices.Clone(t.Parameters)
		t.ConstrainedSampling = slices.Clone(t.ConstrainedSampling)
		c := jsonschema.NewCompiler()
		c.LoadURL = func(url string) (io.ReadCloser, error) {
			return nil, fmt.Errorf("external schema reference %q needs a bundled definition", url)
		}
		const location = "https://gi.invalid/parameters.json"
		if err := c.AddResource(location, bytes.NewReader(t.Parameters)); err != nil {
			return nil, fmt.Errorf("tool %s: %w", t.Name, err)
		}
		s, err := c.Compile(location)
		if err != nil {
			return nil, fmt.Errorf("tool %s: %w", t.Name, err)
		}
		set.entries[t.Name] = &compiledTool{Tool: t, schema: s}
		set.specs = append(set.specs, t.ToolSpec)
	}
	return set, nil
}

func cloneSpecs(src []ToolSpec) []ToolSpec {
	dst := slices.Clone(src)
	for i := range dst {
		dst[i].Parameters = slices.Clone(dst[i].Parameters)
		dst[i].ConstrainedSampling = slices.Clone(dst[i].ConstrainedSampling)
	}
	return dst
}

func (t *ToolSet) Specs() []ToolSpec {
	if t == nil {
		return nil
	}
	return cloneSpecs(t.specs)
}
func (t *ToolSet) find(name string) *compiledTool {
	if t == nil {
		return nil
	}
	return t.entries[name]
}

// ToolInput provides read-only transcript and call snapshots. BeforeToolCall may
// edit Args for execution. AfterToolCall may run concurrently for different calls.
type ToolInput struct {
	Call      Block
	Assistant Message
	Context   RequestContext
	Args      Arguments
}

type BlockCall struct {
	Reason    string
	Terminate bool
}

type invocation struct {
	tool  *compiledTool
	input ToolInput
}

// prepare runs in model order before any parallel worker starts.
func prepare(ctx context.Context, rc RequestContext, msg Message, call Block, hooks Hooks) (prepared invocation, immediate *ToolResult) {
	defer func() {
		if reason := recover(); reason != nil {
			r := failedTool(fmt.Errorf("tool %q preflight panicked: %v", call.Name, reason))
			immediate = &r
		}
	}()

	job := invocation{tool: rc.Tools.find(call.Name), input: ToolInput{Call: call, Assistant: msg, Context: rc}}
	fail := func(err error) (invocation, *ToolResult) { r := failedTool(err); return job, &r }
	if err := ctx.Err(); err != nil {
		return fail(err)
	}
	if job.tool == nil {
		return fail(fmt.Errorf("unknown tool %q", call.Name))
	}
	if call.ArgumentsError != "" {
		return fail(errors.New(call.ArgumentsError))
	}
	raw := slices.Clone(call.Arguments)
	if job.tool.PrepareArguments != nil {
		var err error
		raw, err = job.tool.PrepareArguments(raw)
		if err != nil {
			return fail(err)
		}
	}
	if !json.Valid(raw) {
		return fail(errors.New("tool arguments must be valid JSON"))
	}
	d := json.NewDecoder(bytes.NewReader(raw))
	d.UseNumber()
	var args map[string]any
	if err := d.Decode(&args); err != nil {
		return fail(err)
	}
	if args == nil {
		return fail(errors.New("tool arguments must be an object"))
	}
	if err := job.tool.schema.Validate(args); err != nil {
		return fail(err)
	}
	job.input.Args = args
	if hooks.BeforeToolCall != nil {
		block, err := hooks.BeforeToolCall(ctx, job.input)
		if err != nil {
			return fail(err)
		}
		if err := ctx.Err(); err != nil {
			return fail(err)
		}
		if block != nil {
			reason := block.Reason
			if reason == "" {
				reason = "tool call was blocked"
			}
			r := failedTool(errors.New(reason))
			r.Terminate = block.Terminate
			return job, &r
		}
	}
	return job, nil
}

func (j invocation) run(ctx context.Context, hooks Hooks, update func(ToolResult)) (final ToolResult) {
	defer func() {
		if reason := recover(); reason != nil {
			final = failedTool(fmt.Errorf("tool %q panicked: %v", j.tool.Name, reason))
		}
	}()

	if err := ctx.Err(); err != nil {
		return failedTool(err)
	}
	// A tool can publish from another goroutine. Close the gate before the end
	// event and let an in-flight update finish before releasing the caller.
	var mu sync.Mutex
	open := true
	progress := func(r ToolResult) {
		mu.Lock()
		defer mu.Unlock()
		if open && update != nil {
			update(r.clone())
		}
	}
	start := time.Now()
	result, err := func() (ToolResult, error) {
		defer func() { mu.Lock(); open = false; mu.Unlock() }()
		return j.tool.Execute(ctx, j.input.Call.ID, j.input.Args, progress)
	}()
	duration := time.Since(start).Milliseconds()
	if err != nil {
		result = failedTool(err)
	}
	if hooks.AfterToolCall != nil {
		if err := hooks.AfterToolCall(ctx, j.input, &result); err != nil {
			result = failedTool(err)
		}
	}
	if result.Content == nil {
		result.Content = []Block{}
	}
	result.DurationMS = &duration
	return result.clone()
}

// RunToolCall applies the same validation and hooks used for model-initiated
// calls. Nested tools can call it without emitting outer session events.
func RunToolCall(ctx context.Context, rc RequestContext, msg Message, call Block, hooks Hooks, update func(ToolResult)) ToolResult {
	job, r := prepare(ctx, rc, msg, call, hooks)
	if r != nil {
		return *r
	}
	return job.run(ctx, hooks, update)
}
