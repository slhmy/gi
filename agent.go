package gi

import (
	"context"
	"errors"
	"slices"
	"sync"
)

// State is an independent snapshot and can be inspected during callbacks.
type State struct {
	Messages         []Message
	Model            Model
	ThinkingLevel    string
	Tools            *ToolSet
	Running          bool
	StreamingMessage *Message
	PendingToolCalls []string
	ErrorMessage     string
}

type queued struct {
	mode     QueueMode
	messages []Message
}

func (q *queued) peek() []Message {
	if q.mode != All && len(q.messages) > 0 {
		return q.messages[:1]
	}
	return q.messages
}
func (q *queued) take() []Message {
	batch := slices.Clone(q.peek())
	q.messages = slices.Delete(q.messages, 0, len(batch))
	return batch
}

type subscription struct {
	id   uint64
	sink Sink
}

// Agent manages one conversation. Its public methods are safe to call from
// different goroutines. In particular, callbacks may enqueue, abort, or inspect.
type Agent struct {
	mu                 sync.Mutex
	cfg                Config
	rc                 RequestContext
	steering, followUp queued
	listeners          []subscription
	nextID             uint64
	cancel             context.CancelFunc
	done               chan struct{}
	partial            *Message
	pending            []string
	lastError          string
}

func New(cfg Config) (*Agent, error) {
	if err := cfg.check(); err != nil {
		return nil, err
	}
	rc := baseContext(cfg)
	if len(rc.Messages) == 0 || rc.Messages[0].Role != System {
		if m := initialSystem(cfg); m != nil {
			rc.Messages = append([]Message{*m}, rc.Messages...)
		}
	}
	cfg.Messages = nil
	cfg.Options = slices.Clone(cfg.Options)
	return &Agent{cfg: cfg, rc: rc, steering: queued{mode: cfg.SteeringMode}, followUp: queued{mode: cfg.FollowUpMode}}, nil
}

func (a *Agent) State() State {
	a.mu.Lock()
	defer a.mu.Unlock()
	rc := a.rc.clone()
	s := State{
		Messages: rc.Messages, Model: rc.Model, ThinkingLevel: rc.ThinkingLevel, Tools: rc.Tools,
		Running: a.done != nil, PendingToolCalls: slices.Clone(a.pending), ErrorMessage: a.lastError,
	}
	if a.partial != nil {
		m := a.partial.clone()
		s.StreamingMessage = &m
	}
	return s
}

func (a *Agent) Subscribe(sink Sink) func() {
	if sink == nil {
		return func() {}
	}
	a.mu.Lock()
	id := a.nextID
	a.nextID++
	a.listeners = append(a.listeners, subscription{id, sink})
	a.mu.Unlock()
	return func() {
		a.mu.Lock()
		defer a.mu.Unlock()
		a.listeners = slices.DeleteFunc(a.listeners, func(s subscription) bool { return s.id == id })
	}
}

// Prompt accepts user text, images, custom roles or a batch as messages.
func (a *Agent) Prompt(ctx context.Context, input ...Message) ([]Message, error) {
	if len(input) == 0 {
		return nil, ErrNoInput
	}
	return a.start(ctx, input, false)
}

func (a *Agent) Continue(ctx context.Context) ([]Message, error) { return a.start(ctx, nil, true) }

func (a *Agent) start(ctx context.Context, input []Message, resume bool) (msgs []Message, err error) {
	a.mu.Lock()
	if a.done != nil {
		a.mu.Unlock()
		return nil, ErrBusy
	}
	skip := false
	if resume {
		err = continuable(a.rc.Messages)
		if errors.Is(err, ErrAssistantTail) {
			input = a.steering.take()
			if len(input) > 0 {
				skip = true
			} else {
				input = a.followUp.take()
			}
			if len(input) > 0 {
				err = nil
			}
		}
		if err != nil {
			a.mu.Unlock()
			return nil, err
		}
	}
	ctx, cancel := context.WithCancel(ctx)
	a.cancel = cancel
	a.done = make(chan struct{})
	a.lastError = ""
	rc := a.rc.clone()
	a.mu.Unlock()

	defer func() {
		cancel()
		a.mu.Lock()
		if err != nil {
			a.lastError = err.Error()
		}
		a.cancel = nil
		a.partial = nil
		a.pending = nil
		close(a.done)
		a.done = nil
		a.mu.Unlock()
	}()
	q := Queues{
		Steering: func() []Message { a.mu.Lock(); defer a.mu.Unlock(); return a.steering.take() },
		FollowUp: func() []Message { a.mu.Lock(); defer a.mu.Unlock(); return a.followUp.take() },
	}
	return run(ctx, a.cfg, rc, input, q, a.process, skip)
}

func (a *Agent) process(ctx context.Context, e Event) {
	a.mu.Lock()
	switch e.Type {
	case MessageStart, MessageUpdate:
		a.partial = e.Message
	case MessageEnd:
		a.partial = nil
		a.rc.Messages = append(a.rc.Messages, e.Message.clone())
	case ToolStart:
		a.pending = append(a.pending, e.ToolCallID)
	case ToolEnd:
		a.pending = slices.DeleteFunc(a.pending, func(id string) bool { return e.ToolCallID == id })
	case TurnEnd:
		if e.Message.ErrorMessage != "" {
			a.lastError = e.Message.ErrorMessage
		}
	}
	listeners := slices.Clone(a.listeners)
	a.mu.Unlock()
	for _, s := range listeners {
		s.sink(ctx, e)
	}
}

func (a *Agent) Abort() {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.cancel != nil {
		a.cancel()
	}
}

// WaitForIdle waits for the active run, including synchronous AgentEnd listeners.
func (a *Agent) WaitForIdle(ctx context.Context) error {
	a.mu.Lock()
	done := a.done
	a.mu.Unlock()
	if done == nil {
		return nil
	}
	select {
	case <-done:
		return nil
	case <-ctx.Done():
		return ctx.Err()
	}
}

func (a *Agent) Steer(ms ...Message) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.steering.messages = append(a.steering.messages, cloneMessages(ms)...)
}
func (a *Agent) FollowUp(ms ...Message) {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.followUp.messages = append(a.followUp.messages, cloneMessages(ms)...)
}
func (a *Agent) PeekQueued() []Message {
	a.mu.Lock()
	defer a.mu.Unlock()
	if len(a.steering.messages) > 0 {
		return cloneMessages(a.steering.peek())
	}
	return cloneMessages(a.followUp.peek())
}
func (a *Agent) ClearSteering() { a.mu.Lock(); defer a.mu.Unlock(); a.steering.messages = nil }
func (a *Agent) ClearFollowUp() { a.mu.Lock(); defer a.mu.Unlock(); a.followUp.messages = nil }
func (a *Agent) ClearQueues() {
	a.mu.Lock()
	defer a.mu.Unlock()
	a.steering.messages = nil
	a.followUp.messages = nil
}

// Reset clears conversation and queues, retaining the replayed system baseline.
func (a *Agent) Reset() error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.done != nil {
		return ErrBusy
	}
	base := SystemBaseline(a.rc.Messages)
	a.rc.Messages = nil
	if base != nil {
		a.rc.Messages = []Message{*base}
	}
	a.steering.messages = nil
	a.followUp.messages = nil
	a.lastError = ""
	return nil
}

func (a *Agent) ReplaceMessages(ms []Message) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.done != nil {
		return ErrBusy
	}
	a.rc.Messages = cloneMessages(ms)
	return nil
}

func (a *Agent) SetTools(tools *ToolSet) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.done != nil {
		return ErrBusy
	}
	a.rc.Tools = tools
	return nil
}

func (a *Agent) SetModel(model Model, thinkingLevel string) error {
	a.mu.Lock()
	defer a.mu.Unlock()
	if a.done != nil {
		return ErrBusy
	}
	model.Definition = slices.Clone(model.Definition)
	a.rc.Model = model
	a.rc.ThinkingLevel = thinkingLevel
	return nil
}
