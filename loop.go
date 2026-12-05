package gi

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"
)

// Queues supplies steering input before model turns and follow-up input when the loop would stop.
// Each poll returns one batch and consumes it. Either function may be nil.
type Queues struct{ Steering, FollowUp func() []Message }

func poll(q func() []Message) []Message {
	if q == nil {
		return nil
	}
	return cloneMessages(q())
}

// RunLoop runs input against cfg.Messages and returns only newly committed
// messages, including partial progress on failure. For a fresh transcript the
// returned batch includes the initial system prompt/tool declarations. Existing
// history is authoritative. The caller can persist the batch as an append.
func RunLoop(ctx context.Context, cfg Config, input []Message, q Queues, sink Sink) ([]Message, error) {
	if err := cfg.check(); err != nil {
		return nil, err
	}
	rc := baseContext(cfg)
	if len(rc.Messages) == 0 && (len(input) == 0 || input[0].Role != System) {
		if m := initialSystem(cfg); m != nil {
			input = append([]Message{*m}, input...)
		}
	}
	return run(ctx, cfg, rc, input, q, sink, false)
}

// ContinueLoop retries an existing non-assistant tail without re-emitting it.
// Agent.Continue additionally supports selecting queued input for an assistant tail.
func ContinueLoop(ctx context.Context, cfg Config, q Queues, sink Sink) ([]Message, error) {
	if err := cfg.check(); err != nil {
		return nil, err
	}
	rc := baseContext(cfg)
	if err := continuable(rc.Messages); err != nil {
		return nil, err
	}
	return run(ctx, cfg, rc, nil, q, sink, false)
}

func continuable(ms []Message) error {
	if !slices.ContainsFunc(ms, func(m Message) bool { return m.Role != System }) {
		return ErrNoInput
	}
	if ms[len(ms)-1].Role == Assistant {
		return ErrAssistantTail
	}
	return nil
}

type loop struct {
	ctx      context.Context
	cfg      Config
	rc       RequestContext
	messages []Message
	sink     Sink
	emitMu   sync.Mutex
}

// Parallel tool callbacks pass through the same ordered sink as loop events.
func (l *loop) emit(e Event) {
	if l.sink == nil {
		return
	}
	l.emitMu.Lock()
	defer l.emitMu.Unlock()
	l.sink(l.ctx, e)
}

func (l *loop) commit(m Message) {
	l.rc.Messages = append(l.rc.Messages, m)
	l.messages = append(l.messages, m)
	l.emit(Event{Type: MessageEnd, Message: &m})
}
func (l *loop) record(m Message) {
	l.emit(Event{Type: MessageStart, Message: &m})
	l.commit(m)
}
func (l *loop) input(ms []Message) {
	for _, m := range declareTools(l.rc, cloneMessages(ms)) {
		l.record(m)
	}
}

func (l *loop) turn(m Message, results []Message) Turn {
	return Turn{Message: m.clone(), ToolResults: cloneMessages(results), Context: l.rc.clone(), NewMessages: cloneMessages(l.messages)}
}

func run(ctx context.Context, cfg Config, rc RequestContext, input []Message, q Queues, sink Sink, skipInitial bool) ([]Message, error) {
	l := loop{ctx: ctx, cfg: cfg, rc: rc, sink: sink}
	l.emit(Event{Type: AgentStart})
	l.emit(Event{Type: TurnStart})
	if len(input) > 0 {
		l.input(input)
	}
	var pending []Message
	if !skipInitial {
		pending = poll(q.Steering)
	}
	var last Turn
	var err error
	for {
		l.input(pending)
		msg, requestErr := l.response()
		var results []Message
		again := false
		if requestErr == nil {
			results, again = l.executeBatch(msg)
		}

		action := Automatic
		if cfg.Hooks.FinishTurn != nil || cfg.Hooks.PrepareNextTurn != nil {
			last = l.turn(msg, results)
		}
		if cfg.Hooks.FinishTurn != nil {
			var hookErr error
			action, hookErr = cfg.Hooks.FinishTurn(ctx, last)
			if hookErr != nil {
				requestErr = errors.Join(requestErr, hookErr)
			}
		}
		l.emit(Event{Type: TurnEnd, Message: &msg, ToolResults: results})
		if requestErr != nil {
			err = requestErr
			break
		}
		if err = ctx.Err(); err != nil {
			break
		}
		if action == EndRun {
			break
		}
		pending = poll(q.Steering)
		if !again && len(pending) == 0 {
			pending = poll(q.FollowUp)
		}
		if !again && len(pending) == 0 && action != NextTurn {
			break
		}

		var prepared []Message
		if cfg.Hooks.PrepareNextTurn != nil {
			next := l.rc.clone()
			prepared, err = cfg.Hooks.PrepareNextTurn(ctx, last, &next)
			l.rc = next
		}
		if err == nil && len(pending) == 0 {
			pending = poll(q.Steering)
		}
		l.emit(Event{Type: TurnStart})
		if err != nil {
			failed := l.failure(Message{}, err)
			l.record(failed)
			l.emit(Event{Type: TurnEnd, Message: &failed})
			break
		}
		pending = append(slices.Clone(prepared), pending...)
	}
	l.emit(Event{Type: AgentEnd, Messages: l.messages})
	return l.messages, err
}

func (l *loop) request() (Request, error) {
	h := l.cfg.Hooks
	if err := l.ctx.Err(); err != nil {
		return Request{}, err
	}
	if h.PrepareRequest != nil {
		next := l.rc.clone()
		if err := h.PrepareRequest(l.ctx, &next); err != nil {
			return Request{}, err
		}
		l.rc = next
	}
	req := Request{RequestContext: l.rc.clone(), SessionID: l.cfg.SessionID, Options: slices.Clone(l.cfg.Options)}
	var err error
	if h.TransformContext != nil {
		req.Messages, err = h.TransformContext(l.ctx, req.Messages)
		if err != nil {
			return Request{}, err
		}
	}
	if h.ConvertToLLM != nil {
		req.Messages, err = h.ConvertToLLM(l.ctx, req.Messages)
		if err != nil {
			return Request{}, err
		}
	} else {
		req.Messages = slices.DeleteFunc(req.Messages, func(m Message) bool {
			switch m.Role {
			case System, User, Assistant, ToolResultRole:
				return false
			}
			return true
		})
	}
	if h.GetAPIKey != nil {
		req.APIKey, err = h.GetAPIKey(l.ctx, req.Model)
	}
	return req, err
}

func (l *loop) assistant(m Message) Message {
	m.Role = Assistant
	if m.Timestamp == 0 {
		m.Timestamp = time.Now().UnixMilli()
	}
	if m.Model == "" {
		m.Model = l.rc.Model.ID
	}
	if m.Provider == "" {
		m.Provider = l.rc.Model.Provider
	}
	if m.API == "" {
		m.API = l.rc.Model.API
	}
	m.ThinkingLevel = l.rc.ThinkingLevel
	if m.ThinkingLevel == "" {
		m.ThinkingLevel = "off"
	}
	if m.Content == nil {
		m.Content = []Block{}
	}
	return m
}

func (l *loop) failure(m Message, err error) Message {
	m = l.assistant(m)
	m.StopReason = Failed
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) || l.ctx.Err() != nil {
		m.StopReason = Aborted
	}
	m.ErrorMessage = err.Error()
	return m
}

func (l *loop) response() (Message, error) {
	started := false
	var partial Message
	onUpdate := func(u Update) {
		partial = l.assistant(u.Partial.clone())
		u.Partial = partial
		if !started {
			l.emit(Event{Type: MessageStart, Message: &u.Partial})
			started = true
		}
		if u.Type != "start" {
			l.emit(Event{Type: MessageUpdate, Message: &u.Partial, Update: &u})
		}
	}
	req, err := l.request()
	var msg Message
	if err == nil {
		msg, err = l.cfg.Stream(l.ctx, req, onUpdate)
	}
	if cancelErr := l.ctx.Err(); cancelErr != nil {
		err = cancelErr
	}
	if err != nil {
		if msg.Role == "" && len(msg.Content) == 0 {
			msg = partial
		}
		msg = l.failure(msg.clone(), err)
	} else {
		msg = l.assistant(msg.clone())
		switch msg.StopReason {
		case "":
			msg.StopReason = Stop
		case "pending":
			err = errors.New("provider returned an unfinished assistant message")
			msg = l.failure(msg, err)
		case Failed, Aborted:
			if msg.ErrorMessage == "" {
				msg.ErrorMessage = msg.StopReason
			}
			if msg.StopReason == Aborted {
				err = fmt.Errorf("%w: %s", context.Canceled, msg.ErrorMessage)
			} else {
				err = errors.New(msg.ErrorMessage)
			}
		}
	}
	if !started {
		l.emit(Event{Type: MessageStart, Message: &msg})
	}
	l.commit(msg)
	return msg, err
}

func (l *loop) executeBatch(msg Message) ([]Message, bool) {
	var calls []Block
	serial := l.cfg.ToolExecution == Sequential || msg.StopReason == Length
	for _, b := range msg.Content {
		if b.Type != "toolCall" {
			continue
		}
		calls = append(calls, b)
		if t := l.rc.Tools.find(b.Name); t != nil && t.Mode == Sequential {
			serial = true
		}
	}
	if len(calls) == 0 {
		return nil, false
	}
	results := make([]ToolResult, len(calls))
	messages := make([]Message, len(calls))
	jobs := make([]invocation, len(calls))

	finish := func(i int, r ToolResult) {
		call := calls[i]
		results[i] = r
		l.emit(Event{Type: ToolEnd, ToolCallID: call.ID, ToolName: call.Name, Result: &r, IsError: r.IsError, DurationMS: r.DurationMS})
	}
	execute := func(i int) {
		call := calls[i]
		r := jobs[i].run(l.ctx, l.cfg.Hooks, func(partial ToolResult) {
			l.emit(Event{Type: ToolUpdate, ToolCallID: call.ID, ToolName: call.Name, Args: call.Arguments, PartialResult: &partial})
		})
		finish(i, r)
	}
	record := func(i int) {
		call, r := calls[i], results[i]
		m := Message{
			Role: ToolResultRole, ToolCallID: call.ID, ToolName: call.Name,
			Content: r.Content, Details: r.Details, Usage: r.Usage, IsError: r.IsError,
			DurationMS: r.DurationMS, Timestamp: time.Now().UnixMilli(),
		}
		messages[i] = m
		l.record(m)
	}
	batchContext := l.rc
	for i, call := range calls {
		l.emit(Event{Type: ToolStart, ToolCallID: call.ID, ToolName: call.Name, Args: call.Arguments})
		if msg.StopReason == Length {
			finish(i, failedTool(errors.New("tool arguments may be truncated by the output limit; reissue the complete call")))
		} else {
			job, r := prepare(l.ctx, batchContext, msg, call, l.cfg.Hooks)
			if r != nil {
				finish(i, *r)
			} else {
				jobs[i] = job
				if serial {
					execute(i)
				}
			}
		}
		if serial {
			record(i)
		}
	}
	if !serial {
		var wg sync.WaitGroup
		for i, job := range jobs {
			if job.tool == nil {
				continue
			}
			wg.Add(1)
			go func(i int) { defer wg.Done(); execute(i) }(i)
		}
		wg.Wait()
		for i := range calls {
			record(i)
		}
	}
	return messages, slices.ContainsFunc(results, func(r ToolResult) bool { return !r.Terminate })
}
