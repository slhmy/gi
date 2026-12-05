package gi

import (
	"bytes"
	"encoding/json"
	"errors"
	"slices"
	"strings"
	"time"
)

// A Section replaces a named prompt section. A nil Text removes it.
type Section struct {
	Name string
	Text *string
}

// Sections preserves declaration order when encoding named prompt sections as JSON.
type Sections []Section

func (s Sections) clone() Sections {
	s = slices.Clone(s)
	for i := range s {
		if s[i].Text != nil {
			v := *s[i].Text
			s[i].Text = &v
		}
	}
	return s
}
func (s Sections) MarshalJSON() ([]byte, error) {
	var b bytes.Buffer
	b.WriteByte('{')
	for i, p := range s {
		if i > 0 {
			b.WriteByte(',')
		}
		key, _ := json.Marshal(p.Name)
		value, _ := json.Marshal(p.Text)
		b.Write(key)
		b.WriteByte(':')
		b.Write(value)
	}
	b.WriteByte('}')
	return b.Bytes(), nil
}
func (s *Sections) UnmarshalJSON(data []byte) error {
	d := json.NewDecoder(bytes.NewReader(data))
	t, err := d.Token()
	if err != nil {
		return err
	}
	if t == nil {
		*s = nil
		return nil
	}
	if t != json.Delim('{') {
		return errors.New("sections must be an object")
	}
	var sections Sections
	for d.More() {
		key, err := d.Token()
		if err != nil {
			return err
		}
		var value *string
		if err := d.Decode(&value); err != nil {
			return err
		}
		sections = append(sections, Section{key.(string), value})
	}
	if _, err := d.Token(); err != nil {
		return err
	}
	*s = sections
	return nil
}

// Keep fields required by Pi on empty text/thinking blocks and successful tool
// results. Optional fields on the other variants retain their usual encoding.
func (b Block) MarshalJSON() ([]byte, error) {
	type plain Block
	switch b.Type {
	case "text":
		return json.Marshal(struct {
			plain
			Text string `json:"text"`
		}{plain(b), b.Text})
	case "thinking":
		return json.Marshal(struct {
			plain
			Thinking string `json:"thinking"`
		}{plain(b), b.Thinking})
	default:
		return json.Marshal(plain(b))
	}
}

func (m Message) MarshalJSON() ([]byte, error) {
	type plain Message
	if m.Role == ToolResultRole {
		return json.Marshal(struct {
			plain
			IsError bool `json:"isError"`
		}{plain(m), m.IsError})
	}
	return json.Marshal(plain(m))
}

// UnmarshalJSON also accepts transcripts with string-valued system/user text.
func (m *Message) UnmarshalJSON(data []byte) error {
	type plain Message
	var fields struct {
		*plain
		Content json.RawMessage `json:"content"`
	}
	var out Message
	fields.plain = (*plain)(&out)
	if err := json.Unmarshal(data, &fields); err != nil {
		return err
	}
	if len(fields.Content) > 0 {
		if fields.Content[0] == '"' {
			var s string
			if err := json.Unmarshal(fields.Content, &s); err != nil {
				return err
			}
			out.Content = []Block{Text(s)}
		} else if err := json.Unmarshal(fields.Content, &out.Content); err != nil {
			return err
		}
	}
	*m = out
	return nil
}

func baseContext(cfg Config) RequestContext {
	rc := RequestContext{Model: cfg.Model, ThinkingLevel: cfg.ThinkingLevel, Tools: cfg.Tools, Messages: cloneMessages(cfg.Messages)}
	rc.Model.Definition = slices.Clone(rc.Model.Definition)
	return rc
}

func initialSystem(cfg Config) *Message {
	specs := cfg.Tools.Specs()
	if cfg.SystemPrompt == "" && len(specs) == 0 {
		return nil
	}
	return &Message{Role: System, Content: []Block{Text(cfg.SystemPrompt)}, ToolsAdded: specs}
}

func applySpecs(specs []ToolSpec, m Message) []ToolSpec {
	for _, t := range m.ToolsRemoved {
		specs = slices.DeleteFunc(specs, func(s ToolSpec) bool { return s.Name == t.Name })
	}
	for _, t := range m.ToolsAdded {
		i := slices.IndexFunc(specs, func(s ToolSpec) bool { return s.Name == t.Name })
		if i < 0 {
			specs = append(specs, t)
		} else {
			specs[i] = t
		}
	}
	return specs
}

// SystemBaseline folds the transcript's system messages into a leading record
// for reset, persistence, or providers that only accept one system message.
func SystemBaseline(messages []Message) *Message {
	var base *Message
	var parts []string
	for _, m := range messages {
		if m.Role != System {
			continue
		}
		if base == nil {
			base = &Message{Role: System, Timestamp: m.Timestamp}
		}
		var text []string
		for _, b := range m.Content {
			if b.Type == "text" {
				text = append(text, b.Text)
			}
		}
		if joined := strings.Join(text, "\n"); joined != "" {
			parts = append(parts, joined)
		}
		base.ToolsAdded = applySpecs(base.ToolsAdded, m)
		for _, p := range m.Sections {
			i := slices.IndexFunc(base.Sections, func(s Section) bool { return s.Name == p.Name })
			switch {
			case p.Text == nil && i >= 0:
				base.Sections = slices.Delete(base.Sections, i, i+1)
			case p.Text == nil:
			case i >= 0:
				base.Sections[i] = p
			default:
				base.Sections = append(base.Sections, p)
			}
		}
	}
	if base != nil {
		base.Content = []Block{Text(strings.Join(parts, "\n\n"))}
		base.Sections = base.Sections.clone()
		base.ToolsAdded = cloneSpecs(base.ToolsAdded)
	}
	return base
}

func sameSpec(a, b ToolSpec) bool {
	if a.Name != b.Name || a.Description != b.Description || !bytes.Equal(a.ConstrainedSampling, b.ConstrainedSampling) {
		return false
	}
	if bytes.Equal(a.Parameters, b.Parameters) {
		return true
	}
	var x, y bytes.Buffer
	return json.Compact(&x, a.Parameters) == nil && json.Compact(&y, b.Parameters) == nil && bytes.Equal(x.Bytes(), y.Bytes())
}

// Reconcile executable tools with the declarations the model can replay.
func declareTools(rc RequestContext, pending []Message) []Message {
	last := -1
	for i := range pending {
		if pending[i].Role == System {
			last = i
		}
	}
	var prev []ToolSpec
	for _, m := range rc.Messages {
		if m.Role == System {
			prev = applySpecs(prev, m)
		}
	}
	for i, m := range pending {
		if m.Role == System && i != last {
			prev = applySpecs(prev, m)
		}
	}
	next := rc.Tools.Specs()
	var add []ToolSpec
	var remove []ToolRef
	for _, s := range next {
		if !slices.ContainsFunc(prev, func(t ToolSpec) bool { return sameSpec(s, t) }) {
			add = append(add, s)
		}
	}
	for _, s := range prev {
		if !slices.ContainsFunc(next, func(t ToolSpec) bool { return sameSpec(s, t) }) {
			remove = append(remove, ToolRef{s.Name})
		}
	}
	if last >= 0 {
		pending[last].ToolsAdded = add
		pending[last].ToolsRemoved = remove
	} else if len(add)+len(remove) > 0 {
		patch := Message{Role: System, Content: []Block{Text("")}, Timestamp: time.Now().UnixMilli(), ToolsAdded: add, ToolsRemoved: remove}
		pending = append([]Message{patch}, pending...)
	}
	return pending
}
