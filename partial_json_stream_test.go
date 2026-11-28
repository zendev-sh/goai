package goai

import (
	"context"
	"encoding/json"
	"fmt"
	"math/rand"
	"strings"
	"testing"

	"github.com/gatewaytofredom/pjson"
	"github.com/zendev-sh/goai/provider"
)

func streamPartials[T any](t *testing.T, chunks []string) ([]*T, *ObjectResult[T], error) {
	t.Helper()
	model := &mockModel{
		id: "test-model",
		streamFn: func(_ context.Context, _ provider.GenerateParams) (*provider.StreamResult, error) {
			ch := make(chan provider.StreamChunk, len(chunks)+1)
			for _, c := range chunks {
				ch <- provider.StreamChunk{Type: provider.ChunkText, Text: c}
			}
			ch <- provider.StreamChunk{
				Type:         provider.ChunkFinish,
				FinishReason: provider.FinishStop,
			}
			close(ch)
			return &provider.StreamResult{Stream: ch}, nil
		},
	}

	stream, err := StreamObject[T](t.Context(), model, WithPrompt("test"))
	if err != nil {
		return nil, nil, err
	}

	var partials []*T
	for p := range stream.PartialObjectStream() {
		partials = append(partials, p)
	}
	res, err := stream.Result()
	return partials, res, err
}

func TestStreamObject_PartialJSONEdgeCases(t *testing.T) {
	t.Run("truncated boolean and null literals trim pending key-value until complete", func(t *testing.T) {
		type flags struct {
			A bool    `json:"a"`
			B bool    `json:"b"`
			C *string `json:"c"`
			D int     `json:"d"`
		}
		partials, res, err := streamPartials[flags](t, []string{
			`{"a":tr`,
			`ue,"b":fal`,
			`se,"c":nu`,
			`ll,"d":42}`,
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(partials) < 4 {
			t.Fatalf("expected >=4 partials, got %d", len(partials))
		}
		// Chunk 1 (`{"a":tr`): truncated literal trims pending key+value -> zero value for A.
		if partials[0].A != false {
			t.Errorf("partial[0].A = %v, want false (truncated literal trimmed)", partials[0].A)
		}
		// Chunk 2 (`ue,"b":fal`): A is now true, truncated B trimmed -> B false.
		if !partials[1].A || partials[1].B {
			t.Errorf("partial[1] = %+v, want A=true B=false", partials[1])
		}
		// Final result must match full JSON.
		if !res.Object.A || res.Object.B || res.Object.C != nil || res.Object.D != 42 {
			t.Errorf("final = %+v, want A=true B=false C=nil D=42", res.Object)
		}
	})

	t.Run("whitespace-only first chunk emits no empty partial", func(t *testing.T) {
		partials, res, err := streamPartials[simpleObject](t, []string{
			"   \n\t  ",
			`{"name":"Alice"`,
			`,"age":30}`,
		})
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		// Whitespace-only chunk produces empty snapshot, so only 2 partials are emitted.
		if len(partials) != 2 {
			t.Fatalf("got %d partials, want 2: %+v", len(partials), partials)
		}
		if partials[0].Name != "Alice" || partials[0].Age != 0 {
			t.Errorf("partial[0] = %+v, want Name=Alice Age=0", partials[0])
		}
		if res.Object.Name != "Alice" || res.Object.Age != 30 {
			t.Errorf("final = %+v, want Name=Alice Age=30", res.Object)
		}
	})

	t.Run("trailing text after root object re-emits final object", func(t *testing.T) {
		partials, _, err := streamPartials[simpleObject](t, []string{
			`{"name":"Bob","age":25}`,
			"   trailing prose",
		})
		// Result() fails because os.text has trailing prose, which is expected;
		// verify PartialObjectStream emitted the valid object on both chunks.
		_ = err
		if len(partials) != 2 {
			t.Fatalf("got %d partials, want 2", len(partials))
		}
		for i, p := range partials {
			if p.Name != "Bob" || p.Age != 25 {
				t.Errorf("partial[%d] = %+v, want Name=Bob Age=25", i, p)
			}
		}
	})

	t.Run("garbage byte recovery resumes streaming", func(t *testing.T) {
		partials, _, _ := streamPartials[simpleObject](t, []string{
			`{"name":"Alice",`,
			`???`, // invalid token outside string -> WriteString returns ErrInvalidSyntax, skipped
			`"age":31}`,
		})
		if len(partials) == 0 {
			t.Fatal("expected at least 1 partial")
		}
		last := partials[len(partials)-1]
		if last.Name != "Alice" || last.Age != 31 {
			t.Errorf("last partial = %+v, want Name=Alice Age=31", last)
		}
	})

	t.Run("markdown fenced JSON emits partials", func(t *testing.T) {
		partials, _, _ := streamPartials[simpleObject](t, []string{
			"```json\n",
			`{"name":"Mar`,
			`k","age":40}`,
			"\n```",
		})
		if len(partials) < 2 {
			t.Fatalf("expected >=2 partials for markdown-fenced JSON, got %d", len(partials))
		}
		if partials[0].Name != "Mar" {
			t.Errorf("partial[0].Name = %q, want %q", partials[0].Name, "Mar")
		}
		last := partials[len(partials)-1]
		if last.Name != "Mark" || last.Age != 40 {
			t.Errorf("last partial = %+v, want Name=Mark Age=40", last)
		}
	})

	t.Run("escape sequences and truncated unicode escapes stay valid JSON", func(t *testing.T) {
		type msg struct {
			Text string `json:"text"`
		}
		full := `{"text":"hello \"world\" \\ path \n line2 \u0041\u0042 end"}`
		// Feed 1 byte at a time to hit every backslash and \uXXXX boundary.
		chunks := make([]string, len(full))
		for i := range full {
			chunks[i] = full[i : i+1]
		}
		partials, res, err := streamPartials[msg](t, chunks)
		if err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if len(partials) == 0 {
			t.Fatal("expected partials")
		}
		want := "hello \"world\" \\ path \n line2 AB end"
		if res.Object.Text != want {
			t.Errorf("final Text = %q, want %q", res.Object.Text, want)
		}
	})

	t.Run("nesting beyond maxJSONDepth does not panic", func(t *testing.T) {
		deep := strings.Repeat(`{"a":`, maxJSONDepth+50) + "1" + strings.Repeat("}", maxJSONDepth+50)
		p := pjson.New(pjson.WithMaxDepth(maxJSONDepth), pjson.WithMarkdownFence())
		_, err := p.WriteString(deep)
		if err != pjson.ErrMaxDepth {
			t.Fatalf("err = %v, want %v", err, pjson.ErrMaxDepth)
		}
		snap := p.CompleteJSON()
		if len(snap) > 0 && !json.Valid(snap) {
			t.Fatalf("snapshot after ErrMaxDepth is not valid JSON")
		}
	})
}

func TestStreamObject_RandomizedChunkSplits(t *testing.T) {
	type record struct {
		ID     int            `json:"id"`
		Name   string         `json:"name"`
		Active bool           `json:"active"`
		Score  float64        `json:"score"`
		Tags   []string       `json:"tags"`
		Meta   map[string]any `json:"meta"`
	}
	payload := `{"id":42,"name":"Alice \"The Builder\"","active":true,"score":99.5,"tags":["go","ai","stream"],"meta":{"lang":"en","ver":2,"ok":false,"nilVal":null}}`

	rng := rand.New(rand.NewSource(42))
	for trial := range 25 {
		var chunks []string
		for pos := 0; pos < len(payload); {
			step := 1 + rng.Intn(7)
			if pos+step > len(payload) {
				step = len(payload) - pos
			}
			chunks = append(chunks, payload[pos:pos+step])
			pos += step
		}

		p := pjson.New(pjson.WithMaxDepth(maxJSONDepth), pjson.WithMarkdownFence())
		var snap []byte
		prevName := ""
		for _, c := range chunks {
			if _, err := p.WriteString(c); err != nil {
				t.Fatalf("trial %d: WriteString(%q) err = %v", trial, c, err)
			}
			snap = p.CompleteJSONAppend(snap[:0])
			if len(snap) == 0 {
				continue
			}
			if !json.Valid(snap) {
				t.Fatalf("trial %d: invalid snapshot JSON: %s", trial, snap)
			}
			var got record
			if err := json.Unmarshal(snap, &got); err != nil {
				t.Fatalf("trial %d: json.Unmarshal(%s) failed: %v", trial, snap, err)
			}
			if !strings.HasPrefix(got.Name, prevName) {
				t.Fatalf("trial %d: Name not prefix-monotonic: %q -> %q", trial, prevName, got.Name)
			}
			prevName = got.Name
		}

		var final record
		if err := json.Unmarshal(snap, &final); err != nil {
			t.Fatalf("trial %d: final unmarshal failed: %v", trial, err)
		}
		if final.ID != 42 || final.Name != `Alice "The Builder"` || !final.Active || final.Score != 99.5 || len(final.Tags) != 3 {
			t.Fatalf("trial %d: final mismatch: %+v", trial, final)
		}
	}
}

func FuzzStreamObjectPartialJSON(f *testing.F) {
	f.Add(`{"name":"Alice","age":30}`, uint8(3))
	f.Add("```json\n{\"items\":[1,2,3],\"ok\":true}\n```", uint8(5))
	f.Add(`{"s":"esc \" \\ \n \u0041","n":-12.34e+5,"b":false,"z":null}`, uint8(2))
	f.Add(`{"nested":{"a":[true,false,null,{"k":"v"}]}}`, uint8(1))

	f.Fuzz(func(t *testing.T, input string, chunkSize uint8) {
		step := int(chunkSize%16) + 1
		p := pjson.New(pjson.WithMaxDepth(maxJSONDepth), pjson.WithMarkdownFence())
		var snap []byte
		prevHadRoot := false

		for pos := 0; pos < len(input); pos += step {
			end := pos + step
			if end > len(input) {
				end = len(input)
			}
			if _, err := p.WriteString(input[pos:end]); err != nil {
				continue
			}
			snap = p.CompleteJSONAppend(snap[:0])
			if len(snap) == 0 {
				if prevHadRoot {
					t.Fatalf("snapshot regressed to empty after root was emitted")
				}
				continue
			}
			prevHadRoot = true
			if !json.Valid(snap) {
				t.Fatalf("CompleteJSONAppend produced invalid JSON: %q (input=%q)", snap, input)
			}
			var v any
			if err := json.Unmarshal(snap, &v); err != nil {
				t.Fatalf("json.Unmarshal failed on snapshot %q: %v", snap, err)
			}
		}
	})
}

func makeBenchJSONPayload(approxBytes int) string {
	var b strings.Builder
	b.WriteString(`{"items":[`)
	i := 0
	for b.Len() < approxBytes {
		if i > 0 {
			b.WriteByte(',')
		}
		fmt.Fprintf(&b, `{"id":%d,"name":"user_%04d","email":"user%04d@example.com","active":true,"score":98.5}`, i, i, i)
		i++
	}
	b.WriteString(`]}`)
	return b.String()
}

func BenchmarkStreamObjectConsume(b *testing.B) {
	type item struct {
		ID     int     `json:"id"`
		Name   string  `json:"name"`
		Email  string  `json:"email"`
		Active bool    `json:"active"`
		Score  float64 `json:"score"`
	}
	type payload struct {
		Items []item `json:"items"`
	}

	sizes := []struct {
		name  string
		bytes int
	}{
		{"1k", 1024},
		{"8k", 8192},
		{"32k", 32768},
	}

	for _, sz := range sizes {
		raw := makeBenchJSONPayload(sz.bytes)
		// Split into realistic LLM token-sized chunks (~8 bytes each).
		var chunks []string
		for pos := 0; pos < len(raw); pos += 8 {
			end := pos + 8
			if end > len(raw) {
				end = len(raw)
			}
			chunks = append(chunks, raw[pos:end])
		}

		b.Run(sz.name, func(b *testing.B) {
			b.SetBytes(int64(len(raw)))
			b.ReportAllocs()
			for b.Loop() {
				p := pjson.New(pjson.WithMaxDepth(maxJSONDepth), pjson.WithMarkdownFence())
				var snap []byte
				for _, c := range chunks {
					if _, err := p.WriteString(c); err == nil {
						snap = p.CompleteJSONAppend(snap[:0])
						if len(snap) > 0 {
							var out payload
							_ = json.Unmarshal(snap, &out)
						}
					}
				}
			}
		})
	}
}
