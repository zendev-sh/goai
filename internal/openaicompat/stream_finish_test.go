package openaicompat

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/zendev-sh/goai"
	"github.com/zendev-sh/goai/provider"
)

// TestStreamFinishReason checks that a streamed finish_reason survives to the
// result: ChunkFinish used to carry an empty reason that overwrote the one
// from ChunkStepFinish, so StreamText reported "" where GenerateText reported
// e.g. "length".
func TestStreamFinishReason(t *testing.T) {
	for raw, want := range map[string]provider.FinishReason{
		"stop":       provider.FinishStop,
		"length":     provider.FinishLength,
		"tool_calls": provider.FinishToolCalls,
	} {
		for _, tools := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/tools=%v", raw, tools), func(t *testing.T) {
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					w.Header().Set("Content-Type", "text/event-stream")
					if raw == "tool_calls" {
						_, _ = fmt.Fprint(w, "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{}\"}}]}}]}\n\n")
					} else {
						_, _ = fmt.Fprint(w, "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"partial\"}}]}\n\n")
					}
					_, _ = fmt.Fprintf(w, "data: {\"id\":\"1\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":%q}]}\n\n", raw)
					_, _ = fmt.Fprint(w, "data: {\"id\":\"1\",\"choices\":[],\"usage\":{\"prompt_tokens\":3,\"completion_tokens\":1,\"total_tokens\":4}}\n\n")
					_, _ = fmt.Fprint(w, "data: [DONE]\n\n")
				}))
				defer srv.Close()
				opts := []goai.Option{goai.WithPrompt("go")}
				if tools {
					tool := goai.NewTool("lookup", "Look something up.", func(context.Context, struct{}) (string, error) { return "", nil })
					opts = append(opts, goai.WithTools(tool), goai.WithMaxSteps(3))
				}
				model := NewChatModel(ChatModelConfig{ProviderID: "test", ModelID: "m", BaseURL: srv.URL, TokenSource: provider.StaticToken("test")})
				ts, err := goai.StreamText(t.Context(), model, opts...)
				if err != nil {
					t.Fatal(err)
				}
				for range ts.Stream() {
				}
				res := ts.Result()
				if err := ts.Err(); err != nil {
					t.Fatal(err)
				}
				if res.FinishReason != want {
					t.Errorf("FinishReason = %q, want %q", res.FinishReason, want)
				}
				if len(res.Steps) > 0 && res.Steps[len(res.Steps)-1].FinishReason != want {
					t.Errorf("last step FinishReason = %q, want %q", res.Steps[len(res.Steps)-1].FinishReason, want)
				}
			})
		}
	}
}
