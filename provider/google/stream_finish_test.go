package google

import (
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/zendev-sh/goai"
	"github.com/zendev-sh/goai/provider"
)

// TestStreamFinishReason checks that a streamed finishReason survives to the
// result: ChunkFinish used to carry an empty reason that overwrote the one
// from ChunkStepFinish, so StreamText reported "" where GenerateText reported
// e.g. "length".
func TestStreamFinishReason(t *testing.T) {
	for _, tc := range []struct {
		raw  string
		call bool
		want provider.FinishReason
	}{
		{"STOP", false, provider.FinishStop},
		{"MAX_TOKENS", false, provider.FinishLength},
		{"STOP", true, provider.FinishToolCalls},
	} {
		for _, tools := range []bool{false, true} {
			t.Run(fmt.Sprintf("%s/call=%v/tools=%v", tc.raw, tc.call, tools), func(t *testing.T) {
				srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
					w.Header().Set("Content-Type", "text/event-stream")
					part := `{"text":"partial"}`
					if tc.call {
						part = `{"functionCall":{"name":"lookup","args":{}}}`
					}
					_, _ = fmt.Fprintf(w, "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[%s]},\"finishReason\":%q}],\"usageMetadata\":{\"promptTokenCount\":3,\"candidatesTokenCount\":1,\"totalTokenCount\":4}}\n\n", part, tc.raw)
				}))
				defer srv.Close()
				opts := []goai.Option{goai.WithPrompt("go")}
				if tools {
					tool := goai.NewTool("lookup", "Look something up.", func(context.Context, struct{}) (string, error) { return "", nil })
					opts = append(opts, goai.WithTools(tool), goai.WithMaxSteps(3))
				}
				ts, err := goai.StreamText(t.Context(), Chat("gemini-2.5-flash", WithAPIKey("test"), WithBaseURL(srv.URL)), opts...)
				if err != nil {
					t.Fatal(err)
				}
				for range ts.Stream() {
				}
				res := ts.Result()
				if err := ts.Err(); err != nil {
					t.Fatal(err)
				}
				if res.FinishReason != tc.want {
					t.Errorf("FinishReason = %q, want %q", res.FinishReason, tc.want)
				}
				if len(res.Steps) > 0 && res.Steps[len(res.Steps)-1].FinishReason != tc.want {
					t.Errorf("last step FinishReason = %q, want %q", res.Steps[len(res.Steps)-1].FinishReason, tc.want)
				}
			})
		}
	}
}
