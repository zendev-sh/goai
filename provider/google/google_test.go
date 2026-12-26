package google

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/zendev-sh/goai"
	"github.com/zendev-sh/goai/internal/geminichat"
	"github.com/zendev-sh/goai/internal/httpc"
	"github.com/zendev-sh/goai/provider"
)

// failReader is an io.ReadCloser that always fails on Read.
type failReader struct{}

func (f *failReader) Read(_ []byte) (int, error) { return 0, fmt.Errorf("read error") }
func (f *failReader) Close() error               { return nil }

// failTokenSource is a provider.TokenSource that always returns an error.
type failTokenSource struct{}

func (f failTokenSource) Token(_ context.Context) (string, error) {
	return "", fmt.Errorf("token error")
}

type googleRoundTripFunc func(*http.Request) (*http.Response, error)

func (f googleRoundTripFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

// errReadCloser is an io.ReadCloser whose Read always fails, used to drive the
// io.ReadAll error branch in fileUploader.UploadFile.
type errReadCloser struct{}

func (errReadCloser) Read([]byte) (int, error) { return 0, errors.New("boom") }
func (errReadCloser) Close() error             { return nil }

// resumableUploadHandler implements the 2-phase resumable upload protocol used
// by fileUploader.UploadFile. The START phase responds with an X-Goog-Upload-URL
// pointing back at the same test server; the UPLOAD+FINALIZE phase returns
// finalBody. check, when non-nil, is invoked for every request so tests can
// assert on headers/method/path of each phase.
func resumableUploadHandler(check func(*http.Request), finalBody string) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		switch r.Header.Get("X-Goog-Upload-Command") {
		case "start":
			if check != nil {
				check(r)
			}
			w.Header().Set("X-Goog-Upload-URL", "http://"+r.Host+"/upload-session")
			w.WriteHeader(http.StatusOK)
		case "upload, finalize":
			if check != nil {
				check(r)
			}
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprint(w, finalBody)
		default:
			w.WriteHeader(http.StatusBadRequest)
		}
	}
}

// --- Streaming tests ---

func TestChat_Stream_TextResponse(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if !strings.Contains(r.URL.Path, "gemini-2.5-flash") {
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
		if !strings.Contains(r.URL.RawQuery, "alt=sse") {
			t.Errorf("missing alt=sse query param")
		}
		if r.Header.Get("x-goog-api-key") != "test-key" {
			t.Errorf("unexpected api key: %s", r.Header.Get("x-goog-api-key"))
		}

		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, `data: {"modelVersion":"gemini-2.5-flash-preview-04-17","candidates":[{"content":{"parts":[{"text":"Hello"}]}}]}`+"\n\n")
		_, _ = fmt.Fprint(w, `data: {"modelVersion":"gemini-2.5-flash-preview-04-17","candidates":[{"content":{"parts":[{"text":" world"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5}}`+"\n\n")
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoStream(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	var chunks []provider.StreamChunk
	for chunk := range result.Stream {
		chunks = append(chunks, chunk)
	}

	// text + text + step_finish + finish = 4
	if len(chunks) < 4 {
		t.Fatalf("expected at least 4 chunks, got %d", len(chunks))
	}
	if chunks[0].Text != "Hello" {
		t.Errorf("chunks[0].Text = %q, want Hello", chunks[0].Text)
	}
	if chunks[1].Text != " world" {
		t.Errorf("chunks[1].Text = %q, want ' world'", chunks[1].Text)
	}
	// Last chunk should be finish with usage.
	finish := chunks[len(chunks)-1]
	if finish.Type != provider.ChunkFinish {
		t.Errorf("last chunk type = %s, want finish", finish.Type)
	}
	if finish.Usage.InputTokens != 10 {
		t.Errorf("InputTokens = %d, want 10", finish.Usage.InputTokens)
	}
	if finish.Usage.OutputTokens != 5 {
		t.Errorf("OutputTokens = %d, want 5", finish.Usage.OutputTokens)
	}
	if finish.Response.Model != "gemini-2.5-flash-preview-04-17" {
		t.Errorf("Response.Model = %q, want %q", finish.Response.Model, "gemini-2.5-flash-preview-04-17")
	}
}

func TestChat_Stream_ToolCall(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, `data: {"candidates":[{"content":{"parts":[{"functionCall":{"name":"read_file","args":{"path":"test.go"}}}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5}}`+"\n\n")
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoStream(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "read test.go"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	var gotStart, gotCall bool
	for chunk := range result.Stream {
		if chunk.Type == provider.ChunkToolCallStreamStart {
			gotStart = true
			if chunk.ToolName != "read_file" {
				t.Errorf("ToolName = %q, want read_file", chunk.ToolName)
			}
			if chunk.ToolCallID != "call_read_file_0" {
				t.Errorf("ToolCallID = %q, want call_read_file_0", chunk.ToolCallID)
			}
		}
		if chunk.Type == provider.ChunkToolCall {
			gotCall = true
		}
	}
	if !gotStart {
		t.Error("expected tool_call_streaming_start")
	}
	if !gotCall {
		t.Error("expected tool_call")
	}
}

func TestChat_Stream_Reasoning(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, `data: {"candidates":[{"content":{"parts":[{"thought":true,"text":"Thinking...","thoughtSignature":"sig123"}]}}]}`+"\n\n")
		_, _ = fmt.Fprint(w, `data: {"candidates":[{"content":{"parts":[{"text":"Answer"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":8,"thoughtsTokenCount":3}}`+"\n\n")
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoStream(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "think"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	var gotReasoning, gotText bool
	for chunk := range result.Stream {
		if chunk.Type == provider.ChunkReasoning {
			gotReasoning = true
			if chunk.Text != "Thinking..." {
				t.Errorf("reasoning text = %q", chunk.Text)
			}
			if chunk.Metadata == nil || chunk.Metadata["google"] == nil {
				t.Error("expected thoughtSignature in metadata")
			}
		}
		if chunk.Type == provider.ChunkText {
			gotText = true
		}
		if chunk.Type == provider.ChunkFinish {
			// Thoughts are reported separately, so output keeps candidatesTokenCount.
			if chunk.Usage.ReasoningTokens != 3 {
				t.Errorf("ReasoningTokens = %d, want 3", chunk.Usage.ReasoningTokens)
			}
			if chunk.Usage.OutputTokens != 8 {
				t.Errorf("OutputTokens = %d, want 8 (candidatesTokenCount)", chunk.Usage.OutputTokens)
			}
		}
	}
	if !gotReasoning {
		t.Error("expected reasoning chunk")
	}
	if !gotText {
		t.Error("expected text chunk")
	}
}

func TestChat_Stream_Error(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, `data: {"error":{"code":400,"message":"Bad request"}}`+"\n\n")
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoStream(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	var gotError bool
	for chunk := range result.Stream {
		if chunk.Type == provider.ChunkError {
			gotError = true
		}
	}
	if !gotError {
		t.Error("expected error chunk")
	}
}

func TestChat_Stream_OverflowError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, `data: {"error":{"code":400,"message":"input token count 200000 exceeds the maximum"}}`+"\n\n")
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoStream(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	found := false
	for chunk := range result.Stream {
		if chunk.Type == provider.ChunkError {
			found = true
			var overflow *goai.ContextOverflowError
			if !errors.As(chunk.Error, &overflow) {
				t.Errorf("expected ContextOverflowError, got %T", chunk.Error)
			}
		}
	}
	if !found {
		t.Fatal("expected overflow error chunk")
	}
}

func TestChat_Stream_HTTPError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = fmt.Fprint(w, `{"error":{"code":429,"message":"Rate limited"}}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	_, err := model.DoStream(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestChat_Stream_CachedTokens(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, `data: {"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":100,"candidatesTokenCount":5,"cachedContentTokenCount":80}}`+"\n\n")
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoStream(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	found := false
	for chunk := range result.Stream {
		if chunk.Type == provider.ChunkFinish {
			found = true
			if chunk.Usage.InputTokens != 20 {
				t.Errorf("InputTokens = %d, want 20 (100-80)", chunk.Usage.InputTokens)
			}
			if chunk.Usage.CacheReadTokens != 80 {
				t.Errorf("CacheReadTokens = %d, want 80", chunk.Usage.CacheReadTokens)
			}
		}
	}
	if !found {
		t.Fatal("expected finish chunk with usage data")
	}
}

func TestChat_Stream_ContextCanceled(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, `data: {"candidates":[{"content":{"parts":[{"text":"start"}]}}]}`+"\n\n")
	}))
	defer server.Close()

	ctx, cancel := context.WithCancel(t.Context())
	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoStream(ctx, provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	cancel()
	for range result.Stream {
	}
}

func TestChat_Stream_InvalidJSON(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "data: not json\n\n")
		_, _ = fmt.Fprint(w, `data: {"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1}}`+"\n\n")
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoStream(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	var gotText bool
	for chunk := range result.Stream {
		if chunk.Type == provider.ChunkText && chunk.Text == "ok" {
			gotText = true
		}
	}
	if !gotText {
		t.Error("expected text chunk despite invalid JSON line")
	}
}

func TestChat_Stream_EmptyCandidates(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, `data: {"candidates":[],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":0}}`+"\n\n")
		_, _ = fmt.Fprint(w, `data: {"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`+"\n\n")
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoStream(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	var textChunks int
	var stepFinishReason provider.FinishReason
	for chunk := range result.Stream {
		if chunk.Type == provider.ChunkText {
			textChunks++
		}
		if chunk.Type == provider.ChunkStepFinish {
			stepFinishReason = chunk.FinishReason
		}
	}
	// The first SSE event has empty candidates - no text should be emitted for it.
	// The second event has candidates with text and STOP, so we expect text from it
	// and a step-finish with reason "stop".
	if textChunks == 0 {
		t.Error("expected at least one text chunk from the non-empty candidate event")
	}
	if stepFinishReason != provider.FinishStop {
		t.Errorf("step finish reason = %q, want %q", stepFinishReason, provider.FinishStop)
	}
}

func TestChat_Stream_LargeEventPayload(t *testing.T) {
	// Regression test for issue #70: very long SSE data lines must not fail
	// with "bufio.Scanner: token too long". A 2 MiB text delta is wrapped in
	// a valid Gemini SSE event and routed through parseSSE.
	largeText := strings.Repeat("x", 2*1024*1024) // 2 MiB
	event := map[string]any{
		"candidates": []map[string]any{
			{"content": map[string]any{"parts": []map[string]any{{"text": largeText}}}},
		},
	}
	payload, err := json.Marshal(event)
	if err != nil {
		t.Fatal(err)
	}
	stream := "data: " + string(payload) + "\n\n"

	out := make(chan provider.StreamChunk, 64)
	go parseSSE(t.Context(), strings.NewReader(stream), out)

	var gotText string
	for chunk := range out {
		if chunk.Type == provider.ChunkError {
			t.Fatalf("unexpected error chunk: %v", chunk.Error)
		}
		if chunk.Type == provider.ChunkText {
			gotText += chunk.Text
		}
	}
	if len(gotText) != len(largeText) {
		t.Errorf("got text len=%d, want %d", len(gotText), len(largeText))
	}
}

// --- Non-streaming tests ---

func TestChat_Generate_TextResponse(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if strings.Contains(r.URL.RawQuery, "alt=sse") {
			t.Error("non-streaming should not have alt=sse")
		}

		body, _ := io.ReadAll(r.Body)
		var req geminiRequestBody
		_ = json.Unmarshal(body, &req)

		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{
			"modelVersion":"gemini-2.5-flash-preview-04-17",
			"candidates":[{"content":{"parts":[{"text":"Hello world"}]},"finishReason":"STOP"}],
			"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5}
		}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	if result.Text != "Hello world" {
		t.Errorf("Text = %q, want Hello world", result.Text)
	}
	if result.FinishReason != provider.FinishStop {
		t.Errorf("FinishReason = %s, want stop", result.FinishReason)
	}
	if result.Usage.InputTokens != 10 {
		t.Errorf("InputTokens = %d, want 10", result.Usage.InputTokens)
	}
	if result.Response.Model != "gemini-2.5-flash-preview-04-17" {
		t.Errorf("Response.Model = %q, want %q", result.Response.Model, "gemini-2.5-flash-preview-04-17")
	}
}

func TestChat_Generate_DeepToolResult(t *testing.T) {
	// A small accessibility tree can exceed the nesting limit of Gemini's
	// protobuf Struct. Preserve the exact JSON, including large integer IDs.
	tree := strings.Repeat(`{"children":[`, 21) + `{"id": 9007199254740993}` + strings.Repeat(`]}`, 21)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Contents []struct{ Parts []map[string]any }
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Error(err)
			return
		}
		want := []map[string]any{{"functionResponse": map[string]any{
			"name": "inspect", "id": "call-1", "response": map[string]any{"result": tree},
		}}}
		if len(req.Contents) != 2 || !reflect.DeepEqual(req.Contents[1].Parts, want) {
			t.Errorf("expected the original tree as text in call-1, got %v", req.Contents)
		}
		_, _ = fmt.Fprint(w, `{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleAssistant, Content: []provider.Part{
				{Type: provider.PartToolCall, ToolCallID: "call-1", ToolName: "inspect", ToolInput: json.RawMessage(`{}`)},
			}},
			{Role: provider.RoleTool, Content: []provider.Part{
				{Type: provider.PartToolResult, ToolCallID: "call-1", ToolName: "inspect", ToolOutput: tree},
			}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestChat_Generate_ToolCall(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{
			"candidates":[{"content":{"parts":[{"functionCall":{"name":"read_file","args":{"path":"test.go"}}}]},"finishReason":"STOP"}],
			"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5}
		}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "read"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	if result.FinishReason != provider.FinishToolCalls {
		t.Errorf("FinishReason = %s, want tool_calls", result.FinishReason)
	}
	if len(result.ToolCalls) != 1 {
		t.Fatalf("ToolCalls = %d, want 1", len(result.ToolCalls))
	}
	if result.ToolCalls[0].Name != "read_file" {
		t.Errorf("ToolCall.Name = %q, want read_file", result.ToolCalls[0].Name)
	}
}

func TestChat_Generate_ToolCallWithThoughtSignature(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{
			"candidates":[{"content":{"parts":[
				{"functionCall":{"name":"bash","args":{"cmd":"ls"}},"thoughtSignature":"sig_abc123"}
			]},"finishReason":"STOP"}],
			"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5}
		}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "run"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	if len(result.ToolCalls) != 1 {
		t.Fatalf("ToolCalls = %d, want 1", len(result.ToolCalls))
	}
	tc := result.ToolCalls[0]
	if tc.Metadata == nil {
		t.Fatal("ToolCall.Metadata is nil, expected thoughtSignature")
	}
	google, ok := tc.Metadata["google"].(map[string]any)
	if !ok {
		t.Fatalf("Metadata[google] type = %T, want map[string]any", tc.Metadata["google"])
	}
	if sig, ok := google["thoughtSignature"].(string); !ok || sig != "sig_abc123" {
		t.Errorf("thoughtSignature = %v, want sig_abc123", google["thoughtSignature"])
	}
}

func TestChat_Generate_ErrorResponse(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = fmt.Fprint(w, `{"error":{"code":400,"message":"Bad request"}}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestChat_Generate_OverflowError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"error":{"code":400,"message":"input token count 200000 exceeds the maximum"}}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err == nil {
		t.Fatal("expected error")
	}
	var overflow *goai.ContextOverflowError
	if !errors.As(err, &overflow) {
		t.Errorf("expected ContextOverflowError, got %T: %v", err, err)
	}
}

func TestChat_Generate_EmptyCandidates(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"candidates":[],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":0}}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Text != "" {
		t.Errorf("Text = %q, want empty", result.Text)
	}
}

func TestChat_Generate_InvalidJSON(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, "not json")
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err == nil {
		t.Fatal("expected error")
	}
}

// --- Request building tests ---

func TestBuildRequest_System(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		System:   "Be helpful.",
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
	})

	if body.SystemInstruction == nil {
		t.Fatal("SystemInstruction should be set")
	}
}

func TestBuildRequest_Tools(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		Tools: []provider.ToolDefinition{
			{Name: "read_file", Description: "Read a file", InputSchema: json.RawMessage(`{"type":"object"}`)},
		},
	})

	if body.Tools == nil {
		t.Fatal("Tools should be set")
	}
}

func TestBuildRequest_ThinkingLevel(t *testing.T) {
	// gemini-3 model should get thinkingLevel=high.
	m := &chatModel{id: "gemini-3-pro", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
	})

	config, ok := body.GenerationConfig.(map[string]any)
	if !ok {
		t.Fatal("GenerationConfig should be a map")
	}
	tc, ok := config["thinkingConfig"].(map[string]any)
	if !ok {
		t.Fatal("thinkingConfig should be a map")
	}
	if tc["thinkingLevel"] != "high" {
		t.Errorf("thinkingLevel = %v, want high", tc["thinkingLevel"])
	}
}

func TestBuildRequest_TemperatureAndStopSequences(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	temp := 0.7
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages:      []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		Temperature:   &temp,
		StopSequences: []string{"END"},
	})

	config := body.GenerationConfig.(map[string]any)
	if config["temperature"] != 0.7 {
		t.Errorf("temperature = %v, want 0.7", config["temperature"])
	}
	stops, ok := config["stopSequences"].([]string)
	if !ok || stops[0] != "END" {
		t.Errorf("stopSequences = %v, want [END]", config["stopSequences"])
	}
}

// --- Message conversion tests ---

func TestConvertMessages_RoleMapping(t *testing.T) {
	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		{Role: provider.RoleAssistant, Content: []provider.Part{{Type: provider.PartText, Text: "hello"}}},
		{Role: provider.RoleTool, Content: []provider.Part{{Type: provider.PartToolResult, ToolName: "test", ToolOutput: `"ok"`}}},
	})

	if msgs[0]["role"] != "user" {
		t.Errorf("user role = %v", msgs[0]["role"])
	}
	if msgs[1]["role"] != "model" {
		t.Errorf("assistant role = %v, want model", msgs[1]["role"])
	}
	if msgs[2]["role"] != "user" {
		t.Errorf("tool role = %v, want user", msgs[2]["role"])
	}
}

func TestConvertMessages_ToolCallAndResult(t *testing.T) {
	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleAssistant, Content: []provider.Part{
			{Type: provider.PartToolCall, ToolName: "read", ToolInput: json.RawMessage(`{"path":"a.go"}`)},
		}},
		{Role: provider.RoleTool, Content: []provider.Part{
			{Type: provider.PartToolResult, ToolName: "read", ToolOutput: `{"content":"hello"}`},
		}},
	})

	// Check function call.
	parts := msgs[0]["parts"].([]map[string]any)
	fc, ok := parts[0]["functionCall"].(map[string]any)
	if !ok {
		t.Fatal("expected functionCall")
	}
	if fc["name"] != "read" {
		t.Errorf("functionCall.name = %v, want read", fc["name"])
	}

	// Check function response (already an object -- should not be wrapped).
	parts = msgs[1]["parts"].([]map[string]any)
	fr, ok := parts[0]["functionResponse"].(map[string]any)
	if !ok {
		t.Fatal("expected functionResponse")
	}
	resp, ok := fr["response"].(map[string]any)
	if !ok {
		t.Fatal("expected response to be a map")
	}
	if resp["content"] != "hello" {
		t.Errorf("response.content = %v, want hello", resp["content"])
	}
}

func TestConvertMessages_ToolCallNilInput(t *testing.T) {
	// ToolInput is nil - args should default to {} (not nil/null).
	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleAssistant, Content: []provider.Part{
			{Type: provider.PartToolCall, ToolName: "noop", ToolInput: nil},
		}},
	})

	parts := msgs[0]["parts"].([]map[string]any)
	fc, ok := parts[0]["functionCall"].(map[string]any)
	if !ok {
		t.Fatal("expected functionCall")
	}
	args, ok := fc["args"].(map[string]any)
	if !ok {
		t.Fatalf("expected args to be map[string]any, got %T", fc["args"])
	}
	if len(args) != 0 {
		t.Errorf("expected empty args, got %v", args)
	}
}

func TestConvertMessages_ToolResultNonObject(t *testing.T) {
	// String tool output should be wrapped in {result: ...}.
	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleTool, Content: []provider.Part{
			{Type: provider.PartToolResult, ToolName: "test", ToolOutput: `"just a string"`},
		}},
	})

	parts := msgs[0]["parts"].([]map[string]any)
	fr := parts[0]["functionResponse"].(map[string]any)
	resp, ok := fr["response"].(map[string]any)
	if !ok {
		t.Fatal("expected wrapped response")
	}
	if resp["result"] != "just a string" {
		t.Errorf("response.result = %v, want 'just a string'", resp["result"])
	}
}

func TestConvertMessages_ToolResultDepth(t *testing.T) {
	// Count containers in the tool output, excluding the response wrapper.
	arrays := strings.Repeat("[", 12) + "true" + strings.Repeat("]", 12)
	objects := strings.Repeat(`{"x":`, 12) + "0" + strings.Repeat("}", 12)
	brackets := `{"note":"[[[[[[[[[[[[[[[[[[[[[[[[[[["}`
	for _, tc := range []struct {
		name, output, want string
	}{
		{"array at limit", arrays, `{"result":` + arrays + `}`},
		{"object at limit", objects, objects},
		{"deep array", "[" + arrays + "]", fmt.Sprintf(`{"result":%q}`, "["+arrays+"]")},
		{"deep object in array", "[" + objects + "]", fmt.Sprintf(`{"result":%q}`, "["+objects+"]")},
		{"brackets in string", brackets, brackets},
	} {
		t.Run(tc.name, func(t *testing.T) {
			msgs := convertMessages([]provider.Message{
				{Role: provider.RoleTool, Content: []provider.Part{
					{Type: provider.PartToolResult, ToolName: "read", ToolOutput: tc.output},
				}},
			})
			parts := msgs[0]["parts"].([]map[string]any)
			fr := parts[0]["functionResponse"].(map[string]any)
			got, err := json.Marshal(fr["response"])
			if err != nil {
				t.Fatal(err)
			}
			if string(got) != tc.want {
				t.Errorf("response = %s, want %s", got, tc.want)
			}
		})
	}
}

func TestConvertMessages_ToolResultInvalidJSON(t *testing.T) {
	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleTool, Content: []provider.Part{
			{Type: provider.PartToolResult, ToolName: "test", ToolOutput: "not json"},
		}},
	})

	parts := msgs[0]["parts"].([]map[string]any)
	fr := parts[0]["functionResponse"].(map[string]any)
	resp, ok := fr["response"].(map[string]any)
	if !ok {
		t.Fatal("expected wrapped response")
	}
	if resp["result"] != "not json" {
		t.Errorf("response.result = %v, want 'not json'", resp["result"])
	}
}

func TestConvertMessages_Image(t *testing.T) {
	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleUser, Content: []provider.Part{
			{Type: provider.PartImage, URL: "data:image/png;base64,iVBORw0KGgo="},
		}},
	})

	parts := msgs[0]["parts"].([]map[string]any)
	inline, ok := parts[0]["inlineData"].(map[string]any)
	if !ok {
		t.Fatal("expected inlineData")
	}
	if inline["mimeType"] != "image/png" {
		t.Errorf("mimeType = %v, want image/png", inline["mimeType"])
	}
}

func TestConvertMessages_ImageRemoteRef(t *testing.T) {
	// A PartImage carrying a RemoteRef must not be dropped: it should emit a
	// fileData part (or inlineData when the raw bytes are available).
	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleUser, Content: []provider.Part{
			{Type: provider.PartImage, RemoteRef: &provider.RemoteFileRef{
				ID: "files/img1", URI: "https://generativelanguage.googleapis.com/v1beta/files/img1",
				MediaType: "image/png",
			}},
		}},
	})

	parts := msgs[0]["parts"].([]map[string]any)
	fd, ok := parts[0]["fileData"].(map[string]any)
	if !ok {
		t.Fatal("expected fileData for remote image ref")
	}
	if fd["fileUri"] != "https://generativelanguage.googleapis.com/v1beta/files/img1" {
		t.Errorf("fileUri = %v", fd["fileUri"])
	}
	if fd["mimeType"] != "image/png" {
		t.Errorf("mimeType = %v", fd["mimeType"])
	}
}

func TestConvertMessages_ImageRemoteRefWithData(t *testing.T) {
	// When the RemoteRef carries raw bytes, emit inlineData instead of fileData.
	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleUser, Content: []provider.Part{
			{Type: provider.PartImage, RemoteRef: &provider.RemoteFileRef{
				ID: "files/img2", URI: "https://example/files/img2",
				MediaType: "image/png", Data: []byte("raw-png"),
			}},
		}},
	})

	parts := msgs[0]["parts"].([]map[string]any)
	inline, ok := parts[0]["inlineData"].(map[string]any)
	if !ok {
		t.Fatal("expected inlineData for remote image ref with data")
	}
	if inline["data"] != base64.StdEncoding.EncodeToString([]byte("raw-png")) {
		t.Errorf("data = %v", inline["data"])
	}
}

func TestConvertMessages_FileInline(t *testing.T) {
	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleUser, Content: []provider.Part{
			{Type: provider.PartFile, URL: "data:application/pdf;base64,JVBERi0="},
		}},
	})

	parts := msgs[0]["parts"].([]map[string]any)
	inline, ok := parts[0]["inlineData"].(map[string]any)
	if !ok {
		t.Fatal("expected inlineData")
	}
	if inline["mimeType"] != "application/pdf" {
		t.Errorf("mimeType = %v, want application/pdf", inline["mimeType"])
	}
	if inline["data"] != "JVBERi0=" {
		t.Errorf("data = %v, want JVBERi0=", inline["data"])
	}
}

func TestConvertMessages_FileRemoteRef(t *testing.T) {
	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleUser, Content: []provider.Part{
			{Type: provider.PartFile, RemoteRef: &provider.RemoteFileRef{
				ID: "files/abc123", URI: "https://generativelanguage.googleapis.com/v1beta/files/abc123",
				MediaType: "application/pdf",
			}},
		}},
	})

	parts := msgs[0]["parts"].([]map[string]any)
	fd, ok := parts[0]["fileData"].(map[string]any)
	if !ok {
		t.Fatal("expected fileData")
	}
	if fd["fileUri"] != "https://generativelanguage.googleapis.com/v1beta/files/abc123" {
		t.Errorf("fileUri = %v", fd["fileUri"])
	}
	if fd["mimeType"] != "application/pdf" {
		t.Errorf("mimeType = %v", fd["mimeType"])
	}
}

func TestConvertMessages_MergesParallelToolResults(t *testing.T) {
	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleAssistant, Content: []provider.Part{
			{Type: provider.PartToolCall, ToolCallID: "call-1", ToolName: "first", ToolInput: json.RawMessage(`{}`)},
			{Type: provider.PartToolCall, ToolCallID: "call-2", ToolName: "second", ToolInput: json.RawMessage(`{}`)},
		}},
		{Role: provider.RoleTool, Content: []provider.Part{{Type: provider.PartToolResult, ToolCallID: "call-1", ToolName: "first", ToolOutput: `{"value":1}`}}},
		{Role: provider.RoleTool, Content: []provider.Part{{Type: provider.PartToolResult, ToolCallID: "call-2", ToolName: "second", ToolOutput: `{"value":2}`}}},
	})

	if len(msgs) != 2 {
		t.Fatalf("messages = %#v, want one model turn and one merged user turn", msgs)
	}
	parts := msgs[1]["parts"].([]map[string]any)
	if len(parts) != 2 {
		t.Fatalf("parallel function responses = %#v, want two parts in one user turn", parts)
	}
}

func TestConvertMessages_PreservesFunctionCallIDs(t *testing.T) {
	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleAssistant, Content: []provider.Part{{Type: provider.PartToolCall, ToolCallID: "call-1", ToolName: "lookup", ToolInput: json.RawMessage(`{}`)}}},
		{Role: provider.RoleTool, Content: []provider.Part{{Type: provider.PartToolResult, ToolCallID: "call-1", ToolName: "lookup", ToolOutput: `{"ok":true}`}}},
	})

	call := msgs[0]["parts"].([]map[string]any)[0]["functionCall"].(map[string]any)
	response := msgs[1]["parts"].([]map[string]any)[0]["functionResponse"].(map[string]any)
	if call["id"] != "call-1" || response["id"] != "call-1" {
		t.Fatalf("IDs = (%v, %v), want call-1", call["id"], response["id"])
	}
}

func TestParseSSE_PreservesFunctionCallID(t *testing.T) {
	body := strings.NewReader(`data: {"candidates":[{"content":{"parts":[{"functionCall":{"id":"fc-1","name":"lookup","args":{}}}]}}]}` + "\n\n")
	out := make(chan provider.StreamChunk, 8)
	parseSSE(t.Context(), body, out)

	var got string
	for chunk := range out {
		if chunk.Type == provider.ChunkToolCall {
			got = chunk.ToolCallID
		}
	}
	if got != "fc-1" {
		t.Fatalf("ToolCallID = %q, want fc-1", got)
	}
}

func TestParseResponse_PreservesFunctionCallID(t *testing.T) {
	result, err := parseResponse([]byte(`{"candidates":[{"content":{"parts":[{"functionCall":{"id":"fc-1","name":"lookup","args":{}}}]}}]}`))
	if err != nil {
		t.Fatal(err)
	}
	if len(result.ToolCalls) != 1 || result.ToolCalls[0].ID != "fc-1" {
		t.Fatalf("ToolCalls = %#v, want ID fc-1", result.ToolCalls)
	}
}

func TestConvertMessages_FileAndImage(t *testing.T) {
	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleUser, Content: []provider.Part{
			{Type: provider.PartText, Text: "describe"},
			{Type: provider.PartImage, URL: "data:image/png;base64,iVBORw0KGgo="},
			{Type: provider.PartFile, URL: "data:application/pdf;base64,JVBERi0="},
		}},
	})

	parts := msgs[0]["parts"].([]map[string]any)
	if len(parts) != 3 {
		t.Fatalf("got %d parts, want 3", len(parts))
	}
	if _, ok := parts[1]["inlineData"]; !ok {
		t.Error("expected inlineData for image")
	}
	if _, ok := parts[2]["inlineData"]; !ok {
		t.Error("expected inlineData for file")
	}
}

func TestFilePartToContent_RemoteRef(t *testing.T) {
	p := filePartToContent(provider.Part{
		Type: provider.PartFile,
		RemoteRef: &provider.RemoteFileRef{
			URI: "https://example.com/files/abc", MediaType: "application/pdf",
		},
	})
	if p == nil {
		t.Fatal("expected non-nil result")
	}
	fd, ok := p["fileData"].(map[string]any)
	if !ok {
		t.Fatal("expected fileData")
	}
	if fd["fileUri"] != "https://example.com/files/abc" {
		t.Errorf("fileUri = %v", fd["fileUri"])
	}
	if fd["mimeType"] != "application/pdf" {
		t.Errorf("mimeType = %v", fd["mimeType"])
	}
}

func TestFilePartToContent_InlineURL(t *testing.T) {
	p := filePartToContent(provider.Part{
		Type: provider.PartFile,
		URL:  "data:application/pdf;base64,JVBERi0=",
	})
	if p == nil {
		t.Fatal("expected non-nil result")
	}
	inline, ok := p["inlineData"].(map[string]any)
	if !ok {
		t.Fatal("expected inlineData")
	}
	if inline["mimeType"] != "application/pdf" {
		t.Errorf("mimeType = %v", inline["mimeType"])
	}
	if inline["data"] != "JVBERi0=" {
		t.Errorf("data = %v, want JVBERi0=", inline["data"])
	}
}

func TestFilePartToContent_EmptyURL(t *testing.T) {
	p := filePartToContent(provider.Part{
		Type: provider.PartFile,
		URL:  "",
	})
	if p != nil {
		t.Error("expected nil for empty URL")
	}
}

func TestFilePartToContent_InvalidURL(t *testing.T) {
	p := filePartToContent(provider.Part{
		Type: provider.PartFile,
		URL:  "not-a-data-url",
	})
	if p != nil {
		t.Error("expected nil for invalid URL")
	}
}

func TestHasRemoteRef_Google(t *testing.T) {
	if hasRemoteRef(nil) {
		t.Error("nil should return false")
	}
	if hasRemoteRef([]provider.Message{}) {
		t.Error("empty should return false")
	}
	if hasRemoteRef([]provider.Message{
		{Role: provider.RoleUser, Content: []provider.Part{
			{Type: provider.PartText, Text: "hi"},
		}},
	}) {
		t.Error("no RemoteRef should return false")
	}
	if !hasRemoteRef([]provider.Message{
		{Role: provider.RoleUser, Content: []provider.Part{
			{Type: provider.PartFile, RemoteRef: &provider.RemoteFileRef{ID: "f1"}},
		}},
	}) {
		t.Error("has RemoteRef should return true")
	}
}

func TestHttpcParseDataURL(t *testing.T) {
	mt, data, ok := httpc.ParseDataURL("data:application/pdf;base64,JVBERi0=")
	if !ok {
		t.Fatal("expected ok")
	}
	if mt != "application/pdf" {
		t.Errorf("mediaType = %q", mt)
	}
	if data != "JVBERi0=" {
		t.Errorf("data = %q", data)
	}

	_, _, ok = httpc.ParseDataURL("")
	if ok {
		t.Error("expected not ok for empty")
	}
	_, _, ok = httpc.ParseDataURL("https://example.com/file.pdf")
	if ok {
		t.Error("expected not ok for non-data URL")
	}
	_, _, ok = httpc.ParseDataURL("data:invalid")
	if ok {
		t.Error("expected not ok for invalid data URL")
	}
}

func TestChat_FileUploader_Google(t *testing.T) {
	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"))
	uploader, ok := model.(provider.FileUploadCapableModel)
	if !ok {
		t.Fatal("chatModel should implement FileUploadCapableModel")
	}
	if uploader.FileUploader() == nil {
		t.Error("FileUploader() should return non-nil")
	}
}

func TestFileUploader_UploadFile_Google(t *testing.T) {
	server := httptest.NewServer(resumableUploadHandler(func(r *http.Request) {
		if r.Method == http.MethodPut {
			// Finalize phase: verify the upload command and raw body.
			if r.Header.Get("X-Goog-Upload-Command") != "upload, finalize" {
				t.Errorf("finalize command = %q", r.Header.Get("X-Goog-Upload-Command"))
			}
			if r.Header.Get("X-Goog-Upload-Offset") != "0" {
				t.Errorf("offset = %q", r.Header.Get("X-Goog-Upload-Offset"))
			}
			b, _ := io.ReadAll(r.Body)
			if string(b) != "fake-pdf-content" {
				t.Errorf("upload body = %q", string(b))
			}
			return
		}
		// Start phase.
		if r.URL.Path != "/upload/v1beta/files" {
			t.Errorf("path = %q, want /upload/v1beta/files", r.URL.Path)
		}
		if r.Method != "POST" {
			t.Errorf("method = %q, want POST", r.Method)
		}
		if r.Header.Get("x-goog-api-key") != "test-key" {
			t.Errorf("x-goog-api-key = %q", r.Header.Get("x-goog-api-key"))
		}
		if r.Header.Get("X-Goog-Upload-Protocol") != "resumable" {
			t.Errorf("protocol = %q", r.Header.Get("X-Goog-Upload-Protocol"))
		}
		if r.Header.Get("X-Goog-Upload-Command") != "start" {
			t.Errorf("command = %q", r.Header.Get("X-Goog-Upload-Command"))
		}
		if r.Header.Get("X-Goog-Upload-Header-Content-Length") != "16" {
			t.Errorf("content-length header = %q", r.Header.Get("X-Goog-Upload-Header-Content-Length"))
		}
		if r.Header.Get("X-Goog-Upload-Header-Content-Type") != "application/pdf" {
			t.Errorf("content-type header = %q", r.Header.Get("X-Goog-Upload-Header-Content-Type"))
		}
	}, `{"file":{"name":"files/abc123","uri":"https://generativelanguage.googleapis.com/v1beta/files/abc123","mimeType":"application/pdf","sizeBytes":"1234","expirationTime":"2025-01-01T00:00:00Z","displayName":"test.pdf","state":"ACTIVE"}}`))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	uploader := model.(provider.FileUploadCapableModel).FileUploader()

	ref, err := uploader.UploadFile(t.Context(), provider.FileUpload{
		Reader:    strings.NewReader("fake-pdf-content"),
		Filename:  "test.pdf",
		MediaType: "application/pdf",
	})
	if err != nil {
		t.Fatalf("UploadFile error: %v", err)
	}
	if ref.ID != "files/abc123" {
		t.Errorf("ref.ID = %q, want files/abc123", ref.ID)
	}
	if ref.URI != "https://generativelanguage.googleapis.com/v1beta/files/abc123" {
		t.Errorf("ref.URI = %q", ref.URI)
	}
	if ref.Filename != "test.pdf" {
		t.Errorf("ref.Filename = %q", ref.Filename)
	}
	if ref.MediaType != "application/pdf" {
		t.Errorf("ref.MediaType = %q", ref.MediaType)
	}
	if ref.Provider != "google" {
		t.Errorf("ref.Provider = %q", ref.Provider)
	}
	if ref.ExpiresAt.IsZero() {
		t.Error("expected non-zero ExpiresAt")
	}
	if len(ref.Data) == 0 {
		t.Error("ref.Data should contain file bytes")
	}
}

func TestFileUploader_UploadFile_Google_StartBodyGolden(t *testing.T) {
	// REQUEST-direction contract test for audit #33: the START phase of the
	// 2-phase resumable upload must POST the exact metadata JSON body
	// {"file":{"displayName":...,"mimeType":...}} (no extraneous fields) and
	// carry the X-Goog-Upload-* headers. The UPLOAD+FINALIZE phase must send
	// the raw bytes with X-Goog-Upload-Command: "upload, finalize".
	var startBody string
	server := httptest.NewServer(resumableUploadHandler(func(r *http.Request) {
		if r.Header.Get("X-Goog-Upload-Command") == "start" {
			b, _ := io.ReadAll(r.Body)
			startBody = string(b)
		}
	}, `{"file":{"name":"files/abc123","uri":"https://generativelanguage.googleapis.com/v1beta/files/abc123","mimeType":"application/pdf","sizeBytes":"16","expirationTime":"2025-01-01T00:00:00Z","displayName":"test.pdf","state":"ACTIVE"}}`))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	ref, err := model.(provider.FileUploadCapableModel).FileUploader().UploadFile(t.Context(), provider.FileUpload{
		Reader: strings.NewReader("fake-pdf-content"), Filename: "test.pdf", MediaType: "application/pdf",
	})
	if err != nil {
		t.Fatalf("UploadFile error: %v", err)
	}

	// START body must be exactly the metadata envelope.
	const wantStart = `{"file":{"displayName":"test.pdf","mimeType":"application/pdf"}}`
	if startBody != wantStart {
		t.Errorf("START body = %s, want %s", startBody, wantStart)
	}
	// sizeBytes is serialized by the GenAI API as a JSON string (proto3 int64);
	// it must decode into SizeBytes without error.
	if ref.ID != "files/abc123" {
		t.Errorf("ref.ID = %q, want files/abc123", ref.ID)
	}
}

func TestFileUploader_UploadFile_Google_ResumableMissingURL(t *testing.T) {
	// The START phase must return an X-Goog-Upload-URL; without it the upload
	// cannot proceed and should error out.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusOK)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	uploader := model.(provider.FileUploadCapableModel).FileUploader()

	_, err := uploader.UploadFile(t.Context(), provider.FileUpload{
		Reader: strings.NewReader("data"), Filename: "test.txt", MediaType: "text/plain",
	})
	if err == nil || !strings.Contains(err.Error(), "X-Goog-Upload-URL") {
		t.Fatalf("error = %v, want missing X-Goog-Upload-URL error", err)
	}
}

func TestFileUploader_UploadFile_Google_SizeBytesString(t *testing.T) {
	// The GenAI API serializes the proto3 int64 sizeBytes field as a JSON
	// string (e.g. "123456789"). This is the real wire format and must decode.
	server := httptest.NewServer(resumableUploadHandler(nil,
		`{"file":{"name":"files/sz","uri":"https://example/files/sz","mimeType":"application/pdf","sizeBytes":"123456789","displayName":"big.pdf","state":"ACTIVE"}}`))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	ref, err := model.(provider.FileUploadCapableModel).FileUploader().UploadFile(t.Context(), provider.FileUpload{
		Reader: strings.NewReader("data"), Filename: "big.pdf", MediaType: "application/pdf",
	})
	if err != nil {
		t.Fatalf("UploadFile error: %v", err)
	}
	if ref.ID != "files/sz" {
		t.Errorf("ref.ID = %q", ref.ID)
	}
}

func TestFileUploader_UploadFile_Google_SizeBytesNumber(t *testing.T) {
	// Some servers emit sizeBytes as a plain JSON number; SizeBytes must accept
	// that form too.
	server := httptest.NewServer(resumableUploadHandler(nil,
		`{"file":{"name":"files/szn","uri":"https://example/files/szn","mimeType":"application/pdf","sizeBytes":987654321,"displayName":"big.pdf","state":"ACTIVE"}}`))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	ref, err := model.(provider.FileUploadCapableModel).FileUploader().UploadFile(t.Context(), provider.FileUpload{
		Reader: strings.NewReader("data"), Filename: "big.pdf", MediaType: "application/pdf",
	})
	if err != nil {
		t.Fatalf("UploadFile error: %v", err)
	}
	if ref.ID != "files/szn" {
		t.Errorf("ref.ID = %q", ref.ID)
	}
}

func TestFileUploader_UploadFile_Google_SuccessBodyBounded(t *testing.T) {
	t.Run("oversized success body rejected", func(t *testing.T) {
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			switch r.Header.Get("X-Goog-Upload-Command") {
			case "start":
				w.Header().Set("X-Goog-Upload-URL", "http://"+r.Host+"/upload-session")
				w.WriteHeader(http.StatusOK)
				return
			case "upload, finalize":
				w.Header().Set("Content-Type", "application/json")
				_, _ = w.Write(bytes.Repeat([]byte{' '}, int(maxGoogleFileResponseBytes)+2))
				return
			}
			http.Error(w, "unexpected", http.StatusInternalServerError)
		}))
		defer server.Close()

		model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
		_, err := model.(provider.FileUploadCapableModel).FileUploader().UploadFile(t.Context(), provider.FileUpload{
			Reader: strings.NewReader("data"), Filename: "big.pdf", MediaType: "application/pdf",
		})
		if err == nil {
			t.Fatal("expected error for oversized success body, got nil")
		}
		if !strings.Contains(err.Error(), "exceeds") {
			t.Errorf("err = %v, want substring 'exceeds'", err)
		}
	})

	t.Run("normal success body parses", func(t *testing.T) {
		server := httptest.NewServer(resumableUploadHandler(nil,
			`{"file":{"name":"files/ok","uri":"https://example/files/ok","mimeType":"application/pdf","sizeBytes":"4","displayName":"a.pdf","state":"ACTIVE"}}`))
		defer server.Close()

		model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
		ref, err := model.(provider.FileUploadCapableModel).FileUploader().UploadFile(t.Context(), provider.FileUpload{
			Reader: strings.NewReader("data"), Filename: "a.pdf", MediaType: "application/pdf",
		})
		if err != nil {
			t.Fatalf("UploadFile error: %v", err)
		}
		if ref.ID != "files/ok" {
			t.Errorf("ref.ID = %q, want files/ok", ref.ID)
		}
	})
}

// Round-5 fix: an error while reading the upload success body must propagate.
func TestFileUploader_UploadFile_Google_ReadError(t *testing.T) {
	transport := googleRoundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.Method == http.MethodPut {
			// UPLOAD+FINALIZE phase: the success body read fails.
			return &http.Response{
				StatusCode: http.StatusOK,
				Body:       errReadCloser{},
				Header:     make(http.Header),
			}, nil
		}
		// START phase: return a valid same-origin upload URL.
		h := make(http.Header)
		h.Set("X-Goog-Upload-URL", "http://localhost/upload-session")
		return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader("")), Header: h}, nil
	})
	model := Chat("gemini-2.5-flash",
		WithAPIKey("test-key"),
		WithBaseURL("http://localhost"),
		WithHTTPClient(&http.Client{Transport: transport}),
	)
	_, err := model.(provider.FileUploadCapableModel).FileUploader().UploadFile(t.Context(), provider.FileUpload{
		Reader: strings.NewReader("data"), Filename: "a.pdf", MediaType: "application/pdf",
	})
	if err == nil {
		t.Fatal("expected error from read failure")
	}
	if !strings.Contains(err.Error(), "reading response") {
		t.Errorf("expected 'reading response' error, got: %v", err)
	}
}

func TestFileUploader_UploadFile_Google_ProcessingToActive(t *testing.T) {
	var polls int
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Header.Get("X-Goog-Upload-Command") {
		case "start":
			w.Header().Set("X-Goog-Upload-URL", "http://"+r.Host+"/upload-session")
			w.WriteHeader(http.StatusOK)
			return
		case "upload, finalize":
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprint(w, `{"file":{"name":"files/async","uri":"https://example/files/async","mimeType":"application/pdf","displayName":"async.pdf","state":"PROCESSING"}}`)
			return
		}
		polls++
		_, _ = fmt.Fprintf(w, `{"name":"files/async","uri":"https://example/files/async","mimeType":"application/pdf","displayName":"async.pdf","state":"%s"}`, map[bool]string{true: "ACTIVE", false: "PROCESSING"}[polls > 1])
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	ref, err := model.(provider.FileUploadCapableModel).FileUploader().UploadFile(t.Context(), provider.FileUpload{
		Reader: strings.NewReader("data"), Filename: "async.pdf", MediaType: "application/pdf",
	})
	if err != nil {
		t.Fatalf("UploadFile error: %v", err)
	}
	if ref.ID != "files/async" || polls != 2 {
		t.Fatalf("ref=%+v polls=%d, want active ref after 2 polls", ref, polls)
	}
}

func TestFileUploader_UploadFile_Google_FailedProcessing(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Header.Get("X-Goog-Upload-Command") {
		case "start":
			w.Header().Set("X-Goog-Upload-URL", "http://"+r.Host+"/upload-session")
			w.WriteHeader(http.StatusOK)
			return
		case "upload, finalize":
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprint(w, `{"file":{"name":"files/failed","state":"FAILED","error":{"message":"unsupported format"}}}`)
			return
		}
		w.WriteHeader(http.StatusBadRequest)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	_, err := model.(provider.FileUploadCapableModel).FileUploader().UploadFile(t.Context(), provider.FileUpload{
		Reader: strings.NewReader("data"), Filename: "bad.pdf", MediaType: "application/pdf",
	})
	if err == nil || !strings.Contains(err.Error(), "unsupported format") {
		t.Fatalf("error = %v, want processing error", err)
	}
}

func TestFileUploader_UploadFile_Google_ContextCancelledWhileProcessing(t *testing.T) {
	polling := make(chan struct{})
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Header.Get("X-Goog-Upload-Command") {
		case "start":
			w.Header().Set("X-Goog-Upload-URL", "http://"+r.Host+"/upload-session")
			w.WriteHeader(http.StatusOK)
			return
		case "upload, finalize":
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprint(w, `{"file":{"name":"files/wait","state":"PROCESSING"}}`)
			return
		}
		close(polling)
		_, _ = fmt.Fprint(w, `{"file":{"name":"files/wait","state":"PROCESSING"}}`)
	}))
	defer server.Close()

	ctx, cancel := context.WithCancel(t.Context())
	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	done := make(chan error, 1)
	go func() {
		_, err := model.(provider.FileUploadCapableModel).FileUploader().UploadFile(ctx, provider.FileUpload{
			Reader: strings.NewReader("data"), Filename: "wait.pdf", MediaType: "application/pdf",
		})
		done <- err
	}()
	<-polling
	cancel()
	if err := <-done; err != context.Canceled {
		t.Fatalf("error = %v, want context.Canceled", err)
	}
}

func TestWaitForFile_UnknownState(t *testing.T) {
	u := &fileUploader{}
	_, err := u.waitForFile(t.Context(), googleFile{State: "BROKEN"})
	if err == nil || !strings.Contains(err.Error(), "unknown file state") {
		t.Fatalf("error = %v, want unknown state error", err)
	}
}

func TestWaitForFile_FailedWithoutMessage(t *testing.T) {
	u := &fileUploader{}
	_, err := u.waitForFile(t.Context(), googleFile{State: "FAILED"})
	if err == nil || err.Error() != "google: file processing failed" {
		t.Fatalf("error = %v, want generic processing error", err)
	}
}

func TestWaitForFile_TokenError(t *testing.T) {
	u := &fileUploader{opts: options{tokenSource: failTokenSource{}, baseURL: "http://example.com"}}
	_, err := u.waitForFile(t.Context(), googleFile{State: "PROCESSING"})
	if err == nil || !strings.Contains(err.Error(), "resolving auth token") {
		t.Fatalf("error = %v, want token error", err)
	}
}

func TestWaitForFile_HTTPError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = fmt.Fprint(w, `{"error":{"message":"not ready"}}`)
	}))
	defer server.Close()

	u := &fileUploader{opts: options{tokenSource: provider.StaticToken("test-key"), baseURL: server.URL, headers: map[string]string{"X-Test": "value"}}}
	_, err := u.waitForFile(t.Context(), googleFile{State: "PROCESSING", Name: "files/wait"})
	if err == nil {
		t.Fatal("expected HTTP error")
	}
}

func TestWaitForFile_ContextCancelledBeforePoll(t *testing.T) {
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	u := &fileUploader{}
	_, err := u.waitForFile(ctx, googleFile{State: "PROCESSING"})
	if err != context.Canceled {
		t.Fatalf("error = %v, want context.Canceled", err)
	}
}

func TestWaitForFile_InvalidJSON(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, _ = fmt.Fprint(w, "not-json")
	}))
	defer server.Close()

	u := &fileUploader{opts: options{tokenSource: provider.StaticToken("test-key"), baseURL: server.URL}}
	_, err := u.waitForFile(t.Context(), googleFile{State: "PROCESSING", Name: "files/wait"})
	if err == nil || !strings.Contains(err.Error(), "decoding response") {
		t.Fatalf("error = %v, want decode error", err)
	}
}

func TestWaitForFile_RequestCreationError(t *testing.T) {
	u := &fileUploader{opts: options{tokenSource: provider.StaticToken("test-key"), baseURL: "http://example.com/\n"}}
	_, err := u.waitForFile(t.Context(), googleFile{State: "PROCESSING", Name: "files/wait"})
	if err == nil || !strings.Contains(err.Error(), "creating request") {
		t.Fatalf("error = %v, want request creation error", err)
	}
}

func TestWaitForFile_HTTPClientError(t *testing.T) {
	u := &fileUploader{opts: options{
		tokenSource: provider.StaticToken("test-key"),
		baseURL:     "http://example.com",
		httpClient: &http.Client{Transport: googleRoundTripFunc(func(*http.Request) (*http.Response, error) {
			return nil, errors.New("transport failed")
		})},
	}}
	_, err := u.waitForFile(t.Context(), googleFile{State: "PROCESSING", Name: "files/wait"})
	if err == nil || !strings.Contains(err.Error(), "sending request") {
		t.Fatalf("error = %v, want HTTP client error", err)
	}
}

func TestWaitForFile_ResponseReadError(t *testing.T) {
	u := &fileUploader{opts: options{
		tokenSource: provider.StaticToken("test-key"),
		baseURL:     "http://example.com",
		httpClient: &http.Client{Transport: googleRoundTripFunc(func(*http.Request) (*http.Response, error) {
			return &http.Response{StatusCode: http.StatusOK, Body: &failReader{}}, nil
		})},
	}}
	_, err := u.waitForFile(t.Context(), googleFile{State: "PROCESSING", Name: "files/wait"})
	if err == nil || !strings.Contains(err.Error(), "reading response") {
		t.Fatalf("error = %v, want response read error", err)
	}
}

func TestFileUploader_UploadFile_Google_HTTPError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusBadRequest)
		_, _ = fmt.Fprint(w, `{"error":{"message":"bad request"}}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	uploader := model.(provider.FileUploadCapableModel).FileUploader()

	_, err := uploader.UploadFile(t.Context(), provider.FileUpload{
		Reader:    strings.NewReader("data"),
		Filename:  "test.pdf",
		MediaType: "application/pdf",
	})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestFileUploader_UploadFile_Google_STARTRefusesRedirect(t *testing.T) {
	// The phase-1 START request must refuse to follow redirects so the
	// x-goog-api-key (and provider headers) are never forwarded to a redirect
	// target. A server that redirects the START POST must not be followed.
	var redirected atomic.Bool
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/redirect-target" {
			redirected.Store(true)
			w.WriteHeader(http.StatusOK)
			return
		}
		http.Redirect(w, r, "http://"+r.Host+"/redirect-target", http.StatusTemporaryRedirect)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	_, err := model.(provider.FileUploadCapableModel).FileUploader().UploadFile(t.Context(), provider.FileUpload{
		Reader: strings.NewReader("data"), Filename: "test.pdf", MediaType: "application/pdf",
	})
	if err == nil {
		t.Fatal("expected error from non-200 START response")
	}
	if redirected.Load() {
		t.Fatal("START request followed a redirect")
	}
}

func TestFileUploader_UploadFile_Google_RejectsCrossOriginUploadURL(t *testing.T) {
	// SSRF defense (FINDING-001): the START phase supplies an X-Goog-Upload-URL
	// pointing at a foreign host. UploadFile must refuse to PUT the file bytes
	// (and the x-goog-api-key) to that host, and the foreign host must never be
	// contacted.
	var externalCalls atomic.Int32
	external := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		externalCalls.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer external.Close()

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Goog-Upload-Command") == "start" {
			w.Header().Set("X-Goog-Upload-URL", external.URL+"/upload-session")
			w.WriteHeader(http.StatusOK)
			return
		}
		w.WriteHeader(http.StatusInternalServerError)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	_, err := model.(provider.FileUploadCapableModel).FileUploader().UploadFile(t.Context(), provider.FileUpload{
		Reader: strings.NewReader("data"), Filename: "test.pdf", MediaType: "application/pdf",
	})
	if err == nil || !strings.Contains(err.Error(), "configured API origin") {
		t.Fatalf("error = %v, want configured API origin error", err)
	}
	if externalCalls.Load() != 0 {
		t.Fatalf("cross-origin upload endpoint called %d times", externalCalls.Load())
	}
}

func TestFileUploader_UploadFile_Google_SendingUploadRequestError(t *testing.T) {
	// A transport failure on the UPLOAD+FINALIZE PUT must surface the
	// "sending upload request" error. The START phase returns a same-origin
	// upload URL; the PUT then hits a transport that fails.
	transport := googleRoundTripFunc(func(r *http.Request) (*http.Response, error) {
		if r.Method == http.MethodPost {
			return &http.Response{
				StatusCode: http.StatusOK,
				Header: http.Header{
					"X-Goog-Upload-Url": {"http://example.com/upload-session"},
				},
				Body: io.NopCloser(strings.NewReader("")),
			}, nil
		}
		return nil, errors.New("transport failed on upload")
	})
	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL("http://example.com"), WithHTTPClient(&http.Client{Transport: transport}))
	_, err := model.(provider.FileUploadCapableModel).FileUploader().UploadFile(t.Context(), provider.FileUpload{
		Reader: strings.NewReader("data"), Filename: "test.pdf", MediaType: "application/pdf",
	})
	if err == nil || !strings.Contains(err.Error(), "sending upload request") {
		t.Fatalf("error = %v, want sending upload request error", err)
	}
}

func TestFileUploader_UploadFile_Google_RejectsCrossOriginUploadRedirect(t *testing.T) {
	// Redirect protection (FINDING-001): a same-origin upload session that
	// redirects to a foreign host must be refused, and the foreign host must
	// never receive the file bytes or the x-goog-api-key.
	var externalCalls atomic.Int32
	external := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		externalCalls.Add(1)
		w.WriteHeader(http.StatusOK)
	}))
	defer external.Close()

	var serverURL string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/upload/v1beta/files":
			w.Header().Set("X-Goog-Upload-URL", serverURL+"/upload-session")
			w.WriteHeader(http.StatusOK)
		case "/upload-session":
			http.Redirect(w, r, external.URL+"/steal", http.StatusFound)
		default:
			w.WriteHeader(http.StatusBadRequest)
		}
	}))
	defer server.Close()
	serverURL = server.URL

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL), WithHeaders(map[string]string{"X-Custom": "value"}))
	_, err := model.(provider.FileUploadCapableModel).FileUploader().UploadFile(t.Context(), provider.FileUpload{
		Reader: strings.NewReader("data"), Filename: "test.pdf", MediaType: "application/pdf",
	})
	if err == nil || !strings.Contains(err.Error(), "cross-origin redirect") {
		t.Fatalf("error = %v, want cross-origin redirect error", err)
	}
	if externalCalls.Load() != 0 {
		t.Fatalf("cross-origin redirect target called %d times", externalCalls.Load())
	}
}

func TestFileUploader_UploadFile_Google_UsesPreviousCheckRedirect(t *testing.T) {
	// uploadHTTPClient must delegate to a pre-existing CheckRedirect on the
	// configured client for same-origin redirects.
	var prevCalled atomic.Int32
	client := &http.Client{
		CheckRedirect: func(_ *http.Request, _ []*http.Request) error {
			prevCalled.Add(1)
			return nil
		},
	}
	var serverURL string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/upload/v1beta/files":
			w.Header().Set("X-Goog-Upload-URL", serverURL+"/upload-session")
			w.WriteHeader(http.StatusOK)
		case "/upload-session":
			http.Redirect(w, r, serverURL+"/finalize", http.StatusFound)
		case "/finalize":
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprint(w, `{"file":{"name":"files/pc","uri":"https://example/files/pc","mimeType":"application/pdf","sizeBytes":"1","displayName":"pc.pdf","state":"ACTIVE"}}`)
		default:
			w.WriteHeader(http.StatusBadRequest)
		}
	}))
	defer server.Close()
	serverURL = server.URL

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL), WithHTTPClient(client))
	ref, err := model.(provider.FileUploadCapableModel).FileUploader().UploadFile(t.Context(), provider.FileUpload{
		Reader: strings.NewReader("data"), Filename: "pc.pdf", MediaType: "application/pdf",
	})
	if err != nil {
		t.Fatalf("UploadFile error: %v", err)
	}
	if ref.ID != "files/pc" {
		t.Errorf("ref.ID = %q", ref.ID)
	}
	if prevCalled.Load() == 0 {
		t.Error("previous CheckRedirect was not called")
	}
}

func TestFileUploader_UploadFile_Google_StopsAfterRedirectLimit(t *testing.T) {
	// A same-origin redirect loop must eventually be stopped by the redirect
	// cap in uploadHTTPClient.
	var serverURL string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/upload/v1beta/files":
			w.Header().Set("X-Goog-Upload-URL", serverURL+"/upload-session")
			w.WriteHeader(http.StatusOK)
		case "/upload-session":
			http.Redirect(w, r, serverURL+"/upload-session", http.StatusFound)
		default:
			w.WriteHeader(http.StatusBadRequest)
		}
	}))
	defer server.Close()
	serverURL = server.URL

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	_, err := model.(provider.FileUploadCapableModel).FileUploader().UploadFile(t.Context(), provider.FileUpload{
		Reader: strings.NewReader("data"), Filename: "test.pdf", MediaType: "application/pdf",
	})
	if err == nil || !strings.Contains(err.Error(), "stopped after 10 redirects") {
		t.Fatalf("error = %v, want stopped after 10 redirects error", err)
	}
}

func TestFileUploader_UploadFile_Google_AllowsSameOriginUploadRedirect(t *testing.T) {
	// A same-origin redirect during the upload phase must be followed so the
	// resumable protocol works with servers that bounce the session URL.
	var serverURL string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/upload/v1beta/files":
			w.Header().Set("X-Goog-Upload-URL", serverURL+"/upload-session")
			w.WriteHeader(http.StatusOK)
		case "/upload-session":
			http.Redirect(w, r, serverURL+"/finalize", http.StatusFound)
		case "/finalize":
			w.Header().Set("Content-Type", "application/json")
			_, _ = fmt.Fprint(w, `{"file":{"name":"files/redirected","uri":"https://example/files/redirected","mimeType":"application/pdf","sizeBytes":"5","displayName":"r.pdf","state":"ACTIVE"}}`)
		default:
			w.WriteHeader(http.StatusBadRequest)
		}
	}))
	defer server.Close()
	serverURL = server.URL

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	ref, err := model.(provider.FileUploadCapableModel).FileUploader().UploadFile(t.Context(), provider.FileUpload{
		Reader: strings.NewReader("data"), Filename: "r.pdf", MediaType: "application/pdf",
	})
	if err != nil {
		t.Fatalf("UploadFile error: %v", err)
	}
	if ref.ID != "files/redirected" {
		t.Errorf("ref.ID = %q", ref.ID)
	}
}

func TestSizeBytes_UnmarshalJSON(t *testing.T) {
	var s SizeBytes
	if err := json.Unmarshal([]byte(`"123"`), &s); err != nil || s != 123 {
		t.Fatalf("string form: s=%d err=%v", s, err)
	}
	if err := json.Unmarshal([]byte(`456`), &s); err != nil || s != 456 {
		t.Fatalf("number form: s=%d err=%v", s, err)
	}
	if err := json.Unmarshal([]byte(`"abc"`), &s); err == nil {
		t.Fatal("want error for non-numeric string")
	}
	// Direct calls to UnmarshalJSON cover the inner decode-error branches that
	// json.Unmarshal itself rejects before dispatching.
	if err := s.UnmarshalJSON([]byte(`"\x"`)); err == nil {
		t.Fatal("want error for invalid string escape")
	}
	if err := s.UnmarshalJSON([]byte(`true`)); err == nil {
		t.Fatal("want error for non-number JSON value")
	}
}

func TestValidateResourceName(t *testing.T) {
	for _, name := range []string{"files/abc123", "files/ok", "operations/123"} {
		if err := validateResourceName(name); err != nil {
			t.Errorf("validateResourceName(%q) = %v, want nil", name, err)
		}
	}
	// Literal and percent-encoded traversal variants must all be rejected. The
	// percent-encoded forms ("..%2f", "..%2e%2e%2f", ...) previously bypassed
	// the naive ../ check because the server decodes them after the ID is
	// interpolated into the URL.
	for _, name := range []string{
		"", "/files/x", "files/../x", "files/..\\x",
		"..%2f..%2fadmin", "..%2e%2e%2f", "%2e%2e%2f", "files/%2e%2e/admin",
	} {
		if err := validateResourceName(name); err == nil {
			t.Errorf("validateResourceName(%q) = nil, want error", name)
		}
	}
}

func TestEscapeResourcePath(t *testing.T) {
	// The collection/id separator ("/") is preserved so real names keep their
	// meaning, while each segment is escaped to neutralize special characters.
	for _, tt := range []struct{ in, want string }{
		{"files/abc123", "files/abc123"},
		{"operations/123", "operations/123"},
		{"files/a b", "files/a%20b"},
		{"files/a?b#c", "files/a%3Fb%23c"},
	} {
		if got := escapeResourcePath(tt.in); got != tt.want {
			t.Errorf("escapeResourcePath(%q) = %q, want %q", tt.in, got, tt.want)
		}
	}
}

func TestWaitForFile_UnsafeName(t *testing.T) {
	u := &fileUploader{opts: options{tokenSource: provider.StaticToken("test-key"), baseURL: "http://example.com"}}
	_, err := u.waitForFile(t.Context(), googleFile{State: "PROCESSING", Name: "files/../../admin"})
	if err == nil || !strings.Contains(err.Error(), "path traversal") {
		t.Fatalf("error = %v, want path traversal error", err)
	}
}

func TestFileUploader_DeleteFile_UnsafeID(t *testing.T) {
	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL("http://example.com"))
	uploader := model.(provider.FileUploadCapableModel).FileUploader()
	err := uploader.DeleteFile(t.Context(), provider.RemoteFileRef{ID: "files/../../admin"})
	if err == nil || !strings.Contains(err.Error(), "path traversal") {
		t.Fatalf("error = %v, want path traversal error", err)
	}
}

func TestFileUploader_UploadFile_Google_UploadPhaseHTTPError(t *testing.T) {
	// When the UPLOAD+FINALIZE phase returns a non-200 status, the response
	// must be turned into a parsed HTTP error via ParseHTTPErrorWithHeaders
	// (file.go:127-129).
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.Header.Get("X-Goog-Upload-Command") {
		case "start":
			w.Header().Set("X-Goog-Upload-URL", "http://"+r.Host+"/upload-session")
			w.WriteHeader(http.StatusOK)
		case "upload, finalize":
			w.WriteHeader(http.StatusBadRequest)
			_, _ = fmt.Fprint(w, `{"error":{"message":"upload rejected"}}`)
		default:
			w.WriteHeader(http.StatusBadRequest)
		}
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	_, err := model.(provider.FileUploadCapableModel).FileUploader().UploadFile(t.Context(), provider.FileUpload{
		Reader: strings.NewReader("data"), Filename: "test.pdf", MediaType: "application/pdf",
	})
	if err == nil || !strings.Contains(err.Error(), "upload rejected") {
		t.Fatalf("error = %v, want upload rejected error", err)
	}
}

func TestFileUploader_httpClient_ReturnsConfiguredClient(t *testing.T) {
	// httpClient() must return the caller-supplied client when opts.httpClient
	// is non-nil (file.go:148).
	custom := &http.Client{}
	u := &fileUploader{opts: options{httpClient: custom}}
	if got := u.httpClient(); got != custom {
		t.Errorf("httpClient() = %v, want the configured client", got)
	}
}

func TestFileUploader_DeleteFile_Google(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1beta/files/abc123" {
			t.Errorf("path = %q, want /v1beta/files/abc123", r.URL.Path)
		}
		if r.Method != "DELETE" {
			t.Errorf("method = %q, want DELETE", r.Method)
		}
		if r.Header.Get("x-goog-api-key") != "test-key" {
			t.Errorf("x-goog-api-key = %q", r.Header.Get("x-goog-api-key"))
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	uploader := model.(provider.FileUploadCapableModel).FileUploader()

	err := uploader.DeleteFile(t.Context(), provider.RemoteFileRef{ID: "files/abc123"})
	if err != nil {
		t.Fatalf("DeleteFile error: %v", err)
	}
}

func TestFileUploader_DeleteFile_Google_EscapesSpecialChars(t *testing.T) {
	// Defense-in-depth: a caller-supplied ID with special characters must be
	// path-escaped before interpolation (file.go DeleteFile), so the request
	// hits the escaped path rather than smuggling query/fragment delimiters.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.URL.EscapedPath(); got != "/v1beta/files/a%20b%3Fc" {
			t.Errorf("escaped path = %q, want /v1beta/files/a%%20b%%3Fc", got)
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	uploader := model.(provider.FileUploadCapableModel).FileUploader()

	err := uploader.DeleteFile(t.Context(), provider.RemoteFileRef{ID: "files/a b?c"})
	if err != nil {
		t.Fatalf("DeleteFile error: %v", err)
	}
}

func TestFileUploader_DeleteFile_Google_HTTPError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.WriteHeader(http.StatusNotFound)
		_, _ = fmt.Fprint(w, `{"error":{"message":"file not found"}}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	uploader := model.(provider.FileUploadCapableModel).FileUploader()

	err := uploader.DeleteFile(t.Context(), provider.RemoteFileRef{ID: "nonexistent"})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestFileUploader_UploadFile_EmptyMediaType_Google(t *testing.T) {
	server := httptest.NewServer(resumableUploadHandler(func(r *http.Request) {
		if r.Method == http.MethodPut {
			return
		}
		// Start phase: content type should be detected from the raw bytes.
		if r.Header.Get("X-Goog-Upload-Header-Content-Type") == "" {
			t.Error("content-type header should be detected when MediaType is empty")
		}
	}, `{"file":{"name":"files/mediatype","uri":"https://generativelanguage.googleapis.com/v1beta/files/mediatype","mimeType":"application/octet-stream","sizeBytes":"3","displayName":"test.bin","state":"ACTIVE"}}`))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	uploader := model.(provider.FileUploadCapableModel).FileUploader()

	ref, err := uploader.UploadFile(t.Context(), provider.FileUpload{
		Reader:   strings.NewReader("abc"),
		Filename: "test.bin",
	})
	if err != nil {
		t.Fatalf("UploadFile error: %v", err)
	}
	if ref.ID != "files/mediatype" {
		t.Errorf("ref.ID = %q", ref.ID)
	}
	if ref.MediaType == "" {
		t.Error("MediaType should be detected from content")
	}
}

func TestFileUploader_UploadFile_InvalidJSON_Google(t *testing.T) {
	server := httptest.NewServer(resumableUploadHandler(nil, `not-json`))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	uploader := model.(provider.FileUploadCapableModel).FileUploader()

	_, err := uploader.UploadFile(t.Context(), provider.FileUpload{
		Reader:    strings.NewReader("data"),
		Filename:  "test.txt",
		MediaType: "text/plain",
	})
	if err == nil {
		t.Fatal("expected error for invalid JSON response")
	}
}

func TestFileUploader_UploadFile_ReadError_Google(t *testing.T) {
	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"))
	uploader := model.(provider.FileUploadCapableModel).FileUploader()

	_, err := uploader.UploadFile(t.Context(), provider.FileUpload{
		Reader:    &failReader{},
		Filename:  "test.txt",
		MediaType: "text/plain",
	})
	if err == nil {
		t.Fatal("expected error for failing reader")
	}
}

func TestFileUploader_UploadFile_TokenError_Google(t *testing.T) {
	model := Chat("gemini-2.5-flash", WithTokenSource(failTokenSource{}))
	uploader := model.(provider.FileUploadCapableModel).FileUploader()

	_, err := uploader.UploadFile(t.Context(), provider.FileUpload{
		Reader:    strings.NewReader("data"),
		Filename:  "test.txt",
		MediaType: "text/plain",
	})
	if err == nil {
		t.Fatal("expected error for token failure")
	}
}

func TestFileUploader_UploadFile_Headers_Google(t *testing.T) {
	server := httptest.NewServer(resumableUploadHandler(func(r *http.Request) {
		if r.Header.Get("X-Custom") != "value" {
			t.Errorf("X-Custom = %q", r.Header.Get("X-Custom"))
		}
	}, `{"file":{"name":"files/headers","uri":"https://generativelanguage.googleapis.com/v1beta/files/headers","mimeType":"text/plain","sizeBytes":"3","displayName":"test.txt","state":"ACTIVE"}}`))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL), WithHeaders(map[string]string{"X-Custom": "value"}))
	uploader := model.(provider.FileUploadCapableModel).FileUploader()

	ref, err := uploader.UploadFile(t.Context(), provider.FileUpload{
		Reader:    strings.NewReader("abc"),
		Filename:  "test.txt",
		MediaType: "text/plain",
	})
	if err != nil {
		t.Fatalf("UploadFile error: %v", err)
	}
	if ref.ID != "files/headers" {
		t.Errorf("ref.ID = %q", ref.ID)
	}
}

// TestFileUploader_UploadFile_AuthHeaderCannotBeOverridden verifies the
// auth-override invariant on the file upload path: a caller-supplied
// x-goog-api-key header must NOT override the real credential on the START
// phase, the UPLOAD+FINALIZE phase, or the poll GET.
func TestFileUploader_UploadFile_AuthHeaderCannotBeOverridden(t *testing.T) {
	seen := map[string]bool{}
	server := httptest.NewServer(resumableUploadHandler(func(r *http.Request) {
		if got := r.Header.Get("x-goog-api-key"); got != "test-key" {
			t.Errorf("[%s] x-goog-api-key = %q, want test-key (credential must win)", r.Method, got)
		}
		seen[r.Method] = true
	}, `{"file":{"name":"files/auth","uri":"https://generativelanguage.googleapis.com/v1beta/files/auth","mimeType":"text/plain","sizeBytes":"3","displayName":"test.txt","state":"ACTIVE"}}`))
	defer server.Close()

	model := Chat("gemini-2.5-flash",
		WithAPIKey("test-key"),
		WithBaseURL(server.URL),
		// Caller attempts to spoof the credential.
		WithHeaders(map[string]string{"x-goog-api-key": "spoofed"}),
	)
	uploader := model.(provider.FileUploadCapableModel).FileUploader()

	ref, err := uploader.UploadFile(t.Context(), provider.FileUpload{
		Reader:    strings.NewReader("abc"),
		Filename:  "test.txt",
		MediaType: "text/plain",
	})
	if err != nil {
		t.Fatalf("UploadFile error: %v", err)
	}
	if ref.ID != "files/auth" {
		t.Errorf("ref.ID = %q", ref.ID)
	}
	if !seen[http.MethodPost] || !seen[http.MethodPut] {
		t.Errorf("expected both START (POST) and UPLOAD (PUT) phases to be checked, saw %v", seen)
	}
}

func TestFileUploader_UploadFile_HTTPClientError_Google(t *testing.T) {
	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL("http://127.0.0.1:1"))
	uploader := model.(provider.FileUploadCapableModel).FileUploader()

	_, err := uploader.UploadFile(t.Context(), provider.FileUpload{
		Reader:    strings.NewReader("data"),
		Filename:  "test.txt",
		MediaType: "text/plain",
	})
	if err == nil {
		t.Fatal("expected error for connection refused")
	}
}

func TestFileUploader_DeleteFile_TokenError_Google(t *testing.T) {
	model := Chat("gemini-2.5-flash", WithTokenSource(failTokenSource{}))
	uploader := model.(provider.FileUploadCapableModel).FileUploader()

	err := uploader.DeleteFile(t.Context(), provider.RemoteFileRef{ID: "file-xyz"})
	if err == nil {
		t.Fatal("expected error for token failure")
	}
}

func TestFileUploader_DeleteFile_HTTPClientError_Google(t *testing.T) {
	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL("http://127.0.0.1:1"))
	uploader := model.(provider.FileUploadCapableModel).FileUploader()

	err := uploader.DeleteFile(t.Context(), provider.RemoteFileRef{ID: "file-xyz"})
	if err == nil {
		t.Fatal("expected error for connection refused")
	}
}

func TestFileUploader_DeleteFile_Headers_Google(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Custom") != "value" {
			t.Errorf("X-Custom = %q", r.Header.Get("X-Custom"))
		}
		w.WriteHeader(http.StatusNoContent)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL), WithHeaders(map[string]string{"X-Custom": "value"}))
	uploader := model.(provider.FileUploadCapableModel).FileUploader()

	err := uploader.DeleteFile(t.Context(), provider.RemoteFileRef{ID: "file-xyz"})
	if err != nil {
		t.Fatalf("DeleteFile error: %v", err)
	}
}

func TestFileUploader_UploadFile_InvalidURL_Google(t *testing.T) {
	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL("://"))
	uploader := model.(provider.FileUploadCapableModel).FileUploader()

	_, err := uploader.UploadFile(t.Context(), provider.FileUpload{
		Reader:    strings.NewReader("data"),
		Filename:  "test.txt",
		MediaType: "text/plain",
	})
	if err == nil {
		t.Fatal("expected error for invalid URL")
	}
}

func TestFileUploader_DeleteFile_InvalidURL_Google(t *testing.T) {
	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL("://"))
	uploader := model.(provider.FileUploadCapableModel).FileUploader()

	err := uploader.DeleteFile(t.Context(), provider.RemoteFileRef{ID: "file-xyz"})
	if err == nil {
		t.Fatal("expected error for invalid URL")
	}
}

func TestConvertMessages_ThoughtSignature(t *testing.T) {
	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleAssistant, Content: []provider.Part{
			{Type: provider.PartText, Text: "hello", ProviderOptions: map[string]any{
				"google": map[string]any{"thoughtSignature": "sig1"},
			}},
		}},
	})

	parts := msgs[0]["parts"].([]map[string]any)
	if parts[0]["thoughtSignature"] != "sig1" {
		t.Errorf("thoughtSignature = %v, want sig1", parts[0]["thoughtSignature"])
	}
}

func TestConvertMessages_SkipsSystem(t *testing.T) {
	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleSystem, Content: []provider.Part{{Type: provider.PartText, Text: "system"}}},
		{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
	})
	if len(msgs) != 1 {
		t.Fatalf("expected 1 message, got %d", len(msgs))
	}
}

func TestConvertMessages_SkipsEmptyParts(t *testing.T) {
	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleUser, Content: []provider.Part{}},
		{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
	})
	if len(msgs) != 1 {
		t.Fatalf("expected 1 message (empty parts skipped), got %d", len(msgs))
	}
}

// --- SanitizeGeminiSchema tests ---

func TestSanitizeGeminiSchema_EnumToString(t *testing.T) {
	schema := map[string]any{
		"type": "integer",
		"enum": []any{1, 2, 3},
	}
	result := sanitizeGeminiSchema(schema)
	if result["type"] != "string" {
		t.Errorf("type = %v, want string", result["type"])
	}
	enum := result["enum"].([]any)
	if enum[0] != "1" {
		t.Errorf("enum[0] = %v, want '1'", enum[0])
	}
}

func TestSanitizeGeminiSchema_FilterRequired(t *testing.T) {
	schema := map[string]any{
		"type":       "object",
		"properties": map[string]any{"name": map[string]any{"type": "string"}},
		"required":   []any{"name", "nonexistent"},
	}
	result := sanitizeGeminiSchema(schema)
	required := result["required"].([]any)
	if len(required) != 1 || required[0] != "name" {
		t.Errorf("required = %v, want [name]", required)
	}
}

func TestSanitizeGeminiSchema_ArrayDefaultType(t *testing.T) {
	schema := map[string]any{
		"type":  "array",
		"items": map[string]any{},
	}
	result := sanitizeGeminiSchema(schema)
	items := result["items"].(map[string]any)
	if items["type"] != "string" {
		t.Errorf("items.type = %v, want string", items["type"])
	}
}

func TestSanitizeGeminiSchema_ArrayNilItems(t *testing.T) {
	schema := map[string]any{
		"type": "array",
	}
	result := sanitizeGeminiSchema(schema)
	items := result["items"].(map[string]any)
	if items["type"] != "string" {
		t.Errorf("items.type = %v, want string", items["type"])
	}
}

func TestSanitizeGeminiSchema_RemovePropertiesFromNonObject(t *testing.T) {
	schema := map[string]any{
		"type":       "string",
		"properties": map[string]any{"x": "y"},
		"required":   []any{"x"},
	}
	result := sanitizeGeminiSchema(schema)
	if result["properties"] != nil {
		t.Error("properties should be removed from non-object type")
	}
	if result["required"] != nil {
		t.Error("required should be removed from non-object type")
	}
}

func TestSanitizeGeminiSchema_Nested(t *testing.T) {
	schema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"status": map[string]any{
				"type": "integer",
				"enum": []any{200, 404},
			},
		},
		"required": []any{"status"},
	}
	result := sanitizeGeminiSchema(schema)
	props := result["properties"].(map[string]any)
	status := props["status"].(map[string]any)
	if status["type"] != "string" {
		t.Errorf("nested enum type = %v, want string", status["type"])
	}
}

func TestSanitizeGeminiSchema_Nil(t *testing.T) {
	result := sanitizeImpl(nil)
	if result != nil {
		t.Errorf("expected nil, got %v", result)
	}
}

func TestSanitizeGeminiSchema_Scalar(t *testing.T) {
	result := sanitizeImpl("hello")
	if result != "hello" {
		t.Errorf("expected hello, got %v", result)
	}
}

func TestSanitizeGeminiSchema_StripAdditionalProperties(t *testing.T) {
	schema := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"name": map[string]any{
				"type":                 "string",
				"additionalProperties": false,
			},
		},
		"additionalProperties": false,
	}
	result := sanitizeGeminiSchema(schema)
	if _, ok := result["additionalProperties"]; ok {
		t.Error("expected additionalProperties to be stripped at root")
	}
	props := result["properties"].(map[string]any)
	nameProp := props["name"].(map[string]any)
	if _, ok := nameProp["additionalProperties"]; ok {
		t.Error("expected additionalProperties to be stripped in nested property")
	}
}

// --- Option tests ---

func TestWithHTTPClient(t *testing.T) {
	customClient := &http.Client{}
	model := Chat("gemini-2.5-flash", WithAPIKey("key"), WithHTTPClient(customClient))
	cm := model.(*chatModel)
	if httpClientFor(cm.opts) != customClient {
		t.Error("WithHTTPClient should set custom client")
	}
}

func TestWithHeaders(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Custom") != "value" {
			t.Errorf("missing custom header")
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1}}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash",
		WithAPIKey("test-key"),
		WithBaseURL(server.URL),
		WithHeaders(map[string]string{"X-Custom": "value"}),
	)
	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
}

// TestChat_AuthHeaderCannotBeOverridden verifies the auth-override invariant:
// a caller-supplied header named like the auth header (via WithHeaders or
// per-request params.Headers) must NOT override the real credential. The
// credential is applied LAST, so it always wins.
func TestChat_AuthHeaderCannotBeOverridden(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("x-goog-api-key"); got != "test-key" {
			t.Errorf("x-goog-api-key = %q, want test-key (credential must win)", got)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1}}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash",
		WithAPIKey("test-key"),
		WithBaseURL(server.URL),
		// Provider-level header attempting to spoof the credential.
		WithHeaders(map[string]string{"x-goog-api-key": "spoofed-provider"}),
	)
	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
		// Per-request header attempting to spoof the credential.
		Headers: map[string]string{"x-goog-api-key": "spoofed-per-request"},
	})
	if err != nil {
		t.Fatal(err)
	}
}

// TestChat_Vertex_AuthHeaderCannotBeOverridden is the Vertex variant: the
// bearer Authorization header must win over any caller-supplied Authorization.
func TestChat_Vertex_AuthHeaderCannotBeOverridden(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Authorization"); got != "Bearer oauth-token" {
			t.Errorf("Authorization = %q, want Bearer oauth-token (credential must win)", got)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-pro",
		WithTokenSource(provider.StaticToken("oauth-token")),
		WithVertex("my-proj", "us-central1"),
		WithVertexBaseURL(server.URL),
		WithHeaders(map[string]string{"Authorization": "Bearer spoofed"}),
	)
	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
		Headers: map[string]string{"Authorization": "Bearer spoofed-per-request"},
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestNoTokenSource(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "")
	t.Setenv("GEMINI_API_KEY", "")
	model := Chat("gemini-2.5-flash")
	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestCapabilities(t *testing.T) {
	model := Chat("gemini-2.5-flash", WithAPIKey("key"))
	caps := provider.ModelCapabilitiesOf(model)
	if !caps.Temperature || !caps.Reasoning || !caps.ToolCall || !caps.Attachment {
		t.Error("unexpected capabilities")
	}
	if !caps.FileUpload {
		t.Error("expected FileUpload=true")
	}
	if caps.InputModalities.Video {
		t.Error("expected Video input modality to be false: no PartVideo type exists")
	}
	if !caps.InputModalities.PDF {
		t.Error("expected PDF input modality")
	}

	// Non-thinking model should not advertise Reasoning.
	model2 := Chat("gemini-1.5-flash", WithAPIKey("key"))
	caps2 := provider.ModelCapabilitiesOf(model2)
	if caps2.Reasoning {
		t.Error("gemini-1.5-flash should have Reasoning=false")
	}
}

func TestModelID(t *testing.T) {
	model := Chat("gemini-2.5-flash", WithAPIKey("key"))
	if model.ModelID() != "gemini-2.5-flash" {
		t.Errorf("ModelID() = %q", model.ModelID())
	}
}

func TestParseResponse_ExtraPartsPreserved(t *testing.T) {
	// Gemini can return richer part types (inlineData, executableCode,
	// codeExecutionResult, fileData, videoMetadata). These must be surfaced
	// under metadata.google.parts instead of being dropped.
	body := `{"candidates":[{"content":{"parts":[
		{"text":"summary"},
		{"inlineData":{"mimeType":"image/png","data":"aGVsbG8="}},
		{"executableCode":{"code":"print(1)","language":"PYTHON"}},
		{"codeExecutionResult":{"output":"1"}},
		{"fileData":{"fileUri":"files/x","mimeType":"application/pdf"}},
		{"videoMetadata":{"videoDuration":"3.5s"}}
	]},"finishReason":"STOP"}]}`

	result, err := parseResponse([]byte(body))
	if err != nil {
		t.Fatalf("parseResponse error: %v", err)
	}
	if result.Text != "summary" {
		t.Errorf("Text = %q, want summary", result.Text)
	}
	gm := result.ProviderMetadata["google"]
	if gm == nil {
		t.Fatal("expected google provider metadata")
	}
	parts, ok := gm["parts"].([]map[string]any)
	if !ok {
		t.Fatalf("parts type = %T, want []map[string]any", gm["parts"])
	}
	if len(parts) != 5 {
		t.Fatalf("len(parts) = %d, want 5", len(parts))
	}
	if _, ok := parts[0]["inlineData"]; !ok {
		t.Error("expected inlineData part")
	}
	if _, ok := parts[1]["executableCode"]; !ok {
		t.Error("expected executableCode part")
	}
	if _, ok := parts[2]["codeExecutionResult"]; !ok {
		t.Error("expected codeExecutionResult part")
	}
	if _, ok := parts[3]["fileData"]; !ok {
		t.Error("expected fileData part")
	}
	if _, ok := parts[4]["videoMetadata"]; !ok {
		t.Error("expected videoMetadata part")
	}
}

// TestChat_Generate_ExtraPartsRoundTrip is the RESPONSE-direction contract
// test for audit #32: a mock HTTP server returns a latest-schema fixture
// containing inlineData / executableCode / codeExecutionResult / fileData /
// videoMetadata parts, and the parsed GenerateResult must preserve all of
// them under metadata.google.parts instead of dropping them.
func TestChat_Generate_ExtraPartsRoundTrip(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{
			"modelVersion": "gemini-2.5-flash",
			"candidates":[{"content":{"parts":[
				{"text":"summary"},
				{"inlineData":{"mimeType":"image/png","data":"aGVsbG8="}},
				{"executableCode":{"code":"print(1)","language":"PYTHON"}},
				{"codeExecutionResult":{"output":"1"}},
				{"fileData":{"fileUri":"files/x","mimeType":"application/pdf"}},
				{"videoMetadata":{"videoDuration":"3.5s"}}
			]},"finishReason":"STOP"}],
			"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5}
		}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Text != "summary" {
		t.Errorf("Text = %q, want summary", result.Text)
	}
	gm := result.ProviderMetadata["google"]
	if gm == nil {
		t.Fatal("expected google provider metadata")
	}
	parts, ok := gm["parts"].([]map[string]any)
	if !ok {
		t.Fatalf("parts type = %T, want []map[string]any", gm["parts"])
	}
	if len(parts) != 5 {
		t.Fatalf("len(parts) = %d, want 5", len(parts))
	}
	wantKeys := []string{"inlineData", "executableCode", "codeExecutionResult", "fileData", "videoMetadata"}
	for i, key := range wantKeys {
		if _, ok := parts[i][key]; !ok {
			t.Errorf("parts[%d] missing %q: %v", i, key, parts[i])
		}
	}
	// The inlineData payload must survive intact (base64 "hello").
	if inline, ok := parts[0]["inlineData"].(map[string]any); ok {
		if inline["data"] != "aGVsbG8=" {
			t.Errorf("inlineData.data = %v, want aGVsbG8=", inline["data"])
		}
	}
}

func TestParseSSE_ExtraPartSurfaced(t *testing.T) {
	// Streaming path must also surface non-text parts as a text chunk carrying
	// metadata.google.part rather than dropping them.
	payload := `{"candidates":[{"content":{"parts":[{"inlineData":{"mimeType":"image/png","data":"aGVsbG8="}}]},"finishReason":"STOP"}]}`
	ctx := context.Background()
	out := make(chan provider.StreamChunk, 16)
	go parseSSE(ctx, strings.NewReader("data: "+payload+"\n\n"), out)

	var sawPart bool
	for ch := range out {
		if ch.Metadata != nil {
			if gm, ok := ch.Metadata["google"].(map[string]any); ok {
				if _, ok := gm["part"]; ok {
					sawPart = true
				}
			}
		}
	}
	if !sawPart {
		t.Error("expected a chunk surfacing the inlineData part under metadata.google.part")
	}
}

func TestExtraPart_UnknownReturnsNil(t *testing.T) {
	// extraPart() must return nil (the default case) for a part that is none
	// of the recognized non-text types (google.go:758).
	if got := (geminiPart{}).extraPart(); got != nil {
		t.Errorf("extraPart() = %v, want nil for unrecognized part", got)
	}
	// Sanity: recognized part types still yield a structured map, so the nil
	// above is specifically the fall-through, not a regression.
	if got := (geminiPart{InlineData: &struct {
		MimeType string `json:"mimeType"`
		Data     string `json:"data"`
	}{MimeType: "image/png", Data: "aGVsbG8="}}).extraPart(); got == nil {
		t.Error("expected inlineData part to be surfaced")
	}
}

func TestParseSSE_ExtraPartContextCancelled(t *testing.T) {
	// When an extra (non-text) part is surfaced and TrySend fails because the
	// context is cancelled, parseSSE must return early (google.go:872).
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	input := "data: {\"candidates\":[{\"content\":{\"parts\":[{\"inlineData\":{\"mimeType\":\"image/png\",\"data\":\"aGVsbG8=\"}}]}}]}\n"
	out := make(chan provider.StreamChunk) // unbuffered
	done := make(chan struct{})
	go func() {
		parseSSE(ctx, strings.NewReader(input), out)
		close(done)
	}()
	<-done
	for range out {
	}
}

func TestMapFinishReason(t *testing.T) {
	tests := []struct {
		input string
		want  provider.FinishReason
	}{
		{"STOP", provider.FinishStop},
		{"MAX_TOKENS", provider.FinishLength},
		{"SAFETY", provider.FinishContentFilter},
		{"OTHER", provider.FinishOther},
	}
	for _, tt := range tests {
		if got := mapFinishReason(tt.input); got != tt.want {
			t.Errorf("mapFinishReason(%q) = %s, want %s", tt.input, got, tt.want)
		}
	}
}

func TestParseDataURL(t *testing.T) {
	tests := []struct {
		url  string
		ok   bool
		mime string
	}{
		{"data:image/png;base64,aGVsbG8=", true, "image/png"},
		{"https://example.com", false, ""},
		{"data:missing;abc", false, ""},
	}
	for _, tt := range tests {
		mime, _, ok := httpc.ParseDataURL(tt.url)
		if ok != tt.ok || mime != tt.mime {
			t.Errorf("ParseDataURL(%q) ok=%v mime=%q", tt.url, ok, mime)
		}
	}
}

func TestWithTokenSource(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("x-goog-api-key") != "dynamic-token" {
			t.Errorf("key = %q, want dynamic-token", r.Header.Get("x-goog-api-key"))
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1}}`)
	}))
	defer server.Close()

	ts := provider.StaticToken("dynamic-token")
	model := Chat("gemini-2.5-flash", WithTokenSource(ts), WithBaseURL(server.URL))
	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestBuildRequest_TopP(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	topP := 0.9
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		TopP:     &topP,
	})
	config := body.GenerationConfig.(map[string]any)
	if config["topP"] != 0.9 {
		t.Errorf("topP = %v, want 0.9", config["topP"])
	}
}

func TestBuildRequest_MaxOutputTokens(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages:        []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		MaxOutputTokens: 4096,
	})
	config := body.GenerationConfig.(map[string]any)
	if config["maxOutputTokens"] != 4096 {
		t.Errorf("maxOutputTokens = %v, want 4096", config["maxOutputTokens"])
	}
}

func TestChat_Generate_ErrorInJSON(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"error":{"code":400,"message":"Bad request"}}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err == nil {
		t.Fatal("expected error")
	}
	var apiErr *goai.APIError
	if !errors.As(err, &apiErr) {
		t.Errorf("expected APIError, got %T", err)
	}
}

func TestDoGenerate_ReadError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Length", "100")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprint(w, `{"id":"x"`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err == nil {
		t.Fatal("expected error")
	}
}

func TestDoHTTP_ConnectionError(t *testing.T) {
	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL("http://127.0.0.1:1"))
	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err == nil {
		t.Fatal("expected connection error")
	}
}

func TestChat_Generate_OutputExcludesThoughts(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		// thoughtsTokenCount outgrows candidatesTokenCount: subtracting zeroed the output.
		_, _ = fmt.Fprint(w, `{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":3,"thoughtsTokenCount":5}}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Usage.OutputTokens != 3 {
		t.Errorf("OutputTokens = %d, want 3 (candidatesTokenCount)", result.Usage.OutputTokens)
	}
	if result.Usage.ReasoningTokens != 5 {
		t.Errorf("ReasoningTokens = %d, want 5 (thoughtsTokenCount)", result.Usage.ReasoningTokens)
	}
}

func TestChat_Generate_NegativeInputTokens(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":3,"cachedContentTokenCount":10}}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.Usage.InputTokens != 0 {
		t.Errorf("InputTokens = %d, want 0 (clamped)", result.Usage.InputTokens)
	}
}

func TestChat_Generate_NoFinishReason(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"candidates":[{"content":{"parts":[{"text":"ok"}]}}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1}}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	// Default should be stop.
	if result.FinishReason != provider.FinishStop {
		t.Errorf("FinishReason = %s, want stop", result.FinishReason)
	}
}

func TestChat_Stream_NegativeTokens(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, `data: {"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":2,"thoughtsTokenCount":5,"cachedContentTokenCount":10}}`+"\n\n")
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoStream(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	for chunk := range result.Stream {
		if chunk.Type == provider.ChunkFinish {
			// Input still clamps (prompt 5 - cache 10); output keeps candidatesTokenCount.
			if chunk.Usage.InputTokens != 0 {
				t.Errorf("InputTokens = %d, want 0", chunk.Usage.InputTokens)
			}
			if chunk.Usage.OutputTokens != 2 {
				t.Errorf("OutputTokens = %d, want 2 (candidatesTokenCount)", chunk.Usage.OutputTokens)
			}
		}
	}
}

func TestConvertMessages_ReasoningWithSignature(t *testing.T) {
	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleAssistant, Content: []provider.Part{
			{Type: provider.PartReasoning, Text: "thinking...", ProviderOptions: map[string]any{
				"google": map[string]any{"thoughtSignature": "sig2"},
			}},
		}},
	})
	parts := msgs[0]["parts"].([]map[string]any)
	if parts[0]["thoughtSignature"] != "sig2" {
		t.Errorf("thoughtSignature = %v, want sig2", parts[0]["thoughtSignature"])
	}
}

func TestConvertMessages_ToolCallWithSignature(t *testing.T) {
	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleAssistant, Content: []provider.Part{
			{Type: provider.PartToolCall, ToolName: "test", ToolInput: json.RawMessage(`{}`), ProviderOptions: map[string]any{
				"google": map[string]any{"thoughtSignature": "sig3"},
			}},
		}},
	})
	parts := msgs[0]["parts"].([]map[string]any)
	if parts[0]["thoughtSignature"] != "sig3" {
		t.Errorf("thoughtSignature = %v, want sig3", parts[0]["thoughtSignature"])
	}
}

func TestBuildRequest_ResponseFormat(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		ResponseFormat: &provider.ResponseFormat{
			Name:   "test_schema",
			Schema: json.RawMessage(`{"type":"object","properties":{"name":{"type":"string"}}}`),
		},
	})

	config, ok := body.GenerationConfig.(map[string]any)
	if !ok {
		t.Fatal("GenerationConfig should be a map")
	}
	if config["responseMimeType"] != "application/json" {
		t.Errorf("responseMimeType = %v, want application/json", config["responseMimeType"])
	}
	schema, ok := config["responseSchema"].(map[string]any)
	if !ok {
		t.Fatalf("responseSchema not a map: %T", config["responseSchema"])
	}
	if schema["type"] != "object" {
		t.Errorf("schema.type = %v, want object", schema["type"])
	}
}

func TestBuildRequest_ResponseFormat_InvalidSchema(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	_, err := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		ResponseFormat: &provider.ResponseFormat{
			Name:   "broken",
			Schema: json.RawMessage(`not valid json`),
		},
	})
	if err == nil {
		t.Fatal("expected error for invalid schema JSON")
	}
	if !strings.Contains(err.Error(), "invalid response schema") {
		t.Errorf("error = %v, want 'invalid response schema'", err)
	}
}

// --- BF.15: ProviderOptions tests ---

func TestBuildRequest_ThinkingConfigFromProviderOptions(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		ProviderOptions: map[string]any{
			"google": map[string]any{
				"thinkingConfig": map[string]any{
					"includeThoughts": true,
					"thinkingBudget":  2048,
				},
			},
		},
	})

	config := body.GenerationConfig.(map[string]any)
	tc, ok := config["thinkingConfig"].(map[string]any)
	if !ok {
		t.Fatal("thinkingConfig should be a map")
	}
	if tc["thinkingBudget"] != 2048 {
		t.Errorf("thinkingBudget = %v, want 2048", tc["thinkingBudget"])
	}
	// Should NOT have thinkingLevel since it was not in ProviderOptions.
	if _, ok := tc["thinkingLevel"]; ok {
		t.Error("thinkingLevel should not be set when overridden by ProviderOptions")
	}
}

func TestBuildRequest_ThinkingConfigDefault(t *testing.T) {
	// Without ProviderOptions, gemini-3 should still get thinkingLevel=high.
	m := &chatModel{id: "gemini-3-pro", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
	})

	config := body.GenerationConfig.(map[string]any)
	tc := config["thinkingConfig"].(map[string]any)
	if tc["thinkingLevel"] != "high" {
		t.Errorf("thinkingLevel = %v, want high", tc["thinkingLevel"])
	}
}

func TestBuildRequest_SafetySettings(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	safetySettings := []map[string]any{
		{"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_ONLY_HIGH"},
		{"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
	}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		ProviderOptions: map[string]any{
			"google": map[string]any{
				"safetySettings": safetySettings,
			},
		},
	})

	ss, ok := body.SafetySettings.([]map[string]any)
	if !ok {
		t.Fatalf("SafetySettings type = %T, want []map[string]any", body.SafetySettings)
	}
	if len(ss) != 2 {
		t.Fatalf("SafetySettings len = %d, want 2", len(ss))
	}
	if ss[0]["category"] != "HARM_CATEGORY_HATE_SPEECH" {
		t.Errorf("ss[0].category = %v", ss[0]["category"])
	}
	if ss[1]["threshold"] != "BLOCK_NONE" {
		t.Errorf("ss[1].threshold = %v", ss[1]["threshold"])
	}
}

func TestBuildRequest_ResponseModalities(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash-image-preview", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "draw a banana"}}}},
		ProviderOptions: map[string]any{
			"google": map[string]any{
				"responseModalities": []string{"TEXT", "IMAGE"},
			},
		},
	})

	config := body.GenerationConfig.(map[string]any)
	rm, ok := config["responseModalities"].([]string)
	if !ok {
		t.Fatalf("responseModalities type = %T, want []string", config["responseModalities"])
	}
	if len(rm) != 2 || rm[0] != "TEXT" || rm[1] != "IMAGE" {
		t.Errorf("responseModalities = %v, want [TEXT IMAGE]", rm)
	}
}

func TestBuildRequest_CachedContent(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		ProviderOptions: map[string]any{
			"google": map[string]any{
				"cachedContent": "cachedContents/abc123",
			},
		},
	})

	if body.CachedContent != "cachedContents/abc123" {
		t.Errorf("CachedContent = %v, want cachedContents/abc123", body.CachedContent)
	}
}

func TestBuildRequest_MediaResolution(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		ProviderOptions: map[string]any{
			"google": map[string]any{
				"mediaResolution": "MEDIA_RESOLUTION_HIGH",
			},
		},
	})

	config := body.GenerationConfig.(map[string]any)
	if config["mediaResolution"] != "MEDIA_RESOLUTION_HIGH" {
		t.Errorf("mediaResolution = %v, want MEDIA_RESOLUTION_HIGH", config["mediaResolution"])
	}
}

func TestBuildRequest_ImageConfig(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		ProviderOptions: map[string]any{
			"google": map[string]any{
				"imageConfig": map[string]any{
					"aspectRatio": "16:9",
					"imageSize":   "2K",
				},
			},
		},
	})

	config := body.GenerationConfig.(map[string]any)
	ic, ok := config["imageConfig"].(map[string]any)
	if !ok {
		t.Fatalf("imageConfig type = %T, want map", config["imageConfig"])
	}
	if ic["aspectRatio"] != "16:9" {
		t.Errorf("aspectRatio = %v, want 16:9", ic["aspectRatio"])
	}
	// imageSize is not an official ImageConfig field -- it must be hoisted to
	// the top-level generationConfig instead of nested under imageConfig.
	if _, hasSize := ic["imageSize"]; hasSize {
		t.Error("imageSize should not remain nested under imageConfig")
	}
	if config["imageSize"] != "2K" {
		t.Errorf("imageSize = %v, want 2K at top-level generationConfig", config["imageSize"])
	}
}

func TestBuildRequest_RetrievalConfig(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		ProviderOptions: map[string]any{
			"google": map[string]any{
				"retrievalConfig": map[string]any{
					"latLng": map[string]any{
						"latitude":  37.7749,
						"longitude": -122.4194,
					},
				},
			},
		},
	})

	tc, ok := body.ToolConfig.(map[string]any)
	if !ok {
		t.Fatalf("ToolConfig type = %T, want map", body.ToolConfig)
	}
	rc, ok := tc["retrievalConfig"].(map[string]any)
	if !ok {
		t.Fatalf("retrievalConfig type = %T", tc["retrievalConfig"])
	}
	latLng, ok := rc["latLng"].(map[string]any)
	if !ok {
		t.Fatalf("latLng type = %T", rc["latLng"])
	}
	if latLng["latitude"] != 37.7749 {
		t.Errorf("latitude = %v, want 37.7749", latLng["latitude"])
	}
}

func TestBuildRequest_Labels(t *testing.T) {
	// `labels` is not an official GenerateContentRequest field, so it must not
	// be emitted on the wire even when supplied via ProviderOptions.
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		ProviderOptions: map[string]any{
			"google": map[string]any{
				"labels": map[string]any{
					"team":    "backend",
					"project": "myapp",
				},
			},
		},
	})

	raw, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if strings.Contains(string(raw), "labels") {
		t.Errorf("request body should not contain labels, got %s", raw)
	}
}

func TestBuildRequest_AudioTimestamp(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		ProviderOptions: map[string]any{
			"google": map[string]any{
				"audioTimestamp": true,
			},
		},
	})

	config := body.GenerationConfig.(map[string]any)
	if config["audioTimestamp"] != true {
		t.Errorf("audioTimestamp = %v, want true", config["audioTimestamp"])
	}
}

func TestBuildRequest_AudioTimestampFalse(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		ProviderOptions: map[string]any{
			"google": map[string]any{
				"audioTimestamp": false,
			},
		},
	})

	config := body.GenerationConfig.(map[string]any)
	if _, ok := config["audioTimestamp"]; ok {
		t.Error("audioTimestamp should not be set when false")
	}
}

func TestBuildRequest_ToolChoiceAuto(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages:   []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		ToolChoice: "auto",
		Tools:      []provider.ToolDefinition{{Name: "test", InputSchema: json.RawMessage(`{}`)}},
	})

	tc, ok := body.ToolConfig.(map[string]any)
	if !ok {
		t.Fatalf("ToolConfig type = %T, want map", body.ToolConfig)
	}
	fcc, ok := tc["functionCallingConfig"].(map[string]any)
	if !ok {
		t.Fatalf("functionCallingConfig type = %T", tc["functionCallingConfig"])
	}
	if fcc["mode"] != "AUTO" {
		t.Errorf("mode = %v, want AUTO", fcc["mode"])
	}
}

func TestBuildRequest_ToolChoiceNone(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages:   []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		ToolChoice: "none",
	})

	tc := body.ToolConfig.(map[string]any)
	fcc := tc["functionCallingConfig"].(map[string]any)
	if fcc["mode"] != "NONE" {
		t.Errorf("mode = %v, want NONE", fcc["mode"])
	}
}

func TestBuildRequest_ToolChoiceRequired(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages:   []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		ToolChoice: "required",
	})

	tc := body.ToolConfig.(map[string]any)
	fcc := tc["functionCallingConfig"].(map[string]any)
	if fcc["mode"] != "ANY" {
		t.Errorf("mode = %v, want ANY", fcc["mode"])
	}
}

func TestBuildRequest_ToolChoiceSpecificTool(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages:   []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		ToolChoice: "read_file",
		Tools:      []provider.ToolDefinition{{Name: "read_file", InputSchema: json.RawMessage(`{}`)}},
	})

	tc := body.ToolConfig.(map[string]any)
	fcc := tc["functionCallingConfig"].(map[string]any)
	if fcc["mode"] != "ANY" {
		t.Errorf("mode = %v, want ANY", fcc["mode"])
	}
	allowed, ok := fcc["allowedFunctionNames"].([]string)
	if !ok || len(allowed) != 1 || allowed[0] != "read_file" {
		t.Errorf("allowedFunctionNames = %v, want [read_file]", fcc["allowedFunctionNames"])
	}
}

func TestBuildRequest_ToolChoiceAndRetrievalConfig(t *testing.T) {
	// Both tool_choice and retrievalConfig should coexist in toolConfig.
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages:   []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		ToolChoice: "auto",
		ProviderOptions: map[string]any{
			"google": map[string]any{
				"retrievalConfig": map[string]any{
					"latLng": map[string]any{"latitude": 0.0, "longitude": 0.0},
				},
			},
		},
	})

	tc := body.ToolConfig.(map[string]any)
	if _, ok := tc["functionCallingConfig"]; !ok {
		t.Error("expected functionCallingConfig in toolConfig")
	}
	if _, ok := tc["retrievalConfig"]; !ok {
		t.Error("expected retrievalConfig in toolConfig")
	}
}

func TestBuildRequest_NoToolChoice(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
	})

	if body.ToolConfig != nil {
		t.Errorf("ToolConfig should be nil when no ToolChoice set, got %v", body.ToolConfig)
	}
}

func TestBuildRequest_NoProviderOptions(t *testing.T) {
	// Verify that buildRequest works fine with nil ProviderOptions.
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
	})

	if body.SafetySettings != nil {
		t.Error("SafetySettings should be nil")
	}
	if body.CachedContent != nil {
		t.Error("CachedContent should be nil")
	}
	config := body.GenerationConfig.(map[string]any)
	if _, ok := config["responseModalities"]; ok {
		t.Error("responseModalities should not be set")
	}
	if _, ok := config["mediaResolution"]; ok {
		t.Error("mediaResolution should not be set")
	}
}

func TestChat_Generate_ThoughtSignaturePreserved(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{
			"candidates":[{"content":{"parts":[
				{"thought":true,"text":"thinking...","thoughtSignature":"sig_abc"},
				{"text":"Answer"}
			]},"finishReason":"STOP"}],
			"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":8,"thoughtsTokenCount":3}
		}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "think"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	if result.Text != "Answer" {
		t.Errorf("Text = %q, want Answer", result.Text)
	}

	// Check provider metadata contains thoughtSignature.
	if result.ProviderMetadata == nil {
		t.Fatal("ProviderMetadata should not be nil")
	}
	gm, ok := result.ProviderMetadata["google"]
	if !ok {
		t.Fatal("expected google key in ProviderMetadata")
	}
	if gm["thoughtSignature"] != "sig_abc" {
		t.Errorf("thoughtSignature = %v, want sig_abc", gm["thoughtSignature"])
	}
}

func TestChat_Generate_NoThoughtSignature(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{
			"candidates":[{"content":{"parts":[{"text":"Hello"}]},"finishReason":"STOP"}],
			"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1}
		}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if result.ProviderMetadata != nil {
		t.Errorf("ProviderMetadata should be nil when no thoughtSignature, got %v", result.ProviderMetadata)
	}
}

func TestChat_Generate_ProviderOptionsPassthrough(t *testing.T) {
	// Verify that provider options actually appear in the request body.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var req map[string]any
		_ = json.Unmarshal(body, &req)

		// Check safety settings.
		if req["safetySettings"] == nil {
			t.Error("expected safetySettings in request body")
		}

		// Check cachedContent.
		if req["cachedContent"] != "cachedContents/xyz" {
			t.Errorf("cachedContent = %v, want cachedContents/xyz", req["cachedContent"])
		}

		// Check labels are NOT emitted (not an official GenerateContentRequest field).
		if _, hasLabels := req["labels"]; hasLabels {
			t.Error("labels should not be in request body")
		}

		// Check generationConfig fields.
		gc, ok := req["generationConfig"].(map[string]any)
		if !ok {
			t.Fatal("generationConfig missing")
		}
		if gc["mediaResolution"] != "MEDIA_RESOLUTION_LOW" {
			t.Errorf("mediaResolution = %v, want MEDIA_RESOLUTION_LOW", gc["mediaResolution"])
		}
		if gc["audioTimestamp"] != true {
			t.Errorf("audioTimestamp = %v, want true", gc["audioTimestamp"])
		}

		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1}}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
		ProviderOptions: map[string]any{
			"google": map[string]any{
				"safetySettings": []map[string]any{
					{"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
				},
				"cachedContent":   "cachedContents/xyz",
				"labels":          map[string]any{"env": "test"},
				"mediaResolution": "MEDIA_RESOLUTION_LOW",
				"audioTimestamp":  true,
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestBuildRequest_AllProviderOptions(t *testing.T) {
	// Comprehensive test: set every ProviderOption and verify the request body.
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages:   []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		ToolChoice: "required",
		ProviderOptions: map[string]any{
			"google": map[string]any{
				"thinkingConfig": map[string]any{
					"includeThoughts": false,
					"thinkingLevel":   "minimal",
				},
				"safetySettings": []map[string]any{
					{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_LOW_AND_ABOVE"},
				},
				"responseModalities": []string{"TEXT"},
				"cachedContent":      "cachedContents/test",
				"mediaResolution":    "MEDIA_RESOLUTION_MEDIUM",
				"imageConfig":        map[string]any{"aspectRatio": "1:1"},
				"retrievalConfig":    map[string]any{"latLng": map[string]any{"latitude": 0.0, "longitude": 0.0}},
				"audioTimestamp":     true,
			},
		},
	})

	// Verify all fields set correctly.
	config := body.GenerationConfig.(map[string]any)
	tc := config["thinkingConfig"].(map[string]any)
	if tc["thinkingLevel"] != "minimal" {
		t.Errorf("thinkingLevel = %v, want minimal", tc["thinkingLevel"])
	}
	if body.SafetySettings == nil {
		t.Error("SafetySettings should be set")
	}
	if config["responseModalities"] == nil {
		t.Error("responseModalities should be set")
	}
	if body.CachedContent != "cachedContents/test" {
		t.Errorf("CachedContent = %v", body.CachedContent)
	}
	if config["mediaResolution"] != "MEDIA_RESOLUTION_MEDIUM" {
		t.Errorf("mediaResolution = %v", config["mediaResolution"])
	}
	if config["imageConfig"] == nil {
		t.Error("imageConfig should be set")
	}
	if config["audioTimestamp"] != true {
		t.Error("audioTimestamp should be true")
	}
	toolCfg := body.ToolConfig.(map[string]any)
	if toolCfg["functionCallingConfig"] == nil {
		t.Error("functionCallingConfig should be set")
	}
	if toolCfg["retrievalConfig"] == nil {
		t.Error("retrievalConfig should be set")
	}
}

// TestBuildRequest_GoldenContract is a full-body REQUEST contract test. It
// locks the exact outgoing GenerateContentRequest JSON against the latest
// Gemini schema, exercising several audited fixes at once:
//
//   - #30: labels must NOT appear on the wire (not an official field).
//   - #34: thinkingLevel lives inside thinkingConfig; audioTimestamp and
//     imageSize are top-level GenerationConfig fields (imageSize is hoisted
//     out of imageConfig).
//   - #35: the fileSearch provider tool is emitted as {"fileSearch": {...}}.
//   - #37: a PartImage carrying a RemoteRef is emitted as a fileData part.
func TestBuildRequest_GoldenContract(t *testing.T) {
	m := &chatModel{id: "gemini-3-pro", opts: options{baseURL: defaultBaseURL}}
	body, err := m.buildRequest(provider.GenerateParams{
		System: "You are helpful.",
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{
				{Type: provider.PartText, Text: "analyze this"},
				{Type: provider.PartImage, RemoteRef: &provider.RemoteFileRef{
					ID:        "files/img1",
					URI:       "https://generativelanguage.googleapis.com/v1beta/files/img1",
					MediaType: "image/png",
				}},
			}},
		},
		Tools: []provider.ToolDefinition{
			{Name: "get_weather", Description: "Get weather", InputSchema: json.RawMessage(`{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}`)},
			Tools.FileSearch(WithDynamicThreshold(0.3)),
		},
		ProviderOptions: map[string]any{
			"google": map[string]any{
				// labels is not an official GenerateContentRequest field and
				// must be silently dropped (audit #30).
				"labels":         map[string]any{"env": "test"},
				"audioTimestamp": true,
				// imageSize is not an ImageConfig field: it must be hoisted to
				// the top level of generationConfig (audit #34).
				"imageConfig": map[string]any{"aspectRatio": "16:9", "imageSize": "1K"},
			},
		},
	})
	if err != nil {
		t.Fatalf("buildRequest error: %v", err)
	}

	raw, err := json.Marshal(body)
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	// Explicit negative assertion for #30 (labels must never reach the wire).
	if strings.Contains(string(raw), "labels") {
		t.Errorf("request body must not contain labels, got %s", raw)
	}

	const want = `{
		"systemInstruction": {"parts": [{"text": "You are helpful."}]},
		"tools": [
			{"functionDeclarations": [{
				"name": "get_weather",
				"description": "Get weather",
				"parameters": {
					"type": "object",
					"properties": {"city": {"type": "string"}},
					"required": ["city"]
				}
			}]},
			{"fileSearch": {"dynamicRetrievalConfig": {"dynamicThreshold": 0.3}}}
		],
		"generationConfig": {
			"thinkingConfig": {"includeThoughts": true, "thinkingLevel": "high"},
			"audioTimestamp": true,
			"imageSize": "1K",
			"imageConfig": {"aspectRatio": "16:9"}
		},
		"contents": [
			{"role": "user", "parts": [
				{"text": "analyze this"},
				{"fileData": {
					"fileUri": "https://generativelanguage.googleapis.com/v1beta/files/img1",
					"mimeType": "image/png"
				}}
			]}
		]
	}`

	var got, exp map[string]any
	if err := json.Unmarshal(raw, &got); err != nil {
		t.Fatalf("unmarshal got: %v", err)
	}
	if err := json.Unmarshal([]byte(want), &exp); err != nil {
		t.Fatalf("unmarshal want: %v", err)
	}
	if !reflect.DeepEqual(got, exp) {
		gotJSON, _ := json.MarshalIndent(got, "", "  ")
		expJSON, _ := json.MarshalIndent(exp, "", "  ")
		t.Errorf("request body mismatch\n--- got ---\n%s\n--- want ---\n%s", gotJSON, expJSON)
	}
}

func TestBuildRequest_ThinkingDisabled(t *testing.T) {
	// When thinkingConfig is set to false (bool), thinking should be disabled
	// and no default thinkingConfig should be injected.
	model := &chatModel{id: "gemini-3-flash"}
	body, _ := model.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
		ProviderOptions: map[string]any{
			"google": map[string]any{
				"thinkingConfig": false,
			},
		},
	})

	config := body.GenerationConfig.(map[string]any)
	if _, hasTC := config["thinkingConfig"]; hasTC {
		t.Error("thinkingConfig should NOT be present when disabled via false")
	}
}

// --- Grounding metadata / citation tests ---

func TestChat_Generate_GroundingMetadata(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{
			"modelVersion": "gemini-2.5-flash",
			"candidates": [{
				"content": {
					"parts": [{"text": "Grounded answer."}]
				},
				"finishReason": "STOP",
				"groundingMetadata": {
					"groundingChunks": [
						{"web": {"uri": "https://example.com/1", "title": "Source 1"}},
						{"web": {"uri": "https://example.com/2", "title": "Source 2"}},
						{"retrievedContext": {"uri": "gs://bucket/doc.pdf", "title": "Internal Doc"}}
					]
				}
			}],
			"usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5}
		}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	if len(result.Sources) != 3 {
		t.Fatalf("len(Sources) = %d, want 3", len(result.Sources))
	}

	// Web sources.
	if result.Sources[0].Type != "url" || result.Sources[0].URL != "https://example.com/1" {
		t.Errorf("Sources[0] = %+v", result.Sources[0])
	}
	if result.Sources[0].Title != "Source 1" {
		t.Errorf("Sources[0].Title = %q", result.Sources[0].Title)
	}
	if result.Sources[0].ID != "grounding_0" {
		t.Errorf("Sources[0].ID = %q", result.Sources[0].ID)
	}
	if result.Sources[1].Type != "url" || result.Sources[1].URL != "https://example.com/2" {
		t.Errorf("Sources[1] = %+v", result.Sources[1])
	}

	// Retrieved context source.
	if result.Sources[2].Type != "document" || result.Sources[2].URL != "gs://bucket/doc.pdf" {
		t.Errorf("Sources[2] = %+v", result.Sources[2])
	}
	if result.Sources[2].Title != "Internal Doc" {
		t.Errorf("Sources[2].Title = %q", result.Sources[2].Title)
	}
}

func TestChat_Stream_GroundingMetadata(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, `data: {"modelVersion":"gemini-2.5-flash","candidates":[{"content":{"parts":[{"text":"Grounded answer."}]},"finishReason":"STOP","groundingMetadata":{"groundingChunks":[{"web":{"uri":"https://example.com","title":"Example"}}]}}],"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":5}}`+"\n\n")
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoStream(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	var foundSource bool
	for chunk := range result.Stream {
		if chunk.Type == provider.ChunkText && chunk.Metadata != nil {
			if src, ok := chunk.Metadata["source"].(provider.Source); ok {
				foundSource = true
				if src.Type != "url" {
					t.Errorf("source.Type = %q, want url", src.Type)
				}
				if src.URL != "https://example.com" {
					t.Errorf("source.URL = %q", src.URL)
				}
				if src.Title != "Example" {
					t.Errorf("source.Title = %q", src.Title)
				}
			}
		}
	}
	if !foundSource {
		t.Error("grounding source not found in stream chunks")
	}
}

func TestChat_Generate_NoGroundingMetadata(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{
			"modelVersion": "gemini-2.5-flash",
			"candidates": [{
				"content": {"parts": [{"text": "No grounding."}]},
				"finishReason": "STOP"
			}],
			"usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 3}
		}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	result, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	if len(result.Sources) != 0 {
		t.Errorf("len(Sources) = %d, want 0", len(result.Sources))
	}
}

func TestChat_EnvVarResolution(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "env-key")
	m := Chat("gemini-2.5-flash")
	cm := m.(*chatModel)
	if cm.opts.tokenSource == nil {
		t.Error("tokenSource should be set from GOOGLE_GENERATIVE_AI_API_KEY")
	}
}

func TestChat_EnvVarBaseURL(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "env-key")
	t.Setenv("GOOGLE_GENERATIVE_AI_BASE_URL", "https://custom.googleapis.com")
	m := Chat("gemini-2.5-flash")
	cm := m.(*chatModel)
	if cm.opts.baseURL != "https://custom.googleapis.com" {
		t.Errorf("baseURL = %q", cm.opts.baseURL)
	}
}

func TestChat_EnvVarNotOverrideExplicit(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_BASE_URL", "https://env.url")
	m := Chat("gemini-2.5-flash", WithAPIKey("explicit"), WithBaseURL("https://explicit.url"))
	cm := m.(*chatModel)
	if cm.opts.baseURL != "https://explicit.url" {
		t.Errorf("baseURL = %q", cm.opts.baseURL)
	}
}

func TestBuildRequest_LegacyGoogleSearchProviderOption(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var req struct {
			Tools []map[string]any `json:"tools"`
		}
		_ = json.Unmarshal(body, &req)

		// Should have one tool entry with "googleSearch" from legacy ProviderOptions.
		found := false
		for _, tool := range req.Tools {
			if _, ok := tool["googleSearch"]; ok {
				found = true
			}
		}
		if !found {
			t.Error("expected googleSearch tool from legacy ProviderOptions")
		}

		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":2}}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test"), WithBaseURL(server.URL))
	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "search"}}},
		},
		ProviderOptions: map[string]any{
			"google": map[string]any{
				"google_search": map[string]any{
					"dynamicRetrievalConfig": map[string]any{
						"mode":             "MODE_DYNAMIC",
						"dynamicThreshold": 0.5,
					},
				},
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestBuildRequest_ProviderDefinedTool(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		var req struct {
			Tools []map[string]any `json:"tools"`
		}
		_ = json.Unmarshal(body, &req)

		// Expect 2 tool entries: one functionDeclarations, one googleSearch.
		if len(req.Tools) != 2 {
			t.Errorf("tools count = %d, want 2", len(req.Tools))
		}

		// First entry should be functionDeclarations.
		if _, ok := req.Tools[0]["functionDeclarations"]; !ok {
			t.Error("first tool should be functionDeclarations")
		}

		// Second entry should be googleSearch (provider-defined).
		if _, ok := req.Tools[1]["googleSearch"]; !ok {
			t.Errorf("second tool should be googleSearch, got keys: %v", req.Tools[1])
		}

		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":2}}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test"), WithBaseURL(server.URL))
	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "search"}}},
		},
		Tools: []provider.ToolDefinition{
			{
				Name:        "get_weather",
				Description: "Get weather",
				InputSchema: json.RawMessage(`{"type":"object","properties":{}}`),
			},
			Tools.GoogleSearch(WithWebSearch()),
		},
	})
	if err != nil {
		t.Fatal(err)
	}
}

func TestParseSSE_ContextCancel_AllBranches(t *testing.T) {
	// Exercise every TrySend early-return path in parseSSE with a cancelled
	// context and unbuffered channel.

	tests := []struct {
		name  string
		input string
	}{
		{
			// ChunkToolCallStreamStart (line 611)
			name:  "tool_call_start",
			input: "data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"fn\",\"args\":{\"a\":1}}}]}}]}\n",
		},
		{
			// ChunkReasoning (line 629) -- thought part
			name:  "reasoning",
			input: "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"thinking\",\"thought\":true}]}}]}\n",
		},
		{
			// ChunkText (line 633)
			name:  "text",
			input: "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hello\"}]}}]}\n",
		},
		{
			// Grounding source (line 642)
			name:  "grounding_source",
			input: "data: {\"candidates\":[{\"content\":{\"parts\":[]},\"groundingMetadata\":{\"groundingChunks\":[{\"web\":{\"uri\":\"http://x\",\"title\":\"T\"}}]}}]}\n",
		},
		{
			// ChunkStepFinish (line 655)
			name:  "step_finish",
			input: "data: {\"candidates\":[{\"content\":{\"parts\":[]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":1,\"candidatesTokenCount\":1}}\n",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			ctx, cancel := context.WithCancel(t.Context())
			cancel()

			out := make(chan provider.StreamChunk) // unbuffered
			done := make(chan struct{})
			go func() {
				parseSSE(ctx, strings.NewReader(tc.input), out)
				close(done)
			}()
			<-done
			for range out {
			}
		})
	}

	// Nested: ChunkToolCall (line 619) requires start TrySend (611) to succeed first.
	t.Run("tool_call_complete_cancel", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		out := make(chan provider.StreamChunk) // unbuffered

		input := "data: {\"candidates\":[{\"content\":{\"parts\":[{\"functionCall\":{\"name\":\"fn\",\"args\":{\"a\":1}}}]}}]}\n"

		done := make(chan struct{})
		go func() {
			parseSSE(ctx, strings.NewReader(input), out)
			close(done)
		}()

		<-out // receive tool start chunk
		cancel()
		<-done
		for range out {
		}
	})

	// Nested: ChunkStepFinish after grounding sources.
	t.Run("step_finish_after_source_cancel", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		out := make(chan provider.StreamChunk) // unbuffered

		input := "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hi\"}]},\"groundingMetadata\":{\"groundingChunks\":[{\"web\":{\"uri\":\"http://x\",\"title\":\"T\"}}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":1,\"candidatesTokenCount\":1}}\n"

		done := make(chan struct{})
		go func() {
			parseSSE(ctx, strings.NewReader(input), out)
			close(done)
		}()

		<-out // text
		<-out // grounding source
		cancel()
		<-done
		for range out {
		}
	})
}

func TestBuildRequest_Tools_InvalidSchema(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	_, err := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
		Tools: []provider.ToolDefinition{
			{Name: "broken_tool", Description: "a tool with bad schema", InputSchema: json.RawMessage(`not valid json`)},
		},
	})
	if err == nil {
		t.Fatal("expected error for invalid tool schema, got nil")
	}
	if !strings.Contains(err.Error(), "invalid tool schema") {
		t.Errorf("error = %q, want 'invalid tool schema' in message", err.Error())
	}
}

// --- Coverage: DoGenerate buildRequest error path (line 131) ---

func TestDoGenerate_BuildRequestError(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL, tokenSource: provider.StaticToken("k")}}
	_, err := m.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
		Tools: []provider.ToolDefinition{
			{Name: "bad", InputSchema: json.RawMessage(`not json`)},
		},
	})
	if err == nil {
		t.Fatal("expected error from buildRequest")
	}
	if !strings.Contains(err.Error(), "invalid tool schema") {
		t.Errorf("error = %v", err)
	}
}

// --- Coverage: DoStream buildRequest error path (line 151) ---

func TestDoStream_BuildRequestError(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL, tokenSource: provider.StaticToken("k")}}
	_, err := m.DoStream(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
		Tools: []provider.ToolDefinition{
			{Name: "bad", InputSchema: json.RawMessage(`not json`)},
		},
	})
	if err == nil {
		t.Fatal("expected error from buildRequest")
	}
	if !strings.Contains(err.Error(), "invalid tool schema") {
		t.Errorf("error = %v", err)
	}
}

// --- Coverage: buildRequest ResponseFormat with no Schema (JSON mode only) ---

func TestBuildRequest_ResponseFormat_NoSchema(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	body, err := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		ResponseFormat: &provider.ResponseFormat{
			Name: "json_mode",
			// Schema intentionally nil/empty - pure JSON mode.
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	config := body.GenerationConfig.(map[string]any)
	if config["responseMimeType"] != "application/json" {
		t.Errorf("responseMimeType = %v, want application/json", config["responseMimeType"])
	}
	if _, ok := config["responseSchema"]; ok {
		t.Error("responseSchema should not be set when Schema is empty")
	}
}

// --- Coverage: mapFinishReason all values (83.3% → 100%) ---

func TestMapFinishReason_AllValues(t *testing.T) {
	tests := []struct {
		input string
		want  provider.FinishReason
	}{
		{"STOP", provider.FinishStop},
		{"MAX_TOKENS", provider.FinishLength},
		{"SAFETY", provider.FinishContentFilter},
		{"IMAGE_SAFETY", provider.FinishContentFilter},
		{"RECITATION", provider.FinishContentFilter},
		{"BLOCKLIST", provider.FinishContentFilter},
		{"PROHIBITED_CONTENT", provider.FinishContentFilter},
		{"SPII", provider.FinishContentFilter},
		{"MALFORMED_FUNCTION_CALL", provider.FinishError},
		{"UNKNOWN_REASON", provider.FinishOther},
		{"", provider.FinishOther},
	}
	for _, tt := range tests {
		if got := mapFinishReason(tt.input); got != tt.want {
			t.Errorf("mapFinishReason(%q) = %s, want %s", tt.input, got, tt.want)
		}
	}
}

// --- Coverage: doHTTP resolveToken error (no token source) ---

func TestDoHTTP_NoTokenSource(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: "http://localhost"}}
	_, err := m.doHTTP(t.Context(), "http://localhost/test", nil, nil)
	if err == nil {
		t.Fatal("expected error for missing token source")
	}
	if !strings.Contains(err.Error(), "resolving auth token") {
		t.Errorf("error = %v", err)
	}
}

// --- Coverage: doHTTP per-request headers ---

func TestDoHTTP_PerRequestHeaders(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-Per-Request") != "yes" {
			t.Errorf("missing per-request header")
		}
		if r.Header.Get("X-Provider") != "google" {
			t.Errorf("missing provider header")
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":1,"candidatesTokenCount":1}}`)
	}))
	defer srv.Close()

	model := Chat("gemini-2.5-flash",
		WithAPIKey("test-key"),
		WithBaseURL(srv.URL),
		WithHeaders(map[string]string{"X-Provider": "google"}),
	)
	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
		Headers: map[string]string{"X-Per-Request": "yes"},
	})
	if err != nil {
		t.Fatal(err)
	}
}

// --- Coverage: Image env var resolution (line 49-52) ---

func TestImage_EnvVarAPIKey(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "env-image-key")
	model := Image("imagen-4.0-generate-001")
	im := model.(*imagenModel)
	if im.opts.tokenSource == nil {
		t.Error("tokenSource should be set from GOOGLE_GENERATIVE_AI_API_KEY")
	}
}

// --- Coverage: buildRequest TopK branch (line 313) ---

func TestBuildRequest_TopK(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-flash", opts: options{baseURL: defaultBaseURL}}
	topK := 40
	body, _ := m.buildRequest(provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		TopK:     &topK,
	})
	config := body.GenerationConfig.(map[string]any)
	if config["topK"] != 40 {
		t.Errorf("topK = %v, want 40", config["topK"])
	}
}

// --- Coverage: sanitizeImpl non-map path (line 919) ---

func TestSanitizeImpl_NonMap(t *testing.T) {
	result := sanitizeImpl("a string")
	if result != "a string" {
		t.Errorf("sanitizeImpl(string) = %v, want 'a string'", result)
	}
	result = sanitizeImpl(42)
	if result != 42 {
		t.Errorf("sanitizeImpl(int) = %v, want 42", result)
	}
}

func TestImage_EnvVarAPIKey_Gemini(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "env-image-key")
	model := Image("gemini-2.5-flash-image")
	gm := model.(*geminiImageModel)
	if gm.opts.tokenSource == nil {
		t.Error("tokenSource should be set from GOOGLE_GENERATIVE_AI_API_KEY")
	}
}

func TestChat_EnvVarResolution_GeminiAPIKey(t *testing.T) {
	// GEMINI_API_KEY should work as fallback when GOOGLE_GENERATIVE_AI_API_KEY is not set.
	t.Setenv("GEMINI_API_KEY", "gemini-key")
	m := Chat("gemini-2.5-flash")
	cm := m.(*chatModel)
	if cm.opts.tokenSource == nil {
		t.Error("tokenSource should be set from GEMINI_API_KEY")
	}
}

// TestParseSSE_OverflowError_ResponseBodyPopulated verifies that a
// ContextOverflowError emitted from a streaming SSE error response includes
// both Message and ResponseBody.
func TestParseSSE_OverflowError_ResponseBodyPopulated(t *testing.T) {
	overflowMsg := "context window exceeds limit"
	data := `{"error":{"code":400,"message":"` + overflowMsg + `","status":"INVALID_ARGUMENT"}}`
	sseInput := "data: " + data + "\n\n"

	out := make(chan provider.StreamChunk, 8)
	parseSSE(t.Context(), strings.NewReader(sseInput), out)

	var chunks []provider.StreamChunk
	for c := range out {
		chunks = append(chunks, c)
	}

	if len(chunks) == 0 {
		t.Fatal("expected at least one chunk")
	}

	errChunk := chunks[0]
	if errChunk.Type != provider.ChunkError {
		t.Fatalf("chunk type = %v, want ChunkError", errChunk.Type)
	}

	var overflowErr *goai.ContextOverflowError
	if !errors.As(errChunk.Error, &overflowErr) {
		t.Fatalf("error type = %T, want *goai.ContextOverflowError", errChunk.Error)
	}
	if overflowErr.Message == "" {
		t.Error("ContextOverflowError.Message is empty")
	}
	if overflowErr.ResponseBody == "" {
		t.Error("ContextOverflowError.ResponseBody is empty; want the raw SSE data string")
	}
	if overflowErr.ResponseBody != data {
		t.Errorf("ResponseBody = %q, want %q", overflowErr.ResponseBody, data)
	}
}

// TestDoStream_ContextCancel_NoDoubleClose verifies that cancelling the context
// does not cause a panic or double-close of resp.Body.
func TestDoStream_ContextCancel_NoDoubleClose(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		// Flush a chunk then block indefinitely to simulate a stalled server.
		_, _ = fmt.Fprint(w, `data: {"modelVersion":"gemini-2.5-flash","candidates":[{"content":{"parts":[{"text":"hi"}]}}]}`+"\n\n")
		w.(http.Flusher).Flush()
		// Block until client disconnects.
		<-r.Context().Done()
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))

	ctx, cancel := context.WithCancel(t.Context())
	result, err := model.DoStream(ctx, provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Cancel context while stream is in progress.
	cancel()

	// Drain the channel; this should not panic or deadlock.
	for range result.Stream {
	}
}

// TestChat_PromptCachingIgnored verifies that passing PromptCaching=true to the Google
// provider succeeds (warning is written to stderr, not returned as error).
func TestChat_PromptCachingIgnored(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":2}}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))

	result, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
		PromptCaching: true,
	})
	if err != nil {
		t.Fatalf("DoGenerate unexpected error: %v", err)
	}
	if result.Text != "ok" {
		t.Errorf("DoGenerate Text = %q, want ok", result.Text)
	}

	streamServer := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, `data: {"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],"usageMetadata":{"promptTokenCount":5,"candidatesTokenCount":2}}`+"\n\n")
	}))
	defer streamServer.Close()

	streamModel := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(streamServer.URL))

	streamResult, err := streamModel.DoStream(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{
			{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		},
		PromptCaching: true,
	})
	if err != nil {
		t.Fatalf("DoStream unexpected error: %v", err)
	}
	var texts []string
	for chunk := range streamResult.Stream {
		if chunk.Type == provider.ChunkText {
			texts = append(texts, chunk.Text)
		}
	}
	if len(texts) != 1 || texts[0] != "ok" {
		t.Errorf("DoStream texts = %v, want [ok]", texts)
	}
}

// --- Vertex mode ---

func TestNewVertexChat(t *testing.T) {
	model := newVertexChat("gemini-2.5-pro", geminichat.Config{
		Project:     "my-proj",
		Location:    "global",
		BaseURL:     "https://vertex.example.test/models",
		TokenSource: provider.StaticToken("oauth-token"),
		Headers:     map[string]string{"X-Custom": "value"},
		HTTPClient:  &http.Client{},
	})
	vertexModel, ok := model.(*vertexChatModel)
	if !ok {
		t.Fatalf("newVertexChat() type = %T, want *vertexChatModel", model)
	}
	if vertexModel.model.opts.project != "my-proj" || vertexModel.model.opts.location != "global" {
		t.Errorf("Vertex config = %#v, want project/location preserved", vertexModel.model.opts)
	}
	if vertexModel.model.opts.vertexBaseURL != "https://vertex.example.test/models" {
		t.Errorf("vertexBaseURL = %q", vertexModel.model.opts.vertexBaseURL)
	}
}

// TestVertexEndpointURL checks the aiplatform URL construction, the "global"
// region special case, and the anti-SSRF guard.
func TestVertexEndpointURL(t *testing.T) {
	m := &chatModel{id: "gemini-2.5-pro", opts: options{isVertex: true, project: "my-proj", location: "us-central1"}}
	got, err := m.endpointURL("generateContent", "")
	if err != nil {
		t.Fatal(err)
	}
	want := "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/my-proj/locations/us-central1/publishers/google/models/gemini-2.5-pro:generateContent"
	if got != want {
		t.Errorf("vertex url:\n got %s\nwant %s", got, want)
	}

	// global region drops the host prefix.
	mg := &chatModel{id: "gemini-2.5-pro", opts: options{isVertex: true, project: "p", location: "global"}}
	got, _ = mg.endpointURL("streamGenerateContent", "?alt=sse")
	want = "https://aiplatform.googleapis.com/v1beta1/projects/p/locations/global/publishers/google/models/gemini-2.5-pro:streamGenerateContent?alt=sse"
	if got != want {
		t.Errorf("global url:\n got %s\nwant %s", got, want)
	}

	// SSRF: a project with a slash must be rejected.
	bad := &chatModel{id: "x", opts: options{isVertex: true, project: "evil.com/../../foo", location: "us-central1"}}
	if _, err := bad.endpointURL("generateContent", ""); err == nil {
		t.Error("expected error for invalid project identifier")
	}

	// SSRF: a location with a slash must be rejected.
	badLoc := &chatModel{id: "x", opts: options{isVertex: true, project: "my-proj", location: "evil.com/loc"}}
	if _, err := badLoc.endpointURL("generateContent", ""); err == nil {
		t.Error("expected error for invalid location identifier")
	}
}

// TestChat_Vertex_Generate_BearerAuth verifies that Vertex mode authenticates
// DoGenerate with Bearer token and parses the response.
func TestChat_Vertex_Generate_BearerAuth(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Authorization"); got != "Bearer oauth-token" {
			t.Errorf("Authorization = %q, want Bearer oauth-token", got)
		}
		if r.Header.Get("x-goog-api-key") != "" {
			t.Error("vertex must not send x-goog-api-key")
		}
		if !strings.Contains(r.URL.Path, "gemini-2.5-pro") {
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"candidates":[{"content":{"parts":[{"text":"hola"}]},"finishReason":"STOP"}]}`)
	}))
	defer server.Close()

	model := Chat("gemini-2.5-pro",
		WithTokenSource(provider.StaticToken("oauth-token")),
		WithVertex("my-proj", "us-central1"),
		WithVertexBaseURL(server.URL))

	res, err := model.DoGenerate(context.Background(), provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if res.Text != "hola" {
		t.Errorf("text = %q, want hola", res.Text)
	}
}

func TestChat_Vertex_IgnoresGeminiEnvironment(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "gemini-api-key")
	t.Setenv("GEMINI_API_KEY", "gemini-fallback-key")
	t.Setenv("GOOGLE_GENERATIVE_AI_BASE_URL", "https://gemini.example.test")

	model := Chat("gemini-2.5-pro", WithVertex("my-proj", "us-central1"))
	vertexModel, ok := model.(*vertexChatModel)
	if !ok {
		t.Fatalf("Chat() type = %T, want *vertexChatModel", model)
	}
	if vertexModel.model.opts.tokenSource != nil {
		t.Error("Vertex mode must not use a Gemini API key from the environment")
	}
	if vertexModel.model.opts.baseURL != defaultBaseURL {
		t.Errorf("Vertex baseURL = %q, want default %q", vertexModel.model.opts.baseURL, defaultBaseURL)
	}
}

func TestChat_Vertex_RejectsAPIKey(t *testing.T) {
	model := Chat("gemini-2.5-pro",
		WithVertex("my-proj", "us-central1"),
		WithAPIKey("gemini-api-key"))

	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
	})
	if err == nil || !strings.Contains(err.Error(), "OAuth token source") {
		t.Fatalf("DoGenerate() error = %v, want OAuth token source error", err)
	}
}

func TestChat_Vertex_AuthOptionPrecedence(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Authorization"); got != "Bearer oauth-token" {
			t.Errorf("Authorization = %q, want Bearer oauth-token", got)
		}
		_, _ = fmt.Fprint(w, `{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`)
	}))
	defer server.Close()

	t.Run("token source after API key wins", func(t *testing.T) {
		model := Chat("gemini-2.5-pro",
			WithVertex("my-proj", "us-central1"),
			WithAPIKey("gemini-api-key"),
			WithTokenSource(provider.StaticToken("oauth-token")),
			WithVertexBaseURL(server.URL))
		if _, err := model.DoGenerate(t.Context(), provider.GenerateParams{
			Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		}); err != nil {
			t.Fatal(err)
		}
	})

	t.Run("API key after token source is rejected", func(t *testing.T) {
		model := Chat("gemini-2.5-pro",
			WithVertex("my-proj", "us-central1"),
			WithTokenSource(provider.StaticToken("oauth-token")),
			WithAPIKey("gemini-api-key"),
			WithVertexBaseURL(server.URL))
		_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
			Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
		})
		if err == nil || !strings.Contains(err.Error(), "OAuth token source") {
			t.Fatalf("DoGenerate() error = %v, want OAuth token source error", err)
		}
	})
}

func TestChat_Vertex_MissingTokenFailsGenerateAndStream(t *testing.T) {
	model := Chat("gemini-2.5-pro", WithVertex("my-proj", "us-central1"))
	params := provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
	}
	if _, err := model.DoGenerate(t.Context(), params); err == nil || !strings.Contains(err.Error(), "no API key or token source") {
		t.Errorf("DoGenerate() error = %v, want missing token error", err)
	}
	if _, err := model.DoStream(t.Context(), params); err == nil || !strings.Contains(err.Error(), "no API key or token source") {
		t.Errorf("DoStream() error = %v, want missing token error", err)
	}
}

func TestVertexOptionsRejectedByNonChatModels(t *testing.T) {
	t.Setenv("GOOGLE_GENERATIVE_AI_API_KEY", "")
	t.Setenv("GEMINI_API_KEY", "")
	opts := []Option{
		WithVertex("my-proj", "us-central1"),
		WithTokenSource(provider.StaticToken("oauth-token")),
	}
	want := "WithVertex is only supported by Chat"

	for _, modelID := range []string{"imagen-4.0-generate-001", "gemini-2.5-flash-image"} {
		t.Run("image "+modelID, func(t *testing.T) {
			_, err := Image(modelID, opts...).DoGenerate(t.Context(), provider.ImageParams{Prompt: "draw", N: 1})
			if err == nil || !strings.Contains(err.Error(), want) {
				t.Fatalf("DoGenerate() error = %v, want %q", err, want)
			}
		})
	}

	t.Run("embedding", func(t *testing.T) {
		_, err := Embedding("text-embedding-004", opts...).DoEmbed(t.Context(), []string{"hello"}, provider.EmbedParams{})
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("DoEmbed() error = %v, want %q", err, want)
		}
	})

	t.Run("video", func(t *testing.T) {
		_, err := Video("veo-3.0-generate-preview", opts...).DoGenerate(t.Context(), provider.VideoParams{Prompt: "wave", N: 1})
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Fatalf("DoGenerate() error = %v, want %q", err, want)
		}
	})
}

func TestChat_Vertex_DoesNotAdvertiseFileUpload(t *testing.T) {
	model := Chat("gemini-2.5-pro",
		WithTokenSource(provider.StaticToken("oauth-token")),
		WithVertex("my-proj", "us-central1"))

	if _, ok := model.(provider.FileUploadCapableModel); ok {
		t.Fatalf("Vertex model type %T must not implement FileUploadCapableModel", model)
	}
	if caps := provider.ModelCapabilitiesOf(model); caps.FileUpload {
		t.Error("Vertex model must not advertise file upload")
	}
	if got := model.ModelID(); got != "gemini-2.5-pro" {
		t.Errorf("ModelID() = %q, want gemini-2.5-pro", got)
	}
}

func TestChat_Vertex_WithBaseURLDoesNotOverrideVertexEndpoint(t *testing.T) {
	model := Chat("gemini-2.5-pro",
		WithTokenSource(provider.StaticToken("oauth-token")),
		WithVertex("my-proj", "us-central1"),
		WithBaseURL("https://gemini.example.test"))
	vertexModel := model.(*vertexChatModel)

	got, err := vertexModel.model.endpointURL("generateContent", "")
	if err != nil {
		t.Fatal(err)
	}
	want := "https://us-central1-aiplatform.googleapis.com/v1beta1/projects/my-proj/locations/us-central1/publishers/google/models/gemini-2.5-pro:generateContent"
	if got != want {
		t.Errorf("endpointURL() = %q, want %q", got, want)
	}
}

func TestChat_VertexBaseURLIsNormalizedAndIgnoredOutsideVertex(t *testing.T) {
	vertex := Chat("gemini-2.5-pro",
		WithVertex("my-proj", "us-central1"),
		WithTokenSource(provider.StaticToken("oauth-token")),
		WithVertexBaseURL("https://vertex.example.test/models/"))
	got, err := vertex.(*vertexChatModel).model.endpointURL("generateContent", "")
	if err != nil {
		t.Fatal(err)
	}
	if want := "https://vertex.example.test/models/gemini-2.5-pro:generateContent"; got != want {
		t.Errorf("endpointURL() = %q, want %q", got, want)
	}

	gemini := Chat("gemini-2.5-flash",
		WithAPIKey("api-key"),
		WithBaseURL("https://gemini.example.test"),
		WithVertexBaseURL("https://vertex.example.test/models"))
	got, err = gemini.(*chatModel).endpointURL("generateContent", "")
	if err != nil {
		t.Fatal(err)
	}
	if want := "https://gemini.example.test/v1beta/models/gemini-2.5-flash:generateContent"; got != want {
		t.Errorf("endpointURL() = %q, want %q", got, want)
	}
}

// TestChat_Vertex_InvalidEndpointErrors verifies that DoGenerate and DoStream
// return errors when endpointURL fails due to invalid identifiers.
func TestChat_Vertex_InvalidEndpointErrors(t *testing.T) {
	model := Chat("gemini-2.5-pro",
		WithTokenSource(provider.StaticToken("token")),
		WithVertex("invalid/project", "us-central1"))

	params := provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
	}

	if _, err := model.DoGenerate(context.Background(), params); err == nil {
		t.Error("DoGenerate should fail for invalid vertex project")
	}

	if _, err := model.DoStream(context.Background(), params); err == nil {
		t.Error("DoStream should fail for invalid vertex project")
	}
}

// TestChat_Vertex_BearerAuth verifies that Vertex mode authenticates with a
// Bearer token (not x-goog-api-key) and still parses the native SSE stream.
func TestChat_Vertex_BearerAuth(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if got := r.Header.Get("Authorization"); got != "Bearer oauth-token" {
			t.Errorf("Authorization = %q, want Bearer oauth-token", got)
		}
		if r.Header.Get("x-goog-api-key") != "" {
			t.Error("vertex must not send x-goog-api-key")
		}
		if !strings.Contains(r.URL.Path, "gemini-2.5-pro") {
			t.Errorf("unexpected path: %s", r.URL.Path)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		_, _ = fmt.Fprint(w, "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hola\"}]},\"finishReason\":\"STOP\"}]}\n\n")
	}))
	defer server.Close()

	// Vertex endpoint overrides are separate from Gemini API base URL overrides.
	model := Chat("gemini-2.5-pro",
		WithTokenSource(provider.StaticToken("oauth-token")),
		WithVertex("my-proj", "us-central1"),
		WithVertexBaseURL(server.URL))

	res, err := model.DoStream(context.Background(), provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	var text string
	for chunk := range res.Stream {
		if chunk.Type == provider.ChunkText {
			text += chunk.Text
		}
	}
	if text != "hola" {
		t.Errorf("text = %q, want hola", text)
	}
}

func TestBuildRequest_ToolConfigRequiresGoogleNamespace(t *testing.T) {
	m := &chatModel{id: "gemini-3.5-flash", opts: options{baseURL: defaultBaseURL}}
	tests := []struct {
		name string
		opts map[string]any
		want bool
	}{
		{
			name: "flat option is ignored",
			opts: map[string]any{
				"toolConfig": map[string]any{"includeServerSideToolInvocations": true},
			},
		},
		{
			name: "unsupported spelling is ignored",
			opts: map[string]any{
				"google": map[string]any{
					"toolConfig": map[string]any{"include_server_side_tool_invocations": true},
				},
			},
		},
		{
			name: "non-boolean value is ignored",
			opts: map[string]any{
				"google": map[string]any{
					"toolConfig": map[string]any{"includeServerSideToolInvocations": map[string]any{"enabled": true}},
				},
			},
		},
		{
			name: "google option is accepted",
			opts: map[string]any{
				"google": map[string]any{
					"toolConfig": map[string]any{"includeServerSideToolInvocations": true},
				},
			},
			want: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			body, err := m.buildRequest(provider.GenerateParams{
				Messages:        []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "search"}}}},
				ProviderOptions: tt.opts,
			})
			if err != nil {
				t.Fatal(err)
			}
			if tt.want {
				tc := body.ToolConfig.(map[string]any)
				if got := tc["includeServerSideToolInvocations"]; got != true {
					t.Errorf("includeServerSideToolInvocations = %v, want true", got)
				}
			} else if body.ToolConfig != nil {
				t.Errorf("ToolConfig = %v, want nil", body.ToolConfig)
			}
		})
	}
}

func TestBuildRequest_RawToolConfigCannotOverrideSDKFields(t *testing.T) {
	m := &chatModel{id: "gemini-3.5-flash", opts: options{baseURL: defaultBaseURL}}
	wantRetrieval := map[string]any{"latLng": map[string]any{"latitude": 1.0, "longitude": 2.0}}
	body, err := m.buildRequest(provider.GenerateParams{
		Messages:   []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "search"}}}},
		ToolChoice: "auto",
		ProviderOptions: map[string]any{
			"google": map[string]any{
				"retrievalConfig": wantRetrieval,
				"toolConfig": map[string]any{
					"includeServerSideToolInvocations": true,
					"functionCallingConfig":            map[string]any{"mode": "NONE"},
					"retrievalConfig":                  map[string]any{"invalid": true},
					"unsupported":                      true,
				},
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	tc := body.ToolConfig.(map[string]any)
	if got := tc["functionCallingConfig"].(map[string]any)["mode"]; got != "AUTO" {
		t.Errorf("functionCallingConfig.mode = %v, want AUTO", got)
	}
	if got := tc["retrievalConfig"]; !reflect.DeepEqual(got, wantRetrieval) {
		t.Errorf("retrievalConfig = %#v, want %#v", got, wantRetrieval)
	}
	if got := tc["includeServerSideToolInvocations"]; got != true {
		t.Errorf("includeServerSideToolInvocations = %v, want true", got)
	}
	if _, ok := tc["unsupported"]; ok {
		t.Error("unsupported raw toolConfig field must not be forwarded")
	}
}

func TestChat_Generate_SerializesIncludeServerSideToolInvocations(t *testing.T) {
	var request map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
			t.Errorf("decode request: %v", err)
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}]}`)
	}))
	defer server.Close()

	model := Chat("gemini-3.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "search"}}}},
		ProviderOptions: map[string]any{
			"google": map[string]any{
				"toolConfig": map[string]any{"includeServerSideToolInvocations": true},
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	tc := request["toolConfig"].(map[string]any)
	if got := tc["includeServerSideToolInvocations"]; got != true {
		t.Errorf("includeServerSideToolInvocations = %v, want true", got)
	}
	if _, ok := tc["include_server_side_tool_invocations"]; ok {
		t.Error("snake_case include_server_side_tool_invocations must not be serialized")
	}
}

func TestParseSSE_ServerSideToolCallAndResponsePreserveThoughtSignatureAndOrder(t *testing.T) {
	input := strings.Join([]string{
		`data: {"candidates":[{"content":{"parts":[{"text":"Thinking...","thought":true}]}}]}`,
		`data: {"candidates":[{"content":{"parts":[{"thoughtSignature":"sig-tc","toolCall":{"id":"call_ws_1","toolType":"GOOGLE_SEARCH_WEB","args":{"queries":["zed title"]}}},{"functionCall":{"id":"call_fc_1","name":"spawn_agent","args":{"prompt":"hi"}}}]}}]}`,
		`data: {"candidates":[{"content":{"parts":[{"thoughtSignature":"sig-tr","toolResponse":{"id":"call_ws_1","toolType":"GOOGLE_SEARCH_WEB"}}]},"finishReason":"STOP"}]}`,
		"",
	}, "\n\n")

	out := make(chan provider.StreamChunk, 16)
	parseSSE(t.Context(), strings.NewReader(input), out)

	var toolCalls []provider.StreamChunk
	var streamStarts []string
	var stepFinishReason provider.FinishReason
	for ch := range out {
		switch ch.Type {
		case provider.ChunkToolCallStreamStart:
			streamStarts = append(streamStarts, ch.ToolName)
		case provider.ChunkToolCall:
			toolCalls = append(toolCalls, ch)
		case provider.ChunkStepFinish:
			stepFinishReason = ch.FinishReason
		}
	}

	if !reflect.DeepEqual(streamStarts, []string{"spawn_agent"}) {
		t.Fatalf("streamStarts = %v, want [spawn_agent] (server toolCall/toolResponse must not emit start)", streamStarts)
	}
	if stepFinishReason != provider.FinishToolCalls {
		t.Fatalf("stepFinishReason = %v, want %v", stepFinishReason, provider.FinishToolCalls)
	}
	if len(toolCalls) != 3 {
		t.Fatalf("got %d ChunkToolCall chunks, want 3 (toolCall, functionCall, toolResponse): %+v", len(toolCalls), toolCalls)
	}
	if toolCalls[0].ToolName != "GOOGLE_SEARCH_WEB" || toolCalls[0].ToolCallID != "call_ws_1" {
		t.Fatalf("chunk[0] = %+v, want GOOGLE_SEARCH_WEB", toolCalls[0])
	}
	if exec, _ := toolCalls[0].Metadata["providerExecuted"].(bool); !exec {
		t.Fatalf("chunk[0] must mark providerExecuted=true: %+v", toolCalls[0].Metadata)
	}
	gm0, _ := toolCalls[0].Metadata["google"].(map[string]any)
	if gm0["thoughtSignature"] != "sig-tc" || gm0["rawPart"] == nil {
		t.Fatalf("chunk[0] metadata.google = %#v, want thoughtSignature+rawPart", gm0)
	}
	if toolCalls[1].ToolName != "spawn_agent" || toolCalls[1].ToolCallID != "call_fc_1" {
		t.Fatalf("chunk[1] = %+v, want spawn_agent", toolCalls[1])
	}
	if toolCalls[2].ToolName != "GOOGLE_SEARCH_WEB" || toolCalls[2].ToolCallID != "call_ws_1" {
		t.Fatalf("chunk[2] = %+v, want GOOGLE_SEARCH_WEB toolResponse", toolCalls[2])
	}
	if exec, _ := toolCalls[2].Metadata["providerExecuted"].(bool); !exec {
		t.Fatalf("chunk[2] must mark providerExecuted=true: %+v", toolCalls[2].Metadata)
	}
	gm2, _ := toolCalls[2].Metadata["google"].(map[string]any)
	if gm2["thoughtSignature"] != "sig-tr" || gm2["rawPart"] == nil {
		t.Fatalf("chunk[2] metadata.google = %#v, want thoughtSignature+rawPart", gm2)
	}
}

func TestParseResponse_ServerSideToolCallAndResponse(t *testing.T) {
	t.Run("server only keeps FinishStop", func(t *testing.T) {
		body := `{
			"candidates":[{"content":{"parts":[
				{"thoughtSignature":"sig-tc","toolCall":{"id":"ws1","toolType":"GOOGLE_SEARCH_WEB","args":{"queries":["q"]}}},
				{"thoughtSignature":"sig-tr","toolResponse":{"id":"ws1","toolType":"GOOGLE_SEARCH_WEB"}},
				{"text":"done"}
			]},"finishReason":"STOP"}]
		}`
		res, err := parseResponse([]byte(body))
		if err != nil {
			t.Fatal(err)
		}
		if res.FinishReason != provider.FinishStop {
			t.Fatalf("FinishReason = %v, want %v", res.FinishReason, provider.FinishStop)
		}
		if len(res.ToolCalls) != 2 {
			t.Fatalf("ToolCalls = %d, want 2", len(res.ToolCalls))
		}
		for i, tc := range res.ToolCalls {
			if exec, _ := tc.Metadata["providerExecuted"].(bool); !exec {
				t.Fatalf("ToolCalls[%d] must mark providerExecuted=true", i)
			}
		}
	})

	t.Run("mixed server and client keeps FinishToolCalls and order", func(t *testing.T) {
		body := `{
			"candidates":[{"content":{"parts":[
				{"thoughtSignature":"sig-tc","toolCall":{"id":"ws1","toolType":"GOOGLE_SEARCH_WEB","args":{"queries":["q"]}}},
				{"functionCall":{"id":"fc1","name":"read_file","args":{"path":"a.go"}}},
				{"thoughtSignature":"sig-tr","toolResponse":{"id":"ws1","toolType":"GOOGLE_SEARCH_WEB"}}
			]},"finishReason":"STOP"}]
		}`
		res, err := parseResponse([]byte(body))
		if err != nil {
			t.Fatal(err)
		}
		if res.FinishReason != provider.FinishToolCalls {
			t.Fatalf("FinishReason = %v, want %v", res.FinishReason, provider.FinishToolCalls)
		}
		if len(res.ToolCalls) != 3 || res.ToolCalls[1].Name != "read_file" {
			t.Fatalf("ToolCalls = %+v, want [toolCall, read_file, toolResponse]", res.ToolCalls)
		}
	})
}

func TestParseSSE_EmptyPartWithThoughtSignatureNotDropped(t *testing.T) {
	input := "data: " + `{"candidates":[{"content":{"parts":[{"functionCall":{"id":"fc1","name":"spawn_agent","args":{}}},{"text":"","thoughtSignature":"sig-trailing"}]},"finishReason":"STOP"}]}` + "\n\n"
	out := make(chan provider.StreamChunk, 8)
	parseSSE(t.Context(), strings.NewReader(input), out)

	var got []provider.StreamChunk
	for ch := range out {
		if ch.Type == provider.ChunkToolCall {
			got = append(got, ch)
		}
	}
	if len(got) != 2 {
		t.Fatalf("got %d ChunkToolCall chunks, want 2 (functionCall + trailing signed empty part): %+v", len(got), got)
	}
	gm, _ := got[1].Metadata["google"].(map[string]any)
	if gm["thoughtSignature"] != "sig-trailing" || gm["rawPart"] == nil {
		t.Fatalf("trailing empty part lost signature/rawPart: %#v", gm)
	}
}

func TestConvertMessages_ServerSideRawPartRoundTripsVerbatim(t *testing.T) {
	rawCall := json.RawMessage(`{"thoughtSignature":"sig-tc","toolCall":{"id":"ws1","toolType":"GOOGLE_SEARCH_WEB","args":{"queries":["q"]}}}`)
	rawResp := json.RawMessage(`{"thoughtSignature":"sig-tr","toolResponse":{"id":"ws1","toolType":"GOOGLE_SEARCH_WEB"}}`)

	msgs := convertMessages([]provider.Message{
		{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}},
		{Role: provider.RoleAssistant, Content: []provider.Part{
			{Type: provider.PartToolCall, ToolCallID: "ws1", ToolName: "GOOGLE_SEARCH_WEB", ProviderOptions: map[string]any{
				"providerExecuted": true,
				"google":           map[string]any{"rawPart": rawCall, "thoughtSignature": "sig-tc"},
			}},
			{Type: provider.PartToolCall, ToolCallID: "fc1", ToolName: "spawn_agent", ToolInput: json.RawMessage(`{"prompt":"x"}`)},
			{Type: provider.PartToolCall, ToolCallID: "ws1", ToolName: "GOOGLE_SEARCH_WEB", ProviderOptions: map[string]any{
				"providerExecuted": true,
				"google":           map[string]any{"rawPart": rawResp, "thoughtSignature": "sig-tr"},
			}},
		}},
	})

	parts := msgs[1]["parts"].([]map[string]any)
	if len(parts) != 3 {
		t.Fatalf("len(parts) = %d, want 3: %#v", len(parts), parts)
	}
	if parts[0]["toolCall"] == nil || parts[0]["thoughtSignature"] != "sig-tc" || parts[0]["functionCall"] != nil {
		t.Fatalf("parts[0] = %#v, want verbatim toolCall with thoughtSignature", parts[0])
	}
	if parts[1]["functionCall"] == nil {
		t.Fatalf("parts[1] = %#v, want functionCall", parts[1])
	}
	if parts[2]["toolResponse"] == nil || parts[2]["thoughtSignature"] != "sig-tr" || parts[2]["functionCall"] != nil {
		t.Fatalf("parts[2] = %#v, want verbatim toolResponse with thoughtSignature", parts[2])
	}
}

func TestChat_StreamText_MultiStepServerToolBeforeFunctionCall(t *testing.T) {
	var step atomic.Int32
	var step2Contents []map[string]any
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		n := step.Add(1)
		var req struct {
			Contents []map[string]any `json:"contents"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			t.Errorf("decode step %d: %v", n, err)
		}
		w.Header().Set("Content-Type", "text/event-stream")
		if n == 1 {
			_, _ = fmt.Fprint(w, strings.Join([]string{
				`data: {"candidates":[{"content":{"parts":[{"text":"Thinking","thought":true}]}}]}`,
				`data: {"candidates":[{"content":{"parts":[{"thoughtSignature":"sig-tc","toolCall":{"id":"ws1","toolType":"GOOGLE_SEARCH_WEB","args":{"queries":["q"]}}},{"functionCall":{"id":"fc1","name":"spawn_agent","args":{"prompt":"x"}}}]}}]}`,
				`data: {"candidates":[{"content":{"parts":[{"thoughtSignature":"sig-tr","toolResponse":{"id":"ws1","toolType":"GOOGLE_SEARCH_WEB"}}]},"finishReason":"STOP"}]}`,
				"",
			}, "\n\n"))
			return
		}
		step2Contents = req.Contents
		_, _ = fmt.Fprint(w, `data: {"candidates":[{"content":{"parts":[{"text":"all done"}]},"finishReason":"STOP"}]}`+"\n\n")
	}))
	defer server.Close()

	model := Chat("gemini-2.5-flash", WithAPIKey("test-key"), WithBaseURL(server.URL))
	spawnTool := goai.Tool{
		Name:        "spawn_agent",
		Description: "spawn",
		InputSchema: json.RawMessage(`{"type":"object"}`),
		Execute: func(_ context.Context, _ json.RawMessage) (string, error) {
			return "launched", nil
		},
	}
	gs := Tools.GoogleSearch()
	serverTool := goai.Tool{
		Name:                   gs.Name,
		ProviderDefinedType:    gs.ProviderDefinedType,
		ProviderDefinedOptions: gs.ProviderDefinedOptions,
	}

	stream, err := goai.StreamText(t.Context(), model,
		goai.WithPrompt("do task"),
		goai.WithTools(spawnTool, serverTool),
		goai.WithMaxSteps(3),
		goai.WithProviderOptions(map[string]any{
			"google": map[string]any{
				"toolConfig": map[string]any{"includeServerSideToolInvocations": true},
			},
		}),
	)
	if err != nil {
		t.Fatalf("StreamText: %v", err)
	}
	res := stream.Result()
	if err := stream.Err(); err != nil {
		t.Fatalf("stream.Err: %v", err)
	}
	if len(res.Steps) != 2 || res.Steps[1].Text != "all done" {
		t.Fatalf("res.Steps = %+v, want step 2 text 'all done'", res.Steps)
	}
	if len(step2Contents) != 3 {
		t.Fatalf("step2Contents = %d, want 3: %#v", len(step2Contents), step2Contents)
	}
	modelParts := step2Contents[1]["parts"].([]any)
	if len(modelParts) != 4 {
		t.Fatalf("step2 model parts = %d, want 4 ([thought, toolCall, functionCall, toolResponse]): %#v", len(modelParts), modelParts)
	}
	p1 := modelParts[1].(map[string]any)
	p2 := modelParts[2].(map[string]any)
	p3 := modelParts[3].(map[string]any)
	if p1["toolCall"] == nil || p1["thoughtSignature"] != "sig-tc" {
		t.Fatalf("step2 model parts[1] = %#v, want toolCall+sig-tc", p1)
	}
	if p2["functionCall"] == nil {
		t.Fatalf("step2 model parts[2] = %#v, want functionCall", p2)
	}
	if p3["toolResponse"] == nil || p3["thoughtSignature"] != "sig-tr" {
		t.Fatalf("step2 model parts[3] = %#v, want toolResponse+sig-tr", p3)
	}
}

func TestDecodeGoogleRawPart_VariantsAndFallbacks(t *testing.T) {
	validJSON := `{"thoughtSignature":"sig-1","toolCall":{"id":"ws1","toolType":"GOOGLE_SEARCH_WEB"}}`
	validCases := []struct {
		name string
		val  any
	}{
		{"map", map[string]any{"thoughtSignature": "sig-1", "toolCall": map[string]any{"id": "ws1"}}},
		{"json.RawMessage", json.RawMessage(validJSON)},
		{"bytes", []byte(validJSON)},
		{"string", validJSON},
	}
	for _, tc := range validCases {
		t.Run("valid/"+tc.name, func(t *testing.T) {
			got, ok := decodeGoogleRawPart(tc.val)
			if !ok || got["thoughtSignature"] != "sig-1" || got["toolCall"] == nil {
				t.Fatalf("decodeGoogleRawPart(%s) = (%#v, %v), want valid map", tc.name, got, ok)
			}
		})
	}

	invalidCases := []struct {
		name string
		val  any
	}{
		{"nil", nil},
		{"empty map", map[string]any{}},
		{"empty raw", json.RawMessage(nil)},
		{"invalid raw", json.RawMessage(`{`)},
		{"empty json raw", json.RawMessage(`{}`)},
		{"empty bytes", []byte(nil)},
		{"invalid bytes", []byte(`{`)},
		{"empty string", ""},
		{"invalid string", "{"},
		{"empty object string", "{}"},
		{"unsupported type", 42},
	}
	for _, tc := range invalidCases {
		t.Run("invalid/"+tc.name, func(t *testing.T) {
			if got, ok := decodeGoogleRawPart(tc.val); ok || got != nil {
				t.Fatalf("decodeGoogleRawPart(%s) = (%#v, %v), want (nil, false)", tc.name, got, ok)
			}
		})
	}
}

func TestGeminiPart_RawJSONFallbackAndUnmarshalError(t *testing.T) {
	var bad geminiPart
	if err := json.Unmarshal([]byte(`{"text":123}`), &bad); err == nil {
		t.Fatal("expected UnmarshalJSON error for wrong field type")
	}

	direct := geminiPart{ThoughtSignature: "sig-direct"}
	raw := direct.rawJSON()
	if !strings.Contains(string(raw), `"thoughtSignature":"sig-direct"`) {
		t.Fatalf("rawJSON() = %s, want marshaled thoughtSignature", raw)
	}
	_, _, _, meta, ok := direct.serverSidePart()
	if !ok || meta["providerExecuted"] != true {
		t.Fatalf("serverSidePart() on direct struct = (%#v, %v), want ok", meta, ok)
	}

	unmarshalable := geminiPart{ToolCall: json.RawMessage(`{invalid`)}
	if raw := unmarshalable.rawJSON(); raw != nil {
		t.Fatalf("rawJSON() on invalid ToolCall = %s, want nil", raw)
	}
	if _, _, _, _, ok := unmarshalable.serverSidePart(); ok {
		t.Fatal("serverSidePart() on invalid ToolCall should return false")
	}
}

func TestParseSSE_CancelOnServerSidePart(t *testing.T) {
	input := "data: " + `{"candidates":[{"content":{"parts":[{"thoughtSignature":"sig-tc","toolCall":{"id":"ws1","toolType":"GOOGLE_SEARCH_WEB","args":{"queries":["q"]}}}]}}]}` + "\n\n"
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	out := make(chan provider.StreamChunk)
	parseSSE(ctx, strings.NewReader(input), out)
}
