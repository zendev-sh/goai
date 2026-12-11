package goai

import (
	"cmp"
	"encoding/json"
	"fmt"
	"net/http"
	"regexp"
	"slices"

	"github.com/zendev-sh/goai/internal/httpc"
)

// ContextOverflowError indicates the prompt exceeded the model's context window.
type ContextOverflowError struct {
	Message      string
	ResponseBody string
}

func (e *ContextOverflowError) Error() string {
	return e.Message
}

// PanicError wraps a value recovered from a panic in a user-provided callback
// (a lifecycle hook or the StopWhen predicate). It is returned by GenerateText
// and GenerateObject, and surfaced through stream.Err() for StreamText and
// StreamObject, so callers can intercept callback panics programmatically
// instead of having them swallowed.
//
// Panics inside the tool path (tool Execute, OnToolCallStart, OnToolCall,
// OnBeforeToolExecute, OnAfterToolExecute) are NOT wrapped in a PanicError:
// they keep their resilient behavior (converted to a tool error, the agent
// loop continues). They are still reported to any OnPanic hook.
//
// Value and Stack may contain sensitive data (panic arguments, captured
// variables, credentials). They are deliberately NOT included in Error() so a
// logged error string cannot leak them; access the fields explicitly and
// sanitize before logging or exporting.
type PanicError struct {
	// Phase identifies the callback that panicked, e.g. "OnStepFinish",
	// "OnFinish", "OnResponse", "OnRequest", "OnBeforeStep", "StopWhen".
	Phase string

	// Value is the value passed to panic(). May contain sensitive data; see the
	// type doc. Not included in Error().
	Value any

	// Stack is the goroutine stack captured at the recovery point. May contain
	// sensitive data; see the type doc. Not included in Error().
	Stack []byte
}

// Error returns a message identifying the phase only. The panic value is
// intentionally omitted to avoid leaking sensitive data into logged error
// strings; read Value/Unwrap for the underlying cause.
func (e *PanicError) Error() string {
	return fmt.Sprintf("goai: panic in %s", e.Phase)
}

// Unwrap returns the panic value if it is itself an error, enabling
// errors.Is/errors.As against the original cause; otherwise it returns nil.
func (e *PanicError) Unwrap() error {
	if err, ok := e.Value.(error); ok {
		return err
	}
	return nil
}

// APIError represents a non-overflow API error.
type APIError struct {
	Message         string
	StatusCode      int
	IsRetryable     bool
	ResponseBody    string
	ResponseHeaders map[string]string
}

func (e *APIError) Error() string {
	return e.Message
}

// Compiled overflow detection patterns -- ported from opencode's error.ts.
var overflowPatterns = []*regexp.Regexp{
	regexp.MustCompile(`(?i)prompt is too long`),                       // Anthropic
	regexp.MustCompile(`(?i)input is too long for requested model`),    // Amazon Bedrock
	regexp.MustCompile(`(?i)exceeds the context window`),               // OpenAI
	regexp.MustCompile(`(?i)input token count.*exceeds the maximum`),   // Google Gemini
	regexp.MustCompile(`(?i)maximum prompt length is \d+`),             // xAI (Grok)
	regexp.MustCompile(`(?i)reduce the length of the messages`),        // Groq
	regexp.MustCompile(`(?i)maximum context length is \d+ tokens`),     // OpenRouter, DeepSeek
	regexp.MustCompile(`(?i)exceeds the limit of \d+`),                 // GitHub Copilot
	regexp.MustCompile(`(?i)exceeds the available context size`),       // llama.cpp server
	regexp.MustCompile(`(?i)greater than the context length`),          // LM Studio
	regexp.MustCompile(`(?i)context window exceeds limit`),             // MiniMax
	regexp.MustCompile(`(?i)exceeded model token limit`),               // Kimi, Moonshot
	regexp.MustCompile(`(?i)context[_ ]length[_ ]exceeded`),            // Generic fallback
	regexp.MustCompile(`(?i)^4(00|13)\s*(status code)?\s*\(no body\)`), // Cerebras, Mistral
}

// IsOverflow checks if an error message indicates a context overflow.
func IsOverflow(message string) bool {
	return slices.ContainsFunc(overflowPatterns, func(p *regexp.Regexp) bool {
		return p.MatchString(message)
	})
}

// StreamErrorType classifies parsed stream errors.
type StreamErrorType string

const (
	StreamErrorContextOverflow StreamErrorType = "context_overflow"
	StreamErrorAPI             StreamErrorType = "api_error"
)

// ParsedStreamError represents a parsed error from an SSE stream.
type ParsedStreamError struct {
	Type         StreamErrorType
	Message      string
	IsRetryable  bool
	ResponseBody string
}

// ParseStreamError parses a stream error event (used by Anthropic/OpenAI error events).
// Any event with type "error", or with an embedded error object, yields a
// non-nil result; a few well-known codes get a more specific classification.
func ParseStreamError(body []byte) *ParsedStreamError {
	var obj struct {
		Type  string `json:"type"`
		Error *struct {
			Code    json.RawMessage `json:"code"` // string or number, depending on the provider
			Message string          `json:"message"`
		} `json:"error"`
	}
	if err := json.Unmarshal(body, &obj); err != nil {
		return nil
	}
	if obj.Type != "error" && obj.Error == nil {
		return nil
	}

	var code, message string
	if obj.Error != nil {
		// Numeric codes leave code empty: none of the special cases below are numeric.
		_ = json.Unmarshal(obj.Error.Code, &code)
		message = obj.Error.Message
	}

	if obj.Type == "error" {
		switch code {
		case "context_length_exceeded":
			return &ParsedStreamError{
				Type:         StreamErrorContextOverflow,
				Message:      "Input exceeds context window of this model",
				ResponseBody: string(body),
			}
		case "insufficient_quota":
			return &ParsedStreamError{
				Type:         StreamErrorAPI,
				Message:      "Quota exceeded. Check your plan and billing details.",
				IsRetryable:  false,
				ResponseBody: string(body),
			}
		case "usage_not_included":
			return &ParsedStreamError{
				Type:         StreamErrorAPI,
				Message:      "To use Codex with your ChatGPT plan, upgrade to Plus.",
				IsRetryable:  false,
				ResponseBody: string(body),
			}
		case "invalid_prompt":
			return &ParsedStreamError{
				Type:         StreamErrorAPI,
				Message:      cmp.Or(message, "Invalid prompt."),
				IsRetryable:  false,
				ResponseBody: string(body),
			}
		}
	}

	// Any other error event, including embedded error objects without
	// type:"error" (OpenRouter, vLLM, LM Studio, llama.cpp server, etc.).
	return streamErrorFromMessage(cmp.Or(message, "unknown stream error"), body)
}

func streamErrorFromMessage(message string, body []byte) *ParsedStreamError {
	if IsOverflow(message) {
		return &ParsedStreamError{
			Type:         StreamErrorContextOverflow,
			Message:      message,
			ResponseBody: string(body),
		}
	}
	return &ParsedStreamError{
		Type:         StreamErrorAPI,
		Message:      message,
		ResponseBody: string(body),
	}
}

// ClassifyStreamError parses a stream error event and returns the appropriate
// typed error (*ContextOverflowError or *APIError), or nil if the data is not
// a recognized error event.
func ClassifyStreamError(body []byte) error {
	parsed := ParseStreamError(body)
	if parsed == nil {
		return nil
	}
	if parsed.Type == StreamErrorContextOverflow {
		return &ContextOverflowError{Message: parsed.Message, ResponseBody: parsed.ResponseBody}
	}
	return &APIError{Message: parsed.Message, IsRetryable: parsed.IsRetryable, ResponseBody: parsed.ResponseBody}
}

// ParseHTTPError classifies an HTTP error response.
func ParseHTTPError(providerID string, statusCode int, body []byte) error {
	return ParseHTTPErrorWithHeaders(providerID, statusCode, body, nil)
}

// ParseHTTPErrorWithHeaders parses an HTTP error response, preserving retry-related headers.
func ParseHTTPErrorWithHeaders(providerID string, statusCode int, body []byte, headers http.Header) error {
	message := extractErrorMessage(statusCode, body)

	if IsOverflow(message) {
		return &ContextOverflowError{
			Message:      message,
			ResponseBody: string(body),
		}
	}

	isRetryable := statusCode == http.StatusTooManyRequests ||
		statusCode == http.StatusServiceUnavailable ||
		statusCode >= 500

	// OpenAI sometimes returns 404 for models that are actually available.
	if providerID == "openai" && statusCode == http.StatusNotFound {
		isRetryable = true
	}

	return &APIError{
		Message:         message,
		StatusCode:      statusCode,
		IsRetryable:     isRetryable,
		ResponseBody:    string(body),
		ResponseHeaders: httpc.RetryHeaders(headers), // for backoff logic
	}
}

// extractErrorMessage returns a human-readable error from the response body.
// The raw body is truncated to 200 chars to limit information disclosure.
// Handles both Chat Completions format ({error: {message}}) and
// Responses API format ({message, code, type}).
func extractErrorMessage(statusCode int, body []byte) string {
	if len(body) == 0 {
		return fmt.Sprintf("%d (no body)", statusCode)
	}

	var obj map[string]any
	if err := json.Unmarshal(body, &obj); err == nil {
		// Try error.message (Chat Completions format: Anthropic, OpenAI)
		if errObj, ok := obj["error"].(map[string]any); ok {
			if msg, ok := errObj["message"].(string); ok && msg != "" {
				return msg
			}
		}
		// Try top-level message (Responses API error format)
		if msg, ok := obj["message"].(string); ok && msg != "" {
			return msg
		}
		// Try error as string
		if msg, ok := obj["error"].(string); ok && msg != "" {
			return msg
		}
	}

	// Fallback: include truncated body for debugging.
	// body is non-empty here (len(body)==0 returned early above).
	statusText := http.StatusText(statusCode)
	bodyStr := string(body)
	if runes := []rune(bodyStr); len(runes) > 200 {
		bodyStr = string(runes[:200]) + "..."
	}
	return fmt.Sprintf("%d %s: %s", statusCode, statusText, bodyStr)
}
