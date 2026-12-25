// Package trustedrouter provides a TrustedRouter language model implementation for GoAI.
//
// TrustedRouter serves an OpenAI-compatible Chat Completions API at
// https://api.trustedrouter.com/v1 with models from OpenAI, Anthropic, Google,
// DeepSeek, Qwen, GLM, Kimi and others behind one key. See
// https://trustedrouter.com/docs?utm_source=goai.
package trustedrouter

import (
	"net/http"
	"os"

	"github.com/zendev-sh/goai/internal/openaicompat"
	"github.com/zendev-sh/goai/provider"
)

const defaultBaseURL = "https://api.trustedrouter.com/v1"

// Option configures the TrustedRouter provider.
type Option func(*options)

type options struct {
	tokenSource provider.TokenSource
	baseURL     string
	headers     map[string]string
	httpClient  *http.Client
}

// WithAPIKey sets a static API key for authentication.
func WithAPIKey(key string) Option {
	return func(o *options) { o.tokenSource = provider.StaticToken(key) }
}

// WithTokenSource sets a dynamic token source for authentication.
func WithTokenSource(ts provider.TokenSource) Option {
	return func(o *options) { o.tokenSource = ts }
}

// WithBaseURL overrides the default API base URL.
func WithBaseURL(url string) Option {
	return func(o *options) { o.baseURL = url }
}

// WithHeaders sets additional HTTP headers sent with every request.
func WithHeaders(h map[string]string) Option {
	return func(o *options) { o.headers = h }
}

// WithHTTPClient sets a custom HTTP client for all requests.
func WithHTTPClient(c *http.Client) Option {
	return func(o *options) { o.httpClient = c }
}

// Chat creates a TrustedRouter language model for the given model ID.
//
// Model IDs carry a vendor prefix, such as "deepseek/deepseek-v4-flash",
// "openai/gpt-5.4-mini" or "anthropic/claude-sonnet-5.5". Any chat model ID
// from https://api.trustedrouter.com/v1/models can be used. The API key is
// read from TRUSTEDROUTER_API_KEY unless WithAPIKey or WithTokenSource is set,
// and TRUSTEDROUTER_BASE_URL overrides the default endpoint unless WithBaseURL
// is set.
func Chat(modelID string, opts ...Option) provider.LanguageModel {
	o := options{baseURL: defaultBaseURL}
	for _, opt := range opts {
		opt(&o)
	}
	if o.tokenSource == nil {
		if key := os.Getenv("TRUSTEDROUTER_API_KEY"); key != "" {
			o.tokenSource = provider.StaticToken(key)
		}
	}
	if o.baseURL == defaultBaseURL {
		if base := os.Getenv("TRUSTEDROUTER_BASE_URL"); base != "" {
			o.baseURL = base
		}
	}
	return openaicompat.NewChatModel(openaicompat.ChatModelConfig{
		ProviderID:        "trustedrouter",
		ModelID:           modelID,
		BaseURL:           o.baseURL,
		TokenSource:       o.tokenSource,
		TokenRequired:     true,
		Headers:           openaicompat.MergeHeaders(o.headers, trustedRouterFixedHeaders),
		HTTPClient:        o.httpClient,
		Capabilities:      chatCaps,
		WarnPromptCaching: true,
		RequestConfig: openaicompat.RequestConfig{
			IncludeStreamOptions:    true,
			IncludeReasoningContent: true,
		},
	})
}

// trustedRouterFixedHeaders name GoAI to TrustedRouter, merged with user headers
// via openaicompat.MergeHeaders (user headers win).
var trustedRouterFixedHeaders = map[string]string{
	"HTTP-Referer": "https://github.com/zendev-sh/goai",
	"X-Title":      "goai",
}

var chatCaps = provider.ModelCapabilities{
	Temperature:      true,
	ToolCall:         true,
	InputModalities:  provider.ModalitySet{Text: true},
	OutputModalities: provider.ModalitySet{Text: true},
}
