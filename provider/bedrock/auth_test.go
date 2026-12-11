package bedrock

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/zendev-sh/goai"
	"github.com/zendev-sh/goai/provider"
)

func clearAWSCredentialEnv(t *testing.T) {
	t.Helper()
	for _, k := range []string{"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_BEARER_TOKEN_BEDROCK", "AWS_BEDROCK_BASE_URL"} {
		t.Setenv(k, "")
	}
}

// rotatingProvider returns a new set of credentials on every call.
type rotatingProvider struct{ calls atomic.Int32 }

func (p *rotatingProvider) Retrieve(context.Context) (Credentials, error) {
	n := p.calls.Add(1)
	return Credentials{
		AccessKeyID:     fmt.Sprintf("test-akid-%d", n),
		SecretAccessKey: fmt.Sprintf("test-secret-%d", n),
		SessionToken:    fmt.Sprintf("test-session-%d", n),
	}, nil
}

func staticProvider(c Credentials, err error) CredentialsProvider {
	return CredentialsProviderFunc(func(context.Context) (Credentials, error) { return c, err })
}

// parseSigV4AccessKey extracts the access key ID from a SigV4 Authorization header.
func parseSigV4AccessKey(t *testing.T, auth string) string {
	t.Helper()
	const prefix = "Credential="
	i := strings.Index(auth, prefix)
	if i < 0 {
		t.Fatalf("no %q in Authorization %q", prefix, auth)
	}
	cred := auth[i+len(prefix):]
	return cred[:strings.Index(cred, "/")]
}

func hiParams() provider.GenerateParams {
	return provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
	}
}

const (
	anthropicOKBody = `{"id":"m","model":"t","type":"message","content":[{"type":"text","text":"ok"}],"stop_reason":"end_turn","usage":{"input_tokens":1,"output_tokens":1}}`
	titanOKBody     = `{"embedding":[0.5],"inputTextTokenCount":1}`
)

// entryPoints covers every Bedrock request path that authenticates.
var entryPoints = []struct {
	name   string
	okBody string
	call   func(ctx context.Context, opts ...Option) error
}{
	{"Chat", converseResponse("ok", "end_turn", 1, 1), func(ctx context.Context, opts ...Option) error {
		_, err := Chat("anthropic.claude-sonnet-4-20250514-v1:0", opts...).DoGenerate(ctx, hiParams())
		return err
	}},
	{"ChatStream", "", func(ctx context.Context, opts ...Option) error {
		res, err := Chat("anthropic.claude-sonnet-4-20250514-v1:0", opts...).DoStream(ctx, hiParams())
		if err != nil {
			return err
		}
		for range res.Stream {
		}
		return nil
	}},
	{"AnthropicChat", anthropicOKBody, func(ctx context.Context, opts ...Option) error {
		_, err := AnthropicChat("test-model.v1:0", opts...).DoGenerate(ctx, hiParams())
		return err
	}},
	{"Embedding", titanOKBody, func(ctx context.Context, opts ...Option) error {
		_, err := Embedding("amazon.titan-embed-text-v2:0", opts...).DoEmbed(ctx, []string{"hi"}, provider.EmbedParams{})
		return err
	}},
}

// recordingServer records the last request and answers with body.
func recordingServer(t *testing.T, body string) (*httptest.Server, *atomic.Pointer[http.Request]) {
	t.Helper()
	var last atomic.Pointer[http.Request]
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		last.Store(r.Clone(context.Background()))
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, body)
	}))
	t.Cleanup(srv.Close)
	return srv, &last
}

func TestCredentialsProvider_SignsEveryEntryPoint(t *testing.T) {
	for _, ep := range entryPoints {
		t.Run(ep.name, func(t *testing.T) {
			clearAWSCredentialEnv(t)
			srv, last := recordingServer(t, ep.okBody)
			if err := ep.call(t.Context(), WithCredentialsProvider(&rotatingProvider{}), WithRegion("us-east-1"), WithBaseURL(srv.URL)); err != nil {
				t.Fatal(err)
			}
			req := last.Load()
			if got := parseSigV4AccessKey(t, req.Header.Get("Authorization")); got != "test-akid-1" {
				t.Errorf("signed with %q, want test-akid-1", got)
			}
			if got := req.Header.Get("x-amz-security-token"); got != "test-session-1" {
				t.Errorf("x-amz-security-token = %q, want test-session-1", got)
			}
		})
	}
}

func TestCredentialsProvider_Errors(t *testing.T) {
	errBoom := errors.New("boom")
	cases := []struct {
		name    string
		creds   CredentialsProvider
		wantIs  error
		wantMsg string
	}{
		{"provider error is wrapped", staticProvider(Credentials{}, errBoom), errBoom, "bedrock: retrieving credentials: boom"},
		{"missing secret", staticProvider(Credentials{AccessKeyID: "a"}, nil), nil, "empty access key ID or secret access key"},
		{"missing access key", staticProvider(Credentials{SecretAccessKey: "s"}, nil), nil, "empty access key ID or secret access key"},
	}
	for _, ep := range entryPoints {
		for _, tc := range cases {
			t.Run(ep.name+"/"+tc.name, func(t *testing.T) {
				clearAWSCredentialEnv(t)
				srv, last := recordingServer(t, ep.okBody)
				err := ep.call(t.Context(), WithCredentialsProvider(tc.creds), WithBaseURL(srv.URL))
				if err == nil {
					t.Fatal("expected error")
				}
				if tc.wantIs != nil && !errors.Is(err, tc.wantIs) {
					t.Errorf("errors.Is(%v, %v) = false", err, tc.wantIs)
				}
				if !strings.Contains(err.Error(), tc.wantMsg) {
					t.Errorf("error %q does not contain %q", err, tc.wantMsg)
				}
				if last.Load() != nil {
					t.Error("request was sent despite credential failure")
				}
			})
		}
	}
}

func TestCredentialsProvider_NoAuthConfigured(t *testing.T) {
	for _, ep := range entryPoints {
		t.Run(ep.name, func(t *testing.T) {
			clearAWSCredentialEnv(t)
			srv, last := recordingServer(t, ep.okBody)
			if err := ep.call(t.Context(), WithBaseURL(srv.URL)); !errors.Is(err, errMissingCredentials) {
				t.Errorf("err = %v, want errMissingCredentials", err)
			}
			if last.Load() != nil {
				t.Error("request was sent without credentials")
			}
		})
	}
}

// A permanent credential failure must not be retried as a network error.
func TestCredentialsProvider_FailureIsNotRetried(t *testing.T) {
	models := map[string]func(...Option) provider.LanguageModel{
		"Chat":          func(o ...Option) provider.LanguageModel { return Chat("anthropic.claude-sonnet-4-20250514-v1:0", o...) },
		"AnthropicChat": func(o ...Option) provider.LanguageModel { return AnthropicChat("test-model.v1:0", o...) },
	}
	for name, newModel := range models {
		t.Run(name, func(t *testing.T) {
			clearAWSCredentialEnv(t)
			var calls atomic.Int32
			model := newModel(
				WithCredentialsProvider(CredentialsProviderFunc(func(context.Context) (Credentials, error) {
					calls.Add(1)
					return Credentials{}, errors.New("AccessDenied")
				})),
				WithBaseURL("http://127.0.0.1:1"),
			)
			if _, err := goai.GenerateText(t.Context(), model, goai.WithPrompt("hi")); err == nil {
				t.Fatal("expected error")
			}
			if n := calls.Load(); n != 1 {
				t.Errorf("credentials provider called %d times, want 1 (no retries)", n)
			}
		})
	}
}

func TestCredentialsProvider_SignsEachRequestWithCurrentCredentials(t *testing.T) {
	clearAWSCredentialEnv(t)
	transport := &sigV4CapturingTransport{}
	model := Chat("anthropic.claude-sonnet-4-20250514-v1:0",
		WithCredentialsProvider(&rotatingProvider{}),
		WithRegion("us-west-2"),
		WithHTTPClient(&http.Client{Transport: transport}),
	)
	for i := 1; i <= 2; i++ {
		if _, err := model.DoGenerate(t.Context(), hiParams()); err != nil {
			t.Fatalf("request %d: %v", i, err)
		}
		auth := transport.req.Header.Get("Authorization")
		if got, want := parseSigV4AccessKey(t, auth), fmt.Sprintf("test-akid-%d", i); got != want {
			t.Errorf("request %d signed with %q, want %q", i, got, want)
		}
		if got, want := recomputeSigV4Signature(t, transport.req, fmt.Sprintf("test-secret-%d", i)), parseSigV4Signature(t, auth); got != want {
			t.Errorf("request %d signature does not verify with the provider's secret", i)
		}
	}
}

func TestCredentialsProvider_Precedence(t *testing.T) {
	cases := []struct {
		name          string
		opts          []Option
		wantAuth      string // exact Authorization header, for bearer
		wantAccessKey string // SigV4 access key ID
	}{
		{
			name: "provider overrides static keys",
			opts: []Option{
				WithAccessKey("static-akid"), WithSecretKey("static-secret"),
				WithCredentialsProvider(staticProvider(Credentials{AccessKeyID: "provider-akid", SecretAccessKey: "s"}, nil)),
			},
			wantAccessKey: "provider-akid",
		},
		{
			name: "bearer token overrides provider",
			opts: []Option{
				WithBearerToken("bearer-token"),
				WithCredentialsProvider(staticProvider(Credentials{}, errors.New("must not be called"))),
			},
			wantAuth: "Bearer bearer-token",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			clearAWSCredentialEnv(t)
			transport := &sigV4CapturingTransport{}
			model := Chat("anthropic.claude-sonnet-4-20250514-v1:0", append(tc.opts, WithHTTPClient(&http.Client{Transport: transport}))...)
			if _, err := model.DoGenerate(t.Context(), hiParams()); err != nil {
				t.Fatal(err)
			}
			auth := transport.req.Header.Get("Authorization")
			if tc.wantAuth != "" && auth != tc.wantAuth {
				t.Errorf("Authorization = %q, want %q", auth, tc.wantAuth)
			}
			if tc.wantAccessKey != "" {
				if got := parseSigV4AccessKey(t, auth); got != tc.wantAccessKey {
					t.Errorf("signed with %q, want %q", got, tc.wantAccessKey)
				}
				if got := transport.req.Header.Get("x-amz-security-token"); got != "" {
					t.Errorf("x-amz-security-token = %q, want none", got)
				}
			}
		})
	}
}

func TestCredentialsProvider_ReceivesRequestContext(t *testing.T) {
	clearAWSCredentialEnv(t)
	type ctxKey struct{}
	var got any
	model := Chat("anthropic.claude-sonnet-4-20250514-v1:0",
		WithCredentialsProvider(CredentialsProviderFunc(func(ctx context.Context) (Credentials, error) {
			got = ctx.Value(ctxKey{})
			return Credentials{AccessKeyID: "a", SecretAccessKey: "s"}, nil
		})),
		WithHTTPClient(&http.Client{Transport: &sigV4CapturingTransport{}}),
	)
	ctx := context.WithValue(t.Context(), ctxKey{}, "request-scoped")
	if _, err := model.DoGenerate(ctx, hiParams()); err != nil {
		t.Fatal(err)
	}
	if got != "request-scoped" {
		t.Errorf("provider saw context value %v, want request-scoped", got)
	}
}
