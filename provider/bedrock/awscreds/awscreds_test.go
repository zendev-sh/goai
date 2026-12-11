package awscreds

import (
	"context"
	"errors"
	"io"
	"net/http"
	"strings"
	"testing"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/zendev-sh/goai/provider"
	"github.com/zendev-sh/goai/provider/bedrock"
)

func TestNew_MapsCredentials(t *testing.T) {
	p := New(aws.CredentialsProviderFunc(func(context.Context) (aws.Credentials, error) {
		return aws.Credentials{AccessKeyID: "akid", SecretAccessKey: "secret", SessionToken: "token", Source: "test"}, nil
	}))
	got, err := p.Retrieve(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	want := bedrock.Credentials{AccessKeyID: "akid", SecretAccessKey: "secret", SessionToken: "token"}
	if got != want {
		t.Errorf("Retrieve() = %+v, want %+v", got, want)
	}
}

func TestNew_PropagatesError(t *testing.T) {
	errBoom := errors.New("boom")
	p := New(aws.CredentialsProviderFunc(func(context.Context) (aws.Credentials, error) {
		return aws.Credentials{}, errBoom
	}))
	if _, err := p.Retrieve(t.Context()); !errors.Is(err, errBoom) {
		t.Errorf("err = %v, want boom", err)
	}
}

func TestNew_WrapsUncachedProvider(t *testing.T) {
	p := New(aws.CredentialsProviderFunc(func(context.Context) (aws.Credentials, error) {
		return aws.Credentials{}, nil
	})).(*credentialsProvider)
	if _, ok := p.p.(*aws.CredentialsCache); !ok {
		t.Errorf("provider not wrapped in *aws.CredentialsCache, got %T", p.p)
	}
}

func TestNew_DoesNotDoubleWrapCache(t *testing.T) {
	cache := aws.NewCredentialsCache(aws.CredentialsProviderFunc(func(context.Context) (aws.Credentials, error) {
		return aws.Credentials{AccessKeyID: "a", SecretAccessKey: "s"}, nil
	}))
	got := New(cache)
	p, ok := got.(*credentialsProvider)
	if !ok {
		t.Fatalf("New returned %T", got)
	}
	if p.p != aws.CredentialsProvider(cache) {
		t.Error("existing *aws.CredentialsCache was wrapped again")
	}
}

func TestNew_Nil(t *testing.T) {
	if _, err := New(nil).Retrieve(t.Context()); err == nil {
		t.Error("expected error for nil provider")
	}
}

type captureTransport struct{ req *http.Request }

func (c *captureTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	c.req = req
	body := `{"output":{"message":{"role":"assistant","content":[{"text":"ok"}]}},"stopReason":"end_turn","usage":{"inputTokens":1,"outputTokens":1,"totalTokens":2}}`
	return &http.Response{StatusCode: http.StatusOK, Header: make(http.Header), Body: io.NopCloser(strings.NewReader(body))}, nil
}

func TestNew_SignsBedrockRequests(t *testing.T) {
	for _, k := range []string{"AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_BEARER_TOKEN_BEDROCK", "AWS_BEDROCK_BASE_URL"} {
		t.Setenv(k, "")
	}
	transport := &captureTransport{}
	model := bedrock.Chat("anthropic.claude-sonnet-4-20250514-v1:0",
		bedrock.WithRegion("us-east-1"),
		bedrock.WithCredentialsProvider(New(aws.CredentialsProviderFunc(func(context.Context) (aws.Credentials, error) {
			return aws.Credentials{AccessKeyID: "sdk-akid", SecretAccessKey: "sdk-secret", SessionToken: "sdk-token"}, nil
		}))),
		bedrock.WithHTTPClient(&http.Client{Transport: transport}),
	)
	_, err := model.DoGenerate(t.Context(), provider.GenerateParams{
		Messages: []provider.Message{{Role: provider.RoleUser, Content: []provider.Part{{Type: provider.PartText, Text: "hi"}}}},
	})
	if err != nil {
		t.Fatal(err)
	}
	if auth := transport.req.Header.Get("Authorization"); !strings.Contains(auth, "Credential=sdk-akid/") {
		t.Errorf("Authorization = %q, want Credential=sdk-akid/...", auth)
	}
	if got := transport.req.Header.Get("x-amz-security-token"); got != "sdk-token" {
		t.Errorf("x-amz-security-token = %q, want sdk-token", got)
	}
}
