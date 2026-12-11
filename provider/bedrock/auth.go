package bedrock

import (
	"context"
	"errors"
	"fmt"
	"net/http"

	"github.com/zendev-sh/goai"
)

// Credentials are the AWS credentials used to sign a Bedrock request with SigV4.
type Credentials struct {
	AccessKeyID     string
	SecretAccessKey string
	// SessionToken is set for temporary credentials (STS, IAM roles, SSO).
	SessionToken string
}

// CredentialsProvider supplies AWS credentials for each request.
//
// Retrieve is called once per signed request, so implementations should cache
// credentials and refresh them before they expire. It must be safe for
// concurrent use.
//
// To use the AWS SDK for Go v2 credential chain (EKS Pod Identity, IRSA, ECS
// task roles, EC2 instance profiles, SSO, shared config), see the
// github.com/zendev-sh/goai/provider/bedrock/awscreds module.
type CredentialsProvider interface {
	Retrieve(ctx context.Context) (Credentials, error)
}

// CredentialsProviderFunc adapts a function to a CredentialsProvider.
type CredentialsProviderFunc func(ctx context.Context) (Credentials, error)

// Retrieve calls f(ctx).
func (f CredentialsProviderFunc) Retrieve(ctx context.Context) (Credentials, error) {
	return f(ctx)
}

// WithCredentialsProvider sets a dynamic source of AWS credentials, used for
// SigV4 signing instead of WithAccessKey, WithSecretKey, WithSessionToken and
// the AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY and AWS_SESSION_TOKEN
// environment variables. A bearer token (WithBearerToken or
// AWS_BEARER_TOKEN_BEDROCK) still takes precedence, because it bypasses SigV4.
// Matches Vercel AI SDK's createAmazonBedrock credentialProvider setting.
func WithCredentialsProvider(p CredentialsProvider) Option {
	return func(o *options) {
		o.credentialsProvider = p
	}
}

var errMissingCredentials = errors.New("bedrock: AWS_BEARER_TOKEN_BEDROCK, AWS_ACCESS_KEY_ID + AWS_SECRET_ACCESS_KEY, or WithCredentialsProvider required")

// auth is the resolved authentication for a request. Precedence matches
// Vercel AI SDK: bearer token, then credentials provider, then static keys.
type auth struct {
	bearerToken string
	provider    CredentialsProvider
	static      Credentials
}

func (o *options) auth() auth {
	return auth{
		bearerToken: o.bearerToken,
		provider:    o.credentialsProvider,
		static:      Credentials{AccessKeyID: o.accessKey, SecretAccessKey: o.secretKey, SessionToken: o.sessionToken},
	}
}

// check reports whether any authentication method is configured.
func (a auth) check() error {
	if a.bearerToken != "" || a.provider != nil || (a.static.AccessKeyID != "" && a.static.SecretAccessKey != "") {
		return nil
	}
	return errMissingCredentials
}

// credentials returns the SigV4 credentials for the next request.
func (a auth) credentials(ctx context.Context) (Credentials, error) {
	if a.provider == nil {
		return a.static, nil
	}
	c, err := a.provider.Retrieve(ctx)
	if err != nil {
		return Credentials{}, fmt.Errorf("bedrock: retrieving credentials: %w", err)
	}
	if c.AccessKeyID == "" || c.SecretAccessKey == "" {
		return Credentials{}, errors.New("bedrock: credentials provider returned an empty access key ID or secret access key")
	}
	return c, nil
}

// authorize sets the bearer token on req, or signs it with SigV4.
func (a auth) authorize(ctx context.Context, req *http.Request, body []byte, region string) error {
	if a.bearerToken != "" {
		req.Header.Set("Authorization", "Bearer "+a.bearerToken)
		return nil
	}
	creds, err := a.credentials(ctx)
	if err != nil {
		return err
	}
	signAWSSigV4(req, body, creds, region, "bedrock")
	return nil
}

// permanentError marks an authentication failure inside a RoundTripper as
// non-retryable. http.Client wraps RoundTripper errors in *url.Error, which
// goai's retry logic otherwise treats as a transient network error.
type permanentError struct{ err error }

func (e permanentError) Error() string { return e.err.Error() }
func (e permanentError) Unwrap() error { return e.err }

// As exposes the error to goai's retry logic as a non-retryable APIError.
func (e permanentError) As(target any) bool {
	t, ok := target.(**goai.APIError)
	if ok {
		*t = &goai.APIError{Message: e.err.Error()}
	}
	return ok
}
