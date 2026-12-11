// Package awscreds adapts AWS SDK for Go v2 credential providers for use with
// the goai Bedrock provider.
//
// It lives in its own module so the core goai module keeps no AWS SDK
// dependency. Use it to sign Bedrock requests with credentials from the AWS
// default credential chain: environment variables, shared config and SSO,
// EKS Pod Identity, IRSA (web identity), ECS task roles, and EC2 instance
// profiles. Credentials are cached and refreshed before they expire.
//
// Usage:
//
//	cfg, err := config.LoadDefaultConfig(ctx)
//	if err != nil {
//		return err
//	}
//	model := bedrock.Chat("anthropic.claude-sonnet-4-20250514-v1:0",
//		bedrock.WithRegion(cfg.Region),
//		bedrock.WithCredentialsProvider(awscreds.New(cfg.Credentials)),
//	)
package awscreds

import (
	"context"
	"errors"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/zendev-sh/goai/provider/bedrock"
)

var _ bedrock.CredentialsProvider = (*credentialsProvider)(nil)

// New returns a bedrock.CredentialsProvider backed by p.
//
// If p is not already an *aws.CredentialsCache it is wrapped in one, so the
// underlying provider is only called when credentials are missing or about to
// expire. config.LoadDefaultConfig already returns a cached provider.
func New(p aws.CredentialsProvider) bedrock.CredentialsProvider {
	if p == nil {
		return &credentialsProvider{}
	}
	if _, ok := p.(*aws.CredentialsCache); !ok {
		p = aws.NewCredentialsCache(p)
	}
	return &credentialsProvider{p: p}
}

type credentialsProvider struct {
	p aws.CredentialsProvider
}

func (c *credentialsProvider) Retrieve(ctx context.Context) (bedrock.Credentials, error) {
	if c.p == nil {
		return bedrock.Credentials{}, errors.New("awscreds: nil aws.CredentialsProvider")
	}
	creds, err := c.p.Retrieve(ctx)
	if err != nil {
		return bedrock.Credentials{}, err
	}
	return bedrock.Credentials{
		AccessKeyID:     creds.AccessKeyID,
		SecretAccessKey: creds.SecretAccessKey,
		SessionToken:    creds.SessionToken,
	}, nil
}
