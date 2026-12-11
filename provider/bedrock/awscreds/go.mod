module github.com/zendev-sh/goai/provider/bedrock/awscreds

go 1.25.0

require (
	github.com/aws/aws-sdk-go-v2 v1.49.1
	github.com/zendev-sh/goai v0.0.0
)

require github.com/aws/smithy-go v1.29.0 // indirect

replace github.com/zendev-sh/goai => ../../..
