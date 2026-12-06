---
title: Impact Relay Provider
description: "Use GPT, Claude, Gemini, Grok and open models through the Impact Relay OpenAI-compatible API in Go with GoAI, with chat, streaming and tool calling."
---

# Impact Relay

[Impact Relay](https://impact-relay.com/) provides an OpenAI-compatible Chat Completions API at `https://api.impact-relay.com/v1`. One API key and one prepaid balance give access to models from OpenAI, Anthropic, Google, xAI and others, billed per token. Live per-model prices: [impact-relay.com/models](https://impact-relay.com/models).

## Setup

```bash
go get github.com/zendev-sh/goai@latest
```

```go
import "github.com/zendev-sh/goai/provider/impactrelay"
```

Set the `IMPACT_RELAY_API_KEY` environment variable, or pass `WithAPIKey()` directly. API docs: [impact-relay.com/docs](https://impact-relay.com/docs). Keys: [impact-relay.com/api-keys](https://impact-relay.com/api-keys).

## Models

Model IDs are bare, with no vendor prefix:

- `gpt-6.1-sol`
- `claude-sonnet-5-5`
- `gemini-3.8-flash`
- `grok-4.7`
- `qwen3.8-27b-free`
- `gemma-4-26b-free`

IDs ending in `-free` are priced at zero. `GET https://api.impact-relay.com/v1/models` lists the full catalog with prices and needs no API key.

## Tested Models

**Unit tested** (mock HTTP server): `deepseek-v4.1-flash-free`, `gpt-6.1-sol`

## Usage

```go
model := impactrelay.Chat("gpt-6.1-sol")

result, err := goai.GenerateText(ctx, model, goai.WithPrompt("Hello"))
if err != nil {
    log.Fatal(err)
}
fmt.Println(result.Text)
```

## Options

| Option | Type | Description |
|--------|------|-------------|
| `WithAPIKey(key)` | `string` | Set a static API key |
| `WithTokenSource(ts)` | `provider.TokenSource` | Set a dynamic token source |
| `WithBaseURL(url)` | `string` | Override the default `https://api.impact-relay.com/v1` endpoint |
| `WithHeaders(h)` | `map[string]string` | Set additional HTTP headers |
| `WithHTTPClient(c)` | `*http.Client` | Set a custom `*http.Client` |

## Notes

- Declares text-only chat capability with tool calling.
- Reasoning from earlier assistant turns is sent back as `reasoning_content`, and streaming requests set `stream_options.include_usage` so the final chunk carries token usage.
- The package provides `Chat` only. The service also has image, video and embedding endpoints, which this provider does not wrap.
- Environment variable `IMPACT_RELAY_BASE_URL` can override the default endpoint.
