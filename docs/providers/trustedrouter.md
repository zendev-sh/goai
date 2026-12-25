---
title: TrustedRouter Provider
description: "Use OpenAI, Anthropic, Google, DeepSeek, Qwen, GLM and Kimi models through the TrustedRouter OpenAI-compatible API in Go with GoAI, with chat, streaming and tool calling."
---

# TrustedRouter

[TrustedRouter](https://trustedrouter.com/?utm_source=goai) provides an OpenAI-compatible Chat Completions API at `https://api.trustedrouter.com/v1`. One API key gives access to models from OpenAI, Anthropic, Google, DeepSeek, Qwen, GLM, Kimi and others, and the gateway runs in an attested enclave ([docs](https://trustedrouter.com/docs?utm_source=goai)).

## Setup

```bash
go get github.com/zendev-sh/goai@latest
```

```go
import "github.com/zendev-sh/goai/provider/trustedrouter"
```

Set the `TRUSTEDROUTER_API_KEY` environment variable, or pass `WithAPIKey()` directly. API docs: [trustedrouter.com/docs](https://trustedrouter.com/docs?utm_source=goai). Keys: [trustedrouter.com/console/api-keys](https://trustedrouter.com/console/api-keys?utm_source=goai).

## Models

Model IDs carry a vendor prefix. Any chat model in the catalog works, for example:

- `deepseek/deepseek-v4-flash`
- `openai/gpt-5.4-mini`
- `anthropic/claude-sonnet-5.5`
- `google/gemini-3.8-flash`
- `qwen/qwen3.8-max`
- `z-ai/glm-5.3-flash`
- `moonshotai/kimi-k3`

`GET https://api.trustedrouter.com/v1/models` lists the full catalog and needs no API key.

## Tested Models

**Unit tested** (mock HTTP server): `deepseek/deepseek-v4-flash`, `z-ai/glm-5.3-flash`

## Usage

```go
model := trustedrouter.Chat("deepseek/deepseek-v4-flash")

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
| `WithBaseURL(url)` | `string` | Override the default `https://api.trustedrouter.com/v1` endpoint |
| `WithHeaders(h)` | `map[string]string` | Set additional HTTP headers |
| `WithHTTPClient(c)` | `*http.Client` | Set a custom `*http.Client` |

## Notes

- Declares text-only chat capability with tool calling.
- Reasoning from earlier assistant turns is sent back as `reasoning_content`, and streaming requests set `stream_options.include_usage` so the final chunk carries token usage.
- Sends `HTTP-Referer` and `X-Title: goai` headers, which `WithHeaders` can override.
- The package provides `Chat` only. The catalog also lists embedding, image, video and speech models, which this provider does not wrap.
- Environment variable `TRUSTEDROUTER_BASE_URL` can override the default endpoint.
