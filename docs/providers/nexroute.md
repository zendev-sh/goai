---
title: NexRoute Provider
description: "Use the NexRoute OpenAI-compatible API in Go with GoAI: chat, streaming and tool calling with bare model IDs such as glm-4.7-flash and gpt-oss-120b."
---

# NexRoute

[NexRoute](https://nexroute.run/) is a commercial OpenAI-compatible API gateway. Chat requests go to `https://nexroute.run/v1`. Billing is pay-as-you-go from a prepaid balance, topped up in USDT from $2, with no KYC; linking a Telegram account adds a one-time $0.30 trial credit. The catalog also has embedding, image generation and audio transcription models, which this provider does not wrap.

## Setup

```bash
go get github.com/zendev-sh/goai@latest
```

```go
import "github.com/zendev-sh/goai/provider/nexroute"
```

Create an API key in the NexRoute dashboard after sign-up (keys have the form `sk-live-...`), then set the `NEXROUTE_API_KEY` environment variable, or pass `WithAPIKey()` directly.

## Models

Model IDs are bare names, as listed by `GET https://nexroute.run/v1/models` (public, no key needed):

- `glm-4.7-flash`: multilingual chat, 131K context, multi-turn tool calling
- `gpt-oss-120b`: 120B open-weight reasoning model
- `gpt-oss-20b`: 20B open-weight reasoning model
- `qwen2.5-coder-32b-instruct`: code generation, review and debugging
- `llama-3.3-70b-instruct-fp8-fast`: 70B instruction model
- `llama-4-scout-17b-16e-instruct`: 17B MoE instruction model with function calling

`glm-4.7-flash` is used in the examples and tests as the default: it is a general chat model with a 131K context and multi-turn tool calling.

## Tested Models

**Unit tested** (mock HTTP server): `glm-4.7-flash`, `gpt-oss-120b`, `gpt-oss-20b`, `qwen2.5-coder-32b-instruct`

## Usage

```go
model := nexroute.Chat("glm-4.7-flash")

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
| `WithBaseURL(url)` | `string` | Override the default `https://nexroute.run/v1` endpoint |
| `WithHeaders(h)` | `map[string]string` | Set additional HTTP headers |
| `WithHTTPClient(c)` | `*http.Client` | Set a custom `*http.Client` |

## Notes

- Declares text-only chat capability with tool calling.
- Streaming requests set `stream_options.include_usage` so the final chunk carries token usage. While a stream waits for its first text, the server sends SSE comments (`: ping`); the shared stream parser skips them.
- Reasoning from earlier assistant turns is sent back as `reasoning_content`.
- The package provides `Chat` only. The catalog also lists embedding, image and audio models, which this provider does not wrap.
- Environment variable `NEXROUTE_BASE_URL` can override the default endpoint.
