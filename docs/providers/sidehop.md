---
title: Sidehop Provider
description: "Use open and uncensored models such as GLM, DeepSeek, Kimi, Qwen and gpt-oss through the Sidehop OpenAI-compatible API in Go with GoAI, with chat, streaming and tool calling."
---

# Sidehop

[Sidehop](https://sidehop.com/) provides an OpenAI-compatible Chat Completions API at `https://api.sidehop.com/v1`. One API key gives access to open and uncensored models such as GLM, DeepSeek, Kimi, Qwen, gpt-oss and Gemma. Prices per model: [sidehop.com/models](https://sidehop.com/models/).

## Setup

```bash
go get github.com/zendev-sh/goai@latest
```

```go
import "github.com/zendev-sh/goai/provider/sidehop"
```

Set the `SIDEHOP_API_KEY` environment variable, or pass `WithAPIKey()` directly. API docs: [sidehop.com/docs](https://sidehop.com/docs/). Keys: [sidehop.com/dashboard/settings/keys](https://sidehop.com/dashboard/settings/keys/).

## Models

Model IDs are bare names:

- `glm-5.3`
- `deepseek-v4.1-flash-1214`
- `kimi-k3.1-pro`
- `qwen4-35b-a3b`
- `gpt-oss-20b`
- `deepseek-v4.1-flash-1214-uncensored`
- `kimi-k3.1-pro-abliterated`
- `venice-uncensored-1.2`

`GET https://api.sidehop.com/v1/models` lists the full catalog.

## Tested Models

**Unit tested** (mock HTTP server): `glm-5.3`, `gpt-oss-20b`

## Usage

```go
model := sidehop.Chat("glm-5.3")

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
| `WithBaseURL(url)` | `string` | Override the default `https://api.sidehop.com/v1` endpoint |
| `WithHeaders(h)` | `map[string]string` | Set additional HTTP headers |
| `WithHTTPClient(c)` | `*http.Client` | Set a custom `*http.Client` |

## Notes

- Declares text-only chat capability with tool calling. A few models, such as `venice-uncensored-1.2`, have no tool calling; `capabilities.tool_calls` in `/v1/models` shows it per model.
- Streaming requests set `stream_options.include_usage` so the final chunk carries token usage.
- The package provides `Chat` only.
- Environment variable `SIDEHOP_BASE_URL` can override the default endpoint.
