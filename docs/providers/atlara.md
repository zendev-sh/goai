---
title: Atlara Provider
description: "Use open models (DeepSeek, GLM, Qwen) and Claude, GPT and Gemini through the Atlara local-first, OpenAI-compatible API in Go with GoAI, with chat, streaming and tool calling."
---

# Atlara

[Atlara](https://atlara.ai/) is a local-first, OpenAI-compatible AI API. The Atlara desktop app runs open models on your own computer, and the same API at `https://api.atlara.ai/v1` serves them in the cloud. One API key gives access to open models (DeepSeek, GLM, Qwen) and Claude, GPT and Gemini.

## Setup

```bash
go get github.com/zendev-sh/goai@latest
```

```go
import "github.com/zendev-sh/goai/provider/atlara"
```

Set the `ATLARA_API_KEY` environment variable, or pass `WithAPIKey()` directly. API docs: [cloud.atlara.ai/docs](https://cloud.atlara.ai/docs). Keys: [cloud.atlara.ai](https://cloud.atlara.ai).

## Models

Model IDs are case-sensitive, for example:

- `DeepSeek-V4.1-Flash`
- `GLM-5.3`
- `qwen/qwen3.8-27b`
- `claude-haiku-5.5`

`GET https://api.atlara.ai/v1/models` lists the models your key can use (it needs the key). The model list with descriptions is at [atlara.ai/models](https://atlara.ai/models).

## Tested Models

**Unit tested** (mock HTTP server): `DeepSeek-V4.1-Flash`, `GLM-5.3`

## Usage

```go
model := atlara.Chat("DeepSeek-V4.1-Flash")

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
| `WithBaseURL(url)` | `string` | Override the default `https://api.atlara.ai/v1` endpoint |
| `WithHeaders(h)` | `map[string]string` | Set additional HTTP headers |
| `WithHTTPClient(c)` | `*http.Client` | Set a custom `*http.Client` |

## Notes

- Declares text-only chat capability with tool calling.
- Reasoning from earlier assistant turns is sent back as `reasoning_content`, and streaming requests set `stream_options.include_usage` so the final chunk carries token usage.
- The package provides `Chat` only. The API also lists image, transcription and embedding models, which this provider does not wrap.
- Environment variable `ATLARA_BASE_URL` can override the default endpoint.
