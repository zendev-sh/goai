---
title: Atlas Cloud Provider
description: "Use DeepSeek, Kimi, GLM and Qwen models through the Atlas Cloud OpenAI-compatible API in Go with GoAI, with chat, streaming and tool calling."
---

# Atlas Cloud

[Atlas Cloud](https://www.atlascloud.ai/?utm_source=github&utm_medium=link&utm_campaign=goai) provides an OpenAI-compatible Chat Completions API at `https://api.atlascloud.ai/v1`. One API key gives access to models from DeepSeek, Moonshot (Kimi), Zhipu (GLM), Qwen and others.

## Setup

```bash
go get github.com/zendev-sh/goai@latest
```

```go
import "github.com/zendev-sh/goai/provider/atlascloud"
```

Set the `ATLASCLOUD_API_KEY` environment variable, or pass `WithAPIKey()` directly. API docs: [atlascloud.ai/docs](https://www.atlascloud.ai/docs?utm_source=github&utm_medium=link&utm_campaign=goai). Keys: [console.atlascloud.ai/api-keys](https://console.atlascloud.ai/api-keys?utm_source=github&utm_medium=link&utm_campaign=goai).

## Models

Model IDs carry a vendor prefix:

- `deepseek-ai/deepseek-v4-flash`
- `deepseek-ai/deepseek-v4-pro`
- `moonshotai/kimi-k2.6`
- `zai-org/glm-5.1`

`GET https://api.atlascloud.ai/v1/models` lists the current catalog and requires an API key. Model IDs change over time, so check the catalog.

## Tested Models

**Unit tested** (mock HTTP server): `deepseek-ai/deepseek-v4-flash`, `zai-org/glm-5.1`

## Usage

```go
model := atlascloud.Chat("deepseek-ai/deepseek-v4-flash")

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
| `WithBaseURL(url)` | `string` | Override the default `https://api.atlascloud.ai/v1` endpoint |
| `WithHeaders(h)` | `map[string]string` | Set additional HTTP headers |
| `WithHTTPClient(c)` | `*http.Client` | Set a custom `*http.Client` |

## Notes

- Declares text-only chat capability with tool calling.
- Reasoning from earlier assistant turns is sent back as `reasoning_content`, and streaming requests set `stream_options.include_usage` so the final chunk carries token usage.
- The package provides `Chat` only. The gateway has no `/v1/embeddings` endpoint, and its image, video and audio models are not wrapped by this provider.
- Environment variable `ATLASCLOUD_BASE_URL` can override the default endpoint.
