---
title: Supported Providers
description: "GoAI SDK supports 25+ LLM providers: OpenAI, Anthropic, Google Gemini, AWS Bedrock, Azure OpenAI, MiniMax, Groq, Mistral, Cohere, DeepSeek, Ollama, vLLM and more."
---

# Providers

GoAI SDK supports 25+ LLM providers with a single unified API. Most hosted providers auto-resolve credentials from environment variables; local/custom providers (for example `ollama`, `vllm`, `compat`) typically use explicit options.

The core functions — `GenerateText`, `StreamText`, `GenerateObject[T]`, `StreamObject[T]`, `Embed`, `EmbedMany`, `GenerateImage`, and `GenerateVideo` — share one API, but provider capabilities vary.

## Tier 1

Dedicated implementations with extended API support.

| Provider                  | Chat                       | Embed                                | Image            | Provider Tools | Auth Env Var                                                                          |
| ------------------------- | -------------------------- | ------------------------------------ | ---------------- | -------------- | ------------------------------------------------------------------------------------- |
| [OpenAI](openai.md)       | ✅ `gpt-4o`, `o3`          | ✅ `text-embedding-3-*`              | ✅ `gpt-image-1` | 4 tools        | `OPENAI_API_KEY`                                                                      |
| [Anthropic](anthropic.md) | ✅ Anthropic models       | -                                    | -                | 14 tools       | `ANTHROPIC_API_KEY`                                                                   |
| [Google](google.md)       | ✅ `gemini-*`              | ✅ `text-embedding-004`              | ✅ `imagen-*`    | 5 tools        | `GOOGLE_GENERATIVE_AI_API_KEY` or `GEMINI_API_KEY`                                    |
| [Bedrock](bedrock.md)     | ✅ `anthropic.*`, `meta.*` | ✅ `titan-embed-*`, `cohere.embed-*` | —                | —              | `AWS_ACCESS_KEY_ID`                                                                   |
| [Azure](azure.md)         | ✅ `gpt-4o`, `claude-*`    | —                                    | ✅               | —              | `AZURE_OPENAI_API_KEY`                                                                |
| [Vertex AI](vertex.md)    | ✅ `gemini-*`, `claude-*`  | ✅                                   | ✅               | —              | ADC/OAuth; API-key fallback applies only outside native Gemini mode                    |

## Tier 2

| Provider                | Chat                                                            | Embed        | Image | Provider Tools | Auth Env Var       |
| ----------------------- | --------------------------------------------------------------- | ------------ | ----- | -------------- | ------------------ |
| [Cohere](cohere.md)     | ✅ `command-r-*`                                                | ✅ `embed-*` | —     | —              | `COHERE_API_KEY`   |
| [Mistral](mistral.md)   | ✅ `mistral-large`, `magistral-*`                               | —            | —     | —              | `MISTRAL_API_KEY`  |
| [xAI (Grok)](xai.md)    | ✅ `grok-*`                                                     | —            | —     | 2 tools        | `XAI_API_KEY`      |
| [Groq](groq.md)         | ✅ `llama-*`, `mixtral-*`                                       | —            | —     | 1 tool         | `GROQ_API_KEY`     |
| [DeepSeek](deepseek.md) | ✅ `deepseek-chat`, `deepseek-reasoner`                         | —            | —     | —              | `DEEPSEEK_API_KEY` |
| [MiniMax](minimax.md)   | ✅ `MiniMax-M2.7`, `MiniMax-M2.5`, `MiniMax-M2.1`, `MiniMax-M2` | —            | —     | —              | `MINIMAX_API_KEY`  |

## Tier 3

Most use the shared `internal/openaicompat` codec (some wrappers delegate via `provider/compat`).

| Provider                    | Endpoint            | Auth Env Var                                  |
| --------------------------- | ------------------- | --------------------------------------------- |
| [Fireworks](fireworks.md)   | `api.fireworks.ai`  | `FIREWORKS_API_KEY`                           |
| [Together](together.md)     | `api.together.ai`   | `TOGETHER_AI_API_KEY` (or `TOGETHER_API_KEY`) |
| [DeepInfra](deepinfra.md)   | `api.deepinfra.com` | `DEEPINFRA_API_KEY`                           |
| [OpenRouter](openrouter.md) | `openrouter.ai`     | `OPENROUTER_API_KEY`                          |
| [Requesty](requesty.md)     | `router.requesty.ai` | `REQUESTY_API_KEY`                           |
| [Perplexity](perplexity.md) | `api.perplexity.ai` | `PERPLEXITY_API_KEY`                          |
| [Cerebras](cerebras.md)     | `api.cerebras.ai`   | `CEREBRAS_API_KEY`                            |
| [RunPod](runpod.md)         | `api.runpod.ai`     | `RUNPOD_API_KEY`                              |
| [Cloudflare](cloudflare.md) | `api.cloudflare.com` | `CLOUDFLARE_API_TOKEN`, `CLOUDFLARE_ACCOUNT_ID` |
| [FPT Cloud](fptcloud.md)    | `mkp-api.fptcloud.com` / `.jp` | `FPT_API_KEY`, `FPT_REGION`           |
| [NVIDIA NIM](nvidia.md)     | `integrate.api.nvidia.com/v1` | `NVIDIA_API_KEY`, `NVIDIA_BASE_URL`  |
| [Heabsy](heabsy.md)         | `api.heabsy.com`    | `HEABSY_API_KEY`, `HEABSY_BASE_URL`           |
| [Opper](opper.md)           | `api.opper.ai`      | `OPPER_API_KEY`, `OPPER_BASE_URL`             |
| [Runcrate](runcrate.md)     | `api.runcrate.ai`   | `RUNCRATE_API_KEY`, `RUNCRATE_BASE_URL`       |
| [Cheaper Inference](cheaperinference.md) | `api.cheaperinference.com/v1` | `CHEAPER_INFERENCE_API_KEY`, `CHEAPER_INFERENCE_BASE_URL` |
| [CloudGPU](cloudgpu.md)     | `cloudgpu.app/v1`   | `CLOUDGPU_API_KEY`, `CLOUDGPU_BASE_URL`       |
| [cheapaimodel](cheapaimodel.md) | `api.cheapaimodel.ai/v1` | `CHEAPAIMODEL_API_KEY`, `CHEAPAIMODEL_BASE_URL` |
| [MartLLM](martllm.md)       | `api.martllm.com/v1` | `MARTLLM_API_KEY`, `MARTLLM_BASE_URL`        |
| [TrustedRouter](trustedrouter.md) | `api.trustedrouter.com/v1` | `TRUSTEDROUTER_API_KEY`, `TRUSTEDROUTER_BASE_URL` |

## Local / Custom

| Provider                        | Default Endpoint     | Auth          | Features                       |
| ------------------------------- | -------------------- | ------------- | ------------------------------ |
| [Ollama](ollama.md)             | `localhost:11434` | None required | Embedding support              |
| llama.cpp (`provider/llamacpp`) | `localhost:8080`    | Optional    | Chat and embedding support     |
| [vLLM](vllm.md)                 | `localhost:8000/v1`  | Optional      | Embedding support              |
| [Generic Compatible](compat.md) | (required)           | Configurable  | Any OpenAI-compatible endpoint |

## Common Options

Most providers support these options (Bedrock uses AWS credential options; Azure uses `WithEndpoint`; Ollama requires no auth):

```go
openai.WithAPIKey(key)        // Static API key
openai.WithTokenSource(ts)    // Dynamic auth (OAuth, service accounts)
openai.WithBaseURL(url)       // Override endpoint
openai.WithHeaders(h)         // Custom HTTP headers
openai.WithHTTPClient(c)      // Custom HTTP transport
```

Each provider package exports its own `With*` functions with broadly similar signatures (with provider-specific exceptions where needed).
