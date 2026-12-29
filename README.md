# uni-llm-client

A universal async Rust client for LLM APIs: **OpenAI, Anthropic,
Gemini, Ollama and DeepSeek** behind a single interface. Write your code
once — switch providers by swapping the client.

> Status: 🚧 under development (see [AGENTS.md](AGENTS.md) — the technical spec).

## Features

- **Generate / Chat** — simple generation and multi-message conversations
- **Streaming** — unified `UniEvent` stream (text, reasoning,
  tool calls, usage) regardless of the provider
- **Tool/function calling** — unified tool description and tool-call format
- **Vision** — images in input messages
- **Structured output** — JSON Schema where the provider supports it
- **Embeddings** and **model listing** — shared traits for equivalent endpoints
- **Reasoning models** — unified thinking/reasoning field
  (deepseek-reasoner, o-series, Claude thinking, Gemini thinking)
- **Escape hatch** — passthrough parameters and raw provider response access

## Providers

| Provider | Chat | Stream | Tools | Vision | Embeddings | Models |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| OpenAI | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Anthropic | ✅ | ✅ | ✅ | ✅ | — | ✅ |
| Gemini | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| Ollama | ✅ | ✅ | ✅ | ✅ | ✅ | ✅ |
| DeepSeek | ✅ | ✅ | ✅ | — | — | ✅ |

All adapters are native (Ollama via `/api/chat`, DeepSeek via its
OpenAI-compatible API, etc.).

## Example

```rust
use uni_llm_client::{Chat, ChatRequest, Message, OllamaBuilder};

# async fn run() -> Result<(), uni_llm_client::UniError> {
// OpenAI — one builder per provider, the model lives in the type system
let openai = uni_llm_client::OpenAiBuilder::new("sk-...")
    .model("gpt-4o");

// Native Ollama — no API key required; the default model can be omitted,
// then every call takes the model explicitly: `.chat("llama3.2", request)`
let ollama = OllamaBuilder::new().model("qwen3");

let answer = ollama
    .chat(ChatRequest::new(vec![Message::user("Hello!")]))
    .await?;
# Ok(()) }
```

Streaming yields a single `UniEvent` stream regardless of the provider:

```rust
use futures_util::StreamExt;
use uni_llm_client::{Chat, ChatRequest, Message, OpenAiBuilder};

# async fn run() -> Result<(), uni_llm_client::UniError> {
let mut stream = OpenAiBuilder::new("sk-...")
    .model("gpt-4o")
    .chat_stream(ChatRequest::new(vec![Message::user("Hello!")]));
while let Some(event) = stream.next().await {
    println!("{event:?}"); // TextDelta, ThinkingDelta, ToolCallDelta, Usage, Done
}
# Ok(()) }
```

A provider plugs in by implementing the operation traits (`Chat`,
`Generate`, `Embeddings`, `Models`) — a provider implements only the
operations its API supports.

## Architecture

- `UniClient<P, M>` — generic over the provider marker and the default-model
  marker (`WithModel`/`NoModel`), no enum dispatch, no `async-trait`
- One trait per request type; shared traits for equivalent endpoints
  (`/api/tags` for Ollama and `/models` for OpenAI — one trait)
- Errors — a single `UniError` (thiserror); retry with exponential
  backoff — optional, off by default
- Explicit configuration only, via the builder; a key is not mandatory
  (local Ollama)

## Feature flags

```toml
[dependencies]
uni-llm-client = { version = "0.1", default-features = false, features = ["ollama"] }
```

Available features: `openai`, `anthropic`, `gemini`, `ollama`, `deepseek`
(all — by default), plus `live-tests` for tests against real APIs.

## Build and test

```sh
cargo build --release
cargo test                    # mock servers (wiremock)
cargo test --features live-tests   # live APIs, keys from env
```

MSRV: **1.90**, edition 2024.

## License

MIT — Copyright (c) 2026 Dmitry Belyaev
