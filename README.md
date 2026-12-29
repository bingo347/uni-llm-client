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
use uni_llm_client::{Message, UniClient};

# async fn main() -> Result<(), uni_llm_client::UniError> {
// Native Ollama — no API key required
let ollama = UniClient::ollama()
    .base_url("http://localhost:11434")
    .model("qwen3")? // default model expressed in the type system
    .build();

let answer = ollama
    .chat(vec![Message::user("Hello!")])
    .await?;
# Ok(()) }
```

A custom provider plugs in by implementing the `Provider` trait and the
operation traits (`Chat`, `Generate`, `Tools`, `Embeddings`, …) — a
provider implements only the operations its API supports.

## Architecture

- `UniClient<P: Provider>` — generic over a trait, no enum dispatcher,
  native AFIT (no `async-trait`)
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
