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
| Ollama | ✅ | ✅ | ✅ | ✅¹ | ✅ | ✅ |
| DeepSeek | ✅ | ✅ | ✅ | ✅² | — | ✅ |

All adapters are native (Ollama via `/api/chat`, DeepSeek via its
OpenAI-compatible API, etc.).

¹ Ollama images are sent as base64; URL images are dropped (the Ollama
API only accepts base64).
² DeepSeek rides on the OpenAI-compatible image mapping — whether an
image is accepted depends on the model behind the API.

## Example

```rust
use uni_llm_client::{Chat, ChatRequest, Message, OllamaBuilder};

# async fn run() -> Result<(), uni_llm_client::UniError> {
// OpenAI — one builder per provider; the model normally lives in the
// request, the builder default only fills in requests that omit one.
let openai = uni_llm_client::OpenAiBuilder::new().api_key("sk-...")
    .model("gpt-4o")
    .build();

// Ollama — the API key is optional everywhere: gateways, OpenAI-
// compatible servers and local instances need no auth, and a client
// without a default model simply sends requests as-is, so the server
// may apply its own default.
let ollama = OllamaBuilder::new().model("qwen3").build();

let answer = ollama
    .chat(&ChatRequest::new(vec![Message::user("Hello!")]))
    .await?;
# Ok(()) }
```

Streaming yields a single `UniEvent` stream regardless of the provider:

```rust
use futures_util::StreamExt;
use uni_llm_client::{Chat, ChatRequest, Message, OpenAiBuilder, UniEvent};

# async fn run() -> Result<(), uni_llm_client::UniError> {
let mut stream = OpenAiBuilder::new().api_key("sk-...")
    .model("gpt-4o")
    .build()
    .chat_stream(&ChatRequest::new(vec![Message::user("Hello!")]));
while let Some(event) = stream.next().await {
    match event? {
        UniEvent::TextDelta(text) => print!("{text}"),
        UniEvent::ThinkingDelta(text) => print!("{text}"),
        UniEvent::ToolCallDelta(delta) => println!("tool call: {delta:?}"),
        UniEvent::Usage(usage) => println!("usage: {usage:?}"),
        UniEvent::Done(reason) => println!("done: {reason:?}"),
    }
}
# Ok(()) }
```

A provider plugs in by implementing the operation traits (`Chat`,
`Generate`, `Embeddings`, `Models`) — a provider implements only the
operations its API supports.

## Examples

Runnable examples live in [examples/](examples/): chat, streaming and
embeddings. The provider is selected at runtime — `UNI_PROVIDER`
(`openai`, `anthropic`, `gemini`, `ollama` or `deepseek`; default
`ollama`, so the examples work against a local server out of the box),
`MODEL` overrides the model, `<PROVIDER>_API_KEY` provides the key
(e.g. `OPENAI_API_KEY`) and `BASE_URL` overrides the endpoint:

```sh
cargo run --example chat "Why is the sky blue?"

OPENAI_API_KEY=sk-... UNI_PROVIDER=openai cargo run --example chat

# Any OpenAI-compatible server — no key required
BASE_URL=http://localhost:11434/v1 UNI_PROVIDER=openai cargo run --example chat

MODEL=llama3.2 cargo run --example streaming

MODEL=bge-m3 cargo run --example embeddings "hello" "world"
```

## Architecture

- `UniClient<P>` — generic over the provider type only, no enum dispatch,
  no `async-trait`; the model lives in the request, the client default
  fills in requests that omit one
- One trait per request type; shared traits for equivalent endpoints
  (`/api/tags` for Ollama and `/models` for OpenAI — one trait)
- Errors — a single `UniError` (thiserror); retry with exponential
  backoff — optional, off by default
- Explicit configuration only, via the builder; `api_key` is a separate
  optional step — no key means no auth (local Ollama, OpenAI-compatible
  servers)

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
