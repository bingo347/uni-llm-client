# uni-llm-client — Technical Specification

A universal Rust library for working with five LLM API providers through a single unified interface.

- **Crate:** `uni-llm-client` (free on crates.io, verified 2026-12-29; lib name — `uni_llm_client`)
- **License:** MIT, Copyright (c) 2026 Dmitry Belyaev
- **Edition:** 2024, **MSRV:** 1.90+ (latest stable Rust, no compromises)
- **Status:** spec written, project not implemented yet

---

## 0. Rules for Agents

- **No `git commit` / `git push`.** Agents must not run git commits or
  pushes in this repository. Staging and committing is done by the human.
- **English only** in `README.md`, `AGENTS.md`, and code comments.
  (Conversation with the maintainer may be in Russian; documentation and
  comments are English.)
- **`lib.rs` contains only documentation, module declarations, type aliases and
  reexports** — no other code.
- **Dependencies in `Cargo.toml` are sorted alphabetically.**
- **No silencing lints to make errors disappear.** Fix compiler errors and
  lint warnings at their root. Don't use `#[allow]` attribute. If a warning
  cannot be fixed, leave it in place and report it to the maintainer
  instead of suppressing it.

## 1. Goals

A single unified client that lets you write code against abstract
providers (OpenAI / Ollama / Anthropic / Gemini / DeepSeek) without
knowing their protocols, switching between them by swapping configuration.

## 2. Providers and Endpoints (API research results)

| Provider | Base URL | Endpoints | Auth |
|---|---|---|---|
| **OpenAI** | `https://api.openai.com/v1` | `POST /chat/completions`, `POST /responses`, `GET /models`, `POST /embeddings` | `Authorization: Bearer` |
| **Anthropic** | `https://api.anthropic.com/v1` | `POST /messages`, `GET /models` (beta) | `x-api-key` + `anthropic-version` |
| **Gemini** | `https://generativelanguage.googleapis.com/v1beta` | `POST /models/{m}:generateContent`, `:streamGenerateContent?alt=sse`, `GET /models`, embeddings | `x-goog-api-key` |
| **Ollama** | `http://localhost:11434` | native: `POST /api/chat`, `/api/generate`, `/api/embed`, `GET /api/tags`; + OpenAI-/Anthropic-compatible | none (local; cloud access optional) |
| **DeepSeek** | `https://api.deepseek.com` | OpenAI-compatible: `/chat/completions`, `/models` | `Authorization: Bearer` |

Key observations:

- **Ollama and DeepSeek** have OpenAI-compatible APIs, but by decision —
  **all five adapters are native** (Ollama via its native API,
  DeepSeek via its own; duplicating OpenAI-adapter logic is acceptable).
- **Anthropic**: `system` is a separate top-level parameter (not a role in
  messages); streaming — typed SSE events
  (`message_start`, `content_block_delta`, `message_delta`…); tool calls —
  `tool_use`/`tool_result` blocks instead of flat `tool_calls`.
- **Gemini**: `contents[].parts[]` format (not messages); streaming via
  `?alt=sse`; `systemInstruction` is a separate field.
- **OpenAI**: two lines — Chat Completions (established) and Responses API
  (new). Both are supported as separate operations.
- **DeepSeek**: `deepseek-reasoner` is a reasoning model; `reasoning_content`
  field in the response.

## 3. Functional Scope

### 3.1 Operations (one trait each)

1. **Generate (simple generation)** — "one prompt → answer": analog of
   `/api/generate` (Ollama), `/responses` (OpenAI), legacy completions.
2. **Chat** — message list → answer.
3. **Chat (streaming)** — same, streamed output.
4. **Tool/function calling** — unified format for tool descriptions and
   tool calls across all providers.
5. **Vision** — images in input messages.
6. **Structured output** — JSON schema; graceful degradation where the
   provider does not support it.
7. **Embeddings** — OpenAI, Gemini, Ollama (Anthropic has none — the trait
   is not implemented for it).
8. **Models list** — one shared trait for equivalent endpoints
   (`GET /api/tags` for Ollama, `GET /models` for OpenAI/DeepSeek, etc.).

### 3.2 Trait architecture principles

- **One trait per request type** (Generate, Chat, ChatStream, Tools,
  Embeddings, ModelsList…). A provider implements the traits its API
  supports.
- If providers have **equivalent-purpose endpoints** — one shared trait
  (example: `/api/tags` for Ollama and `/models` for OpenAI → one trait
  `ModelsList`).

## 4. Unified Types

- **Messages**: unified `Message` with roles (system/user/assistant/tool),
  content is parts: text, image (base64/URL), tool-call, tool-result.
- **Reasoning**: unified `reasoning`/thinking field in messages and stream
  events. Providers map their own: Anthropic thinking blocks, OpenAI
  reasoning, DeepSeek `reasoning_content`, Gemini thinking.
- **Tools**: shared `ToolDefinition` (name + JSON Schema),
  shared `ToolCall` in responses; mapping to `tool_calls` (OpenAI style),
  `tool_use` (Anthropic), functionDeclarations (Gemini), tools (Ollama).
- **Stream events**: `Stream<Item = UniEvent>` (futures::Stream),
  `enum UniEvent { TextDelta, ThinkingDelta, ToolCallDelta, Usage, Done }`.
  Each provider maps its SSE into UniEvent.
- **Usage**: input/output tokens in non-streaming responses and in the
  `Done` event.
- **Model**: `&str` (maximum flexibility, new models without a crate
  update). Optional helper constants.

## 5. Escape Hatch (proprietary features)

- Unified types (request, message, response) have an **extra /
  passthrough** field (`serde_json::Value` or builder helpers) for
  provider-specific parameters.
- Access to the **raw provider response** (original JSON/struct) for cases
  where the unified model is not enough.

## 6. Client and Configuration

### 6.1 Generic architecture

- `UniClient<P: Provider>` — generic over the `Provider` trait,
  **no enum dispatcher**. Zero-cost dispatch.
- **Native AFIT** — `async fn` directly in traits (MSRV 1.90 allows it),
  without the `async-trait` crate. Dyn-compatibility if needed — via the
  Boxfuture technique.

### 6.2 Builder and default model

- Provider builder: `.api_key(...)`, `.base_url(...)`, `.model(...)`,
  `.retry(...)`.
- **The builder allows setting a default model for the instance**; it is
  used when a specific call has no model.
- **Model presence is a runtime concern, not a type-level one**: the model
  lives in the request (`ChatRequest.model` etc.), all client methods take
  the request by reference, and the builder default is passed to the
  provider as a separate trait argument
  (`chat(&req, default_model)`) — no request cloning; the request's model
  wins, the default fills in when the request omits one. A request without
  a model is sent without the field entirely; the server may apply its own
  default.

### 6.3 Configuration

- **Explicit only**, via the builder. No environment variables.
- A provider may be reachable **without a key** (local Ollama,
  open-compatible servers) — the builder does not require `api_key` for
  all providers.

### 6.4 Errors and retry

- **`thiserror`**: a single `UniError` with variants: auth, rate-limit,
  model-not-found, provider-error (with code/response body), transport,
  decode, etc.
- **Retry as an option**: builder method `.retry(n)` — exponential
  backoff, **off by default**. Retried: transport errors, 429, 5xx.

## 7. Dependency Stack

| Dependency | Purpose |
|---|---|
| `tokio` | async runtime |
| `reqwest` | HTTP + SSE (json, stream) |
| `futures` | Stream combinators |
| `serde` / `serde_json` | serialization |
| `thiserror` | errors |
| `async-trait` | **not used** (native AFIT) |

## 8. Feature Flags

```toml
[features]
default = ["openai", "anthropic", "gemini", "ollama", "deepseek"]
openai    = [...]
anthropic = [...]
gemini    = [...]
ollama    = [...]
deepseek  = [...]
live-tests = []   # live tests against real APIs
```

Users compile only the providers they need.

## 9. Testing

- **Unit/integration tests against mock servers** — `wiremock`
  (SSE streams, errors, tool calls, per-provider mapping).
- **Live tests** under the `live-tests` feature: real APIs, keys from
  environment variables (`OPENAI_API_KEY` etc.), gated + `#[ignore]`
  policy.

## 10. Open Questions (deferred, not decided by the spec)

- Responses API support as a first-class operation or after MVP.
- Whether one `UniClient` serves all operations or separate structs
  (GenerateClient / ChatClient).
- Naming of UniEvent variants and the extra field.

## 11. Module structure

```text
src/
├── lib.rs              # docs, module declarations, reexports only
├── client.rs           # UniClient<P> + provider builders live with providers
├── error.rs            # UniError (thiserror)
├── types.rs            # request/response/event types, ToolDefinition
├── api/                # operation traits (one trait per request type)
│   ├── mod.rs          # pub(crate) module decls + `pub use` of traits
│   ├── chat.rs         # trait Chat
│   ├── embeddings.rs   # trait Embeddings
│   ├── generate.rs     # trait Generate
│   └── models.rs       # trait Models
└── providers/          # native per-provider adapters
    ├── mod.rs          # pub(crate) module decls (+ cfg-gated per feature)
    ├── http.rs         # shared reqwest helpers, status/error mapping
    ├── sse.rs          # SSE + NDJSON line/payload streams
    ├── anthropic.rs
    ├── deepseek.rs
    ├── gemini.rs
    ├── ollama.rs
    └── openai.rs
```

- `api/` — unified operation traits; `providers/` — implementations.
- Submodules are `pub(crate)`, the public surface is reexported via
  `mod.rs` / `lib.rs`.

## 12. Sources

- OpenAI Chat Completions: https://developers.openai.com/api/reference/chat-completions/overview
- Anthropic Messages: https://platform.claude.com/docs/en/api/messages
- Anthropic streaming: https://platform.claude.com/docs/en/build-with-claude/streaming
- Gemini generateContent: https://aistudio.google.com/api-reference/generate-content
- Ollama API (+ OpenAI/Anthropic compatibility): https://docs.ollama.com/api/openai-compatibility
- DeepSeek API docs: https://api-docs.deepseek.com/
