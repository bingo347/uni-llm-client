//! A universal client over the major LLM provider APIs:
//! `OpenAI`, Anthropic, Gemini, Ollama and `DeepSeek`.
//!
//! One set of request/response types, one set of operation traits
//! ([`Chat`], [`Generate`], [`Embeddings`], [`Models`]) and one client
//! [`UniClient`] generic over the provider — no enum dispatch, no
//! runtime surprises.
//!
//! # Quick start
//!
//! ```no_run
//! use uni_llm_client::{ChatRequest, Message, OpenAiBuilder};
//!
//! # async fn run() -> Result<(), uni_llm_client::UniError> {
//! let client = OpenAiBuilder::new("sk-...").model("gpt-4o");
//! let response = client
//!     .chat(ChatRequest::new(vec![Message::user("Hello!")]))
//!     .await?;
//! println!("{}", response.text());
//! # Ok(())
//! # }
//! ```
//!
//! Without a default model the client stays in its [`WithoutDefaultModel`] variant
//! and every call takes the model explicitly:
//!
//! ```no_run
//! use uni_llm_client::{ChatRequest, Message, OllamaBuilder, WithoutDefaultModel};
//!
//! # async fn run() -> Result<(), uni_llm_client::UniError> {
//! let client: uni_llm_client::UniClient<_, WithoutDefaultModel> = OllamaBuilder::new().build();
//! let response = client
//!     .chat("llama3.2", ChatRequest::new(vec![Message::user("Hi")]))
//!     .await?;
//! println!("{}", response.text());
//! # Ok(())
//! # }
//! ```
//!
//! # Providers
//!
//! | Provider  | Chat | Generate   | Embeddings | Models | Streaming |
//! |-----------|------|------------|------------|--------|-----------|
//! | `OpenAI`    | ✓    | Responses  | ✓          | ✓      | SSE       |
//! | Anthropic | ✓    | via chat   | —          | ✓      | SSE       |
//! | Gemini    | ✓    | via chat   | ✓          | ✓      | SSE       |
//! | Ollama    | ✓    | `/generate`| ✓          | ✓      | NDJSON    |
//! | `DeepSeek`  | ✓    | via chat   | —          | ✓      | SSE       |
//!
//! Each provider sits behind a feature flag; see the crate manifest.
//!
//! # Streaming
//!
//! [`Chat::chat_stream`] returns a [`UniStream`] of [`UniEvent`] items —
//! text deltas, thinking deltas, tool-call deltas, usage and a final
//! [`UniEvent::Done`] with the finish reason.
//!
//! # Escape hatches
//!
//! Requests carry an `extra: serde_json::Map` merged into the provider
//! body; responses expose provider-specific fields via `extra` and the
//! full wire response in `raw`.

#![warn(missing_docs)]

pub mod api;
pub mod client;
pub mod error;
pub mod providers;

#[cfg(feature = "anthropic")]
pub use self::providers::{Anthropic, AnthropicBuilder};
#[cfg(feature = "deepseek")]
pub use self::providers::{DeepSeek, DeepSeekBuilder};
#[cfg(feature = "gemini")]
pub use self::providers::{Gemini, GeminiBuilder};
#[cfg(feature = "ollama")]
pub use self::providers::{Ollama, OllamaBuilder};
#[cfg(feature = "openai")]
pub use self::providers::{OpenAi, OpenAiBuilder};

pub use self::{
    api::{
        Chat, ChatRequest, ChatResponse, ContentPart, Embedding, Embeddings, EmbeddingsRequest,
        FinishReason, Generate, GenerateRequest, GenerateResponse, ImageSource, Message, ModelId,
        ModelInfo, Models, Role, ToolCall, ToolCallDelta, ToolDefinition, ToolResult, UniEvent,
        UniStream, Usage,
    },
    client::{UniClient, WithDefaultModel, WithoutDefaultModel},
    error::UniError,
    providers::Provider,
};

#[cfg(feature = "anthropic")]
/// A [`UniClient`] pre-bound to the [`Anthropic`] provider.
///
/// The generic parameter `M` controls whether the client carries a default
/// model ([`WithDefaultModel`]) or requires it per-request ([`WithoutDefaultModel`]).
///
/// # Example
///
/// ```ignore
/// use uni_llm_client::{AnthropicBuilder, AnthropicClient};
///
/// let client: AnthropicClient = AnthropicBuilder::new("sk-ant-...")
///     .model("claude-sonnet-4-5")
///     .build();
/// ```
pub type AnthropicClient<M = WithoutDefaultModel> = UniClient<Anthropic, M>;

#[cfg(feature = "deepseek")]
/// A [`UniClient`] pre-bound to the [`DeepSeek`] provider.
///
/// The generic parameter `M` controls whether the client carries a default
/// model ([`WithDefaultModel`]) or requires it per-request ([`WithoutDefaultModel`]).
///
/// # Example
///
/// ```ignore
/// use uni_llm_client::{DeepSeekBuilder, DeepSeekClient};
///
/// let client: DeepSeekClient = DeepSeekBuilder::new("sk-...")
///     .model("deepseek-chat")
///     .build();
/// ```
pub type DeepSeekClient<M = WithoutDefaultModel> = UniClient<DeepSeek, M>;

#[cfg(feature = "gemini")]
/// A [`UniClient`] pre-bound to the [`Gemini`] provider.
///
/// The generic parameter `M` controls whether the client carries a default
/// model ([`WithDefaultModel`]) or requires it per-request ([`WithoutDefaultModel`]).
///
/// # Example
///
/// ```ignore
/// use uni_llm_client::{GeminiBuilder, GeminiClient};
///
/// let client: GeminiClient = GeminiBuilder::new("AIza...")
///     .model("gemini-2.5-flash")
///     .build();
/// ```
pub type GeminiClient<M = WithoutDefaultModel> = UniClient<Gemini, M>;

#[cfg(feature = "ollama")]
/// A [`UniClient`] pre-bound to the [`Ollama`] provider.
///
/// The generic parameter `M` controls whether the client carries a default
/// model ([`WithDefaultModel`]) or requires it per-request ([`WithoutDefaultModel`]).
///
/// # Example
///
/// ```ignore
/// use uni_llm_client::{OllamaBuilder, OllamaClient};
///
/// let client: OllamaClient = OllamaBuilder::new()
///     .model("llama3.2")
///     .build();
/// ```
pub type OllamaClient<M = WithoutDefaultModel> = UniClient<Ollama, M>;

#[cfg(feature = "openai")]
/// A [`UniClient`] pre-bound to the [`OpenAi`] provider.
///
/// The generic parameter `M` controls whether the client carries a default
/// model ([`WithDefaultModel`]) or requires it per-request ([`WithoutDefaultModel`]).
///
/// # Example
///
/// ```ignore
/// use uni_llm_client::{OpenAiBuilder, OpenAiClient};
///
/// let client: OpenAiClient = OpenAiBuilder::new("sk-...")
///     .model("gpt-4o")
///     .build();
/// ```
pub type OpenAiClient<M = WithoutDefaultModel> = UniClient<OpenAi, M>;
