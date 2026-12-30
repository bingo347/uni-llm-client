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
//! let client = OpenAiBuilder::new().api_key("sk-...").model("gpt-4o").build();
//! let response = client
//!     .chat(&ChatRequest::new(vec![Message::user("Hello!")]))
//!     .await?;
//! println!("{}", response.text());
//! # Ok(())
//! # }
//! ```
//!
//! The model normally lives in the request; the client default only fills in
//! requests that omit one. Without any model the request is sent as-is and
//! the server may apply its own default:
//!
//! ```no_run
//! use uni_llm_client::{ChatRequest, Message, OllamaBuilder};
//!
//! # async fn run() -> Result<(), uni_llm_client::UniError> {
//! let client = OllamaBuilder::new().build();
//! let response = client
//!     .chat(&ChatRequest::new(vec![Message::user("Hi")]).model("llama3.2"))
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
    client::UniClient,
    error::UniError,
    providers::Provider,
};

#[cfg(feature = "anthropic")]
/// A [`UniClient`] pre-bound to the [`Anthropic`] provider.
///
/// Requests carry their own model; when one omits it, the client default
/// (set via the builder's `.model(...)`) applies, otherwise the request is
/// sent without a model field and the server may apply its own default.
///
/// # Example
///
/// ```ignore
/// use uni_llm_client::{AnthropicBuilder, AnthropicClient};
///
/// let client: AnthropicClient = AnthropicBuilder::new().api_key("sk-ant-...")
///     .model("claude-sonnet-4-5")
///     .build();
/// ```
pub type AnthropicClient = UniClient<Anthropic>;

#[cfg(feature = "deepseek")]
/// A [`UniClient`] pre-bound to the [`DeepSeek`] provider.
///
/// Requests carry their own model; when one omits it, the client default
/// (set via the builder's `.model(...)`) applies, otherwise the request is
/// sent without a model field and the server may apply its own default.
///
/// # Example
///
/// ```ignore
/// use uni_llm_client::{DeepSeekBuilder, DeepSeekClient};
///
/// let client: DeepSeekClient = DeepSeekBuilder::new().api_key("sk-...")
///     .model("deepseek-chat")
///     .build();
/// ```
pub type DeepSeekClient = UniClient<DeepSeek>;

#[cfg(feature = "gemini")]
/// A [`UniClient`] pre-bound to the [`Gemini`] provider.
///
/// Requests carry their own model; when one omits it, the client default
/// (set via the builder's `.model(...)`) applies, otherwise the request is
/// sent without a model field and the server may apply its own default.
///
/// # Example
///
/// ```ignore
/// use uni_llm_client::{GeminiBuilder, GeminiClient};
///
/// let client: GeminiClient = GeminiBuilder::new().api_key("AIza...")
///     .model("gemini-2.5-flash")
///     .build();
/// ```
pub type GeminiClient = UniClient<Gemini>;

#[cfg(feature = "ollama")]
/// A [`UniClient`] pre-bound to the [`Ollama`] provider.
///
/// Requests carry their own model; when one omits it, the client default
/// (set via the builder's `.model(...)`) applies, otherwise the request is
/// sent without a model field and the server may apply its own default.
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
pub type OllamaClient = UniClient<Ollama>;

#[cfg(feature = "openai")]
/// A [`UniClient`] pre-bound to the [`OpenAi`] provider.
///
/// Requests carry their own model; when one omits it, the client default
/// (set via the builder's `.model(...)`) applies, otherwise the request is
/// sent without a model field and the server may apply its own default.
///
/// # Example
///
/// ```ignore
/// use uni_llm_client::{OpenAiBuilder, OpenAiClient};
///
/// let client: OpenAiClient = OpenAiBuilder::new().api_key("sk-...")
///     .model("gpt-4o")
///     .build();
/// ```
pub type OpenAiClient = UniClient<OpenAi>;
