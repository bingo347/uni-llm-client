//! The [`Provider`] trait and shared HTTP plumbing for adapters.

pub(crate) mod http;
pub(crate) mod sse;

#[cfg(feature = "anthropic")]
pub mod anthropic;
#[cfg(feature = "deepseek")]
pub mod deepseek;
#[cfg(feature = "gemini")]
pub mod gemini;
#[cfg(feature = "ollama")]
pub mod ollama;
#[cfg(feature = "openai")]
pub mod openai;

#[cfg(feature = "anthropic")]
pub use self::anthropic::{Anthropic, AnthropicBuilder};
#[cfg(feature = "deepseek")]
pub use self::deepseek::{DeepSeek, DeepSeekBuilder};
#[cfg(feature = "gemini")]
pub use self::gemini::{Gemini, GeminiBuilder};
#[cfg(feature = "ollama")]
pub use self::ollama::{Ollama, OllamaBuilder};
#[cfg(feature = "openai")]
pub use self::openai::{OpenAi, OpenAiBuilder};

pub(crate) use self::http::{
    TransportResult, api_key_header, bearer_auth, check_status, decode_json, get_json,
    insert_model, merge_extra, post_json, resolve_model,
};

/// A marker trait for LLM API providers.
///
/// Operation capabilities come from the API traits
/// ([`Chat`](crate::api::Chat), [`Generate`](crate::api::Generate), …);
/// `Provider` only names the adapter for error reporting.
pub trait Provider: Send + Sync {
    /// Lowercase provider name used in [`UniError`](crate::UniError).
    const NAME: &'static str;
}
