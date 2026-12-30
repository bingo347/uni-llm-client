//! Generate operation: one prompt in, one answer out.

use std::future::Future;

use super::chat::ChatResponse;
use crate::{FinishReason, ModelId, ToolCall, UniError, Usage};
use serde_json::{Map, Value};

/// Simple one-prompt generation.
pub trait Generate: Send + Sync {
    /// Sends a generation request and awaits the full response.
    fn generate(
        &self,
        req: &GenerateRequest,
    ) -> impl Future<Output = Result<GenerateResponse, UniError>> + Send;
}

/// A simple one-prompt generation request.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateRequest {
    /// Model to use; `None` falls back to the client's default model.
    pub model: Option<ModelId>,
    /// The prompt.
    pub prompt: String,
    /// Optional system instruction.
    pub system: Option<String>,
    /// JSON Schema for guaranteed structured output.
    pub json_schema: Option<Value>,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Nucleus sampling probability mass; providers ignore what they
    /// do not support.
    pub top_p: Option<f32>,
    /// Maximum number of output tokens.
    pub max_tokens: Option<u32>,
    /// Context window budget in tokens (prompt + output); providers
    /// ignore what they do not support.
    pub max_context: Option<u32>,
    /// Provider-specific extra body fields (escape hatch).
    pub extra: Map<String, Value>,
}

/// A non-streaming provider response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerateResponse {
    /// Model that produced the response.
    pub model: ModelId,
    /// Content.
    pub content: String,
    /// Reasoning/thinking text, when exposed.
    pub reasoning: Option<String>,
    /// Tool calls requested by the model.
    pub tool_calls: Vec<ToolCall>,
    /// Why generation stopped.
    pub finish_reason: Option<FinishReason>,
    /// Token usage, when reported.
    pub usage: Option<Usage>,
    /// Provider-specific extra fields (escape hatch).
    pub extra: Map<String, Value>,
    /// Raw provider response.
    pub raw: Value,
}

impl GenerateRequest {
    /// Creates a generation request for the given prompt.
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            model: None,
            prompt: prompt.into(),
            system: None,
            json_schema: None,
            temperature: None,
            top_p: None,
            max_tokens: None,
            max_context: None,
            extra: Map::new(),
        }
    }

    /// Sets the model.
    #[must_use]
    pub fn model(mut self, model: impl Into<ModelId>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Sets a system instruction.
    #[must_use]
    pub fn system(mut self, system: impl Into<String>) -> Self {
        self.system = Some(system.into());
        self
    }

    /// Sets a JSON Schema for structured output.
    #[must_use]
    pub fn json_schema(mut self, schema: Value) -> Self {
        self.json_schema = Some(schema);
        self
    }

    /// Sets the sampling temperature.
    #[must_use]
    pub const fn temperature(mut self, temperature: f32) -> Self {
        self.temperature = Some(temperature);
        self
    }

    /// Sets the nucleus sampling probability mass (`top_p`).
    #[must_use]
    pub const fn top_p(mut self, top_p: f32) -> Self {
        self.top_p = Some(top_p);
        self
    }

    /// Sets the maximum number of output tokens.
    #[must_use]
    pub const fn max_tokens(mut self, max_tokens: u32) -> Self {
        self.max_tokens = Some(max_tokens);
        self
    }

    /// Sets the context window budget in tokens (prompt + output).
    /// Providers ignore it where unsupported.
    #[must_use]
    pub const fn max_context(mut self, max_context: u32) -> Self {
        self.max_context = Some(max_context);
        self
    }

    /// Sets a provider-specific extra body field.
    #[must_use]
    pub fn extra(mut self, key: impl Into<String>, value: Value) -> Self {
        self.extra.insert(key.into(), value);
        self
    }

    /// Applies the default model when the request has none.
    pub(crate) fn with_default_model(mut self, default: Option<&str>) -> Self {
        if self.model.is_none() {
            self.model = default.map(Into::into);
        }
        self
    }
}

impl GenerateResponse {
    /// Providers without a dedicated generation endpoint (Anthropic, `DeepSeek`,
    /// Ollama's unified path) delegate `generate` to `chat`; the chat content
    /// parts are flattened, keeping only the text.
    pub(crate) fn from_chat_response(chat: ChatResponse) -> Self {
        Self {
            content: chat.text(),
            model: chat.model,
            reasoning: chat.reasoning,
            tool_calls: chat.tool_calls,
            finish_reason: chat.finish_reason,
            usage: chat.usage,
            extra: chat.extra,
            raw: chat.raw,
        }
    }
}
