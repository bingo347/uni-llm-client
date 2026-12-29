//! Operation traits, one per request type.
//!
//! Providers implement the traits their API supports; endpoints with
//! equivalent purpose across providers share one trait.

pub(crate) mod chat;
pub(crate) mod embeddings;
pub(crate) mod generate;
pub(crate) mod models;

use serde_json::Value;
use std::{fmt, ops::Deref, sync::Arc};

pub use self::{
    chat::{
        Chat, ChatRequest, ChatResponse, Message, Role, ToolCallDelta, ToolDefinition, UniEvent,
        UniStream,
    },
    embeddings::{Embedding, Embeddings, EmbeddingsRequest},
    generate::{Generate, GenerateRequest, GenerateResponse},
    models::{ModelInfo, Models},
};

/// An identifier of a model, shared across providers.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct ModelId(Arc<str>);

/// Token usage reported by a provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Usage {
    /// Input (prompt) tokens.
    pub input_tokens: u64,
    /// Output (completion) tokens.
    pub output_tokens: u64,
}

/// Why the model stopped generating.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    /// Natural stop.
    Stop,
    /// The model requested tool calls.
    ToolCalls,
    /// Output length limit reached.
    Length,
    /// Content filter triggered.
    ContentFilter,
    /// Anything else; the provider-specific value is preserved.
    Other(String),
}

/// An image attachment inside a [`ContentPart`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ImageSource {
    /// Base64-encoded image data.
    Base64 {
        /// Media type, e.g. `image/png`.
        media_type: String,
        /// Base64 payload without the data-URI prefix.
        data: String,
    },
    /// Image referenced by URL.
    Url(String),
}

/// A single call to a tool requested by the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCall {
    /// Provider-assigned (or synthesized) call identifier.
    pub id: String,
    /// Name of the tool.
    pub name: String,
    /// Tool arguments as a JSON object.
    pub arguments: Value,
}

/// A result produced by the application for a [`ToolCall`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolResult {
    /// Identifier of the [`ToolCall`] this result answers.
    pub call_id: String,
    /// Name of the tool; some providers (Gemini) require it explicitly.
    pub name: Option<String>,
    /// Content of the result.
    pub content: Vec<ContentPart>,
}

/// One piece of message content: text, image, tool call or tool result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContentPart {
    /// Text content.
    Text(String),
    /// Image content.
    Image(ImageSource),
    /// A tool call requested by the model (assistant messages).
    ToolCall(ToolCall),
    /// A tool result (tool messages).
    ToolResult(ToolResult),
}

impl<T: Into<Arc<str>>> From<T> for ModelId {
    fn from(value: T) -> Self {
        Self(value.into())
    }
}

impl Deref for ModelId {
    type Target = str;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl fmt::Display for ModelId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self)
    }
}
