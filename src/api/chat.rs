//! Chat operation: multi-message conversations.

use crate::{ContentPart, FinishReason, ModelId, ToolCall, ToolResult, UniError, Usage};
use futures_core::Stream;
use serde_json::{Map, Value};
use std::{future::Future, pin::Pin};

/// Type-erased stream of [`UniEvent`]s produced by providers.
pub type UniStream = Pin<Box<dyn Stream<Item = Result<UniEvent, UniError>> + Send>>;

/// Multi-message chat with a model.
pub trait Chat: Send + Sync {
    /// Sends a chat request and awaits the full response.
    fn chat(
        &self,
        req: &ChatRequest,
    ) -> impl Future<Output = Result<ChatResponse, UniError>> + Send;

    /// Sends a chat request and streams the response events.
    ///
    /// Stream errors (transport, decode) arrive as `Err` items.
    fn chat_stream(&self, req: &ChatRequest) -> UniStream;
}

/// A chat request.
#[derive(Debug, Clone, PartialEq)]
pub struct ChatRequest {
    /// Model to use; `None` falls back to the client's default model.
    pub model: Option<ModelId>,
    /// Conversation messages.
    pub messages: Vec<Message>,
    /// Tools available to the model.
    pub tools: Vec<ToolDefinition>,
    /// JSON Schema for guaranteed structured output.
    pub json_schema: Option<Value>,
    /// Sampling temperature.
    pub temperature: Option<f32>,
    /// Nucleus sampling probability mass; providers ignore what they
    /// do not support.
    pub top_p: Option<f32>,
    /// Maximum number of output tokens.
    pub max_tokens: Option<u32>,
    /// Context window budget in tokens (conversation history + output);
    /// providers ignore what they do not support.
    pub max_context: Option<u32>,
    /// Provider-specific extra body fields (escape hatch).
    pub extra: Map<String, Value>,
}

/// A non-streaming provider response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatResponse {
    /// Model that produced the response.
    pub model: ModelId,
    /// Ordered content parts.
    pub content: Vec<ContentPart>,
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

/// An event of a streaming response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UniEvent {
    /// Increment of text content.
    TextDelta(String),
    /// Increment of reasoning/thinking text.
    ThinkingDelta(String),
    /// Increment of a tool call.
    ToolCallDelta(ToolCallDelta),
    /// Token usage, usually near the end of the stream.
    Usage(Usage),
    /// End of the stream with an optional finish reason.
    Done(Option<FinishReason>),
}

/// A conversation message in the unified representation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    /// Role of the sender.
    pub role: Role,
    /// Ordered content parts.
    pub content: Vec<ContentPart>,
    /// Provider reasoning/thinking text, when exposed.
    pub reasoning: Option<String>,
    /// Provider-specific extra fields (escape hatch).
    pub extra: Map<String, Value>,
}

/// Declaration of a tool the model may call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolDefinition {
    /// Tool name.
    pub name: String,
    /// Human-readable description.
    pub description: Option<String>,
    /// JSON Schema of the arguments object.
    pub parameters: Value,
}

/// Incremental tool-call data inside a stream.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallDelta {
    /// Position of the tool call within the response.
    pub index: usize,
    /// Call identifier, present in the first delta of a call.
    pub id: Option<String>,
    /// Tool name, present in the first delta of a call.
    pub name: Option<String>,
    /// Partial JSON arguments; accumulate across deltas.
    pub arguments: String,
}

/// Role of a [`Message`] participant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    /// System instructions.
    System,
    /// User input.
    User,
    /// Assistant (model) output.
    Assistant,
    /// Result of a tool call.
    Tool,
}

impl ChatRequest {
    /// Creates a chat request for the given messages.
    #[must_use]
    pub fn new(messages: Vec<Message>) -> Self {
        Self {
            model: None,
            messages,
            tools: Vec::new(),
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

    /// Adds a tool definition.
    #[must_use]
    pub fn tool(mut self, tool: ToolDefinition) -> Self {
        self.tools.push(tool);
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

    /// Sets the context window budget in tokens (conversation history +
    /// output). Providers ignore it where unsupported.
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

impl ChatResponse {
    /// Concatenated text parts of the response.
    #[must_use]
    pub fn text(&self) -> String {
        self.content
            .iter()
            .filter_map(|part| {
                if let ContentPart::Text(text) = part {
                    Some(text.as_str())
                } else {
                    None
                }
            })
            .collect()
    }
}

impl Message {
    /// Creates a message with the given role and content parts.
    #[must_use]
    pub fn new(role: Role, content: Vec<ContentPart>) -> Self {
        Self {
            role,
            content,
            reasoning: None,
            extra: Map::new(),
        }
    }

    /// System message with text content.
    pub fn system(content: impl Into<String>) -> Self {
        Self::new(Role::System, vec![ContentPart::Text(content.into())])
    }

    /// User message with text content.
    pub fn user(content: impl Into<String>) -> Self {
        Self::new(Role::User, vec![ContentPart::Text(content.into())])
    }

    /// Assistant message with text content.
    pub fn assistant(content: impl Into<String>) -> Self {
        Self::new(Role::Assistant, vec![ContentPart::Text(content.into())])
    }

    /// Tool-result message answering the tool call `call_id` with text.
    pub fn tool_result(call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self::new(
            Role::Tool,
            vec![ContentPart::ToolResult(ToolResult {
                call_id: call_id.into(),
                name: None,
                content: vec![ContentPart::Text(content.into())],
            })],
        )
    }

    /// Appends a content part.
    #[must_use]
    pub fn push(mut self, part: ContentPart) -> Self {
        self.content.push(part);
        self
    }

    /// Sets the reasoning/thinking text.
    #[must_use]
    pub fn reasoning(mut self, reasoning: impl Into<String>) -> Self {
        self.reasoning = Some(reasoning.into());
        self
    }

    /// Sets a provider-specific extra field.
    #[must_use]
    pub fn extra(mut self, key: impl Into<String>, value: Value) -> Self {
        self.extra.insert(key.into(), value);
        self
    }
}

impl ToolDefinition {
    /// Creates a tool definition.
    pub fn new(name: impl Into<String>, parameters: Value) -> Self {
        Self {
            name: name.into(),
            description: None,
            parameters,
        }
    }

    /// Sets the description.
    #[must_use]
    pub fn description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }
}

impl Role {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}
