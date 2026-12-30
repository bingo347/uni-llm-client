//! Anthropic Messages adapter (`POST /v1/messages`, `GET /v1/models`).
//!
//! System messages are lifted to the top-level `system` field, tool
//! results become `tool_result` blocks in user messages. Generation
//! goes through messages (Anthropic has no separate generate endpoint)
//! and embeddings are not offered by the Messages API.

use crate::{
    Chat, ChatRequest, ChatResponse, ContentPart, FinishReason, Generate, GenerateRequest,
    GenerateResponse, ImageSource, Message, ModelId, ModelInfo, Models, Provider, Role, ToolCall,
    ToolCallDelta, ToolDefinition, UniClient, UniError, UniEvent, UniStream, Usage,
    providers::{
        TransportResult as _, api_key_header, check_status, insert_model, merge_extra,
        resolve_model, sse::sse_payloads,
    },
};
use async_stream::try_stream;
use futures_util::StreamExt;
use serde_json::{Value, json};

const DEFAULT_BASE_URL: &str = "https://api.anthropic.com";
const ANTHROPIC_VERSION: &str = "2023-06-01";
const DEFAULT_MAX_TOKENS: u32 = 1024;

/// The Anthropic provider.
#[derive(Debug, Clone)]
pub struct Anthropic {
    http: reqwest::Client,
    api_key: Option<String>,
    base_url: String,
}

impl Provider for Anthropic {
    const NAME: &'static str = "anthropic";
}

/// Builder for [`Anthropic`].
#[derive(Debug, Clone)]
pub struct AnthropicBuilder {
    api_key: Option<String>,
    base_url: Option<String>,
    default_model: Option<ModelId>,
    retry: usize,
}

impl Default for AnthropicBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl AnthropicBuilder {
    /// Creates a builder. The API key is optional — OpenAI-compatible
    /// proxies and local servers may need no authentication; set one
    /// with [`api_key`](Self::api_key) when required.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            api_key: None,
            base_url: None,
            default_model: None,
            retry: 0,
        }
    }

    /// Sets the API key.
    #[must_use]
    pub fn api_key(mut self, api_key: impl Into<String>) -> Self {
        self.api_key = Some(api_key.into());
        self
    }

    /// Overrides the base URL (e.g. for a gateway).
    #[must_use]
    pub fn base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = Some(base_url.into());
        self
    }

    /// Sets the retry budget for retryable errors.
    #[must_use]
    pub const fn retry(mut self, retry: usize) -> Self {
        self.retry = retry;
        self
    }

    /// Sets the default model for client
    #[must_use]
    pub fn model(mut self, model: impl Into<ModelId>) -> Self {
        self.default_model = Some(model.into());
        self
    }

    /// Builds the client. Requests carry their own model; when one omits
    /// it, the client default (if any) applies, otherwise the request is
    /// sent without a model field and the server may apply its own default.
    #[must_use]
    pub fn build(self) -> UniClient<Anthropic> {
        let Self {
            api_key,
            base_url,
            default_model,
            retry,
        } = self;
        UniClient::new(
            Anthropic {
                http: reqwest::Client::new(),
                api_key,
                base_url: base_url.unwrap_or_else(|| DEFAULT_BASE_URL.to_owned()),
            },
            default_model,
            retry,
        )
    }
}

impl Anthropic {
    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base_url.trim_end_matches('/'), path)
    }

    fn request(&self, url: &str) -> reqwest::RequestBuilder {
        let req = self
            .http
            .post(url)
            .header("anthropic-version", ANTHROPIC_VERSION);
        api_key_header(req, "x-api-key", self.api_key.as_deref())
    }
}

// ---------------------------------------------------------------------------
// Request mapping
// ---------------------------------------------------------------------------

fn image_source_to_wire(source: &ImageSource) -> Value {
    match source {
        ImageSource::Base64 { media_type, data } => json!({
            "type": "base64",
            "media_type": media_type,
            "data": data
        }),
        ImageSource::Url(url) => json!({"type": "url", "url": url}),
    }
}

fn content_part_to_wire(part: &ContentPart) -> Option<Value> {
    match part {
        ContentPart::Text(text) if !text.is_empty() => Some(json!({"type": "text", "text": text})),
        ContentPart::Text(_) => None,
        ContentPart::Image(source) => Some(json!({
            "type": "image",
            "source": image_source_to_wire(source)
        })),
        ContentPart::ToolCall(_) | ContentPart::ToolResult(_) => {
            // Tool blocks are emitted by the message mapper, not here.
            None
        }
    }
}

/// Maps unified messages to Anthropic message objects.
///
/// System messages are extracted into the top-level `system` string;
/// tool results become user messages with `tool_result` blocks.
fn messages_to_wire(messages: &[Message]) -> (Option<String>, Vec<Value>) {
    let mut system_parts = Vec::new();
    let mut out = Vec::new();
    for message in messages {
        match message.role {
            Role::System => {
                let text: String = message
                    .content
                    .iter()
                    .filter_map(|p| {
                        if let ContentPart::Text(t) = p {
                            Some(t.as_str())
                        } else {
                            None
                        }
                    })
                    .collect();
                if !text.is_empty() {
                    system_parts.push(text);
                }
            }
            Role::User | Role::Assistant => {
                let mut content = Vec::new();
                for part in &message.content {
                    match part {
                        ContentPart::ToolCall(call) => content.push(json!({
                            "type": "tool_use",
                            "id": call.id,
                            "name": call.name,
                            "input": call.arguments
                        })),
                        other => {
                            if let Some(block) = content_part_to_wire(other) {
                                content.push(block);
                            }
                        }
                    }
                }
                out.push(json!({"role": message.role.as_str(), "content": content}));
            }
            Role::Tool => {
                let blocks: Vec<Value> = message
                    .content
                    .iter()
                    .filter_map(|part| {
                        if let ContentPart::ToolResult(result) = part {
                            let text: String = result
                                .content
                                .iter()
                                .filter_map(|c| {
                                    if let ContentPart::Text(t) = c {
                                        Some(t.as_str())
                                    } else {
                                        None
                                    }
                                })
                                .collect();
                            Some(json!({
                                "type": "tool_result",
                                "tool_use_id": result.call_id,
                                "content": text
                            }))
                        } else {
                            None
                        }
                    })
                    .collect();
                out.push(json!({"role": "user", "content": blocks}));
            }
        }
    }
    let system = if system_parts.is_empty() {
        None
    } else {
        Some(system_parts.join("\n\n"))
    };
    (system, out)
}

fn tools_to_wire(tools: &[ToolDefinition]) -> Value {
    Value::Array(
        tools
            .iter()
            .map(|tool| {
                json!({
                    "name": tool.name,
                    "description": tool.description,
                    "input_schema": tool.parameters
                })
            })
            .collect(),
    )
}

fn build_body(req: &ChatRequest, model: Option<&str>, stream: bool) -> Value {
    let (system, messages) = messages_to_wire(&req.messages);
    let mut body = json!({
        "messages": messages,
        "max_tokens": req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS)
    });
    insert_model(&mut body, model);
    let map = body.as_object_mut().expect("json object");
    if let Some(system) = system {
        map.insert("system".to_owned(), json!(system));
    }
    if stream {
        map.insert("stream".to_owned(), json!(true));
    }
    if !req.tools.is_empty() {
        map.insert("tools".to_owned(), tools_to_wire(&req.tools));
    }
    if let Some(temperature) = req.temperature {
        map.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(top_p) = req.top_p {
        map.insert("top_p".to_owned(), json!(top_p));
    }
    if let Some(schema) = &req.json_schema {
        // Structured outputs are configured via `output_config.format`.
        map.insert(
            "output_config".to_owned(),
            json!({"format": {"type": "json_schema", "schema": schema}}),
        );
    }
    merge_extra(&mut body, &req.extra);
    body
}

// ---------------------------------------------------------------------------
// Response mapping
// ---------------------------------------------------------------------------

fn map_stop_reason(reason: Option<&str>) -> Option<FinishReason> {
    Some(match reason? {
        "end_turn" | "stop_sequence" => FinishReason::Stop,
        "tool_use" => FinishReason::ToolCalls,
        "max_tokens" => FinishReason::Length,
        "refusal" => FinishReason::ContentFilter,
        other => FinishReason::Other(other.to_owned()),
    })
}

/// Parses a Messages API response.
fn parse_message_response(value: Value) -> Result<ChatResponse, UniError> {
    let provider = Anthropic::NAME;
    let blocks = value
        .get("content")
        .and_then(Value::as_array)
        .ok_or_else(|| UniError::Decode {
            provider,
            message: "missing content".to_owned(),
        })?;

    let mut content = Vec::new();
    let mut reasoning_parts = Vec::new();
    let mut tool_calls = Vec::new();
    for block in blocks {
        match block.get("type").and_then(Value::as_str) {
            Some("text") => {
                if let Some(text) = block.get("text").and_then(Value::as_str) {
                    content.push(ContentPart::Text(text.to_owned()));
                }
            }
            Some("thinking") => {
                if let Some(text) = block.get("thinking").and_then(Value::as_str) {
                    reasoning_parts.push(text.to_owned());
                }
            }
            Some("tool_use") => {
                tool_calls.push(ToolCall {
                    id: block
                        .get("id")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    name: block
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_owned(),
                    arguments: block.get("input").cloned().unwrap_or(Value::Null),
                });
            }
            _ => {}
        }
    }

    let mut extra = serde_json::Map::new();
    if let Some(object) = value.as_object() {
        for key in ["id", "model", "role", "stop_sequence", "type"] {
            if let Some(v) = object.get(key) {
                extra.insert(key.to_owned(), v.clone());
            }
        }
    }

    Ok(ChatResponse {
        model: value
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .into(),
        content,
        reasoning: if reasoning_parts.is_empty() {
            None
        } else {
            Some(reasoning_parts.join(""))
        },
        tool_calls,
        finish_reason: map_stop_reason(value.get("stop_reason").and_then(Value::as_str)),
        usage: value.get("usage").and_then(|usage| {
            Some(Usage {
                input_tokens: usage.get("input_tokens")?.as_u64()?,
                output_tokens: usage.get("output_tokens")?.as_u64()?,
            })
        }),
        extra,
        raw: value,
    })
}

/// Accumulated usage during streaming.
#[derive(Default)]
struct StreamUsage {
    input: Option<u64>,
    output: Option<u64>,
}

/// Parses one Messages API SSE payload into events.
fn parse_stream_event(
    payload: &Value,
    finish: &mut Option<FinishReason>,
    usage: &mut StreamUsage,
) -> Vec<UniEvent> {
    let mut events = Vec::new();
    match payload.get("type").and_then(Value::as_str) {
        Some("message_start") => {
            if let Some(input) = payload
                .pointer("/message/usage/input_tokens")
                .and_then(Value::as_u64)
            {
                usage.input = Some(input);
            }
        }
        Some("content_block_start") => {
            if payload
                .pointer("/content_block/type")
                .and_then(Value::as_str)
                == Some("tool_use")
            {
                events.push(UniEvent::ToolCallDelta(ToolCallDelta {
                    index: payload.get("index").and_then(Value::as_u64).unwrap_or(0) as usize,
                    id: payload
                        .pointer("/content_block/id")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    name: payload
                        .pointer("/content_block/name")
                        .and_then(Value::as_str)
                        .map(str::to_owned),
                    arguments: String::new(),
                }));
            }
        }
        Some("content_block_delta") => {
            match payload.pointer("/delta/type").and_then(Value::as_str) {
                Some("text_delta") => {
                    if let Some(text) = payload
                        .pointer("/delta/text")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        events.push(UniEvent::TextDelta(text.to_owned()));
                    }
                }
                Some("thinking_delta") => {
                    if let Some(text) = payload
                        .pointer("/delta/thinking")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                    {
                        events.push(UniEvent::ThinkingDelta(text.to_owned()));
                    }
                }
                Some("input_json_delta") => {
                    events.push(UniEvent::ToolCallDelta(ToolCallDelta {
                        index: payload.get("index").and_then(Value::as_u64).unwrap_or(0) as usize,
                        id: None,
                        name: None,
                        arguments: payload
                            .pointer("/delta/partial_json")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned(),
                    }));
                }
                _ => {}
            }
        }
        Some("message_delta") => {
            if let Some(stop) = payload
                .pointer("/delta/stop_reason")
                .and_then(Value::as_str)
            {
                *finish = map_stop_reason(Some(stop));
            }
            if let Some(output) = payload
                .pointer("/usage/output_tokens")
                .and_then(Value::as_u64)
            {
                usage.output = Some(output);
            }
        }
        _ => {}
    }
    events
}

// ---------------------------------------------------------------------------
// Trait implementations
// ---------------------------------------------------------------------------

impl Chat for Anthropic {
    async fn chat(
        &self,
        req: &ChatRequest,
        default_model: Option<&ModelId>,
    ) -> Result<ChatResponse, UniError> {
        let model = resolve_model(req.model.as_ref(), default_model);
        let body = build_body(req, model.as_deref(), false);
        let response = self
            .request(&self.url("/v1/messages"))
            .json(&body)
            .send()
            .await
            .map_transport(Anthropic::NAME)?;
        let response = check_status(Anthropic::NAME, response, model.as_deref()).await?;
        let value: Value = response.json().await.map_err(|e| UniError::Decode {
            provider: Anthropic::NAME,
            message: e.to_string(),
        })?;
        parse_message_response(value)
    }

    fn chat_stream(&self, req: &ChatRequest, default_model: Option<&ModelId>) -> UniStream {
        let url = self.url("/v1/messages");
        let http = self.http.clone();
        let api_key = self.api_key.clone();
        let default_model = default_model.cloned();
        // The stream is boxed and must outlive the call, so it owns a
        // cloned request; the body is built inside the stream from it.
        let req = req.clone();
        let model = req.model.clone();
        Box::pin(try_stream! {
            let model = resolve_model(model.as_ref(), default_model.as_ref());
            let body = build_body(&req, model.as_deref(), true);
            let req = http
                .post(&url)
                .header("anthropic-version", ANTHROPIC_VERSION);
            let response = api_key_header(req, "x-api-key", api_key.as_deref())
                .json(&body)
                .send()
                .await
                .map_transport(Anthropic::NAME)?;
            let response = check_status(Anthropic::NAME, response, model.as_deref()).await?;
            let mut finish: Option<FinishReason> = None;
            let mut usage = StreamUsage::default();
            let mut payloads = Box::pin(sse_payloads(Anthropic::NAME, response.bytes_stream()));
            while let Some(payload) = payloads.as_mut().next().await {
                let payload = payload?;
                if payload == "[DONE]" {
                    break;
                }
                let Ok(value) = serde_json::from_str::<Value>(&payload) else {
                    continue;
                };
                // Mid-stream `error` events (e.g. `overloaded_error`) must not
                // pass off as a successful partial answer.
                if value.get("type").and_then(Value::as_str) == Some("error") {
                    let message = value
                        .pointer("/error/message")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown stream error");
                    return Err(UniError::Decode {
                        provider: Anthropic::NAME,
                        message: format!("stream error: {message}")
                    })?;
                }
                for event in parse_stream_event(&value, &mut finish, &mut usage) {
                    yield event;
                }
            }
            if let (Some(input), Some(output)) = (usage.input, usage.output) {
                yield UniEvent::Usage(Usage { input_tokens: input, output_tokens: output });
            }
            yield UniEvent::Done(finish);
        })
    }
}

impl Generate for Anthropic {
    /// Anthropic has no generate endpoint; a single user message is used.
    async fn generate(
        &self,
        req: &GenerateRequest,
        default_model: Option<&ModelId>,
    ) -> Result<GenerateResponse, UniError> {
        let model = resolve_model(req.model.as_ref(), default_model);
        let mut messages = Vec::new();
        if let Some(system) = &req.system {
            messages.push(Message::system(system.clone()));
        }
        messages.push(Message::user(req.prompt.clone()));
        let chat_req = ChatRequest {
            model,
            messages,
            tools: Vec::new(),
            json_schema: req.json_schema.clone(),
            temperature: req.temperature,
            top_p: req.top_p,
            max_tokens: req.max_tokens,
            max_context: req.max_context,
            extra: req.extra.clone(),
        };
        // The chat request already carries the resolved model.
        self.chat(&chat_req, None)
            .await
            .map(GenerateResponse::from_chat_response)
    }
}

impl Models for Anthropic {
    async fn models(&self) -> Result<Vec<ModelInfo>, UniError> {
        let mut models = Vec::new();
        let mut after_id: Option<String> = None;
        // Paginate with `after_id` until the API reports the last page.
        loop {
            let url = after_id.as_ref().map_or_else(
                || format!("{}?limit=1000", self.url("/v1/models")),
                |id| format!("{}?limit=1000&after_id={id}", self.url("/v1/models")),
            );
            let req = self
                .http
                .get(&url)
                .header("anthropic-version", ANTHROPIC_VERSION);
            let response = api_key_header(req, "x-api-key", self.api_key.as_deref())
                .send()
                .await
                .map_transport(Anthropic::NAME)?;
            let response = check_status(Anthropic::NAME, response, None).await?;
            let value: Value = response.json().await.map_err(|e| UniError::Decode {
                provider: Anthropic::NAME,
                message: e.to_string(),
            })?;
            let has_more = value
                .get("has_more")
                .and_then(Value::as_bool)
                .unwrap_or(false);
            let last_id = value
                .get("last_id")
                .and_then(Value::as_str)
                .map(str::to_owned);
            models.extend(
                value
                    .get("data")
                    .and_then(Value::as_array)
                    .map(|items| {
                        items
                            .iter()
                            .filter_map(|item| {
                                item.get("id")
                                    .and_then(Value::as_str)
                                    .map(|id| ModelInfo { id: id.to_owned() })
                            })
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default(),
            );
            match (has_more, last_id) {
                (true, Some(id)) => after_id = Some(id),
                _ => break,
            }
        }
        Ok(models)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lifts_system_and_maps_tool_results() {
        let messages = vec![
            Message::system("be nice"),
            Message::user("weather?"),
            Message::assistant("").push(ContentPart::ToolCall(ToolCall {
                id: "tu_1".to_owned(),
                name: "weather".to_owned(),
                arguments: json!({"city": "Moscow"}),
            })),
            Message::tool_result("tu_1", "sunny"),
        ];
        let (system, wire) = messages_to_wire(&messages);
        assert_eq!(system.as_deref(), Some("be nice"));
        assert_eq!(wire.len(), 3);
        assert_eq!(wire[1]["role"], "assistant");
        assert_eq!(wire[1]["content"][0]["type"], "tool_use");
        assert_eq!(wire[2]["role"], "user");
        assert_eq!(wire[2]["content"][0]["type"], "tool_result");
        assert_eq!(wire[2]["content"][0]["tool_use_id"], "tu_1");
    }

    #[test]
    fn parses_message_response() {
        let value = json!({
            "id": "msg_1",
            "model": "claude-sonnet-4-5",
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "hmm"},
                {"type": "text", "text": "hello"},
                {"type": "tool_use", "id": "tu_1", "name": "f", "input": {"x": 1}}
            ],
            "stop_reason": "tool_use",
            "usage": {"input_tokens": 10, "output_tokens": 5}
        });
        let response = parse_message_response(value).unwrap();
        assert_eq!(response.text(), "hello");
        assert_eq!(response.reasoning.as_deref(), Some("hmm"));
        assert_eq!(response.tool_calls[0].id, "tu_1");
        assert_eq!(response.finish_reason, Some(FinishReason::ToolCalls));
    }

    #[test]
    fn parses_stream_events() {
        let mut finish = None;
        let mut usage = StreamUsage::default();
        let events = parse_stream_event(
            &json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "hi"}}),
            &mut finish,
            &mut usage,
        );
        assert!(matches!(&events[0], UniEvent::TextDelta(t) if t == "hi"));
    }
}
