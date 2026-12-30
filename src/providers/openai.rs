//! Native `OpenAI` adapter (Chat Completions, Responses, embeddings, models).

use crate::{
    Chat, ChatRequest, ChatResponse, ContentPart, Embedding, Embeddings, EmbeddingsRequest,
    FinishReason, Generate, GenerateRequest, GenerateResponse, ImageSource, Message, ModelId,
    ModelInfo, Models, Provider, Role, ToolCall, ToolCallDelta, ToolDefinition, UniClient,
    UniError, UniEvent, UniStream, Usage,
    providers::{
        TransportResult as _, bearer_auth, check_status, get_json, insert_model, merge_extra,
        post_json, resolve_model, sse::sse_payloads,
    },
};
use async_stream::try_stream;
use futures_util::StreamExt;
use serde_json::{Map, Value, json};

const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

/// The `OpenAI` provider.
#[derive(Debug, Clone)]
pub struct OpenAi {
    http: reqwest::Client,
    api_key: Option<String>,
    base_url: String,
}

impl Provider for OpenAi {
    const NAME: &'static str = "openai";
}

/// Builder for [`OpenAi`].
#[derive(Debug, Clone)]
pub struct OpenAiBuilder {
    api_key: Option<String>,
    base_url: Option<String>,
    default_model: Option<ModelId>,
    retry: usize,
}

impl Default for OpenAiBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl OpenAiBuilder {
    /// Creates a builder. The API key is optional — OpenAI-compatible
    /// gateways and local servers may need no authentication; set one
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

    /// Overrides the base URL (e.g. for an OpenAI-compatible gateway).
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
    ///
    /// # Panics
    ///
    /// Panics if a configured API key is not a valid HTTP header value.
    #[must_use]
    pub fn build(self) -> UniClient<OpenAi> {
        let Self {
            api_key,
            base_url,
            default_model,
            retry,
        } = self;
        // The API key travels as a default header so that both the shared
        // `post_json`/`get_json` helpers and streaming sends are authenticated.
        let mut headers = reqwest::header::HeaderMap::new();
        if let Some(api_key) = &api_key {
            headers.insert(
                reqwest::header::AUTHORIZATION,
                reqwest::header::HeaderValue::from_str(&format!("Bearer {api_key}"))
                    .expect("API key is valid header value"),
            );
        }
        let http = reqwest::Client::builder()
            .default_headers(headers)
            .build()
            .expect("reqwest client builds");
        UniClient::new(
            OpenAi {
                http,
                api_key,
                base_url: base_url.unwrap_or_else(|| DEFAULT_BASE_URL.to_owned()),
            },
            default_model,
            retry,
        )
    }
}

impl OpenAi {
    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base_url.trim_end_matches('/'), path)
    }
}

// ---------------------------------------------------------------------------
// Request mapping
// ---------------------------------------------------------------------------

fn image_url(source: &ImageSource) -> String {
    match source {
        ImageSource::Url(url) => url.clone(),
        ImageSource::Base64 { media_type, data } => {
            format!("data:{media_type};base64,{data}")
        }
    }
}

/// Maps a content part to an `OpenAI` content object, if the kind applies.
fn content_part_to_wire(part: &ContentPart) -> Option<Value> {
    match part {
        ContentPart::Text(text) => Some(json!({"type": "text", "text": text})),
        ContentPart::Image(source) => Some(json!({
            "type": "image_url",
            "image_url": {"url": image_url(source)}
        })),
        ContentPart::ToolCall(_) | ContentPart::ToolResult(_) => None,
    }
}

/// Maps unified messages to `OpenAI` chat-completions message objects.
///
/// Tool results become separate `role: "tool"` messages; assistant tool
/// calls become a `tool_calls` array on the assistant message.
pub(crate) fn messages_to_wire(messages: &[Message]) -> Vec<Value> {
    let mut out = Vec::new();
    for message in messages {
        let content: Vec<Value> = message
            .content
            .iter()
            .filter_map(content_part_to_wire)
            .collect();
        let tool_calls: Vec<Value> = message
            .content
            .iter()
            .filter_map(|part| {
                if let ContentPart::ToolCall(call) = part {
                    Some(json!({
                        "id": call.id,
                        "type": "function",
                        "function": {"name": call.name, "arguments": call.arguments.to_string()}
                    }))
                } else {
                    None
                }
            })
            .collect();
        match message.role {
            Role::System | Role::User => {
                let mut object = json!({"role": message.role.as_str(), "content": content});
                if let Some(map) = object.as_object_mut() {
                    map.extend(
                        message
                            .extra
                            .iter()
                            .filter(|(k, _)| k.as_str() != "content")
                            .map(|(k, v)| (k.clone(), v.clone())),
                    );
                }
                out.push(object);
            }
            Role::Assistant => {
                let mut object = json!({
                    "role": "assistant",
                    "content": if content.is_empty() && tool_calls.is_empty() {
                        Value::Null
                    } else {
                        Value::Array(content)
                    }
                });
                let map = object.as_object_mut().expect("json object");
                map.extend(message.extra.clone());
                if !tool_calls.is_empty() {
                    map.insert("tool_calls".to_owned(), Value::Array(tool_calls));
                }
                if let Some(reasoning) = &message.reasoning {
                    // DeepSeek-compatible gateways expect `reasoning_content`
                    // when thinking is replayed across turns; OpenAI ignores
                    // unknown fields on assistant messages.
                    map.insert("reasoning_content".to_owned(), json!(reasoning));
                }
                out.push(object);
            }
            Role::Tool => {
                for part in &message.content {
                    if let ContentPart::ToolResult(result) = part {
                        let text: String = result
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
                        out.push(json!({
                            "role": "tool",
                            "tool_call_id": result.call_id,
                            "content": text
                        }));
                    }
                }
            }
        }
    }
    out
}

pub(crate) fn tools_to_wire(tools: &[ToolDefinition]) -> Value {
    Value::Array(
        tools
            .iter()
            .map(|tool| {
                json!({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters
                    }
                })
            })
            .collect(),
    )
}

/// Adds request-level fields, without overriding explicitly set ones.
pub(crate) fn insert_if_absent(body: &mut Value, key: &str, value: Value) {
    if let Some(map) = body.as_object_mut() {
        map.entry(key.to_owned()).or_insert(value);
    }
}

// ---------------------------------------------------------------------------
// Response mapping
// ---------------------------------------------------------------------------

pub(crate) fn map_finish_reason(reason: Option<&str>) -> Option<FinishReason> {
    Some(match reason? {
        // `stop` — chat completions; `completed` — Responses API.
        "stop" | "completed" => FinishReason::Stop,
        "tool_calls" | "function_call" => FinishReason::ToolCalls,
        // `length` — chat completions; `incomplete` — Responses API.
        "length" | "incomplete" => FinishReason::Length,
        "content_filter" => FinishReason::ContentFilter,
        other => FinishReason::Other(other.to_owned()),
    })
}

pub(crate) fn parse_usage(value: &Value) -> Option<Usage> {
    Some(Usage {
        input_tokens: value.get("prompt_tokens")?.as_u64()?,
        output_tokens: value.get("completion_tokens")?.as_u64()?,
    })
}

/// Parses a Chat Completions response.
pub(crate) fn parse_chat_response(value: Value) -> Result<ChatResponse, UniError> {
    let provider = OpenAi::NAME;
    let choice = value
        .pointer("/choices/0")
        .ok_or_else(|| UniError::Decode {
            provider,
            message: "missing choices[0]".to_owned(),
        })?;
    let message = choice.get("message").ok_or_else(|| UniError::Decode {
        provider,
        message: "missing message".to_owned(),
    })?;

    let mut content = Vec::new();
    match message.get("content") {
        Some(Value::String(text)) if !text.is_empty() => {
            content.push(ContentPart::Text(text.clone()));
        }
        Some(Value::Array(parts)) => {
            for part in parts {
                if let Some(text) = part.get("text").and_then(Value::as_str) {
                    content.push(ContentPart::Text(text.to_owned()));
                }
            }
        }
        _ => {}
    }

    let tool_calls: Vec<ToolCall> = message
        .get("tool_calls")
        .and_then(Value::as_array)
        .map(|calls| {
            calls
                .iter()
                .filter_map(|call| {
                    let id = call.get("id")?.as_str()?.to_owned();
                    let function = call.get("function")?;
                    let name = function.get("name")?.as_str()?.to_owned();
                    let arguments = function
                        .get("arguments")
                        .and_then(Value::as_str)
                        .and_then(|s| serde_json::from_str::<Value>(s).ok())
                        .unwrap_or(Value::Null);
                    Some(ToolCall {
                        id,
                        name,
                        arguments,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let reasoning = message
        .get("reasoning_content")
        .or_else(|| message.get("reasoning"))
        .and_then(Value::as_str)
        .map(str::to_owned);

    let mut extra = Map::new();
    if let Some(object) = value.as_object() {
        for key in [
            "id",
            "created",
            "model",
            "system_fingerprint",
            "service_tier",
            "object",
        ] {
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
        reasoning,
        tool_calls,
        finish_reason: map_finish_reason(choice.get("finish_reason").and_then(Value::as_str)),
        usage: value.get("usage").and_then(parse_usage),
        extra,
        raw: value,
    })
}

/// Parses one Chat Completions stream payload into events.
pub(crate) fn parse_stream_payload(
    payload: &str,
    finish: &mut Option<FinishReason>,
) -> Vec<UniEvent> {
    let Ok(value) = serde_json::from_str::<Value>(payload) else {
        return Vec::new();
    };
    let mut events = Vec::new();

    if let Some(choice) = value.pointer("/choices/0") {
        if let Some(delta) = choice.get("delta") {
            if let Some(text) = delta.get("content").and_then(Value::as_str)
                && !text.is_empty()
            {
                events.push(UniEvent::TextDelta(text.to_owned()));
            }
            if let Some(reasoning) = delta
                .get("reasoning_content")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
            {
                events.push(UniEvent::ThinkingDelta(reasoning.to_owned()));
            }
            if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
                for call in calls {
                    let index = call.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                    let function = call.get("function").unwrap_or(&Value::Null);
                    events.push(UniEvent::ToolCallDelta(ToolCallDelta {
                        index,
                        id: call.get("id").and_then(Value::as_str).map(str::to_owned),
                        name: function
                            .get("name")
                            .and_then(Value::as_str)
                            .map(str::to_owned),
                        arguments: function
                            .get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned(),
                    }));
                }
            }
        }
        if let Some(reason) = map_finish_reason(choice.get("finish_reason").and_then(Value::as_str))
        {
            *finish = Some(reason);
        }
    }

    if let Some(usage) = value.get("usage").and_then(parse_usage) {
        events.push(UniEvent::Usage(usage));
    }
    events
}

// ---------------------------------------------------------------------------
// Trait implementations
// ---------------------------------------------------------------------------

impl Chat for OpenAi {
    async fn chat(
        &self,
        req: &ChatRequest,
        default_model: Option<&ModelId>,
    ) -> Result<ChatResponse, UniError> {
        let model = resolve_model(req.model.as_ref(), default_model);
        let mut body = json!({
            "messages": messages_to_wire(&req.messages),
            "stream": false
        });
        insert_model(&mut body, model.as_deref());
        if !req.tools.is_empty() {
            insert_if_absent(&mut body, "tools", tools_to_wire(&req.tools));
        }
        if let Some(schema) = &req.json_schema {
            insert_if_absent(
                &mut body,
                "response_format",
                json!({"type": "json_schema", "json_schema": {"name": "response", "strict": true, "schema": schema}}),
            );
        }
        if let Some(temperature) = req.temperature {
            insert_if_absent(&mut body, "temperature", json!(temperature));
        }
        if let Some(top_p) = req.top_p {
            insert_if_absent(&mut body, "top_p", json!(top_p));
        }
        if let Some(max_tokens) = req.max_tokens {
            insert_if_absent(&mut body, "max_completion_tokens", json!(max_tokens));
        }
        merge_extra(&mut body, &req.extra);

        let value = post_json(
            OpenAi::NAME,
            &self.http,
            &self.url("/chat/completions"),
            &body,
            model.as_deref(),
        )
        .await?;
        parse_chat_response(value)
    }

    fn chat_stream(&self, req: &ChatRequest, default_model: Option<&ModelId>) -> UniStream {
        let http = self.http.clone();
        let api_key = self.api_key.clone();
        let url = self.url("/chat/completions");
        let default_model = default_model.cloned();
        // The stream is boxed and must outlive the call, so it owns a
        // cloned request; the body is built inside the stream from it.
        let req = req.clone();
        let model = req.model.clone();
        Box::pin(try_stream! {
            let model = resolve_model(model.as_ref(), default_model.as_ref());
            let mut body = json!({
                "messages": messages_to_wire(&req.messages),
                "stream": true,
                "stream_options": {"include_usage": true}
            });
            insert_model(&mut body, model.as_deref());
            if !req.tools.is_empty() {
                insert_if_absent(&mut body, "tools", tools_to_wire(&req.tools));
            }
            if let Some(schema) = &req.json_schema {
                insert_if_absent(
                    &mut body,
                    "response_format",
                    json!({"type": "json_schema", "json_schema": {"name": "response", "strict": true, "schema": schema}})
                );
            }
            if let Some(temperature) = req.temperature {
                insert_if_absent(&mut body, "temperature", json!(temperature));
            }
            if let Some(top_p) = req.top_p {
                insert_if_absent(&mut body, "top_p", json!(top_p));
            }
            if let Some(max_tokens) = req.max_tokens {
                insert_if_absent(&mut body, "max_completion_tokens", json!(max_tokens));
            }
            merge_extra(&mut body, &req.extra);

            let request = bearer_auth(http.post(&url), api_key.as_deref());
            let response = request
                .json(&body)
                .send()
                .await
                .map_transport(OpenAi::NAME)?;
            let response = check_status(OpenAi::NAME, response, model.as_deref()).await?;
            let mut finish: Option<FinishReason> = None;
            let mut payloads = Box::pin(sse_payloads(OpenAi::NAME, response.bytes_stream()));
            while let Some(payload) = payloads.as_mut().next().await {
                let payload = payload?;
                if payload == "[DONE]" {
                    break;
                }
                for event in parse_stream_payload(&payload, &mut finish) {
                    yield event;
                }
            }
            yield UniEvent::Done(finish);
        })
    }
}

impl Generate for OpenAi {
    /// Uses the Responses API (`POST /responses`).
    async fn generate(
        &self,
        req: &GenerateRequest,
        default_model: Option<&ModelId>,
    ) -> Result<GenerateResponse, UniError> {
        let model = resolve_model(req.model.as_ref(), default_model);
        let mut body = json!({
            "input": req.prompt
        });
        insert_model(&mut body, model.as_deref());
        if let Some(system) = &req.system {
            insert_if_absent(&mut body, "instructions", json!(system));
        }
        if let Some(schema) = &req.json_schema {
            insert_if_absent(
                &mut body,
                "text",
                json!({"format": {"type": "json_schema", "name": "response", "strict": true, "schema": schema}}),
            );
        }
        if let Some(temperature) = req.temperature {
            insert_if_absent(&mut body, "temperature", json!(temperature));
        }
        if let Some(top_p) = req.top_p {
            insert_if_absent(&mut body, "top_p", json!(top_p));
        }
        if let Some(max_tokens) = req.max_tokens {
            insert_if_absent(&mut body, "max_output_tokens", json!(max_tokens));
        }
        merge_extra(&mut body, &req.extra);

        let value = post_json(
            OpenAi::NAME,
            &self.http,
            &self.url("/responses"),
            &body,
            model.as_deref(),
        )
        .await?;
        Ok(parse_responses(value))
    }
}

/// Parses a Responses API response.
fn parse_responses(value: Value) -> GenerateResponse {
    let mut content = String::new();
    let mut reasoning: Option<String> = None;
    let mut tool_calls = Vec::new();
    if let Some(outputs) = value.get("output").and_then(Value::as_array) {
        for output in outputs {
            match output.get("type").and_then(Value::as_str) {
                // Reasoning summary items carry text under `summary`, not
                // under `content`; they must not leak into the answer.
                Some("reasoning") => {
                    if let Some(parts) = output.get("summary").and_then(Value::as_array) {
                        let text: String = parts
                            .iter()
                            .filter_map(|part| part.get("text").and_then(Value::as_str))
                            .collect();
                        if !text.is_empty() {
                            reasoning.get_or_insert_with(String::new).push_str(&text);
                        }
                    }
                }
                Some("function_call") => {
                    tool_calls.push(ToolCall {
                        id: output
                            .get("call_id")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned(),
                        name: output
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_owned(),
                        arguments: output
                            .get("arguments")
                            .and_then(Value::as_str)
                            .and_then(|raw| serde_json::from_str::<Value>(raw).ok())
                            .unwrap_or_else(|| Value::Object(Map::new())),
                    });
                }
                _ => {
                    if let Some(parts) = output.get("content").and_then(Value::as_array) {
                        for part in parts {
                            if let Some(text) = part.get("text").and_then(Value::as_str) {
                                content.push_str(text);
                            }
                        }
                    }
                }
            }
        }
    }
    let mut extra = Map::new();
    if let Some(object) = value.as_object() {
        for key in ["id", "created", "model", "status", "incomplete_details"] {
            if let Some(v) = object.get(key) {
                extra.insert(key.to_owned(), v.clone());
            }
        }
    }

    GenerateResponse {
        model: value
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .into(),
        content,
        reasoning,
        tool_calls,
        finish_reason: value
            .get("status")
            .and_then(Value::as_str)
            .and_then(|reason| map_finish_reason(Some(reason))),
        usage: value.get("usage").and_then(|usage| {
            Some(Usage {
                input_tokens: usage.get("input_tokens")?.as_u64()?,
                output_tokens: usage.get("output_tokens")?.as_u64()?,
            })
        }),
        extra,
        raw: value,
    }
}

impl Embeddings for OpenAi {
    async fn embeddings(
        &self,
        req: &EmbeddingsRequest,
        default_model: Option<&ModelId>,
    ) -> Result<Vec<Embedding>, UniError> {
        let model = resolve_model(req.model.as_ref(), default_model);
        let inputs: Vec<&str> = req.inputs.iter().map(String::as_str).collect();
        let mut body = json!({"input": inputs});
        insert_model(&mut body, model.as_deref());
        merge_extra(&mut body, &req.extra);

        let value = post_json(
            OpenAi::NAME,
            &self.http,
            &self.url("/embeddings"),
            &body,
            model.as_deref(),
        )
        .await?;
        let mut items: Vec<Embedding> = value
            .get("data")
            .and_then(Value::as_array)
            .map(|data| {
                data.iter()
                    .filter_map(|item| {
                        let index = item.get("index")?.as_u64()? as usize;
                        let vector = item
                            .get("embedding")?
                            .as_array()?
                            .iter()
                            .filter_map(Value::as_f64)
                            .map(|f| f as f32)
                            .collect();
                        Some(Embedding { index, vector })
                    })
                    .collect()
            })
            .unwrap_or_default();
        items.sort_by_key(|embedding| embedding.index);
        Ok(items)
    }
}

impl Models for OpenAi {
    async fn models(&self) -> Result<Vec<ModelInfo>, UniError> {
        let value = get_json(OpenAi::NAME, &self.http, &self.url("/models")).await?;
        Ok(value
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
                    .collect()
            })
            .unwrap_or_default())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn messages_expand_tool_calls_and_results() {
        let messages = vec![
            Message::system("be nice"),
            Message::user("weather?"),
            Message::assistant("calling").push(ContentPart::ToolCall(ToolCall {
                id: "call_1".to_owned(),
                name: "weather".to_owned(),
                arguments: json!({"city": "Moscow"}),
            })),
            Message::tool_result("call_1", "sunny"),
        ];
        let wire = messages_to_wire(&messages);
        assert_eq!(wire.len(), 4);
        assert_eq!(wire[0]["role"], "system");
        assert_eq!(wire[2]["tool_calls"][0]["function"]["name"], "weather");
        assert_eq!(wire[3]["role"], "tool");
        assert_eq!(wire[3]["tool_call_id"], "call_1");
    }

    #[test]
    fn parses_chat_response() {
        let value = json!({
            "model": "gpt-4o",
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "hello",
                    "tool_calls": [{
                        "id": "c1",
                        "type": "function",
                        "function": {"name": "f", "arguments": "{\"x\":1}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5}
        });
        let response = parse_chat_response(value).unwrap();
        assert_eq!(response.text(), "hello");
        assert_eq!(response.tool_calls[0].name, "f");
        assert_eq!(response.tool_calls[0].arguments, json!({"x": 1}));
        assert_eq!(response.finish_reason, Some(FinishReason::ToolCalls));
        assert_eq!(
            response.usage,
            Some(Usage {
                input_tokens: 10,
                output_tokens: 5
            })
        );
    }

    #[test]
    fn parses_stream_deltas() {
        let payload = json!({
            "choices": [{
                "delta": {
                    "content": "hi",
                    "tool_calls": [{
                        "index": 0,
                        "id": "c1",
                        "function": {"name": "f", "arguments": "{\"a\":"}
                    }]
                },
                "finish_reason": null
            }],
            "usage": {"prompt_tokens": 1, "completion_tokens": 2}
        })
        .to_string();
        let mut finish = None;
        let events = parse_stream_payload(&payload, &mut finish);
        assert_eq!(events.len(), 3);
        assert!(matches!(&events[0], UniEvent::TextDelta(t) if t == "hi"));
        assert!(matches!(&events[2], UniEvent::Usage(u) if u.input_tokens == 1));
        assert_eq!(finish, None);
    }
}
