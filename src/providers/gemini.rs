//! Gemini adapter (Generative Language API v1beta).
//!
//! Endpoints: `models/{model}:generateContent`,
//! `models/{model}:streamGenerateContent?alt=sse`,
//! `models/{model}:batchEmbedContents`, `models`. Authentication is the
//! `x-goog-api-key` header. Embeddings are supported; there is no
//! separate generate endpoint (generation goes through generateContent).

use async_stream::try_stream;
use futures_util::StreamExt;
use serde_json::{Map, Value, json};

use crate::{
    Chat, ChatRequest, ChatResponse, ContentPart, Embedding, Embeddings, EmbeddingsRequest,
    FinishReason, Generate, GenerateRequest, GenerateResponse, ImageSource, Message, ModelId,
    ModelInfo, Models, Provider, Role, ToolCall, ToolCallDelta, ToolDefinition, UniClient,
    UniError, UniEvent, UniStream, Usage,
    providers::{
        TransportResult as _, api_key_header, check_status, merge_extra, resolve_model,
        sse::sse_payloads,
    },
};

const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// The Gemini provider.
#[derive(Debug, Clone)]
pub struct Gemini {
    http: reqwest::Client,
    api_key: Option<String>,
    base_url: String,
}

impl Provider for Gemini {
    const NAME: &'static str = "gemini";
}

/// Builder for [`Gemini`].
#[derive(Debug, Clone)]
pub struct GeminiBuilder {
    api_key: Option<String>,
    base_url: Option<String>,
    default_model: Option<ModelId>,
    retry: usize,
}

impl Default for GeminiBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl GeminiBuilder {
    /// Creates a builder. The API key is optional — proxies and local
    /// servers may need no authentication; set one with
    /// [`api_key`](Self::api_key) when required.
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

    /// Overrides the base URL (e.g. for a proxy).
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
    pub fn build(self) -> UniClient<Gemini> {
        let Self {
            api_key,
            base_url,
            default_model,
            retry,
        } = self;
        UniClient::new(
            Gemini {
                http: reqwest::Client::new(),
                api_key,
                base_url: base_url.unwrap_or_else(|| DEFAULT_BASE_URL.to_owned()),
            },
            default_model,
            retry,
        )
    }
}

impl Gemini {
    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base_url.trim_end_matches('/'), path)
    }

    fn content_url(&self, model: Option<&str>, method: &str, sse: bool) -> String {
        // A missing model produces a `models/:method` URL; the server
        // rejects it (Gemini has no server-side default).
        let mut url = self.url(&format!("/models/{}:{method}", model.unwrap_or_default()));
        if sse {
            url.push_str("?alt=sse");
        }
        url
    }

    fn request(&self, url: &str) -> reqwest::RequestBuilder {
        api_key_header(
            self.http.post(url),
            "x-goog-api-key",
            self.api_key.as_deref(),
        )
    }
}

// ---------------------------------------------------------------------------
// Request mapping
// ---------------------------------------------------------------------------

fn image_source_to_wire(source: &ImageSource) -> Value {
    match source {
        ImageSource::Base64 { media_type, data } => json!({
            "inline_data": {"mime_type": media_type, "data": data}
        }),
        ImageSource::Url(url) => json!({"file_data": {"file_uri": url}}),
    }
}

fn content_part_to_wire(part: &ContentPart) -> Option<Value> {
    match part {
        ContentPart::Text(text) if !text.is_empty() => Some(json!({"text": text})),
        ContentPart::Text(_) => None,
        ContentPart::Image(source) => Some(image_source_to_wire(source)),
        ContentPart::ToolCall(call) => Some(json!({
            "functionCall": {"name": call.name, "args": call.arguments}
        })),
        ContentPart::ToolResult(result) => Some(json!({
            "functionResponse": {
                "name": result.name.as_deref().unwrap_or(&result.call_id),
                "response": {
                    "output": result
                        .content
                        .iter()
                        .filter_map(|c| {
                            if let ContentPart::Text(t) = c {
                                Some(t.as_str())
                            } else {
                                None
                            }
                        })
                        .collect::<String>()
                }
            }
        })),
    }
}

/// Maps unified messages to Gemini `contents`.
///
/// System messages are lifted to `systemInstruction`; tool calls and
/// results ride along as `functionCall`/`functionResponse` parts.
fn messages_to_wire(messages: &[Message]) -> (Option<Value>, Vec<Value>) {
    let mut system_parts = Vec::new();
    let mut contents = Vec::new();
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
            role => {
                let parts: Vec<Value> = message
                    .content
                    .iter()
                    .filter_map(content_part_to_wire)
                    .collect();
                let gemini_role = match role {
                    Role::Assistant => "model",
                    _ => "user",
                };
                contents.push(json!({"role": gemini_role, "parts": parts}));
            }
        }
    }
    let system_instruction = if system_parts.is_empty() {
        None
    } else {
        Some(json!({"parts": [{"text": system_parts.join("\n\n")}]}))
    };
    (system_instruction, contents)
}

fn tools_to_wire(tools: &[ToolDefinition]) -> Value {
    json!({"functionDeclarations": tools.iter().map(|tool| {
        json!({
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.parameters
        })
    }).collect::<Vec<_>>()})
}

fn generation_config(req: &ChatRequest) -> Value {
    let mut config = json!({});
    let map = config.as_object_mut().expect("json object");
    if let Some(temperature) = req.temperature {
        map.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(top_p) = req.top_p {
        map.insert("topP".to_owned(), json!(top_p));
    }
    if let Some(max_tokens) = req.max_tokens {
        map.insert("maxOutputTokens".to_owned(), json!(max_tokens));
    }
    if let Some(schema) = &req.json_schema {
        // The MIME type is required next to the schema; otherwise the API
        // keeps `text/plain` and the schema is ignored.
        map.insert("responseMimeType".to_owned(), json!("application/json"));
        map.insert("responseSchema".to_owned(), schema.clone());
    }
    config
}

fn build_body(req: &ChatRequest) -> Value {
    let (system_instruction, contents) = messages_to_wire(&req.messages);
    let mut body = json!({"contents": contents});
    let map = body.as_object_mut().expect("json object");
    if let Some(system) = system_instruction {
        map.insert("systemInstruction".to_owned(), system);
    }
    if !req.tools.is_empty() {
        map.insert("tools".to_owned(), tools_to_wire(&req.tools));
    }
    let config = generation_config(req);
    if !config.as_object().is_some_and(serde_json::Map::is_empty) {
        map.insert("generationConfig".to_owned(), config);
    }
    merge_extra(&mut body, &req.extra);
    body
}

// ---------------------------------------------------------------------------
// Response mapping
// ---------------------------------------------------------------------------

fn map_finish_reason(reason: Option<&str>) -> Option<FinishReason> {
    Some(match reason? {
        "STOP" => FinishReason::Stop,
        "MAX_TOKENS" => FinishReason::Length,
        "SAFETY" | "PROHIBITED_CONTENT" => FinishReason::ContentFilter,
        other => FinishReason::Other(other.to_owned()),
    })
}

/// Parsed candidate shared by the chat and generate response shapes.
struct ParsedContent {
    parts: Vec<ContentPart>,
    reasoning: Option<String>,
    tool_calls: Vec<ToolCall>,
    finish_reason: Option<FinishReason>,
    usage: Option<Usage>,
    extra: Map<String, Value>,
    model: ModelId,
}

/// Parses a generateContent response body into the shared parts.
fn parse_content(value: &Value) -> Result<ParsedContent, UniError> {
    let provider = Gemini::NAME;
    let mut extra = serde_json::Map::new();
    if let Some(object) = value.as_object() {
        for key in ["modelVersion", "responseId"] {
            if let Some(v) = object.get(key) {
                extra.insert(key.to_owned(), v.clone());
            }
        }
    }
    let model: ModelId = value
        .get("modelVersion")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .into();

    let Some(candidate) = value.pointer("/candidates/0") else {
        // A blocked prompt produces no candidates at all; report it as a
        // content-filtered empty answer instead of a decode error.
        if value.get("promptFeedback").is_some() {
            return Ok(ParsedContent {
                parts: Vec::new(),
                reasoning: None,
                tool_calls: Vec::new(),
                finish_reason: Some(FinishReason::ContentFilter),
                usage: None,
                extra,
                model,
            });
        }
        return Err(UniError::Decode {
            provider,
            message: "missing candidates[0]".to_owned(),
        });
    };
    let parts = candidate
        .pointer("/content/parts")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let mut content = Vec::new();
    let mut reasoning_parts = Vec::new();
    let mut tool_calls = Vec::new();
    for part in &parts {
        if part.get("thought").and_then(Value::as_bool) == Some(true) {
            if let Some(text) = part.get("text").and_then(Value::as_str) {
                reasoning_parts.push(text.to_owned());
            }
            continue;
        }
        if let Some(text) = part.get("text").and_then(Value::as_str) {
            content.push(ContentPart::Text(text.to_owned()));
        }
        if let Some(call) = part.get("functionCall") {
            tool_calls.push(ToolCall {
                id: call
                    .get("id")
                    .and_then(Value::as_str)
                    .unwrap_or_else(|| call.get("name").and_then(Value::as_str).unwrap_or_default())
                    .to_owned(),
                name: call
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                arguments: call.get("args").cloned().unwrap_or(Value::Null),
            });
        }
    }

    Ok(ParsedContent {
        model,
        parts: content,
        reasoning: if reasoning_parts.is_empty() {
            None
        } else {
            Some(reasoning_parts.join(""))
        },
        tool_calls,
        finish_reason: map_finish_reason(candidate.get("finishReason").and_then(Value::as_str)),
        usage: value.get("usageMetadata").and_then(|usage| {
            Some(Usage {
                input_tokens: usage.get("promptTokenCount")?.as_u64()?,
                output_tokens: usage.get("candidatesTokenCount")?.as_u64()?,
            })
        }),
        extra,
    })
}
fn into_chat_response(parsed: ParsedContent, raw: Value) -> ChatResponse {
    let ParsedContent {
        parts,
        reasoning,
        tool_calls,
        finish_reason,
        usage,
        extra,
        model,
    } = parsed;
    ChatResponse {
        model,
        content: parts,
        reasoning,
        tool_calls,
        finish_reason,
        usage,
        extra,
        raw,
    }
}

/// Parses a generateContent response into a chat response.
fn parse_chat_response(value: Value) -> Result<ChatResponse, UniError> {
    let parsed = parse_content(&value)?;
    Ok(into_chat_response(parsed, value))
}

/// Parses a generateContent response into a generate response.
fn parse_generate_response(value: Value) -> Result<GenerateResponse, UniError> {
    let parsed = parse_content(&value)?;
    let content = parsed
        .parts
        .iter()
        .filter_map(|part| {
            if let ContentPart::Text(text) = part {
                Some(text.as_str())
            } else {
                None
            }
        })
        .collect::<String>();
    let ParsedContent {
        reasoning,
        tool_calls,
        finish_reason,
        usage,
        extra,
        model,
        ..
    } = parsed;
    Ok(GenerateResponse {
        model,
        content,
        reasoning,
        tool_calls,
        finish_reason,
        usage,
        extra,
        raw: value,
    })
}

/// Parses one streaming chunk into events.
fn parse_stream_chunk(
    chunk: &Value,
    finish: &mut Option<FinishReason>,
    tool_index: &mut usize,
) -> Vec<UniEvent> {
    let mut events = Vec::new();
    if let Some(candidate) = chunk.pointer("/candidates/0") {
        if let Some(parts) = candidate
            .pointer("/content/parts")
            .and_then(Value::as_array)
        {
            for part in parts {
                if part.get("thought").and_then(Value::as_bool) == Some(true) {
                    if let Some(text) = part
                        .get("text")
                        .and_then(Value::as_str)
                        .filter(|t| !t.is_empty())
                    {
                        events.push(UniEvent::ThinkingDelta(text.to_owned()));
                    }
                    continue;
                }
                if let Some(text) = part
                    .get("text")
                    .and_then(Value::as_str)
                    .filter(|t| !t.is_empty())
                {
                    events.push(UniEvent::TextDelta(text.to_owned()));
                }
                // Gemini streams each function call as a single complete part.
                if let Some(call) = part.get("functionCall") {
                    let index = *tool_index;
                    *tool_index += 1;
                    events.push(UniEvent::ToolCallDelta(ToolCallDelta {
                        index,
                        id: call
                            .get("id")
                            .and_then(Value::as_str)
                            .or_else(|| call.get("name").and_then(Value::as_str))
                            .map(str::to_owned),
                        name: call.get("name").and_then(Value::as_str).map(str::to_owned),
                        arguments: call.get("args").map(Value::to_string).unwrap_or_default(),
                    }));
                }
            }
        }
        if let Some(reason) =
            map_finish_reason(candidate.get("finishReason").and_then(Value::as_str))
        {
            *finish = Some(reason);
        }
    }
    if let Some(usage) = chunk.get("usageMetadata").and_then(|usage| {
        Some(Usage {
            input_tokens: usage.get("promptTokenCount")?.as_u64()?,
            output_tokens: usage.get("candidatesTokenCount")?.as_u64()?,
        })
    }) {
        events.push(UniEvent::Usage(usage));
    }
    events
}

// ---------------------------------------------------------------------------
// Trait implementations
// ---------------------------------------------------------------------------

impl Chat for Gemini {
    async fn chat(
        &self,
        req: &ChatRequest,
        default_model: Option<&ModelId>,
    ) -> Result<ChatResponse, UniError> {
        let model = resolve_model(req.model.as_ref(), default_model);
        let body = build_body(req);
        let url = self.content_url(model.as_deref(), "generateContent", false);
        let response = self
            .request(&url)
            .json(&body)
            .send()
            .await
            .map_transport(Gemini::NAME)?;
        let response = check_status(Gemini::NAME, response, model.as_deref()).await?;
        let value: Value = response.json().await.map_err(|e| UniError::Decode {
            provider: Gemini::NAME,
            message: e.to_string(),
        })?;
        parse_chat_response(value)
    }

    fn chat_stream(&self, req: &ChatRequest, default_model: Option<&ModelId>) -> UniStream {
        let http = self.http.clone();
        let api_key = self.api_key.clone();
        let base_url = self.base_url.clone();
        let default_model = default_model.cloned();
        // The stream is boxed and must outlive the call, so it owns a
        // cloned request; the body and URL are built inside the stream.
        let req = req.clone();
        let model = req.model.clone();
        Box::pin(try_stream! {
            let model = resolve_model(model.as_ref(), default_model.as_ref());
            let body = build_body(&req);
            let url = format!(
                "{}/models/{}:streamGenerateContent?alt=sse",
                base_url.trim_end_matches('/'),
                model.as_deref().unwrap_or_default()
            );
            let request = api_key_header(http.post(&url), "x-goog-api-key", api_key.as_deref());
            let response = request
                .json(&body)
                .send()
                .await
                .map_transport(Gemini::NAME)?;
            let response = check_status(Gemini::NAME, response, model.as_deref()).await?;
            let mut finish: Option<FinishReason> = None;
            let mut tool_index = 0usize;
            let mut payloads = Box::pin(sse_payloads(Gemini::NAME, response.bytes_stream()));
            while let Some(payload) = payloads.as_mut().next().await {
                let payload = payload?;
                let Ok(value) = serde_json::from_str::<Value>(&payload) else {
                    continue;
                };
                for event in parse_stream_chunk(&value, &mut finish, &mut tool_index) {
                    yield event;
                }
            }
            yield UniEvent::Done(finish);
        })
    }
}

impl Generate for Gemini {
    /// Generation goes through generateContent with a single user message.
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
        let url = self.content_url(model.as_deref(), "generateContent", false);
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
        let body = build_body(&chat_req);
        let response = self
            .request(&url)
            .json(&body)
            .send()
            .await
            .map_transport(Gemini::NAME)?;
        let response = check_status(Gemini::NAME, response, chat_req.model.as_deref()).await?;
        let value: Value = response.json().await.map_err(|e| UniError::Decode {
            provider: Gemini::NAME,
            message: e.to_string(),
        })?;
        parse_generate_response(value)
    }
}

impl Embeddings for Gemini {
    async fn embeddings(
        &self,
        req: &EmbeddingsRequest,
        default_model: Option<&ModelId>,
    ) -> Result<Vec<Embedding>, UniError> {
        let model = resolve_model(req.model.as_ref(), default_model);
        let model_path = format!("models/{}", model.as_deref().unwrap_or_default());
        let body = json!({
            "requests": req.inputs.iter().map(|text| {
                json!({"model": model_path, "content": {"parts": [{"text": text}]}})
            }).collect::<Vec<_>>()
        });
        let mut body = body;
        merge_extra(&mut body, &req.extra);

        let url = self.content_url(model.as_deref(), "batchEmbedContents", false);
        let response = self
            .request(&url)
            .json(&body)
            .send()
            .await
            .map_transport(Gemini::NAME)?;
        let response = check_status(Gemini::NAME, response, model.as_deref()).await?;
        let value: Value = response.json().await.map_err(|e| UniError::Decode {
            provider: Gemini::NAME,
            message: e.to_string(),
        })?;
        Ok(value
            .get("embeddings")
            .and_then(Value::as_array)
            .map(|rows| {
                rows.iter()
                    .enumerate()
                    .filter_map(|(index, row)| {
                        row.get("values")?.as_array().map(|vector| Embedding {
                            index,
                            vector: vector
                                .iter()
                                .filter_map(Value::as_f64)
                                .map(|f| f as f32)
                                .collect(),
                        })
                    })
                    .collect()
            })
            .unwrap_or_default())
    }
}

impl Models for Gemini {
    async fn models(&self) -> Result<Vec<ModelInfo>, UniError> {
        let mut models = Vec::new();
        let mut page_token: Option<String> = None;
        // Paginate with `pageToken` until the API reports the last page.
        loop {
            let mut url = format!("{}?pageSize=1000", self.url("/models"));
            if let Some(token) = &page_token {
                url.push_str("&pageToken=");
                url.push_str(token);
            }
            let response = api_key_header(
                self.http.get(&url),
                "x-goog-api-key",
                self.api_key.as_deref(),
            )
            .send()
            .await
            .map_transport(Gemini::NAME)?;
            let response = check_status(Gemini::NAME, response, None).await?;
            let value: Value = response.json().await.map_err(|e| UniError::Decode {
                provider: Gemini::NAME,
                message: e.to_string(),
            })?;
            models.extend(
                value
                    .get("models")
                    .and_then(Value::as_array)
                    .map(|items| {
                        items
                            .iter()
                            .filter_map(|item| {
                                item.get("name")
                                    .and_then(Value::as_str)
                                    .map(|name| ModelInfo {
                                        id: name.strip_prefix("models/").unwrap_or(name).to_owned(),
                                    })
                            })
                            .collect::<Vec<_>>()
                    })
                    .unwrap_or_default(),
            );
            page_token = value
                .get("nextPageToken")
                .and_then(Value::as_str)
                .filter(|token| !token.is_empty())
                .map(str::to_owned);
            if page_token.is_none() {
                break;
            }
        }
        Ok(models)
    }
}

#[cfg(test)]
mod tests {
    use crate::ToolResult;

    use super::*;

    #[test]
    fn maps_messages_and_system() {
        let messages = vec![
            Message::system("be nice"),
            Message::user("weather?"),
            Message::assistant("").push(ContentPart::ToolCall(ToolCall {
                id: "1".to_owned(),
                name: "weather".to_owned(),
                arguments: json!({"city": "Moscow"}),
            })),
            {
                let mut message = Message::tool_result("1", "sunny");
                message.content = vec![ContentPart::ToolResult(ToolResult {
                    call_id: "1".to_owned(),
                    name: Some("weather".to_owned()),
                    content: vec![ContentPart::Text("sunny".to_owned())],
                })];
                message
            },
        ];
        let (system, contents) = messages_to_wire(&messages);
        assert!(system.is_some());
        assert_eq!(contents.len(), 3);
        assert_eq!(contents[1]["role"], "model");
        assert_eq!(contents[1]["parts"][0]["functionCall"]["name"], "weather");
        assert_eq!(
            contents[2]["parts"][0]["functionResponse"]["name"],
            "weather"
        );
    }

    #[test]
    fn parses_generate_response() {
        let value = json!({
            "modelVersion": "gemini-2.0-flash",
            "candidates": [{
                "content": {"role": "model", "parts": [
                    {"text": "thinking...", "thought": true},
                    {"text": "hello"},
                    {"functionCall": {"name": "f", "args": {"x": 1}}}
                ]},
                "finishReason": "STOP"
            }],
            "usageMetadata": {"promptTokenCount": 4, "candidatesTokenCount": 2}
        });
        let response = parse_generate_response(value).unwrap();
        assert_eq!(response.content, "hello");
        assert_eq!(response.reasoning.as_deref(), Some("thinking..."));
        assert_eq!(response.tool_calls[0].name, "f");
        assert_eq!(response.finish_reason, Some(FinishReason::Stop));
        assert_eq!(
            response.usage,
            Some(Usage {
                input_tokens: 4,
                output_tokens: 2
            })
        );
    }
}
