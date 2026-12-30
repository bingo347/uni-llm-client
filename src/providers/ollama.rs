//! Ollama native adapter (`/api/chat`, `/api/generate`, `/api/embed`,
//! `/api/tags`). No API key required; NDJSON streams instead of SSE.

use crate::{
    Chat, ChatRequest, ChatResponse, ContentPart, Embedding, Embeddings, EmbeddingsRequest,
    FinishReason, Generate, GenerateRequest, GenerateResponse, ImageSource, Message, ModelId,
    ModelInfo, Models, Provider, Role, ToolCall, ToolCallDelta, ToolDefinition, UniClient,
    UniError, UniEvent, UniStream, Usage,
    providers::{
        TransportResult as _, check_status, decode_json, get_json, insert_model, merge_extra,
        post_json, resolve_model, sse::ndjson_lines,
    },
};
use async_stream::try_stream;
use futures_util::StreamExt;
use serde_json::{Value, json};

const DEFAULT_BASE_URL: &str = "http://localhost:11434";

/// The Ollama provider.
#[derive(Debug, Clone)]
pub struct Ollama {
    http: reqwest::Client,
    base_url: String,
}

impl Provider for Ollama {
    const NAME: &'static str = "ollama";
}

/// Builder for [`Ollama`].
#[derive(Debug, Clone)]
pub struct OllamaBuilder {
    base_url: Option<String>,
    default_model: Option<ModelId>,
    retry: usize,
}

impl OllamaBuilder {
    /// Creates a builder; the default base URL is `http://localhost:11434`.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            base_url: None,
            default_model: None,
            retry: 0,
        }
    }

    /// Overrides the base URL (e.g. a remote Ollama server).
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
    pub fn build(self) -> UniClient<Ollama> {
        let Self {
            base_url,
            default_model,
            retry,
        } = self;
        UniClient::new(
            Ollama {
                http: reqwest::Client::new(),
                base_url: base_url.unwrap_or_else(|| DEFAULT_BASE_URL.to_owned()),
            },
            default_model,
            retry,
        )
    }
}

impl Default for OllamaBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl Ollama {
    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base_url.trim_end_matches('/'), path)
    }
}

// ---------------------------------------------------------------------------
// Request mapping
// ---------------------------------------------------------------------------

/// Maps request sampling parameters to Ollama `options`.
fn options(req: &ChatRequest) -> Value {
    let mut options = json!({});
    if let Some(temperature) = req.temperature {
        options
            .as_object_mut()
            .expect("object")
            .insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(top_p) = req.top_p {
        options
            .as_object_mut()
            .expect("object")
            .insert("top_p".to_owned(), json!(top_p));
    }
    if let Some(max_tokens) = req.max_tokens {
        options
            .as_object_mut()
            .expect("object")
            .insert("num_predict".to_owned(), json!(max_tokens));
    }
    if let Some(max_context) = req.max_context {
        options
            .as_object_mut()
            .expect("object")
            .insert("num_ctx".to_owned(), json!(max_context));
    }
    options
}

fn image_source_to_base64(source: &ImageSource) -> Option<String> {
    match source {
        ImageSource::Base64 { data, .. } => Some(data.clone()),
        // Ollama's native API only accepts inline base64 images.
        ImageSource::Url(_) => None,
    }
}

/// Maps unified messages to Ollama `/api/chat` message objects.
fn messages_to_wire(messages: &[Message]) -> Vec<Value> {
    let mut out = Vec::new();
    for message in messages {
        let mut text = String::new();
        let mut images = Vec::new();
        let mut tool_calls = Vec::new();
        for part in &message.content {
            match part {
                ContentPart::Text(t) => text.push_str(t),
                ContentPart::Image(source) => {
                    images.extend(image_source_to_base64(source));
                }
                ContentPart::ToolCall(call) => tool_calls.push(json!({
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments
                    }
                })),
                ContentPart::ToolResult(_) => {}
            }
        }
        let mut object = match message.role {
            Role::Tool => {
                let mut object = json!({"role": "tool", "content": ""});
                if let Some(ContentPart::ToolResult(result)) = message
                    .content
                    .iter()
                    .find(|p| matches!(p, ContentPart::ToolResult(_)))
                {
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
                    object
                        .as_object_mut()
                        .expect("json object")
                        .insert("content".to_owned(), json!(text));
                    // The native API accepts an optional `tool_name`.
                    if let Some(name) = &result.name {
                        object
                            .as_object_mut()
                            .expect("json object")
                            .insert("tool_name".to_owned(), json!(name));
                    }
                }
                object
            }
            _ => json!({"role": message.role.as_str(), "content": text}),
        };
        let map = object.as_object_mut().expect("json object");
        map.extend(message.extra.clone());
        if !images.is_empty() {
            map.insert(
                "images".to_owned(),
                Value::Array(images.into_iter().map(Value::from).collect()),
            );
        }
        if !tool_calls.is_empty() {
            map.insert("tool_calls".to_owned(), Value::Array(tool_calls));
        }
        out.push(object);
    }
    out
}

fn tools_to_wire(tools: &[ToolDefinition]) -> Value {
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

// ---------------------------------------------------------------------------
// Response mapping
// ---------------------------------------------------------------------------

fn map_done_reason(reason: Option<&str>) -> Option<FinishReason> {
    Some(match reason? {
        "stop" => FinishReason::Stop,
        "tool_use" | "tool_calls" => FinishReason::ToolCalls,
        "length" => FinishReason::Length,
        other => FinishReason::Other(other.to_owned()),
    })
}

fn parse_counts(value: &Value) -> Option<Usage> {
    Some(Usage {
        input_tokens: value.get("prompt_eval_count")?.as_u64()?,
        output_tokens: value.get("eval_count")?.as_u64()?,
    })
}

/// Parses one `/api/chat` response or final stream line into a [`Response`].
fn parse_chat_value(value: Value) -> ChatResponse {
    let message = value.get("message").cloned().unwrap_or(Value::Null);
    let mut content = Vec::new();
    if let Some(text) = message.get("content").and_then(Value::as_str)
        && !text.is_empty()
    {
        content.push(ContentPart::Text(text.to_owned()));
    }
    let tool_calls: Vec<ToolCall> = message
        .get("tool_calls")
        .and_then(Value::as_array)
        .map(|calls| {
            calls
                .iter()
                .filter_map(|call| {
                    let function = call.get("function")?;
                    let name = function.get("name")?.as_str()?.to_owned();
                    let arguments = match function.get("arguments") {
                        Some(Value::String(s)) => {
                            serde_json::from_str::<Value>(s).unwrap_or(Value::Null)
                        }
                        Some(other) => other.clone(),
                        None => Value::Null,
                    };
                    Some(ToolCall {
                        id: call
                            .get("id")
                            .and_then(Value::as_str)
                            .unwrap_or(&name)
                            .to_owned(),
                        name,
                        arguments,
                    })
                })
                .collect()
        })
        .unwrap_or_default();
    let mut extra = serde_json::Map::new();
    if let Some(object) = value.as_object() {
        for key in ["created_at", "model", "done_reason"] {
            if let Some(v) = object.get(key) {
                extra.insert(key.to_owned(), v.clone());
            }
        }
    }
    ChatResponse {
        model: value
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .into(),
        content,
        reasoning: message
            .get("thinking")
            .and_then(Value::as_str)
            .map(str::to_owned),
        tool_calls,
        finish_reason: if value.get("done").and_then(Value::as_bool) == Some(true) {
            // `done: true` without `done_reason` means a natural stop.
            Some(
                map_done_reason(value.get("done_reason").and_then(Value::as_str))
                    .unwrap_or(FinishReason::Stop),
            )
        } else {
            None
        },
        usage: parse_counts(&value),
        extra,
        raw: value,
    }
}

// ---------------------------------------------------------------------------
// Trait implementations
// ---------------------------------------------------------------------------

impl Chat for Ollama {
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
            body.as_object_mut()
                .expect("object")
                .insert("tools".to_owned(), tools_to_wire(&req.tools));
        }
        if let Some(schema) = &req.json_schema {
            body.as_object_mut()
                .expect("object")
                .insert("format".to_owned(), schema.clone());
        }
        let options = options(req);
        if !options.as_object().is_some_and(serde_json::Map::is_empty) {
            body.as_object_mut()
                .expect("object")
                .insert("options".to_owned(), options);
        }
        merge_extra(&mut body, &req.extra);

        let value = post_json(
            Ollama::NAME,
            &self.http,
            &self.url("/api/chat"),
            &body,
            model.as_deref(),
        )
        .await?;
        Ok(parse_chat_value(value))
    }

    fn chat_stream(&self, req: &ChatRequest, default_model: Option<&ModelId>) -> UniStream {
        let url = self.url("/api/chat");
        let http = self.http.clone();
        let default_model = default_model.cloned();
        // The stream is boxed and must outlive the call, so it owns a
        // cloned request; the body is built inside the stream from it.
        let req = req.clone();
        let model = req.model.clone();
        Box::pin(try_stream! {
            let model = resolve_model(model.as_ref(), default_model.as_ref());
            let mut body = json!({
                "messages": messages_to_wire(&req.messages),
                "stream": true
            });
            insert_model(&mut body, model.as_deref());
            if !req.tools.is_empty() {
                body.as_object_mut()
                    .expect("object")
                    .insert("tools".to_owned(), tools_to_wire(&req.tools));
            }
            if let Some(schema) = &req.json_schema {
                body.as_object_mut()
                    .expect("object")
                    .insert("format".to_owned(), schema.clone());
            }
            let options = options(&req);
            if !options.as_object().is_some_and(serde_json::Map::is_empty) {
                body.as_object_mut()
                    .expect("object")
                    .insert("options".to_owned(), options);
            }
            merge_extra(&mut body, &req.extra);

            let response = http.post(&url).json(&body).send().await.map_transport(Ollama::NAME)?;
            let response = check_status(Ollama::NAME, response, model.as_deref()).await?;
            let mut lines = Box::pin(ndjson_lines(Ollama::NAME, response.bytes_stream()));
            while let Some(line) = lines.as_mut().next().await {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let value: Value = decode_json(Ollama::NAME, &line)?;
                if let Some(message) = value.get("message") {
                    if let Some(text) = message.get("content").and_then(Value::as_str)
                        && !text.is_empty() {
                            yield UniEvent::TextDelta(text.to_owned());
                        }
                    if let Some(thinking) = message.get("thinking").and_then(Value::as_str)
                        && !thinking.is_empty() {
                            yield UniEvent::ThinkingDelta(thinking.to_owned());
                        }
                    if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
                        for (index, call) in calls.iter().enumerate() {
                            let function = call.get("function").unwrap_or(&Value::Null);
                            // The native API may send arguments as a JSON
                            // string or as a structured object.
                            let arguments = match function.get("arguments") {
                                Some(Value::String(s)) => s.clone(),
                                Some(other) => other.to_string(),
                                None => String::new()
                            };
                            yield UniEvent::ToolCallDelta(ToolCallDelta {
                                index,
                                id: call.get("id").and_then(Value::as_str).map(str::to_owned),
                                name: function.get("name").and_then(Value::as_str).map(str::to_owned),
                                arguments
                            });
                        }
                    }
                }
                if value.get("done").and_then(Value::as_bool) == Some(true) {
                    if let Some(usage) = parse_counts(&value) {
                        yield UniEvent::Usage(usage);
                    }
                    let finish = map_done_reason(value.get("done_reason").and_then(Value::as_str))
                        .or(Some(FinishReason::Stop));
                    yield UniEvent::Done(finish);
                    break;
                }
            }
        })
    }
}

impl Generate for Ollama {
    /// Uses `/api/generate`.
    async fn generate(
        &self,
        req: &GenerateRequest,
        default_model: Option<&ModelId>,
    ) -> Result<GenerateResponse, UniError> {
        let model = resolve_model(req.model.as_ref(), default_model);
        let mut body = json!({
            "prompt": req.prompt,
            "stream": false
        });
        insert_model(&mut body, model.as_deref());
        if let Some(system) = &req.system {
            body.as_object_mut()
                .expect("object")
                .insert("system".to_owned(), json!(system));
        }
        if let Some(schema) = &req.json_schema {
            body.as_object_mut()
                .expect("object")
                .insert("format".to_owned(), schema.clone());
        }
        let mut options = json!({});
        if let Some(temperature) = req.temperature {
            options
                .as_object_mut()
                .expect("object")
                .insert("temperature".to_owned(), json!(temperature));
        }
        if let Some(top_p) = req.top_p {
            options
                .as_object_mut()
                .expect("object")
                .insert("top_p".to_owned(), json!(top_p));
        }
        if let Some(max_tokens) = req.max_tokens {
            options
                .as_object_mut()
                .expect("object")
                .insert("num_predict".to_owned(), json!(max_tokens));
        }
        if let Some(max_context) = req.max_context {
            options
                .as_object_mut()
                .expect("object")
                .insert("num_ctx".to_owned(), json!(max_context));
        }
        if !options.as_object().is_some_and(serde_json::Map::is_empty) {
            body.as_object_mut()
                .expect("object")
                .insert("options".to_owned(), options);
        }
        merge_extra(&mut body, &req.extra);

        let value = post_json(
            Ollama::NAME,
            &self.http,
            &self.url("/api/generate"),
            &body,
            model.as_deref(),
        )
        .await?;
        // /api/generate returns the text in `response`, not in `message`.
        let text = value
            .get("response")
            .and_then(Value::as_str)
            .map(str::to_owned);
        let mut response = parse_chat_value(value);
        if let Some(text) = text {
            response.content = vec![ContentPart::Text(text)];
        }
        Ok(GenerateResponse::from_chat_response(response))
    }
}

impl Embeddings for Ollama {
    async fn embeddings(
        &self,
        req: &EmbeddingsRequest,
        default_model: Option<&ModelId>,
    ) -> Result<Vec<Embedding>, UniError> {
        let model = resolve_model(req.model.as_ref(), default_model);
        let mut body = json!({"input": req.inputs});
        insert_model(&mut body, model.as_deref());
        merge_extra(&mut body, &req.extra);

        let value = post_json(
            Ollama::NAME,
            &self.http,
            &self.url("/api/embed"),
            &body,
            model.as_deref(),
        )
        .await?;
        Ok(value
            .get("embeddings")
            .and_then(Value::as_array)
            .map(|rows| {
                rows.iter()
                    .enumerate()
                    .filter_map(|(index, row)| {
                        row.as_array().map(|vector| Embedding {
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

impl Models for Ollama {
    async fn models(&self) -> Result<Vec<ModelInfo>, UniError> {
        let value = get_json(Ollama::NAME, &self.http, &self.url("/api/tags")).await?;
        Ok(value
            .get("models")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter_map(|item| {
                        item.get("name")
                            .and_then(Value::as_str)
                            .map(|name| ModelInfo {
                                id: name.to_owned(),
                            })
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
    fn messages_carry_tool_calls() {
        let messages = vec![
            Message::user("weather?"),
            Message::assistant("").push(ContentPart::ToolCall(ToolCall {
                id: "1".to_owned(),
                name: "weather".to_owned(),
                arguments: json!({"city": "Moscow"}),
            })),
            Message::tool_result("1", "sunny"),
        ];
        let wire = messages_to_wire(&messages);
        assert_eq!(
            wire[1]["tool_calls"][0]["function"]["arguments"]["city"],
            "Moscow"
        );
        assert_eq!(wire[2]["role"], "tool");
        assert_eq!(wire[2]["content"], "sunny");
    }

    #[test]
    fn parses_chat_value() {
        let value = json!({
            "model": "llama3",
            "message": {"role": "assistant", "content": "hi", "thinking": "hmm"},
            "done": true,
            "done_reason": "stop",
            "prompt_eval_count": 3,
            "eval_count": 2
        });
        let response = parse_chat_value(value);
        assert_eq!(response.text(), "hi");
        assert_eq!(response.reasoning.as_deref(), Some("hmm"));
        assert_eq!(response.finish_reason, Some(FinishReason::Stop));
        assert_eq!(
            response.usage,
            Some(Usage {
                input_tokens: 3,
                output_tokens: 2
            })
        );
    }
}
