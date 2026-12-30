//! `DeepSeek` adapter (OpenAI-compatible Chat Completions).
//!
//! `DeepSeek` speaks the `OpenAI` wire format, so message/response mapping
//! is shared with [`super::openai`]. Differences: the base URL,
//! `max_tokens` instead of `max_completion_tokens`, and no Responses API
//! (generation goes through chat). Embeddings are not implemented —
//! `DeepSeek` does not offer an embeddings endpoint.

use crate::{
    Chat, ChatRequest, ChatResponse, FinishReason, Generate, GenerateRequest, GenerateResponse,
    Message, ModelId, ModelInfo, Models, Provider, UniClient, UniError, UniEvent, UniStream,
    providers::{
        TransportResult as _, bearer_auth, check_status, get_json, insert_model, merge_extra,
        openai::{
            insert_if_absent, messages_to_wire, parse_chat_response, parse_stream_payload,
            tools_to_wire,
        },
        post_json, resolve_model,
        sse::sse_payloads,
    },
};
use async_stream::try_stream;
use futures_util::StreamExt;
use serde_json::{Value, json};

const DEFAULT_BASE_URL: &str = "https://api.deepseek.com";

/// The `DeepSeek` provider.
#[derive(Debug, Clone)]
pub struct DeepSeek {
    http: reqwest::Client,
    api_key: Option<String>,
    base_url: String,
}

impl Provider for DeepSeek {
    const NAME: &'static str = "deepseek";
}

/// Builder for [`DeepSeek`].
#[derive(Debug, Clone)]
pub struct DeepSeekBuilder {
    api_key: Option<String>,
    base_url: Option<String>,
    default_model: Option<ModelId>,
    retry: usize,
}

impl Default for DeepSeekBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl DeepSeekBuilder {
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
    pub fn build(self) -> UniClient<DeepSeek> {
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
            DeepSeek {
                http,
                api_key,
                base_url: base_url.unwrap_or_else(|| DEFAULT_BASE_URL.to_owned()),
            },
            default_model,
            retry,
        )
    }
}

impl DeepSeek {
    fn url(&self, path: &str) -> String {
        format!("{}{}", self.base_url.trim_end_matches('/'), path)
    }

    fn chat_body(req: &ChatRequest, model: Option<&str>, stream: bool) -> Value {
        let mut body = json!({
            "messages": messages_to_wire(&req.messages),
            "stream": stream
        });
        insert_model(&mut body, model);
        if !req.tools.is_empty() {
            insert_if_absent(&mut body, "tools", tools_to_wire(&req.tools));
        }
        if req.json_schema.is_some() {
            // DeepSeek enforces schemas through a forced tool; the plain
            // `json_object` mode is the graceful non-streaming fallback.
            insert_if_absent(&mut body, "response_format", json!({"type": "json_object"}));
        }
        if let Some(temperature) = req.temperature {
            insert_if_absent(&mut body, "temperature", json!(temperature));
        }
        if let Some(top_p) = req.top_p {
            insert_if_absent(&mut body, "top_p", json!(top_p));
        }
        if let Some(max_tokens) = req.max_tokens {
            insert_if_absent(&mut body, "max_tokens", json!(max_tokens));
        }
        merge_extra(&mut body, &req.extra);
        body
    }
}

impl Chat for DeepSeek {
    async fn chat(
        &self,
        req: &ChatRequest,
        default_model: Option<&ModelId>,
    ) -> Result<ChatResponse, UniError> {
        let model = resolve_model(req.model.as_ref(), default_model);
        let body = Self::chat_body(req, model.as_deref(), false);
        let value = post_json(
            DeepSeek::NAME,
            &self.http,
            &self.url("/chat/completions"),
            &body,
            model.as_deref(),
        )
        .await?;
        parse_chat_response(value)
    }

    fn chat_stream(&self, req: &ChatRequest, default_model: Option<&ModelId>) -> UniStream {
        let url = self.url("/chat/completions");
        let http = self.http.clone();
        let api_key = self.api_key.clone();
        let default_model = default_model.cloned();
        // The stream is boxed and must outlive the call, so it owns a
        // cloned request; the body is built inside the stream from it.
        let req = req.clone();
        let model = req.model.clone();
        Box::pin(try_stream! {
            let model = resolve_model(model.as_ref(), default_model.as_ref());
            let body = Self::chat_body(&req, model.as_deref(), true);
            let request = bearer_auth(http.post(&url), api_key.as_deref());
            let response = request
                .json(&body)
                .send()
                .await
                .map_transport(DeepSeek::NAME)?;
            let response = check_status(DeepSeek::NAME, response, model.as_deref()).await?;
            let mut finish: Option<FinishReason> = None;
            let mut payloads = Box::pin(sse_payloads(DeepSeek::NAME, response.bytes_stream()));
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

impl Generate for DeepSeek {
    /// `DeepSeek` has no Responses API; generation goes through chat.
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
        let body = Self::chat_body(&chat_req, chat_req.model.as_deref(), false);
        let value = post_json(
            DeepSeek::NAME,
            &self.http,
            &self.url("/chat/completions"),
            &body,
            chat_req.model.as_deref(),
        )
        .await?;
        parse_chat_response(value).map(GenerateResponse::from_chat_response)
    }
}

impl Models for DeepSeek {
    async fn models(&self) -> Result<Vec<ModelInfo>, UniError> {
        let value = get_json(DeepSeek::NAME, &self.http, &self.url("/models")).await?;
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
