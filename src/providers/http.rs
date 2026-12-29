//! Shared HTTP plumbing: request helpers and error mapping.

use std::time::Duration;

use serde::de::DeserializeOwned;
use serde_json::Value;

use crate::{ModelId, error::UniError};

/// Maps a reqwest transport error, naming the provider.
pub trait TransportResult<T> {
    /// Attaches the provider name to a transport error.
    fn map_transport(self, provider: &'static str) -> Result<T, UniError>;
}

impl<T> TransportResult<T> for Result<T, reqwest::Error> {
    fn map_transport(self, provider: &'static str) -> Result<T, UniError> {
        self.map_err(|e| UniError::Transport {
            provider,
            source: e,
        })
    }
}

/// POSTs `body` as JSON and parses the JSON response.
///
/// `model` (when known) turns HTTP 404 into [`UniError::ModelNotFound`].
pub async fn post_json(
    provider: &'static str,
    client: &reqwest::Client,
    url: &str,
    body: &Value,
    model: Option<ModelId>,
) -> Result<Value, UniError> {
    let response = client
        .post(url)
        .json(body)
        .send()
        .await
        .map_transport(provider)?;
    let response = check_status(provider, response, model).await?;
    response.json().await.map_err(|e| UniError::Decode {
        provider,
        message: e.to_string(),
    })
}

/// GETs `url` and parses the JSON response.
pub async fn get_json(
    provider: &'static str,
    client: &reqwest::Client,
    url: &str,
) -> Result<Value, UniError> {
    let response = client.get(url).send().await.map_transport(provider)?;
    let response = check_status(provider, response, None).await?;
    response.json().await.map_err(|e| UniError::Decode {
        provider,
        message: e.to_string(),
    })
}

/// Maps a non-success HTTP response to [`UniError`], passing success through.
///
/// `model` (when known) turns HTTP 404 into [`UniError::ModelNotFound`].
pub async fn check_status(
    provider: &'static str,
    response: reqwest::Response,
    model: Option<ModelId>,
) -> Result<reqwest::Response, UniError> {
    let status = response.status();
    if status.is_success() {
        return Ok(response);
    }
    let retry_after = parse_retry_after(response.headers());
    let body = response.text().await.unwrap_or_default();
    let message = extract_error_message(&body);
    Err(match status.as_u16() {
        401 | 403 => UniError::Authentication { provider },
        429 => UniError::RateLimited {
            provider,
            retry_after,
        },
        404 if let Some(model) = model => UniError::ModelNotFound { provider, model },
        _ => UniError::Provider {
            provider,
            status: status.as_u16(),
            message,
        },
    })
}

/// Extracts the human-readable error message from a provider error body.
///
/// Understands the `{"error": {"message": …}}` shape used by `OpenAI`,
/// Anthropic, Gemini and `DeepSeek`, falling back to a truncated raw body.
pub fn extract_error_message(body: &str) -> String {
    let parse = |value: &Value| {
        value
            .pointer("/error/message")
            .and_then(Value::as_str)
            .or_else(|| value.pointer("/error").and_then(Value::as_str))
            .map(str::to_owned)
    };
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|value| parse(&value))
        .unwrap_or_else(|| body.chars().take(200).collect())
}

/// Parses the `Retry-After` header (delta-seconds form).
pub fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok())
        .map(Duration::from_secs)
}

/// Deserializes a JSON string with provider-aware error mapping.
pub fn decode_json<T: DeserializeOwned>(provider: &'static str, text: &str) -> Result<T, UniError> {
    serde_json::from_str(text).map_err(|e| UniError::Decode {
        provider,
        message: e.to_string(),
    })
}

/// Returns the model or fails with a decode error.
pub fn require_model(provider: &'static str, model: Option<ModelId>) -> Result<ModelId, UniError> {
    model.ok_or_else(|| UniError::Decode {
        provider,
        message: "no model specified in the request and none set on the client".to_owned(),
    })
}
