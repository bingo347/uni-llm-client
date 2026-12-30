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
    model: Option<&str>,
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
    model: Option<&str>,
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
        404 if let Some(model) = model => UniError::ModelNotFound {
            provider,
            model: model.into(),
        },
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

/// Resolves the effective model: the request's model wins, the client
/// default fills in when the request carries none.
///
/// `None` means no model anywhere: the request body is then sent without
/// a `model` field and the server may apply its own default.
pub fn resolve_model(requested: Option<&ModelId>, default: Option<&ModelId>) -> Option<ModelId> {
    requested.or(default).cloned()
}

/// Inserts the `model` field into a request body when a model is known.
/// Attaches `Authorization: Bearer <key>` to a request when a key is
/// configured; keyless gateways and local servers send no header.
pub fn bearer_auth(req: reqwest::RequestBuilder, api_key: Option<&str>) -> reqwest::RequestBuilder {
    match api_key {
        Some(api_key) => req.bearer_auth(api_key),
        None => req,
    }
}

/// Attaches a provider API key header (e.g. `x-api-key` or
/// `x-goog-api-key`) to a request when a key is configured.
pub fn api_key_header(
    req: reqwest::RequestBuilder,
    header: &str,
    api_key: Option<&str>,
) -> reqwest::RequestBuilder {
    match api_key {
        Some(api_key) => req.header(header, api_key),
        None => req,
    }
}

pub fn insert_model(body: &mut Value, model: Option<&str>) {
    if let (Some(map), Some(model)) = (body.as_object_mut(), model) {
        map.insert("model".to_owned(), serde_json::json!(model));
    }
}

/// Deep-merges user `extra` fields into a request body.
///
/// When both the body and `extra` hold an object under the same key, the
/// objects are merged recursively, so `extra` can extend nested objects the
/// adapter already populated (e.g. Ollama's `options`). Leaf values from
/// `extra` take precedence over the adapter's own values.
pub fn merge_extra(body: &mut Value, extra: &serde_json::Map<String, Value>) {
    if let Some(target) = body.as_object_mut() {
        merge_into(target, extra);
    }
}

/// Recursively merges `source` into `target`; `source` wins at the leaves.
fn merge_into(
    target: &mut serde_json::Map<String, Value>,
    source: &serde_json::Map<String, Value>,
) {
    use serde_json::map::Entry;
    for (key, value) in source {
        match target.entry(key.clone()) {
            Entry::Occupied(mut occupied) => {
                let existing = occupied.get_mut();
                let (Some(existing), Some(source)) = (existing.as_object_mut(), value.as_object())
                else {
                    *existing = value.clone();
                    continue;
                };
                merge_into(existing, source);
            }
            Entry::Vacant(vacant) => {
                vacant.insert(value.clone());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::{Map, Value, json};

    use super::merge_extra;

    #[test]
    fn merge_extra_deep_merges_nested_objects() {
        let mut body = json!({"options": {"temperature": 0.5, "num_predict": 100}});
        let extra: Map<String, Value> =
            serde_json::from_value(json!({"options": {"num_predict": 200, "top_k": 40}})).unwrap();
        merge_extra(&mut body, &extra);
        assert_eq!(
            body,
            json!({"options": {"temperature": 0.5, "num_predict": 200, "top_k": 40}})
        );
    }

    #[test]
    fn merge_extra_adds_missing_keys_and_keeps_scalars_merged() {
        let mut body = json!({"model": "m", "options": {"num_ctx": 4096}});
        let extra: Map<String, Value> =
            serde_json::from_value(json!({"options": {"num_ctx": 8192}, "system": "extra system"}))
                .unwrap();
        merge_extra(&mut body, &extra);
        assert_eq!(
            body,
            json!({
                "model": "m",
                "options": {"num_ctx": 8192},
                "system": "extra system",
            })
        );
    }
}
