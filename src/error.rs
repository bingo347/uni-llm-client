//! Unified error type for all providers.

use std::time::Duration;

use crate::ModelId;

/// Errors produced by [`crate::UniClient`] and the provider traits.
#[derive(Debug, thiserror::Error)]
pub enum UniError {
    /// The API key is missing or invalid (HTTP 401/403).
    #[error("{provider}: authentication failed")]
    Authentication {
        /// Name of the provider.
        provider: &'static str,
    },
    /// The rate limit was exceeded (HTTP 429).
    #[error("{provider}: rate limited")]
    RateLimited {
        /// Name of the provider.
        provider: &'static str,
        /// `Retry-After` hint from the provider, when present.
        retry_after: Option<Duration>,
    },
    /// The requested model does not exist (HTTP 404).
    #[error("{provider}: model `{model}` not found")]
    ModelNotFound {
        /// Name of the provider.
        provider: &'static str,
        /// The model that was not found.
        model: ModelId,
    },
    /// Any other non-success HTTP status from the provider.
    #[error("{provider}: HTTP {status}: {message}")]
    Provider {
        /// Name of the provider.
        provider: &'static str,
        /// HTTP status code.
        status: u16,
        /// Provider error message, when extractable.
        message: String,
    },
    /// The HTTP request failed before a valid response arrived.
    #[error("{provider}: transport error: {source}")]
    Transport {
        /// Name of the provider.
        provider: &'static str,
        /// Underlying reqwest error.
        #[source]
        source: reqwest::Error,
    },
    /// The response could not be parsed or decoded.
    #[error("{provider}: invalid response: {message}")]
    Decode {
        /// Name of the provider.
        provider: &'static str,
        /// Human-readable description of the decode failure.
        message: String,
    },
}

impl UniError {
    /// Name of the provider that produced the error.
    #[must_use]
    pub const fn provider(&self) -> &'static str {
        match self {
            UniError::Authentication { provider }
            | UniError::RateLimited { provider, .. }
            | UniError::ModelNotFound { provider, .. }
            | UniError::Provider { provider, .. }
            | UniError::Transport { provider, .. }
            | UniError::Decode { provider, .. } => provider,
        }
    }

    /// Whether retrying the request may succeed.
    ///
    /// Retryable: transport errors, HTTP 429, and HTTP 5xx.
    #[must_use]
    pub const fn retryable(&self) -> bool {
        match self {
            UniError::Transport { .. } | UniError::RateLimited { .. } => true,
            UniError::Provider { status, .. } => *status >= 500,
            _ => false,
        }
    }
}
