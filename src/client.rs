//! The universal client, default-model markers and retry logic.

use crate::{
    Chat, ChatRequest, ChatResponse, Embedding, Embeddings, EmbeddingsRequest, Generate,
    GenerateRequest, GenerateResponse, ModelId, ModelInfo, Models, Provider, UniError, UniStream,
};
use std::{future::Future, time::Duration};

/// A universal LLM client over a [`Provider`].
///
/// Generic over the provider type `P` (zero-cost dispatch, no enum).
/// Constructed through the per-provider builders
/// ([`OpenAiBuilder`](crate::providers::openai::OpenAiBuilder) and
/// siblings); `.model(...)` on a builder sets the default model that is
/// applied to requests omitting one. A request without a model and a
/// client without a default is sent as-is, letting the server apply its
/// own default where one exists.
#[derive(Debug, Clone)]
pub struct UniClient<P> {
    provider: P,
    default_model: Option<ModelId>,
    retry: usize,
}

impl<P> UniClient<P> {
    pub(crate) const fn new(provider: P, default_model: Option<ModelId>, retry: usize) -> Self {
        Self {
            provider,
            default_model,
            retry,
        }
    }

    /// The underlying provider.
    pub const fn provider(&self) -> &P {
        &self.provider
    }

    /// Configured retry count.
    pub const fn retry(&self) -> usize {
        self.retry
    }

    /// The default model, when the client has one.
    pub const fn default_model(&self) -> Option<&ModelId> {
        self.default_model.as_ref()
    }
}

impl<P: Provider> UniClient<P> {
    /// The underlying provider name.
    pub const fn provider_name(&self) -> &'static str {
        P::NAME
    }
}

impl<P: Provider + Models> UniClient<P> {
    /// Lists the models available through the provider.
    ///
    /// # Errors
    ///
    /// Errors from the provider's models endpoint.
    pub async fn models(&self) -> Result<Vec<ModelInfo>, UniError> {
        retry_call(self.retry, |_| self.provider.models()).await
    }
}

impl<P: Provider + Chat> UniClient<P> {
    /// Chat; the model is taken from the request, or from the client's
    /// default model when the request omits one.
    ///
    /// # Errors
    ///
    /// Errors from the provider's chat endpoint.
    pub async fn chat(&self, req: &ChatRequest) -> Result<ChatResponse, UniError> {
        let default = self.default_model();
        retry_call(self.retry, |_| self.provider.chat(req, default)).await
    }

    /// Streaming chat; the request model is optional.
    ///
    /// Not retried: a stream is committed once it starts.
    pub fn chat_stream(&self, req: &ChatRequest) -> UniStream {
        self.provider.chat_stream(req, self.default_model())
    }
}

impl<P: Provider + Generate> UniClient<P> {
    /// Generate; the model is taken from the request or the client default.
    ///
    /// # Errors
    ///
    /// Errors from the provider's generation endpoint.
    pub async fn generate(&self, req: &GenerateRequest) -> Result<GenerateResponse, UniError> {
        let default = self.default_model();
        retry_call(self.retry, |_| self.provider.generate(req, default)).await
    }
}

impl<P: Provider + Embeddings> UniClient<P> {
    /// Embeddings; the model is taken from the request or the client default.
    ///
    /// # Errors
    ///
    /// Errors from the provider's embeddings endpoint.
    pub async fn embeddings(&self, req: &EmbeddingsRequest) -> Result<Vec<Embedding>, UniError> {
        let default = self.default_model();
        retry_call(self.retry, |_| self.provider.embeddings(req, default)).await
    }
}

/// Runs `f` with exponential backoff while errors are retryable.
async fn retry_call<T, F, Fut>(retries: usize, f: F) -> Result<T, UniError>
where
    F: Fn(usize) -> Fut,
    Fut: Future<Output = Result<T, UniError>>,
{
    let mut attempt = 0;
    loop {
        match f(attempt).await {
            Ok(value) => return Ok(value),
            Err(error) if error.retryable() && attempt < retries => {
                let delay = Duration::from_millis(250 * 2u64.pow(attempt.min(10) as u32));
                tokio::time::sleep(delay).await;
                attempt += 1;
            }
            Err(error) => return Err(error),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::retry_call;
    use crate::error::UniError;
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    fn rate_limited() -> UniError {
        UniError::RateLimited {
            provider: "test",
            retry_after: None,
        }
    }

    #[tokio::test]
    async fn retries_then_succeeds() {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        let result: Result<u32, UniError> = retry_call(3, |_| {
            let n = counter.fetch_add(1, Ordering::SeqCst);
            async move {
                if n < 2 {
                    Err(rate_limited())
                } else {
                    Ok(n as u32)
                }
            }
        })
        .await;
        assert_eq!(result.unwrap(), 2);
        assert_eq!(calls.load(Ordering::SeqCst), 3);
    }

    #[tokio::test]
    async fn gives_up_after_budget() {
        let result: Result<(), UniError> = retry_call(2, |_| async { Err(rate_limited()) }).await;
        assert!(matches!(result, Err(UniError::RateLimited { .. })));
    }

    #[tokio::test]
    async fn non_retryable_fails_at_once() {
        let calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        let result: Result<(), UniError> = retry_call(3, |_| {
            counter.fetch_add(1, Ordering::SeqCst);
            async { Err(UniError::Authentication { provider: "test" }) }
        })
        .await;
        assert!(matches!(result, Err(UniError::Authentication { .. })));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    }
}
