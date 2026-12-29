//! The universal client, default-model markers and retry logic.

use crate::{
    Chat, ChatRequest, ChatResponse, Embedding, Embeddings, EmbeddingsRequest, Generate,
    GenerateRequest, GenerateResponse, ModelId, ModelInfo, Models, Provider, UniError, UniStream,
};
use std::{future::Future, marker::PhantomData, time::Duration};

/// Marker: the client has **no** default model.
///
/// Calls on `UniClient<P, NoModel>` take the model as an argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WithoutDefaultModel;

/// Marker: the client **has** a default model.
///
/// Calls on `UniClient<P, WithModel>` may omit the model in the request;
/// the client's default is used instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WithDefaultModel;

/// A universal LLM client over a [`Provider`].
///
/// Generic over the provider type `P` (zero-cost dispatch, no enum) and
/// the default-model marker `M`. Constructed through the per-provider
/// builders ([`OpenAiBuilder`](crate::providers::openai::OpenAiBuilder) and
/// siblings); `.model(...)` on a builder yields the `WithModel` variant.
#[derive(Debug, Clone)]
pub struct UniClient<P, M = WithoutDefaultModel> {
    provider: P,
    default_model: Option<ModelId>,
    retry: usize,
    marker: PhantomData<fn() -> M>,
}

impl<P, M> UniClient<P, M> {
    pub(crate) fn new(provider: P, default_model: Option<ModelId>, retry: usize) -> Self {
        Self {
            provider,
            default_model,
            retry,
            marker: PhantomData,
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
    pub fn default_model(&self) -> Option<&str> {
        self.default_model.as_deref()
    }
}

impl<P: Provider + Models, M> UniClient<P, M> {
    /// Lists the models available through the provider.
    ///
    /// # Errors
    ///
    /// Errors from the provider's models endpoint.
    pub async fn models(&self) -> Result<Vec<ModelInfo>, UniError> {
        retry_call(self.retry, |_| self.provider.models()).await
    }
}

impl<P: Provider + Chat> UniClient<P, WithDefaultModel> {
    /// Chat; the request model is optional (client default applies).
    ///
    /// # Errors
    ///
    /// Errors from the provider's chat endpoint.
    pub async fn chat(&self, req: ChatRequest) -> Result<ChatResponse, UniError> {
        let req = req.with_default_model(self.default_model());
        retry_call(self.retry, |_| self.provider.chat(&req)).await
    }

    /// Streaming chat; the request model is optional.
    ///
    /// Not retried: a stream is committed once it starts.
    pub fn chat_stream(&self, req: ChatRequest) -> UniStream {
        self.provider
            .chat_stream(&req.with_default_model(self.default_model()))
    }
}

impl<P: Provider + Generate> UniClient<P, WithDefaultModel> {
    /// Generate; the request model is optional.
    ///
    /// # Errors
    ///
    /// Errors from the provider's generation endpoint.
    pub async fn generate(&self, req: GenerateRequest) -> Result<GenerateResponse, UniError> {
        let req = req.with_default_model(self.default_model());
        retry_call(self.retry, |_| self.provider.generate(&req)).await
    }
}

impl<P: Provider + Embeddings> UniClient<P, WithDefaultModel> {
    /// Embeddings; the request model is optional.
    ///
    /// # Errors
    ///
    /// Errors from the provider's embeddings endpoint.
    pub async fn embeddings(&self, req: EmbeddingsRequest) -> Result<Vec<Embedding>, UniError> {
        let req = req.with_default_model(self.default_model());
        retry_call(self.retry, |_| self.provider.embeddings(&req)).await
    }
}

impl<P: Provider + Chat> UniClient<P, WithoutDefaultModel> {
    /// Chat with an explicit model.
    ///
    /// # Errors
    ///
    /// Errors from the provider's chat endpoint.
    pub async fn chat(
        &self,
        model: impl Into<ModelId>,
        req: ChatRequest,
    ) -> Result<ChatResponse, UniError> {
        let req = req.model(model);
        retry_call(self.retry, |_| self.provider.chat(&req)).await
    }

    /// Streaming chat with an explicit model.
    pub fn chat_stream(&self, model: impl Into<ModelId>, req: ChatRequest) -> UniStream {
        self.provider.chat_stream(&req.model(model))
    }
}

impl<P: Provider + Generate> UniClient<P, WithoutDefaultModel> {
    /// Generate with an explicit model.
    ///
    /// # Errors
    ///
    /// Errors from the provider's generation endpoint.
    pub async fn generate(
        &self,
        model: impl Into<ModelId>,
        req: GenerateRequest,
    ) -> Result<GenerateResponse, UniError> {
        let req = req.model(model);
        retry_call(self.retry, |_| self.provider.generate(&req)).await
    }
}

impl<P: Provider + Embeddings> UniClient<P, WithoutDefaultModel> {
    /// Embeddings with an explicit model.
    ///
    /// # Errors
    ///
    /// Errors from the provider's embeddings endpoint.
    pub async fn embeddings(
        &self,
        model: impl Into<ModelId>,
        req: EmbeddingsRequest,
    ) -> Result<Vec<Embedding>, UniError> {
        let req = req.model(model);
        retry_call(self.retry, |_| self.provider.embeddings(&req)).await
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
