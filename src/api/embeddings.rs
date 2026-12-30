//! Embeddings operation.

use crate::{ModelId, UniError};
use serde_json::{Map, Value};
use std::future::Future;

/// Embedding of texts.
pub trait Embeddings: Send + Sync {
    /// Embeds the input texts.
    ///
    /// `default_model` is applied when the request carries no model.
    fn embeddings(
        &self,
        req: &EmbeddingsRequest,
        default_model: Option<&ModelId>,
    ) -> impl Future<Output = Result<Vec<Embedding>, UniError>> + Send;
}

/// An embeddings request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmbeddingsRequest {
    /// Model to use; `None` falls back to the client's default model.
    pub model: Option<ModelId>,
    /// Texts to embed.
    pub inputs: Vec<String>,
    /// Provider-specific extra body fields (escape hatch).
    pub extra: Map<String, Value>,
}

/// One embedding vector.
#[derive(Debug, Clone, PartialEq)]
pub struct Embedding {
    /// Position of the input text this vector belongs to.
    pub index: usize,
    /// The vector.
    pub vector: Vec<f32>,
}

impl EmbeddingsRequest {
    /// Creates an embeddings request for the given inputs.
    #[must_use]
    pub fn new(inputs: Vec<String>) -> Self {
        Self {
            model: None,
            inputs,
            extra: Map::new(),
        }
    }

    /// Sets the model.
    #[must_use]
    pub fn model(mut self, model: impl Into<ModelId>) -> Self {
        self.model = Some(model.into());
        self
    }

    /// Sets a provider-specific extra body field.
    #[must_use]
    pub fn extra(mut self, key: impl Into<String>, value: Value) -> Self {
        self.extra.insert(key.into(), value);
        self
    }
}
