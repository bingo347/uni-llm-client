//! Models-listing operation.

use crate::UniError;
use std::future::Future;

/// Listing of models available through the provider.
pub trait Models: Send + Sync {
    /// Lists the models available to the configured credentials.
    fn models(&self) -> impl Future<Output = Result<Vec<ModelInfo>, UniError>> + Send;
}

/// An entry of the provider's model list.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    /// Model identifier usable in requests.
    pub id: String,
}
