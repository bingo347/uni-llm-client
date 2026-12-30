//! Embed texts through the unified [`Embeddings`](uni_llm_client::Embeddings)
//! trait. Anthropic and `DeepSeek` have no embeddings endpoint, so the
//! dispatch reports that for them.
//!
//! ```sh
//! UNI_PROVIDER=ollama cargo run --example embeddings
//! ```

#[macro_use]
mod common;

use uni_llm_client::{EmbeddingsRequest, UniError};

#[tokio::main]
async fn main() -> Result<(), UniError> {
    let mut inputs: Vec<String> = std::env::args().skip(1).collect();
    if inputs.is_empty() {
        inputs = vec![
            "The quick brown fox".to_owned(),
            "jumps over the lazy dog".to_owned(),
        ];
    }

    with_embeddings_client!(client {
        let embeddings = client.embeddings(&EmbeddingsRequest::new(inputs)).await?;
        for embedding in embeddings {
            println!(
                "[{}] {} dimensions, first: {:?}",
                embedding.index,
                embedding.vector.len(),
                embedding.vector.first(),
            );
        }
    });

    Ok(())
}
