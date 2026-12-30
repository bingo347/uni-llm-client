//! Chat with one of the supported providers through the unified
//! [`Chat`](uni_llm_client::Chat) trait.
//!
//! ```sh
//! cargo run --example chat                                  # local Ollama
//! OPENAI_API_KEY=sk-... UNI_PROVIDER=openai cargo run --example chat "Why Rust?"
//! ```

#[macro_use]
mod common;

use uni_llm_client::{ChatRequest, Message, UniError};

#[tokio::main]
async fn main() -> Result<(), UniError> {
    let prompt = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "Reply with the single word: pong".to_owned());

    // The same request for every provider; the client default model
    // fills in when the request carries none.
    with_client!(client {
        let request = ChatRequest::new(vec![Message::user(prompt)]).max_tokens(256);
        let response = client.chat(&request).await?;
        println!("{}", response.text());
    });

    Ok(())
}
