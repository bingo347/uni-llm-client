//! Stream a chat completion from one of the supported providers.
//!
//! ```sh
//! cargo run --example streaming
//! ```

#[macro_use]
mod common;

use futures_util::StreamExt;
use uni_llm_client::{ChatRequest, Message, UniError, UniEvent};

#[tokio::main]
async fn main() -> Result<(), UniError> {
    let prompt = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "Count from one to five, one word per line.".to_owned());

    with_client!(client {
        let request = ChatRequest::new(vec![Message::user(prompt)]).max_tokens(256);
        let mut stream = client.chat_stream(&request);
        while let Some(event) = stream.next().await {
            match event? {
                UniEvent::TextDelta(text) | UniEvent::ThinkingDelta(text) => print!("{text}"),
                UniEvent::ToolCallDelta(delta) => println!("tool call: {delta:?}"),
                UniEvent::Usage(usage) => println!("usage: {usage:?}"),
                UniEvent::Done(reason) => println!("done: {reason:?}"),
            }
        }
    });

    Ok(())
}
