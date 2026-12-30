//! Live integration tests against the real provider APIs.
//!
//! Enabled with `--features live-tests`; every test is additionally
//! `#[ignore]`d and runs explicitly:
//!
//! ```sh
//! OPENAI_API_KEY=... cargo test --features live-tests -- --ignored
//! ```
//!
//! Keys come from environment variables; tests that find no key fail
//! with a clear message rather than being skipped silently.

#![cfg(feature = "live-tests")]

use uni_llm_client::{ChatRequest, EmbeddingsRequest, GenerateRequest, Message};

fn require_env(name: &str) -> String {
    std::env::var(name).unwrap_or_else(|_| panic!("missing environment variable {name}"))
}

fn question() -> ChatRequest {
    ChatRequest::new(vec![Message::user("Reply with the single word: pong")]).max_tokens(64)
}

#[cfg(feature = "openai")]
#[tokio::test]
#[ignore = "live API call"]
async fn live_openai_chat() {
    let client = uni_llm_client::OpenAiBuilder::new()
        .api_key(require_env("OPENAI_API_KEY"))
        .model("gpt-4o-mini")
        .build();
    let response = client.chat(&question()).await.unwrap();
    assert_ne!(response.text().trim(), "");
}

#[cfg(feature = "openai")]
#[tokio::test]
#[ignore = "live API call"]
async fn live_openai_models() {
    let client = uni_llm_client::OpenAiBuilder::new()
        .api_key(require_env("OPENAI_API_KEY"))
        .model("gpt-4o-mini")
        .build();
    assert_ne!(
        client.models().await.unwrap(),
        [] as [uni_llm_client::ModelInfo; 0]
    );
}

#[cfg(feature = "anthropic")]
#[tokio::test]
#[ignore = "live API call"]
async fn live_anthropic_chat() {
    let client = uni_llm_client::AnthropicBuilder::new()
        .api_key(require_env("ANTHROPIC_API_KEY"))
        .model("claude-sonnet-4-5")
        .build();
    let response = client.chat(&question()).await.unwrap();
    assert_ne!(response.text().trim(), "");
}

#[cfg(feature = "gemini")]
#[tokio::test]
#[ignore = "live API call"]
async fn live_gemini_chat() {
    let client = uni_llm_client::GeminiBuilder::new()
        .api_key(require_env("GEMINI_API_KEY"))
        .model("gemini-2.0-flash")
        .build();
    let response = client.chat(&question()).await.unwrap();
    assert_ne!(response.text().trim(), "");
}

#[cfg(feature = "gemini")]
#[tokio::test]
#[ignore = "live API call"]
async fn live_gemini_embeddings() {
    let client = uni_llm_client::GeminiBuilder::new()
        .api_key(require_env("GEMINI_API_KEY"))
        .model("gemini-embedding-001")
        .build();
    let embeddings = client
        .embeddings(&EmbeddingsRequest::new(vec!["hello".to_owned()]))
        .await
        .unwrap();
    assert_ne!(embeddings[0].vector, [] as [f32; 0]);
}

#[cfg(feature = "deepseek")]
#[tokio::test]
#[ignore = "live API call"]
async fn live_deepseek_chat() {
    let client = uni_llm_client::DeepSeekBuilder::new()
        .api_key(require_env("DEEPSEEK_API_KEY"))
        .model("deepseek-chat")
        .build();
    let response = client.chat(&question()).await.unwrap();
    assert_ne!(response.text().trim(), "");
}

#[cfg(feature = "ollama")]
#[tokio::test]
#[ignore = "live API call"]
async fn live_ollama_chat() {
    // Ollama runs locally; optional model override.
    let model = std::env::var("OLLAMA_MODEL").unwrap_or_else(|_| "llama3.2".to_owned());
    let client = uni_llm_client::OllamaBuilder::new().model(model).build();
    let response = client.chat(&question()).await.unwrap();
    assert_ne!(response.text().trim(), "");
}

#[cfg(feature = "ollama")]
#[tokio::test]
#[ignore = "live API call"]
async fn live_ollama_generate() {
    let model = std::env::var("OLLAMA_MODEL").unwrap_or_else(|_| "llama3.2".to_owned());
    let client = uni_llm_client::OllamaBuilder::new().model(model).build();
    let response = client
        .generate(&GenerateRequest::new("Say pong."))
        .await
        .unwrap();
    assert_ne!(response.content.trim(), "");
}
