//! Shared example helpers.
//!
//! The examples pick a provider at runtime via `UNI_PROVIDER`
//! (`openai`, `anthropic`, `gemini`, `ollama` or `deepseek`; default
//! `ollama`). The model comes from `MODEL` and API keys from
//! `<PROVIDER>_API_KEY` variables (e.g. `OPENAI_API_KEY`); Ollama needs
//! no key at all.
// Each example imports the whole module but uses only one macro.
#![allow(unused_macros)]

/// An environment variable that is set and not blank.
fn env(name: &str) -> Option<String> {
    std::env::var(name)
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
}

/// The selected provider name.
pub fn provider() -> String {
    env("UNI_PROVIDER").unwrap_or_else(|| "ollama".to_owned())
}

/// The model override, or the per-example fallback.
pub fn model(fallback: &str) -> String {
    env("MODEL").unwrap_or_else(|| fallback.to_owned())
}

/// The API key for a provider; a provider that needs no key simply
/// leaves the variable unset.
pub fn api_key(name: &str) -> Option<String> {
    env(&format!("{name}_API_KEY"))
}

/// The base URL override for the selected provider.
pub fn base_url() -> Option<String> {
    env("BASE_URL")
}

/// Runs the given body against the client of the selected provider.
///
/// The body is pasted into the matching arm with `client` bound to a
/// fully built `UniClient` of that provider's concrete type — the point
/// of the examples: the same request code, five providers.
///
/// ```ignore
/// with_client!(client {
///     let response = client.chat(&ChatRequest::new(vec![Message::user("Hi")])).await?;
///     println!("{}", response.text());
/// })
/// ```
macro_rules! with_client {
    ($client:ident $($body:tt)*) => {
        match common::provider().as_str() {
            #[cfg(feature = "openai")]
            "openai" => {
                let mut builder = uni_llm_client::OpenAiBuilder::new()
                    .model(common::model("gpt-4o-mini"));
                if let Some(base_url) = common::base_url() {
                    builder = builder.base_url(base_url);
                }
                if let Some(key) = common::api_key("OPENAI") {
                    builder = builder.api_key(key);
                }
                let $client = builder.build();
                $($body)*
            }
            #[cfg(feature = "anthropic")]
            "anthropic" => {
                let mut builder = uni_llm_client::AnthropicBuilder::new()
                    .model(common::model("claude-sonnet-4-5"));
                if let Some(base_url) = common::base_url() {
                    builder = builder.base_url(base_url);
                }
                if let Some(key) = common::api_key("ANTHROPIC") {
                    builder = builder.api_key(key);
                }
                let $client = builder.build();
                $($body)*
            }
            #[cfg(feature = "gemini")]
            "gemini" => {
                let mut builder = uni_llm_client::GeminiBuilder::new()
                    .model(common::model("gemini-2.0-flash"));
                if let Some(base_url) = common::base_url() {
                    builder = builder.base_url(base_url);
                }
                if let Some(key) = common::api_key("GEMINI") {
                    builder = builder.api_key(key);
                }
                let $client = builder.build();
                $($body)*
            }
            #[cfg(feature = "ollama")]
            "ollama" => {
                let mut builder = uni_llm_client::OllamaBuilder::new()
                    .model(common::model("llama3.2"));
                if let Some(base_url) = common::base_url() {
                    builder = builder.base_url(base_url);
                }
                let $client = builder.build();
                $($body)*
            }
            #[cfg(feature = "deepseek")]
            "deepseek" => {
                let mut builder = uni_llm_client::DeepSeekBuilder::new()
                    .model(common::model("deepseek-chat"));
                if let Some(base_url) = common::base_url() {
                    builder = builder.base_url(base_url);
                }
                if let Some(key) = common::api_key("DEEPSEEK") {
                    builder = builder.api_key(key);
                }
                let $client = builder.build();
                $($body)*
            }
            other => {
                eprintln!("unknown provider {other:?} (expected openai, anthropic, gemini, ollama or deepseek)");
                std::process::exit(2)
            }
        }
    };
}

/// Like [`with_client!`], but restricted to the providers that offer an
/// embeddings endpoint; Anthropic and `DeepSeek` report that instead.
macro_rules! with_embeddings_client {
    ($client:ident $($body:tt)*) => {
        match common::provider().as_str() {
            #[cfg(feature = "openai")]
            "openai" => {
                let mut builder = uni_llm_client::OpenAiBuilder::new()
                    .model(common::model("text-embedding-3-small"));
                if let Some(base_url) = common::base_url() {
                    builder = builder.base_url(base_url);
                }
                if let Some(key) = common::api_key("OPENAI") {
                    builder = builder.api_key(key);
                }
                let $client = builder.build();
                $($body)*
            }
            #[cfg(feature = "gemini")]
            "gemini" => {
                let mut builder = uni_llm_client::GeminiBuilder::new()
                    .model(common::model("gemini-embedding-001"));
                if let Some(base_url) = common::base_url() {
                    builder = builder.base_url(base_url);
                }
                if let Some(key) = common::api_key("GEMINI") {
                    builder = builder.api_key(key);
                }
                let $client = builder.build();
                $($body)*
            }
            #[cfg(feature = "ollama")]
            "ollama" => {
                let $client = uni_llm_client::OllamaBuilder::new()
                    .model(common::model("nomic-embed-text"))
                    .build();
                $($body)*
            }
            #[cfg(feature = "anthropic")]
            "anthropic" => {
                eprintln!("the Anthropic Messages API has no embeddings endpoint");
                std::process::exit(2)
            }
            #[cfg(feature = "deepseek")]
            "deepseek" => {
                eprintln!("the DeepSeek API has no embeddings endpoint");
                std::process::exit(2)
            }
            other => {
                eprintln!("unknown provider {other:?} (expected openai, anthropic, gemini, ollama or deepseek)");
                std::process::exit(2)
            }
        }
    };
}
