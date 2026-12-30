//! Wiremock integration tests for the Ollama adapter.

use futures_util::StreamExt;
use serde_json::{Value, json};
use uni_llm_client::{
    ChatRequest, EmbeddingsRequest, FinishReason, GenerateRequest, Message, Ollama, OllamaBuilder,
    UniClient, UniEvent, Usage,
};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

type Client = UniClient<Ollama>;

fn client(server: &MockServer) -> Client {
    OllamaBuilder::new()
        .base_url(server.uri())
        .model("llama3.2")
        .build()
}

#[tokio::test]
async fn maps_chat_response() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "llama3.2",
            "created_at": "2025-01-01T00:00:00Z",
            "message": {"role": "assistant", "content": "Sunny in Moscow."},
            "done": true,
            "prompt_eval_count": 8,
            "eval_count": 4
        })))
        .mount(&server)
        .await;

    let response = client(&server)
        .chat(&ChatRequest::new(vec![Message::user("Weather?")]))
        .await
        .unwrap();

    assert_eq!(response.text(), "Sunny in Moscow.");
    assert_eq!(response.finish_reason, Some(FinishReason::Stop));
    assert_eq!(
        response.usage.map(|u| (u.input_tokens, u.output_tokens)),
        Some((8, 4))
    );

    let requests = server.received_requests().await.unwrap();
    let body = requests[0].body_json::<Value>().unwrap();
    assert_eq!(body["model"], "llama3.2");
    assert_eq!(body["messages"][0]["role"], "user");
    assert_eq!(body["messages"][0]["content"], "Weather?");
}

#[tokio::test]
async fn streams_ndjson_lines() {
    let server = MockServer::start().await;
    let body = concat!(
        "{\"message\":{\"role\":\"assistant\",\"content\":\"Hel\"},\"done\":false}\n",
        "{\"message\":{\"role\":\"assistant\",\"content\":\"lo\"},\"done\":true,",
        "\"prompt_eval_count\":5,\"eval_count\":2}\n"
    );
    Mock::given(method("POST"))
        .and(path("/api/chat"))
        .respond_with(ResponseTemplate::new(200).set_body_string(body))
        .mount(&server)
        .await;

    let mut stream = client(&server).chat_stream(&ChatRequest::new(vec![Message::user("hi")]));
    let mut events = Vec::new();
    while let Some(event) = stream.next().await {
        events.push(event.unwrap());
    }

    let texts = events
        .iter()
        .map(|e| match e {
            UniEvent::TextDelta(text) => text.as_str(),
            _ => "",
        })
        .collect::<String>();
    assert_eq!(texts, "Hello");
    assert!(events.iter().any(|e| matches!(
        e,
        UniEvent::Usage(Usage {
            input_tokens: 5,
            output_tokens: 2
        })
    )));
    assert!(matches!(
        events.last(),
        Some(UniEvent::Done(Some(FinishReason::Stop)))
    ));
}

#[tokio::test]
async fn generate_uses_generate_endpoint() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/generate"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "llama3.2",
            "created_at": "2025-01-01T00:00:00Z",
            "response": "Generated text.",
            "done": true,
            "prompt_eval_count": 3,
            "eval_count": 2
        })))
        .mount(&server)
        .await;

    let response = client(&server)
        .generate(&GenerateRequest::new("say hi"))
        .await
        .unwrap();
    assert_eq!(response.content, "Generated text.");

    let requests = server.received_requests().await.unwrap();
    let body = requests[0].body_json::<Value>().unwrap();
    assert_eq!(body["prompt"], "say hi");
}

#[tokio::test]
async fn embeddings_use_embed_endpoint() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/api/embed"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "nomic-embed-text",
            "embeddings": [[0.1, 0.2], [0.3, 0.4]]
        })))
        .mount(&server)
        .await;

    let embeddings = client(&server)
        .embeddings(&EmbeddingsRequest::new(vec![
            "a".to_owned(),
            "b".to_owned(),
        ]))
        .await
        .unwrap();

    assert_eq!(embeddings[0].vector, vec![0.1f32, 0.2]);
    assert_eq!(embeddings[1].vector, vec![0.3f32, 0.4]);
}

#[tokio::test]
async fn lists_models_from_tags() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/tags"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "models": [{"name": "llama3.2", "model": "llama3.2"}, {"name": "nomic-embed-text"}]
        })))
        .mount(&server)
        .await;

    let models = client(&server).models().await.unwrap();
    let ids: Vec<_> = models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["llama3.2", "nomic-embed-text"]);
}
