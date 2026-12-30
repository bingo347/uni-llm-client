//! Wiremock integration tests for the `DeepSeek` adapter.

use futures_util::StreamExt;
use serde_json::{Value, json};
use uni_llm_client::{
    ChatRequest, DeepSeek, DeepSeekBuilder, FinishReason, Message, UniClient, UniError, UniEvent,
};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

type Client = UniClient<DeepSeek>;

fn client(server: &MockServer) -> Client {
    DeepSeekBuilder::new()
        .api_key("sk-ds-test")
        .base_url(server.uri())
        .model("deepseek-chat")
        .build()
}

fn sse(body: &str) -> ResponseTemplate {
    ResponseTemplate::new(200)
        .insert_header("content-type", "text/event-stream")
        .set_body_string(body.to_owned())
}

#[tokio::test]
async fn maps_chat_response_with_reasoning() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "gen_1",
            "model": "deepseek-chat",
            "choices": [{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "Answer.",
                    "reasoning_content": "Thinking..."
                },
                "finish_reason": "stop"
            }],
            "usage": {"prompt_tokens": 5, "completion_tokens": 7}
        })))
        .mount(&server)
        .await;

    let response = client(&server)
        .chat(&ChatRequest::new(vec![Message::user("Why?")]))
        .await
        .unwrap();

    assert_eq!(response.text(), "Answer.");
    assert_eq!(response.reasoning.as_deref(), Some("Thinking..."));
    assert_eq!(response.finish_reason, Some(FinishReason::Stop));

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests[0].headers["authorization"], "Bearer sk-ds-test");
    let body = requests[0].body_json::<Value>().unwrap();
    assert_eq!(body["model"], "deepseek-chat");
    assert_eq!(body["messages"][0]["role"], "user");
    assert_eq!(body["messages"][0]["content"][0]["type"], "text");
    assert_eq!(body["messages"][0]["content"][0]["text"], "Why?");
}

#[tokio::test]
async fn maps_rate_limit_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(429).set_body_json(json!({
            "error": {"message": "rate limited", "type": "rate_limit_error"}
        })))
        .mount(&server)
        .await;

    let error = client(&server)
        .chat(&ChatRequest::new(vec![Message::user("hi")]))
        .await
        .unwrap_err();
    assert!(matches!(error, UniError::RateLimited { .. }));
    assert_eq!(error.provider(), "deepseek");
}

#[tokio::test]
async fn streams_chat_deltas() {
    let server = MockServer::start().await;
    let body = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(sse(body))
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
    assert!(matches!(
        events.last(),
        Some(UniEvent::Done(Some(FinishReason::Stop)))
    ));
}

#[tokio::test]
async fn lists_models() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "deepseek-chat"}, {"id": "deepseek-reasoner"}]
        })))
        .mount(&server)
        .await;

    let models = client(&server).models().await.unwrap();
    let ids: Vec<_> = models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["deepseek-chat", "deepseek-reasoner"]);
}
