//! Wiremock integration tests for the `OpenAI` adapter.

use futures_util::StreamExt;
use serde_json::{Value, json};
use uni_llm_client::{
    ChatRequest, EmbeddingsRequest, FinishReason, GenerateRequest, Message, OpenAi, OpenAiBuilder,
    ToolDefinition, UniClient, UniError, UniEvent, Usage,
};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

type Client = UniClient<OpenAi>;

fn client(server: &MockServer) -> Client {
    OpenAiBuilder::new()
        .api_key("sk-test")
        .base_url(format!("{}/v1", server.uri()))
        .model("gpt-4o")
        .build()
}

fn sse(body: &str) -> ResponseTemplate {
    ResponseTemplate::new(200)
        .insert_header("content-type", "text/event-stream")
        .set_body_string(body.to_owned())
}

fn chat_response() -> Value {
    json!({
        "id": "chatcmpl_1",
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "Sunny in Moscow."},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 9, "completion_tokens": 4}
    })
}

#[tokio::test]
async fn maps_chat_response() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_response()))
        .mount(&server)
        .await;

    let response = client(&server)
        .chat(&ChatRequest::new(vec![Message::user("Weather?")]))
        .await
        .unwrap();

    assert_eq!(response.text(), "Sunny in Moscow.");
    assert_eq!(response.model, "gpt-4o".into());
    assert_eq!(response.finish_reason, Some(FinishReason::Stop));
    assert_eq!(
        response.usage.map(|u| (u.input_tokens, u.output_tokens)),
        Some((9, 4))
    );
}

#[tokio::test]
async fn sends_expected_request_body() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_response()))
        .mount(&server)
        .await;

    let request = ChatRequest::new(vec![Message::user("Weather?")])
        .max_tokens(128)
        .temperature(0.5)
        .tool(ToolDefinition::new(
            "weather",
            json!({"type": "object", "properties": {"city": {"type": "string"}}}),
        ));
    client(&server).chat(&request).await.unwrap();

    let requests = server.received_requests().await.unwrap();
    let body = requests[0].body_json::<Value>().unwrap();
    assert_eq!(body["model"], "gpt-4o");
    assert_eq!(body["max_completion_tokens"], 128);
    assert_eq!(body["temperature"], json!(0.5));
    assert_eq!(body["messages"][0]["role"], "user");
    assert_eq!(body["tools"][0]["type"], "function");
    assert_eq!(body["tools"][0]["function"]["name"], "weather");
}

#[tokio::test]
async fn maps_tool_calls_in_response() {
    let server = MockServer::start().await;
    let value = json!({
        "model": "gpt-4o",
        "choices": [{
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "weather", "arguments": "{\"city\":\"Moscow\"}"}
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(value))
        .mount(&server)
        .await;

    let response = client(&server)
        .chat(&ChatRequest::new(vec![Message::user("Weather?")]))
        .await
        .unwrap();

    assert_eq!(response.tool_calls.len(), 1);
    let call = &response.tool_calls[0];
    assert_eq!(call.id, "call_1");
    assert_eq!(call.name, "weather");
    assert_eq!(call.arguments, json!({"city": "Moscow"}));
    assert_eq!(response.finish_reason, Some(FinishReason::ToolCalls));
}

#[tokio::test]
async fn maps_missing_model_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(404).set_body_json(json!({
            "error": {"message": "The model `gpt-4o` does not exist"}
        })))
        .mount(&server)
        .await;

    let error = client(&server)
        .chat(&ChatRequest::new(vec![Message::user("hi")]))
        .await
        .unwrap_err();

    assert!(matches!(error, UniError::ModelNotFound { .. }));
    assert_eq!(error.provider(), "openai");
}

#[tokio::test]
async fn streams_chat_with_usage_and_done() {
    let server = MockServer::start().await;
    let body = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":7,\"completion_tokens\":2}}\n\n",
        "data: [DONE]\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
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
    assert!(
        events
            .iter()
            .any(|e| matches!(e, UniEvent::Usage(Usage { .. })))
    );
    assert!(matches!(
        events.last(),
        Some(UniEvent::Done(Some(FinishReason::Stop)))
    ));
}

#[tokio::test]
async fn generate_uses_responses_api() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "resp_1",
            "model": "gpt-4o",
            "status": "completed",
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": "Generated text."}]
            }]
        })))
        .mount(&server)
        .await;

    let response = client(&server)
        .generate(&GenerateRequest::new("say hi"))
        .await
        .unwrap();
    assert_eq!(response.content, "Generated text.");
}

#[tokio::test]
async fn embeddings_sorted_by_index() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/embeddings"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "model": "text-embedding-3-small",
            "data": [
                {"index": 1, "embedding": [0.2, 0.3]},
                {"index": 0, "embedding": [0.1, 0.4]}
            ]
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

    assert_eq!(embeddings.len(), 2);
    assert_eq!(embeddings[0].index, 0);
    assert_eq!(embeddings[0].vector, vec![0.1f32, 0.4]);
    assert_eq!(embeddings[1].index, 1);
}

#[tokio::test]
async fn lists_models() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "object": "list",
            "data": [{"id": "gpt-4o", "object": "model"}, {"id": "gpt-4o-mini"}]
        })))
        .mount(&server)
        .await;

    let models = client(&server).models().await.unwrap();
    let ids: Vec<_> = models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["gpt-4o", "gpt-4o-mini"]);
}

#[tokio::test]
async fn keyless_client_sends_no_authorization() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(chat_response()))
        .mount(&server)
        .await;

    // No `.api_key(...)` — a local server or gateway without auth.
    let client: Client = OpenAiBuilder::new()
        .base_url(format!("{}/v1", server.uri()))
        .model("gpt-4o")
        .build();
    client
        .chat(&ChatRequest::new(vec![Message::user("Weather?")]))
        .await
        .unwrap();

    let requests = server.received_requests().await.unwrap();
    assert!(!requests[0].headers.contains_key("authorization"));
}
