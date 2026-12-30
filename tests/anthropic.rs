//! Wiremock integration tests for the Anthropic adapter.

use futures_util::StreamExt;
use serde_json::{Value, json};
use uni_llm_client::{
    Anthropic, AnthropicBuilder, ChatRequest, ContentPart, FinishReason, Message, ToolCall,
    ToolDefinition, ToolResult, UniClient, UniError, UniEvent, Usage,
};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

type Client = UniClient<Anthropic>;

fn client(server: &MockServer) -> Client {
    AnthropicBuilder::new()
        .api_key("sk-ant-test")
        .model("claude-sonnet-4-5")
        .base_url(server.uri())
        .build()
}

fn sse(body: &str) -> ResponseTemplate {
    ResponseTemplate::new(200)
        .insert_header("content-type", "text/event-stream")
        .set_body_string(body.to_owned())
}

fn message_response() -> Value {
    json!({
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [{"type": "text", "text": "Sunny in Moscow."}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 11, "output_tokens": 5}
    })
}

#[tokio::test]
async fn maps_message_response() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(message_response()))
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
        Some((11, 5))
    );
}

#[tokio::test]
async fn sends_headers_and_system_message() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(message_response()))
        .mount(&server)
        .await;

    let request = ChatRequest::new(vec![Message::system("be nice"), Message::user("Weather?")])
        .max_tokens(256);
    client(&server).chat(&request).await.unwrap();

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests[0].headers["x-api-key"], "sk-ant-test");
    assert_eq!(requests[0].headers["anthropic-version"], "2023-06-01");
    let body = requests[0].body_json::<Value>().unwrap();
    assert_eq!(body["system"], "be nice");
    assert_eq!(body["max_tokens"], 256);
    assert_eq!(body["messages"][0]["role"], "user");
    assert_eq!(body["messages"][0]["content"][0]["type"], "text");
}

#[tokio::test]
async fn maps_tool_use_and_tool_results() {
    let server = MockServer::start().await;
    let value = json!({
        "id": "msg_2",
        "model": "claude-sonnet-4-5",
        "content": [{
            "type": "tool_use",
            "id": "tu_1",
            "name": "weather",
            "input": {"city": "Moscow"}
        }],
        "stop_reason": "tool_use",
        "usage": {"input_tokens": 4, "output_tokens": 2}
    });
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_json(value))
        .mount(&server)
        .await;

    let messages = vec![
        Message::user("Weather?"),
        Message::assistant("").push(ContentPart::ToolCall(ToolCall {
            id: "tu_1".to_owned(),
            name: "weather".to_owned(),
            arguments: json!({"city": "Moscow"}),
        })),
        Message::tool_result("tu_1", "sunny"),
    ];
    let response = client(&server)
        .chat(&ChatRequest::new(messages))
        .await
        .unwrap();

    assert_eq!(response.finish_reason, Some(FinishReason::ToolCalls));
    assert_eq!(response.tool_calls.len(), 1);
    assert_eq!(response.tool_calls[0].name, "weather");

    let requests = server.received_requests().await.unwrap();
    let body = requests[0].body_json::<Value>().unwrap();
    assert_eq!(body["messages"][1]["content"][0]["type"], "tool_use");
    assert_eq!(body["messages"][2]["role"], "user");
    assert_eq!(body["messages"][2]["content"][0]["type"], "tool_result");
    assert_eq!(body["messages"][2]["content"][0]["tool_use_id"], "tu_1");
}

#[tokio::test]
async fn maps_authentication_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
        .respond_with(ResponseTemplate::new(401).set_body_json(json!({
            "type": "error",
            "error": {"type": "authentication_error", "message": "invalid key"}
        })))
        .mount(&server)
        .await;

    let error = client(&server)
        .chat(&ChatRequest::new(vec![Message::user("hi")]))
        .await
        .unwrap_err();
    assert!(matches!(error, UniError::Authentication { .. }));
    assert_eq!(error.provider(), "anthropic");
}

#[tokio::test]
async fn streams_typed_events() {
    let server = MockServer::start().await;
    let body = concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":10}}}\n\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"He\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"llo\"}}\n\n",
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":3}}\n\n",
        "data: {\"type\":\"message_stop\"}\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/v1/messages"))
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
    assert!(events.iter().any(|e| matches!(
        e,
        UniEvent::Usage(Usage {
            input_tokens: 10,
            output_tokens: 3
        })
    )));
    assert!(matches!(
        events.last(),
        Some(UniEvent::Done(Some(FinishReason::Stop)))
    ));
}

#[tokio::test]
async fn lists_models() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "data": [{"id": "claude-sonnet-4-5"}, {"id": "claude-opus-4-5"}]
        })))
        .mount(&server)
        .await;

    let models = client(&server).models().await.unwrap();
    let ids: Vec<_> = models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["claude-sonnet-4-5", "claude-opus-4-5"]);
}

#[allow(dead_code)]
fn unused_types() {
    let _ = ToolDefinition::new("x", json!({}));
    let _ = ToolResult {
        call_id: String::new(),
        name: None,
        content: Vec::new(),
    };
}
