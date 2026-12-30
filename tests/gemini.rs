//! Wiremock integration tests for the Gemini adapter.

use futures_util::StreamExt;
use serde_json::{Value, json};
use uni_llm_client::{
    ChatRequest, ContentPart, EmbeddingsRequest, FinishReason, Gemini, GeminiBuilder, Message,
    ToolCall, UniClient, UniError, UniEvent, Usage,
};
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

type Client = UniClient<Gemini>;

fn client(server: &MockServer) -> Client {
    GeminiBuilder::new()
        .api_key("goog-test")
        .base_url(format!("{}/v1beta", server.uri()))
        .model("gemini-2.0-flash")
        .build()
}

fn sse(body: &str) -> ResponseTemplate {
    ResponseTemplate::new(200)
        .insert_header("content-type", "text/event-stream")
        .set_body_string(body.to_owned())
}

#[tokio::test]
async fn maps_generate_content_response() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1beta/models/gemini-2.0-flash:generateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [{"text": "Sunny in Moscow."}]
                },
                "finishReason": "STOP"
            }],
            "usageMetadata": {"promptTokenCount": 6, "candidatesTokenCount": 4}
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
        Some((6, 4))
    );
}

#[tokio::test]
async fn sends_contents_and_api_key() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1beta/models/gemini-2.0-flash:generateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{"content": {"role": "model", "parts": [{"text": "ok"}]}}]
        })))
        .mount(&server)
        .await;

    let request = ChatRequest::new(vec![Message::system("be nice"), Message::user("Weather?")]);
    client(&server).chat(&request).await.unwrap();

    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests[0].headers["x-goog-api-key"], "goog-test");
    let body = requests[0].body_json::<Value>().unwrap();
    assert_eq!(body["systemInstruction"]["parts"][0]["text"], "be nice");
    assert_eq!(body["contents"][0]["role"], "user");
    assert_eq!(body["contents"][0]["parts"][0]["text"], "Weather?");
}

#[tokio::test]
async fn maps_function_calls_and_results() {
    let server = MockServer::start().await;
    let value = json!({
        "candidates": [{
            "content": {
                "role": "model",
                "parts": [{"functionCall": {"name": "weather", "args": {"city": "Moscow"}}}]
            },
            "finishReason": "STOP"
        }]
    });
    Mock::given(method("POST"))
        .and(path("/v1beta/models/gemini-2.0-flash:generateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_json(value))
        .mount(&server)
        .await;

    let messages = vec![
        Message::user("Weather?"),
        Message::assistant("").push(ContentPart::ToolCall(ToolCall {
            id: "fc_1".to_owned(),
            name: "weather".to_owned(),
            arguments: json!({"city": "Moscow"}),
        })),
        Message::tool_result("fc_1", "sunny"),
    ];
    let response = client(&server)
        .chat(&ChatRequest::new(messages))
        .await
        .unwrap();

    assert_eq!(response.tool_calls.len(), 1);
    assert_eq!(response.tool_calls[0].name, "weather");

    let requests = server.received_requests().await.unwrap();
    let body = requests[0].body_json::<Value>().unwrap();
    assert_eq!(
        body["contents"][1]["parts"][0]["functionCall"]["name"],
        "weather"
    );
    assert_eq!(
        body["contents"][2]["parts"][0]["functionResponse"]["name"],
        "fc_1"
    );
}

#[tokio::test]
async fn maps_api_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/v1beta/models/gemini-2.0-flash:generateContent"))
        .respond_with(ResponseTemplate::new(404).set_body_json(json!({
            "error": {"code": 404, "message": "models/x not found", "status": "NOT_FOUND"}
        })))
        .mount(&server)
        .await;

    let error = client(&server)
        .chat(&ChatRequest::new(vec![Message::user("hi")]))
        .await
        .unwrap_err();
    assert!(matches!(error, UniError::ModelNotFound { .. }));
    assert_eq!(error.provider(), "gemini");
}

#[tokio::test]
async fn streams_parts_with_usage() {
    let server = MockServer::start().await;
    let body = concat!(
        "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"He\"}]}}]}\n\n",
        "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"llo\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":4,\"candidatesTokenCount\":2}}\n\n"
    );
    Mock::given(method("POST"))
        .and(path(
            "/v1beta/models/gemini-2.0-flash:streamGenerateContent",
        ))
        .and(wiremock::matchers::query_param("alt", "sse"))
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
            input_tokens: 4,
            output_tokens: 2
        })
    )));
    assert!(matches!(
        events.last(),
        Some(UniEvent::Done(Some(FinishReason::Stop)))
    ));
}

#[tokio::test]
async fn embeddings_use_batch_endpoint() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path(
            "/v1beta/models/gemini-embedding-001:batchEmbedContents",
        ))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "embeddings": [{"values": [0.1, 0.2]}, {"values": [0.3, 0.4]}]
        })))
        .mount(&server)
        .await;

    let embeddings = client_with_model(&server, "gemini-embedding-001")
        .embeddings(&EmbeddingsRequest::new(vec![
            "a".to_owned(),
            "b".to_owned(),
        ]))
        .await
        .unwrap();

    assert_eq!(embeddings[0].vector, vec![0.1f32, 0.2]);
    assert_eq!(embeddings[1].index, 1);
}

fn client_with_model(server: &MockServer, model: &str) -> UniClient<Gemini> {
    GeminiBuilder::new()
        .api_key("goog-test")
        .base_url(format!("{}/v1beta", server.uri()))
        .model(model)
        .build()
}

#[tokio::test]
async fn models_strip_prefix() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/v1beta/models"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "models": [{"name": "models/gemini-2.0-flash"}, {"name": "models/gemini-2.5-pro"}]
        })))
        .mount(&server)
        .await;

    let models = client(&server).models().await.unwrap();
    let ids: Vec<_> = models.iter().map(|m| m.id.as_str()).collect();
    assert_eq!(ids, ["gemini-2.0-flash", "gemini-2.5-pro"]);
}
