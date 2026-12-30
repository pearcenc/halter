//! Streaming, tool-enabled OpenAI-compatible Chat Completions.
// pattern: Imperative Shell

use std::sync::Arc;

use async_openai::error::OpenAIError;
use async_trait::async_trait;
use eventsource_stream::Eventsource;
use futures::{StreamExt, stream::BoxStream};
use halter_protocol::{
    MessageId, ProviderCapabilities, ProviderError, ProviderErrorKind, ProviderRequest, StopReason,
    StreamEvent, ToolCallIdPolicy,
};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;

use crate::chat_completions_codec::{ChatStreamDecoder, fatal};
use crate::http_client::{JsonHttpClient, JsonRequest, http_status_error, retry_after_header};
use crate::openai_codec::encode_chat_request;
use crate::openai_error::{api_error_refusal, parse_openai_http_error};
use crate::{
    DefaultProviderErrorClassifier, Provider, ProviderErrorClassifier, ResiliencePolicy,
    ResilientProvider, SecretString,
};

const LABEL: &str = "openai-chat";

/// Streaming Chat Completions for an embedded [`crate::ModelRegistry`].
/// Use [`halter_protocol::ApiKind::OpenAiChat`] with a text and tool model.
/// Calls are buffered until the response finishes so a refusal or a
/// truncated reply cannot release a partial call.
#[derive(Clone, Debug)]
pub struct ChatProvider {
    inner: ResilientProvider<ChatTransport>,
}

#[derive(Clone)]
struct ChatTransport {
    client: JsonHttpClient,
    endpoint: String,
    key: Option<SecretString>,
    extra: Map<String, Value>,
}

impl ChatProvider {
    /// Pass a versioned base URL (e.g. `https://example.com/v1`), optional
    /// bearer key and top-level JSON extensions. Only loopback may use HTTP.
    /// Redirects and overrides of model, messages, tool definitions, choice
    /// count, streaming and token limits are rejected. Usage is requested
    /// by default. Set `stream_options.include_usage` to false or supply an
    /// empty `stream_options` object for servers without usage support.
    pub fn new(base: &str, key: Option<String>, extra: Map<String, Value>) -> anyhow::Result<Self> {
        Self::new_with_resilience(
            base,
            key.map(SecretString::from),
            extra,
            ResiliencePolicy::default(),
            Arc::new(DefaultProviderErrorClassifier),
        )
    }

    /// As [`Self::new`], with explicit timeouts, retry policy and classifier.
    pub fn new_with_resilience(
        base: &str,
        key: Option<SecretString>,
        extra: Map<String, Value>,
        policy: ResiliencePolicy,
        classifier: Arc<dyn ProviderErrorClassifier>,
    ) -> anyhow::Result<Self> {
        let mut endpoint = reqwest::Url::parse(base)?;
        anyhow::ensure!(
            endpoint.query().is_none()
                && endpoint.fragment().is_none()
                && endpoint.username().is_empty()
                && endpoint.password().is_none(),
            "invalid chat base URL"
        );
        anyhow::ensure!(
            endpoint.scheme() == "https"
                || (endpoint.scheme() == "http"
                    && matches!(
                        endpoint.host_str(),
                        Some("localhost" | "127.0.0.1" | "[::1]")
                    )),
            "chat requires HTTPS or loopback"
        );
        endpoint.set_path(&format!(
            "{}/chat/completions",
            endpoint.path().trim_end_matches('/')
        ));
        for name in [
            "model",
            "messages",
            "stream",
            "tools",
            "tool_choice",
            "max_tokens",
            "max_completion_tokens",
            "n",
        ] {
            anyhow::ensure!(!extra.contains_key(name), "reserved chat field: {name}");
        }
        let transport = ChatTransport {
            client: JsonHttpClient::without_redirects(policy.timeouts)?,
            endpoint: endpoint.into(),
            key,
            extra,
        };
        Ok(Self {
            inner: ResilientProvider::new_with_classifier(LABEL, transport, policy, classifier),
        })
    }
}

#[async_trait]
impl Provider for ChatProvider {
    fn capabilities(&self) -> ProviderCapabilities {
        self.inner.capabilities()
    }

    fn resilience_policy(&self) -> Option<ResiliencePolicy> {
        self.inner.resilience_policy()
    }

    async fn stream(
        &self,
        request: ProviderRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
        self.inner.stream(request, cancel).await
    }
}

#[async_trait]
impl Provider for ChatTransport {
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            supports_tools: true,
            supports_streaming: true,
            supports_reasoning: false,
            supports_interleaved_reasoning: false,
            supports_images: false,
            supports_documents: false,
            supports_prompt_cache: false,
            supports_compaction: false,
            compaction_strategy: None,
            supports_tool_result_media: false,
            requires_non_empty_assistant_content: false,
            tool_call_id_policy: ToolCallIdPolicy::ProviderSupplied,
            max_input_tokens: 262_144,
            max_output_tokens: 8_192,
        }
    }

    async fn stream(
        &self,
        request: ProviderRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
        let mut body =
            encode_chat_request(&request, false).map_err(|error| fatal(&error.to_string()))?;
        body["stream"] = Value::Bool(true);
        body["stream_options"] = serde_json::json!({"include_usage": true});
        body.as_object_mut()
            .expect("chat encoder returns an object")
            .extend(self.extra.clone());
        let headers = self
            .key
            .iter()
            .map(|key| {
                (
                    "Authorization".to_owned(),
                    format!("Bearer {}", key.expose_secret()),
                )
            })
            .collect();
        let response = self
            .client
            .send_stream_request(
                JsonRequest {
                    provider_label: LABEL,
                    url: self.endpoint.clone(),
                    headers,
                    body,
                },
                &cancel,
            )
            .await?;
        let status = response.status();
        let id = MessageId::new();
        let mut decoder = ChatStreamDecoder::default();
        if !status.is_success() {
            let retry_after = retry_after_header(response.headers());
            let body = response.text().await.map_err(|_| {
                ProviderError::with_kind(
                    "failed to read chat error response",
                    ProviderErrorKind::Transient,
                )
            })?;
            if let Some(refusal) = parse_openai_http_error(body.as_bytes())
                .and_then(|api| api_error_refusal(&OpenAIError::ApiError(api)))
            {
                return Ok(futures::stream::iter([
                    Ok(StreamEvent::MessageStart { id: id.clone() }),
                    Ok(StreamEvent::MessageEnd {
                        id,
                        stop_reason: StopReason::Refusal(refusal),
                        response_id: None,
                    }),
                ])
                .boxed());
            }
            return Err(http_status_error(
                LABEL,
                &self.endpoint,
                status,
                retry_after,
                &body,
            ));
        }

        Ok(Box::pin(async_stream::try_stream! {
            let mut events = response.bytes_stream().eventsource();
            yield StreamEvent::MessageStart { id: id.clone() };
            while let Some(event) = events.next().await {
                let event = event.map_err(|_| ProviderError::with_kind(
                    "failed to read chat stream", ProviderErrorKind::Transient))?;
                if event.data.trim() == "[DONE]" {
                    break;
                }
                let chunk = serde_json::from_str(&event.data).map_err(|_| fatal("invalid chat JSON"))?;
                for event in decoder.decode(&chunk)? {
                    yield event;
                }
            }
            for event in decoder.finish(id, &request)? {
                yield event;
            }
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai_codec::tests::sample_request;
    use crate::test_http::{find_headers_end, read_http_request};
    use futures::TryStreamExt;
    use halter_protocol::{ApiKind, ProviderKind};
    use serde_json::json;
    use tokio::io::AsyncWriteExt;
    use tokio::net::TcpListener;

    fn request() -> ProviderRequest {
        sample_request(ApiKind::OpenAiChat, ProviderKind::OpenAi)
    }

    #[test]
    fn rejects_reserved_fields_and_unsafe_base_urls() {
        for field in [
            "messages",
            "model",
            "tools",
            "stream",
            "tool_choice",
            "n",
            "max_tokens",
            "max_completion_tokens",
        ] {
            let mut extra = Map::new();
            extra.insert(field.into(), Value::Null);
            assert!(ChatProvider::new("https://example.com/v1", None, extra).is_err());
        }
        for base in [
            "http://example.com",
            "https://user@example.com",
            "https://example.com/?key=value",
        ] {
            assert!(ChatProvider::new(base, None, Map::new()).is_err());
        }
    }

    async fn fixture(
        responses: Vec<(&'static str, String)>,
    ) -> (ChatProvider, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1/", listener.local_addr().unwrap());
        let mut extra = Map::new();
        extra.insert("thinking_budget".into(), json!(512));
        let provider = ChatProvider::new(&base, Some("test-key".into()), extra).unwrap();
        let server = tokio::spawn(async move {
            for (status, body) in responses {
                let (mut socket, _) = listener.accept().await.unwrap();
                let bytes = read_http_request(&mut socket).await.unwrap();
                let split = find_headers_end(&bytes).unwrap();
                let headers = String::from_utf8_lossy(&bytes[..split]).to_lowercase();
                assert!(headers.starts_with("post /v1/chat/completions "));
                assert!(headers.contains("authorization: bearer test-key"));
                let request: Value = serde_json::from_slice(&bytes[split + 4..]).unwrap();
                assert_eq!(request["stream"], true);
                assert_eq!(request["stream_options"]["include_usage"], true);
                assert_eq!(request["thinking_budget"], 512);
                assert_eq!(
                    request["messages"].as_array().unwrap().last().unwrap()["tool_call_id"],
                    "call_123"
                );
                let reply = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: text/event-stream\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
                    body.len()
                );
                socket.write_all(reply.as_bytes()).await.unwrap();
            }
        });
        (provider, server)
    }

    #[tokio::test]
    async fn retries_then_reports_trailing_usage_before_message_end() {
        let body = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\n",
            "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":3}}\n\n",
            "data: [DONE]\n\n"
        );
        let (provider, server) = fixture(vec![
            ("429 Too Many Requests", "{}".into()),
            ("200 OK", body.into()),
        ])
        .await;
        let events = provider
            .stream(request(), CancellationToken::new())
            .await
            .unwrap()
            .try_collect::<Vec<_>>()
            .await
            .unwrap();
        server.await.unwrap();
        assert!(matches!(events.as_slice(), [
            StreamEvent::MessageStart { .. }, StreamEvent::TextStart { .. },
            StreamEvent::TextDelta { delta, .. }, StreamEvent::TextEnd { .. },
            StreamEvent::UsageUpdate { usage },
            StreamEvent::MessageEnd { stop_reason: StopReason::EndTurn, .. }
        ] if delta == "ok" && usage.input_tokens == 20 && usage.output_tokens == 3));
    }

    #[tokio::test]
    async fn http_and_streamed_refusals_never_emit_a_tool_call() {
        let call = json!({"choices": [{"delta": {"tool_calls": [{
            "index": 0,
            "id": "call",
            "function": {"name": "fs_read", "arguments": "{}"}
        }]}}]});
        let refusal = json!({"choices": [{
            "delta": {"refusal": "declined"},
            "finish_reason": "stop"
        }]});
        for response in [
            (
                "400 Bad Request",
                json!({"error":{"code":"bio_policy","message":"declined"}}).to_string(),
            ),
            (
                "200 OK",
                format!("data: {call}\n\ndata: {refusal}\n\ndata: [DONE]\n\n"),
            ),
        ] {
            let (provider, server) = fixture(vec![response]).await;
            let events = provider
                .stream(request(), CancellationToken::new())
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            server.await.unwrap();
            assert!(matches!(events.as_slice(), [
                StreamEvent::MessageStart { .. },
                StreamEvent::MessageEnd { stop_reason: StopReason::Refusal(reason), .. }
            ] if reason.explanation.as_deref() == Some("declined")));
        }
    }

    #[tokio::test]
    async fn missing_finish_reason_fails_on_done_or_eof() {
        for tail in ["", "data: [DONE]\n\n"] {
            let chunk = json!({"choices": [{"delta": {"content": "partial"}}]});
            let (provider, server) =
                fixture(vec![("200 OK", format!("data: {chunk}\n\n{tail}"))]).await;
            let events = provider
                .stream(request(), CancellationToken::new())
                .await
                .unwrap()
                .collect::<Vec<_>>()
                .await;
            server.await.unwrap();
            assert!(
                matches!(events.last(), Some(Err(error)) if error.message.contains("finish reason"))
            );
            assert!(
                !events
                    .iter()
                    .any(|item| matches!(item, Ok(StreamEvent::MessageEnd { .. })))
            );
        }
    }

    #[tokio::test]
    async fn cancellation_interrupts_header_wait() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let provider = ChatProvider::new(&base, None, Map::new()).unwrap();
        let cancel = CancellationToken::new();
        let mut events = provider.stream(request(), cancel.clone()).await.unwrap();
        let (mut socket, _) = listener.accept().await.unwrap();
        read_http_request(&mut socket).await.unwrap();
        cancel.cancel();
        assert!(events.next().await.unwrap().unwrap_err().is_cancelled());
    }
}
