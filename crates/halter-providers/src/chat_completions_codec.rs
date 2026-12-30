// pattern: Functional Core

use async_openai::error::OpenAIError;
use halter_protocol::{
    BlockId, MessageId, PROVIDER_STREAM_OUTPUT_CAP_BYTES, ProviderError, ProviderErrorKind,
    ProviderRequest, Refusal, StopReason, StreamEvent, Usage,
};
use serde_json::Value;

use crate::openai_codec::{decode_chat_stop_reason, decode_chat_usage};
use crate::openai_error::{api_error_refusal, classify, parse_openai_error_value};

pub(crate) fn fatal(message: &str) -> ProviderError {
    ProviderError::with_kind(message, ProviderErrorKind::Fatal)
}

#[derive(Default)]
struct Call {
    id: String,
    name: String,
    arguments: String,
}

#[derive(Default)]
struct Calls(std::collections::BTreeMap<u64, Call>);

impl Calls {
    fn finish(self, request: &ProviderRequest) -> Result<Vec<StreamEvent>, ProviderError> {
        let mut events = Vec::new();
        let mut ids = std::collections::HashSet::new();
        for (_, call) in self.0 {
            let name = crate::codec_common::canonical_tool_name(
                &call.name,
                &request.tools,
                request.model.provider_kind,
            );
            if !request.tools.iter().any(|spec| spec.name == name) {
                return Err(fatal("unadvertised tool"));
            }
            let id = BlockId::new();
            let tool_call_id = if call.id.is_empty() {
                halter_protocol::ToolCallId::new()
            } else {
                call.id.into()
            };
            if !ids.insert(tool_call_id.clone()) {
                return Err(fatal("duplicate tool call id"));
            }
            events.push(StreamEvent::ToolCallStart {
                id: id.clone(),
                tool_call_id,
                name,
            });
            events.push(StreamEvent::ToolArgsDelta {
                id: id.clone(),
                delta: if call.arguments.is_empty() {
                    "{}".into()
                } else {
                    call.arguments
                },
            });
            events.push(StreamEvent::ToolCallEnd { id });
        }
        Ok(events)
    }

    fn append(&mut self, choice: &Value, bytes: &mut usize) -> Result<(), ProviderError> {
        if !choice["delta"]["function_call"].is_null() {
            return Err(fatal("legacy function call"));
        }
        if let Some(parts) = choice["delta"]["tool_calls"].as_array() {
            for part in parts {
                let index = part["index"].as_u64().unwrap_or(0);
                let call = self.0.entry(index).or_default();
                let function = &part["function"];
                if let Some(id) = part["id"].as_str().filter(|id| !id.is_empty()) {
                    if id.len() > 512 {
                        return Err(fatal("excessive tool call id"));
                    }
                    if !call.id.is_empty() && call.id != id {
                        return Err(fatal("conflicting tool call ids"));
                    }
                    if call.id.is_empty() {
                        charge(bytes, id.len())?;
                        call.id = id.to_owned();
                    }
                }
                if let Some(name) = function["name"].as_str().filter(|name| *name != call.name) {
                    charge(bytes, name.len())?;
                    call.name.push_str(name);
                }
                let encoded;
                let fragment = match &function["arguments"] {
                    Value::String(fragment) => fragment.as_str(),
                    obj @ Value::Object(_) => {
                        encoded = obj.to_string();
                        &encoded
                    }
                    Value::Null => "",
                    _ => return Err(fatal("invalid tool argument fragment")),
                };
                charge(bytes, fragment.len())?;
                call.arguments.push_str(fragment);
                if call.name.len() > 512 || self.0.len() > 128 {
                    return Err(fatal("excessive tool call"));
                }
            }
        }
        Ok(())
    }
}

fn charge(bytes: &mut usize, additional: usize) -> Result<(), ProviderError> {
    *bytes = bytes.saturating_add(additional);
    if *bytes > PROVIDER_STREAM_OUTPUT_CAP_BYTES {
        return Err(fatal("chat response exceeded output cap"));
    }
    Ok(())
}

/// A finish reason closes the choice, but usage can arrive in a later chunk.
/// Keep calls private until the stream ends and the final disposition is known.
#[derive(Default)]
pub(crate) struct ChatStreamDecoder {
    text: Option<BlockId>,
    calls: Calls,
    bytes: usize,
    usage: Option<Usage>,
    reason: Option<StopReason>,
    refusal: Option<Refusal>,
}

impl ChatStreamDecoder {
    pub(crate) fn decode(&mut self, chunk: &Value) -> Result<Vec<StreamEvent>, ProviderError> {
        if let Some(api) = parse_openai_error_value(chunk) {
            let error = OpenAIError::ApiError(api);
            if let Some(refusal) = api_error_refusal(&error) {
                self.refusal = Some(refusal);
                return Ok(Vec::new());
            }
            let retry = classify(&error);
            return Err(ProviderError::with_kind(error.to_string(), retry.kind)
                .with_backoff_hint(retry.backoff_hint));
        }
        if !chunk["error"].is_null() || chunk["type"] == "error" {
            return Err(fatal("invalid chat error"));
        }
        if chunk["usage"].is_object() {
            self.usage = Some(decode_chat_usage(chunk));
        }
        let Some(choice) = chunk["choices"].get(0) else {
            return Ok(Vec::new());
        };
        let reason = decode_chat_stop_reason(choice);
        if let StopReason::Refusal(part) = reason {
            let refusal = self.refusal.get_or_insert(Refusal {
                category: None,
                explanation: None,
            });
            if let Some(category) = part.category {
                refusal.category = Some(category);
            }
            if let Some(text) = part.explanation {
                charge(&mut self.bytes, text.len())?;
                refusal
                    .explanation
                    .get_or_insert_with(String::new)
                    .push_str(&text);
            }
            return Ok(Vec::new());
        }
        if self.refusal.is_some() {
            return Ok(Vec::new());
        }
        if self.reason.is_some() {
            return Err(fatal("unexpected choice after chat finish"));
        }
        self.calls.append(choice, &mut self.bytes)?;
        if let Some(finish) = choice["finish_reason"].as_str() {
            self.reason = Some(match finish {
                "tool_calls" | "stop" if !self.calls.0.is_empty() => StopReason::ToolUse,
                "stop" | "length" => reason,
                _ => return Err(fatal("unsupported chat finish reason")),
            });
        }
        let mut events = Vec::new();
        if let Some(delta) = choice["delta"]["content"]
            .as_str()
            .filter(|s| !s.is_empty())
        {
            charge(&mut self.bytes, delta.len())?;
            let id = self.text.get_or_insert_with(|| {
                let id = BlockId::new();
                events.push(StreamEvent::TextStart { id: id.clone() });
                id
            });
            events.push(StreamEvent::TextDelta {
                id: id.clone(),
                delta: delta.to_owned(),
            });
        }
        Ok(events)
    }

    pub(crate) fn finish(
        self,
        id: MessageId,
        request: &ProviderRequest,
    ) -> Result<Vec<StreamEvent>, ProviderError> {
        let stop_reason = self
            .refusal
            .map(StopReason::Refusal)
            .or(self.reason)
            .ok_or_else(|| fatal("missing chat finish reason"))?;
        let mut events = Vec::new();
        if let Some(id) = self.text {
            events.push(StreamEvent::TextEnd { id });
        }
        if stop_reason == StopReason::ToolUse {
            events.extend(self.calls.finish(request)?);
        }
        if let Some(usage) = self.usage {
            events.push(StreamEvent::UsageUpdate { usage });
        }
        events.push(StreamEvent::MessageEnd {
            id,
            stop_reason,
            response_id: None,
        });
        Ok(events)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::openai_codec::tests::sample_request;
    use halter_protocol::{ApiKind, ProviderKind};
    use serde_json::json;

    fn finish(decoder: ChatStreamDecoder) -> Result<Vec<StreamEvent>, ProviderError> {
        let request = sample_request(ApiKind::OpenAiChat, ProviderKind::OpenAi);
        decoder.finish(MessageId::new(), &request)
    }

    fn call(index: u64, id: &str, arguments: &str) -> Value {
        json!({"index": index, "id": id, "function": {"name": "fs_read", "arguments": arguments}})
    }

    #[test]
    fn final_chunk_keeps_text_but_omits_private_reasoning() {
        let mut decoder = ChatStreamDecoder::default();
        let events = decoder
            .decode(&json!({"choices": [{
                "delta": {"reasoning_content": "hidden", "content": "answer"},
                "finish_reason": "length"
            }]}))
            .unwrap();
        assert!(matches!(events.as_slice(), [StreamEvent::TextStart { .. },
            StreamEvent::TextDelta { delta, .. }] if delta == "answer"));
        assert!(matches!(
            finish(decoder).unwrap().as_slice(),
            [
                StreamEvent::TextEnd { .. },
                StreamEvent::MessageEnd {
                    stop_reason: StopReason::MaxTokens,
                    ..
                }
            ]
        ));
    }

    #[test]
    fn interleaved_calls_resolve_aliases_in_index_order() {
        let mut decoder = ChatStreamDecoder::default();
        decoder
            .decode(&json!({"choices": [{"delta": {"tool_calls": [
                call(1, "second", "{"), call(0, "first", "{}")
            ]}}]}))
            .unwrap();
        decoder
            .decode(&json!({"choices": [{
                "delta": {"tool_calls": [{"index": 1, "function": {"arguments": "}"}}]},
                "finish_reason": "tool_calls"
            }]}))
            .unwrap();
        let events = finish(decoder).unwrap();
        let (calls, end) = events.as_chunks::<3>();
        assert_eq!(calls.len(), 2);
        for (chunk, expected) in calls.iter().zip(["first", "second"]) {
            assert!(matches!(chunk, [
                StreamEvent::ToolCallStart { id, tool_call_id, name },
                StreamEvent::ToolArgsDelta { id: args, delta },
                StreamEvent::ToolCallEnd { id: end }
            ] if tool_call_id.0 == expected && name.0 == "read" && delta == "{}" && id == args && args == end));
        }
        assert!(matches!(
            end,
            [StreamEvent::MessageEnd {
                stop_reason: StopReason::ToolUse,
                ..
            }]
        ));
    }

    #[test]
    fn incomplete_and_duplicate_calls_never_escape() {
        let mut decoder = ChatStreamDecoder::default();
        decoder
            .decode(&json!({"choices": [{"delta": {"tool_calls": [call(0, "one", "{")]}}]}))
            .unwrap();
        assert!(finish(decoder).is_err());

        for reason in ["length", "tool_calls"] {
            let mut decoder = ChatStreamDecoder::default();
            let events = decoder
                .decode(&json!({"choices": [{"delta": {"tool_calls": [
                call(0, "same", "{}"), call(1, "same", "{}")
            ]}, "finish_reason": reason}]}))
                .unwrap();
            assert!(events.is_empty());
            let result = finish(decoder);
            if reason == "length" {
                assert!(matches!(
                    result.unwrap().as_slice(),
                    [StreamEvent::MessageEnd {
                        stop_reason: StopReason::MaxTokens,
                        ..
                    }]
                ));
            } else {
                assert!(result.is_err());
            }
        }
    }

    #[test]
    fn refuses_before_releasing_buffered_calls() {
        for last in [
            json!({"choices": [{"finish_reason": "content_filter"}]}),
            json!({"choices": [{"finish_reason": "stop", "native_finish_reason": "SAFETY"}]}),
            json!({"choices": [{"delta": {"refusal": "declined"}, "finish_reason": "tool_calls"}]}),
            json!({"error": {"code": "content_policy_violation", "message": "declined"}}),
        ] {
            let mut decoder = ChatStreamDecoder::default();
            let first = json!({"choices": [{"delta": {"tool_calls": [call(0, "read", "{}")]}}]});
            assert!(decoder.decode(&first).unwrap().is_empty());
            assert!(decoder.decode(&last).unwrap().is_empty());
            assert!(
                matches!(
                    finish(decoder).unwrap().as_slice(),
                    [StreamEvent::MessageEnd {
                        stop_reason: StopReason::Refusal(_),
                        ..
                    }]
                ),
                "{last}"
            );
        }
    }

    #[test]
    fn refusal_fragments_survive_a_separate_finish_chunk() {
        let mut decoder = ChatStreamDecoder::default();
        for text in ["no ", "thanks"] {
            let event = json!({"choices": [{"delta": {"refusal": text}}]});
            assert!(decoder.decode(&event).unwrap().is_empty());
        }
        decoder
            .decode(&json!({"choices": [{"finish_reason": "stop"}]}))
            .unwrap();
        assert!(matches!(finish(decoder).unwrap().as_slice(), [
            StreamEvent::MessageEnd { stop_reason: StopReason::Refusal(reason), .. }
        ] if reason.explanation.as_deref() == Some("no thanks")));
    }

    #[test]
    fn limits_apply_across_calls_and_to_individual_ids() {
        let mut decoder = ChatStreamDecoder::default();
        let half = "x".repeat(PROVIDER_STREAM_OUTPUT_CAP_BYTES / 2);
        for index in 0..2 {
            let part = call(index, "id", &half);
            let result = decoder.decode(&json!({"choices": [{"delta": {"tool_calls": [part]}}]}));
            assert_eq!(result.is_ok(), index == 0);
        }
        let part = call(0, &"x".repeat(513), "{}");
        assert!(
            ChatStreamDecoder::default()
                .decode(&json!({"choices": [{"delta": {"tool_calls": [part]}}]}))
                .is_err()
        );
    }
}
