//! OpenAI-compatible chat completions API types.

use flare_core::tools::{OrderedJson, ToolCall};
use serde::{Deserialize, Serialize};

/// POST /v1/chat/completions request body.
#[derive(Debug, Deserialize)]
pub struct ChatCompletionRequest {
    pub model: Option<String>,
    /// OpenAI messages: `system`/`developer`, `user`, `assistant` (optionally
    /// with `tool_calls`) and `tool` results. Kept in source key order.
    pub messages: Vec<OrderedJson>,
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,
    #[serde(default = "default_temperature")]
    pub temperature: f32,
    #[serde(default = "default_top_p")]
    pub top_p: f32,
    #[serde(default)]
    pub stream: bool,
    #[serde(default = "default_repeat_penalty")]
    pub repeat_penalty: f32,
    /// `{"type":"text"}` (default) or
    /// `{"type":"json_schema","json_schema":{"name":…,"schema":{…}}}` to
    /// constrain the output to the documented JSON Schema subset.
    #[serde(default)]
    pub response_format: Option<ResponseFormat>,
    /// OpenAI function tools (`[{"type": "function", "function": {...}}]`).
    #[serde(default)]
    pub tools: Option<OrderedJson>,
    /// `"auto"` (default), `"none"`, `"required"` or
    /// `{"type": "function", "function": {"name": ...}}`.
    #[serde(default)]
    pub tool_choice: Option<OrderedJson>,
    /// Allow several tool calls in one reply (Hermes-style templates only).
    #[serde(default = "default_parallel_tool_calls")]
    pub parallel_tool_calls: bool,
}

fn default_parallel_tool_calls() -> bool {
    true
}

/// OpenAI-style `response_format`.
#[derive(Debug, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ResponseFormat {
    Text,
    JsonSchema {
        json_schema: JsonSchemaFormat,
    },
    /// Free-form JSON objects are not supported; rejected with 400.
    JsonObject,
}

#[derive(Debug, Deserialize)]
#[allow(dead_code)] // `name` and `strict` are accepted for OpenAI compatibility.
pub struct JsonSchemaFormat {
    #[serde(default)]
    pub name: Option<String>,
    pub schema: serde_json::Value,
    /// Accepted for compatibility; the constraint is always strict.
    #[serde(default)]
    pub strict: Option<bool>,
}

fn default_max_tokens() -> usize {
    256
}
fn default_temperature() -> f32 {
    0.7
}
fn default_top_p() -> f32 {
    0.9
}
fn default_repeat_penalty() -> f32 {
    1.1
}

/// Assistant message in a response. `content` is null when the reply holds
/// only tool calls.
#[derive(Debug, Serialize)]
pub struct Message {
    pub role: String,
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ResponseToolCall>>,
}

/// OpenAI `tool_calls[]` entry.
#[derive(Debug, Clone, Serialize)]
pub struct ResponseToolCall {
    /// Position in the reply (used by streaming deltas).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub index: Option<usize>,
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ResponseFunction,
}

#[derive(Debug, Clone, Serialize)]
pub struct ResponseFunction {
    pub name: String,
    /// Arguments object as JSON text.
    pub arguments: String,
}

impl ResponseToolCall {
    pub fn from_call(call: &ToolCall, index: Option<usize>) -> Self {
        ResponseToolCall {
            index,
            id: call.id.clone(),
            kind: "function".into(),
            function: ResponseFunction {
                name: call.name.clone(),
                arguments: call.arguments_json(),
            },
        }
    }
}

/// Non-streaming response.
#[derive(Debug, Serialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
}

#[derive(Debug, Serialize)]
pub struct Choice {
    pub index: usize,
    pub message: Message,
    pub finish_reason: String,
}

#[derive(Debug, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    /// Present when the server reuses context (`--reuse-context`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens_details: Option<PromptTokensDetails>,
}

#[derive(Debug, Serialize)]
pub struct PromptTokensDetails {
    /// Prompt tokens kept from the previous request.
    pub cached_tokens: usize,
}

/// SSE streaming chunk.
#[derive(Debug, Serialize)]
pub struct ChatCompletionChunk {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChunkChoice>,
}

#[derive(Debug, Serialize)]
pub struct ChunkChoice {
    pub index: usize,
    pub delta: Delta,
    pub finish_reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Delta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub role: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ResponseToolCall>>,
}

impl ChatCompletionResponse {
    pub fn new(
        model: &str,
        content: String,
        prompt_tokens: usize,
        completion_tokens: usize,
    ) -> Self {
        Self {
            id: format!("chatcmpl-{}", generate_id()),
            object: "chat.completion".into(),
            created: current_timestamp(),
            model: model.into(),
            choices: vec![Choice {
                index: 0,
                message: Message {
                    role: "assistant".into(),
                    content: Some(content),
                    tool_calls: None,
                },
                finish_reason: "stop".into(),
            }],
            usage: Usage {
                prompt_tokens,
                completion_tokens,
                total_tokens: prompt_tokens + completion_tokens,
                prompt_tokens_details: None,
            },
        }
    }
}

impl ChatCompletionResponse {
    /// Attach tool calls: `content` becomes null when it is empty.
    pub fn with_tool_calls(mut self, calls: &[ToolCall]) -> Self {
        if calls.is_empty() {
            return self;
        }
        for choice in &mut self.choices {
            if choice.message.content.as_deref() == Some("") {
                choice.message.content = None;
            }
            choice.message.tool_calls = Some(
                calls
                    .iter()
                    .map(|c| ResponseToolCall::from_call(c, None))
                    .collect(),
            );
        }
        self
    }

    /// Report the prompt tokens reused from the previous request, if enabled.
    pub fn with_cached_tokens(mut self, cached_tokens: Option<usize>) -> Self {
        self.usage.prompt_tokens_details =
            cached_tokens.map(|cached_tokens| PromptTokensDetails { cached_tokens });
        self
    }

    /// Replace the finish reason (`stop`, `length` or `tool_calls`).
    pub fn with_finish_reason(mut self, reason: &str) -> Self {
        for choice in &mut self.choices {
            choice.finish_reason = reason.into();
        }
        self
    }
}

impl ChatCompletionChunk {
    pub fn new_delta(
        model: &str,
        id: &str,
        content: Option<String>,
        finish_reason: Option<String>,
    ) -> Self {
        Self {
            id: id.into(),
            object: "chat.completion.chunk".into(),
            created: current_timestamp(),
            model: model.into(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta {
                    role: None,
                    content,
                    tool_calls: None,
                },
                finish_reason,
            }],
        }
    }

    pub fn new_role(model: &str, id: &str) -> Self {
        Self {
            id: id.into(),
            object: "chat.completion.chunk".into(),
            created: current_timestamp(),
            model: model.into(),
            choices: vec![ChunkChoice {
                index: 0,
                delta: Delta {
                    role: Some("assistant".into()),
                    content: None,
                    tool_calls: None,
                },
                finish_reason: None,
            }],
        }
    }
}

impl ChatCompletionChunk {
    /// A delta carrying complete tool calls (sent once each call is closed).
    pub fn new_tool_calls(model: &str, id: &str, calls: &[ToolCall], first: usize) -> Self {
        let mut chunk = Self::new_delta(model, id, None, None);
        chunk.choices[0].delta.tool_calls = Some(
            calls
                .iter()
                .enumerate()
                .map(|(i, c)| ResponseToolCall::from_call(c, Some(first + i)))
                .collect(),
        );
        chunk
    }
}

fn generate_id() -> String {
    use std::time::{SystemTime, UNIX_EPOCH};
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .subsec_nanos();
    format!("{nanos:x}")
}

fn current_timestamp() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_secs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deserialize_request() {
        let json = r#"{
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 100,
            "temperature": 0.5,
            "stream": true
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.messages.len(), 1);
        assert_eq!(req.max_tokens, 100);
        assert!(req.stream);
        assert!((req.temperature - 0.5).abs() < 1e-5);
    }

    #[test]
    fn test_deserialize_defaults() {
        let json = r#"{"messages": [{"role": "user", "content": "Hi"}]}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.max_tokens, 256);
        assert!(!req.stream);
    }

    #[test]
    fn test_serialize_response() {
        let resp = ChatCompletionResponse::new("flare-1b", "Hello!".into(), 5, 2);
        let json = serde_json::to_string(&resp).unwrap();
        assert!(json.contains("chat.completion"));
        assert!(json.contains("Hello!"));
        assert!(json.contains("\"total_tokens\":7"));
    }

    #[test]
    fn test_serialize_chunk() {
        let chunk = ChatCompletionChunk::new_delta("flare-1b", "id-1", Some("Hi".into()), None);
        let json = serde_json::to_string(&chunk).unwrap();
        assert!(json.contains("chat.completion.chunk"));
        assert!(json.contains("Hi"));
    }

    #[test]
    fn test_deserialize_request_empty_messages() {
        // Empty messages array is structurally valid (validation is the caller's job)
        let json = r#"{"messages": []}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert!(req.messages.is_empty());
        assert_eq!(req.max_tokens, 256); // defaults applied
    }

    #[test]
    fn test_deserialize_request_zero_max_tokens() {
        let json = r#"{"messages": [], "max_tokens": 0}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.max_tokens, 0);
    }

    #[test]
    fn test_deserialize_request_model_field() {
        // model field is optional — present case
        let json = r#"{"model": "my-model", "messages": []}"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.model.as_deref(), Some("my-model"));

        // absent case
        let json2 = r#"{"messages": []}"#;
        let req2: ChatCompletionRequest = serde_json::from_str(json2).unwrap();
        assert!(req2.model.is_none());
    }

    #[test]
    fn test_serialize_response_empty_content() {
        let resp = ChatCompletionResponse::new("model", "".into(), 0, 0);
        let json = serde_json::to_string(&resp).unwrap();
        assert!(json.contains("\"total_tokens\":0"));
        assert!(json.contains("\"content\":\"\""));
    }

    #[test]
    fn test_serialize_chunk_with_finish_reason() {
        let chunk = ChatCompletionChunk::new_delta("flare-1b", "id-99", None, Some("stop".into()));
        let json = serde_json::to_string(&chunk).unwrap();
        assert!(json.contains("\"finish_reason\":\"stop\""));
        // content is None → should be absent (skip_serializing_if)
        assert!(!json.contains("\"content\""));
    }

    #[test]
    fn test_deserialize_tool_request() {
        let json = r#"{
            "messages": [
                {"role": "user", "content": "Weather?"},
                {"role": "assistant", "content": null, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "w", "arguments": "{\"city\":\"Oslo\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "sunny"}
            ],
            "tools": [{"type": "function", "function": {"name": "w", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
            "tool_choice": "required",
            "parallel_tool_calls": false
        }"#;
        let req: ChatCompletionRequest = serde_json::from_str(json).unwrap();
        assert_eq!(req.messages.len(), 3);
        assert!(req.tools.is_some());
        assert!(!req.parallel_tool_calls);
        let defaults: ChatCompletionRequest = serde_json::from_str(r#"{"messages": []}"#).unwrap();
        assert!(defaults.parallel_tool_calls && defaults.tools.is_none());
    }

    #[test]
    fn test_serialize_tool_call_response() {
        let call = ToolCall {
            id: "call_1".into(),
            name: "get_weather".into(),
            arguments: OrderedJson::parse(r#"{"location":"Paris","unit":"celsius"}"#).unwrap(),
        };
        let resp = ChatCompletionResponse::new("m", String::new(), 3, 4)
            .with_tool_calls(std::slice::from_ref(&call))
            .with_finish_reason("tool_calls");
        let v: serde_json::Value = serde_json::to_value(&resp).unwrap();
        let message = &v["choices"][0]["message"];
        assert!(message["content"].is_null());
        assert_eq!(message["tool_calls"][0]["type"], "function");
        assert_eq!(message["tool_calls"][0]["id"], "call_1");
        assert_eq!(message["tool_calls"][0]["function"]["name"], "get_weather");
        assert_eq!(
            message["tool_calls"][0]["function"]["arguments"],
            r#"{"location":"Paris","unit":"celsius"}"#
        );
        assert!(message["tool_calls"][0].get("index").is_none());
        assert_eq!(v["choices"][0]["finish_reason"], "tool_calls");

        let chunk = ChatCompletionChunk::new_tool_calls("m", "id", &[call], 1);
        let c: serde_json::Value = serde_json::to_value(&chunk).unwrap();
        assert_eq!(c["choices"][0]["delta"]["tool_calls"][0]["index"], 1);
        assert!(c["choices"][0]["delta"].get("content").is_none());
    }

    #[test]
    fn test_new_role_chunk() {
        let chunk = ChatCompletionChunk::new_role("flare-1b", "id-42");
        let json = serde_json::to_string(&chunk).unwrap();
        assert!(json.contains("\"role\":\"assistant\""));
        // content should be absent
        assert!(!json.contains("\"content\""));
    }
}
