//! OpenAI-shaped tool (function) calling.
//!
//! [`prepare`] renders a conversation with tool definitions, assistant tool
//! calls and tool results in the model's native format and, unless
//! `tool_choice` is `none`, builds a [`ToolGrammar`] so the reply can be
//! constrained with [`JsonConstraint::for_tools`]: tool names come from the
//! request and each call's arguments match that tool's JSON schema (the
//! subset in [`crate::json_constraint`]). [`parse_reply`] turns the generated
//! text back into content and [`ToolCall`]s.
//!
//! | Template | Tool-call format |
//! |---|---|
//! | [`ChatTemplate::Qwen3`] | Official Qwen3 template (`<tool_call>` Hermes JSON, `<tool_response>` results) |
//! | [`ChatTemplate::Llama3`] | Official Llama 3.1/3.2 JSON tool calls (tools in the first user message, `ipython` results) |
//! | Every other template | Generic: Qwen-style tool instructions in the system turn, Hermes calls, `<tool_response>` user turns |
//!
//! A schema-valid call is not necessarily the right call: the constraint
//! fixes the shape, the model still picks the tool and the values.
//!
//! [`JsonConstraint::for_tools`]: crate::json_constraint::JsonConstraint::for_tools

use std::fmt::Write as _;

use serde::de::{self, Deserialize, Deserializer, MapAccess, SeqAccess, Visitor};
use serde_json::Value;
use thiserror::Error;

use crate::chat::{ChatMessage, ChatTemplate, Role};
use crate::json_constraint::{
    ConstraintError, ToolCallMode, ToolCallStyle, ToolGrammar, MAX_TOOLS,
};

/// Errors from tool definitions, tool messages or tool choices.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ToolError {
    /// A tool definition is malformed.
    #[error("invalid tool: {0}")]
    InvalidTool(String),
    /// A message is malformed or not supported by the template.
    #[error("invalid message: {0}")]
    InvalidMessage(String),
    /// `tool_choice` is malformed or names an unknown tool.
    #[error("invalid tool_choice: {0}")]
    InvalidChoice(String),
    /// A tool's parameter schema is outside the supported subset.
    #[error("tool {tool:?}: {error}")]
    Schema {
        tool: String,
        error: ConstraintError,
    },
}

// ---------------------------------------------------------------------------
// Order-preserving JSON
// ---------------------------------------------------------------------------

/// A JSON value that keeps object keys in source order, so tool schemas
/// render exactly as given (the official templates use Python's
/// `json.dumps`, which preserves order).
#[derive(Debug, Clone, PartialEq)]
pub enum OrderedJson {
    Null,
    Bool(bool),
    Number(serde_json::Number),
    String(String),
    Array(Vec<OrderedJson>),
    Object(Vec<(String, OrderedJson)>),
}

impl<'de> Deserialize<'de> for OrderedJson {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = OrderedJson;
            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a JSON value")
            }
            fn visit_bool<E>(self, v: bool) -> Result<OrderedJson, E> {
                Ok(OrderedJson::Bool(v))
            }
            fn visit_i64<E>(self, v: i64) -> Result<OrderedJson, E> {
                Ok(OrderedJson::Number(v.into()))
            }
            fn visit_u64<E>(self, v: u64) -> Result<OrderedJson, E> {
                Ok(OrderedJson::Number(v.into()))
            }
            fn visit_f64<E: de::Error>(self, v: f64) -> Result<OrderedJson, E> {
                serde_json::Number::from_f64(v)
                    .map(OrderedJson::Number)
                    .ok_or_else(|| E::custom("non-finite number"))
            }
            fn visit_str<E>(self, v: &str) -> Result<OrderedJson, E> {
                Ok(OrderedJson::String(v.to_owned()))
            }
            fn visit_string<E>(self, v: String) -> Result<OrderedJson, E> {
                Ok(OrderedJson::String(v))
            }
            fn visit_unit<E>(self) -> Result<OrderedJson, E> {
                Ok(OrderedJson::Null)
            }
            fn visit_none<E>(self) -> Result<OrderedJson, E> {
                Ok(OrderedJson::Null)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<OrderedJson, A::Error> {
                let mut items = Vec::new();
                while let Some(item) = seq.next_element()? {
                    items.push(item);
                }
                Ok(OrderedJson::Array(items))
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<OrderedJson, A::Error> {
                let mut entries: Vec<(String, OrderedJson)> = Vec::new();
                while let Some((key, value)) = map.next_entry::<String, OrderedJson>()? {
                    // Last duplicate wins, at the first key's position (as Python's json).
                    match entries.iter_mut().find(|(k, _)| *k == key) {
                        Some(slot) => slot.1 = value,
                        None => entries.push((key, value)),
                    }
                }
                Ok(OrderedJson::Object(entries))
            }
        }
        deserializer.deserialize_any(V)
    }
}

impl From<&Value> for OrderedJson {
    fn from(value: &Value) -> Self {
        match value {
            Value::Null => OrderedJson::Null,
            Value::Bool(b) => OrderedJson::Bool(*b),
            Value::Number(n) => OrderedJson::Number(n.clone()),
            Value::String(s) => OrderedJson::String(s.clone()),
            Value::Array(a) => OrderedJson::Array(a.iter().map(Into::into).collect()),
            Value::Object(o) => {
                OrderedJson::Object(o.iter().map(|(k, v)| (k.clone(), v.into())).collect())
            }
        }
    }
}

impl OrderedJson {
    /// Parse JSON text, keeping key order.
    pub fn parse(text: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(text)
    }

    /// Convert to a `serde_json::Value` (key order is not kept).
    pub fn to_value(&self) -> Value {
        match self {
            OrderedJson::Null => Value::Null,
            OrderedJson::Bool(b) => Value::Bool(*b),
            OrderedJson::Number(n) => Value::Number(n.clone()),
            OrderedJson::String(s) => Value::String(s.clone()),
            OrderedJson::Array(a) => Value::Array(a.iter().map(Self::to_value).collect()),
            OrderedJson::Object(o) => {
                Value::Object(o.iter().map(|(k, v)| (k.clone(), v.to_value())).collect())
            }
        }
    }

    /// Look up an object member.
    pub fn get(&self, key: &str) -> Option<&OrderedJson> {
        match self {
            OrderedJson::Object(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    /// The string value, if this is a string.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            OrderedJson::String(s) => Some(s),
            _ => None,
        }
    }

    /// Python `json.dumps(value, ensure_ascii=False)` (what the Hugging Face
    /// `tojson` filter produces), or with `indent` like `tojson(indent=n)`.
    pub fn to_python_json(&self, indent: Option<usize>) -> String {
        let mut out = String::new();
        self.write_python(&mut out, indent, 0);
        out
    }

    /// Compact JSON (`{"a":1}`), keeping key order.
    pub fn to_compact_json(&self) -> String {
        let mut out = String::new();
        self.write_compact(&mut out);
        out
    }

    fn write_compact(&self, out: &mut String) {
        match self {
            OrderedJson::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    item.write_compact(out);
                }
                out.push(']');
            }
            OrderedJson::Object(entries) => {
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&Value::String(k.clone()).to_string());
                    out.push(':');
                    v.write_compact(out);
                }
                out.push('}');
            }
            other => out.push_str(&other.to_value().to_string()),
        }
    }

    fn write_python(&self, out: &mut String, indent: Option<usize>, level: usize) {
        let newline = |out: &mut String, level: usize| {
            if let Some(width) = indent {
                out.push('\n');
                out.push_str(&" ".repeat(width * level));
            }
        };
        let item_sep = if indent.is_some() { "," } else { ", " };
        match self {
            OrderedJson::Null => out.push_str("null"),
            OrderedJson::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            OrderedJson::Number(n) => out.push_str(&python_number(n)),
            OrderedJson::String(s) => python_string(out, s),
            OrderedJson::Array(items) => {
                if items.is_empty() {
                    out.push_str("[]");
                    return;
                }
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(item_sep);
                    }
                    newline(out, level + 1);
                    item.write_python(out, indent, level + 1);
                }
                newline(out, level);
                out.push(']');
            }
            OrderedJson::Object(entries) => {
                if entries.is_empty() {
                    out.push_str("{}");
                    return;
                }
                out.push('{');
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        out.push_str(item_sep);
                    }
                    newline(out, level + 1);
                    python_string(out, k);
                    out.push_str(": ");
                    v.write_python(out, indent, level + 1);
                }
                newline(out, level);
                out.push('}');
            }
        }
    }
}

/// Python `json.dumps` string encoding with `ensure_ascii=False`.
fn python_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

/// Python `repr` of a JSON number (`1.0`, `1e+16`, `1e-07`).
fn python_number(n: &serde_json::Number) -> String {
    if n.is_i64() || n.is_u64() {
        return n.to_string();
    }
    let Some(f) = n.as_f64() else {
        return n.to_string();
    };
    let debug = format!("{f:?}");
    match debug.split_once('e') {
        None => debug,
        Some((mantissa, exp)) => {
            let (sign, digits) = match exp.strip_prefix('-') {
                Some(d) => ('-', d),
                None => ('+', exp),
            };
            let mantissa = mantissa.strip_suffix(".0").unwrap_or(mantissa);
            format!("{mantissa}e{sign}{digits:0>2}")
        }
    }
}

// ---------------------------------------------------------------------------
// Tools, choices and messages
// ---------------------------------------------------------------------------

/// A function tool.
#[derive(Debug, Clone, PartialEq)]
pub struct Tool {
    /// `^[A-Za-z0-9_-]{1,64}$`, unique within a request.
    pub name: String,
    pub description: Option<String>,
    /// JSON schema of the arguments object.
    pub parameters: OrderedJson,
    /// The definition as given, rendered into the prompt.
    pub definition: OrderedJson,
}

fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
}

impl Tool {
    /// Parse an OpenAI tool (`{"type": "function", "function": {...}}`) or a
    /// bare function object (`{"name": ..., "parameters": ...}`).
    pub fn from_json(value: &OrderedJson) -> Result<Self, ToolError> {
        let function = match value.get("type") {
            Some(t) if t.as_str() == Some("function") => value
                .get("function")
                .ok_or_else(|| ToolError::InvalidTool("missing \"function\"".into()))?,
            Some(t) => {
                return Err(ToolError::InvalidTool(format!(
                    "unsupported tool type {}",
                    t.to_compact_json()
                )))
            }
            None => value,
        };
        if !matches!(function, OrderedJson::Object(_)) {
            return Err(ToolError::InvalidTool("a tool must be an object".into()));
        }
        let name = function
            .get("name")
            .and_then(OrderedJson::as_str)
            .ok_or_else(|| ToolError::InvalidTool("missing function name".into()))?;
        if !valid_name(name) {
            return Err(ToolError::InvalidTool(format!(
                "name {name:?} must match ^[A-Za-z0-9_-]{{1,64}}$"
            )));
        }
        let description = match function.get("description") {
            None | Some(OrderedJson::Null) => None,
            Some(OrderedJson::String(s)) => Some(s.clone()),
            Some(_) => {
                return Err(ToolError::InvalidTool(format!(
                    "{name}: description must be a string"
                )))
            }
        };
        let parameters = match function.get("parameters") {
            None | Some(OrderedJson::Null) => OrderedJson::Object(vec![
                ("type".into(), OrderedJson::String("object".into())),
                ("properties".into(), OrderedJson::Object(Vec::new())),
            ]),
            Some(p @ OrderedJson::Object(_)) => p.clone(),
            Some(_) => {
                return Err(ToolError::InvalidTool(format!(
                    "{name}: parameters must be an object"
                )))
            }
        };
        Ok(Tool {
            name: name.to_owned(),
            description,
            parameters,
            definition: value.clone(),
        })
    }
}

/// Parse a JSON array of tools and check names are unique.
pub fn parse_tools(value: &OrderedJson) -> Result<Vec<Tool>, ToolError> {
    let OrderedJson::Array(items) = value else {
        return Err(ToolError::InvalidTool("tools must be an array".into()));
    };
    if items.len() > MAX_TOOLS {
        return Err(ToolError::InvalidTool(format!(
            "at most {MAX_TOOLS} tools are supported"
        )));
    }
    let tools = items
        .iter()
        .map(Tool::from_json)
        .collect::<Result<Vec<_>, _>>()?;
    for (i, tool) in tools.iter().enumerate() {
        if tools[..i].iter().any(|t| t.name == tool.name) {
            return Err(ToolError::InvalidTool(format!(
                "duplicate tool name {:?}",
                tool.name
            )));
        }
    }
    Ok(tools)
}

/// OpenAI `tool_choice`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum ToolChoice {
    /// The model decides (default when tools are given).
    #[default]
    Auto,
    /// No call: tools are left out of the prompt.
    None,
    /// At least one call of any tool.
    Required,
    /// A call of this tool.
    Named(String),
}

impl ToolChoice {
    /// Parse `"auto" | "none" | "required"`, `{"name": ...}` or
    /// `{"type": "function", "function": {"name": ...}}`.
    pub fn from_json(value: &OrderedJson) -> Result<Self, ToolError> {
        match value {
            OrderedJson::Null => Ok(ToolChoice::Auto),
            OrderedJson::String(s) => match s.as_str() {
                "auto" => Ok(ToolChoice::Auto),
                "none" => Ok(ToolChoice::None),
                "required" => Ok(ToolChoice::Required),
                other => Err(ToolError::InvalidChoice(format!("unknown value {other:?}"))),
            },
            OrderedJson::Object(_) => {
                let named = value.get("function").unwrap_or(value);
                named
                    .get("name")
                    .and_then(OrderedJson::as_str)
                    .map(|n| ToolChoice::Named(n.to_owned()))
                    .ok_or_else(|| ToolError::InvalidChoice("missing function name".into()))
            }
            _ => Err(ToolError::InvalidChoice(
                "expected a string or an object".into(),
            )),
        }
    }
}

/// A tool call made by the assistant.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// The arguments object.
    pub arguments: OrderedJson,
}

impl ToolCall {
    /// Arguments as compact JSON text (OpenAI's `function.arguments`).
    pub fn arguments_json(&self) -> String {
        self.arguments.to_compact_json()
    }
}

/// Message role in a tool conversation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolRole {
    System,
    User,
    Assistant,
    Tool,
}

/// A chat message that may carry tool calls (assistant) or a tool result
/// (`role: "tool"`).
#[derive(Debug, Clone, PartialEq)]
pub struct ToolMessage {
    pub role: ToolRole,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
    pub tool_call_id: Option<String>,
}

impl ToolMessage {
    /// A message without tool calls.
    pub fn text(role: ToolRole, content: impl Into<String>) -> Self {
        ToolMessage {
            role,
            content: content.into(),
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }

    /// Parse an OpenAI message. Assistant `tool_calls` accept
    /// `{"id", "type": "function", "function": {"name", "arguments"}}` or
    /// `{"id", "name", "arguments"}`, with `arguments` as JSON text or an
    /// object. `content` may be null or a list of `{"type": "text"}` parts.
    pub fn from_json(value: &OrderedJson) -> Result<Self, ToolError> {
        let bad = |m: &str| ToolError::InvalidMessage(m.to_owned());
        let role = match value.get("role").and_then(OrderedJson::as_str) {
            Some("system") | Some("developer") => ToolRole::System,
            Some("user") => ToolRole::User,
            Some("assistant") => ToolRole::Assistant,
            Some("tool") => ToolRole::Tool,
            Some(other) => return Err(bad(&format!("unsupported role {other:?}"))),
            None => return Err(bad("missing role")),
        };
        let content = match value.get("content") {
            None | Some(OrderedJson::Null) => String::new(),
            Some(OrderedJson::String(s)) => s.clone(),
            Some(OrderedJson::Array(parts)) => {
                let mut text = String::new();
                for part in parts {
                    match (
                        part.get("type").and_then(OrderedJson::as_str),
                        part.get("text"),
                    ) {
                        (Some("text"), Some(OrderedJson::String(t))) => text.push_str(t),
                        _ => return Err(bad("only text content parts are supported")),
                    }
                }
                text
            }
            Some(_) => return Err(bad("content must be a string")),
        };
        let mut tool_calls = Vec::new();
        match value.get("tool_calls") {
            None | Some(OrderedJson::Null) => {}
            Some(OrderedJson::Array(calls)) => {
                if role != ToolRole::Assistant {
                    return Err(bad("only assistant messages carry tool_calls"));
                }
                for (i, call) in calls.iter().enumerate() {
                    let function = call.get("function").unwrap_or(call);
                    let name = function
                        .get("name")
                        .and_then(OrderedJson::as_str)
                        .ok_or_else(|| bad("tool call without a name"))?;
                    let arguments = match function.get("arguments") {
                        None | Some(OrderedJson::Null) => OrderedJson::Object(Vec::new()),
                        Some(OrderedJson::String(text)) => OrderedJson::parse(text)
                            .map_err(|e| bad(&format!("tool call arguments are not JSON: {e}")))?,
                        Some(other) => other.clone(),
                    };
                    if !matches!(arguments, OrderedJson::Object(_)) {
                        return Err(bad("tool call arguments must be an object"));
                    }
                    let id = call
                        .get("id")
                        .and_then(OrderedJson::as_str)
                        .map(str::to_owned)
                        .unwrap_or_else(|| format!("call_{i}"));
                    tool_calls.push(ToolCall {
                        id,
                        name: name.to_owned(),
                        arguments,
                    });
                }
            }
            Some(_) => return Err(bad("tool_calls must be an array")),
        }
        let tool_call_id = value
            .get("tool_call_id")
            .and_then(OrderedJson::as_str)
            .map(str::to_owned);
        Ok(ToolMessage {
            role,
            content,
            tool_calls,
            tool_call_id,
        })
    }
}

/// Parse a JSON array of messages.
pub fn parse_messages(value: &OrderedJson) -> Result<Vec<ToolMessage>, ToolError> {
    match value {
        OrderedJson::Array(items) if !items.is_empty() => {
            items.iter().map(ToolMessage::from_json).collect()
        }
        OrderedJson::Array(_) => Err(ToolError::InvalidMessage(
            "messages must not be empty".into(),
        )),
        _ => Err(ToolError::InvalidMessage(
            "messages must be an array".into(),
        )),
    }
}

// ---------------------------------------------------------------------------
// Rendering
// ---------------------------------------------------------------------------

/// Template variables that the official templates read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderOptions {
    /// Llama 3.x `date_string` ("Today Date: ..."). The official template
    /// uses the current date when the renderer provides `strftime_now`, and
    /// otherwise its fallback, `26 Jul 2024`, which is the default here so
    /// prompts are reproducible.
    pub date_string: String,
}

impl Default for RenderOptions {
    fn default() -> Self {
        RenderOptions {
            date_string: "26 Jul 2024".into(),
        }
    }
}

/// The tool-call wire format a template uses.
pub fn style_for(template: ChatTemplate) -> ToolCallStyle {
    match template {
        ChatTemplate::Llama3 => ToolCallStyle::LlamaJson,
        _ => ToolCallStyle::Hermes,
    }
}

/// Render `messages` (and `tools`, if any) with `template`, ending with the
/// generation prompt.
pub fn render(
    template: ChatTemplate,
    messages: &[ToolMessage],
    tools: &[Tool],
    options: &RenderOptions,
) -> Result<String, ToolError> {
    if messages.is_empty() {
        return Err(ToolError::InvalidMessage(
            "messages must not be empty".into(),
        ));
    }
    match template {
        ChatTemplate::Qwen3 => Ok(render_qwen3(messages, tools)),
        ChatTemplate::Llama3 => render_llama3(messages, tools, options),
        other => Ok(render_generic(other, messages, tools)),
    }
}

const HERMES_TOOLS_INTRO: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const HERMES_TOOLS_OUTRO: &str = "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";

fn hermes_tools_block(tools: &[Tool]) -> String {
    let mut out = String::from(HERMES_TOOLS_INTRO);
    for tool in tools {
        out.push('\n');
        out.push_str(&tool.definition.to_python_json(None));
    }
    out.push_str(HERMES_TOOLS_OUTRO);
    out
}

fn hermes_call(call: &ToolCall) -> String {
    format!(
        "<tool_call>\n{{\"name\": \"{}\", \"arguments\": {}}}\n</tool_call>",
        call.name,
        call.arguments.to_python_json(None)
    )
}

/// Port of the official Qwen3 chat template (`enable_thinking=false`).
fn render_qwen3(messages: &[ToolMessage], tools: &[Tool]) -> String {
    let mut out = String::new();
    let first_system = messages[0].role == ToolRole::System;
    if !tools.is_empty() {
        out.push_str("<|im_start|>system\n");
        if first_system {
            out.push_str(&messages[0].content);
            out.push_str("\n\n");
        }
        out.push_str(&hermes_tools_block(tools));
        out.push_str("<|im_end|>\n");
    } else if first_system {
        out.push_str("<|im_start|>system\n");
        out.push_str(&messages[0].content);
        out.push_str("<|im_end|>\n");
    }
    let last_query = messages
        .iter()
        .rposition(|m| {
            m.role == ToolRole::User
                && !(m.content.starts_with("<tool_response>")
                    && m.content.ends_with("</tool_response>"))
        })
        .unwrap_or(messages.len() - 1);
    for (index, message) in messages.iter().enumerate() {
        let content = message.content.as_str();
        match message.role {
            ToolRole::User => {
                let _ = write!(out, "<|im_start|>user\n{content}<|im_end|>\n");
            }
            ToolRole::System => {
                if index > 0 {
                    let _ = write!(out, "<|im_start|>system\n{content}<|im_end|>\n");
                }
            }
            ToolRole::Assistant => {
                let (reasoning, content) = if content.contains("</think>") {
                    let first = content.split("</think>").next().unwrap_or("");
                    (
                        first
                            .trim_end_matches('\n')
                            .rsplit("<think>")
                            .next()
                            .unwrap_or("")
                            .trim_start_matches('\n'),
                        content
                            .rsplit("</think>")
                            .next()
                            .unwrap_or("")
                            .trim_start_matches('\n'),
                    )
                } else {
                    ("", content)
                };
                out.push_str("<|im_start|>assistant\n");
                if index > last_query && (index + 1 == messages.len() || !reasoning.is_empty()) {
                    let _ = write!(
                        out,
                        "<think>\n{}\n</think>\n\n{}",
                        reasoning.trim_matches('\n'),
                        content.trim_start_matches('\n')
                    );
                } else {
                    out.push_str(content);
                }
                for (i, call) in message.tool_calls.iter().enumerate() {
                    if (i == 0 && !content.is_empty()) || i > 0 {
                        out.push('\n');
                    }
                    out.push_str(&hermes_call(call));
                }
                out.push_str("<|im_end|>\n");
            }
            ToolRole::Tool => {
                if index == 0 || messages[index - 1].role != ToolRole::Tool {
                    out.push_str("<|im_start|>user");
                }
                let _ = write!(out, "\n<tool_response>\n{content}\n</tool_response>");
                if index + 1 == messages.len() || messages[index + 1].role != ToolRole::Tool {
                    out.push_str("<|im_end|>\n");
                }
            }
        }
    }
    out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n\n");
    out
}

/// Port of the official Llama 3.1/3.2 template with JSON tool calls and the
/// default `tools_in_user_message=true`. Plain conversations without tools or
/// tool messages keep using [`ChatTemplate::Llama3`].
fn render_llama3(
    messages: &[ToolMessage],
    tools: &[Tool],
    options: &RenderOptions,
) -> Result<String, ToolError> {
    let uses_tools = !tools.is_empty()
        || messages
            .iter()
            .any(|m| m.role == ToolRole::Tool || !m.tool_calls.is_empty());
    if !uses_tools {
        return Ok(ChatTemplate::Llama3.apply(&to_chat(messages)));
    }
    let (system, mut rest) = match messages.split_first() {
        Some((first, rest)) if first.role == ToolRole::System => (first.content.trim(), rest),
        _ => ("", messages),
    };
    let mut out = String::from("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n");
    if !tools.is_empty() {
        out.push_str("Environment: ipython\n");
    }
    out.push_str("Cutting Knowledge Date: December 2023\n");
    let _ = write!(out, "Today Date: {}\n\n", options.date_string);
    out.push_str(system);
    out.push_str("<|eot_id|>");
    if !tools.is_empty() {
        let Some((first, tail)) = rest.split_first() else {
            return Err(ToolError::InvalidMessage(
                "Llama 3 puts tools in the first user message; there is none".into(),
            ));
        };
        rest = tail;
        out.push_str("<|start_header_id|>user<|end_header_id|>\n\n");
        out.push_str("Given the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\n");
        out.push_str("Respond in the format {\"name\": function name, \"parameters\": dictionary of argument name and its value}.Do not use variables.\n\n");
        for tool in tools {
            out.push_str(&tool.definition.to_python_json(Some(4)));
            out.push_str("\n\n");
        }
        out.push_str(first.content.trim());
        out.push_str("<|eot_id|>");
    }
    for message in rest {
        match message.role {
            ToolRole::Tool => {
                out.push_str("<|start_header_id|>ipython<|end_header_id|>\n\n");
                // The template applies `tojson` to iterable content, which
                // includes strings.
                out.push_str(&OrderedJson::String(message.content.clone()).to_python_json(None));
                out.push_str("<|eot_id|>");
            }
            _ if !message.tool_calls.is_empty() => {
                if message.tool_calls.len() != 1 {
                    return Err(ToolError::InvalidMessage(
                        "Llama 3 supports a single tool call per assistant message".into(),
                    ));
                }
                let call = &message.tool_calls[0];
                let _ = write!(
                    out,
                    "<|start_header_id|>assistant<|end_header_id|>\n\n{{\"name\": \"{}\", \"parameters\": {}}}<|eot_id|>",
                    call.name,
                    call.arguments.to_python_json(None)
                );
            }
            role => {
                let role = match role {
                    ToolRole::System => "system",
                    ToolRole::User => "user",
                    _ => "assistant",
                };
                let _ = write!(
                    out,
                    "<|start_header_id|>{role}<|end_header_id|>\n\n{}<|eot_id|>",
                    message.content.trim()
                );
            }
        }
    }
    out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
    Ok(out)
}

fn to_chat(messages: &[ToolMessage]) -> Vec<ChatMessage> {
    messages
        .iter()
        .map(|m| ChatMessage {
            role: match m.role {
                ToolRole::System => Role::System,
                ToolRole::User | ToolRole::Tool => Role::User,
                ToolRole::Assistant => Role::Assistant,
            },
            content: m.content.clone(),
        })
        .collect()
}

/// Generic Hermes-style rendering on top of any text template.
fn render_generic(template: ChatTemplate, messages: &[ToolMessage], tools: &[Tool]) -> String {
    let mut chat: Vec<ChatMessage> = Vec::with_capacity(messages.len() + 1);
    let mut rest = messages;
    if !tools.is_empty() {
        let mut system = String::new();
        if let Some((first, tail)) = messages.split_first() {
            if first.role == ToolRole::System {
                system.push_str(&first.content);
                system.push_str("\n\n");
                rest = tail;
            }
        }
        system.push_str(&hermes_tools_block(tools));
        chat.push(ChatMessage {
            role: Role::System,
            content: system,
        });
    }
    for message in rest {
        match message.role {
            ToolRole::Tool => {
                let response = format!("<tool_response>\n{}\n</tool_response>", message.content);
                match chat.last_mut() {
                    Some(last)
                        if last.role == Role::User
                            && last.content.ends_with("</tool_response>") =>
                    {
                        last.content.push('\n');
                        last.content.push_str(&response);
                    }
                    _ => chat.push(ChatMessage {
                        role: Role::User,
                        content: response,
                    }),
                }
            }
            ToolRole::Assistant if !message.tool_calls.is_empty() => {
                let mut content = message.content.clone();
                for call in &message.tool_calls {
                    if !content.is_empty() {
                        content.push('\n');
                    }
                    content.push_str(&hermes_call(call));
                }
                chat.push(ChatMessage {
                    role: Role::Assistant,
                    content,
                });
            }
            _ => chat.extend(to_chat(std::slice::from_ref(message))),
        }
    }
    template.apply(&chat)
}

// ---------------------------------------------------------------------------
// Requests and replies
// ---------------------------------------------------------------------------

/// A rendered tool request.
#[derive(Debug, Clone)]
pub struct Prepared {
    /// The prompt, ending with the generation prompt.
    pub prompt: String,
    /// The grammar for [`JsonConstraint::for_tools`]; `None` for
    /// `tool_choice: "none"` or when no tools are given.
    ///
    /// [`JsonConstraint::for_tools`]: crate::json_constraint::JsonConstraint::for_tools
    pub grammar: Option<ToolGrammar>,
    pub style: ToolCallStyle,
}

/// Render a tool conversation and compile its reply grammar. Tool schemas
/// and the choice are validated here, before any inference.
pub fn prepare(
    template: ChatTemplate,
    messages: &[ToolMessage],
    tools: &[Tool],
    choice: &ToolChoice,
    parallel: bool,
    options: &RenderOptions,
) -> Result<Prepared, ToolError> {
    let style = style_for(template);
    let mode = match choice {
        ToolChoice::Auto => ToolCallMode::Auto,
        ToolChoice::None => {
            let prompt = render(template, messages, &[], options)?;
            return Ok(Prepared {
                prompt,
                grammar: None,
                style,
            });
        }
        ToolChoice::Required => ToolCallMode::Required,
        ToolChoice::Named(name) => ToolCallMode::Named(
            tools
                .iter()
                .position(|t| &t.name == name)
                .ok_or_else(|| ToolError::InvalidChoice(format!("unknown tool {name:?}")))?,
        ),
    };
    if tools.is_empty() {
        if mode != ToolCallMode::Auto {
            return Err(ToolError::InvalidChoice(
                "tool_choice requires tools".into(),
            ));
        }
        let prompt = render(template, messages, &[], options)?;
        return Ok(Prepared {
            prompt,
            grammar: None,
            style,
        });
    }
    let mut compiled = Vec::with_capacity(tools.len());
    for tool in tools {
        let schema = tool.parameters.to_value();
        // Report schema errors per tool.
        ToolGrammar::new(
            &[(tool.name.clone(), schema.clone())],
            style,
            ToolCallMode::Auto,
            false,
        )
        .map_err(|error| ToolError::Schema {
            tool: tool.name.clone(),
            error,
        })?;
        compiled.push((tool.name.clone(), schema));
    }
    let grammar =
        ToolGrammar::new(&compiled, style, mode, parallel).map_err(|error| ToolError::Schema {
            tool: String::new(),
            error,
        })?;
    let prompt = render(template, messages, tools, options)?;
    Ok(Prepared {
        prompt,
        grammar: Some(grammar),
        style,
    })
}

/// Token ids that spell the call markers but are special in the
/// vocabulary, with their bytes, for [`JsonConstraint::for_tools`].
/// `lookup` maps marker text to a token id.
///
/// [`JsonConstraint::for_tools`]: crate::json_constraint::JsonConstraint::for_tools
pub fn marker_tokens(
    style: ToolCallStyle,
    lookup: impl Fn(&str) -> Option<u32>,
) -> Vec<(u32, Vec<u8>)> {
    let markers: &[&str] = match style {
        ToolCallStyle::Hermes => &["<tool_call>", "</tool_call>"],
        ToolCallStyle::LlamaJson => &[],
    };
    markers
        .iter()
        .filter_map(|m| lookup(m).map(|id| (id, m.as_bytes().to_vec())))
        .collect()
}

/// A parsed assistant reply.
#[derive(Debug, Clone, PartialEq)]
pub struct Reply {
    /// Text outside tool calls (before the first call), trimmed.
    pub content: String,
    /// Complete tool calls, in order. A call cut off by the token budget is
    /// not included.
    pub tool_calls: Vec<ToolCall>,
}

fn call_id(text: &str, index: usize) -> String {
    // FNV-1a: deterministic ids, unique within a reply.
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in text.bytes().chain((index as u64).to_le_bytes()) {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0100_0000_01b3);
    }
    format!("call_{hash:016x}")
}

fn parse_call(body: &str, args_key: &str) -> Option<(String, OrderedJson)> {
    call_from(&OrderedJson::parse(body.trim()).ok()?, args_key)
}

fn call_from(value: &OrderedJson, args_key: &str) -> Option<(String, OrderedJson)> {
    let name = value.get("name")?.as_str()?.to_owned();
    let arguments = match value.get(args_key) {
        Some(a @ OrderedJson::Object(_)) => a.clone(),
        Some(OrderedJson::String(text)) => OrderedJson::parse(text).ok()?,
        None => OrderedJson::Object(Vec::new()),
        _ => return None,
    };
    matches!(arguments, OrderedJson::Object(_)).then_some((name, arguments))
}

/// Split generated text into content and tool calls.
pub fn parse_reply(style: ToolCallStyle, text: &str) -> Reply {
    let mut calls: Vec<(String, OrderedJson)> = Vec::new();
    let content = match style {
        ToolCallStyle::Hermes => {
            let Some(start) = text.find("<tool_call>") else {
                return Reply {
                    content: text.trim().to_owned(),
                    tool_calls: Vec::new(),
                };
            };
            let mut rest = &text[start..];
            while let Some(open) = rest.find("<tool_call>") {
                let after = &rest[open + "<tool_call>".len()..];
                // Read exactly one JSON value, so marker text inside a string
                // argument cannot end the call early.
                let mut values =
                    serde_json::Deserializer::from_str(after).into_iter::<OrderedJson>();
                let parsed = values.next().and_then(Result::ok);
                let end = values.byte_offset();
                let tail = after[end..].trim_start();
                match parsed {
                    Some(value) if tail.starts_with("</tool_call>") => {
                        if let Some(call) = call_from(&value, "arguments") {
                            calls.push(call);
                        }
                        rest = &tail["</tool_call>".len()..];
                    }
                    _ => match after.find("</tool_call>") {
                        Some(close) => rest = &after[close + "</tool_call>".len()..],
                        None => break,
                    },
                }
            }
            text[..start].trim().to_owned()
        }
        ToolCallStyle::LlamaJson => {
            let trimmed = text.trim();
            match trimmed
                .starts_with('{')
                .then(|| parse_call(trimmed, "parameters"))
                .flatten()
            {
                Some(call) => {
                    calls.push(call);
                    String::new()
                }
                None => trimmed.to_owned(),
            }
        }
    };
    Reply {
        content,
        tool_calls: calls
            .into_iter()
            .enumerate()
            .map(|(i, (name, arguments))| ToolCall {
                id: call_id(text, i),
                name,
                arguments,
            })
            .collect(),
    }
}

#[cfg(test)]
mod tests;
