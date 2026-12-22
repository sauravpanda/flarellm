//! Schema-constrained JSON decoding.
//!
//! [`JsonSchema`] compiles a deliberately small JSON Schema subset.
//! [`JsonConstraint`] tracks the bytes generated so far with a pushdown
//! matcher and, before each sampling step, masks every token whose bytes
//! cannot continue a document that satisfies the schema. End-of-sequence is
//! allowed only once the JSON value is complete.
//!
//! The matcher works on bytes, not characters, so tokens that end inside a
//! UTF-8 sequence, or that span several grammar symbols (`"},{"`), are
//! handled the same way as any other token. Every state the matcher accepts
//! can still be completed, so the mask never leads generation into a dead
//! end.
//!
//! # Supported schema subset
//!
//! | Keyword | Notes |
//! |---|---|
//! | `type` | `object`, `array`, `string`, `number`, `integer`, `boolean`, `null`, or a list of these |
//! | `properties` | At most 64 per object. Only declared properties are generated |
//! | `required` | Names must be declared in `properties` |
//! | `additionalProperties` | Only `false` (the default behaviour) |
//! | `items`, `minItems`, `maxItems` | `items` must be a single schema |
//! | `minLength`, `maxLength` | String length in Unicode scalar values |
//! | `enum`, `const` | At most 64 values; matched in canonical (compact) JSON form |
//! | `title`, `description`, `$schema`, `$comment`, `default`, `examples` | Ignored annotations |
//!
//! Every other keyword (`$ref`, `anyOf`, `pattern`, `format`, `minimum`, …)
//! is rejected with [`ConstraintError::Unsupported`] rather than silently
//! ignored. Output is ordinary JSON: properties may appear in any order and up
//! to [`MAX_WHITESPACE_RUN`] whitespace bytes are allowed between tokens.
//! Strings never contain `\u` escapes of UTF-16 surrogates (characters outside
//! the BMP are written as raw UTF-8). Numbers are limited to
//! [`MAX_NUMBER_DIGITS`] digits per part and two exponent digits.
//!
//! [`JsonConstraint::for_tools`] applies the same matcher to tool-call
//! arguments inside a [`ToolGrammar`] for the call envelope (see
//! [`crate::tools`]).
//!
//! Schema conformance does not make the content factually correct.

use std::sync::Arc;

use serde_json::{Map, Value};
use thiserror::Error;

/// Errors from compiling a schema or constraining generation.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ConstraintError {
    /// The schema is not valid JSON or is malformed.
    #[error("invalid JSON schema: {0}")]
    InvalidSchema(String),
    /// The schema uses a feature outside the supported subset.
    #[error("unsupported JSON schema feature: {0}")]
    Unsupported(String),
    /// No value can satisfy the schema (e.g. `minItems` > `maxItems`).
    #[error("unsatisfiable JSON schema: {0}")]
    Impossible(String),
    /// No token in the vocabulary can continue the document.
    #[error("no token in the vocabulary can continue the JSON output")]
    NoValidToken,
    /// A token was fed that is not a valid continuation.
    #[error("token {0} is not a valid JSON continuation")]
    InvalidToken(u32),
    /// The token vocabulary cannot be used for constrained decoding.
    #[error("invalid token vocabulary: {0}")]
    InvalidVocabulary(String),
}

/// Maximum consecutive insignificant whitespace bytes between JSON tokens.
pub const MAX_WHITESPACE_RUN: u16 = 24;
/// Maximum digits in the integer or fraction part of a number.
pub const MAX_NUMBER_DIGITS: u16 = 16;
const MAX_EXPONENT_DIGITS: u16 = 2;
const MAX_SET: usize = 64;
const MAX_DEPTH: usize = 32;
const MAX_NODES: usize = 4096;

const T_STRING: u8 = 1;
const T_NUMBER: u8 = 2;
const T_INTEGER: u8 = 4;
const T_BOOLEAN: u8 = 8;
const T_NULL: u8 = 16;
const T_OBJECT: u8 = 32;
const T_ARRAY: u8 = 64;

#[derive(Debug, Clone)]
struct ObjectSpec {
    /// Canonical encodings of the property names, including both quotes.
    names: Vec<Vec<u8>>,
    /// Schema node of each property.
    props: Vec<u32>,
    required: u64,
}

#[derive(Debug, Clone)]
struct Node {
    types: u8,
    min_length: u32,
    max_length: Option<u32>,
    object: Option<ObjectSpec>,
    items: Option<u32>,
    min_items: u32,
    max_items: Option<u32>,
    /// `enum`/`const` values in canonical JSON; replaces `types` when present.
    literals: Option<Vec<Vec<u8>>>,
}

/// A compiled JSON Schema (see the module docs for the supported subset).
#[derive(Debug, Clone)]
pub struct JsonSchema {
    nodes: Vec<Node>,
}

const ANNOTATIONS: &[&str] = &[
    "title",
    "description",
    "$schema",
    "$comment",
    "default",
    "examples",
];
const KEYWORDS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "items",
    "minItems",
    "maxItems",
    "minLength",
    "maxLength",
    "enum",
    "const",
];

fn type_bit(name: &str) -> Result<u8, ConstraintError> {
    Ok(match name {
        "string" => T_STRING,
        "number" => T_NUMBER,
        "integer" => T_INTEGER,
        "boolean" => T_BOOLEAN,
        "null" => T_NULL,
        "object" => T_OBJECT,
        "array" => T_ARRAY,
        other => {
            return Err(ConstraintError::InvalidSchema(format!(
                "unknown type {other:?}"
            )))
        }
    })
}

fn value_type_bit(value: &Value) -> u8 {
    match value {
        Value::String(_) => T_STRING,
        Value::Number(n) if n.is_i64() || n.is_u64() => T_INTEGER | T_NUMBER,
        Value::Number(_) => T_NUMBER,
        Value::Bool(_) => T_BOOLEAN,
        Value::Null => T_NULL,
        Value::Object(_) => T_OBJECT,
        Value::Array(_) => T_ARRAY,
    }
}

fn get_count(map: &Map<String, Value>, key: &str) -> Result<Option<u32>, ConstraintError> {
    match map.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .filter(|&n| n <= u32::MAX as u64)
            .map(|n| Some(n as u32))
            .ok_or_else(|| {
                ConstraintError::InvalidSchema(format!("{key} must be a non-negative integer"))
            }),
    }
}

impl JsonSchema {
    /// Parse and compile a schema from JSON text.
    pub fn parse(text: &str) -> Result<Self, ConstraintError> {
        let value: Value = serde_json::from_str(text)
            .map_err(|e| ConstraintError::InvalidSchema(e.to_string()))?;
        Self::from_value(&value)
    }

    /// Compile a schema from a parsed JSON value.
    pub fn from_value(value: &Value) -> Result<Self, ConstraintError> {
        let mut schema = JsonSchema { nodes: Vec::new() };
        schema.compile(value, 0, "#")?;
        Ok(schema)
    }

    fn compile(&mut self, value: &Value, depth: usize, path: &str) -> Result<u32, ConstraintError> {
        if depth > MAX_DEPTH {
            return Err(ConstraintError::Unsupported(format!(
                "nesting deeper than {MAX_DEPTH} at {path}"
            )));
        }
        if self.nodes.len() >= MAX_NODES {
            return Err(ConstraintError::Unsupported(format!(
                "more than {MAX_NODES} schema nodes"
            )));
        }
        let map = match value {
            Value::Object(map) => map,
            Value::Bool(_) => {
                return Err(ConstraintError::Unsupported(format!(
                    "boolean schema at {path}"
                )))
            }
            _ => {
                return Err(ConstraintError::InvalidSchema(format!(
                    "schema at {path} must be an object"
                )))
            }
        };
        for key in map.keys() {
            if !KEYWORDS.contains(&key.as_str()) && !ANNOTATIONS.contains(&key.as_str()) {
                return Err(ConstraintError::Unsupported(format!(
                    "keyword {key:?} at {path}"
                )));
            }
        }
        let index = self.nodes.len();
        self.nodes.push(Node {
            types: 0,
            min_length: 0,
            max_length: None,
            object: None,
            items: None,
            min_items: 0,
            max_items: None,
            literals: None,
        });

        let mut types = match map.get("type") {
            None => 0,
            Some(Value::String(name)) => type_bit(name)?,
            Some(Value::Array(names)) => {
                let mut bits = 0;
                for name in names {
                    let name = name.as_str().ok_or_else(|| {
                        ConstraintError::InvalidSchema(format!(
                            "type list at {path} must hold strings"
                        ))
                    })?;
                    bits |= type_bit(name)?;
                }
                if bits == 0 {
                    return Err(ConstraintError::Impossible(format!(
                        "empty type list at {path}"
                    )));
                }
                bits
            }
            Some(_) => {
                return Err(ConstraintError::InvalidSchema(format!(
                    "type at {path} must be a string or a list"
                )))
            }
        };
        if types & T_NUMBER != 0 {
            types |= T_INTEGER;
        }

        let literal_values: Option<Vec<Value>> = match (map.get("enum"), map.get("const")) {
            (Some(_), Some(_)) => {
                return Err(ConstraintError::Unsupported(format!(
                    "both enum and const at {path}"
                )))
            }
            (Some(Value::Array(values)), None) => Some(values.clone()),
            (Some(_), None) => {
                return Err(ConstraintError::InvalidSchema(format!(
                    "enum at {path} must be a list"
                )))
            }
            (None, Some(value)) => Some(vec![value.clone()]),
            (None, None) => None,
        };
        if let Some(values) = literal_values {
            if values.is_empty() {
                return Err(ConstraintError::Impossible(format!("empty enum at {path}")));
            }
            if values.len() > MAX_SET {
                return Err(ConstraintError::Unsupported(format!(
                    "more than {MAX_SET} enum values at {path}"
                )));
            }
            let mut literals: Vec<Vec<u8>> = Vec::with_capacity(values.len());
            for v in &values {
                if types != 0 && value_type_bit(v) & types == 0 {
                    return Err(ConstraintError::Impossible(format!(
                        "enum value {v} at {path} does not match its type"
                    )));
                }
                let encoded = serde_json::to_vec(v)
                    .map_err(|e| ConstraintError::InvalidSchema(e.to_string()))?;
                if !literals.contains(&encoded) {
                    literals.push(encoded);
                }
            }
            for key in map.keys() {
                if !matches!(key.as_str(), "type" | "enum" | "const")
                    && !ANNOTATIONS.contains(&key.as_str())
                {
                    return Err(ConstraintError::Unsupported(format!(
                        "{key:?} combined with enum/const at {path}"
                    )));
                }
            }
            self.nodes[index].literals = Some(literals);
            return Ok(index as u32);
        }
        if types == 0 {
            return Err(ConstraintError::Unsupported(format!(
                "schema at {path} needs a type, enum or const"
            )));
        }

        let reject_unless = |bit: u8, keys: &[&str]| -> Result<(), ConstraintError> {
            for key in keys {
                if map.contains_key(*key) && types & bit == 0 {
                    return Err(ConstraintError::InvalidSchema(format!(
                        "{key:?} at {path} requires a matching type"
                    )));
                }
            }
            Ok(())
        };
        reject_unless(
            T_OBJECT,
            &["properties", "required", "additionalProperties"],
        )?;
        reject_unless(T_ARRAY, &["items", "minItems", "maxItems"])?;
        reject_unless(T_STRING, &["minLength", "maxLength"])?;

        let min_length = get_count(map, "minLength")?.unwrap_or(0);
        let max_length = get_count(map, "maxLength")?;
        if max_length.is_some_and(|max| max < min_length) {
            return Err(ConstraintError::Impossible(format!(
                "minLength > maxLength at {path}"
            )));
        }
        let min_items = get_count(map, "minItems")?.unwrap_or(0);
        let max_items = get_count(map, "maxItems")?;
        if max_items.is_some_and(|max| max < min_items) {
            return Err(ConstraintError::Impossible(format!(
                "minItems > maxItems at {path}"
            )));
        }

        let mut object = None;
        if types & T_OBJECT != 0 {
            match map.get("additionalProperties") {
                None | Some(Value::Bool(false)) => {}
                Some(_) => {
                    return Err(ConstraintError::Unsupported(format!(
                        "additionalProperties other than false at {path}"
                    )))
                }
            }
            let properties = match map.get("properties") {
                None => Map::new(),
                Some(Value::Object(p)) => p.clone(),
                Some(_) => {
                    return Err(ConstraintError::InvalidSchema(format!(
                        "properties at {path} must be an object"
                    )))
                }
            };
            if properties.len() > MAX_SET {
                return Err(ConstraintError::Unsupported(format!(
                    "more than {MAX_SET} properties at {path}"
                )));
            }
            let mut names = Vec::with_capacity(properties.len());
            let mut props = Vec::with_capacity(properties.len());
            let mut keys = Vec::with_capacity(properties.len());
            for (name, sub) in &properties {
                let child = self.compile(sub, depth + 1, &format!("{path}/properties/{name}"))?;
                names.push(
                    serde_json::to_vec(&Value::String(name.clone()))
                        .map_err(|e| ConstraintError::InvalidSchema(e.to_string()))?,
                );
                props.push(child);
                keys.push(name.clone());
            }
            let mut required = 0u64;
            match map.get("required") {
                None => {}
                Some(Value::Array(list)) => {
                    for item in list {
                        let name = item.as_str().ok_or_else(|| {
                            ConstraintError::InvalidSchema(format!(
                                "required at {path} must hold strings"
                            ))
                        })?;
                        let position = keys.iter().position(|k| k == name).ok_or_else(|| {
                            ConstraintError::Unsupported(format!(
                                "required property {name:?} at {path} is not declared in properties"
                            ))
                        })?;
                        required |= 1 << position;
                    }
                }
                Some(_) => {
                    return Err(ConstraintError::InvalidSchema(format!(
                        "required at {path} must be a list"
                    )))
                }
            }
            object = Some(ObjectSpec {
                names,
                props,
                required,
            });
        }

        let mut items = None;
        if types & T_ARRAY != 0 {
            match map.get("items") {
                None => {
                    if max_items != Some(0) {
                        return Err(ConstraintError::Unsupported(format!(
                            "array without items schema at {path}"
                        )));
                    }
                }
                Some(Value::Array(_)) => {
                    return Err(ConstraintError::Unsupported(format!(
                        "tuple items at {path}"
                    )))
                }
                Some(sub) => {
                    items = Some(self.compile(sub, depth + 1, &format!("{path}/items"))?)
                }
            }
        }

        let node = &mut self.nodes[index];
        node.types = types;
        node.min_length = min_length;
        node.max_length = max_length;
        node.object = object;
        node.items = items;
        node.min_items = min_items;
        node.max_items = max_items;
        Ok(index as u32)
    }

    fn node(&self, id: u32) -> &Node {
        &self.nodes[id as usize]
    }
}

// ---------------------------------------------------------------------------
// Byte-level matcher
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ObjPhase {
    /// After `{`: a key or `}`.
    Open,
    /// After `,`: a key.
    Key,
    /// After a key: `:`.
    Colon,
    /// A property value is being matched.
    Value,
    /// After a value: `,` or `}`.
    After,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ArrPhase {
    Open,
    Item,
    After,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumPhase {
    Minus,
    Zero,
    Int,
    Dot,
    Frac,
    Exp,
    ExpSign,
    ExpDigits,
}

impl NumPhase {
    fn complete(self) -> bool {
        matches!(
            self,
            NumPhase::Zero | NumPhase::Int | NumPhase::Frac | NumPhase::ExpDigits
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Escape {
    None,
    Backslash,
    /// Inside `\uXXXX`: digits read so far and the first digit.
    Hex(u8, u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Frame {
    Value {
        node: u32,
    },
    Object {
        node: u32,
        seen: u64,
        current: u8,
        phase: ObjPhase,
    },
    Key {
        node: u32,
        alive: u64,
        pos: u16,
    },
    Array {
        node: u32,
        count: u32,
        phase: ArrPhase,
    },
    Str {
        node: u32,
        len: u32,
        escape: Escape,
        /// Continuation bytes still expected in the current UTF-8 sequence.
        pending: u8,
        /// Allowed range for the next continuation byte.
        lo: u8,
        hi: u8,
    },
    Num {
        integer: bool,
        phase: NumPhase,
        digits: u16,
    },
    Lit {
        node: u32,
        alive: u64,
        pos: u16,
    },
    Word {
        word: u8,
        pos: u8,
    },
}

const WORDS: [&[u8]; 3] = [b"true", b"false", b"null"];

fn is_ws(b: u8) -> bool {
    matches!(b, b' ' | b'\n' | b'\r' | b'\t')
}

/// Incremental byte matcher for one JSON document.
#[derive(Debug, Clone)]
struct Matcher {
    stack: Vec<Frame>,
    ws_run: u16,
}

enum Step {
    Accept,
    Reject,
    /// The top frame is complete and does not take this byte: pop it and
    /// offer the byte to its parent.
    PopRetry,
}

impl Matcher {
    fn new() -> Self {
        Matcher {
            stack: vec![Frame::Value { node: 0 }],
            ws_run: 0,
        }
    }

    fn done(&self) -> bool {
        self.stack.is_empty()
    }

    fn ws(&mut self) -> Step {
        if self.ws_run < MAX_WHITESPACE_RUN {
            self.ws_run += 1;
            Step::Accept
        } else {
            Step::Reject
        }
    }

    /// Notify the parent (now on top) that its child value finished.
    fn child_done(&mut self) {
        match self.stack.last_mut() {
            Some(Frame::Object { phase, .. }) => *phase = ObjPhase::After,
            Some(Frame::Array { count, phase, .. }) => {
                *count += 1;
                *phase = ArrPhase::After;
            }
            _ => {}
        }
    }

    fn pop_value(&mut self) {
        self.stack.pop();
        self.child_done();
    }

    /// Whether the document can end here (possibly after closing a
    /// trailing number or literal).
    fn can_end(&self, schema: &JsonSchema) -> bool {
        match self.stack.as_slice() {
            [] => true,
            [Frame::Num { phase, .. }] => phase.complete(),
            [Frame::Lit { node, alive, pos }] => lit_complete(schema, *node, *alive, *pos),
            _ => false,
        }
    }

    fn feed(&mut self, schema: &JsonSchema, b: u8) -> bool {
        loop {
            let step = match self.stack.last().copied() {
                None => return false,
                Some(frame) => self.step(schema, frame, b),
            };
            match step {
                Step::Accept => {
                    if !is_ws(b) {
                        self.ws_run = 0;
                    }
                    return true;
                }
                Step::Reject => return false,
                Step::PopRetry => self.pop_value(),
            }
        }
    }

    fn start_value(&mut self, schema: &JsonSchema, node_id: u32, b: u8) -> Step {
        let node = schema.node(node_id);
        let replace = |m: &mut Matcher, f: Frame| {
            if let Some(top) = m.stack.last_mut() {
                *top = f;
            }
        };
        if let Some(literals) = &node.literals {
            let alive: u64 = literals
                .iter()
                .enumerate()
                .filter(|(_, l)| l.first() == Some(&b))
                .fold(0, |acc, (i, _)| acc | (1 << i));
            if alive == 0 {
                return Step::Reject;
            }
            replace(
                self,
                Frame::Lit {
                    node: node_id,
                    alive,
                    pos: 1,
                },
            );
            self.finish_lit_if_closed(schema);
            return Step::Accept;
        }
        let t = node.types;
        match b {
            b'{' if t & T_OBJECT != 0 => replace(
                self,
                Frame::Object {
                    node: node_id,
                    seen: 0,
                    current: 0,
                    phase: ObjPhase::Open,
                },
            ),
            b'[' if t & T_ARRAY != 0 => replace(
                self,
                Frame::Array {
                    node: node_id,
                    count: 0,
                    phase: ArrPhase::Open,
                },
            ),
            b'"' if t & T_STRING != 0 => replace(
                self,
                Frame::Str {
                    node: node_id,
                    len: 0,
                    escape: Escape::None,
                    pending: 0,
                    lo: 0,
                    hi: 0,
                },
            ),
            b'-' | b'0'..=b'9' if t & (T_NUMBER | T_INTEGER) != 0 => {
                let integer = t & T_NUMBER == 0;
                let phase = match b {
                    b'-' => NumPhase::Minus,
                    b'0' => NumPhase::Zero,
                    _ => NumPhase::Int,
                };
                replace(
                    self,
                    Frame::Num {
                        integer,
                        phase,
                        digits: u16::from(b != b'-'),
                    },
                );
            }
            b't' | b'f' if t & T_BOOLEAN != 0 => replace(
                self,
                Frame::Word {
                    word: u8::from(b == b'f'),
                    pos: 1,
                },
            ),
            b'n' if t & T_NULL != 0 => replace(self, Frame::Word { word: 2, pos: 1 }),
            _ => return Step::Reject,
        }
        Step::Accept
    }

    /// Pop a literal as soon as no candidate can grow any further.
    fn finish_lit_if_closed(&mut self, schema: &JsonSchema) {
        if let Some(Frame::Lit { node, alive, pos }) = self.stack.last().copied() {
            let literals = schema.node(node).literals.as_deref().unwrap_or(&[]);
            let can_grow = literals
                .iter()
                .enumerate()
                .any(|(i, l)| alive & (1 << i) != 0 && l.len() > pos as usize);
            if !can_grow {
                self.pop_value();
            }
        }
    }

    fn step(&mut self, schema: &JsonSchema, frame: Frame, b: u8) -> Step {
        match frame {
            Frame::Value { node } => {
                if is_ws(b) {
                    return self.ws();
                }
                self.start_value(schema, node, b)
            }
            Frame::Object {
                node,
                seen,
                current,
                phase,
            } => {
                let spec = match &schema.node(node).object {
                    Some(spec) => spec,
                    None => return Step::Reject,
                };
                let all: u64 = if spec.names.len() == 64 {
                    u64::MAX
                } else {
                    (1u64 << spec.names.len()) - 1
                };
                let unseen = all & !seen;
                if is_ws(b) && phase != ObjPhase::Value {
                    return self.ws();
                }
                match (phase, b) {
                    (ObjPhase::Open, b'}') | (ObjPhase::After, b'}')
                        if spec.required & !seen == 0 =>
                    {
                        self.pop_value();
                        Step::Accept
                    }
                    (ObjPhase::Open | ObjPhase::Key, b'"') if unseen != 0 => {
                        let alive = spec
                            .names
                            .iter()
                            .enumerate()
                            .filter(|(i, _)| unseen & (1 << i) != 0)
                            .fold(0u64, |acc, (i, _)| acc | (1 << i));
                        self.stack.push(Frame::Key {
                            node,
                            alive,
                            pos: 1,
                        });
                        Step::Accept
                    }
                    (ObjPhase::Colon, b':') => {
                        let child = spec.props[current as usize];
                        if let Some(Frame::Object { phase, .. }) = self.stack.last_mut() {
                            *phase = ObjPhase::Value;
                        }
                        self.stack.push(Frame::Value { node: child });
                        Step::Accept
                    }
                    (ObjPhase::After, b',') if unseen != 0 => {
                        if let Some(Frame::Object { phase, .. }) = self.stack.last_mut() {
                            *phase = ObjPhase::Key;
                        }
                        Step::Accept
                    }
                    _ => Step::Reject,
                }
            }
            Frame::Key { node, alive, pos } => {
                let spec = match &schema.node(node).object {
                    Some(spec) => spec,
                    None => return Step::Reject,
                };
                let p = pos as usize;
                let next = spec
                    .names
                    .iter()
                    .enumerate()
                    .filter(|(i, n)| alive & (1 << i) != 0 && n.get(p) == Some(&b))
                    .fold(0u64, |acc, (i, _)| acc | (1 << i));
                if next == 0 {
                    return Step::Reject;
                }
                // Quoted names are prefix-free: a name is complete exactly
                // when its closing quote has been matched.
                let complete = spec
                    .names
                    .iter()
                    .enumerate()
                    .find(|(i, n)| next & (1 << i) != 0 && n.len() == p + 1);
                if let Some((index, _)) = complete {
                    self.stack.pop();
                    if let Some(Frame::Object {
                        seen,
                        current,
                        phase,
                        ..
                    }) = self.stack.last_mut()
                    {
                        *seen |= 1 << index;
                        *current = index as u8;
                        *phase = ObjPhase::Colon;
                    }
                } else if let Some(Frame::Key { alive, pos, .. }) = self.stack.last_mut() {
                    *alive = next;
                    *pos += 1;
                }
                Step::Accept
            }
            Frame::Array { node, count, phase } => {
                let spec = schema.node(node);
                if is_ws(b) {
                    return self.ws();
                }
                let can_close = count >= spec.min_items;
                let can_add = spec.max_items.is_none_or(|max| count < max);
                match (phase, b) {
                    (ArrPhase::Open | ArrPhase::After, b']') if can_close => {
                        self.pop_value();
                        Step::Accept
                    }
                    (ArrPhase::After, b',') if can_add => {
                        if let Some(Frame::Array { phase, .. }) = self.stack.last_mut() {
                            *phase = ArrPhase::Item;
                        }
                        Step::Accept
                    }
                    (ArrPhase::Open | ArrPhase::Item, _) if can_add => match spec.items {
                        Some(item) => {
                            self.stack.push(Frame::Value { node: item });
                            let step = self.start_value(schema, item, b);
                            if matches!(step, Step::Reject) {
                                self.stack.pop();
                            }
                            step
                        }
                        None => Step::Reject,
                    },
                    _ => Step::Reject,
                }
            }
            Frame::Str {
                node,
                len,
                escape,
                pending,
                lo,
                hi,
            } => {
                let spec = schema.node(node);
                let room = spec.max_length.is_none_or(|max| len < max);
                let mut next = (len, escape, pending, lo, hi);
                if pending > 0 {
                    if b < lo || b > hi {
                        return Step::Reject;
                    }
                    next.2 = pending - 1;
                    next.3 = 0x80;
                    next.4 = 0xBF;
                    if next.2 == 0 {
                        next.0 += 1;
                    }
                } else {
                    match escape {
                        Escape::Backslash => match b {
                            b'"' | b'\\' | b'/' | b'b' | b'f' | b'n' | b'r' | b't' => {
                                next.1 = Escape::None;
                                next.0 += 1;
                            }
                            b'u' => next.1 = Escape::Hex(0, 0),
                            _ => return Step::Reject,
                        },
                        Escape::Hex(count, first) => {
                            if !b.is_ascii_hexdigit() {
                                return Step::Reject;
                            }
                            // Reject UTF-16 surrogates (\uD800-\uDFFF) on the
                            // second digit so no dead-end prefix is accepted.
                            if count == 1
                                && first.eq_ignore_ascii_case(&b'd')
                                && matches!(b.to_ascii_lowercase(), b'8'..=b'9' | b'a'..=b'f')
                            {
                                return Step::Reject;
                            }
                            if count == 3 {
                                next.1 = Escape::None;
                                next.0 += 1;
                            } else {
                                next.1 = Escape::Hex(count + 1, if count == 0 { b } else { first });
                            }
                        }
                        Escape::None => match b {
                            b'"' => {
                                if len < spec.min_length {
                                    return Step::Reject;
                                }
                                self.pop_value();
                                return Step::Accept;
                            }
                            _ if !room => return Step::Reject,
                            b'\\' => next.1 = Escape::Backslash,
                            0x00..=0x1F => return Step::Reject,
                            0x20..=0x7F => next.0 += 1,
                            0xC2..=0xDF => (next.2, next.3, next.4) = (1, 0x80, 0xBF),
                            0xE0 => (next.2, next.3, next.4) = (2, 0xA0, 0xBF),
                            0xE1..=0xEC | 0xEE..=0xEF => (next.2, next.3, next.4) = (2, 0x80, 0xBF),
                            0xED => (next.2, next.3, next.4) = (2, 0x80, 0x9F),
                            0xF0 => (next.2, next.3, next.4) = (3, 0x90, 0xBF),
                            0xF1..=0xF3 => (next.2, next.3, next.4) = (3, 0x80, 0xBF),
                            0xF4 => (next.2, next.3, next.4) = (3, 0x80, 0x8F),
                            _ => return Step::Reject,
                        },
                    }
                }
                if let Some(Frame::Str {
                    len,
                    escape,
                    pending,
                    lo,
                    hi,
                    ..
                }) = self.stack.last_mut()
                {
                    (*len, *escape, *pending, *lo, *hi) = next;
                }
                Step::Accept
            }
            Frame::Num {
                integer,
                phase,
                digits,
            } => {
                let digit = b.is_ascii_digit();
                let (new_phase, new_digits) = match (phase, b) {
                    (NumPhase::Minus, b'0') => (NumPhase::Zero, 1),
                    (NumPhase::Minus, _) if digit => (NumPhase::Int, 1),
                    (NumPhase::Int, _) if digit && digits < MAX_NUMBER_DIGITS => {
                        (NumPhase::Int, digits + 1)
                    }
                    (NumPhase::Zero | NumPhase::Int, b'.') if !integer => (NumPhase::Dot, 0),
                    (NumPhase::Zero | NumPhase::Int | NumPhase::Frac, b'e' | b'E') if !integer => {
                        (NumPhase::Exp, 0)
                    }
                    (NumPhase::Dot, _) if digit => (NumPhase::Frac, 1),
                    (NumPhase::Frac, _) if digit && digits < MAX_NUMBER_DIGITS => {
                        (NumPhase::Frac, digits + 1)
                    }
                    (NumPhase::Exp, b'+' | b'-') => (NumPhase::ExpSign, 0),
                    (NumPhase::Exp | NumPhase::ExpSign, _) if digit => (NumPhase::ExpDigits, 1),
                    (NumPhase::ExpDigits, _) if digit && digits < MAX_EXPONENT_DIGITS => {
                        (NumPhase::ExpDigits, digits + 1)
                    }
                    _ if phase.complete() => return Step::PopRetry,
                    _ => return Step::Reject,
                };
                if let Some(Frame::Num { phase, digits, .. }) = self.stack.last_mut() {
                    *phase = new_phase;
                    *digits = new_digits;
                }
                Step::Accept
            }
            Frame::Lit { node, alive, pos } => {
                let literals = schema.node(node).literals.as_deref().unwrap_or(&[]);
                let p = pos as usize;
                let next = literals
                    .iter()
                    .enumerate()
                    .filter(|(i, l)| alive & (1 << i) != 0 && l.get(p) == Some(&b))
                    .fold(0u64, |acc, (i, _)| acc | (1 << i));
                if next == 0 {
                    return if lit_complete(schema, node, alive, pos) {
                        Step::PopRetry
                    } else {
                        Step::Reject
                    };
                }
                if let Some(Frame::Lit { alive, pos, .. }) = self.stack.last_mut() {
                    *alive = next;
                    *pos += 1;
                }
                self.finish_lit_if_closed(schema);
                Step::Accept
            }
            Frame::Word { word, pos } => {
                let text = WORDS[word as usize];
                if text.get(pos as usize) != Some(&b) {
                    return Step::Reject;
                }
                if pos as usize + 1 == text.len() {
                    self.pop_value();
                } else if let Some(Frame::Word { pos, .. }) = self.stack.last_mut() {
                    *pos += 1;
                }
                Step::Accept
            }
        }
    }

    /// For the fast path: remaining characters a plain run may add to the
    /// string on top of the stack, when no escape or UTF-8 sequence is open.
    fn plain_string_room(&self, schema: &JsonSchema) -> Option<u32> {
        match self.stack.last() {
            Some(Frame::Str {
                node,
                len,
                escape: Escape::None,
                pending: 0,
                ..
            }) => Some(
                schema
                    .node(*node)
                    .max_length
                    .map_or(u32::MAX, |max| max.saturating_sub(*len)),
            ),
            _ => None,
        }
    }
}

fn lit_complete(schema: &JsonSchema, node: u32, alive: u64, pos: u16) -> bool {
    schema
        .node(node)
        .literals
        .as_deref()
        .unwrap_or(&[])
        .iter()
        .enumerate()
        .any(|(i, l)| alive & (1 << i) != 0 && l.len() == pos as usize)
}

// ---------------------------------------------------------------------------
// Token vocabulary
// ---------------------------------------------------------------------------

/// Byte strings of every token id, prepared for constrained decoding.
///
/// Build it once per tokenizer and share it between requests.
#[derive(Debug)]
pub struct TokenBytes {
    tokens: Vec<Option<Box<[u8]>>>,
    /// Token ids grouped by first byte.
    by_first: Vec<Vec<u32>>,
    /// For tokens that are plain string content (no quote, backslash,
    /// control byte or partial UTF-8): their length in characters.
    plain_chars: Vec<u32>,
}

const NOT_PLAIN: u32 = u32::MAX;

fn plain_chars(bytes: &[u8]) -> u32 {
    if bytes.iter().any(|&b| b == b'"' || b == b'\\' || b < 0x20) {
        return NOT_PLAIN;
    }
    match std::str::from_utf8(bytes) {
        Ok(s) => s.chars().count() as u32,
        Err(_) => NOT_PLAIN,
    }
}

impl TokenBytes {
    /// `tokens[id]` holds the bytes a token decodes to, or `None` for
    /// special/control tokens that must never appear inside JSON. Empty
    /// tokens are treated as `None`.
    pub fn new(tokens: Vec<Option<Vec<u8>>>) -> Self {
        let mut by_first = vec![Vec::new(); 256];
        let mut plain = Vec::with_capacity(tokens.len());
        let tokens: Vec<Option<Box<[u8]>>> = tokens
            .into_iter()
            .enumerate()
            .map(|(id, bytes)| {
                let bytes = bytes.filter(|b| !b.is_empty());
                match &bytes {
                    Some(b) => {
                        by_first[b[0] as usize].push(id as u32);
                        plain.push(plain_chars(b));
                    }
                    None => plain.push(NOT_PLAIN),
                }
                bytes.map(Vec::into_boxed_slice)
            })
            .collect();
        TokenBytes {
            tokens,
            by_first,
            plain_chars: plain,
        }
    }

    /// Number of token ids covered.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether no token ids are covered.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Bytes of a token, if it can appear in JSON output.
    pub fn bytes(&self, id: u32) -> Option<&[u8]> {
        self.tokens.get(id as usize)?.as_deref()
    }
}

// ---------------------------------------------------------------------------
// Tool-call grammar
// ---------------------------------------------------------------------------

/// Wire format of a tool call in model output.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolCallStyle {
    /// Hermes / Qwen: `<tool_call>\n{"name": "f", "arguments": {...}}\n</tool_call>`,
    /// optionally several, separated by `\n`.
    Hermes,
    /// Llama 3.x JSON tool calls: the whole reply is
    /// `{"name": "f", "parameters": {...}}`.
    LlamaJson,
}

impl ToolCallStyle {
    /// The text that starts a tool call.
    pub fn opener(self) -> &'static str {
        match self {
            ToolCallStyle::Hermes => "<tool_call>",
            ToolCallStyle::LlamaJson => "{",
        }
    }

    fn lit(self, lit: Lit) -> &'static [u8] {
        match (self, lit) {
            (ToolCallStyle::Hermes, Lit::Head) => b"<tool_call>\n{\"name\": ",
            (ToolCallStyle::Hermes, Lit::Next) => b"\n<tool_call>\n{\"name\": ",
            (ToolCallStyle::Hermes, Lit::ArgsKey) => b", \"arguments\": ",
            (ToolCallStyle::Hermes, Lit::Tail) => b"}\n</tool_call>",
            (ToolCallStyle::LlamaJson, Lit::Head | Lit::Next) => b"{\"name\": ",
            (ToolCallStyle::LlamaJson, Lit::ArgsKey) => b", \"parameters\": ",
            (ToolCallStyle::LlamaJson, Lit::Tail) => b"}",
        }
    }
}

/// When the model may or must call a tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolCallMode {
    /// Free text, or a tool call once the model writes the style's opener.
    Auto,
    /// The output is one or more tool calls (any declared tool).
    Required,
    /// The output is a call of the tool with this index.
    Named(usize),
}

/// Maximum number of tools in one request.
pub const MAX_TOOLS: usize = 64;

/// A compiled tool-call grammar: the tool names and the JSON schema of each
/// tool's arguments.
#[derive(Debug, Clone)]
pub struct ToolGrammar {
    schema: Arc<JsonSchema>,
    roots: Vec<u32>,
    /// Canonical JSON encoding of every tool name, including the quotes.
    names: Vec<Vec<u8>>,
    style: ToolCallStyle,
    mode: ToolCallMode,
    parallel: bool,
}

impl ToolGrammar {
    /// Compile `tools` (name, argument schema) for `style`. Each argument
    /// schema must describe an object and stay inside the supported subset.
    /// `parallel` allows several Hermes calls in one reply (Llama JSON calls
    /// are always single).
    pub fn new(
        tools: &[(String, Value)],
        style: ToolCallStyle,
        mode: ToolCallMode,
        parallel: bool,
    ) -> Result<Self, ConstraintError> {
        if tools.is_empty() {
            return Err(ConstraintError::InvalidSchema("no tools".into()));
        }
        if tools.len() > MAX_TOOLS {
            return Err(ConstraintError::Unsupported(format!(
                "more than {MAX_TOOLS} tools"
            )));
        }
        if let ToolCallMode::Named(index) = mode {
            if index >= tools.len() {
                return Err(ConstraintError::InvalidSchema(format!(
                    "tool index {index} out of range"
                )));
            }
        }
        let mut schema = JsonSchema { nodes: Vec::new() };
        let mut roots = Vec::with_capacity(tools.len());
        let mut names: Vec<Vec<u8>> = Vec::with_capacity(tools.len());
        for (name, params) in tools {
            let encoded = serde_json::to_vec(&Value::String(name.clone()))
                .map_err(|e| ConstraintError::InvalidSchema(e.to_string()))?;
            if names.contains(&encoded) {
                return Err(ConstraintError::InvalidSchema(format!(
                    "duplicate tool name {name:?}"
                )));
            }
            names.push(encoded);
            let path = format!("#/tools/{name}/parameters");
            let root = schema.compile(params, 0, &path)?;
            let node = schema.node(root);
            if node.literals.is_some() || node.types != T_OBJECT {
                return Err(ConstraintError::Unsupported(format!(
                    "{path} must be {{\"type\": \"object\"}}"
                )));
            }
            roots.push(root);
        }
        Ok(ToolGrammar {
            schema: Arc::new(schema),
            roots,
            names,
            style,
            mode,
            parallel: parallel && style == ToolCallStyle::Hermes,
        })
    }

    /// The wire format this grammar constrains.
    pub fn style(&self) -> ToolCallStyle {
        self.style
    }

    /// When a call is allowed or required.
    pub fn mode(&self) -> ToolCallMode {
        self.mode
    }

    fn start(&self) -> ToolState {
        match (self.mode, self.style) {
            (ToolCallMode::Auto, ToolCallStyle::Hermes) => ToolState::Free { kmp: 0 },
            (ToolCallMode::Auto, ToolCallStyle::LlamaJson) => ToolState::Lead { ws: 0 },
            _ => ToolState::Lit {
                lit: Lit::Head,
                pos: 0,
                tool: 0,
            },
        }
    }

    fn name_mask(&self) -> u64 {
        match self.mode {
            ToolCallMode::Named(index) => 1 << index,
            _ => {
                if self.names.len() == 64 {
                    u64::MAX
                } else {
                    (1u64 << self.names.len()) - 1
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Lit {
    /// Opener and the start of the call object.
    Head,
    /// Separator and opener of a further parallel call.
    Next,
    /// Between the name and the arguments.
    ArgsKey,
    /// After the arguments.
    Tail,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ToolState {
    /// Hermes `auto`: free text; `kmp` bytes of the opener are matched.
    Free { kmp: u16 },
    /// Llama `auto`: only whitespace so far.
    Lead { ws: u16 },
    /// Llama `auto`: a plain answer; no call can follow.
    Text,
    /// A fixed byte string.
    Lit { lit: Lit, pos: u16, tool: u8 },
    /// The quoted tool name.
    Name { alive: u64, pos: u16 },
    /// The arguments object of `tool` (matched by `ToolMachine::args`).
    Args { tool: u8 },
    /// Only end-of-sequence may follow.
    End,
}

/// Byte matcher for the tool-call grammar.
#[derive(Debug)]
struct ToolMachine {
    state: ToolState,
    /// Arguments matcher, meaningful in [`ToolState::Args`].
    args: Matcher,
}

impl Clone for ToolMachine {
    fn clone(&self) -> Self {
        ToolMachine {
            state: self.state,
            args: self.args.clone(),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.state = source.state;
        self.args.clone_from(&source.args);
    }
}

/// Next KMP state after matching `b` with `k` bytes of `pat` matched.
fn kmp_step(pat: &[u8], mut k: usize, b: u8) -> usize {
    loop {
        if pat.get(k) == Some(&b) {
            return k + 1;
        }
        if k == 0 {
            return 0;
        }
        // Longest proper border of pat[..k] (patterns here are tiny).
        k = (1..k)
            .rev()
            .find(|&n| pat[..n] == pat[k - n..k])
            .unwrap_or(0);
    }
}

impl ToolMachine {
    fn new(g: &ToolGrammar) -> Self {
        ToolMachine {
            state: g.start(),
            args: Matcher::new(),
        }
    }

    fn enter_lit_done(&mut self, g: &ToolGrammar, lit: Lit, tool: u8) {
        self.state = match lit {
            Lit::Head | Lit::Next => ToolState::Name {
                alive: g.name_mask(),
                pos: 0,
            },
            Lit::ArgsKey => {
                self.args.stack.clear();
                self.args.stack.push(Frame::Value {
                    node: g.roots[tool as usize],
                });
                self.args.ws_run = 0;
                ToolState::Args { tool }
            }
            Lit::Tail => {
                if g.parallel {
                    ToolState::Lit {
                        lit: Lit::Next,
                        pos: 0,
                        tool: 0,
                    }
                } else {
                    ToolState::End
                }
            }
        };
    }

    fn feed(&mut self, g: &ToolGrammar, b: u8) -> bool {
        match self.state {
            ToolState::Free { kmp } => {
                let opener = g.style.lit(Lit::Head);
                let open_len = g.style.opener().len();
                let k = kmp_step(&opener[..open_len], kmp as usize, b);
                if k == open_len {
                    self.state = ToolState::Lit {
                        lit: Lit::Head,
                        pos: k as u16,
                        tool: 0,
                    };
                } else {
                    self.state = ToolState::Free { kmp: k as u16 };
                }
                true
            }
            ToolState::Lead { ws } => {
                if is_ws(b) {
                    if ws >= MAX_WHITESPACE_RUN {
                        return false;
                    }
                    self.state = ToolState::Lead { ws: ws + 1 };
                } else if b == b'{' {
                    self.state = ToolState::Lit {
                        lit: Lit::Head,
                        pos: 1,
                        tool: 0,
                    };
                } else {
                    self.state = ToolState::Text;
                }
                true
            }
            ToolState::Text => true,
            ToolState::Lit { lit, pos, tool } => {
                let bytes = g.style.lit(lit);
                if bytes.get(pos as usize) != Some(&b) {
                    return false;
                }
                if pos as usize + 1 == bytes.len() {
                    self.enter_lit_done(g, lit, tool);
                } else {
                    self.state = ToolState::Lit {
                        lit,
                        pos: pos + 1,
                        tool,
                    };
                }
                true
            }
            ToolState::Name { alive, pos } => {
                let mut next = 0u64;
                let mut complete = None;
                for (i, name) in g.names.iter().enumerate() {
                    if alive & (1 << i) != 0 && name.get(pos as usize) == Some(&b) {
                        next |= 1 << i;
                        if name.len() == pos as usize + 1 {
                            complete = Some(i);
                        }
                    }
                }
                if next == 0 {
                    return false;
                }
                // Quoted names cannot be prefixes of each other, so a
                // completed name is the only one left.
                match complete {
                    Some(i) => {
                        self.state = ToolState::Lit {
                            lit: Lit::ArgsKey,
                            pos: 0,
                            tool: i as u8,
                        }
                    }
                    None => {
                        self.state = ToolState::Name {
                            alive: next,
                            pos: pos + 1,
                        }
                    }
                }
                true
            }
            ToolState::Args { tool } => {
                if !self.args.feed(&g.schema, b) {
                    return false;
                }
                if self.args.done() {
                    self.state = ToolState::Lit {
                        lit: Lit::Tail,
                        pos: 0,
                        tool,
                    };
                }
                true
            }
            ToolState::End => false,
        }
    }

    fn can_end(&self) -> bool {
        matches!(
            self.state,
            ToolState::Free { .. }
                | ToolState::Lead { .. }
                | ToolState::Text
                | ToolState::End
                | ToolState::Lit {
                    lit: Lit::Next,
                    pos: 0,
                    ..
                }
        )
    }

    fn in_call(&self) -> bool {
        !matches!(
            self.state,
            ToolState::Free { .. } | ToolState::Lead { .. } | ToolState::Text
        )
    }
}

// ---------------------------------------------------------------------------
// Constraint
// ---------------------------------------------------------------------------

#[derive(Debug)]
enum Machine {
    Json(Matcher),
    Tools(ToolMachine),
}

impl Clone for Machine {
    fn clone(&self) -> Self {
        match self {
            Machine::Json(m) => Machine::Json(m.clone()),
            Machine::Tools(m) => Machine::Tools(m.clone()),
        }
    }

    fn clone_from(&mut self, source: &Self) {
        match (self, source) {
            (Machine::Json(a), Machine::Json(b)) => a.clone_from(b),
            (Machine::Tools(a), Machine::Tools(b)) => a.clone_from(b),
            (this, source) => *this = source.clone(),
        }
    }
}

#[derive(Debug, Clone)]
enum Grammar {
    Json(Arc<JsonSchema>),
    Tools(Arc<ToolGrammar>),
}

impl Grammar {
    fn start(&self) -> Machine {
        match self {
            Grammar::Json(_) => Machine::Json(Matcher::new()),
            Grammar::Tools(g) => Machine::Tools(ToolMachine::new(g)),
        }
    }
}

impl Machine {
    fn feed(&mut self, grammar: &Grammar, b: u8) -> bool {
        match (self, grammar) {
            (Machine::Json(m), Grammar::Json(s)) => m.feed(s, b),
            (Machine::Tools(m), Grammar::Tools(g)) => m.feed(g, b),
            _ => false,
        }
    }

    fn can_end(&self, grammar: &Grammar) -> bool {
        match (self, grammar) {
            (Machine::Json(m), Grammar::Json(s)) => m.can_end(s),
            (Machine::Tools(m), Grammar::Tools(_)) => m.can_end(),
            _ => false,
        }
    }

    fn done(&self) -> bool {
        match self {
            Machine::Json(m) => m.done(),
            Machine::Tools(m) => m.state == ToolState::End,
        }
    }

    /// See [`Matcher::plain_string_room`]; only inside a JSON string.
    fn plain_string_room(&self, grammar: &Grammar) -> Option<u32> {
        match (self, grammar) {
            (Machine::Json(m), Grammar::Json(s)) => m.plain_string_room(s),
            (
                Machine::Tools(ToolMachine {
                    state: ToolState::Args { .. },
                    args,
                }),
                Grammar::Tools(g),
            ) => args.plain_string_room(&g.schema),
            _ => None,
        }
    }

    /// Whether any byte sequence is accepted from here (free text).
    fn accepts_anything(&self) -> bool {
        matches!(
            self,
            Machine::Tools(ToolMachine {
                state: ToolState::Text,
                ..
            })
        )
    }
}

/// Per-request constrained decoding state: one JSON value matching a schema
/// ([`JsonConstraint::new`]), or replies made of tool calls whose arguments
/// match each tool's schema ([`JsonConstraint::for_tools`]).
#[derive(Debug, Clone)]
pub struct JsonConstraint {
    grammar: Grammar,
    vocab: Arc<TokenBytes>,
    /// Bytes for token ids the vocabulary marks special (e.g. Qwen's
    /// `<tool_call>`), used only by tool grammars.
    extras: Vec<(u32, Box<[u8]>)>,
    eos: Vec<u32>,
    matcher: Machine,
    finished: bool,
    output: Vec<u8>,
}

/// Rejections tried by [`JsonConstraint::select_greedy`] before it falls
/// back to computing the full mask.
const GREEDY_PROBES: usize = 64;

impl JsonConstraint {
    /// Start constraining a new document. `eos` lists the end-of-sequence
    /// token ids; at least one is required.
    pub fn new(
        schema: Arc<JsonSchema>,
        vocab: Arc<TokenBytes>,
        eos: Vec<u32>,
    ) -> Result<Self, ConstraintError> {
        Self::build(Grammar::Json(schema), vocab, Vec::new(), eos)
    }

    /// Constrain a reply to the tool-call grammar. `extras` gives the bytes
    /// of special tokens that may spell the call markers (for example
    /// `(151657, b"<tool_call>")` for Qwen3); other special tokens stay
    /// excluded. With [`ToolCallMode::Auto`], free text is allowed until the
    /// style's opener appears, and the call body is constrained from there.
    pub fn for_tools(
        grammar: Arc<ToolGrammar>,
        vocab: Arc<TokenBytes>,
        extras: Vec<(u32, Vec<u8>)>,
        eos: Vec<u32>,
    ) -> Result<Self, ConstraintError> {
        let extras = extras
            .into_iter()
            .filter(|(id, bytes)| !bytes.is_empty() && !eos.contains(id))
            .map(|(id, bytes)| (id, bytes.into_boxed_slice()))
            .collect();
        Self::build(Grammar::Tools(grammar), vocab, extras, eos)
    }

    fn build(
        grammar: Grammar,
        vocab: Arc<TokenBytes>,
        extras: Vec<(u32, Box<[u8]>)>,
        eos: Vec<u32>,
    ) -> Result<Self, ConstraintError> {
        if eos.is_empty() {
            return Err(ConstraintError::InvalidVocabulary(
                "no end-of-sequence token".into(),
            ));
        }
        Ok(JsonConstraint {
            matcher: grammar.start(),
            grammar,
            vocab,
            extras,
            eos,
            finished: false,
            output: Vec::new(),
        })
    }

    /// Restart from an empty document.
    pub fn reset(&mut self) {
        self.matcher = self.grammar.start();
        self.finished = false;
        self.output.clear();
    }

    /// Whether the bytes so far form a complete value that satisfies the
    /// schema (for tool grammars: a reply that may end here). Truncated
    /// output is never complete.
    pub fn is_complete(&self) -> bool {
        self.matcher.can_end(&self.grammar)
    }

    /// Whether the value is closed and only end-of-sequence may follow.
    pub fn must_end(&self) -> bool {
        self.finished || self.matcher.done()
    }

    /// For tool grammars: whether a tool call has started. Always false for
    /// plain JSON constraints.
    pub fn in_tool_call(&self) -> bool {
        matches!(&self.matcher, Machine::Tools(m) if m.in_call())
    }

    /// The tool-call style, for tool grammars.
    pub fn tool_style(&self) -> Option<ToolCallStyle> {
        match &self.grammar {
            Grammar::Tools(g) => Some(g.style),
            Grammar::Json(_) => None,
        }
    }

    /// Bytes accepted so far.
    pub fn output(&self) -> &[u8] {
        &self.output
    }

    /// End-of-sequence token ids this constraint accepts at completion.
    pub fn eos_tokens(&self) -> &[u32] {
        &self.eos
    }

    fn is_eos(&self, id: u32) -> bool {
        self.eos.contains(&id)
    }

    fn extra(&self, id: u32) -> Option<&[u8]> {
        self.extras
            .iter()
            .find(|(extra, _)| *extra == id)
            .map(|(_, bytes)| &bytes[..])
    }

    fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        if !self.extras.is_empty() {
            if let Some(bytes) = self.extra(id) {
                return Some(bytes);
            }
        }
        self.vocab.bytes(id)
    }

    /// Whether `id` is a valid next token.
    pub fn allows(&self, id: u32) -> bool {
        if self.is_eos(id) {
            return self.is_complete();
        }
        if self.must_end() {
            return false;
        }
        match self.token_bytes(id) {
            Some(bytes) => {
                let mut m = self.matcher.clone();
                bytes.iter().all(|&b| m.feed(&self.grammar, b))
            }
            None => false,
        }
    }

    /// Allowed-token mask for the next step (`len` = model vocabulary size).
    pub fn mask(&self, len: usize) -> Vec<bool> {
        let mut allowed = vec![false; len];
        let set = |allowed: &mut Vec<bool>, id: u32| {
            if let Some(slot) = allowed.get_mut(id as usize) {
                *slot = true;
            }
        };
        if self.is_complete() {
            for &id in &self.eos {
                set(&mut allowed, id);
            }
        }
        if self.must_end() {
            return allowed;
        }
        let anything = self.matcher.accepts_anything();
        let room = self.matcher.plain_string_room(&self.grammar);
        let mut probe = self.matcher.clone();
        for first in 0..=255u8 {
            let ids = &self.vocab.by_first[first as usize];
            if ids.is_empty() {
                continue;
            }
            probe.clone_from(&self.matcher);
            if !probe.feed(&self.grammar, first) {
                continue;
            }
            let after_first = probe.clone();
            for &id in ids {
                if id as usize >= len || self.is_eos(id) {
                    continue;
                }
                if !self.extras.is_empty() && self.extra(id).is_some() {
                    continue;
                }
                if anything {
                    allowed[id as usize] = true;
                    continue;
                }
                if let Some(room) = room {
                    let chars = self.vocab.plain_chars[id as usize];
                    if chars != NOT_PLAIN && chars <= room {
                        allowed[id as usize] = true;
                        continue;
                    }
                }
                let Some(bytes) = self.vocab.bytes(id) else {
                    continue;
                };
                probe.clone_from(&after_first);
                if bytes[1..].iter().all(|&b| probe.feed(&self.grammar, b)) {
                    allowed[id as usize] = true;
                }
            }
        }
        for (id, _) in &self.extras {
            if (*id as usize) < len && self.allows(*id) {
                allowed[*id as usize] = true;
            }
        }
        allowed
    }

    /// Set the logits of every disallowed token to negative infinity.
    /// Returns the number of allowed tokens.
    pub fn apply_mask(&self, logits: &mut [f32]) -> Result<usize, ConstraintError> {
        let mask = self.mask(logits.len());
        let mut count = 0;
        for (logit, ok) in logits.iter_mut().zip(&mask) {
            if *ok {
                count += 1;
            } else {
                *logit = f32::NEG_INFINITY;
            }
        }
        if count == 0 {
            return Err(ConstraintError::NoValidToken);
        }
        Ok(count)
    }

    /// The highest-logit allowed token. Equivalent to masking then taking the
    /// argmax, but usually checks only a few candidates.
    pub fn select_greedy(&self, logits: &[f32]) -> Result<u32, ConstraintError> {
        let mut remaining = logits.to_vec();
        for _ in 0..GREEDY_PROBES {
            let mut best: Option<(usize, f32)> = None;
            for (i, &v) in remaining.iter().enumerate() {
                if !v.is_nan() && v != f32::NEG_INFINITY && best.is_none_or(|(_, b)| v > b) {
                    best = Some((i, v));
                }
            }
            let Some((id, _)) = best else {
                break;
            };
            if self.allows(id as u32) {
                return Ok(id as u32);
            }
            remaining[id] = f32::NEG_INFINITY;
        }
        let mut masked = logits.to_vec();
        self.apply_mask(&mut masked)?;
        let mut best: Option<(usize, f32)> = None;
        for (i, &v) in masked.iter().enumerate() {
            if v != f32::NEG_INFINITY && !v.is_nan() && best.is_none_or(|(_, b)| v > b) {
                best = Some((i, v));
            }
        }
        match best {
            Some((i, _)) => Ok(i as u32),
            None => {
                // All allowed logits were -inf/NaN: take any allowed token.
                let mask = self.mask(logits.len());
                mask.iter()
                    .position(|&ok| ok)
                    .map(|i| i as u32)
                    .ok_or(ConstraintError::NoValidToken)
            }
        }
    }

    /// Record a sampled token. Fails (leaving the state unchanged) if the
    /// token is not a valid continuation.
    pub fn advance(&mut self, id: u32) -> Result<(), ConstraintError> {
        if self.is_eos(id) {
            if !self.is_complete() {
                return Err(ConstraintError::InvalidToken(id));
            }
            self.finished = true;
            return Ok(());
        }
        if self.must_end() {
            return Err(ConstraintError::InvalidToken(id));
        }
        let bytes = self
            .token_bytes(id)
            .ok_or(ConstraintError::InvalidToken(id))?;
        let mut next = self.matcher.clone();
        if !bytes.iter().all(|&b| next.feed(&self.grammar, b)) {
            return Err(ConstraintError::InvalidToken(id));
        }
        let bytes = bytes.to_vec();
        self.matcher = next;
        self.output.extend_from_slice(&bytes);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn schema(text: &str) -> Arc<JsonSchema> {
        Arc::new(JsonSchema::parse(text).expect("schema"))
    }

    /// Byte-per-token vocabulary plus a few multi-byte tokens; id 0 is EOS.
    fn make_vocab(extra: &[&[u8]]) -> (Arc<TokenBytes>, Vec<Vec<u8>>) {
        let mut tokens: Vec<Option<Vec<u8>>> = vec![None];
        for b in 1..=255u8 {
            tokens.push(Some(vec![b]));
        }
        for e in extra {
            tokens.push(Some(e.to_vec()));
        }
        let list = tokens
            .iter()
            .map(|t| t.clone().unwrap_or_default())
            .collect();
        (Arc::new(TokenBytes::new(tokens)), list)
    }

    fn accepts(schema_text: &str, doc: &str) -> bool {
        let s = schema(schema_text);
        let mut m = Matcher::new();
        doc.bytes().all(|b| m.feed(&s, b)) && m.can_end(&s)
    }

    const ACTIONS: &str = r#"{"type":"object","properties":{"items":{"type":"array","maxItems":8,"items":{"type":"object","properties":{"task":{"type":"string","minLength":1},"owner":{"type":["string","null"]},"due":{"type":["string","null"]}},"required":["task","owner","due"],"additionalProperties":false}}},"required":["items"]}"#;

    #[test]
    fn accepts_valid_documents() {
        assert!(accepts(ACTIONS, r#"{"items":[]}"#));
        assert!(accepts(
            ACTIONS,
            r#"{"items":[{"task":"Send the deck","owner":"Ana","due":null}]}"#
        ));
        assert!(accepts(
            ACTIONS,
            "{\n  \"items\": [\n    {\"due\": \"May 5\", \"task\": \"x\", \"owner\": null}\n  ]\n}"
        ));
        assert!(accepts(r#"{"type":"number"}"#, "-12.5e+3"));
        assert!(accepts(r#"{"type":"integer"}"#, "0"));
        assert!(accepts(r#"{"type":"boolean"}"#, "false"));
        assert!(accepts(r#"{"enum":["red","green",1,12,null]}"#, "12"));
        assert!(accepts(r#"{"enum":["red","green",1,12,null]}"#, "1"));
        assert!(accepts(r#"{"type":"string"}"#, r#""a\"\\\/\né é 東京 🎉""#));
    }

    #[test]
    fn rejects_invalid_documents() {
        // Missing required field, unknown property, duplicate key.
        assert!(!accepts(
            ACTIONS,
            r#"{"items":[{"task":"x","owner":null}]}"#
        ));
        assert!(!accepts(ACTIONS, r#"{"items":[],"extra":1}"#));
        assert!(!accepts(ACTIONS, r#"{"items":[],"items":[]}"#));
        // Empty task violates minLength.
        assert!(!accepts(
            ACTIONS,
            r#"{"items":[{"task":"","owner":null,"due":null}]}"#
        ));
        // Wrong types, enum, leading zero, integer with fraction, trailing data.
        assert!(!accepts(ACTIONS, r#"{"items":{}}"#));
        assert!(!accepts(r#"{"enum":["red","green"]}"#, r#""blue""#));
        assert!(!accepts(r#"{"type":"number"}"#, "01"));
        assert!(!accepts(r#"{"type":"integer"}"#, "1.5"));
        assert!(!accepts(r#"{"type":"object","properties":{}}"#, "{} {}"));
        // Raw control characters, lone surrogate escapes, invalid UTF-8.
        assert!(!accepts(r#"{"type":"string"}"#, "\"a\nb\""));
        assert!(!accepts(r#"{"type":"string"}"#, r#""\ud83d""#));
        let s = schema(r#"{"type":"string"}"#);
        let mut m = Matcher::new();
        assert!(m.feed(&s, b'"'));
        assert!(!m.feed(&s, 0xC0));
        assert!(m.feed(&s, 0xE6));
        assert!(!m.feed(&s, b'a'), "a continuation byte is required");
    }

    #[test]
    fn rejects_unsupported_and_impossible_schemas() {
        for (text, unsupported) in [
            (r#"{"type":"string","pattern":"a+"}"#, true),
            (r#"{"anyOf":[{"type":"string"}]}"#, true),
            (r##"{"$ref":"#/x"}"##, true),
            (r#"{"type":"object","additionalProperties":true}"#, true),
            (
                r#"{"type":"object","properties":{},"required":["a"]}"#,
                true,
            ),
            (r#"{"type":"array"}"#, true),
            (r#"{}"#, true),
            (r#"{"type":"strin"}"#, false),
            (r#"[1]"#, false),
            (r#"not json"#, false),
        ] {
            let err = JsonSchema::parse(text).expect_err(text);
            assert_eq!(
                matches!(err, ConstraintError::Unsupported(_)),
                unsupported,
                "{text}: {err}"
            );
        }
        for text in [
            r#"{"enum":[]}"#,
            r#"{"type":"array","items":{"type":"null"},"minItems":3,"maxItems":2}"#,
            r#"{"type":"string","minLength":5,"maxLength":4}"#,
            r#"{"type":"string","enum":[1]}"#,
        ] {
            assert!(
                matches!(JsonSchema::parse(text), Err(ConstraintError::Impossible(_))),
                "{text}"
            );
        }
    }

    /// Every token the mask allows must be accepted by `advance`, every token
    /// it forbids must be rejected, and greedy selection must agree with it.
    #[test]
    fn mask_allows_exactly_valid_continuations() {
        let extra: &[&[u8]] = &[
            b"{\"",
            b"\":",
            b"\",\"",
            b"\"}",
            b"}]}",
            b"null",
            b"task",
            b" Ana",
            b"\xe6\x9d\xb1",
            b"\xe4\xba",
            b"\xac",
            b"\"},{\"",
            b"<|im_end|>",
        ];
        let (vocab, list) = make_vocab(extra);
        let s = schema(ACTIONS);
        let doc = r#"{"items":[{"task":"東京 Ana","owner":null,"due":"Fri"},{"task":"b","owner":"c","due":null}]}"#;
        let mut c = JsonConstraint::new(s, vocab.clone(), vec![0]).expect("constraint");
        for &b in doc.as_bytes() {
            let mask = c.mask(vocab.len());
            for (id, &ok) in mask.iter().enumerate() {
                assert_eq!(ok, c.allows(id as u32), "token {:?}", list[id]);
                let mut probe = c.clone();
                assert_eq!(probe.advance(id as u32).is_ok(), ok, "token {:?}", list[id]);
            }
            assert!(mask[b as usize], "byte {:?} must be allowed", b as char);
            assert!(!mask[0], "EOS before completion");
            c.advance(b as u32).expect("advance");
        }
        assert!(c.is_complete() && c.must_end());
        let mask = c.mask(vocab.len());
        assert_eq!(mask.iter().filter(|&&ok| ok).count(), 1);
        assert!(mask[0], "only EOS after the value closes");
        let parsed: Value = serde_json::from_slice(c.output()).expect("parses");
        assert_eq!(parsed["items"][0]["task"], "東京 Ana");
    }

    #[test]
    fn greedy_selection_matches_masked_argmax() {
        let (vocab, _) = make_vocab(&[b"{\"items\":[", b"\"task\":\""]);
        let s = schema(ACTIONS);
        let c = JsonConstraint::new(s, vocab.clone(), vec![0]).expect("constraint");
        // Prefer an invalid token, then the multi-byte opener.
        let mut logits = vec![0.0f32; vocab.len()];
        logits[b'x' as usize] = 9.0;
        logits[256] = 5.0;
        logits[b'{' as usize] = 4.0;
        assert_eq!(c.select_greedy(&logits), Ok(256));
        let mut masked = logits.clone();
        c.apply_mask(&mut masked).expect("mask");
        assert_eq!(crate::sampling::sample_greedy(&masked), 256);
    }

    /// Drive generation with adversarial pseudo-random logits: the output
    /// must always parse, satisfy the schema and end at a valid point.
    #[test]
    fn random_generation_always_parses() {
        let extra: &[&[u8]] = &[
            b"{\"",
            b"\":",
            b"\",\"",
            b"\"}",
            b"]}",
            b"null",
            b" null",
            b"\xe6\x9d\xb1",
            b"\xe4\xba",
            b"\xac",
            b"\\u00",
            b"\\ud8",
            b"\"},{\"",
            b"\n  ",
            b"12",
            b".5",
        ];
        let (vocab, _) = make_vocab(extra);
        let schemas = [
            ACTIONS,
            r#"{"type":"object","properties":{"label":{"enum":["spam","ham","unsure"]},"score":{"type":"number"},"tags":{"type":"array","items":{"type":"string","maxLength":6},"maxItems":3},"ok":{"type":"boolean"}},"required":["label","score","tags","ok"]}"#,
            r#"{"type":"array","items":{"type":"integer"},"minItems":1,"maxItems":4}"#,
        ];
        let mut rng = 0x2545_f491u32;
        for text in schemas {
            let s = schema(text);
            for _ in 0..40 {
                let mut c = JsonConstraint::new(s.clone(), vocab.clone(), vec![0]).expect("c");
                let mut ended = false;
                for _ in 0..4000 {
                    let mut logits: Vec<f32> = (0..vocab.len())
                        .map(|_| {
                            rng ^= rng << 13;
                            rng ^= rng >> 17;
                            rng ^= rng << 5;
                            (rng % 1000) as f32 / 100.0
                        })
                        .collect();
                    // Bias towards closing so documents finish.
                    for &b in b"\"]},0" {
                        logits[b as usize] += 4.0;
                    }
                    logits[0] += 8.0;
                    let id = c.select_greedy(&logits).expect("token");
                    c.advance(id).expect("advance");
                    if id == 0 {
                        ended = true;
                        break;
                    }
                }
                assert!(ended, "{text}: did not finish");
                let out = String::from_utf8(c.output().to_vec()).expect("utf-8");
                let parsed: Value = serde_json::from_str(&out)
                    .unwrap_or_else(|e| panic!("{text}: {out:?} does not parse: {e}"));
                if text == ACTIONS {
                    for item in parsed["items"].as_array().expect("items") {
                        assert!(item["task"].as_str().is_some_and(|t| !t.is_empty()));
                        assert!(item["owner"].is_null() || item["owner"].is_string());
                    }
                }
            }
        }
    }

    #[test]
    fn eos_only_at_completion_points() {
        let (vocab, _) = make_vocab(&[]);
        let s = schema(r#"{"type":"integer"}"#);
        let mut c = JsonConstraint::new(s, vocab, vec![0]).expect("c");
        assert!(!c.allows(0));
        assert_eq!(c.advance(0), Err(ConstraintError::InvalidToken(0)));
        c.advance(b'-' as u32).expect("minus");
        assert!(!c.allows(0));
        c.advance(b'4' as u32).expect("digit");
        assert!(c.allows(0) && c.allows(b'2' as u32) && !c.must_end());
        c.advance(0).expect("eos");
        assert!(c.must_end());
        assert!(!c.allows(b'2' as u32));
    }

    #[test]
    fn truncated_output_is_not_complete() {
        let (vocab, _) = make_vocab(&[]);
        let mut c = JsonConstraint::new(schema(ACTIONS), vocab, vec![0]).expect("c");
        for b in br#"{"items":[{"task":"a"#.iter() {
            c.advance(*b as u32).expect("advance");
        }
        assert!(!c.is_complete());
        c.reset();
        assert!(c.output().is_empty() && !c.is_complete());
    }

    #[test]
    fn utf8_split_across_tokens() {
        let (vocab, _) = make_vocab(&[b"\"\xe6\x9d", b"\xb1\xe4", b"\xba\xac\""]);
        let mut c =
            JsonConstraint::new(schema(r#"{"type":"string","maxLength":2}"#), vocab, vec![0])
                .expect("c");
        for id in [256, 257, 258] {
            assert!(c.allows(id), "token {id}");
            c.advance(id).expect("advance");
        }
        assert!(c.must_end());
        assert_eq!(std::str::from_utf8(c.output()), Ok("\"東京\""));
        // maxLength counts characters, not bytes.
        let (vocab, _) = make_vocab(&[b"\xe6\x9d\xb1\xe4\xba\xac"]);
        let mut c =
            JsonConstraint::new(schema(r#"{"type":"string","maxLength":1}"#), vocab, vec![0])
                .expect("c");
        c.advance(b'"' as u32).expect("quote");
        assert!(!c.allows(256));
    }

    #[test]
    fn special_tokens_are_never_allowed() {
        let mut tokens: Vec<Option<Vec<u8>>> = (0..=255u8).map(|b| Some(vec![b])).collect();
        tokens[0] = None;
        tokens.push(None); // e.g. <|im_end|> when it is not EOS
        let vocab = Arc::new(TokenBytes::new(tokens));
        let mut c =
            JsonConstraint::new(schema(r#"{"type":"string"}"#), vocab.clone(), vec![0]).expect("c");
        c.advance(b'"' as u32).expect("quote");
        let mask = c.mask(vocab.len() + 10);
        assert!(!mask[256] && !mask[266] && !mask[0]);
    }

    #[test]
    fn no_valid_token_is_an_error() {
        // A vocabulary without '{' (or whitespace) cannot start an object.
        let tokens: Vec<Option<Vec<u8>>> = (0..=255u8)
            .map(|b| (b != b'{' && b != 0 && !is_ws(b)).then(|| vec![b]))
            .collect();
        let c = JsonConstraint::new(
            schema(r#"{"type":"object","properties":{}}"#),
            Arc::new(TokenBytes::new(tokens)),
            vec![0],
        )
        .expect("c");
        let mut logits = vec![0.0; 256];
        assert_eq!(
            c.apply_mask(&mut logits),
            Err(ConstraintError::NoValidToken)
        );
        assert_eq!(c.select_greedy(&logits), Err(ConstraintError::NoValidToken));
    }

    #[test]
    fn whitespace_runs_are_bounded() {
        let (vocab, _) = make_vocab(&[]);
        let mut c = JsonConstraint::new(schema(ACTIONS), vocab, vec![0]).expect("c");
        for _ in 0..MAX_WHITESPACE_RUN {
            c.advance(b' ' as u32).expect("space");
        }
        assert!(!c.allows(b' ' as u32) && !c.allows(b'\n' as u32));
        assert!(c.allows(b'{' as u32));
    }
}
