use std::sync::Arc;

use super::*;
use crate::json_constraint::{JsonConstraint, JsonSchema, TokenBytes};

const FIXTURES: &str = include_str!("../../tests/fixtures/tools/templates.json");

fn tools_from(value: &OrderedJson) -> Vec<Tool> {
    match value {
        OrderedJson::Null => Vec::new(),
        v => parse_tools(v).expect("tools"),
    }
}

#[test]
fn renders_like_the_official_templates() {
    let fixtures = OrderedJson::parse(FIXTURES).expect("fixtures");
    let Some(OrderedJson::Array(cases)) = fixtures.get("cases") else {
        panic!("no cases");
    };
    assert!(cases.len() >= 8);
    for case in cases {
        let name = case
            .get("name")
            .and_then(OrderedJson::as_str)
            .expect("name");
        let template = match case.get("template").and_then(OrderedJson::as_str) {
            Some("qwen3") => ChatTemplate::Qwen3,
            Some("llama3") => ChatTemplate::Llama3,
            other => panic!("{name}: template {other:?}"),
        };
        let messages = parse_messages(case.get("messages").expect("messages")).expect("messages");
        let tools = tools_from(case.get("tools").expect("tools"));
        let expected = case
            .get("expected")
            .and_then(OrderedJson::as_str)
            .expect("expected");
        let got = render(template, &messages, &tools, &RenderOptions::default()).expect(name);
        assert_eq!(got, expected, "{name}");
    }
}

#[test]
fn qwen3_without_tools_matches_the_text_template() {
    let messages = vec![
        ToolMessage::text(ToolRole::System, "Be brief."),
        ToolMessage::text(ToolRole::User, "Hi"),
        ToolMessage::text(ToolRole::Assistant, "<think>\nhm\n</think>\n\nHello!"),
        ToolMessage::text(ToolRole::User, "Bye"),
    ];
    let chat = to_chat(&messages);
    assert_eq!(
        render(
            ChatTemplate::Qwen3,
            &messages,
            &[],
            &RenderOptions::default()
        )
        .expect("render"),
        ChatTemplate::Qwen3.apply(&chat)
    );
    assert_eq!(
        render(
            ChatTemplate::Llama3,
            &messages,
            &[],
            &RenderOptions::default()
        )
        .expect("render"),
        ChatTemplate::Llama3.apply(&chat)
    );
}

#[test]
fn generic_template_uses_hermes_blocks() {
    let messages = parse_messages(
        &OrderedJson::parse(
            r#"[{"role":"system","content":"S"},{"role":"user","content":"U"},
            {"role":"assistant","content":null,"tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\": 1}"}}]},
            {"role":"tool","tool_call_id":"a","content":"r1"},{"role":"tool","tool_call_id":"b","content":"r2"}]"#,
        )
        .expect("json"),
    )
    .expect("messages");
    let tools = parse_tools(
        &OrderedJson::parse(r#"[{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"x":{"type":"integer"}}}}}]"#)
            .expect("json"),
    )
    .expect("tools");
    let prompt = render(
        ChatTemplate::ChatML,
        &messages,
        &tools,
        &RenderOptions::default(),
    )
    .expect("render");
    assert!(
        prompt.starts_with("<|im_start|>system\nS\n\n# Tools\n"),
        "{prompt}"
    );
    assert!(prompt.contains(
        "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"x\": 1}}\n</tool_call><|im_end|>"
    ));
    assert!(prompt.contains(
        "<|im_start|>user\n<tool_response>\nr1\n</tool_response>\n<tool_response>\nr2\n</tool_response><|im_end|>"
    ));
    assert!(prompt.ends_with("<|im_start|>assistant\n"));
}

#[test]
fn python_json_formatting() {
    let v = OrderedJson::parse(
        r#"{"b":[1,2.5,1e+16,1e-7,-0.0],"a":{"é":"x\"\n\u0001"},"e":{},"l":[]}"#,
    )
    .expect("json");
    assert_eq!(
        v.to_python_json(None),
        r#"{"b": [1, 2.5, 1e+16, 1e-07, -0.0], "a": {"é": "x\"\n\u0001"}, "e": {}, "l": []}"#
    );
    assert_eq!(
        v.to_compact_json(),
        r#"{"b":[1,2.5,1e+16,1e-7,-0.0],"a":{"é":"x\"\n\u0001"},"e":{},"l":[]}"#
    );
    assert_eq!(
        OrderedJson::parse(r#"{"a":[1,{"b":null}],"c":[]}"#)
            .expect("json")
            .to_python_json(Some(2)),
        "{\n  \"a\": [\n    1,\n    {\n      \"b\": null\n    }\n  ],\n  \"c\": []\n}"
    );
}

#[test]
fn parses_tools_choices_and_rejects_bad_definitions() {
    let ok = OrderedJson::parse(
        r#"[{"name":"bare_fn"},{"type":"function","function":{"name":"x-1","description":"d"}}]"#,
    )
    .expect("json");
    let tools = parse_tools(&ok).expect("tools");
    assert_eq!(tools[0].name, "bare_fn");
    assert_eq!(tools[1].description.as_deref(), Some("d"));
    for bad in [
        r#"{"name":"f"}"#,
        r#"[{"type":"retrieval"}]"#,
        r#"[{"name":"has space"}]"#,
        r#"[{"name":"f"},{"name":"f"}]"#,
        r#"[{"name":"f","parameters":"x"}]"#,
    ] {
        assert!(
            parse_tools(&OrderedJson::parse(bad).expect("json")).is_err(),
            "{bad}"
        );
    }
    let choice = |s: &str| ToolChoice::from_json(&OrderedJson::parse(s).expect("json"));
    assert_eq!(choice(r#""auto""#), Ok(ToolChoice::Auto));
    assert_eq!(choice(r#""none""#), Ok(ToolChoice::None));
    assert_eq!(choice(r#""required""#), Ok(ToolChoice::Required));
    assert_eq!(choice(r#"{"name":"f"}"#), Ok(ToolChoice::Named("f".into())));
    assert_eq!(
        choice(r#"{"type":"function","function":{"name":"g"}}"#),
        Ok(ToolChoice::Named("g".into()))
    );
    assert!(choice(r#""sometimes""#).is_err());
}

fn weather_tools() -> Vec<Tool> {
    parse_tools(
        &OrderedJson::parse(
            r#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"location":{"type":"string","minLength":1},"unit":{"enum":["celsius","fahrenheit"]}},"required":["location"]}}},
            {"type":"function","function":{"name":"get_time","parameters":{"type":"object","properties":{"zone":{"type":"string"}},"required":["zone"]}}},
            {"type":"function","function":{"name":"calculator","parameters":{"type":"object","properties":{"expression":{"type":"string"},"precision":{"type":"integer"}},"required":["expression"]}}}]"#,
        )
        .expect("json"),
    )
    .expect("tools")
}

fn user(text: &str) -> Vec<ToolMessage> {
    vec![ToolMessage::text(ToolRole::User, text)]
}

#[test]
fn prepare_validates_before_inference() {
    let tools = weather_tools();
    let opts = RenderOptions::default();
    let p = prepare(
        ChatTemplate::Qwen3,
        &user("hi"),
        &tools,
        &ToolChoice::Auto,
        true,
        &opts,
    )
    .expect("prepare");
    assert!(p.grammar.is_some());
    assert!(p.prompt.contains("# Tools"));
    let none = prepare(
        ChatTemplate::Qwen3,
        &user("hi"),
        &tools,
        &ToolChoice::None,
        true,
        &opts,
    )
    .expect("prepare");
    assert!(none.grammar.is_none());
    assert!(!none.prompt.contains("# Tools"));
    assert!(matches!(
        prepare(
            ChatTemplate::Qwen3,
            &user("hi"),
            &tools,
            &ToolChoice::Named("nope".into()),
            true,
            &opts
        ),
        Err(ToolError::InvalidChoice(_))
    ));
    assert!(matches!(
        prepare(
            ChatTemplate::Qwen3,
            &user("hi"),
            &[],
            &ToolChoice::Required,
            true,
            &opts
        ),
        Err(ToolError::InvalidChoice(_))
    ));
    for bad in [
        r#"{"type":"object","properties":{"q":{"type":"string","pattern":"^a"}}}"#,
        r#"{"type":"object","properties":{"q":{"anyOf":[{"type":"string"}]}}}"#,
        r#"{"type":"string"}"#,
        r#"{"type":"object","properties":{"n":{"type":"integer","minimum":0}}}"#,
    ] {
        let tool = parse_tools(
            &OrderedJson::parse(&format!(r#"[{{"name":"f","parameters":{bad}}}]"#)).expect("json"),
        )
        .expect("tool");
        let err = prepare(
            ChatTemplate::Qwen3,
            &user("hi"),
            &tool,
            &ToolChoice::Auto,
            true,
            &opts,
        )
        .expect_err(bad);
        assert!(
            matches!(&err, ToolError::Schema { tool, .. } if tool == "f"),
            "{bad}: {err}"
        );
    }
}

#[test]
fn parses_replies() {
    let r = parse_reply(
        ToolCallStyle::Hermes,
        "Sure.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris\", \"unit\": \"celsius\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"zone\": \"CET\"}}\n</tool_call>",
    );
    assert_eq!(r.content, "Sure.");
    assert_eq!(r.tool_calls.len(), 2);
    assert_eq!(r.tool_calls[0].name, "get_weather");
    assert_eq!(
        r.tool_calls[0].arguments_json(),
        r#"{"location":"Paris","unit":"celsius"}"#
    );
    assert_ne!(r.tool_calls[0].id, r.tool_calls[1].id);
    // A call cut off by the token budget is not reported.
    let cut = parse_reply(
        ToolCallStyle::Hermes,
        "<tool_call>\n{\"name\": \"get_time\", \"argu",
    );
    assert!(cut.tool_calls.is_empty());
    // Marker text inside a string argument does not end the call.
    let tricky = parse_reply(
        ToolCallStyle::Hermes,
        "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"zone\": \"a</tool_call>b\"}}\n</tool_call>",
    );
    assert_eq!(
        tricky.tool_calls[0].arguments_json(),
        r#"{"zone":"a</tool_call>b"}"#
    );
    assert_eq!(
        parse_reply(ToolCallStyle::Hermes, " Hello ").content,
        "Hello"
    );
    let l = parse_reply(
        ToolCallStyle::LlamaJson,
        "{\"name\": \"get_time\", \"parameters\": {\"zone\": \"UTC\"}}",
    );
    assert_eq!(l.content, "");
    assert_eq!(l.tool_calls[0].arguments_json(), r#"{"zone":"UTC"}"#);
    assert_eq!(
        parse_reply(ToolCallStyle::LlamaJson, "Hi there").content,
        "Hi there"
    );
}

// ---------------------------------------------------------------------------
// Constraint state machine
// ---------------------------------------------------------------------------

const EOS: u32 = 0;
const TOOL_CALL: u32 = 256;
const TOOL_CALL_END: u32 = 257;

/// Byte tokens 1..=255, two special marker ids (no bytes in the vocabulary),
/// then a few multi-byte tokens. Id 0 is EOS.
fn vocab(extra: &[&str]) -> (Arc<TokenBytes>, Vec<Vec<u8>>) {
    let mut tokens: Vec<Option<Vec<u8>>> = vec![None];
    for b in 1..=255u8 {
        tokens.push(Some(vec![b]));
    }
    tokens.push(None);
    tokens.push(None);
    for e in extra {
        tokens.push(Some(e.as_bytes().to_vec()));
    }
    let mut bytes: Vec<Vec<u8>> = tokens
        .iter()
        .map(|t| t.clone().unwrap_or_default())
        .collect();
    bytes[TOOL_CALL as usize] = b"<tool_call>".to_vec();
    bytes[TOOL_CALL_END as usize] = b"</tool_call>".to_vec();
    (Arc::new(TokenBytes::new(tokens)), bytes)
}

fn markers() -> Vec<(u32, Vec<u8>)> {
    marker_tokens(ToolCallStyle::Hermes, |m| match m {
        "<tool_call>" => Some(TOOL_CALL),
        "</tool_call>" => Some(TOOL_CALL_END),
        _ => None,
    })
}

fn constraint(template: ChatTemplate, choice: ToolChoice, parallel: bool) -> JsonConstraint {
    let p = prepare(
        template,
        &user("x"),
        &weather_tools(),
        &choice,
        parallel,
        &RenderOptions::default(),
    )
    .expect("prepare");
    let (vocab, _) = vocab(&["{\"", "\"}", "Paris", "<tool", "_call>", " the"]);
    JsonConstraint::for_tools(
        Arc::new(p.grammar.expect("grammar")),
        vocab,
        markers(),
        vec![EOS],
    )
    .expect("constraint")
}

/// Feed text byte by byte (marker text as marker tokens).
fn feed(c: &mut JsonConstraint, text: &str) -> Result<(), String> {
    let mut rest = text;
    while !rest.is_empty() {
        if let Some(r) = rest.strip_prefix("<tool_call>") {
            c.advance(TOOL_CALL)
                .map_err(|e| format!("{e} at {rest:?}"))?;
            rest = r;
        } else if let Some(r) = rest.strip_prefix("</tool_call>") {
            c.advance(TOOL_CALL_END)
                .map_err(|e| format!("{e} at {rest:?}"))?;
            rest = r;
        } else {
            let b = rest.as_bytes()[0];
            c.advance(u32::from(b))
                .map_err(|e| format!("{e} at {rest:?}"))?;
            rest = &rest[1..];
        }
    }
    Ok(())
}

const PARIS: &str =
    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris\"}}\n</tool_call>";

#[test]
fn auto_switches_from_text_to_a_constrained_call() {
    let mut c = constraint(ChatTemplate::Qwen3, ToolChoice::Auto, true);
    assert!(c.is_complete(), "auto may answer without a call");
    feed(&mut c, "Let me check. <b>").expect("free text");
    assert!(!c.in_tool_call());
    assert!(c.allows(EOS));
    assert!(c.allows(TOOL_CALL));
    // The opener may also be spelled byte by byte.
    feed(&mut c, "<tool_cal").expect("partial opener");
    assert!(!c.in_tool_call());
    feed(&mut c, "l>").expect("opener");
    assert!(c.in_tool_call());
    assert!(!c.allows(EOS));
    // Only the canonical call head is allowed.
    assert!(!c.allows(u32::from(b' ')));
    feed(&mut c, "\n{\"name\": \"get_").expect("head");
    assert!(c.allows(u32::from(b'w')) && c.allows(u32::from(b't')));
    assert!(!c.allows(u32::from(b'x')));
    feed(&mut c, "weather\", \"arguments\": {").expect("args start");
    // Arguments follow the get_weather schema.
    assert!(!c.allows(u32::from(b'1')));
    assert!(feed(&mut c.clone(), "\"zone\"").is_err());
    feed(&mut c, "\"unit\": \"celsius\"").expect("unit");
    assert!(!c.allows(u32::from(b'}')), "location is required");
    feed(&mut c, ", \"location\": \"Paris\"}").expect("location");
    assert!(!c.allows(EOS));
    feed(&mut c, "}\n</tool_call>").expect("tail");
    assert!(c.allows(EOS));
    assert!(!c.allows(u32::from(b'x')), "no text after calls");
    feed(
        &mut c,
        "\n<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"zone\": \"UTC\"}}\n</tool_call>",
    )
    .expect("second call");
    c.advance(EOS).expect("eos");
    let text = String::from_utf8(c.output().to_vec()).expect("utf8");
    let reply = parse_reply(ToolCallStyle::Hermes, &text);
    assert_eq!(reply.content, "Let me check. <b>");
    assert_eq!(reply.tool_calls.len(), 2);
    assert_eq!(reply.tool_calls[1].arguments_json(), r#"{"zone":"UTC"}"#);
}

#[test]
fn required_and_named_constrain_the_whole_reply() {
    let mut c = constraint(ChatTemplate::Qwen3, ToolChoice::Required, false);
    assert!(!c.is_complete());
    assert!(!c.allows(EOS));
    assert!(!c.allows(u32::from(b'H')), "no free text");
    assert!(c.allows(TOOL_CALL));
    feed(&mut c, PARIS).expect("call");
    assert!(c.must_end(), "parallel calls disabled");
    assert!(c.allows(EOS));

    let mut n = constraint(
        ChatTemplate::Qwen3,
        ToolChoice::Named("get_time".into()),
        true,
    );
    assert!(feed(&mut n.clone(), PARIS).is_err(), "other tool");
    feed(
        &mut n,
        "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"zone\": \"PST\"}}\n</tool_call>",
    )
    .expect("named call");
    // After a call, a parallel call of the named tool may follow.
    assert!(n.allows(EOS));
}

#[test]
fn llama_auto_detects_a_leading_json_call() {
    let mut text = constraint(ChatTemplate::Llama3, ToolChoice::Auto, true);
    feed(&mut text, "  The answer is {not a call}").expect("plain answer");
    assert!(text.allows(EOS));

    let mut call = constraint(ChatTemplate::Llama3, ToolChoice::Auto, true);
    feed(&mut call, "\n{").expect("start");
    assert!(call.in_tool_call());
    assert!(!call.allows(u32::from(b'x')));
    feed(
        &mut call,
        "\"name\": \"calculator\", \"parameters\": {\"expression\": \"2*3\", \"precision\": 0}}",
    )
    .expect("call");
    assert!(call.must_end(), "Llama calls are single");
    let reply = parse_reply(
        ToolCallStyle::LlamaJson,
        std::str::from_utf8(call.output()).expect("utf8"),
    );
    assert_eq!(reply.tool_calls[0].name, "calculator");

    let mut req = constraint(ChatTemplate::Llama3, ToolChoice::Required, true);
    assert!(
        feed(&mut req.clone(), " {").is_err(),
        "required starts with the call"
    );
    feed(
        &mut req,
        "{\"name\": \"get_time\", \"parameters\": {\"zone\": \"UTC\"}}",
    )
    .expect("call");
    assert!(req.allows(EOS));
}

#[test]
fn mask_equals_per_token_checks() {
    let (_, bytes) = vocab(&["{\"", "\"}", "Paris", "<tool", "_call>", " the"]);
    for (choice, prefix) in [
        (ToolChoice::Auto, ""),
        (ToolChoice::Auto, "Hi <tool"),
        (ToolChoice::Auto, "<tool_call>\n{\"name\": \"get_"),
        (ToolChoice::Required, ""),
        (
            ToolChoice::Required,
            "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Pa",
        ),
        (ToolChoice::Required, PARIS),
    ] {
        let mut c = constraint(ChatTemplate::Qwen3, choice.clone(), true);
        feed(&mut c, prefix).expect("prefix");
        let mask = c.mask(bytes.len());
        for id in 0..bytes.len() as u32 {
            assert_eq!(
                mask[id as usize],
                c.allows(id),
                "{choice:?} {prefix:?} id {id}"
            );
        }
    }
}

/// Random walks over allowed tokens always yield parseable replies whose
/// arguments satisfy the chosen tool's schema.
#[test]
fn random_generation_yields_schema_valid_calls() {
    let tools = weather_tools();
    let schemas: Vec<JsonSchema> = tools
        .iter()
        .map(|t| JsonSchema::from_value(&t.parameters.to_value()).expect("schema"))
        .collect();
    let (_, bytes) = vocab(&["{\"", "\"}", "Paris", "<tool", "_call>", " the"]);
    let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut calls_seen = 0;
    for round in 0..150 {
        let (template, choice) = match round % 4 {
            0 => (ChatTemplate::Qwen3, ToolChoice::Auto),
            1 => (ChatTemplate::Qwen3, ToolChoice::Required),
            2 => (ChatTemplate::Llama3, ToolChoice::Required),
            _ => (ChatTemplate::Qwen3, ToolChoice::Named("calculator".into())),
        };
        let style = style_for(template);
        let mut c = constraint(template, choice.clone(), true);
        let mut finished = false;
        for _ in 0..400 {
            let mask = c.mask(bytes.len());
            let allowed: Vec<u32> = (0..bytes.len() as u32)
                .filter(|&i| mask[i as usize])
                .collect();
            assert!(!allowed.is_empty(), "dead end in round {round}");
            // Prefer ending once allowed after some output, to keep walks short.
            let id = if c.allows(EOS) && (next() % 4 == 0 || c.must_end()) {
                EOS
            } else {
                let non_eos: Vec<u32> = allowed.iter().copied().filter(|&i| i != EOS).collect();
                if non_eos.is_empty() {
                    EOS
                } else {
                    // Bias toward markers and quotes so calls complete.
                    non_eos[(next() % non_eos.len() as u64) as usize]
                }
            };
            c.advance(id).expect("allowed token advances");
            if id == EOS {
                finished = true;
                break;
            }
        }
        if !finished {
            continue;
        }
        let text = String::from_utf8_lossy(c.output()).into_owned();
        let reply = parse_reply(style, &text);
        if choice != ToolChoice::Auto {
            assert!(!reply.tool_calls.is_empty(), "round {round}: {text:?}");
        }
        for call in &reply.tool_calls {
            let index = tools
                .iter()
                .position(|t| t.name == call.name)
                .expect("known tool");
            if let ToolChoice::Named(name) = &choice {
                assert_eq!(&call.name, name);
            }
            let mut probe = JsonConstraint::new(
                Arc::new(schemas[index].clone()),
                Arc::new(TokenBytes::new(
                    (0..=255u8).map(|b| Some(vec![b])).collect(),
                )),
                vec![1_000],
            )
            .expect("probe");
            for b in call.arguments.to_compact_json().bytes() {
                probe
                    .advance(u32::from(b))
                    .expect("arguments match the schema");
            }
            assert!(probe.is_complete());
            calls_seen += 1;
        }
    }
    assert!(calls_seen > 20, "only {calls_seen} calls completed");
}
