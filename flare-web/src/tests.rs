use super::*;

#[path = "../../flare-core/tests/common/mod.rs"]
mod common;

fn engine() -> FlareEngine {
    FlareEngine {
        gpu_features: None,
        model: common::make_model(),
        chat_template: ChatTemplate::from_architecture("llama"),
        gguf_vocab: None,
        eos_token_id: None,
        bos_token_id: None,
        add_bos_token: false,
        raw_chat_template: None,
        architecture: "llama".into(),
        model_name: String::new(),
        kv_pos: 0,
        stream_params: SamplingParams {
            temperature: 0.0,
            ..Default::default()
        },
        stream_rng_state: 0x12345678,
        stream_last_token: 0,
        stream_pending_logits: None,
        stream_recent_tokens: Vec::new(),
        repeat_last_n: 64,
        stream_pos: 0,
        stream_remaining: 0,
        stream_done: true,
        stream_stop_reason: String::new(),
        last_prefill_ms: 0.0,
        last_decode_ms: 0.0,
        last_tokens_generated: 0,
        stream_decode_start_ms: 0.0,
        stop_sequences: Vec::new(),
        stream_text_accum: String::new(),
        stream_prefill: None,
        rng_seed: 0x12345678,
        metadata_json: "{}".into(),
        last_logits: Vec::new(),
        top_logprobs_n: 0,
        top_logprobs_data: Vec::new(),
        utf8_byte_buf: Vec::new(),
        json_constraint: None,
        json_error: None,
        read_error: None,
        json_vocab: None,
    }
}

#[test]
fn chunked_prefill_matches_batch_generation() {
    for prompt in [
        vec![],
        vec![2],
        vec![4, 2],
        vec![1, 4, 2, 3],
        vec![4, 2, 4, 2, 1, 3, 2],
    ] {
        for temperature in [0.0, 0.8] {
            for bos in [false, true] {
                let mut batch = engine();
                batch.add_bos_token = bos;
                batch.bos_token_id = Some(1);
                let expected = batch
                    .generate_with_params(&prompt, 4, temperature, 0.9, 0, 1.2, 0.0)
                    .unwrap();
                for chunk in [1, 2, 3, 64] {
                    let mut stream = engine();
                    stream.add_bos_token = bos;
                    stream.bos_token_id = Some(1);
                    stream.begin_stream_chunked(&prompt, 4, temperature, 0.9, 0, 1.2, 0.0);
                    let mut steps = 0;
                    while !stream.prefill_step(chunk).unwrap() {
                        steps += 1;
                        assert!(stream.stream_done, "not decodable mid-prefill");
                        assert!(stream.prefill_remaining() > 0);
                    }
                    let effective = stream.with_bos(&prompt).len() as u32;
                    // With room for whole groups of four, leftover tokens get their own step.
                    let expected_steps = if chunk < 4 {
                        effective.div_ceil(chunk)
                    } else {
                        (effective / 4).min(1) + (effective % 4).min(1)
                    };
                    assert_eq!(steps, expected_steps.saturating_sub(1));
                    assert_eq!(stream.prefill_remaining(), 0);
                    let mut actual = Vec::new();
                    while let Some(token) = pollster::block_on(stream.next_token_async()).unwrap() {
                        actual.push(token);
                    }
                    assert_eq!(
                        actual, expected,
                        "prompt={prompt:?}, temp={temperature}, bos={bos}, chunk={chunk}"
                    );
                }
            }
        }
    }
}

#[test]
fn reset_abandons_a_chunked_prefill() {
    let mut stream = engine();
    stream.begin_stream_chunked(&[1, 4, 2, 3], 4, 0.0, 1.0, 0, 1.0, 0.0);
    assert!(!stream.prefill_step(1).unwrap());
    stream.reset();
    assert_eq!(stream.prefill_remaining(), 0);
    assert!(stream.prefill_step(1).unwrap());
    assert_eq!(pollster::block_on(stream.next_token_async()).unwrap(), None);
    assert_eq!(stream.model.kv_cache().position(), 0);
}

#[test]
fn streaming_batch_and_async_agree() {
    for prompt in [vec![], vec![2], vec![4, 2], vec![1, 4, 2], vec![4, 2, 4, 2]] {
        for temperature in [0.0, 0.8] {
            for penalty in [1.0, 1.2] {
                for bos in [false, true] {
                    for budget in [0, 1, 4] {
                        let mut batch = engine();
                        batch.add_bos_token = bos;
                        batch.bos_token_id = Some(1);
                        let expected = batch
                            .generate_with_params(
                                &prompt,
                                budget,
                                temperature,
                                0.9,
                                0,
                                penalty,
                                0.0,
                            )
                            .unwrap();
                        let effective_len = batch.with_bos(&prompt).len();
                        let expected_pos = if effective_len == 0 {
                            budget as usize
                        } else {
                            effective_len + (budget as usize).saturating_sub(1)
                        };
                        assert_eq!(batch.kv_pos, expected_pos);
                        for asynchronous in [false, true] {
                            let mut stream = engine();
                            stream.add_bos_token = bos;
                            stream.bos_token_id = Some(1);
                            if asynchronous {
                                pollster::block_on(stream.begin_stream_with_params_async(
                                    prompt.clone(),
                                    budget,
                                    temperature,
                                    0.9,
                                    0,
                                    penalty,
                                    0.0,
                                ));
                            } else {
                                stream.begin_stream_with_params(
                                    &prompt,
                                    budget,
                                    temperature,
                                    0.9,
                                    0,
                                    penalty,
                                    0.0,
                                );
                            }
                            let mut actual = Vec::new();
                            loop {
                                let next = if asynchronous {
                                    pollster::block_on(stream.next_token_async()).unwrap()
                                } else {
                                    stream.next_token()
                                };
                                let Some(token) = next else { break };
                                actual.push(token);
                            }
                            assert_eq!(actual, expected, "prompt={prompt:?}, temp={temperature}, bos={bos}, async={asynchronous}");
                            assert_eq!(stream.kv_pos, expected_pos);
                            assert_eq!(stream.model.kv_cache().position(), expected_pos);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn first_logits_eos_reset_and_compatibility_alias() {
    let prompt = [4, 2];
    let raw = common::make_model()
        .forward_prefill(&prompt)
        .data()
        .to_vec();
    let mut stream = engine();
    for healed in [false, true] {
        stream.reset();
        if healed {
            stream.begin_stream_healed(&prompt, 2);
        } else {
            stream.begin_stream(&prompt, 2);
        }
        let first = stream.next_token().unwrap();
        assert_eq!(stream.last_logits, raw);
        assert_eq!(stream.kv_pos, 2);
        stream.reset();
        assert_eq!(stream.next_token(), None);
        stream.eos_token_id = Some(first);
        stream.begin_stream(&prompt, 2);
        assert_eq!(stream.next_token(), None);
        assert_eq!(stream.stream_stop_reason(), "eos");
        assert_eq!(stream.kv_pos, 2);
        stream.eos_token_id = None;
    }
    // Beginning another prompt without reset appends at the actual cache position.
    stream.begin_stream(&[1], 1);
    stream.next_token();
    assert_eq!(stream.kv_pos, 3);
    assert_eq!(stream.model.kv_cache().position(), 3);
}

#[test]
fn streaming_utf8_flush_and_reset() {
    let mut e = engine();
    e.gguf_vocab = Some(GgufVocab {
        nanbeige: None,
        gemma4: None,
        id_to_token: vec![
            "<0xE2>".into(),
            "<0x82>".into(),
            "<0xAC>".into(),
            "!".into(),
        ],
        token_to_id: Default::default(),
        scores: vec![],
        token_types: vec![],
        bos_id: None,
        eos_id: None,
        vocab_size: 4,
    });
    assert_eq!(e.decode_token_chunk(0), "");
    assert_eq!(e.decode_token_chunk(1), "");
    assert_eq!(e.decode_token_chunk(2), "€");
    assert_eq!(e.flush_decode(), "");
    assert_eq!(e.decode_token_chunk(0), "");
    assert_eq!(e.flush_decode(), "�");
    assert_eq!(e.flush_decode(), "");
    e.decode_token_chunk(0);
    e.reset();
    assert_eq!(e.decode_token_chunk(3), "!");
}

#[test]
fn chat_history_uses_the_detected_template() {
    let mut e = engine();
    e.chat_template = ChatTemplate::ChatML;
    let prompt = e.apply_chat_messages(r#"[{"role":"system","content":"Brief"},{"role":"user","content":"Hi"},{"role":"assistant","content":"Hello"},{"role":"user","content":"Again"}]"#).expect("valid history");
    assert_eq!(prompt, "<|im_start|>system\nBrief<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello<|im_end|>\n<|im_start|>user\nAgain<|im_end|>\n<|im_start|>assistant\n");
}

fn qwen3_fixture_model() -> Model {
    let mut reader = std::io::Cursor::new(include_bytes!(
        "../../flare-loader/tests/fixtures/qwen3/gqa.gguf"
    ));
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let (weights, raw) =
        flare_loader::weights::load_model_weights_with_raw_opt(&gguf, &mut reader, true).unwrap();
    let mut model = Model::new(gguf.to_model_config().unwrap(), weights);
    model.set_raw_weights(raw.unwrap());
    model
}

#[test]
fn qwen3_stream_consumes_both_eos_tokens_sync_and_async() {
    for eos in [151643, 151645] {
        for asynchronous in [false, true] {
            let mut stream = engine();
            stream.model = qwen3_fixture_model();
            stream.eos_token_id = Some(151645);
            let mut logits = vec![-10.0; 151646];
            logits[eos] = 10.0;
            stream.stream_pending_logits = Some(logits);
            stream.stream_remaining = 2;
            stream.stream_done = false;
            let token = if asynchronous {
                pollster::block_on(stream.next_token_async()).unwrap()
            } else {
                stream.next_token()
            };
            assert_eq!(token, None);
            assert_eq!(stream.stream_stop_reason(), "eos");
            assert!(stream.stream_done);
        }
    }
}

#[test]
fn qwen3_async_prefill_and_decode_match_independent_fixture() {
    let mut model = qwen3_fixture_model();
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../flare-loader/tests/fixtures/qwen3/reference.json"
    ))
    .unwrap();
    let mut logits = pollster::block_on(model.forward_prefill_async(&[2, 4, 7]));
    for (step, expected) in reference["steps"].as_array().unwrap().iter().enumerate() {
        let token = expected["token"].as_u64().unwrap() as u32;
        let actual = logits
            .data()
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        assert_eq!(actual, token);
        for (actual, value) in logits
            .data()
            .iter()
            .zip(expected["logits"].as_array().unwrap())
        {
            let value = value.as_f64().unwrap() as f32;
            assert!((actual - value).abs() <= 0.04 + 0.002 * value.abs());
        }
        logits = pollster::block_on(model.try_forward_async(token, 3 + step)).unwrap();
    }
}

fn granite_fixture_model() -> Model {
    let mut reader = std::io::Cursor::new(include_bytes!(
        "../../flare-loader/tests/fixtures/granite/gqa.gguf"
    ));
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let mut config = gguf.to_model_config().unwrap();
    limit_browser_context(&mut config);
    assert!(config.max_seq_len <= 512);
    let (weights, raw) =
        flare_loader::weights::load_model_weights_with_raw_opt(&gguf, &mut reader, false).unwrap();
    let mut model = Model::new(config, weights);
    model.set_raw_weights(raw.unwrap());
    model
}

#[test]
fn granite_async_prefill_and_decode_match_independent_fixture() {
    let mut model = granite_fixture_model();
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../flare-loader/tests/fixtures/granite/reference.json"
    ))
    .unwrap();
    let mut logits = pollster::block_on(model.forward_prefill_async(&[2, 4, 7]));
    for (step, expected) in reference["steps"].as_array().unwrap().iter().enumerate() {
        let token = expected["token"].as_u64().unwrap() as u32;
        let actual = logits
            .data()
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        assert_eq!(actual, token, "step {step}");
        for (actual, value) in logits
            .data()
            .iter()
            .zip(expected["logits"].as_array().unwrap())
        {
            let value = value.as_f64().unwrap() as f32;
            assert!((actual - value).abs() <= 0.04 + 0.002 * value.abs());
        }
        logits = pollster::block_on(model.try_forward_async(token, 3 + step)).unwrap();
    }
}

#[test]
fn lfm3_async_generation_matches_independent_fixture() {
    let bytes = include_bytes!("../../flare-loader/tests/fixtures/lfm3/q8_0.gguf");
    let mut reader = std::io::Cursor::new(bytes);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let mut config = gguf.to_model_config().unwrap();
    limit_browser_context(&mut config);
    let (weights, _) =
        flare_loader::weights::load_model_weights_with_raw_opt(&gguf, &mut reader, true).unwrap();
    let mut model = Model::new(config, weights);
    assert!(browser_gpu_refusal(&model).is_none());
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../flare-loader/tests/fixtures/lfm3/reference.json"
    ))
    .unwrap();
    for case in reference["cases"].as_array().unwrap() {
        if case["model"] != "q8_0.gguf" {
            continue;
        }
        let prompt: Vec<u32> = serde_json::from_value(case["prompt"].clone()).unwrap();
        let mut logits = pollster::block_on(model.forward_prefill_async(&prompt));
        for (step, expected) in case["steps"].as_array().unwrap().iter().enumerate() {
            let token = expected["token"].as_u64().unwrap() as u32;
            let best = logits.data().iter().enumerate();
            let best = best.max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            assert_eq!(best, token, "step {step}");
            for (actual, value) in logits
                .data()
                .iter()
                .zip(expected["logits"].as_array().unwrap())
            {
                assert!((actual - value.as_f64().unwrap() as f32).abs() <= 0.3);
            }
            logits =
                pollster::block_on(model.try_forward_async(token, prompt.len() + step)).unwrap();
        }
    }
}

#[test]
fn granite_engine_uses_its_template_and_eos() {
    let mut e = engine();
    e.chat_template = ChatTemplate::from_gguf_template("<|im_start|>", "granite");
    e.architecture = "granite".into();
    assert_eq!(e.chat_template_name(), "Granite (non-thinking)");
    let prompt = e
        .apply_chat_messages(r#"[{"role":"user","content":"Hi"}]"#)
        .expect("valid history");
    assert_eq!(
        prompt,
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>"
    );
}

fn qwen35_fixture_model() -> Model {
    let mut reader = std::io::Cursor::new(include_bytes!(
        "../../flare-loader/tests/fixtures/qwen35/hybrid.gguf"
    ));
    let mut gguf = GgufFile::parse_header(&mut reader).unwrap();
    gguf.metadata.insert(
        "qwen35.context_length".into(),
        flare_loader::gguf::MetadataValue::Uint32(262_144),
    );
    let mut config = gguf.to_model_config().unwrap();
    limit_browser_context(&mut config);
    assert_eq!(config.max_seq_len, 512);
    let (weights, _) =
        flare_loader::weights::load_model_weights_with_raw_opt(&gguf, &mut reader, true).unwrap();
    Model::new(config, weights)
}

#[test]
fn qwen35_async_prefill_and_decode_match_independent_fixture() {
    let mut model = qwen35_fixture_model();
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../flare-loader/tests/fixtures/qwen35/reference.json"
    ))
    .unwrap();
    let prompt: Vec<u32> = serde_json::from_value(reference["promptIds"].clone()).unwrap();
    let mut logits = pollster::block_on(model.forward_prefill_async(&prompt));
    for expected in reference["q8_0"]["steps"].as_array().unwrap() {
        for (actual, value) in logits
            .data()
            .iter()
            .zip(expected["logits"].as_array().unwrap())
        {
            let value = value.as_f64().unwrap() as f32;
            assert!((actual - value).abs() <= 0.15 + 0.002 * value.abs());
        }
        let token = expected["token"].as_u64().unwrap() as u32;
        let position = model.kv_cache().position();
        logits = pollster::block_on(model.try_forward_async(token, position)).unwrap();
    }
}

#[test]
fn qwen35_engine_refuses_webgpu_and_uses_its_template_and_eos() {
    let mut e = engine();
    e.model = qwen35_fixture_model();
    assert!(browser_gpu_refusal(&e.model).is_some());
    e.chat_template = ChatTemplate::from_gguf_template("<|im_start|>", "qwen35");
    e.architecture = "qwen35".into();
    e.eos_token_id = Some(248046);
    assert_eq!(e.chat_template_name(), "Qwen3.5 (non-thinking)");
    assert_eq!(e.json_eos_tokens(), [248046, 248044]);
    let prompt = e
        .apply_chat_messages(r#"[{"role":"user","content":"Hi"}]"#)
        .expect("valid history");
    assert_eq!(
        prompt,
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    );
}

fn qwen2_fixture_model() -> Model {
    let mut reader = std::io::Cursor::new(include_bytes!(
        "../../flare-loader/tests/fixtures/qwen2/gqa.gguf"
    ));
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let (weights, raw) =
        flare_loader::weights::load_model_weights_with_raw_opt(&gguf, &mut reader, false).unwrap();
    let mut model = Model::new(gguf.to_model_config().unwrap(), weights);
    model.set_raw_weights(raw.unwrap());
    model
}

#[test]
fn qwen2_async_prefill_and_decode_match_independent_fixture() {
    let mut model = qwen2_fixture_model();
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../flare-loader/tests/fixtures/qwen2/reference.json"
    ))
    .unwrap();
    let mut logits = pollster::block_on(model.forward_prefill_async(&[2, 4, 7]));
    for (step, expected) in reference["steps"].as_array().unwrap().iter().enumerate() {
        let token = expected["token"].as_u64().unwrap() as u32;
        let actual = logits
            .data()
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .unwrap()
            .0 as u32;
        assert_eq!(actual, token, "step {step}");
        for (actual, value) in logits
            .data()
            .iter()
            .zip(expected["logits"].as_array().unwrap())
        {
            let value = value.as_f64().unwrap() as f32;
            assert!((actual - value).abs() <= 0.04 + 0.002 * value.abs());
        }
        logits = pollster::block_on(model.try_forward_async(token, 3 + step)).unwrap();
    }
}

#[test]
fn qwen2_engine_refuses_webgpu_and_uses_the_qwen25_template() {
    let model = qwen2_fixture_model();
    assert!(browser_gpu_refusal(&model).is_some());
    let mut e = engine();
    e.chat_template = ChatTemplate::from_gguf_template(
        "{{ '<|im_start|>system\\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>' }}",
        "qwen2",
    );
    e.architecture = "qwen2".into();
    assert_eq!(e.chat_template_name(), "Qwen2.5");
    let prompt = e
        .apply_chat_messages(r#"[{"role":"user","content":"Hi"}]"#)
        .expect("valid history");
    assert_eq!(
        prompt,
        "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"
    );
}

#[test]
fn cpu_prompt_chunks_do_not_depend_on_the_requested_size() {
    // Splits a prompt as `prefill_step` does and returns the chunk lengths.
    let split = |tokens: usize, max: usize, on_cpu: bool| {
        let (mut left, mut chunks) = (tokens, Vec::new());
        while left > 0 {
            chunks.push(prefill_chunk_len(left, max, on_cpu));
            left -= chunks[chunks.len() - 1];
        }
        chunks
    };
    for tokens in 1..70 {
        for max in 4..80 {
            let mut chunks = split(tokens, max, true);
            assert!(chunks.iter().all(|&n| n <= max));
            assert_eq!(chunks.iter().sum::<usize>(), tokens);
            // Whole groups, then at most one chunk with the leftover tokens.
            if tokens % CPU_PREFILL_GROUP != 0 {
                assert_eq!(chunks.pop(), Some(tokens % CPU_PREFILL_GROUP));
            }
            assert!(chunks.iter().all(|n| n % CPU_PREFILL_GROUP == 0));
        }
    }
    assert_eq!(split(5, 2, true), [2, 2, 1]);
    assert_eq!(split(3, 0, true), [1, 1, 1]);
    assert_eq!(split(113, 64, false), [64, 49]);
}

/// Tokens 0-7, then the byte tokens.
fn gemma4_engine() -> FlareEngine {
    let mut tokens: Vec<String> = [
        "<pad>",
        "<eos>",
        "<bos>",
        "\u{2581}",
        "a",
        "\u{2581}a",
        "<turn|>",
        "<|turn>",
    ]
    .map(String::from)
    .to_vec();
    tokens.extend((0..=255u8).map(|b| format!("<0x{b:02X}>")));
    let strings = |values: &[String]| {
        MetadataValue::Array(values.iter().cloned().map(MetadataValue::String).collect())
    };
    let kinds = (0..tokens.len()).map(|id| match id {
        0..=2 | 6 | 7 => 3,
        3..=5 => 1,
        _ => 6,
    });
    let gguf = GgufFile {
        version: 3,
        metadata: HashMap::from([
            (
                "tokenizer.ggml.model".into(),
                MetadataValue::String("gemma4".into()),
            ),
            ("tokenizer.ggml.tokens".into(), strings(&tokens)),
            (
                "tokenizer.ggml.merges".into(),
                strings(&["\u{2581} a".to_string()]),
            ),
            (
                "tokenizer.ggml.token_type".into(),
                MetadataValue::Array(kinds.map(MetadataValue::Uint32).collect()),
            ),
        ]),
        tensors: Vec::new(),
        tensor_data_offset: 0,
    };
    let mut engine = engine();
    engine.gguf_vocab = Some(GgufVocab::from_gguf(&gguf).unwrap());
    engine
}

#[test]
fn gemma4_vocabulary_encodes_and_streams_text() {
    let mut e = gemma4_engine();
    // Markers are single tokens, and no space is added in front.
    assert_eq!(e.encode_text("<|turn>a a<turn|>"), [7, 4, 5, 6]);
    let smile = e.encode_text("\u{1F600}");
    assert_eq!(smile.len(), 4);
    let parts: Vec<_> = smile.iter().map(|&id| e.decode_token_chunk(id)).collect();
    assert_eq!(parts, ["", "", "", "\u{1F600}"]);
    assert_eq!(e.decode_token_chunk(5), " a");
    assert_eq!(e.count_tokens(" a"), 1);
}

#[test]
fn a_tokenizer_json_with_gemma4_markers_uses_gemma4_rules() {
    let mut vocab: serde_json::Map<String, serde_json::Value> = (0..=255u32)
        .map(|b| (format!("<0x{b:02X}>"), (b + 4).into()))
        .collect();
    for (id, token) in ["<|turn>", "\u{2581}", "a", "\u{2581}a"].iter().enumerate() {
        vocab.insert(token.to_string(), id.into());
    }
    let json = serde_json::json!({
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "\u{2581}"},
        "added_tokens": [{"id": 0, "content": "<|turn>"}],
        "model": {"type": "BPE", "byte_fallback": true, "vocab": vocab, "merges": [["\u{2581}", "a"]]},
    });
    let tokenizer = FlareTokenizer::from_json(&json.to_string()).unwrap();
    assert!(matches!(tokenizer.inner, JsonTokenizer::Gemma4(_)));
    assert_eq!(tokenizer.encode("<|turn>a a\n").unwrap(), [0, 2, 3, 14]);
    assert_eq!(tokenizer.decode_bytes(&[3, 14]).unwrap(), b" a\n");
}
