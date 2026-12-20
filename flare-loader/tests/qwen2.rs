//! Qwen2 / Qwen2.5 (#448) against independent llama.cpp references.
//! See `fixtures/qwen2/README.md`.
use flare_core::{
    chat::{ChatMessage, ChatTemplate, Role},
    config::Architecture,
    model::Model,
};
use flare_loader::{gguf::GgufFile, weights::*};
use std::io::Cursor;

const MODEL: &[u8] = include_bytes!("fixtures/qwen2/gqa.gguf");

fn reference() -> serde_json::Value {
    serde_json::from_str(include_str!("fixtures/qwen2/reference.json")).unwrap()
}

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32
}

/// Returns the number of fixture logits outside the reference bound; asserts
/// every greedy token when `exact` is set.
fn compare_with_reference(model: &mut Model, exact: bool) -> usize {
    let reference = reference();
    let tolerance = &reference["tolerance"];
    let (absolute, relative) = (
        tolerance["absolute"].as_f64().unwrap() as f32,
        tolerance["relative"].as_f64().unwrap() as f32,
    );
    let mut misses = 0;
    let mut logits = model.forward_prefill(&[2, 4, 7]);
    for (step, expected) in reference["steps"].as_array().unwrap().iter().enumerate() {
        let token = expected["token"].as_u64().unwrap() as u32;
        if exact {
            assert_eq!(argmax(logits.data()), token, "step {step}");
        }
        for (i, (actual, value)) in logits
            .data()
            .iter()
            .zip(expected["logits"].as_array().unwrap())
            .enumerate()
        {
            let value = value.as_f64().unwrap() as f32;
            let ok = (actual - value).abs() <= absolute + relative * value.abs();
            if exact {
                assert!(ok, "step {step} logit {i}: {actual} vs {value}");
            }
            misses += usize::from(!ok);
        }
        logits = model.forward(token, 3 + step);
    }
    misses
}

#[test]
fn qwen2_config_keeps_biases_split_half_rows_and_tied_output() {
    let mut reader = Cursor::new(MODEL);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let config = gguf.to_model_config().unwrap();
    assert_eq!(config.architecture, Architecture::Qwen2);
    assert_eq!(
        (config.head_dim, config.num_heads, config.num_kv_heads),
        (32, 4, 2)
    );
    assert_eq!(config.rope_theta, 1.0e6);
    let source = gguf.load_all_tensors(&mut reader).unwrap();
    let weights = load_model_weights(&gguf, &mut reader).unwrap();
    assert_eq!(weights.output_weight.data(), weights.token_embedding.data());
    for (layer, weights) in weights.layers.iter().enumerate() {
        // The converter does not permute Qwen2 Q/K rows: they stay in HF
        // split-half order, as do the biases.
        assert_eq!(
            weights.wq.data(),
            source[&format!("blk.{layer}.attn_q.weight")].data()
        );
        assert_eq!(
            weights.wk.data(),
            source[&format!("blk.{layer}.attn_k.weight")].data()
        );
        for (bias, kind) in [
            (&weights.attn_q_bias, "q"),
            (&weights.attn_k_bias, "k"),
            (&weights.attn_v_bias, "v"),
        ] {
            assert_eq!(
                bias.as_ref().unwrap().data(),
                source[&format!("blk.{layer}.attn_{kind}.bias")].data()
            );
        }
    }
}

#[test]
fn qwen2_f32_matches_independent_reference() {
    let mut reader = Cursor::new(MODEL);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let weights = load_model_weights(&gguf, &mut reader).unwrap();
    let mut model = Model::new(gguf.to_model_config().unwrap(), weights);
    compare_with_reference(&mut model, true);
}

#[test]
fn qwen2_raw_q8_matches_independent_reference() {
    let mut reader = Cursor::new(MODEL);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let (weights, raw) = load_model_weights_with_raw(&gguf, &mut reader).unwrap();
    let mut model = Model::new(gguf.to_model_config().unwrap(), weights);
    model.set_raw_weights(raw.unwrap());
    compare_with_reference(&mut model, true);
    // Chunked prefill matches whole-prompt prefill.
    model.reset();
    let whole = model.forward_prefill(&[2, 4, 7]);
    model.reset();
    model.forward_prefill_chunk(&[2, 4]).unwrap();
    let chunked = model.forward_prefill_chunk(&[7]).unwrap();
    for (a, b) in whole.data().iter().zip(chunked.data()) {
        assert!((a - b).abs() < 1e-3, "{a} vs {b}");
    }
}

#[test]
fn omitting_the_qwen2_biases_fails_the_reference() {
    let mut reader = Cursor::new(MODEL);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let mut weights = load_model_weights(&gguf, &mut reader).unwrap();
    for layer in &mut weights.layers {
        layer.attn_q_bias = None;
        layer.attn_k_bias = None;
        layer.attn_v_bias = None;
    }
    let mut model = Model::new(gguf.to_model_config().unwrap(), weights);
    let misses = compare_with_reference(&mut model, false);
    assert!(
        misses > 256,
        "missing Q/K/V biases must break the oracle ({misses})"
    );
}

#[test]
fn qwen25_chat_template_matches_the_official_render() {
    for json in [
        include_str!("fixtures/qwen2/real-0.json"),
        include_str!("fixtures/qwen2/real-1.json"),
        include_str!("fixtures/qwen2/real-2.json"),
    ] {
        let reference: serde_json::Value = serde_json::from_str(json).unwrap();
        let messages: Vec<ChatMessage> =
            serde_json::from_value(reference["messages"].clone()).unwrap();
        assert_eq!(
            ChatTemplate::Qwen2.apply(&messages),
            reference["prompt"].as_str().unwrap()
        );
    }
    let gguf_template = "{{- '<|im_start|>system\\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\\n' }}";
    assert_eq!(
        ChatTemplate::from_gguf_template(gguf_template, "qwen2"),
        ChatTemplate::Qwen2
    );
    let history = [
        ChatMessage {
            role: Role::User,
            content: "a".into(),
        },
        ChatMessage {
            role: Role::Assistant,
            content: " B ".into(),
        },
        ChatMessage {
            role: Role::User,
            content: "c".into(),
        },
    ];
    assert_eq!(
        ChatTemplate::Qwen2.apply(&history),
        "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n\
         <|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n B <|im_end|>\n\
         <|im_start|>user\nc<|im_end|>\n<|im_start|>assistant\n"
    );
}

#[test]
#[ignore = "requires the pinned public 7.0 MB Qwen2.5 tokenizer.json; set QWEN25_TOKENIZER"]
fn real_qwen25_tokenizer_matches_hf_ids() {
    let path = std::env::var("QWEN25_TOKENIZER").expect("QWEN25_TOKENIZER");
    let tokenizer =
        flare_core::tokenizer::BpeTokenizer::from_json(&std::fs::read_to_string(path).unwrap())
            .unwrap();
    use flare_core::tokenizer::Tokenizer;
    assert_eq!(tokenizer.eos_token_id(), Some(151645));
    let ids: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/qwen2/tokenizer-ids.json")).unwrap();
    for sample in ids["samples"].as_array().unwrap() {
        let text = sample["text"].as_str().unwrap();
        let expected: Vec<u32> = serde_json::from_value(sample["ids"].clone()).unwrap();
        assert_eq!(tokenizer.encode(text).unwrap(), expected, "{text:?}");
    }
    for json in [
        include_str!("fixtures/qwen2/real-0.json"),
        include_str!("fixtures/qwen2/real-1.json"),
        include_str!("fixtures/qwen2/real-2.json"),
    ] {
        let reference: serde_json::Value = serde_json::from_str(json).unwrap();
        let expected: Vec<u32> = serde_json::from_value(reference["promptIds"].clone()).unwrap();
        assert_eq!(
            tokenizer
                .encode(reference["prompt"].as_str().unwrap())
                .unwrap(),
            expected
        );
    }
}

#[test]
#[ignore = "requires the pinned public 676 MB Qwen2.5-0.5B-Instruct Q8_0 model; set QWEN25_GGUF"]
fn real_qwen25_reference() {
    let path = std::env::var("QWEN25_GGUF").expect("QWEN25_GGUF");
    // Copying loader with f32 projections kept: on aarch64 the CPU decode
    // path still sends models below 1024 hidden units (0.5B has 896) through
    // the f32 matrices, so loaders that skip them are not usable here yet.
    let mut reader = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let mut config = gguf.to_model_config().unwrap();
    config.max_seq_len = 256;
    let (weights, raw) = load_model_weights_with_raw_opt(&gguf, &mut reader, false).unwrap();
    let mut model = Model::new(config, weights);
    model.set_raw_weights(raw.unwrap());
    real_reference_tokens(&mut model);
}

fn real_reference_tokens(model: &mut Model) -> Vec<u32> {
    let mut tokens = Vec::new();
    for json in [
        include_str!("fixtures/qwen2/real-0.json"),
        include_str!("fixtures/qwen2/real-1.json"),
        include_str!("fixtures/qwen2/real-2.json"),
    ] {
        let reference: serde_json::Value = serde_json::from_str(json).unwrap();
        let ids: Vec<u32> = serde_json::from_value(reference["promptIds"].clone()).unwrap();
        model.reset();
        let mut logits = model.forward_prefill(&ids);
        let mut max_error = 0f32;
        for (step, expected) in reference["steps"].as_array().unwrap().iter().enumerate() {
            let token = expected["token"].as_u64().unwrap() as u32;
            assert_eq!(argmax(logits.data()), token, "step={step}");
            tokens.push(token);
            for (index, value) in expected["logitIndices"]
                .as_array()
                .unwrap()
                .iter()
                .zip(expected["logits"].as_array().unwrap())
            {
                let actual = logits.data()[index.as_u64().unwrap() as usize];
                let value = value.as_f64().unwrap() as f32;
                max_error = max_error.max((actual - value).abs());
                assert!(
                    (actual - value).abs() <= 0.8 + 0.02 * value.abs(),
                    "step={step} index={index}: {actual} vs {value}"
                );
            }
            if token != 151645 {
                logits = model.forward(token, ids.len() + step);
            }
        }
        eprintln!(
            "{:?}: {} steps, max abs logit error {max_error:.4}",
            reference["messages"].as_array().unwrap().last().unwrap()["content"],
            reference["steps"].as_array().unwrap().len()
        );
    }
    tokens
}
