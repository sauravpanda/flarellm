//! Granite (dense, Granite 4.2 conventions) against independent llama.cpp
//! references. See `fixtures/granite/README.md`.
use flare_core::{
    chat::{ChatMessage, ChatTemplate, Role},
    config::Architecture,
    model::Model,
};
use flare_loader::{
    gguf::{GgufFile, MetadataValue, TensorInfo},
    quantize::QuantFormat,
    weights::*,
};
use std::{collections::HashMap, io::Cursor};

const MODEL: &[u8] = include_bytes!("fixtures/granite/gqa.gguf");
const HEAD_DIM: usize = 32;

fn reference() -> serde_json::Value {
    serde_json::from_str(include_str!("fixtures/granite/reference.json")).unwrap()
}

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32
}

/// Inverse of llama.cpp `LlamaModel.permute`, applied independently here.
fn split_half(source: &[f32], heads: usize, cols: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(source.len());
    for head in 0..heads {
        for row in 0..HEAD_DIM {
            let from = head * HEAD_DIM + 2 * (row % (HEAD_DIM / 2)) + row / (HEAD_DIM / 2);
            out.extend_from_slice(&source[from * cols..(from + 1) * cols]);
        }
    }
    out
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
fn granite_config_uses_the_attention_multiplier() {
    let gguf = GgufFile::parse_header(&mut Cursor::new(MODEL)).unwrap();
    let config = gguf.to_model_config().unwrap();
    assert_eq!(config.architecture, Architecture::Granite);
    assert_eq!(config.head_dim, HEAD_DIM);
    assert_eq!(config.num_kv_heads, 2);
    assert_eq!(config.attention_scale, Some(1.0 / 32.0));
    let factor = config.query_scale().unwrap();
    assert!((factor - (HEAD_DIM as f32).sqrt() / 32.0).abs() < 1e-7);
    assert_eq!(config.rope_theta, 1.0e7);
}

#[test]
fn granite_load_paths_restore_llama_rotary_rows_once() {
    let mut reader = Cursor::new(MODEL);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let source = gguf.load_all_tensors(&mut reader).unwrap();
    let f32_weights = load_model_weights(&gguf, &mut reader).unwrap();
    let (weights, raw) = load_model_weights_with_raw(&gguf, &mut reader).unwrap();
    let raw = raw.unwrap();
    let (_, skipped) = load_model_weights_with_raw_opt(&gguf, &mut reader, true).unwrap();
    let skipped = skipped.unwrap();
    let mut tensors = HashMap::new();
    let mut raw_map = HashMap::new();
    for info in &gguf.tensors {
        let start = (gguf.tensor_data_offset + info.offset) as usize;
        let bytes = &MODEL[start..start + info.byte_size() as usize];
        let (tensor, raw) = GgufFile::decode_tensor_from_bytes(info, bytes, true, true).unwrap();
        tensors.insert(info.name.clone(), tensor);
        if let Some(raw) = raw {
            raw_map.insert(info.name.clone(), raw);
        }
    }
    let (_, chunked) = assemble_model_weights_from_maps(&gguf, tensors, raw_map).unwrap();
    let chunked = chunked.unwrap();
    for layer in 0..2 {
        let attached = load_raw_layer_weights(&gguf, &mut reader, layer)
            .unwrap()
            .unwrap();
        for (kind, heads, float, only_float, packed) in [
            (
                "q",
                4,
                &weights.layers[layer].wq,
                &f32_weights.layers[layer].wq,
                [
                    &raw[layer].wq,
                    &skipped[layer].wq,
                    &chunked[layer].wq,
                    &attached.wq,
                ],
            ),
            (
                "k",
                2,
                &weights.layers[layer].wk,
                &f32_weights.layers[layer].wk,
                [
                    &raw[layer].wk,
                    &skipped[layer].wk,
                    &chunked[layer].wk,
                    &attached.wk,
                ],
            ),
        ] {
            let original = source[&format!("blk.{layer}.attn_{kind}.weight")].data();
            let expected = split_half(original, heads, 128);
            assert_ne!(expected, original, "fixture must exercise the permutation");
            assert_eq!(float.data(), expected);
            assert_eq!(only_float.data(), expected);
            for quant in packed {
                let dequant: Vec<f32> = quant
                    .data
                    .chunks_exact(34)
                    .flat_map(|b| {
                        let mut values = [0.0; 32];
                        flare_loader::quantize::dequant_q8_0_block(b, &mut values);
                        values
                    })
                    .collect();
                assert_eq!(dequant, expected, "layer {layer} {kind}");
            }
        }
    }
}

#[test]
fn granite_f32_matches_independent_reference() {
    let mut reader = Cursor::new(MODEL);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let weights = load_model_weights(&gguf, &mut reader).unwrap();
    let mut model = Model::new(gguf.to_model_config().unwrap(), weights);
    compare_with_reference(&mut model, true);
}

#[test]
fn granite_raw_q8_matches_independent_reference() {
    let mut reader = Cursor::new(MODEL);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let (weights, raw) = load_model_weights_with_raw(&gguf, &mut reader).unwrap();
    let mut model = Model::new(gguf.to_model_config().unwrap(), weights);
    model.set_raw_weights(raw.unwrap());
    compare_with_reference(&mut model, true);
    // Chunked prefill and reset reuse the same scaled queries.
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
fn omitting_the_granite_attention_scale_fails_the_reference() {
    let mut reader = Cursor::new(MODEL);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let weights = load_model_weights(&gguf, &mut reader).unwrap();
    let mut config = gguf.to_model_config().unwrap();
    config.attention_scale = None;
    let mut model = Model::new(config, weights);
    let misses = compare_with_reference(&mut model, false);
    assert!(
        misses > 256,
        "default 1/sqrt(head_dim) must break the oracle ({misses})"
    );
}

#[test]
fn unsupported_granite_variants_are_rejected() {
    let base = || GgufFile::parse_header(&mut Cursor::new(MODEL)).unwrap();
    assert!(base().to_model_config().is_ok());
    let mut cases: Vec<GgufFile> = Vec::new();
    for key in ["embedding_scale", "residual_scale", "logit_scale"] {
        let mut gguf = base();
        gguf.metadata
            .insert(format!("granite.{key}"), MetadataValue::Float32(12.0));
        cases.push(gguf);
    }
    let mut gguf = base();
    gguf.metadata
        .insert("granite.expert_count".into(), MetadataValue::Uint32(8));
    gguf.metadata
        .insert("granite.expert_used_count".into(), MetadataValue::Uint32(2));
    cases.push(gguf);
    let mut gguf = base();
    gguf.metadata.insert(
        "granite.rope.scaling.finetuned".into(),
        MetadataValue::Bool(false),
    );
    cases.push(gguf);
    let mut gguf = base();
    gguf.metadata.insert(
        "granite.rope.scaling.type".into(),
        MetadataValue::String("yarn".into()),
    );
    cases.push(gguf);
    let mut gguf = base();
    gguf.metadata.insert(
        "granite.rope.dimension_count".into(),
        MetadataValue::Uint32(16),
    );
    cases.push(gguf);
    let mut gguf = base();
    gguf.metadata.insert(
        "granite.attention.scale".into(),
        MetadataValue::Float32(0.0),
    );
    cases.push(gguf);
    for name in ["blk.0.attn_output.bias", "rope_freqs.weight"] {
        let mut gguf = base();
        gguf.tensors.push(TensorInfo {
            name: name.into(),
            dimensions: vec![128],
            dtype: QuantFormat::F32,
            offset: 0,
        });
        cases.push(gguf);
    }
    for (index, gguf) in cases.iter().enumerate() {
        assert!(gguf.to_model_config().is_err(), "case {index}");
    }
}

#[test]
fn granite_chat_template_matches_the_official_render() {
    for json in [
        include_str!("fixtures/granite/real-0.json"),
        include_str!("fixtures/granite/real-1.json"),
        include_str!("fixtures/granite/real-2.json"),
    ] {
        let reference: serde_json::Value = serde_json::from_str(json).unwrap();
        let messages: Vec<ChatMessage> =
            serde_json::from_value(reference["messages"].clone()).unwrap();
        assert_eq!(
            ChatTemplate::Granite.apply(&messages),
            reference["prompt"].as_str().unwrap()
        );
    }
    let gguf_template = "{{- '<|im_start|>' + message.role + '\\n' }}";
    assert_eq!(
        ChatTemplate::from_gguf_template(gguf_template, "granite"),
        ChatTemplate::Granite
    );
    let history = [
        ChatMessage {
            role: Role::User,
            content: "a".into(),
        },
        ChatMessage {
            role: Role::Assistant,
            content: " <think>plan</think>\n\nB ".into(),
        },
        ChatMessage {
            role: Role::User,
            content: "c".into(),
        },
    ];
    assert_eq!(
        ChatTemplate::Granite.apply(&history),
        "<|im_start|>system\n<|im_end|>\n<|im_start|>user\na<|im_end|>\n\
         <|im_start|>assistant\n<think></think>\n\nB<|im_end|>\n\
         <|im_start|>user\nc<|im_end|>\n<|im_start|>assistant\n<think></think>"
    );
}

#[test]
#[ignore = "requires the pinned public 7.1 MB Granite tokenizer.json; set GRANITE_TOKENIZER"]
fn real_granite_tokenizer_matches_hf_ids() {
    let path = std::env::var("GRANITE_TOKENIZER").expect("GRANITE_TOKENIZER");
    let tokenizer =
        flare_core::tokenizer::BpeTokenizer::from_json(&std::fs::read_to_string(path).unwrap())
            .unwrap();
    use flare_core::tokenizer::Tokenizer;
    assert_eq!(tokenizer.eos_token_id(), Some(100257));
    let ids: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/granite/tokenizer-ids.json")).unwrap();
    for sample in ids["samples"].as_array().unwrap() {
        let text = sample["text"].as_str().unwrap();
        let expected: Vec<u32> = serde_json::from_value(sample["ids"].clone()).unwrap();
        assert_eq!(tokenizer.encode(text).unwrap(), expected, "{text:?}");
    }
    for json in [
        include_str!("fixtures/granite/real-0.json"),
        include_str!("fixtures/granite/real-1.json"),
        include_str!("fixtures/granite/real-2.json"),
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
#[ignore = "requires the pinned public 3.9 GB Granite 4.2 3B Q8_0 model; set GRANITE_GGUF"]
fn real_granite_reference() {
    let path = std::env::var("GRANITE_GGUF").expect("GRANITE_GGUF");
    // Memory-mapped zero-copy loader (the native engine path) and the
    // copying loader with packed layers must both meet the reference.
    let mut tokens = Vec::new();
    for zero_copy in [false, true] {
        let mut model = if zero_copy {
            let (gguf, source) = flare_loader::mmap::open_gguf(&path).unwrap();
            let mut config = gguf.to_model_config().unwrap();
            config.max_seq_len = 256;
            let loaded = load_model_weights_zero_copy(&gguf, source).unwrap();
            let mut model = Model::new(config, loaded.weights);
            model.set_raw_weights(loaded.raw_layers.unwrap());
            if let Some(embedding) = loaded.token_embedding {
                model.set_quantized_token_embedding(embedding).unwrap();
            }
            if let Some(output) = loaded.output {
                model.set_quantized_output_weight(output).unwrap();
            }
            model
        } else {
            let mut reader = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
            let gguf = GgufFile::parse_header(&mut reader).unwrap();
            let mut config = gguf.to_model_config().unwrap();
            config.max_seq_len = 256;
            let (weights, raw) = load_model_weights_with_raw_opt(&gguf, &mut reader, true).unwrap();
            let mut model = Model::new(config, weights);
            model.set_raw_weights(raw.unwrap());
            model
        };
        tokens.push(real_reference_tokens(&mut model));
    }
    assert_eq!(tokens[0], tokens[1]);
}

fn real_reference_tokens(model: &mut Model) -> Vec<u32> {
    let mut tokens = Vec::new();
    for json in [
        include_str!("fixtures/granite/real-0.json"),
        include_str!("fixtures/granite/real-1.json"),
        include_str!("fixtures/granite/real-2.json"),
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
            if token != 100257 {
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
