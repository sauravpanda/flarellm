use flare_loader::{
    gguf::{GgufFile, MetadataValue},
    weights::*,
};
use std::{collections::HashMap, io::Cursor};
const MODEL: &[u8] = include_bytes!("fixtures/qwen3/gqa.gguf");

#[test]
fn qwen3_all_load_paths_preserve_split_half_qk_and_tied_output() {
    let mut reader = Cursor::new(MODEL);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let source = gguf.load_all_tensors(&mut reader).unwrap();
    let f32_weights = load_model_weights(&gguf, &mut reader).unwrap();
    let (weights, raw) = load_model_weights_with_raw(&gguf, &mut reader).unwrap();
    let raw = raw.unwrap();
    let config = gguf.to_model_config().unwrap();
    assert_eq!(config.architecture, flare_core::config::Architecture::Qwen3);
    assert_eq!(config.head_dim, 64);
    assert_eq!(config.num_heads * config.head_dim, 2 * config.hidden_dim);
    assert_eq!(weights.output_weight.data(), weights.token_embedding.data());
    assert!(weights
        .layers
        .iter()
        .all(|l| l.attn_q_norm.is_some() && l.attn_k_norm.is_some()));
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
        for (kind, heads, float, only_float, quant, skip, chunk, attach) in [
            (
                "q",
                4,
                &weights.layers[layer].wq,
                &f32_weights.layers[layer].wq,
                &raw[layer].wq,
                &skipped[layer].wq,
                &chunked[layer].wq,
                &attached.wq,
            ),
            (
                "k",
                2,
                &weights.layers[layer].wk,
                &f32_weights.layers[layer].wk,
                &raw[layer].wk,
                &skipped[layer].wk,
                &chunked[layer].wk,
                &attached.wk,
            ),
        ] {
            let name = format!("blk.{layer}.attn_{kind}.weight");
            let original = source[&name].data();
            let expected = original;
            assert_eq!(float.data(), expected);
            assert_eq!(float.numel(), heads * 64 * 128);
            assert_eq!(only_float.data(), expected);
            let dequant: Vec<f32> = quant
                .data
                .chunks_exact(34)
                .flat_map(|b| {
                    let mut values = [0.0; 32];
                    flare_loader::quantize::dequant_q8_0_block(b, &mut values);
                    values
                })
                .collect();
            assert_eq!(dequant.as_slice(), expected);
            assert_eq!(quant.data, skip.data);
            assert_eq!(quant.data, chunk.data);
            assert_eq!(quant.data, attach.data);
        }
        assert_eq!(
            weights.layers[layer].wv.data(),
            source[&format!("blk.{layer}.attn_v.weight")].data()
        );
    }
}

#[test]
fn pinned_llama_cpp_logits_cover_prefill_and_fifteen_decode_steps() {
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/qwen3/reference.json")).unwrap();
    let ids: Vec<u32> = serde_json::from_value(reference["promptIds"].clone()).unwrap();
    for use_raw in [false, true] {
        let mut reader = Cursor::new(MODEL);
        let gguf = GgufFile::parse_header(&mut reader).unwrap();
        let (weights, raw) = load_model_weights_with_raw_opt(&gguf, &mut reader, use_raw).unwrap();
        let mut model = flare_core::model::Model::new(gguf.to_model_config().unwrap(), weights);
        if use_raw {
            model.set_raw_weights(raw.unwrap());
            // The fixture's tied head is F32, so it must stay f32.
            assert!(!attach_quantized_output_weight(&gguf, &mut reader, &mut model).unwrap());
        }
        let mut logits = model.forward_prefill(&ids);
        for (step, expected) in reference["steps"].as_array().unwrap().iter().enumerate() {
            let token = expected["token"].as_u64().unwrap() as u32;
            let actual = logits
                .data()
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            assert_eq!(actual, token, "raw={use_raw} step={step}");
            for (i, (a, b)) in logits
                .data()
                .iter()
                .zip(expected["logits"].as_array().unwrap())
                .enumerate()
            {
                let b = b.as_f64().unwrap() as f32;
                assert!(
                    a.is_finite() && (a - b).abs() <= 0.04 + 0.002 * b.abs(),
                    "raw={use_raw} step={step} logit={i}: {a} vs {b}"
                );
            }
            logits = model.forward(token, ids.len() + step);
        }
    }
}

/// Bit patterns of the prefill logits and of `steps` greedy `forward`
/// logits, followed by each `forward_greedy` (token, logit) pair.
fn decode_trace(
    model: &mut flare_core::model::Model,
    prompt: &[u32],
    steps: usize,
) -> Vec<Vec<u32>> {
    use flare_core::sampling::sample_greedy;
    let bits = |t: &flare_core::tensor::Tensor| t.data().iter().map(|v| v.to_bits()).collect();
    model.reset();
    let mut logits = model.forward_prefill(prompt);
    let mut trace = vec![bits(&logits)];
    for step in 0..steps {
        let token = sample_greedy(logits.data());
        logits = model.forward(token, prompt.len() + step);
        trace.push(bits(&logits));
    }
    model.reset();
    let mut token = sample_greedy(model.forward_prefill(prompt).data());
    for step in 0..steps {
        let (next, logit) = model.forward_greedy(token, prompt.len() + step);
        trace.push(vec![next, logit.to_bits()]);
        token = next;
    }
    trace
}

fn zero_copy_model(bytes: &[u8]) -> (flare_core::model::Model, ZeroCopyWeights) {
    let source: flare_core::model::ByteSource = std::sync::Arc::new(bytes.to_vec());
    let gguf = GgufFile::parse_header(&mut Cursor::new(bytes)).unwrap();
    let mut loaded = load_model_weights_zero_copy(&gguf, source).unwrap();
    let raw = loaded.raw_layers.take().unwrap();
    let weights = std::mem::replace(
        &mut loaded.weights,
        flare_core::model::ModelWeights {
            token_embedding: empty(),
            layers: Vec::new(),
            output_norm: empty(),
            output_weight: empty(),
            rope_factors: None,
        },
    );
    let mut model = flare_core::model::Model::new(gguf.to_model_config().unwrap(), weights);
    model.set_raw_weights(raw);
    (model, loaded)
}

fn empty() -> flare_core::tensor::Tensor {
    flare_core::tensor::Tensor::from_vec(Vec::new(), &[0]).unwrap()
}

#[test]
fn zero_copy_load_borrows_packed_weights_and_matches_copying_load() {
    let mut reader = Cursor::new(MODEL);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let (weights, raw) = load_model_weights_with_raw_opt(&gguf, &mut reader, true).unwrap();
    let raw = raw.unwrap();
    let (mut zero_copy, loaded) = zero_copy_model(MODEL);
    // The fixture stores an F32 embedding, which stays an owned f32 tensor.
    assert!(loaded.token_embedding.is_none() && loaded.output.is_none());
    let mut copying = flare_core::model::Model::new(gguf.to_model_config().unwrap(), weights);
    copying.set_raw_weights(raw);
    let prompt = [2, 4, 7];
    assert_eq!(
        decode_trace(&mut zero_copy, &prompt, 15),
        decode_trace(&mut copying, &prompt, 15)
    );
}

#[test]
fn zero_copy_views_point_into_the_source() {
    let source: flare_core::model::ByteSource = std::sync::Arc::new(MODEL.to_vec());
    let gguf = GgufFile::parse_header(&mut Cursor::new(MODEL)).unwrap();
    let loaded = load_model_weights_zero_copy(&gguf, source.clone()).unwrap();
    let (_, copied) = load_model_weights_with_raw(&gguf, &mut Cursor::new(MODEL)).unwrap();
    let base = (*source).as_ref().as_ptr() as usize;
    let len = (*source).as_ref().len();
    for (layer, copied) in loaded.raw_layers.unwrap().iter().zip(copied.unwrap()) {
        for (weight, copy) in [
            (&layer.wq, &copied.wq),
            (&layer.wk, &copied.wk),
            (&layer.wv, &copied.wv),
            (&layer.wo, &copied.wo),
            (&layer.w_gate, &copied.w_gate),
            (&layer.w_up, &copied.w_up),
            (&layer.w_down, &copied.w_down),
        ] {
            assert!(weight.data.is_borrowed() && !copy.data.is_borrowed());
            assert_eq!(weight.data, copy.data);
            assert_eq!(
                (weight.num_rows, weight.blocks_per_row),
                (copy.num_rows, copy.blocks_per_row)
            );
            let ptr = weight.data.as_ptr() as usize;
            assert!(ptr >= base && ptr + weight.data.len() <= base + len);
        }
    }
    // A truncated file is rejected, not read out of bounds.
    let truncated: flare_core::model::ByteSource =
        std::sync::Arc::new(MODEL[..MODEL.len() - 1].to_vec());
    assert!(load_model_weights_zero_copy(&gguf, truncated).is_err());
}

/// Rewrite the fixture's F32 token embedding as Q8_0 (power-of-two scale) and
/// return the new file plus the embedding's exact f32 dequantization.
fn with_q8_0_embedding() -> (Vec<u8>, Vec<f32>) {
    let mut reader = Cursor::new(MODEL);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let info = gguf.find_tensor("token_embd.weight").unwrap();
    assert_eq!(info.dtype, flare_loader::QuantFormat::F32);
    let start = (gguf.tensor_data_offset + info.offset) as usize;
    let floats: Vec<f32> = MODEL[start..start + info.byte_size() as usize]
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect();
    let scale = 2f32.powi(-7); // f16 0x2000
    let mut q8 = Vec::new();
    let mut dequant = Vec::new();
    for block in floats.chunks_exact(32) {
        q8.extend_from_slice(&0x2000u16.to_le_bytes());
        for &x in block {
            let q = (x / scale).round().clamp(-127.0, 127.0) as i8;
            q8.push(q as u8);
            dequant.push(q as f32 * scale);
        }
    }
    // Same-size slot is impossible (Q8_0 is smaller), so append the tensor at
    // the end of the data section and point the header at it.
    let mut file = MODEL.to_vec();
    let pad = (32 - (file.len() - gguf.tensor_data_offset as usize) % 32) % 32;
    file.extend(std::iter::repeat_n(0u8, pad));
    let new_offset = (file.len() - gguf.tensor_data_offset as usize) as u64;
    file.extend_from_slice(&q8);
    // Patch the tensor-info record: name, n_dims, dims, dtype (u32), offset (u64).
    let name = b"token_embd.weight";
    let at = file
        .windows(name.len())
        .position(|w| w == name)
        .expect("tensor info record")
        + name.len();
    let dims_at = at + 4;
    let dtype_at = dims_at + 8 * info.dimensions.len();
    file[dtype_at..dtype_at + 4].copy_from_slice(&8u32.to_le_bytes()); // GGML Q8_0
    file[dtype_at + 4..dtype_at + 12].copy_from_slice(&new_offset.to_le_bytes());
    (file, dequant)
}

#[test]
fn packed_q8_0_embedding_and_tied_output_match_f32_tables_bit_for_bit() {
    let (file, dequant) = with_q8_0_embedding();
    let (mut packed, loaded) = zero_copy_model(&file);
    let embedding = loaded.token_embedding.expect("packed Q8_0 embedding");
    let output = loaded.output.expect("tied output shares the embedding");
    assert!(embedding.data.is_borrowed());
    assert_eq!(embedding.data, output.data);
    packed.set_quantized_token_embedding(embedding).unwrap();
    packed.set_quantized_output_weight(output).unwrap();

    // Reference: identical model with the dequantized f32 table.
    let mut reader = Cursor::new(file.as_slice());
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let (mut weights, raw) = load_model_weights_with_raw_opt(&gguf, &mut reader, true).unwrap();
    assert_eq!(weights.token_embedding.data(), dequant.as_slice());
    weights.output_weight = weights.token_embedding.clone();
    let mut reference = flare_core::model::Model::new(gguf.to_model_config().unwrap(), weights);
    reference.set_raw_weights(raw.unwrap());

    for token in [0u32, 5, 127] {
        assert_eq!(packed.embed_token(token), reference.embed_token(token));
    }
    let prompt = [2, 4, 7];
    assert_eq!(
        decode_trace(&mut packed, &prompt, 15),
        decode_trace(&mut reference, &prompt, 15)
    );
}

#[test]
fn qwen3_rejects_missing_norms_wrong_dimensions_and_scaled_rope() {
    for case in 0..5 {
        let mut gguf = GgufFile::parse_header(&mut Cursor::new(MODEL)).unwrap();
        match case {
            0 => gguf
                .tensors
                .retain(|t| t.name != "blk.0.attn_q_norm.weight"),
            1 => {
                gguf.tensors
                    .iter_mut()
                    .find(|t| t.name == "blk.0.attn_q.weight")
                    .unwrap()
                    .dimensions[1] = 128
            }
            2 => {
                gguf.metadata.insert(
                    "qwen3.attention.value_length".into(),
                    MetadataValue::Uint32(32),
                );
            }
            3 => {
                gguf.metadata.insert(
                    "qwen3.rope.scaling.type".into(),
                    MetadataValue::String("yarn".into()),
                );
            }
            _ => {
                gguf.metadata.insert(
                    "qwen3.attention.head_count_kv".into(),
                    MetadataValue::Uint32(3),
                );
            }
        }
        assert!(gguf.to_model_config().is_err(), "case {case}");
    }
}

#[test]
fn omitting_qk_normalization_fails_the_independent_reference() {
    let mut reader = Cursor::new(MODEL);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let mut weights = load_model_weights(&gguf, &mut reader).unwrap();
    for layer in &mut weights.layers {
        layer.attn_q_norm = None;
        layer.attn_k_norm = None;
    }
    let mut model = flare_core::model::Model::new(gguf.to_model_config().unwrap(), weights);
    let logits = model.forward_prefill(&[2, 4, 7]);
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/qwen3/reference.json")).unwrap();
    let errors = logits
        .data()
        .iter()
        .zip(reference["steps"][0]["logits"].as_array().unwrap())
        .filter(|(a, b)| {
            (**a - b.as_f64().unwrap() as f32).abs()
                > 0.04 + 0.002 * b.as_f64().unwrap().abs() as f32
        })
        .count();
    assert!(errors > 64, "Missing Q/K norms must break the oracle");
}

#[test]
#[ignore = "requires the pinned public 639 MB Q8_0 model; set QWEN3_GGUF"]
fn real_qwen3_reference_and_reset() {
    let path = std::env::var("QWEN3_GGUF").expect("QWEN3_GGUF");
    // Copying loader and memory-mapped zero-copy loader (packed Q8_0
    // embedding and output) must both meet the reference and agree on every
    // greedy token.
    let mut tokens = Vec::new();
    for zero_copy in [false, true] {
        let mut model = if zero_copy {
            let (gguf, source) = flare_loader::mmap::open_gguf(&path).unwrap();
            let mut config = gguf.to_model_config().unwrap();
            config.max_seq_len = 256;
            let loaded = load_model_weights_zero_copy(&gguf, source).unwrap();
            let mut model = flare_core::model::Model::new(config, loaded.weights);
            model.set_raw_weights(loaded.raw_layers.unwrap());
            model
                .set_quantized_token_embedding(loaded.token_embedding.unwrap())
                .unwrap();
            model
                .set_quantized_output_weight(loaded.output.unwrap())
                .unwrap();
            // The logits head runs Q8xQ8 on the mapped bytes.
            assert!(model.ensure_quantized_output_weight());
            model
        } else {
            let mut reader = std::io::BufReader::new(std::fs::File::open(&path).unwrap());
            let gguf = GgufFile::parse_header(&mut reader).unwrap();
            let mut config = gguf.to_model_config().unwrap();
            config.max_seq_len = 256;
            let (weights, raw) = load_model_weights_with_raw_opt(&gguf, &mut reader, true).unwrap();
            let mut model = flare_core::model::Model::new(config, weights);
            model.set_raw_weights(raw.unwrap());
            // Tied Q8_0 embedding: the logits head runs on its packed Q8_0 copy.
            assert!(attach_quantized_output_weight(&gguf, &mut reader, &mut model).unwrap());
            model
        };
        tokens.push(real_reference_tokens(&mut model));
    }
    assert_eq!(tokens[0], tokens[1]);
}

fn real_reference_tokens(model: &mut flare_core::model::Model) -> Vec<u32> {
    let mut tokens = Vec::new();
    let mut max_error = 0.0f32;
    for json in [
        include_str!("fixtures/qwen3/real-0.json"),
        include_str!("fixtures/qwen3/real-1.json"),
        include_str!("fixtures/qwen3/real-2.json"),
    ] {
        let reference: serde_json::Value = serde_json::from_str(json).unwrap();
        let ids: Vec<u32> = serde_json::from_value(reference["promptIds"].clone()).unwrap();
        model.reset();
        let mut logits = model.forward_prefill(&ids);
        for (step, expected) in reference["steps"].as_array().unwrap().iter().enumerate() {
            let token = expected["token"].as_u64().unwrap() as u32;
            let actual = logits
                .data()
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0 as u32;
            assert_eq!(actual, token, "step={step}");
            tokens.push(actual);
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
                    "step={step}: {actual} vs {value}"
                );
            }
            if token != 151645 {
                logits = model.forward(token, ids.len() + step);
            }
        }
    }
    eprintln!("max selected-logit error vs llama.cpp: {max_error:.4}");
    tokens
}

#[test]
fn decisions_reject_unsupported_models_and_preserve_qwen_cpu_fallback() {
    use flare_core::{
        decision::{decide, DecisionRequest},
        model::{ComputeBackend, Model},
        tokenizer::BpeTokenizer,
        Tensor,
    };
    struct UnsupportedBackend;
    impl ComputeBackend for UnsupportedBackend {
        fn name(&self) -> &'static str {
            "unsupported"
        }
        fn matmul(&self, _: &Tensor, _: &Tensor, _: &mut Tensor) {
            panic!("must reject before execution")
        }
        fn rmsnorm(&self, _: &Tensor, _: &Tensor, _: f32, _: &mut Tensor) {
            panic!("must reject before execution")
        }
        fn rope(&self, _: &mut Tensor, _: &mut Tensor, _: usize, _: usize, _: f32) {
            panic!("must reject before execution")
        }
        fn softmax(&self, _: &mut Tensor) {
            panic!("must reject before execution")
        }
        fn silu_mul(&self, _: &Tensor, _: &Tensor, _: &mut Tensor) {
            panic!("must reject before execution")
        }
    }
    let request = DecisionRequest {
        state: "s".into(),
        question: "q".into(),
        choices: vec!["a".into(), "b".into()],
    };
    let tokenizer = BpeTokenizer::from_json(include_str!(
        "../../evaluations/decision/tokenizer-reduced.json"
    ))
    .unwrap();
    for unsupported_backend in [false, true] {
        let mut reader = Cursor::new(MODEL);
        let gguf = GgufFile::parse_header(&mut reader).unwrap();
        let weights = load_model_weights(&gguf, &mut reader).unwrap();
        let mut config = gguf.to_model_config().unwrap();
        if !unsupported_backend {
            config.architecture = flare_core::config::Architecture::Llama;
        }
        let mut model = Model::new(config, weights);
        if unsupported_backend {
            model.set_backend(Box::new(UnsupportedBackend));
        }
        let error = decide(&mut model, &tokenizer, &request)
            .unwrap_err()
            .to_string();
        if unsupported_backend {
            assert_eq!(model.backend().name(), "cpu");
            // Existing Qwen3 selection deliberately falls back to CPU. The
            // tiny vocabulary then rejects official prompt IDs before inference.
            assert!(error.contains("outside model vocabulary"));
        } else {
            assert!(error.contains("requires Qwen3 CPU"));
        }
    }
}
