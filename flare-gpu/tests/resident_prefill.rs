//! GPU-resident prefill against the CPU, on a real adapter.
//! Run with `cargo test -p flarellm-gpu --test resident_prefill -- --ignored`.
//!
//! The model has grouped-query attention, Q and K/V projections of different
//! sizes and more layers than one, and the prompts cross the kernels' token
//! group (4), attention block (64) and submission batch (512) boundaries.
use flare_core::config::{Architecture, ModelConfig};
use flare_core::error::ModelError;
use flare_core::model::{
    LayerWeights, Model, ModelWeights, RawLayerWeights, RawWeight, WeightFormat,
};
use flare_core::tensor::Tensor;
use flare_gpu::WebGpuBackend;

const DIM: usize = 256;
const NUM_HEADS: usize = 4;
const NUM_KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;
const INTER: usize = 512;
const VOCAB: usize = 64;
const LAYERS: usize = 2;
const MAX_SEQ: usize = 640;

/// Row-major Q8_0 blocks with varying scales and the full i8 range.
fn q8_0(rows: usize, cols: usize, seed: u32) -> RawWeight {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state >> 24
    };
    let mut data = Vec::with_capacity(rows * cols / 32 * 34);
    for _ in 0..rows * cols / 32 {
        let scale = half::f16::from_f32((1 + next() % 7) as f32 / 8192.0);
        data.extend_from_slice(&scale.to_le_bytes());
        data.extend((0..32).map(|_| next() as u8));
    }
    RawWeight {
        data: data.into(),
        format: WeightFormat::Q8_0,
        num_rows: rows,
        blocks_per_row: cols / 32,
    }
}

// `as_chunks` needs a newer Rust than the workspace supports.
#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
fn dequantize(raw: &RawWeight) -> Tensor {
    let values: Vec<f32> = raw
        .data
        .chunks_exact(34)
        .flat_map(|block| {
            let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
            block[2..].iter().map(move |&q| f32::from(q as i8) * scale)
        })
        .collect();
    let len = values.len();
    Tensor::from_vec(values, &[len]).unwrap()
}

/// The same weights as f32 (the CPU reference) or attached as Q8_0 for the GPU.
fn make_model(raw_weights: bool, rope_factors: Option<Vec<f32>>) -> Model {
    make_model_with_vocab(raw_weights, rope_factors, VOCAB)
}

fn make_model_with_vocab(raw_weights: bool, rope_factors: Option<Vec<f32>>, vocab: usize) -> Model {
    let config = ModelConfig {
        architecture: Architecture::Llama,
        vocab_size: vocab,
        hidden_dim: DIM,
        intermediate_dim: INTER,
        num_layers: LAYERS,
        num_heads: NUM_HEADS,
        num_kv_heads: NUM_KV_HEADS,
        head_dim: HEAD_DIM,
        max_seq_len: MAX_SEQ,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
        attn_logit_softcap: 0.0,
        final_logit_softcap: 0.0,
        kv_cache_bits: 32,
        moe: false,
        num_experts: 0,
        num_experts_per_token: 0,
        attention_scale: None,
    };
    let (q_dim, kv_dim) = (NUM_HEADS * HEAD_DIM, NUM_KV_HEADS * HEAD_DIM);
    let raw: Vec<RawLayerWeights> = (0..LAYERS as u32)
        .map(|l| RawLayerWeights {
            wq: q8_0(q_dim, DIM, 10 * l + 1),
            wk: q8_0(kv_dim, DIM, 10 * l + 2),
            wv: q8_0(kv_dim, DIM, 10 * l + 3),
            wo: q8_0(DIM, q_dim, 10 * l + 4),
            w_gate: q8_0(INTER, DIM, 10 * l + 5),
            w_up: q8_0(INTER, DIM, 10 * l + 6),
            w_down: q8_0(DIM, INTER, 10 * l + 7),
        })
        .collect();
    let ones = || Tensor::from_vec(vec![1.0; DIM], &[DIM]).unwrap();
    let layers = raw
        .iter()
        .map(|r| LayerWeights {
            attn_norm: ones(),
            wq: dequantize(&r.wq),
            wk: dequantize(&r.wk),
            wv: dequantize(&r.wv),
            wo: dequantize(&r.wo),
            ffn_norm: ones(),
            w_gate: dequantize(&r.w_gate),
            w_up: dequantize(&r.w_up),
            w_down: dequantize(&r.w_down),
            attn_q_norm: None,
            attn_k_norm: None,
            attn_q_bias: None,
            attn_k_bias: None,
            attn_v_bias: None,
            post_attn_norm: None,
            post_ffn_norm: None,
            moe: None,
        })
        .collect();
    let weights = ModelWeights {
        token_embedding: dequantize(&q8_0(VOCAB, DIM, 100)),
        layers,
        output_norm: ones(),
        output_weight: dequantize(&q8_0(vocab, DIM, 101)),
        rope_factors,
        graph: None,
    };
    let mut model = Model::new(config, weights);
    if raw_weights {
        model.set_raw_weights(raw);
    }
    model
}

fn gpu_model(rope_factors: Option<Vec<f32>>) -> Model {
    let gpu = pollster::block_on(WebGpuBackend::new()).expect("GPU adapter required");
    let mut model = make_model(true, rope_factors);
    model.set_backend(Box::new(gpu));
    model.upload_weights_to_gpu();
    assert!(model.backend().has_gpu_weights());
    model
}

fn prompt(len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| (i * i + 7 * i + 3) % 64).collect()
}

fn assert_close(actual: &Tensor, expected: &Tensor, what: &str) {
    let scale = expected.data().iter().fold(0.0f32, |m, v| m.max(v.abs()));
    let error = actual
        .data()
        .iter()
        .zip(expected.data())
        .map(|(a, e)| (a - e).abs())
        .fold(0.0f32, f32::max);
    eprintln!("{what}: max abs error {error:.2e}, scale {scale:.2e}");
    assert!(
        scale > 0.0 && actual.data().len() == expected.data().len(),
        "{what}"
    );
    // The KV cache is f16 where the adapter supports it.
    assert!(
        error <= 1e-2 * scale,
        "{what}: error {error}, scale {scale}"
    );
}

#[test]
#[ignore = "requires a real GPU adapter"]
fn prefill_and_following_decode_match_cpu() {
    let factors: Vec<f32> = (0..HEAD_DIM / 2).map(|i| 1.0 + (i / 8) as f32).collect();
    for rope_factors in [None, Some(factors)] {
        let mut gpu = gpu_model(rope_factors.clone());
        let mut cpu = make_model(false, rope_factors);
        for len in [1, 3, 4, 33, 65, 517] {
            gpu.reset();
            cpu.reset();
            let tokens = prompt(len);
            let actual = pollster::block_on(gpu.forward_prefill_async(&tokens));
            assert_eq!(gpu.backend().name(), "webgpu");
            assert_eq!(gpu.kv_cache().position(), len);
            assert_close(
                &actual,
                &cpu.forward_prefill(&tokens),
                &format!("prefill {len}"),
            );
            // The next token reads the K/V that prefill left on the GPU.
            let actual = pollster::block_on(gpu.try_forward_async(9, len)).unwrap();
            assert_close(
                &actual,
                &cpu.forward(9, len),
                &format!("decode after {len}"),
            );
        }
    }
}

#[test]
#[ignore = "requires a real GPU adapter"]
fn chunks_and_reused_prefixes_match_one_prefill() {
    let mut gpu = gpu_model(None);
    let mut cpu = make_model(false, None);
    let tokens = prompt(200);
    let expected = cpu.forward_prefill(&tokens);

    for chunk in [7, 64, 150] {
        gpu.reset();
        let mut logits = None;
        for part in tokens.chunks(chunk) {
            logits = Some(pollster::block_on(gpu.forward_prefill_chunk_async(part)).unwrap());
        }
        assert_close(&logits.unwrap(), &expected, &format!("chunks of {chunk}"));
    }

    // A follow-up message keeps the shared prefix, whose K/V only the GPU has.
    pollster::block_on(gpu.try_forward_async(5, 200)).unwrap();
    let mut next = tokens[..120].to_vec();
    next.extend(prompt(30));
    assert_eq!(gpu.retain_kv_prefix(&next), 120);
    let actual = gpu.forward_prefill_chunk(&next[120..]).unwrap();
    cpu.reset();
    assert_close(&actual, &cpu.forward_prefill(&next), "reused prefix");
}

#[test]
#[ignore = "requires a real GPU adapter"]
fn device_loss_falls_back_to_cpu_or_reports_a_lost_context() {
    let tokens = prompt(20);
    let expected = make_model(true, None).forward_prefill(&tokens);

    // A whole prompt can be processed again, so the caller sees no failure.
    let gpu = pollster::block_on(WebGpuBackend::new()).expect("GPU adapter required");
    let device = gpu.device().clone();
    let mut model = make_model(true, None);
    model.set_backend(Box::new(gpu));
    model.upload_weights_to_gpu();
    device.destroy();
    let actual = pollster::block_on(model.forward_prefill_async(&tokens));
    assert_eq!(model.backend().name(), "cpu");
    assert_eq!(actual.data(), expected.data());

    // A continuation cannot: its prefix was only on the lost device.
    let gpu = pollster::block_on(WebGpuBackend::new()).expect("GPU adapter required");
    let device = gpu.device().clone();
    let mut model = make_model(true, None);
    model.set_backend(Box::new(gpu));
    model.upload_weights_to_gpu();
    pollster::block_on(model.forward_prefill_chunk_async(&tokens[..10])).unwrap();
    device.destroy();
    let error = pollster::block_on(model.forward_prefill_chunk_async(&tokens[10..])).unwrap_err();
    assert!(matches!(error, ModelError::GpuContextLost(_)), "{error}");
    assert_eq!(model.backend().name(), "cpu");
    assert_eq!(model.kv_cache().position(), 0);
    assert_eq!(model.forward_prefill(&tokens).data(), expected.data());
}

#[test]
#[ignore = "requires a real GPU adapter"]
fn cpu_continuation_of_a_gpu_only_context_is_refused() {
    let mut model = gpu_model(None);
    pollster::block_on(model.forward_prefill_async(&prompt(10)));
    model.set_backend(Box::new(flare_core::model::CpuBackend));
    let error = model.forward_prefill_chunk(&prompt(5)).unwrap_err();
    assert!(matches!(error, ModelError::GpuContextLost(_)), "{error}");
    assert_eq!(model.kv_cache().position(), 0);
}

/// The packed output head, and a head too large for one dispatch dimension.
#[test]
#[ignore = "requires a real GPU adapter"]
fn packed_output_head_matches_cpu() {
    for vocab in [VOCAB, 70_000] {
        let mut cpu = make_model_with_vocab(false, None, vocab);
        let mut gpu = make_model_with_vocab(true, None, vocab);
        gpu.set_raw_output_weight(q8_0(vocab, DIM, 101));
        assert!(gpu.has_raw_output_weight());
        let backend = pollster::block_on(WebGpuBackend::new()).expect("GPU adapter required");
        gpu.set_backend(Box::new(backend));
        gpu.upload_weights_to_gpu();
        assert!(gpu.backend().has_gpu_weights());

        let tokens = prompt(9);
        assert_close(
            &gpu.forward_prefill(&tokens),
            &cpu.forward_prefill(&tokens),
            &format!("prefill, vocabulary {vocab}"),
        );
        assert_close(
            &gpu.forward(5, 9),
            &cpu.forward(5, 9),
            &format!("decode, vocabulary {vocab}"),
        );
    }
}

/// F32 and F16 models have no packed weights to upload. Their decode still reads
/// K/V from the GPU cache, which holds f16 on adapters that support it.
#[test]
#[ignore = "requires a real GPU adapter"]
fn decode_without_uploaded_weights_matches_cpu() {
    let mut cpu = make_model(false, None);
    let mut gpu = make_model(false, None);
    let backend = pollster::block_on(WebGpuBackend::new()).expect("GPU adapter required");
    gpu.set_backend(Box::new(backend));
    assert!(!gpu.backend().has_gpu_weights());
    let tokens = prompt(5);
    assert_close(
        &gpu.forward_prefill(&tokens),
        &cpu.forward_prefill(&tokens),
        "prefill",
    );
    for pos in 5..9 {
        assert_close(
            &gpu.forward(7, pos),
            &cpu.forward(7, pos),
            &format!("decode at {pos}"),
        );
    }
}
