//! Real adapter regression for the GPU-resident single-submit decode path.
//! Run with `cargo test -p flarellm-gpu --test resident_decode -- --ignored`.
//!
//! The whole token forward pass is recorded into one encoder and submitted
//! once, so every per-dispatch uniform (matvec row counts, per-head attention
//! params, ...) must stay distinct until that submit. This fixture makes those
//! params differ between dispatches: Q and K/V projections have different row
//! counts, grouped-query attention maps heads to different KV heads, and the
//! sequence grows across several decode steps.
use flare_core::config::{Architecture, ModelConfig};
use flare_core::model::{
    LayerWeights, Model, ModelWeights, RawLayerWeights, RawWeight, WeightFormat,
};
use flare_core::tensor::Tensor;
use flare_gpu::WebGpuBackend;

const DIM: usize = 256;
const NUM_HEADS: usize = 4;
const NUM_KV_HEADS: usize = 2;
// 64 f32 = 256 bytes, so per-head Q/output sub-bindings meet the
// minimum storage-buffer offset alignment on every adapter.
const HEAD_DIM: usize = 64;
const INTER: usize = 512;
const VOCAB: usize = 32;
const LAYERS: usize = 2;

/// Deterministic weights that are exactly representable in f16, so the GPU
/// (f16 weights) and CPU (f32 weights) see identical values.
fn weights(n: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((state >> 24) as i32 % 9 - 4) as f32 / 64.0
        })
        .collect()
}

fn make_model() -> Model {
    let config = ModelConfig {
        architecture: Architecture::Llama,
        vocab_size: VOCAB,
        hidden_dim: DIM,
        intermediate_dim: INTER,
        num_layers: LAYERS,
        num_heads: NUM_HEADS,
        num_kv_heads: NUM_KV_HEADS,
        head_dim: HEAD_DIM,
        max_seq_len: 16,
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
    let q_dim = NUM_HEADS * HEAD_DIM;
    let kv_dim = NUM_KV_HEADS * HEAD_DIM;
    let t = |n: usize, seed: u32| Tensor::from_vec(weights(n, seed), &[n]).unwrap();
    let layers = (0..LAYERS as u32)
        .map(|l| LayerWeights {
            attn_norm: Tensor::from_vec(vec![1.0; DIM], &[DIM]).unwrap(),
            wq: t(q_dim * DIM, 10 * l + 1),
            wk: t(kv_dim * DIM, 10 * l + 2),
            wv: t(kv_dim * DIM, 10 * l + 3),
            wo: t(DIM * q_dim, 10 * l + 4),
            ffn_norm: Tensor::from_vec(vec![1.0; DIM], &[DIM]).unwrap(),
            w_gate: t(INTER * DIM, 10 * l + 5),
            w_up: t(INTER * DIM, 10 * l + 6),
            w_down: t(DIM * INTER, 10 * l + 7),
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
    let model_weights = ModelWeights {
        token_embedding: t(VOCAB * DIM, 100),
        layers,
        output_norm: Tensor::from_vec(vec![1.0; DIM], &[DIM]).unwrap(),
        output_weight: t(VOCAB * DIM, 101),
        rope_factors: None,
        graph: None,
    };
    Model::new(config, model_weights)
}

fn resident_model(gpu: WebGpuBackend, mut model: Model) -> Model {
    let raw = |t: &Tensor, cols: usize| RawWeight {
        data: t
            .data()
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect(),
        format: WeightFormat::F16,
        num_rows: t.numel() / cols,
        blocks_per_row: cols,
    };
    let raw_layers = model
        .weights()
        .layers
        .iter()
        .map(|l| RawLayerWeights {
            wq: raw(&l.wq, DIM),
            wk: raw(&l.wk, DIM),
            wv: raw(&l.wv, DIM),
            wo: raw(&l.wo, NUM_HEADS * HEAD_DIM),
            w_gate: raw(&l.w_gate, DIM),
            w_up: raw(&l.w_up, DIM),
            w_down: raw(&l.w_down, INTER),
        })
        .collect();
    model.set_raw_weights(raw_layers);
    model.set_backend(Box::new(gpu));
    model.upload_weights_to_gpu();
    model
}

#[test]
#[ignore = "requires a real GPU adapter"]
fn single_submit_decode_matches_cpu_across_heads_layers_and_steps() {
    let gpu = pollster::block_on(WebGpuBackend::new()).expect("GPU adapter required");
    let mut gpu_model = resident_model(gpu, make_model());
    let mut cpu_model = make_model();

    for (pos, &token) in [3u32, 17, 5, 29, 11].iter().enumerate() {
        let actual =
            pollster::block_on(gpu_model.try_forward_async(token, pos)).expect("GPU decode failed");
        assert_eq!(
            gpu_model.backend().name(),
            "webgpu",
            "decode must stay on the GPU-resident path"
        );
        let expected = cpu_model.forward(token, pos);
        let max_err = actual
            .data()
            .iter()
            .zip(expected.data())
            .map(|(a, e)| (a - e).abs())
            .fold(0.0f32, f32::max);
        let scale = expected
            .data()
            .iter()
            .fold(0.0f32, |m, v| m.max(v.abs()))
            .max(1.0);
        assert!(
            // Observed precision floor is ~0.3% of the logit scale; a wrong
            // per-dispatch param (e.g. KV-head mapping) gives ~100%.
            max_err <= 1e-2 * scale,
            "pos {pos}: GPU logits diverge from CPU (max abs err {max_err}, scale {scale})\n\
             gpu: {:?}\ncpu: {:?}",
            &actual.data()[..8],
            &expected.data()[..8],
        );
    }
}
