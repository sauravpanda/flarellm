//! The Qwen3.5 fixture on a real adapter, against the independent llama.cpp
//! reference in `flare-loader/tests/fixtures/qwen35` and against the CPU.

use flare_core::arch::gpu::{GpuGraph, GpuOp};
use flare_core::arch::qwen35::{
    FullAttention, LayerKind, LinearAttention, Matrix, Mixer, Qwen35Config, Qwen35Layer,
    Qwen35Model, Qwen35Weights,
};
use flare_core::arch::ArchGraph;
use flare_core::model::{ComputeBackend, Model, ModelWeights};
use flare_gpu::WebGpuBackend;
use flare_loader::gguf::{GgufFile, MetadataValue};
use flare_loader::quantize::QuantFormat;
use flare_loader::weights::load_model_weights;

const MODEL: &[u8] = include_bytes!("../../flare-loader/tests/fixtures/qwen35/hybrid.gguf");
const REFERENCE: &str = include_str!("../../flare-loader/tests/fixtures/qwen35/reference.json");
/// Largest accepted logit error. Wider than on the CPU, because most devices
/// keep keys and values as f16.
const BOUND: f32 = 5e-3;

/// The prompt and the greedy steps of the F32 run: the same weights as the Q8_0
/// file, without the activation rounding that the GPU does not have either.
fn reference() -> (Vec<u32>, Vec<(u32, Vec<f32>)>) {
    let reference: serde_json::Value = serde_json::from_str(REFERENCE).unwrap();
    let step = |s: &serde_json::Value| {
        (
            serde_json::from_value(s["token"].clone()).unwrap(),
            serde_json::from_value(s["logits"].clone()).unwrap(),
        )
    };
    let steps = reference["f32"]["steps"].as_array().unwrap();
    let steps: Vec<_> = steps.iter().map(step).collect();
    assert_eq!(steps.len(), 16);
    let prompt = serde_json::from_value(reference["promptIds"].clone()).unwrap();
    (prompt, steps)
}

fn gpu() -> Box<WebGpuBackend> {
    Box::new(pollster::block_on(WebGpuBackend::new()).expect("GPU adapter required"))
}

/// Weights and configuration for a context of `context` tokens, from the file's
/// Q8_0 matrices or from the same values as F32.
fn read(context: usize, dense: bool) -> (flare_core::config::ModelConfig, ModelWeights) {
    let mut reader = std::io::Cursor::new(MODEL.to_vec());
    let mut gguf = GgufFile::parse_header(&mut reader).unwrap();
    let length = MetadataValue::Uint32(context as u32);
    let old = gguf.metadata.insert("qwen35.context_length".into(), length);
    assert!(old.is_some());
    if dense {
        let mut bytes = Vec::new();
        let mut tensors = gguf.tensors.clone();
        for info in &mut tensors {
            let tensor = gguf.read_tensor_data(&mut reader, info).unwrap();
            info.dtype = QuantFormat::F32;
            info.offset = bytes.len() as u64;
            bytes.extend(tensor.data().iter().flat_map(|v| v.to_le_bytes()));
        }
        gguf.tensors = tensors;
        gguf.tensor_data_offset = 0;
        reader = std::io::Cursor::new(bytes);
    }
    let weights = load_model_weights(&gguf, &mut reader).unwrap();
    (gguf.to_model_config().unwrap(), weights)
}

/// On the CPU always as F32, to compare without activation rounding.
fn load(context: usize, on_gpu: bool, dense: bool) -> Model {
    let (config, weights) = read(context, dense || !on_gpu);
    let mut model = Model::new(config, weights);
    if on_gpu {
        model.set_backend(gpu());
        assert_on_gpu(&model);
    }
    model
}

fn assert_on_gpu(model: &Model) {
    // A refused graph or a failed submission moves the model to the CPU.
    assert_eq!(model.backend().name(), "webgpu");
    assert!(model.backend().has_gpu_weights());
}

fn max_error(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    assert!(a.iter().all(|v| v.is_finite()));
    a.iter().zip(b).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

fn argmax(values: &[f32]) -> u32 {
    let best = values.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
    best.unwrap().0 as u32
}

fn feed(model: &mut Model, tokens: &[u32], chunk: usize) -> Vec<f32> {
    let mut logits = Vec::new();
    for part in tokens.chunks(chunk) {
        logits = model.forward_prefill_chunk(part).unwrap().data().to_vec();
    }
    logits
}

fn ids(count: usize) -> Vec<u32> {
    (0..count as u32).map(|i| (i * 29 + i / 7) % 128).collect()
}

#[test]
#[ignore = "requires a real GPU adapter"]
fn qwen35_prompts_and_decoding_match_llama_cpp() {
    let (prompt, steps) = reference();
    for dense in [false, true] {
        let mut model = load(256, true, dense);
        let mut worst = 0.0f32;
        // Every run but the first starts on the state that the previous one left.
        for chunk in [prompt.len(), 7, 2, 1] {
            model.reset();
            let mut logits = feed(&mut model, &prompt, chunk);
            for (step, (token, expected)) in steps.iter().enumerate() {
                let label = format!("dense {dense}, chunk {chunk}, step {step}");
                assert_eq!(argmax(&logits), *token, "{label}");
                let error = max_error(&logits, expected);
                assert!(error <= BOUND, "{label}: error {error}");
                worst = worst.max(error);
                let position = prompt.len() + step;
                logits = model.forward(*token, position).data().to_vec();
            }
        }
        assert_on_gpu(&model);
        println!("dense {dense}: largest logit error {worst}");
    }
}

/// Rounding errors in recurrent state could grow with every token.
#[test]
#[ignore = "requires a real GPU adapter"]
fn long_prompts_and_hundreds_of_decoded_tokens_match_the_cpu() {
    const PROMPT: usize = 1100;
    const DECODED: usize = 500;
    let tokens = ids(PROMPT + DECODED);
    let mut cpu = load(2048, false, true);
    let mut expected = vec![feed(&mut cpu, &tokens[..PROMPT], 256)];
    for (i, &token) in tokens.iter().enumerate().skip(PROMPT) {
        expected.push(cpu.forward(token, i).data().to_vec());
    }

    let mut model = load(2048, true, false);
    // 1100 tokens take three batches at once.
    for chunk in [600, 511, 37, PROMPT] {
        model.reset();
        let error = max_error(&feed(&mut model, &tokens[..PROMPT], chunk), &expected[0]);
        println!("chunk {chunk}: error {error}");
        assert!(error <= BOUND, "chunk {chunk}: {error}");
    }
    let mut worst = [0.0f32; 2];
    for (i, &token) in tokens.iter().enumerate().skip(PROMPT) {
        let step = i - PROMPT;
        let logits = model.forward(token, i).data().to_vec();
        let error = max_error(&logits, &expected[step + 1]);
        assert!(error <= BOUND, "decoded token {step}: {error}");
        let half = &mut worst[2 * step / DECODED];
        *half = half.max(error);
    }
    assert_on_gpu(&model);
    println!("largest error in each half of {DECODED} decoded tokens: {worst:?}");
}

/// Attention drops the oldest token for each new one; the recurrent state goes on.
#[test]
#[ignore = "requires a real GPU adapter"]
fn decoding_past_the_context_matches_the_cpu() {
    let tokens = ids(60);
    let run = |on_gpu: bool, first: usize| {
        let mut model = load(20, on_gpu, false);
        let mut logits = feed(&mut model, &tokens[..first], first);
        for (position, &token) in tokens.iter().enumerate().skip(first) {
            logits = model.forward(token, position).data().to_vec();
        }
        assert_eq!(model.backend().name() == "webgpu", on_gpu);
        logits
    };
    let expected = run(false, 20);
    for first in [20, 7] {
        let error = max_error(&run(true, first), &expected);
        assert!(error <= BOUND, "first {first}: {error}");
    }
}

/// Run the reference prompt in pieces of `chunk` and its decoded tokens on a graph
/// that `change` edited; the largest logit error.
fn error_after(backend: &WebGpuBackend, chunk: usize, change: impl Fn(&mut GpuGraph<'_>)) -> f32 {
    let (prompt, steps) = reference();
    let (config, weights) = read(256, true);
    let mut arch: Box<dyn ArchGraph> = weights.graph.unwrap();
    arch.allocate(config.max_seq_len);
    let mut graph = arch.gpu_graph().unwrap();
    change(&mut graph);
    assert!(backend.upload_graph(&graph));
    let run = |tokens: &[u32], start: usize| {
        let input = arch.gpu_input(tokens).unwrap();
        backend.forward_graph_gpu(&input, start).unwrap().unwrap()
    };
    let mut logits = Vec::new();
    for (i, part) in prompt.chunks(chunk).enumerate() {
        logits = run(part, chunk * i);
    }
    let mut worst = 0.0f32;
    for (step, (token, expected)) in steps.iter().enumerate() {
        worst = worst.max(max_error(&logits, expected));
        logits = run(&[*token], prompt.len() + step);
    }
    worst
}

/// The reference must notice an error in each Qwen3.5-specific part, otherwise the
/// match above would not show that the GPU implements it.
#[test]
#[ignore = "requires a real GPU adapter"]
fn wrong_state_gate_or_rotation_fails_the_reference() {
    let backend = gpu();
    assert!(error_after(&backend, 7, |_| ()) <= BOUND);

    // Two layers that overwrite each other's state.
    let shared_recurrence = |graph: &mut GpuGraph<'_>| {
        let mut states = graph.ops.iter_mut().filter_map(|op| match op {
            GpuOp::GatedDeltaNet(net) => Some(&mut net.state),
            _ => None,
        });
        let first = *states.next().unwrap();
        *states.next().unwrap() = first;
    };
    let shared_convolution = |graph: &mut GpuGraph<'_>| {
        let mut states = graph.ops.iter_mut().filter_map(|op| match op {
            GpuOp::CausalConv { state, .. } => Some(state),
            _ => None,
        });
        let first = *states.next().unwrap();
        *states.next().unwrap() = first;
    };
    let without_gate = |graph: &mut GpuGraph<'_>| {
        let gate = |op: &GpuOp| matches!(op, GpuOp::SigmoidGate { .. });
        assert_eq!(graph.ops.iter().filter(|op| gate(op)).count(), 1);
        graph.ops.retain(|op| !gate(op));
    };
    let without_rotation = |graph: &mut GpuGraph<'_>| {
        let rope = |op: &GpuOp| matches!(op, GpuOp::Rope { .. });
        assert_eq!(graph.ops.iter().filter(|op| rope(op)).count(), 2);
        graph.ops.retain(|op| !rope(op));
    };
    for (what, error) in [
        (
            "recurrent state",
            error_after(&backend, 7, shared_recurrence),
        ),
        (
            "convolution state",
            error_after(&backend, 7, shared_convolution),
        ),
        ("no gate", error_after(&backend, 7, without_gate)),
        ("no rotation", error_after(&backend, 7, without_rotation)),
    ] {
        println!("{what}: error {error}");
        assert!(error > 10.0 * BOUND, "{what}: only {error}");
    }
}

/// Heads as wide as in the released models (the fixture has 32), random weights.
#[test]
#[ignore = "requires a real GPU adapter"]
fn heads_of_128_and_256_match_the_cpu() {
    let backend = gpu();
    for state_dim in [128, 256] {
        let config = Qwen35Config {
            vocab_size: 128,
            hidden_dim: 64,
            intermediate_dim: 96,
            layers: vec![LayerKind::Linear, LayerKind::Full, LayerKind::Linear],
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 256,
            rope_dim: 64,
            rope_theta: 1e7,
            rms_norm_eps: 1e-6,
            max_seq_len: 512,
            conv_kernel: 4,
            state_dim,
            key_heads: 2,
            value_heads: 4,
        };
        let mut cpu = random_model(config.clone());
        let mut arch = random_model(config);
        cpu.allocate(512);
        arch.allocate(512);
        assert!(backend.upload_graph(&arch.gpu_graph().unwrap()));
        let tokens = ids(150);
        let mut start = 0;
        for part in [100, 30, 1, 1, 18] {
            let part = &tokens[start..start + part];
            let expected = cpu.forward(part, start);
            let input = arch.gpu_input(part).unwrap();
            let logits = backend.forward_graph_gpu(&input, start).unwrap().unwrap();
            let error = max_error(&logits, &expected);
            let largest = expected.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            println!("width {state_dim}, position {start}: error {error} of {largest}");
            assert!(largest > 0.5, "the logits must not vanish: {largest}");
            assert!(
                error <= BOUND,
                "width {state_dim}, position {start}: {error}"
            );
            start += part.len();
        }
    }
}

fn random_model(c: Qwen35Config) -> Qwen35Model {
    let mut seed = 1u32;
    let mut random = |count: usize, scale: f32| -> Vec<f32> {
        let mut next = || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((seed >> 8) as f32 / (1 << 23) as f32 - 1.0) * scale
        };
        (0..count).map(|_| next()).collect()
    };
    let mut matrix = |rows: usize, cols: usize| Matrix::Dense {
        data: random(rows * cols, 1.7 / (cols as f32).sqrt()),
        rows,
        cols,
    };
    let (dim, q_dim) = (c.hidden_dim, c.num_heads * c.head_dim);
    let kv_dim = c.num_kv_heads * c.head_dim;
    let layers = c.layers.iter().map(|kind| Qwen35Layer {
        input_norm: vec![1.0; dim],
        mixer: match kind {
            LayerKind::Linear => Mixer::Linear(LinearAttention {
                qkv: matrix(c.conv_dim(), dim),
                gate: matrix(c.inner_dim(), dim),
                conv: (0..c.conv_dim() * c.conv_kernel)
                    .map(|i| 0.8 - 0.3 * (i % 7) as f32)
                    .collect(),
                a: (0..c.value_heads).map(|h| -0.1 * (h + 1) as f32).collect(),
                dt: (0..c.value_heads).map(|h| -2.0 * h as f32).collect(),
                alpha: matrix(c.value_heads, dim),
                beta: matrix(c.value_heads, dim),
                norm: vec![1.0; c.state_dim],
                output: matrix(dim, c.inner_dim()),
            }),
            LayerKind::Full => Mixer::Full(FullAttention {
                query_gate: matrix(2 * q_dim, dim),
                key: matrix(kv_dim, dim),
                value: matrix(kv_dim, dim),
                query_norm: vec![1.0; c.head_dim],
                key_norm: vec![1.0; c.head_dim],
                output: matrix(dim, q_dim),
            }),
        },
        post_norm: vec![1.0; dim],
        ffn_gate: matrix(c.intermediate_dim, dim),
        ffn_up: matrix(c.intermediate_dim, dim),
        ffn_down: matrix(dim, c.intermediate_dim),
    });
    let layers = layers.collect();
    let weights = Qwen35Weights {
        token_embedding: matrix(c.vocab_size, dim),
        layers,
        output_norm: vec![1.0; dim],
        output: None,
    };
    Qwen35Model::new(c, weights).unwrap()
}

/// The first run finds new buffers, the last one what another context left.
#[test]
#[ignore = "requires a real GPU adapter"]
fn a_new_context_starts_from_zero_state() {
    let (_, weights) = read(256, false);
    let mut arch: Box<dyn ArchGraph> = weights.graph.unwrap();
    arch.allocate(256);
    let backend = gpu();
    assert!(backend.upload_graph(&arch.gpu_graph().unwrap()));
    let prompt = ids(40);
    let run = |tokens: &[u32], start: usize| {
        let input = arch.gpu_input(tokens).unwrap();
        backend.forward_graph_gpu(&input, start).unwrap().unwrap()
    };
    let expected = run(&prompt, 0);
    run(&ids(200)[100..], 0);
    assert_eq!(run(&prompt, 0), expected);
}

#[test]
#[ignore = "requires a real GPU adapter"]
fn a_context_is_extended_or_started_over() {
    let prompt = ids(40);
    let expected = feed(&mut load(256, false, true), &prompt, 40);
    let mut model = load(256, true, false);
    model.reset();
    model.forward_prefill(&prompt[..25]);
    assert_eq!(model.retain_kv_prefix(&prompt), 25);
    let logits = feed(&mut model, &prompt[25..], 15);
    assert!(max_error(&logits, &expected) <= BOUND);

    // Recurrent state cannot go back, not even by one token.
    let mut other = prompt.clone();
    other[39] ^= 1;
    assert_eq!(model.retain_kv_prefix(&other), 0);
    let logits = feed(&mut model, &prompt, 40);
    assert!(max_error(&logits, &expected) <= BOUND);
    assert_on_gpu(&model);
}
