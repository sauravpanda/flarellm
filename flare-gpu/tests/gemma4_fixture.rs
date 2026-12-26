//! The Gemma 4 fixtures on a real adapter, against the independent llama.cpp
//! references in `flare-loader/tests/fixtures/gemma4` and against the CPU.

use std::sync::Arc;

use flare_core::arch::gpu::{GpuGraph, GpuOp};
use flare_core::arch::ArchGraph;
use flare_core::error::ModelError;
use flare_core::model::{ComputeBackend, Model, ModelWeights};
use flare_core::weight_bytes::ByteSource;
use flare_gpu::WebGpuBackend;
use flare_loader::gguf::GgufFile;
use flare_loader::weights::load_model_weights_zero_copy;

const F32: &[u8] = include_bytes!("../../flare-loader/tests/fixtures/gemma4/e2b-f32.gguf");
/// The tensor formats of the official Q4_0 file.
const Q4_0: &[u8] = include_bytes!("../../flare-loader/tests/fixtures/gemma4/e2b-q4_0.gguf");
const REFERENCE: &str = include_str!("../../flare-loader/tests/fixtures/gemma4/e2b-f32.json");
/// Largest accepted logit error of the F32 model: the bound of the CPU test.
/// Every reference token wins by more than twice this.
const BOUND: f32 = 0.05;

struct Case {
    prompt: Vec<u32>,
    steps: Vec<(u32, Vec<f32>)>,
}

fn cases() -> Vec<Case> {
    let reference: serde_json::Value = serde_json::from_str(REFERENCE).unwrap();
    let step = |s: &serde_json::Value| {
        (
            serde_json::from_value(s["token"].clone()).unwrap(),
            serde_json::from_value(s["logits"].clone()).unwrap(),
        )
    };
    let cases = reference["cases"].as_array().unwrap().iter();
    let cases: Vec<Case> = cases
        .map(|c| Case {
            prompt: serde_json::from_value(c["promptIds"].clone()).unwrap(),
            steps: c["steps"].as_array().unwrap().iter().map(step).collect(),
        })
        .collect();
    assert_eq!(cases.len(), 3);
    cases
}

fn gpu() -> Box<WebGpuBackend> {
    Box::new(pollster::block_on(WebGpuBackend::new()).expect("GPU adapter required"))
}

fn weights(bytes: &'static [u8]) -> (GgufFile, ModelWeights) {
    let gguf = GgufFile::parse_header(&mut std::io::Cursor::new(bytes)).unwrap();
    let source: ByteSource = Arc::new(bytes);
    let weights = load_model_weights_zero_copy(&gguf, source).unwrap().weights;
    (gguf, weights)
}

fn load(bytes: &'static [u8], context: usize, on_gpu: bool) -> Model {
    let (gguf, weights) = weights(bytes);
    let mut config = gguf.to_model_config().unwrap();
    config.max_seq_len = context;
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
    a.iter().zip(b).fold(0.0, |m, (a, b)| {
        let error = (a - b).abs();
        assert!(!error.is_nan());
        m.max(error)
    })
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
    (0..count as u32).map(|i| (i * 29 + 3) % 128).collect()
}

#[test]
#[ignore = "requires a real GPU adapter"]
fn gemma4_prompts_and_decoding_match_llama_cpp() {
    let mut model = load(F32, 512, true);
    let mut worst = 0.0f32;
    for case in &cases() {
        for chunk in [case.prompt.len(), 7, 1] {
            model.reset();
            let mut logits = feed(&mut model, &case.prompt, chunk);
            for (step, (token, expected)) in case.steps.iter().enumerate() {
                let label = format!("prompt {}, chunk {chunk}, {step}", case.prompt.len());
                assert_eq!(argmax(&logits), *token, "{label}");
                let error = max_error(&logits, expected);
                assert!(error <= BOUND, "{label}: error {error}");
                worst = worst.max(error);
                let position = case.prompt.len() + step;
                logits = model.forward(*token, position).data().to_vec();
            }
        }
    }
    assert_on_gpu(&model);
    println!("largest logit error {worst}");
}

/// The packed fixture's reference rounds activations to 8 bits, which the GPU
/// does not do. The exact comparison is with the same weights decoded to f32.
#[test]
#[ignore = "requires a real GPU adapter"]
fn the_official_formats_match_their_decoded_weights() {
    let backend = gpu();
    let (gguf, packed) = weights(Q4_0);
    let mut arch = packed.graph.unwrap();
    arch.allocate(gguf.to_model_config().unwrap().max_seq_len);
    let prompt = &cases()[1].prompt;
    let input = arch.gpu_input(prompt).unwrap();

    let run = |graph: &GpuGraph<'_>| {
        assert!(backend.upload_graph(graph));
        backend.forward_graph_gpu(&input, 0).unwrap().unwrap()
    };
    let graph = arch.gpu_graph().unwrap();
    let actual = run(&graph);

    use flare_core::arch::gpu::GpuMatrix;
    use flare_core::model::{GpuOutputHead, WeightFormat};
    let decoded: Vec<Option<Vec<f32>>> = graph
        .matrices
        .iter()
        .map(|m| match m {
            GpuMatrix::Packed(raw) => {
                assert_eq!(raw.format, WeightFormat::Q4_0);
                Some(decode_q4_0(&raw.data))
            }
            GpuMatrix::Dense { .. } => None,
        })
        .collect();
    assert!(decoded.iter().flatten().count() > 40);
    let GpuOutputHead::Packed(head) = graph.output_head else {
        panic!("the head is packed");
    };
    assert_eq!(head.format, WeightFormat::Q8_0);
    let mut dense = arch.gpu_graph().unwrap();
    for (matrix, data) in dense.matrices.iter_mut().zip(&decoded) {
        if let Some(data) = data {
            let (rows, cols) = (matrix.rows(), matrix.cols());
            *matrix = GpuMatrix::Dense { data, rows, cols };
        }
    }
    let error = max_error(&actual, &run(&dense));
    println!("packed against decoded: {error}");
    assert!(error <= 5e-3, "{error}");
}

fn decode_q4_0(data: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(data.len() / 18 * 32);
    for block in data.as_chunks::<18>().0 {
        let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
        let weight = |nibble: u8| scale * (f32::from(nibble) - 8.0);
        out.extend(block[2..].iter().map(|b| weight(b & 15)));
        out.extend(block[2..].iter().map(|b| weight(b >> 4)));
    }
    out
}

/// Run the 40-token case in pieces of 7 on a graph that `change` edited; the
/// error of the logits after the prompt.
fn error_after(backend: &WebGpuBackend, change: impl Fn(&mut GpuGraph<'_>)) -> f32 {
    let cases = cases();
    let case = cases.iter().find(|c| c.prompt.len() == 40).unwrap();
    let (_, weights) = weights(F32);
    let mut arch: Box<dyn ArchGraph> = weights.graph.unwrap();
    arch.allocate(512);
    let mut graph = arch.gpu_graph().unwrap();
    change(&mut graph);
    assert!(backend.upload_graph(&graph));
    let mut logits = Vec::new();
    for (i, part) in case.prompt.chunks(7).enumerate() {
        let input = arch.gpu_input(part).unwrap();
        logits = backend.forward_graph_gpu(&input, 7 * i).unwrap().unwrap();
    }
    // The model applies the logit cap to what a backend returns.
    logits
        .iter_mut()
        .for_each(|l| *l = 30.0 * (*l / 30.0).tanh());
    max_error(&logits, &case.steps[0].1)
}

/// The reference must notice an error in each Gemma-specific part, otherwise
/// the match above would not show that the GPU implements it.
#[test]
#[ignore = "requires a real GPU adapter"]
fn wrong_window_scale_or_shared_keys_fail_the_reference() {
    let backend = gpu();
    assert!(error_after(&backend, |_| ()) <= BOUND);

    // Running the later layers for every token gives the same answer.
    let every_token = |graph: &mut GpuGraph<'_>| {
        let last = graph.last_token.take().unwrap();
        assert!(last.first_op < graph.ops.len());
        for op in &mut graph.ops[last.first_op..] {
            let rename = |id: &mut flare_core::arch::gpu::ScratchId| {
                for (from, to) in &last.rows {
                    if id == to {
                        *id = *from;
                    }
                }
            };
            match op {
                GpuOp::RmsNorm { input, .. } | GpuOp::MatMul { input, .. } => rename(input),
                GpuOp::Slice { input, .. } => rename(input),
                GpuOp::Add { data, .. } | GpuOp::AddScaled { data, .. } => rename(data),
                _ => {}
            }
        }
        graph.hidden = last.rows[0].0;
    };
    let error = error_after(&backend, every_token);
    assert!(error <= BOUND, "every token: {error}");

    let window = |graph: &mut GpuGraph<'_>| {
        let mut changed = 0;
        for op in &mut graph.ops {
            match op {
                GpuOp::Attention(a) if a.window == 8 => {
                    a.window = 9;
                    changed += 1;
                }
                _ => {}
            }
        }
        assert_eq!(changed, 3);
    };
    let without_scale = |graph: &mut GpuGraph<'_>| {
        for op in &mut graph.ops {
            if let GpuOp::AddScaled { scale, .. } = op {
                *scale = 1.0;
            }
        }
    };
    // The last layer attends to the wrong keys and values of its own kind.
    let other_keys = |graph: &mut GpuGraph<'_>| {
        let mut attention = graph.ops.iter_mut().filter_map(|op| match op {
            GpuOp::Attention(a) if a.window > 8 => Some(a),
            _ => None,
        });
        let first = *attention.next().unwrap();
        let last = attention.last().unwrap();
        assert_ne!(first.keys, last.keys);
        (last.keys, last.values) = (first.keys, first.values);
    };
    for (what, error) in [
        ("window of 9", error_after(&backend, window)),
        ("no output scale", error_after(&backend, without_scale)),
        ("other keys", error_after(&backend, other_keys)),
    ] {
        println!("{what}: error {error}");
        assert!(error > 2.0 * BOUND, "{what}: only {error}");
    }
}

/// More tokens than one batch, decoding past the end of the context, and
/// starting over, against the CPU.
#[test]
#[ignore = "requires a real GPU adapter"]
fn long_prompts_and_a_full_context_match_the_cpu() {
    // 1100 tokens take three batches; the sliding window wraps in its buffer.
    let prompt = ids(1100);
    let expected = feed(&mut load(F32, 2048, false), &prompt, 1100);
    let mut model = load(F32, 2048, true);
    for chunk in [1100, 600, 511] {
        model.reset();
        let error = max_error(&feed(&mut model, &prompt, chunk), &expected);
        println!("chunk {chunk}: error {error}");
        assert!(error <= BOUND, "chunk {chunk}: {error}");
    }
    assert_on_gpu(&model);

    let tokens = ids(60);
    let run = |on_gpu: bool, first: usize| {
        let mut model = load(F32, 20, on_gpu);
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
        assert!(error <= BOUND, "past the context, first {first}: {error}");
    }
}

/// The CPU graph has no state while the context is on the GPU.
#[test]
#[ignore = "requires a real GPU adapter"]
fn contexts_extend_or_start_over_and_survive_a_lost_device() {
    let prompt = ids(40);
    let expected = feed(&mut load(F32, 512, false), &prompt, 40);
    let backend = gpu();
    let device = backend.device().clone();
    let mut model = load(F32, 512, false);
    model.set_backend(backend);
    assert_on_gpu(&model);

    model.reset();
    feed(&mut model, &prompt[..25], 25);
    assert_eq!(model.retain_kv_prefix(&prompt), 25);
    let logits = feed(&mut model, &prompt[25..], 15);
    assert!(max_error(&logits, &expected) <= BOUND);
    // Anything shorter starts over.
    assert_eq!(model.retain_kv_prefix(&prompt[..30]), 0);
    feed(&mut model, &prompt[..30], 30);

    device.destroy();
    let error = model.forward_prefill_chunk(&prompt[30..]).unwrap_err();
    assert!(matches!(error, ModelError::GpuContextLost(_)), "{error}");
    assert_eq!(model.backend().name(), "cpu");
    assert_eq!(feed(&mut model, &prompt, 40), expected);
}
