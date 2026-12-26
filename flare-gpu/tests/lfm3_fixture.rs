//! The LFM3 fixture on a real adapter, against the independent llama.cpp
//! reference in `flare-loader/tests/fixtures/lfm3`.

use flare_core::arch::gpu::{GpuGraph, GpuOp};
use flare_core::arch::ArchGraph;
use flare_core::error::ModelError;
use flare_core::model::{ComputeBackend, Model, ModelWeights};
use flare_gpu::WebGpuBackend;
use flare_loader::gguf::{GgufFile, MetadataValue};
use flare_loader::weights::load_model_weights;

const F32: &[u8] = include_bytes!("../../flare-loader/tests/fixtures/lfm3/f32.gguf");
const Q8_0: &[u8] = include_bytes!("../../flare-loader/tests/fixtures/lfm3/q8_0.gguf");
const REFERENCE: &str = include_str!("../../flare-loader/tests/fixtures/lfm3/reference.json");
/// Of the Q8_0 weights without rounded activations, which the GPU does not have.
const DECODED_REFERENCE: &str =
    include_str!("../../flare-loader/tests/fixtures/lfm3/reference-decoded.json");
/// Largest accepted logit error. Wider than on the CPU, because most devices
/// keep keys and values as f16.
const BOUND: f32 = 5e-3;

struct Case {
    prompt: Vec<u32>,
    steps: Vec<(u32, Vec<f32>)>,
}

/// The four cases of `model`.
fn cases(reference: &str, model: &str) -> Vec<Case> {
    let reference: serde_json::Value = serde_json::from_str(reference).unwrap();
    let step = |s: &serde_json::Value| {
        (
            serde_json::from_value(s["token"].clone()).unwrap(),
            serde_json::from_value(s["logits"].clone()).unwrap(),
        )
    };
    let cases = reference["cases"].as_array().unwrap().iter();
    let cases: Vec<Case> = cases
        .filter(|c| c["model"] == model)
        .map(|c| Case {
            prompt: serde_json::from_value(c["prompt"].clone()).unwrap(),
            steps: c["steps"].as_array().unwrap().iter().map(step).collect(),
        })
        .collect();
    assert_eq!(cases.len(), 4);
    cases
}

fn gpu() -> Box<WebGpuBackend> {
    Box::new(pollster::block_on(WebGpuBackend::new()).expect("GPU adapter required"))
}

/// Weights and configuration for a context of `context` tokens.
fn read(bytes: &[u8], context: usize) -> (flare_core::config::ModelConfig, ModelWeights) {
    let mut reader = std::io::Cursor::new(bytes);
    let mut gguf = GgufFile::parse_header(&mut reader).unwrap();
    let length = MetadataValue::Uint32(context as u32);
    let old = gguf.metadata.insert("lfm3.context_length".into(), length);
    assert!(old.is_some());
    let weights = load_model_weights(&gguf, &mut reader).unwrap();
    (gguf.to_model_config().unwrap(), weights)
}

fn load(bytes: &[u8], context: usize, on_gpu: bool) -> Model {
    let (config, weights) = read(bytes, context);
    let mut model = Model::new(config, weights);
    if on_gpu {
        model.set_backend(gpu());
        model.upload_weights_to_gpu();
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
    (0..count as u32).map(|i| (i * 29 + 3) % 128).collect()
}

#[test]
#[ignore = "requires a real GPU adapter"]
fn lfm3_prompts_and_decoding_match_llama_cpp() {
    for (bytes, name, reference) in [
        (F32, "f32.gguf", REFERENCE),
        (Q8_0, "q8_0.gguf", DECODED_REFERENCE),
    ] {
        let mut model = load(bytes, 256, true);
        let mut worst = 0.0f32;
        for case in &cases(reference, name) {
            for chunk in [case.prompt.len(), 7, 5, 1] {
                model.reset();
                let mut logits = feed(&mut model, &case.prompt, chunk);
                for (step, (token, expected)) in case.steps.iter().enumerate() {
                    let label = format!("prompt {}, chunk {chunk}, {step}", case.prompt.len());
                    assert_eq!(argmax(&logits), *token, "{name}, {label}");
                    let error = max_error(&logits, expected);
                    assert!(error <= BOUND, "{name}, {label}: error {error}");
                    worst = worst.max(error);
                    let position = case.prompt.len() + step;
                    logits = model.forward(*token, position).data().to_vec();
                }
            }
        }
        assert_on_gpu(&model);
        println!("{name}: largest logit error {worst}");
    }
}

/// Run the first case with 70 tokens in pieces of 7 on a graph that `change`
/// edited; the error of the logits after the prompt.
fn error_after(backend: &WebGpuBackend, change: impl Fn(&mut GpuGraph<'_>)) -> f32 {
    let cases = cases(REFERENCE, "f32.gguf");
    let case = cases.iter().find(|c| c.prompt.len() == 70).unwrap();
    let (config, weights) = read(F32, 256);
    let mut arch: Box<dyn ArchGraph> = weights.graph.unwrap();
    arch.allocate(config.max_seq_len);
    let mut graph = arch.gpu_graph().unwrap();
    change(&mut graph);
    assert!(backend.upload_graph(&graph));
    let mut logits = Vec::new();
    for (i, part) in case.prompt.chunks(7).enumerate() {
        let input = arch.gpu_input(part).unwrap();
        logits = backend.forward_graph_gpu(&input, 7 * i).unwrap().unwrap();
    }
    max_error(&logits, &case.steps[0].1)
}

/// The reference must notice an error in each LFM3-specific part, otherwise the
/// match above would not show that the GPU implements it.
#[test]
#[ignore = "requires a real GPU adapter"]
fn wrong_window_gate_or_convolution_state_fails_the_reference() {
    let backend = gpu();
    assert!(error_after(&backend, |_| ()) <= BOUND);

    let window = |by: isize| {
        move |graph: &mut GpuGraph<'_>| {
            let mut changed = 0;
            for op in &mut graph.ops {
                match op {
                    GpuOp::Attention(a) if a.window == 8 => {
                        a.window = a.window.checked_add_signed(by).unwrap();
                        changed += 1;
                    }
                    _ => {}
                }
            }
            assert_eq!(changed, 2);
        }
    };
    let without_gate = |graph: &mut GpuGraph<'_>| {
        let before = graph.ops.len();
        graph
            .ops
            .retain(|op| !matches!(op, GpuOp::SigmoidGate { .. }));
        assert_eq!(before - graph.ops.len(), 4);
    };
    // Two convolutions that overwrite each other's state. Both stay right within
    // a batch.
    let shared_state = |graph: &mut GpuGraph<'_>| {
        let mut states = graph.ops.iter_mut().filter_map(|op| match op {
            GpuOp::ShortConv { state, .. } => Some(state),
            _ => None,
        });
        let first = *states.next().unwrap();
        *states.next().unwrap() = first;
    };
    for (what, error) in [
        ("window of 7", error_after(&backend, window(-1))),
        ("window of 9", error_after(&backend, window(1))),
        ("no gate", error_after(&backend, without_gate)),
        ("convolution state", error_after(&backend, shared_state)),
    ] {
        println!("{what}: error {error}");
        assert!(error > 10.0 * BOUND, "{what}: only {error}");
    }
}

/// More tokens than one batch, decoding past the end of the context, and
/// starting over, against the CPU.
#[test]
#[ignore = "requires a real GPU adapter"]
fn long_prompts_and_a_full_context_match_the_cpu() {
    // 1100 tokens take three batches; the sliding window wraps in its buffer.
    let prompt = ids(1100);
    let expected = load(F32, 2048, false)
        .forward_prefill(&prompt)
        .data()
        .to_vec();
    let mut model = load(F32, 2048, true);
    for chunk in [1100, 600, 511] {
        model.reset();
        let error = max_error(&feed(&mut model, &prompt, chunk), &expected);
        println!("chunk {chunk}: error {error}");
        assert!(error <= BOUND, "chunk {chunk}: {error}");
    }
    assert_on_gpu(&model);

    // Full batches up to the last position, then one more that evicts the first.
    let run = |on_gpu: bool| {
        let mut model = load(F32, 1100, on_gpu);
        let full = feed(&mut model, &prompt, 512);
        let evicted = model.forward(5, 1100).data().to_vec();
        assert_eq!(model.backend().name() == "webgpu", on_gpu);
        [full, evicted]
    };
    for (actual, expected) in run(true).iter().zip(&run(false)) {
        let error = max_error(actual, expected);
        assert!(error <= BOUND, "at capacity: {error}");
    }

    let tokens = ids(60);
    let run = |on_gpu: bool, context: usize, first: usize| {
        let mut model = load(F32, context, on_gpu);
        let mut logits = feed(&mut model, &tokens[..first], first);
        for (position, &token) in tokens.iter().enumerate().skip(first) {
            logits = model.forward(token, position).data().to_vec();
        }
        logits
    };
    let expected = run(false, 20, 20);
    for first in [20, 7] {
        let error = max_error(&run(true, 20, first), &expected);
        assert!(error <= BOUND, "first {first}: {error}");
    }
}

#[test]
#[ignore = "requires a real GPU adapter"]
fn a_context_continues_only_where_its_state_is() {
    let prompt = ids(40);
    let expected = load(F32, 256, false)
        .forward_prefill(&prompt)
        .data()
        .to_vec();
    let mut model = load(F32, 256, true);

    // Continuing after everything that was processed. Tokens are recorded from
    // the first reset after a backend change.
    model.reset();
    model.forward_prefill(&prompt[..25]);
    assert_eq!(model.retain_kv_prefix(&prompt), 25);
    let logits = feed(&mut model, &prompt[25..], 15);
    assert!(max_error(&logits, &expected) <= BOUND);

    // Anything shorter starts over, without a trace of the old context.
    let mut other = prompt.clone();
    other[24] ^= 1;
    assert_eq!(model.retain_kv_prefix(&other), 0);
    model.forward_prefill(&other);
    assert_eq!(model.retain_kv_prefix(&prompt), 0);
    let logits = feed(&mut model, &prompt, 40);
    assert!(max_error(&logits, &expected) <= BOUND);

    // A context that began on the CPU stays there until the next one.
    let mut model = load(F32, 256, false);
    model.forward_prefill(&prompt[..25]);
    model.set_backend(gpu());
    let logits = feed(&mut model, &prompt[25..], 15);
    assert!(max_error(&logits, &expected) <= BOUND);
    let logits = model.forward_prefill(&prompt).data().to_vec();
    assert!(max_error(&logits, &expected) <= BOUND);
    assert_on_gpu(&model);
}

/// The CPU graph has no state while the context is on the GPU, so it must never
/// continue one.
#[test]
#[ignore = "requires a real GPU adapter"]
fn device_loss_discards_the_context_instead_of_continuing_on_the_cpu() {
    let prompt = ids(40);
    let expected = load(F32, 256, false)
        .forward_prefill(&prompt)
        .data()
        .to_vec();
    for step in ["new prompt", "next chunk", "decode"] {
        let backend = gpu();
        let device = backend.device().clone();
        let mut model = load(F32, 256, false);
        model.set_backend(backend);
        assert_on_gpu(&model);
        if step != "new prompt" {
            feed(&mut model, &prompt[..30], 30);
        }
        device.destroy();
        match step {
            // Nothing is lost: the CPU runs the whole prompt.
            "new prompt" => assert_eq!(feed(&mut model, &prompt, 40), expected),
            "next chunk" => {
                let error = model.forward_prefill_chunk(&prompt[30..]).unwrap_err();
                assert!(matches!(error, ModelError::GpuContextLost(_)), "{error}");
            }
            _ => {
                let decoded = pollster::block_on(model.try_forward_async(prompt[30], 30));
                assert!(decoded.is_err());
            }
        }
        assert_eq!(model.backend().name(), "cpu", "{step}");
        if step != "new prompt" {
            assert!(model.kv_cache().is_empty(), "{step}");
        }
        model.reset();
        assert_eq!(feed(&mut model, &prompt, 40), expected, "{step}");
    }
}
