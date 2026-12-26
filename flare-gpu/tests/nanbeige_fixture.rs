//! The Nanbeige fixtures on a real adapter, against the independent llama.cpp
//! references in `flare-loader/tests/fixtures/nanbeige`.
use std::sync::Arc;

use flare_core::arch::gpu::{GpuGraph, GpuOp};
use flare_core::arch::ArchGraph;
use flare_core::config::ModelConfig;
use flare_core::model::{ComputeBackend, Model, ModelWeights};
use flare_gpu::WebGpuBackend;
use flare_loader::gguf::{GgufFile, MetadataValue};
use flare_loader::quantize::QuantFormat;
use flare_loader::weights::{load_model_weights, load_model_weights_zero_copy};
use serde_json::Value;

const GQA: &[u8] = include_bytes!("../../flare-loader/tests/fixtures/nanbeige/gqa.gguf");
const Q4KM: &[u8] = include_bytes!("../../flare-loader/tests/fixtures/nanbeige/q4km.gguf");
// Of the same weights without rounded activations, which the GPU does not have.
const GQA_REFERENCE: &str =
    include_str!("../../flare-loader/tests/fixtures/nanbeige/gqa-decoded.json");
const Q4KM_REFERENCE: &str =
    include_str!("../../flare-loader/tests/fixtures/nanbeige/q4km-decoded.json");

/// Largest accepted logit error for weights that both sides hold exactly. Wider
/// than on the CPU, because most devices keep keys and values as f16.
const BOUND: f32 = 5e-3;

fn gpu() -> Box<WebGpuBackend> {
    Box::new(pollster::block_on(WebGpuBackend::new()).expect("GPU adapter required"))
}

fn header(bytes: &[u8], loops: u32, skip: bool, context: usize) -> GgufFile {
    let mut gguf = GgufFile::parse_header(&mut std::io::Cursor::new(bytes)).unwrap();
    for (key, value) in [
        ("num_loops", MetadataValue::Uint32(loops)),
        ("skip_loop_final_norm", MetadataValue::Bool(skip)),
        ("context_length", MetadataValue::Uint32(context as u32)),
    ] {
        let old = gguf.metadata.insert(format!("nanbeige.{key}"), value);
        assert!(old.is_some());
    }
    gguf
}

fn read(bytes: &[u8], loops: u32, skip: bool, context: usize) -> (ModelConfig, ModelWeights) {
    let gguf = header(bytes, loops, skip, context);
    let weights = load_model_weights(&gguf, &mut std::io::Cursor::new(bytes)).unwrap();
    (gguf.to_model_config().unwrap(), weights)
}

/// The model with every matrix as f32, so that the CPU does not round either.
fn read_dense(bytes: &[u8], loops: u32, skip: bool, context: usize) -> (ModelConfig, ModelWeights) {
    let mut gguf = header(bytes, loops, skip, context);
    let tensors = gguf
        .load_all_tensors(&mut std::io::Cursor::new(bytes))
        .unwrap();
    let mut data: Vec<u8> = Vec::new();
    for info in &mut gguf.tensors {
        info.offset = data.len() as u64;
        info.dtype = QuantFormat::F32;
        let values = tensors[&info.name].data().iter();
        data.extend(values.flat_map(|x| x.to_le_bytes()));
    }
    gguf.tensor_data_offset = 0;
    let loaded = load_model_weights_zero_copy(&gguf, Arc::new(data)).unwrap();
    (gguf.to_model_config().unwrap(), loaded.weights)
}

fn start((config, weights): (ModelConfig, ModelWeights), on_gpu: bool) -> Model {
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

fn argmax(values: &[f32]) -> u32 {
    let best = values.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
    best.unwrap().0 as u32
}

fn max_error(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

fn feed(model: &mut Model, tokens: &[u32], chunk: usize) -> Vec<f32> {
    let mut logits = Vec::new();
    for part in tokens.chunks(chunk) {
        logits = model.forward_prefill_chunk(part).unwrap().data().to_vec();
    }
    logits
}

fn bound(reference: &Value) -> f32 {
    assert_eq!(reference["tolerance"]["relative"], 0);
    reference["tolerance"]["absolute"].as_f64().unwrap() as f32
}

fn logits(step: &Value) -> Vec<f32> {
    serde_json::from_value(step["logits"].clone()).unwrap()
}

fn prompt(case: &Value) -> Vec<u32> {
    serde_json::from_value(case["promptIds"].clone()).unwrap()
}

/// Loop settings, prompts, greedy tokens and logits of every recorded case.
#[test]
#[ignore = "requires a real GPU adapter"]
fn nanbeige_loops_and_decoding_match_llama_cpp() {
    type Read = fn(&[u8], u32, bool, usize) -> (ModelConfig, ModelWeights);
    // Loading turns the Q5_K matrices of `q4km` into Q8_0, which the reference
    // does not know: the same weights as f32 show that the graph is exact.
    for (name, bytes, reference, count, read) in [
        ("gqa", GQA, GQA_REFERENCE, 5, read as Read),
        ("q4km as f32", Q4KM, Q4KM_REFERENCE, 2, read_dense),
        ("q4km", Q4KM, Q4KM_REFERENCE, 2, read),
    ] {
        let reference: Value = serde_json::from_str(reference).unwrap();
        let bound = match name {
            "q4km as f32" => BOUND,
            _ => bound(&reference),
        };
        let cases = reference["cases"].as_array().unwrap();
        assert_eq!(cases.len(), count);
        for case in cases {
            let loops = case["numLoops"].as_u64().unwrap() as u32;
            let skip = case["skipLoopFinalNorm"].as_bool().unwrap();
            let prompt = prompt(case);
            let mut model = start(read(bytes, loops, skip, 256), true);
            let mut worst = 0.0f32;
            for chunk in [prompt.len(), 7, 1] {
                model.reset();
                let mut actual = feed(&mut model, &prompt, chunk);
                for (i, step) in case["steps"].as_array().unwrap().iter().enumerate() {
                    let label = format!("{name}, {loops} loops, skip {skip}, chunk {chunk}, {i}");
                    let token = step["token"].as_u64().unwrap() as u32;
                    assert_eq!(argmax(&actual), token, "{label}");
                    if !step["logits"].is_null() {
                        let error = max_error(&actual, &logits(step));
                        assert!(error <= bound, "{label}: error {error}");
                        worst = worst.max(error);
                    }
                    actual = model.forward(token, prompt.len() + i).data().to_vec();
                }
            }
            assert_on_gpu(&model);
            println!(
                "{name}, {loops} loops, skip {skip}, prompt {}: largest error {worst}",
                prompt.len()
            );
        }
    }
}

/// Run the 40-token prompt in pieces of 7 on a graph that `change` edited; the
/// error of the logits after the prompt.
fn error_after(backend: &WebGpuBackend, change: impl Fn(&mut GpuGraph<'_>)) -> f32 {
    let reference: Value = serde_json::from_str(GQA_REFERENCE).unwrap();
    let case = &reference["cases"][1];
    assert_eq!(case["numLoops"], 2);
    let (config, weights) = read(GQA, 2, false, 256);
    let mut arch: Box<dyn ArchGraph> = weights.graph.unwrap();
    arch.allocate(config.max_seq_len);
    let mut graph = arch.gpu_graph().unwrap();
    change(&mut graph);
    assert!(backend.upload_graph(&graph));
    let mut actual = Vec::new();
    for (i, part) in prompt(case).chunks(7).enumerate() {
        let input = arch.gpu_input(part).unwrap();
        actual = backend.forward_graph_gpu(&input, 7 * i).unwrap().unwrap();
    }
    max_error(&actual, &logits(&case["steps"][0]))
}

/// The reference must notice an error in each part that is new for Nanbeige,
/// otherwise the match above would not show that the GPU implements it.
#[test]
#[ignore = "requires a real GPU adapter"]
fn wrong_pairs_or_shared_loop_state_fails_the_reference() {
    let backend = gpu();
    let bound = bound(&serde_json::from_str(GQA_REFERENCE).unwrap());
    let correct = error_after(&backend, |_| ());
    assert!(correct <= bound, "{correct}");

    let split_halves = |graph: &mut GpuGraph<'_>| {
        let mut changed = 0;
        for op in &mut graph.ops {
            if let GpuOp::RopePairs { inv_freqs, data } = *op {
                *op = GpuOp::Rope {
                    inv_freqs,
                    data,
                    head_dim: 32,
                };
                changed += 1;
            }
        }
        assert_eq!(changed, 2 * 2 * 2);
    };
    // The second loop reads and overwrites the first one's keys and values.
    let shared_state = |graph: &mut GpuGraph<'_>| {
        let one_loop = graph.state.len() / 2;
        let mut changed = 0;
        for op in &mut graph.ops {
            let states = match op {
                GpuOp::Append { state, .. } => vec![state],
                GpuOp::Attention(a) => vec![&mut a.keys, &mut a.values],
                _ => vec![],
            };
            for state in states {
                changed += usize::from(state.0 >= one_loop);
                state.0 %= one_loop;
            }
        }
        assert_eq!(changed, 2 * 4);
    };
    for (what, error) in [
        ("split halves", error_after(&backend, split_halves)),
        ("shared state", error_after(&backend, shared_state)),
    ] {
        println!("{what}: error {error}");
        assert!(error > 10.0 * bound, "{what}: only {error}");
    }
}

/// More tokens than one batch, a full context that drops its oldest tokens,
/// and starting over, against the CPU.
#[test]
#[ignore = "requires a real GPU adapter"]
fn long_prompts_and_a_full_context_match_the_cpu() {
    let ids = |count: u32| -> Vec<u32> { (0..count).map(|i| (i * 29 + 3) % 128).collect() };
    for loops in [2, 3] {
        // 700 tokens take two batches and fill the context; ten more evict.
        let tokens = ids(710);
        let run = |on_gpu: bool, chunk: usize| {
            let mut model = start(read_dense(GQA, loops, false, 700), on_gpu);
            // Nothing of an earlier context may remain.
            feed(&mut model, &ids(30)[10..], 20);
            model.reset();
            let full = feed(&mut model, &tokens[..700], chunk);
            let mut evicted = Vec::new();
            for (position, &token) in tokens.iter().enumerate().skip(700) {
                evicted = model.forward(token, position).data().to_vec();
            }
            assert_eq!(model.backend().name() == "webgpu", on_gpu);
            [full, evicted]
        };
        let expected = run(false, 700);
        for chunk in [700, 333] {
            for (what, (actual, expected)) in ["full", "evicted"]
                .iter()
                .zip(run(true, chunk).iter().zip(&expected))
            {
                let error = max_error(actual, expected);
                println!("{loops} loops, chunk {chunk}, {what}: error {error}");
                assert!(
                    error <= BOUND,
                    "{loops} loops, chunk {chunk}, {what}: {error}"
                );
            }
        }
    }
}
