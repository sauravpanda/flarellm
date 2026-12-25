//! The Qwen3 fixture (per-head Q/K norms, heads wider than the hidden size,
//! tied output) on a real adapter, against the independent llama.cpp
//! reference in `flare-loader/tests/fixtures/qwen3`.

use flare_core::model::Model;
use flare_gpu::WebGpuBackend;
use flare_loader::{gguf::GgufFile, weights::load_model_weights_with_raw};

const MODEL: &[u8] = include_bytes!("../../flare-loader/tests/fixtures/qwen3/gqa.gguf");

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}

fn check(resident: bool) {
    let gpu = pollster::block_on(WebGpuBackend::new()).expect("GPU adapter required");
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../flare-loader/tests/fixtures/qwen3/reference.json"
    ))
    .unwrap();
    let mut reader = std::io::Cursor::new(MODEL);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let (weights, raw) = load_model_weights_with_raw(&gguf, &mut reader).unwrap();
    let mut model = Model::new(gguf.to_model_config().unwrap(), weights);
    model.set_raw_weights(raw.unwrap());
    model.set_backend(Box::new(gpu));
    if resident {
        model.upload_weights_to_gpu();
    }
    assert_eq!(model.backend().name(), "webgpu");
    assert_eq!(model.backend().has_gpu_weights(), resident);

    let prompt: Vec<u32> = serde_json::from_value(reference["promptIds"].clone()).unwrap();
    let mut logits = model.forward_prefill(&prompt);
    for (step, expected) in reference["steps"].as_array().unwrap().iter().enumerate() {
        let token = expected["token"].as_u64().unwrap() as u32;
        assert_eq!(argmax(logits.data()), token, "step {step}");
        for (i, (actual, value)) in logits
            .data()
            .iter()
            .zip(expected["logits"].as_array().unwrap())
            .enumerate()
        {
            let value = value.as_f64().unwrap() as f32;
            assert!(
                (actual - value).abs() <= 0.04 + 0.002 * value.abs(),
                "step {step} logit {i}: {actual} vs {value}"
            );
        }
        logits = model.forward(token, prompt.len() + step);
    }
    // A failed submission would have moved the model to the CPU.
    assert_eq!(model.backend().name(), "webgpu");
}

#[test]
#[ignore = "requires a real GPU adapter"]
fn qwen3_resident_forward_matches_reference() {
    check(true);
}

#[test]
#[ignore = "requires a real GPU adapter"]
fn qwen3_per_operation_forward_matches_reference() {
    check(false);
}
