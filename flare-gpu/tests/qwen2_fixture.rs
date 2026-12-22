//! The Qwen2 fixture (Q/K/V biases, tied output) given a GPU backend, against
//! the independent llama.cpp reference in `flare-loader/tests/fixtures/qwen2`.
//! GPU paths do not apply attention biases (on the GPU this fixture's first
//! greedy token was wrong), so `set_backend` must keep the CPU backend.

use flare_core::model::Model;
use flare_gpu::WebGpuBackend;
use flare_loader::{gguf::GgufFile, weights::load_model_weights_with_raw};

const MODEL: &[u8] = include_bytes!("../../flare-loader/tests/fixtures/qwen2/gqa.gguf");

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}

#[test]
#[ignore = "requires a real GPU adapter"]
fn qwen2_gpu_request_keeps_cpu_and_matches_reference() {
    let gpu = pollster::block_on(WebGpuBackend::new()).expect("GPU adapter required");
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../flare-loader/tests/fixtures/qwen2/reference.json"
    ))
    .unwrap();
    let mut reader = std::io::Cursor::new(MODEL);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let (weights, raw) = load_model_weights_with_raw(&gguf, &mut reader).unwrap();
    let mut model = Model::new(gguf.to_model_config().unwrap(), weights);
    model.set_raw_weights(raw.unwrap());
    assert!(model.has_attention_biases());
    model.set_backend(Box::new(gpu));
    model.upload_weights_to_gpu();

    let mut logits = model.forward_prefill(&[2, 4, 7]);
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
        logits = model.forward(token, 3 + step);
    }
}
