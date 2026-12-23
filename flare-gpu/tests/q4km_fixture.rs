//! The Q4_K_M fixture (Q4_K + Q6_K projections, two KV heads, Llama 3 RoPE
//! factors) prefilled and decoded on a native GPU, against the independent llama.cpp reference in
//! `flare-loader/tests/fixtures/q4km`.

use flare_core::model::Model;
use flare_gpu::WebGpuBackend;
use flare_loader::{gguf::GgufFile, weights::load_model_weights_with_raw};

const MODEL: &[u8] = include_bytes!("../../flare-loader/tests/fixtures/q4km/gqa.gguf");

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(i, _)| i as u32)
}

#[test]
#[ignore = "requires a real GPU adapter"]
fn q4km_gpu_prefill_and_decode_match_reference() {
    let gpu = pollster::block_on(WebGpuBackend::new()).expect("GPU adapter required");
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "../../flare-loader/tests/fixtures/q4km/reference.json"
    ))
    .unwrap();
    let mut reader = std::io::Cursor::new(MODEL);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let (weights, raw) = load_model_weights_with_raw(&gguf, &mut reader).unwrap();
    assert!(weights.rope_factors.is_some());
    let mut model = Model::new(gguf.to_model_config().unwrap(), weights);
    model.set_raw_weights(raw.unwrap());
    model.set_backend(Box::new(gpu));
    model.upload_weights_to_gpu();
    assert!(model.backend().has_gpu_weights());

    let mut logits = model.forward_prefill(&[2, 4, 7]);
    let mut worst = 0f32;
    // The shaders do not round activations, so this is llama.cpp's F32 run.
    for (step, expected) in reference["f32Steps"].as_array().unwrap().iter().enumerate() {
        let token = expected["token"].as_u64().unwrap() as u32;
        assert_eq!(argmax(logits.data()), token, "step {step}");
        for (actual, value) in logits
            .data()
            .iter()
            .zip(expected["logits"].as_array().unwrap())
        {
            worst = worst.max((actual - value.as_f64().unwrap() as f32).abs());
        }
        logits = model.forward(token, 3 + step);
    }
    eprintln!("max abs logit error {worst:.4}");
    assert!(worst <= 0.05, "max abs logit error {worst}");
}
