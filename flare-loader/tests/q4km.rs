//! Q4_K_M (Q4_K + Q6_K) Llama models against independent llama.cpp references,
//! on every load path. See `fixtures/q4km/README.md`.
use flare_core::{
    chat::{ChatMessage, ChatTemplate},
    model::{Model, WeightFormat},
};
use flare_loader::{gguf::GgufFile, quantize::QuantFormat, weights::*};
use std::{collections::HashMap, io::Cursor, path::Path, sync::Arc};

const MODEL: &[u8] = include_bytes!("fixtures/q4km/gqa.gguf");

fn json(text: &str) -> serde_json::Value {
    serde_json::from_str(text).unwrap()
}

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32
}

/// Replays `prompt` and the reference's greedy tokens. Every recorded logit
/// must meet the bound and every greedy token must be equal. Returns the
/// largest absolute error of the first step and of all steps.
fn compare(
    model: &mut Model,
    label: &str,
    prompt: &serde_json::Value,
    steps: &serde_json::Value,
    tolerance: &serde_json::Value,
) -> (f32, f32) {
    let bound = |key: &str| tolerance[key].as_f64().unwrap() as f32;
    let (absolute, relative) = (bound("absolute"), bound("relative"));
    let prompt: Vec<u32> = serde_json::from_value(prompt.clone()).unwrap();
    let steps = steps.as_array().unwrap();
    model.reset();
    let mut logits = model.forward_prefill(&prompt);
    let (mut first, mut worst) = (0f32, 0f32);
    for (step, expected) in steps.iter().enumerate() {
        let indices = expected["logitIndices"].as_array();
        for (i, value) in expected["logits"].as_array().unwrap().iter().enumerate() {
            let index = indices.map_or(i, |v| v[i].as_u64().unwrap() as usize);
            let (actual, value) = (logits.data()[index], value.as_f64().unwrap() as f32);
            let error = (actual - value).abs();
            assert!(
                error <= absolute + relative * value.abs(),
                "{label} step {step} logit {index}: {actual} vs {value}"
            );
            worst = worst.max(error);
        }
        if step == 0 {
            first = worst;
        }
        let token = expected["token"].as_u64().unwrap() as u32;
        assert_eq!(argmax(logits.data()), token, "{label} step {step}");
        if step + 1 < steps.len() {
            logits = model.forward(token, prompt.len() + step);
        }
    }
    (first, worst)
}

/// Memory-mapped loader of the native engine: every matrix stays packed.
fn zero_copy_model(gguf: &GgufFile, source: flare_core::model::ByteSource, ctx: usize) -> Model {
    let mut config = gguf.to_model_config().unwrap();
    config.max_seq_len = ctx;
    let loaded = load_model_weights_zero_copy(gguf, source).unwrap();
    let mut model = Model::new(config, loaded.weights);
    model.set_raw_weights(loaded.raw_layers.expect("packed layers"));
    model
        .set_quantized_token_embedding(loaded.token_embedding.expect("packed embedding"))
        .unwrap();
    model
        .set_quantized_output_weight(loaded.output.expect("tied output"))
        .unwrap();
    model
}

#[test]
fn fixture_has_the_q4_k_m_mix() {
    let gguf = GgufFile::parse_header(&mut Cursor::new(MODEL)).unwrap();
    let count = |dtype| gguf.tensors.iter().filter(|t| t.dtype == dtype).count();
    assert_eq!(count(QuantFormat::Q4K), 12);
    assert_eq!(count(QuantFormat::Q6K), 3);
    assert_eq!(count(QuantFormat::F32), gguf.tensors.len() - 15);
}

#[test]
fn every_load_path_matches_the_independent_reference() {
    let reference = json(include_str!("fixtures/q4km/reference.json"));
    let mut reader = Cursor::new(MODEL);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let config = || gguf.to_model_config().unwrap();
    let mut models = Vec::new();

    let weights = load_model_weights(&gguf, &mut reader).unwrap();
    models.push(("f32", Model::new(config(), weights)));
    // `true` is the browser's bulk path: no f32 copy of the projections.
    for (label, skip_f32) in [("raw", false), ("raw, f32 skipped", true)] {
        let (weights, raw) = load_model_weights_with_raw_opt(&gguf, &mut reader, skip_f32).unwrap();
        let raw = raw.expect("Q4_K and Q6_K both have packed kernels");
        assert_eq!(raw[0].wq.format, WeightFormat::Q4K);
        assert_eq!(raw[0].wv.format, WeightFormat::Q6K);
        assert_eq!(raw[1].wv.format, WeightFormat::Q4K);
        let mut model = Model::new(config(), weights);
        model.set_raw_weights(raw);
        models.push((label, model));
    }
    let (mut tensors, mut raw_map) = (HashMap::new(), HashMap::new());
    for info in &gguf.tensors {
        let start = (gguf.tensor_data_offset + info.offset) as usize;
        let bytes = &MODEL[start..start + info.byte_size() as usize];
        let (tensor, raw) = GgufFile::decode_tensor_from_bytes(info, bytes, true, false).unwrap();
        tensors.insert(info.name.clone(), tensor);
        if let Some(raw) = raw {
            raw_map.insert(info.name.clone(), raw);
        }
    }
    let (weights, raw) = assemble_model_weights_from_maps(&gguf, tensors, raw_map).unwrap();
    let mut model = Model::new(config(), weights);
    model.set_raw_weights(raw.unwrap());
    models.push(("chunked", model));
    models.push((
        "zero-copy",
        zero_copy_model(&gguf, Arc::new(MODEL.to_vec()), 256),
    ));

    // The dequantized model meets llama.cpp's F32 run of the same weights at the
    // tight bound of the other fixtures. Packed kernels round activations, as
    // llama.cpp's own Q4_K_M run does.
    for (label, model) in &mut models {
        let (steps, tolerance) = if *label == "f32" {
            (&reference["f32Steps"], &reference["f32Tolerance"])
        } else {
            (&reference["steps"], &reference["tolerance"])
        };
        let (first, worst) = compare(model, label, &reference["promptIds"], steps, tolerance);
        eprintln!("{label}: max abs logit error {first:.4} first token, {worst:.4} all steps");
    }
}

#[test]
#[should_panic(expected = "unscaled step 0 logit")]
fn ignoring_the_rope_factors_fails_the_reference() {
    let reference = json(include_str!("fixtures/q4km/reference.json"));
    let mut reader = Cursor::new(MODEL);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let mut weights = load_model_weights(&gguf, &mut reader).unwrap();
    assert_eq!(weights.rope_factors.take().unwrap().len(), 32);
    let mut model = Model::new(gguf.to_model_config().unwrap(), weights);
    compare(
        &mut model,
        "unscaled",
        &reference["promptIds"],
        &reference["f32Steps"],
        &reference["f32Tolerance"],
    );
}

#[test]
fn malformed_rope_factors_are_rejected() {
    let gguf = GgufFile::parse_header(&mut Cursor::new(MODEL)).unwrap();
    let info = gguf.find_tensor("rope_freqs.weight").unwrap();
    let start = (gguf.tensor_data_offset + info.offset) as usize;
    for bad in [0f32, -1.0, f32::NAN, f32::INFINITY] {
        let mut file = MODEL.to_vec();
        file[start..start + 4].copy_from_slice(&bad.to_le_bytes());
        assert!(
            load_model_weights(&gguf, &mut Cursor::new(file)).is_err(),
            "{bad}"
        );
    }
}

#[test]
fn llama3_template_renders_the_reference_prompts() {
    for text in [
        include_str!("fixtures/q4km/real-q4_k_m.json"),
        include_str!("fixtures/q4km/real-q8_0.json"),
    ] {
        for case in json(text)["cases"].as_array().unwrap() {
            let messages: Vec<ChatMessage> =
                serde_json::from_value(case["messages"].clone()).unwrap();
            assert_eq!(
                ChatTemplate::Llama3.apply(&messages),
                case["prompt"].as_str().unwrap()
            );
        }
    }
}

fn check_real_model(path: &str, reference: &str) {
    let reference = json(reference);
    let mut worst = 0f32;
    for zero_copy in [true, false] {
        let mut model = if zero_copy {
            let (gguf, source) = flare_loader::mmap::open_gguf(path).unwrap();
            zero_copy_model(&gguf, source, 256)
        } else {
            let mut reader = std::io::BufReader::new(std::fs::File::open(path).unwrap());
            let gguf = GgufFile::parse_header(&mut reader).unwrap();
            let mut config = gguf.to_model_config().unwrap();
            config.max_seq_len = 256;
            let (weights, raw) = load_model_weights_with_raw_opt(&gguf, &mut reader, true).unwrap();
            let mut model = Model::new(config, weights);
            model.set_raw_weights(raw.unwrap());
            model
        };
        for case in reference["cases"].as_array().unwrap() {
            let (first, all) = compare(
                &mut model,
                case["messages"][0]["content"].as_str().unwrap(),
                &case["promptIds"],
                &case["steps"],
                &reference["tolerance"],
            );
            worst = worst.max(all);
            eprintln!(
                "zero_copy={zero_copy} {} tokens, max abs logit error {first:.4} first token, {all:.4} all steps",
                case["steps"].as_array().unwrap().len()
            );
        }
    }
    eprintln!("{}: worst {worst:.4}", Path::new(path).display());
}

#[test]
#[ignore = "requires the pinned public 808 MB Llama-3.2-1B-Instruct Q4_K_M model; set LLAMA32_Q4KM_GGUF"]
fn real_llama32_q4km_reference() {
    let path = std::env::var("LLAMA32_Q4KM_GGUF").expect("LLAMA32_Q4KM_GGUF");
    check_real_model(&path, include_str!("fixtures/q4km/real-q4_k_m.json"));
}

#[test]
#[ignore = "requires the pinned public 1.3 GB Llama-3.2-1B-Instruct Q8_0 model; set LLAMA32_Q8_GGUF"]
fn real_llama32_q8_reference() {
    let path = std::env::var("LLAMA32_Q8_GGUF").expect("LLAMA32_Q8_GGUF");
    check_real_model(&path, include_str!("fixtures/q4km/real-q8_0.json"));
}
