//! The browser's tensor-by-tensor loader keeps vocabulary tables packed. It must
//! give exactly the logits of the loader that decodes them to f32.
use std::{collections::HashMap, io::Cursor};

use flare_core::{config::ModelConfig, model::Model};
use flare_loader::{gguf::GgufFile, weights::*};

#[path = "support/q4_qwen3.rs"]
#[allow(dead_code)]
mod synthetic;

const FIXTURES: [(&str, &[u8]); 5] = [
    ("llama", include_bytes!("fixtures/rope/gqa.gguf")),
    ("q4km", include_bytes!("fixtures/q4km/gqa.gguf")),
    ("qwen2", include_bytes!("fixtures/qwen2/gqa.gguf")),
    ("qwen3", include_bytes!("fixtures/qwen3/gqa.gguf")),
    ("granite", include_bytes!("fixtures/granite/gqa.gguf")),
];

fn short_context(gguf: &GgufFile) -> ModelConfig {
    let mut config = gguf.to_model_config().unwrap();
    config.max_seq_len = config.max_seq_len.min(128);
    config
}

fn decoded(bytes: &[u8]) -> Model {
    let mut reader = Cursor::new(bytes);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let (weights, raw) = load_model_weights_with_raw_opt(&gguf, &mut reader, true).unwrap();
    let mut model = Model::new(short_context(&gguf), weights);
    attach_quantized_output_weight(&gguf, &mut reader, &mut model).unwrap();
    model.set_raw_weights(raw.unwrap());
    model
}

fn packed(bytes: &[u8]) -> Model {
    let gguf = GgufFile::parse_header(&mut Cursor::new(bytes)).unwrap();
    let keep = packed_tensor_set(&gguf).unwrap();
    let (mut tensors, mut raw) = (HashMap::new(), HashMap::new());
    for info in &gguf.tensors {
        let start = (gguf.tensor_data_offset + info.offset) as usize;
        let data = bytes[start..start + info.byte_size() as usize].to_vec();
        let keep = keep.contains(&info.name);
        let (tensor, weight) = GgufFile::decode_tensor_from_bytes(info, data, keep, keep).unwrap();
        tensors.insert(info.name.clone(), tensor);
        raw.extend(weight.map(|w| (info.name.clone(), w)));
    }
    assemble_packed_weights(&gguf, tensors, raw)
        .unwrap()
        .into_model(&gguf, short_context(&gguf))
        .unwrap()
}

fn check(name: &str, bytes: &[u8], prompt: &[u32]) -> bool {
    let mut new = packed(bytes);
    let mut old = decoded(bytes);
    let mut logits = old.forward_prefill(prompt);
    assert_eq!(new.forward_prefill(prompt).data(), logits.data(), "{name}");
    for pos in prompt.len()..prompt.len() + 6 {
        let token = (0..logits.data().len())
            .max_by(|&a, &b| logits.data()[a].total_cmp(&logits.data()[b]))
            .unwrap() as u32;
        logits = old.forward(token, pos);
        assert_eq!(
            new.forward(token, pos).data(),
            logits.data(),
            "{name} at {pos}"
        );
    }
    let next = prompt.len() + 6;
    assert_eq!(
        new.forward_greedy(1, next),
        old.forward_greedy(1, next),
        "{name}"
    );
    new.has_quantized_vocab_weights()
}

const PROMPT: [u32; 7] = [3, 1, 4, 1, 5, 9, 2];

#[test]
fn packed_vocabulary_gives_the_same_logits() {
    use synthetic::{Q4_0, Q4_K, Q6_K, Q8_0};
    for (name, bytes) in FIXTURES {
        assert_eq!(check(name, bytes, &PROMPT), name == "q4km", "{name}");
    }
    for embedding in [Q4_0, Q6_K] {
        let model = synthetic::model_with([Q8_0, Q8_0, Q4_K], embedding);
        assert!(check(
            &format!("embedding type {embedding}"),
            &model,
            &PROMPT
        ));
    }
}

/// A tied Q8_0 or Q4_K table is also the output projection as it is. The old
/// loader rounded it to Q8_0 again, which changes nothing for real Q8_0 files
/// but does for Q4_K and for these synthetic blocks.
#[test]
fn tied_table_is_not_rounded_again() {
    use synthetic::{Q4_K, Q8_0};
    for embedding in [Q4_K, Q8_0] {
        let bytes = synthetic::model_with([Q8_0, Q8_0, Q4_K], embedding);
        let (new, old) = (
            packed(&bytes).forward_prefill(&PROMPT),
            decoded(&bytes).forward_prefill(&PROMPT),
        );
        for (new, old) in new.data().iter().zip(old.data()) {
            assert!((new - old).abs() < 0.1, "type {embedding}: {new} vs {old}");
        }
    }
}

/// Opt-in: `PACKED_VOCAB_GGUF=model.gguf cargo test ... -- --ignored`
#[test]
#[ignore = "needs a real model"]
fn real_model_gives_the_same_logits() {
    let path = std::env::var("PACKED_VOCAB_GGUF").expect("PACKED_VOCAB_GGUF");
    assert!(check(&path, &std::fs::read(&path).unwrap(), &PROMPT));
}
