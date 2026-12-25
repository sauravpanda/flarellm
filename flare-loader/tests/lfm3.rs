//! LFM3 against independent llama.cpp references. See `fixtures/lfm3/README.md`.
use flare_core::{
    arch::lfm3::{Lfm3LayerKind, Lfm3Model},
    error::ModelError,
};
use flare_loader::{
    arch::lfm3,
    gguf::{GgufError, GgufFile, MetadataValue, TensorInfo},
    quantize::QuantFormat,
};
use std::{io::Cursor, sync::Arc};

const F32: &[u8] = include_bytes!("fixtures/lfm3/f32.gguf");
const Q8_0: &[u8] = include_bytes!("fixtures/lfm3/q8_0.gguf");
const REFERENCE: &str = include_str!("fixtures/lfm3/reference.json");
/// Largest accepted logit error. F32 differs by rounding only. For Q8_0,
/// llama.cpp stores the scales of quantized activations as f16 and Flare as f32,
/// which these 32-wide random layers amplify; see the fixture README.
const F32_BOUND: f32 = 5e-5;
const Q8_0_BOUND: f32 = 0.3;

fn load(bytes: &[u8]) -> Lfm3Model {
    let mut reader = Cursor::new(bytes);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    lfm3::load(&gguf, &mut reader, usize::MAX).unwrap()
}

struct Case {
    model: &'static [u8],
    bound: f32,
    prompt: Vec<u32>,
    steps: Vec<(u32, Vec<f32>)>,
}

fn cases() -> Vec<Case> {
    let reference: serde_json::Value = serde_json::from_str(REFERENCE).unwrap();
    let ids = |v: &serde_json::Value| v.as_u64().unwrap() as u32;
    let list = |v: &serde_json::Value| v.as_array().unwrap().clone();
    list(&reference["cases"])
        .iter()
        .map(|case| {
            let (model, bound) = match case["model"].as_str().unwrap() {
                "f32.gguf" => (F32, F32_BOUND),
                "q8_0.gguf" => (Q8_0, Q8_0_BOUND),
                other => panic!("unknown fixture {other}"),
            };
            Case {
                model,
                bound,
                prompt: list(&case["prompt"]).iter().map(ids).collect(),
                steps: list(&case["steps"])
                    .iter()
                    .map(|step| {
                        let logits = list(&step["logits"]);
                        let logits = logits.iter().map(|v| v.as_f64().unwrap() as f32);
                        (ids(&step["token"]), logits.collect())
                    })
                    .collect(),
            }
        })
        .collect()
}

fn argmax(values: &[f32]) -> u32 {
    let best = values.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
    best.unwrap().0 as u32
}

fn max_error(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).fold(0.0, |m, (a, b)| m.max((a - b).abs()))
}

/// Feed `tokens` in pieces of `chunk` and return the last logits.
fn feed(model: &mut Lfm3Model, tokens: &[u32], chunk: usize) -> Vec<f32> {
    let mut logits = Vec::new();
    for part in tokens.chunks(chunk) {
        logits = model.process(part, model.len()).unwrap();
    }
    logits
}

#[test]
fn logits_and_greedy_tokens_match_llama_cpp() {
    let cases = cases();
    assert_eq!(cases.len(), 8);
    for case in &cases {
        let mut model = load(case.model);
        // The whole prompt at once, in uneven pieces, and token by token.
        for chunk in [case.prompt.len(), 7, 5, 3, 1] {
            model.reset();
            let mut logits = feed(&mut model, &case.prompt, chunk);
            let mut worst = 0.0f32;
            for (step, (token, expected)) in case.steps.iter().enumerate() {
                let label = format!("prompt {}, chunk {chunk}, step {step}", case.prompt.len());
                assert_eq!(argmax(&logits), *token, "{label}");
                worst = worst.max(max_error(&logits, expected));
                assert!(worst <= case.bound, "{label}: error {worst}");
                logits = model.process(&[*token], model.len()).unwrap();
            }
            println!("prompt {}, chunk {chunk}: {worst}", case.prompt.len());
        }
    }
}

#[test]
fn zero_copy_loading_gives_the_same_logits() {
    for bytes in [F32, Q8_0] {
        let gguf = GgufFile::parse_header(&mut Cursor::new(bytes)).unwrap();
        let mut mapped = lfm3::load_zero_copy(&gguf, Arc::new(bytes), 64).unwrap();
        let prompt: Vec<u32> = (0..20).collect();
        assert_eq!(
            mapped.process(&prompt, 0).unwrap(),
            load(bytes).process(&prompt, 0).unwrap()
        );
        assert_eq!(mapped.config().max_seq_len, 64);
    }
}

#[test]
fn header_describes_the_layers() {
    use Lfm3LayerKind::{FullAttention as Full, ShortConv as Conv, SlidingAttention as Sliding};
    let gguf = GgufFile::parse_header(&mut Cursor::new(F32)).unwrap();
    let config = lfm3::config_from_header(&gguf).unwrap();
    assert_eq!(
        config.layers,
        [Conv, Conv, Full, Conv, Sliding, Conv, Full, Sliding]
    );
    assert_eq!((config.sliding_window, config.conv_kernel), (8, 7));
    assert_eq!((config.num_heads, config.num_kv_heads), (4, 2));
    assert_eq!((config.hidden_dim, config.head_dim), (32, 16));
    assert_eq!(config.rope_theta_full, 1e6);
    assert_eq!(config.rope_theta_sliding, 1e4);
    let model = load(F32);
    let factors = &model.config().full_rope_factors;
    assert_eq!(factors[..4], [1.0; 4]);
    assert!(factors[4..].iter().all(|&f| f == 1e30));
}

/// First prompt logits of a model whose header `change` edited.
fn error_after(change: impl Fn(&mut GgufFile), case: &Case) -> f32 {
    let mut reader = Cursor::new(case.model);
    let mut gguf = GgufFile::parse_header(&mut reader).unwrap();
    change(&mut gguf);
    let mut model = lfm3::load(&gguf, &mut reader, usize::MAX).unwrap();
    max_error(&model.process(&case.prompt, 0).unwrap(), &case.steps[0].1)
}

/// The reference must notice each LFM3-specific setting, otherwise the match
/// above would not show that Flare implements it.
#[test]
fn wrong_settings_fail_the_reference() {
    let cases = cases();
    let case = cases.iter().find(|c| c.prompt.len() == 70).unwrap();
    let set = |name: &'static str, value: MetadataValue| {
        move |gguf: &mut GgufFile| {
            let old = gguf.metadata.insert(format!("lfm3.{name}"), value.clone());
            assert!(old.is_some());
        }
    };
    assert!(error_after(|_| (), case) <= F32_BOUND);
    let window = |n| set("attention.sliding_window", MetadataValue::Uint32(n));
    let float = MetadataValue::Float32;
    for (what, error) in [
        ("one token less", error_after(window(7), case)),
        ("one token more", error_after(window(9), case)),
        ("no window", error_after(window(256), case)),
        (
            "sliding base",
            error_after(set("rope.freq_base_swa", float(1e6)), case),
        ),
        (
            "full base",
            error_after(set("rope.freq_base", float(1e4)), case),
        ),
        (
            "norm epsilon",
            error_after(set("attention.layer_norm_rms_epsilon", float(1e-2)), case),
        ),
    ] {
        assert!(error > 10.0 * F32_BOUND, "{what}: only {error}");
    }
    // Partial rotation is weight data: unmask the tail.
    let gguf = GgufFile::parse_header(&mut Cursor::new(F32)).unwrap();
    let mut model = lfm3::load_with(&gguf, usize::MAX, |info| {
        let start = (gguf.tensor_data_offset + info.offset) as usize;
        let bytes = &F32[start..start + info.byte_size() as usize];
        Ok(match info.name.as_str() {
            "rope_freqs.weight" => [1f32; 8].iter().flat_map(|v| v.to_le_bytes()).collect(),
            _ => bytes.to_vec(),
        }
        .into())
    })
    .unwrap();
    let error = max_error(&model.process(&case.prompt, 0).unwrap(), &case.steps[0].1);
    assert!(error > 10.0 * F32_BOUND, "full rotation: only {error}");
}

#[test]
fn context_reuse_is_exact_or_starts_over() {
    let prompt: Vec<u32> = (0..40).map(|i| (i * 29 + 3) % 128).collect();
    let (first, rest) = prompt.split_at(25);
    let mut fresh = load(F32);
    let expected = fresh.process(&prompt, 0).unwrap();

    // Continuing after everything that was processed is exact.
    let mut model = load(F32);
    model.process(first, 0).unwrap();
    assert_eq!(model.retain(25), 25);
    assert_eq!(model.len(), 25);
    assert!(max_error(&model.process(rest, 25).unwrap(), &expected) <= F32_BOUND);

    // Any shorter or longer prefix starts over, also one token back, and
    // nothing of the old context leaks into the next one.
    for keep in [0, 1, 24, 39, 41, usize::MAX] {
        let mut model = load(F32);
        model.process(&prompt, 0).unwrap();
        model.process(&[1], 40).unwrap();
        if keep == 41 {
            assert_eq!(model.retain(keep), 41);
            continue;
        }
        assert_eq!(model.retain(keep), 0, "keep {keep}");
        assert!(model.is_empty());
        assert_eq!(model.process(&prompt, 0).unwrap(), expected);
    }
}

#[test]
fn rejected_calls_leave_the_context_unchanged() {
    let mut reader = Cursor::new(F32);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let mut model = lfm3::load(&gguf, &mut reader, 12).unwrap();
    model.process(&[1, 2, 3], 0).unwrap();
    assert!(model.process(&[], 3).is_err());
    assert!(model.process(&[4], 0).is_err());
    assert!(model.process(&[4], 4).is_err());
    assert!(model.process(&[4, 128], 3).is_err());
    assert!(matches!(
        model.process(&[4; 10], 3),
        Err(ModelError::ContextLengthExceeded {
            current: 13,
            max: 12
        })
    ));
    let logits = model.process(&[4], 3).unwrap();
    assert_eq!(logits, {
        let mut other = load(F32);
        other.process(&[1, 2, 3], 0).unwrap();
        other.process(&[4], 3).unwrap()
    });
    model.process(&[4; 8], 4).unwrap();
    assert!(model.process(&[4], 12).is_err());
}

#[test]
fn state_size_is_bounded_by_the_estimate() {
    let mut model = load(F32);
    let config = model.config().clone();
    // Three convolutions keep 6 rows of 32 values; nothing else yet.
    assert_eq!(model.state_bytes(), 4 * 6 * 32 * 4);
    assert_eq!(model.state_bytes() as u64, config.state_bytes(0));
    // Two full layers store every token, two sliding ones only 7.
    let row = 2 * 32 * 4;
    assert_eq!(
        config.state_bytes(200) - config.state_bytes(0),
        2 * 200 * row + 2 * 7 * row
    );
    feed(&mut model, &[5; 200], 9);
    assert!(model.state_bytes() as u64 >= config.state_bytes(200));
    model.reset();
    assert_eq!(model.state_bytes() as u64, config.state_bytes(0));
}

fn try_load(bytes: &[u8]) -> Result<Lfm3Model, GgufError> {
    let mut reader = Cursor::new(bytes);
    let gguf = GgufFile::parse_header(&mut reader)?;
    lfm3::load(&gguf, &mut reader, 64)
}

/// Load after `change` edited the parsed header.
fn load_changed(change: impl Fn(&mut GgufFile)) -> Result<Lfm3Model, GgufError> {
    let mut reader = Cursor::new(F32);
    let mut gguf = GgufFile::parse_header(&mut reader).unwrap();
    change(&mut gguf);
    lfm3::load(&gguf, &mut reader, 64)
}

#[test]
fn malformed_metadata_is_an_error() {
    let array = |v: Vec<MetadataValue>| MetadataValue::Array(v);
    let kv = |n: u32| MetadataValue::Uint32(n);
    let heads = |list: [u32; 8]| array(list.map(MetadataValue::Uint32).to_vec());
    let sliding = |list: [bool; 8]| array(list.map(MetadataValue::Bool).to_vec());
    let (t, f) = (true, false);
    let changes: Vec<(&str, MetadataValue)> = vec![
        ("block_count", kv(0)),
        ("block_count", kv(7)),
        ("block_count", kv(u32::MAX)),
        ("embedding_length", kv(0)),
        ("embedding_length", kv(u32::MAX)),
        ("embedding_length", MetadataValue::Int32(-1)),
        ("embedding_length", MetadataValue::Uint64(u64::MAX)),
        ("feed_forward_length", kv(0)),
        ("feed_forward_length", MetadataValue::Uint64(1 << 63)),
        ("context_length", kv(0)),
        ("attention.head_count", kv(3)),
        ("attention.head_count", kv(1 << 30)),
        ("attention.head_count_kv", kv(2)),
        ("attention.head_count_kv", array(vec![])),
        ("attention.head_count_kv", heads([0, 0, 2, 0, 2, 0, 4, 2])),
        ("attention.head_count_kv", heads([0; 8])),
        ("attention.head_count_kv", heads([2; 8])),
        ("attention.sliding_window_pattern", array(vec![])),
        ("attention.sliding_window_pattern", sliding([f; 8])),
        (
            "attention.sliding_window_pattern",
            sliding([t, f, f, f, t, f, f, t]),
        ),
        (
            "attention.sliding_window_pattern",
            sliding([f, f, t, f, t, f, t, t]),
        ),
        ("attention.sliding_window", kv(0)),
        ("attention.sliding_window", kv(u32::MAX)),
        ("attention.key_length", kv(15)),
        ("attention.key_length", kv(0)),
        ("attention.value_length", kv(8)),
        ("rope.dimension_count", kv(8)),
        ("rope.freq_base", MetadataValue::Float32(f32::NAN)),
        ("rope.freq_base_swa", MetadataValue::Float32(0.0)),
        (
            "attention.layer_norm_rms_epsilon",
            MetadataValue::Float32(-1.0),
        ),
        ("shortconv.l_cache", kv(1)),
        ("shortconv.l_cache", kv(6)),
        ("shortconv.l_cache", kv(u32::MAX)),
        // Valid settings of variants this module does not implement.
        ("attention.causal", MetadataValue::Bool(false)),
        ("rope.scaling.type", MetadataValue::String("yarn".into())),
        ("expert_count", kv(4)),
    ];
    for (name, value) in changes {
        let result = load_changed(|gguf| {
            gguf.metadata.insert(format!("lfm3.{name}"), value.clone());
        });
        assert!(result.is_err(), "{name} = {value:?} was accepted");
    }
    let gguf = GgufFile::parse_header(&mut Cursor::new(F32)).unwrap();
    for key in gguf.metadata.keys().filter(|k| k.starts_with("lfm3.")) {
        let result = load_changed(|gguf| {
            gguf.metadata.remove(key);
        });
        assert_eq!(result.is_ok(), key == "lfm3.vocab_size", "without {key}");
    }
    assert!(load_changed(|gguf| {
        let hadamard = "prism.hadamard.version".to_owned();
        gguf.metadata.insert(hadamard, MetadataValue::Uint32(1));
    })
    .is_err());
}

#[test]
fn malformed_tensors_are_an_error() {
    let names: Vec<String> = GgufFile::parse_header(&mut Cursor::new(F32))
        .unwrap()
        .tensors
        .iter()
        .map(|t| t.name.clone())
        .collect();
    fn find<'a>(gguf: &'a mut GgufFile, name: &str) -> &'a mut TensorInfo {
        gguf.tensors.iter_mut().find(|t| t.name == name).unwrap()
    }
    for name in &names {
        type Change<'a> = Box<dyn Fn(&mut GgufFile) + 'a>;
        let changes: [(&str, Change); 8] = [
            (
                "missing",
                Box::new(|g| g.tensors.retain(|t| t.name != *name)),
            ),
            ("renamed", Box::new(|g| find(g, name).name.push('x'))),
            ("wider", Box::new(|g| find(g, name).dimensions[0] += 1)),
            ("no shape", Box::new(|g| find(g, name).dimensions.clear())),
            ("extra axis", Box::new(|g| find(g, name).dimensions.push(1))),
            ("past the end", Box::new(|g| find(g, name).offset = 1 << 40)),
            ("overflow", Box::new(|g| find(g, name).offset = u64::MAX)),
            (
                "unknown type",
                Box::new(|g| find(g, name).dtype = QuantFormat::Unknown(99)),
            ),
        ];
        for (what, change) in changes {
            assert!(load_changed(change).is_err(), "{name}: {what}");
        }
    }
    // Rows of 32 are not whole blocks of 256, and vectors are never packed.
    for (name, dtype) in [
        ("blk.0.ffn_gate.weight", QuantFormat::Q4K),
        ("output_norm.weight", QuantFormat::Q8_0),
        ("blk.0.shortconv.conv.weight", QuantFormat::Q8_0),
    ] {
        assert!(
            load_changed(|g| find(g, name).dtype = dtype).is_err(),
            "{name}"
        );
    }
    let extra = |name: &'static str| {
        load_changed(move |g| {
            let mut tensor = g.tensors[0].clone();
            tensor.name = name.into();
            g.tensors.push(tensor);
        })
    };
    assert!(extra("blk.0.ffn_gate.bias").is_err());
    assert!(extra("token_embd.weight").is_err(), "duplicate");
    // An untied head is the one optional tensor.
    let mut untied = extra("output.weight").unwrap();
    assert_eq!(
        untied.process(&[2, 4, 7], 0).unwrap(),
        load(F32).process(&[2, 4, 7], 0).unwrap()
    );
}

#[test]
fn truncated_files_are_an_error() {
    for bytes in [F32, Q8_0] {
        let header = GgufFile::parse_header(&mut Cursor::new(bytes))
            .unwrap()
            .tensor_data_offset as usize;
        for len in (0..header).step_by(37).chain([header, bytes.len() - 1]) {
            assert!(try_load(&bytes[..len]).is_err(), "cut to {len} bytes");
        }
    }
}

/// Deterministic byte damage in the header: an error or a working model.
fn damage_header(seed: u32) {
    let mut damaged = Q8_0.to_vec();
    let header = GgufFile::parse_header(&mut Cursor::new(Q8_0))
        .unwrap()
        .tensor_data_offset as usize;
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state >> 8
    };
    for _ in 0..3000 {
        let at = next() as usize % header;
        let old = std::mem::replace(&mut damaged[at], next() as u8);
        if let Ok(mut model) = try_load(&damaged) {
            let vocab = model.config().vocab_size as u32;
            let tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(|t| t % vocab);
            let fits = tokens.len().min(model.config().max_seq_len);
            model.process(&tokens[..fits], 0).unwrap();
        }
        damaged[at] = old;
    }
}

#[test]
fn damaged_headers_never_panic() {
    damage_header(7);
}

#[test]
fn more_damaged_headers_never_panic() {
    damage_header(8);
}

#[test]
#[ignore = "requires the public 11 MB LFM3 tokenizer.json; set LFM3_TOKENIZER"]
fn real_lfm3_tokenizer_matches_hf_ids() {
    use flare_core::{
        chat::{ChatMessage, ChatTemplate, Role},
        tokenizer::{BpeTokenizer, Tokenizer},
    };
    let path = std::env::var("LFM3_TOKENIZER").expect("LFM3_TOKENIZER");
    let tokenizer = BpeTokenizer::from_json(&std::fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(tokenizer.bos_token_id(), Some(124894));
    assert_eq!(tokenizer.eos_token_id(), Some(124900));
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/lfm3/tokenizer-ids.json")).unwrap();
    let samples = reference["samples"].as_array().unwrap();
    assert_eq!(samples.len(), 11);
    for sample in samples {
        let text = sample["text"].as_str().unwrap();
        let ids: Vec<u32> = serde_json::from_value(sample["ids"].clone()).unwrap();
        assert_eq!(tokenizer.encode(text).unwrap(), ids, "{text:?}");
    }
    let messages = [ChatMessage {
        role: Role::User,
        content: "What is the capital of France?".into(),
    }];
    assert_eq!(
        ChatTemplate::Lfm3.apply(&messages),
        samples[0]["text"].as_str().unwrap()
    );
}

/// The official header alone: shapes, layer order and the embedded vocabulary.
#[test]
#[ignore = "requires an LFM3-1.7B GGUF or its first 8,247,360 bytes; set LFM3_HEADER"]
fn real_lfm3_header_is_accepted() {
    use flare_core::tokenizer::Tokenizer;
    let bytes = std::fs::read(std::env::var("LFM3_HEADER").expect("LFM3_HEADER")).unwrap();
    let gguf = GgufFile::parse_header(&mut Cursor::new(&bytes)).unwrap();
    let config = lfm3::config_from_header(&gguf).unwrap();
    let count = |kind| config.layers.iter().filter(|&&k| k == kind).count();
    assert_eq!(count(Lfm3LayerKind::ShortConv), 13);
    assert_eq!(count(Lfm3LayerKind::FullAttention), 6);
    assert_eq!(count(Lfm3LayerKind::SlidingAttention), 5);
    assert_eq!((config.sliding_window, config.conv_kernel), (256, 7));
    let tokenizer = flare_loader::tokenizer::bpe_tokenizer_from_gguf(&gguf).unwrap();
    assert_eq!(tokenizer.bos_token_id(), Some(124894));
    assert_eq!(tokenizer.eos_token_id(), Some(124900));
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/lfm3/tokenizer-ids.json")).unwrap();
    for sample in reference["samples"].as_array().unwrap() {
        let text = sample["text"].as_str().unwrap();
        let ids: Vec<u32> = serde_json::from_value(sample["ids"].clone()).unwrap();
        assert_eq!(tokenizer.encode(text).unwrap(), ids, "{text:?}");
    }
}

/// Greedy tokens and logits of a real model. `LFM3_REFERENCE` is the output of
/// `fixtures/lfm3/export_real.py` for the same file.
#[test]
#[ignore = "requires a public LFM3-1.7B GGUF; set LFM3_GGUF and LFM3_REFERENCE"]
#[cfg(not(target_arch = "wasm32"))]
fn real_lfm3_reference() {
    let reference = std::env::var("LFM3_REFERENCE").expect("LFM3_REFERENCE");
    let reference: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(reference).unwrap()).unwrap();
    let path = std::env::var("LFM3_GGUF").expect("LFM3_GGUF");
    let (gguf, source) = flare_loader::mmap::open_gguf(path).unwrap();
    let mut model = lfm3::load_zero_copy(&gguf, source, 1024).unwrap();
    let mut worst = 0.0f32;
    for case in reference["cases"].as_array().unwrap() {
        let prompt: Vec<u32> = serde_json::from_value(case["prompt"].clone()).unwrap();
        for chunk in [prompt.len(), 64] {
            model.reset();
            let mut logits = feed(&mut model, &prompt, chunk);
            for (step, expected) in case["steps"].as_array().unwrap().iter().enumerate() {
                let label = format!("{}, chunk {chunk}, step {step}", case["name"]);
                let token = expected["token"].as_u64().unwrap() as u32;
                assert_eq!(argmax(&logits), token, "{label}");
                let indices: Vec<usize> =
                    serde_json::from_value(expected["indices"].clone()).unwrap();
                let values: Vec<f32> = serde_json::from_value(expected["logits"].clone()).unwrap();
                for (i, value) in indices.into_iter().zip(values) {
                    let error = (logits[i] - value).abs();
                    worst = worst.max(error);
                    // The coarse cross-kernel bound of the other real models.
                    assert!(error <= 0.8 + 0.02 * value.abs(), "{label}: {error}");
                }
                logits = model.process(&[token], model.len()).unwrap();
            }
        }
    }
    println!("largest logit error {worst}");
}
