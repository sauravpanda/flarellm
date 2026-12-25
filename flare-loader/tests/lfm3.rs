//! LFM3 against independent llama.cpp references. See `fixtures/lfm3/README.md`.
use flare_core::{
    config::Architecture, generate::Generator, model::Model, sampling::SamplingParams,
};
use flare_loader::{
    gguf::{GgufError, GgufFile, MetadataValue, TensorInfo},
    inspect::{inspect_gguf_prefix, InspectOptions, InspectStatus, SupportLevel, Target},
    quantize::QuantFormat,
    weights::*,
};
use std::{collections::HashMap, io::Cursor, sync::Arc};

const F32: &[u8] = include_bytes!("fixtures/lfm3/f32.gguf");
const Q8_0: &[u8] = include_bytes!("fixtures/lfm3/q8_0.gguf");
const REFERENCE: &str = include_str!("fixtures/lfm3/reference.json");
/// Largest accepted logit error. F32 differs by rounding only. For Q8_0,
/// llama.cpp stores the scales of quantized activations as f16 and Flare as f32,
/// which these 32-wide random layers amplify; see the fixture README.
const F32_BOUND: f32 = 5e-5;
const Q8_0_BOUND: f32 = 0.3;

fn header(bytes: &[u8]) -> GgufFile {
    GgufFile::parse_header(&mut Cursor::new(bytes)).unwrap()
}

/// Load after `change` edited the parsed header, with room for `context` tokens.
fn try_load(
    bytes: &[u8],
    context: usize,
    change: impl Fn(&mut GgufFile),
) -> Result<Model, GgufError> {
    let mut reader = Cursor::new(bytes);
    let mut gguf = GgufFile::parse_header(&mut reader)?;
    change(&mut gguf);
    let mut config = gguf.to_model_config()?;
    config.max_seq_len = config.max_seq_len.min(context);
    let (weights, raw) = load_model_weights_with_raw_opt(&gguf, &mut reader, true)?;
    assert!(raw.is_none(), "the graph holds its own packed weights");
    Ok(Model::new(config, weights))
}

fn load(bytes: &[u8]) -> Model {
    try_load(bytes, usize::MAX, |_| ()).unwrap()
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
fn feed(model: &mut Model, tokens: &[u32], chunk: usize) -> Vec<f32> {
    let mut logits = Vec::new();
    for part in tokens.chunks(chunk) {
        logits = model.forward_prefill_chunk(part).unwrap().data().to_vec();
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
                let position = case.prompt.len() + step;
                logits = model.forward(*token, position).data().to_vec();
            }
            println!("prompt {}, chunk {chunk}: {worst}", case.prompt.len());
        }
    }
}

/// Every way the engines load a file gives the same model.
#[test]
fn all_load_paths_give_the_same_logits() {
    let prompt: Vec<u32> = (0..20).collect();
    for bytes in [F32, Q8_0] {
        let gguf = header(bytes);
        let mut reader = Cursor::new(bytes);
        let mut tensors = HashMap::new();
        let mut raw = HashMap::new();
        let packed = matmul_skip_set(&gguf).unwrap();
        // Tied embedding, 8 x 3 FFN, 4 x 2 convolution and 4 x 5 attention matrices.
        assert_eq!(packed.len(), if bytes == F32 { 0 } else { 53 });
        for info in &gguf.tensors {
            let start = (gguf.tensor_data_offset + info.offset) as usize;
            let data = &bytes[start..start + info.byte_size() as usize];
            let skip = packed.contains(&info.name);
            let (tensor, packed) =
                GgufFile::decode_tensor_from_bytes(info, data, skip, skip).unwrap();
            tensors.insert(info.name.clone(), tensor);
            raw.extend(packed.map(|p| (info.name.clone(), p)));
        }
        let zero_copy = load_model_weights_zero_copy(&gguf, Arc::new(bytes)).unwrap();
        assert!(zero_copy.raw_layers.is_none() && zero_copy.token_embedding.is_none());
        let expected = load(bytes).forward_prefill(&prompt).data().to_vec();
        for (path, weights) in [
            ("f32 entry", load_model_weights(&gguf, &mut reader).unwrap()),
            (
                "with raw",
                load_model_weights_with_raw(&gguf, &mut reader).unwrap().0,
            ),
            ("zero copy", zero_copy.weights),
            (
                "tensor by tensor",
                assemble_model_weights_from_maps(&gguf, tensors, raw)
                    .unwrap()
                    .0,
            ),
        ] {
            let mut model = Model::new(gguf.to_model_config().unwrap(), weights);
            // What the engines call after loading must not disturb the graph.
            assert!(!attach_quantized_output_weight(&gguf, &mut reader, &mut model).unwrap());
            model.build_fused_f32_weights();
            model.ensure_quantized_output_weight();
            model.warmup();
            assert!(model.has_own_graph());
            assert_eq!(model.forward_prefill(&prompt).data(), expected, "{path}");
        }
    }
}

#[test]
fn generation_matches_the_reference_tokens() {
    for case in &cases() {
        let mut model = load(case.model);
        let params = SamplingParams {
            temperature: 0.0,
            repeat_penalty: 1.0,
            ..Default::default()
        };
        let expected: Vec<u32> = case.steps.iter().map(|s| s.0).collect();
        let mut generator = Generator::new(&mut model, params);
        let tokens = generator.generate(&case.prompt, expected.len(), None, || 0.5, |_, _| true);
        assert_eq!(tokens, expected);
    }
}

/// First prompt logits of a model whose header `change` edited.
fn error_after(change: impl Fn(&mut GgufFile), case: &Case) -> f32 {
    let mut model = try_load(case.model, usize::MAX, change).unwrap();
    let logits = model.forward_prefill(&case.prompt);
    max_error(logits.data(), &case.steps[0].1)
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
    let gguf = header(F32);
    let factors = gguf.find_tensor("rope_freqs.weight").unwrap();
    let start = (gguf.tensor_data_offset + factors.offset) as usize;
    let mut bytes = F32.to_vec();
    for (i, value) in [1f32; 8].iter().enumerate() {
        bytes[start + 4 * i..][..4].copy_from_slice(&value.to_le_bytes());
    }
    let logits = load(&bytes).forward_prefill(&case.prompt);
    let error = max_error(logits.data(), &case.steps[0].1);
    assert!(error > 10.0 * F32_BOUND, "full rotation: only {error}");
}

#[test]
fn context_reuse_is_exact_or_starts_over() {
    let prompt: Vec<u32> = (0..40).map(|i| (i * 29 + 3) % 128).collect();
    let expected = load(F32).forward_prefill(&prompt).data().to_vec();

    // Continuing after everything that was processed is exact.
    let mut model = load(F32);
    model.forward_prefill(&prompt[..25]);
    assert_eq!(model.retain_kv_prefix(&prompt), 25);
    let reused = model.forward_prefill_chunk(&prompt[25..]).unwrap();
    assert!(max_error(reused.data(), &expected) <= F32_BOUND);

    // Any shorter prefix starts over, also one token back, and nothing of the
    // old context leaks into the next one.
    for shared in [0, 1, 24, 39] {
        let mut other = prompt.clone();
        other[shared] ^= 1;
        let mut model = load(F32);
        model.forward_prefill(&other);
        assert_eq!(model.retain_kv_prefix(&prompt), 0, "{shared} shared");
        assert!(model.kv_cache().is_empty());
        let restarted = model.forward_prefill_chunk(&prompt).unwrap();
        assert_eq!(restarted.data(), expected);
    }
}

/// Beyond the context length full attention forgets the oldest token, like the
/// shared graph, however the tokens arrive.
#[test]
fn a_full_context_drops_the_oldest_tokens() {
    let tokens: Vec<u32> = (0..60).map(|i| (i * 29 + 3) % 128).collect();
    let run = |context: usize, first: usize| {
        let mut model = try_load(F32, context, |_| ()).unwrap();
        let mut logits = feed(&mut model, &tokens[..first], first);
        for (position, &token) in tokens.iter().enumerate().skip(first) {
            logits = model.forward(token, position).data().to_vec();
        }
        assert_eq!(model.config().max_seq_len, context);
        logits
    };
    let expected = run(20, 20);
    for first in [1, 7, 19] {
        assert!(max_error(&run(20, first), &expected) <= F32_BOUND);
    }
    // One token more or less is visible in the logits.
    for context in [19, 21, 60] {
        assert!(max_error(&run(context, 10), &expected) > 10.0 * F32_BOUND);
    }
    let mut model = try_load(F32, 20, |_| ()).unwrap();
    assert!(model.forward_prefill_chunk(&tokens[..21]).is_err());
    assert!(max_error(model.forward_prefill(&tokens).data(), &expected) <= F32_BOUND);
}

#[test]
fn preflight_accepts_both_backends_as_experimental() {
    for (target, context) in [(Target::Browser, 256), (Target::Native, 256)] {
        let options = InspectOptions {
            target,
            webgpu_available: Some(true),
            ..Default::default()
        };
        let size = Some(Q8_0.len() as u64);
        let InspectStatus::Complete { report } = inspect_gguf_prefix(Q8_0, size, &options).unwrap()
        else {
            panic!("the header is complete");
        };
        assert!(report.architecture_supported && report.loadable);
        assert_eq!(report.compatibility.cpu.status, SupportLevel::Experimental);
        let webgpu = &report.compatibility.webgpu;
        assert_eq!(webgpu.status, SupportLevel::Experimental, "{webgpu:?}");
        assert_eq!(report.context.engine_default, context);
        assert_eq!(report.quantization.dominant, "Q8_0");
        let memory = report.memory.unwrap();
        // Each tensor counts once: packed as stored, everything else as f32.
        let gguf = header(Q8_0);
        let packed = matmul_skip_set(&gguf).unwrap();
        assert!(packed.contains("token_embd.weight"));
        let bytes = gguf.tensors.iter().map(|t| match packed.contains(&t.name) {
            true => t.byte_size(),
            false => 4 * t.numel(),
        });
        assert_eq!(memory.weights_bytes, bytes.sum::<u64>());
        // Four attention layers of 256 tokens; four convolutions round up to one.
        assert_eq!(memory.kv_cache_bytes, 5 * 256 * 256);
        let uploaded = gguf.tensors.iter().filter(|t| packed.contains(&t.name));
        let uploaded = uploaded.map(|t| t.byte_size()).sum::<u64>();
        assert_eq!(memory.gpu_upload_bytes, Some(uploaded));
        assert_eq!(memory.gpu_fits, Some(true));
    }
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
        let result = try_load(F32, 64, |gguf| {
            gguf.metadata.insert(format!("lfm3.{name}"), value.clone());
        });
        assert!(result.is_err(), "{name} = {value:?} was accepted");
    }
    let gguf = header(F32);
    for key in gguf.metadata.keys().filter(|k| k.starts_with("lfm3.")) {
        let result = try_load(F32, 64, |gguf| {
            gguf.metadata.remove(key);
        });
        assert_eq!(result.is_ok(), key == "lfm3.vocab_size", "without {key}");
    }
    assert!(try_load(F32, 64, |gguf| {
        let hadamard = "prism.hadamard.version".to_owned();
        gguf.metadata.insert(hadamard, MetadataValue::Uint32(1));
    })
    .is_err());
}

#[test]
fn malformed_tensors_are_an_error() {
    let names: Vec<String> = header(F32).tensors.iter().map(|t| t.name.clone()).collect();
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
            assert!(try_load(F32, 64, change).is_err(), "{name}: {what}");
        }
    }
    // Rows of 32 are not whole blocks of 256, and vectors are never packed.
    for (name, dtype) in [
        ("blk.0.ffn_gate.weight", QuantFormat::Q4K),
        ("output_norm.weight", QuantFormat::Q8_0),
        ("blk.0.shortconv.conv.weight", QuantFormat::Q8_0),
    ] {
        assert!(
            try_load(F32, 64, |g| find(g, name).dtype = dtype).is_err(),
            "{name}"
        );
    }
    let extra = |name: &'static str| {
        try_load(F32, 64, move |g| {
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
        untied.forward_prefill(&[2, 4, 7]).data(),
        load(F32).forward_prefill(&[2, 4, 7]).data()
    );
}

#[test]
fn truncated_files_are_an_error() {
    for bytes in [F32, Q8_0] {
        let data = header(bytes).tensor_data_offset as usize;
        for len in (0..data).step_by(37).chain([data, bytes.len() - 1]) {
            let cut = &bytes[..len];
            assert!(try_load(cut, 64, |_| ()).is_err(), "cut to {len} bytes");
        }
    }
}

/// Deterministic byte damage in the header: an error or a working model.
fn damage_header(seed: u32) {
    let mut damaged = Q8_0.to_vec();
    let header = header(Q8_0).tensor_data_offset as usize;
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        state >> 8
    };
    for _ in 0..3000 {
        let at = next() as usize % header;
        let old = std::mem::replace(&mut damaged[at], next() as u8);
        if let Ok(mut model) = try_load(&damaged, 64, |_| ()) {
            let vocab = model.config().vocab_size as u32;
            let tokens = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10].map(|t| t % vocab);
            let fits = tokens.len().min(model.config().max_seq_len);
            model.forward_prefill(&tokens[..fits]);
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

/// The official header alone: preflight and the embedded vocabulary.
#[test]
#[ignore = "requires an LFM3-1.7B GGUF or its first 8,247,360 bytes; set LFM3_HEADER"]
fn real_lfm3_header_is_accepted() {
    use flare_core::tokenizer::Tokenizer;
    let bytes = std::fs::read(std::env::var("LFM3_HEADER").expect("LFM3_HEADER")).unwrap();
    let gguf = header(&bytes);
    let config = gguf.to_model_config().unwrap();
    assert_eq!(config.architecture, Architecture::Lfm3);
    assert_eq!((config.num_layers, config.hidden_dim), (24, 2048));
    let options = InspectOptions {
        context_length: Some(4096),
        ..Default::default()
    };
    let InspectStatus::Complete { report } = inspect_gguf_prefix(&bytes, None, &options).unwrap()
    else {
        panic!("the header is complete");
    };
    assert!(report.loadable);
    println!("{:#?}\n{:#?}", report.compatibility, report.memory);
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
    let mut config = gguf.to_model_config().unwrap();
    config.max_seq_len = 1024;
    let weights = load_model_weights_zero_copy(&gguf, source).unwrap().weights;
    let mut model = Model::new(config, weights);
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
                logits = model.forward(token, prompt.len() + step).data().to_vec();
            }
        }
    }
    println!("largest logit error {worst}");
}
