//! Qwen3.5 text models against independent llama.cpp references.
//! See `fixtures/qwen35/README.md`.
use flare_core::{config::Architecture, model::Model};
use flare_loader::{
    gguf::{GgufError, GgufFile, MetadataValue},
    load_model_weights, load_model_weights_zero_copy,
    quantize::QuantFormat,
    weights::{
        assemble_packed_weights, load_model_weights_with_raw, load_model_weights_with_raw_opt,
        packed_tensor_set,
    },
};
use std::collections::HashMap;
use std::io::Cursor;
use std::sync::Arc;

const MODEL: &[u8] = include_bytes!("fixtures/qwen35/hybrid.gguf");
const PROMPT: [u32; 13] = [51, 53, 113, 73, 62, 125, 95, 83, 100, 18, 49, 46, 48];

fn header() -> GgufFile {
    GgufFile::parse_header(&mut Cursor::new(MODEL)).unwrap()
}

fn load(gguf: &GgufFile, bytes: &[u8]) -> Result<Model, GgufError> {
    let config = gguf.to_model_config()?;
    let (weights, raw) = load_model_weights_with_raw_opt(gguf, &mut Cursor::new(bytes), true)?;
    assert!(raw.is_none());
    Ok(Model::new(config, weights))
}

fn model() -> Model {
    load(&header(), MODEL).unwrap()
}

/// The fixture with changed metadata.
fn model_with(changes: &[(&str, MetadataValue)]) -> Result<Model, GgufError> {
    let mut gguf = header();
    for (key, value) in changes {
        gguf.metadata.insert(format!("qwen35.{key}"), value.clone());
    }
    load(&gguf, MODEL)
}

/// The same weights as F32, so that no activation is quantized.
fn dense_model() -> Model {
    load_dense(&header())
}

fn load_dense(source: &GgufFile) -> Model {
    load_dense_with(source, |_, _| {})
}

fn load_dense_with(source: &GgufFile, edit: impl Fn(&str, &mut [f32])) -> Model {
    let mut dense = header();
    dense.metadata = source.metadata.clone();
    dense.tensor_data_offset = 0;
    let mut bytes = Vec::new();
    for info in &mut dense.tensors {
        let original = source.find_tensor(&info.name).unwrap();
        let mut tensor = source
            .read_tensor_data(&mut Cursor::new(MODEL), original)
            .unwrap();
        edit(&info.name, tensor.data_mut());
        info.dtype = QuantFormat::F32;
        info.offset = bytes.len() as u64;
        bytes.extend(tensor.data().iter().flat_map(|v| v.to_le_bytes()));
    }
    load(&dense, &bytes).unwrap()
}

/// Continue the context, starting a new one after a reset.
fn process(model: &mut Model, tokens: &[u32]) -> Vec<f32> {
    let logits = model.forward_prefill_chunk(tokens).unwrap();
    logits.data().to_vec()
}

/// The next generated token, by the path generation uses.
fn decode(model: &mut Model, token: u32) -> Vec<f32> {
    let position = model.kv_cache().position();
    model.forward(token, position).data().to_vec()
}

fn argmax(values: &[f32]) -> u32 {
    let best = values.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
    best.unwrap().0 as u32
}

/// Follow the reference's greedy tokens. Returns how many logits are out of
/// bounds, how many greedy tokens differ, and the largest error.
fn compare(model: &mut Model, kind: &str) -> (usize, usize, f32) {
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/qwen35/reference.json")).unwrap();
    assert_eq!(reference["promptIds"], serde_json::json!(PROMPT));
    let run = &reference[kind];
    let bound = |name: &str| run["tolerance"][name].as_f64().unwrap() as f32;
    let (absolute, relative) = (bound("absolute"), bound("relative"));
    let steps = run["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 16);
    let (mut misses, mut wrong_tokens, mut largest) = (0, 0, 0.0f32);
    model.reset();
    let mut logits = process(model, &PROMPT);
    for step in steps {
        let token = step["token"].as_u64().unwrap() as u32;
        wrong_tokens += usize::from(argmax(&logits) != token);
        let expected = step["logits"].as_array().unwrap();
        assert_eq!(expected.len(), logits.len());
        for (actual, expected) in logits.iter().zip(expected) {
            let expected = expected.as_f64().unwrap() as f32;
            let error = (actual - expected).abs();
            largest = largest.max(error);
            misses += usize::from(error > absolute + relative * expected.abs());
        }
        logits = decode(model, token);
    }
    (misses, wrong_tokens, largest)
}

#[test]
fn reads_the_text_model_and_ignores_the_mtp_block() {
    let config = header().to_model_config().unwrap();
    assert_eq!(config.architecture, Architecture::Qwen35);
    assert_eq!(config.num_layers, 4);
    assert_eq!((config.vocab_size, config.hidden_dim), (128, 64));
    assert_eq!((config.num_kv_heads, config.head_dim), (2, 32));

    // The MTP block may be absent, whatever the block count says.
    let mut gguf = header();
    gguf.tensors.retain(|t| !t.name.starts_with("blk.4."));
    let mut without = load(&gguf, MODEL).unwrap();
    let expected = process(&mut model(), &PROMPT);
    assert_eq!(process(&mut without, &PROMPT), expected);
}

#[test]
fn matches_llama_cpp_with_q8_0_weights() {
    let (misses, wrong_tokens, largest) = compare(&mut model(), "q8_0");
    println!("largest error {largest}");
    assert_eq!((misses, wrong_tokens), (0, 0), "largest error {largest}");
}

#[test]
fn matches_llama_cpp_closely_with_f32_weights() {
    let (misses, wrong_tokens, largest) = compare(&mut dense_model(), "f32");
    println!("largest error {largest}");
    assert_eq!((misses, wrong_tokens), (0, 0), "largest error {largest}");
}

#[test]
fn the_reference_detects_wrong_formulas() {
    // Each change stands for a plausible mistake and must be visible.
    let mut changed = header();
    let theta = MetadataValue::Float32(10_000.0);
    changed
        .metadata
        .insert("qwen35.rope.freq_base".into(), theta);
    let (misses, _, largest) = compare(&mut load_dense(&changed), "f32");
    assert!(misses > 100, "rotary base: {misses} misses, {largest}");

    for name in [
        "ssm_dt.bias",
        "ssm_norm.weight",
        "ssm_a",
        "ssm_conv1d.weight",
    ] {
        let mut model = load_dense_with(&header(), |tensor, values| {
            if tensor == format!("blk.0.{name}") {
                values.iter_mut().for_each(|v| *v *= 0.9);
            }
        });
        let (misses, _, largest) = compare(&mut model, "f32");
        assert!(misses > 100, "{name}: {misses} misses, {largest}");
    }
}

/// Logits must be the same however the tokens are split into calls. Quantized
/// and attention kernels for one and several tokens round differently in the
/// last bit. Quantizing the next layer's input can amplify that, so Q8_0
/// weights get a larger tolerance than F32 weights.
fn assert_same_logits(actual: &[f32], expected: &[f32], quantized: bool, what: &str) {
    let tolerance = if quantized { 0.03 } else { 1e-4 };
    assert_eq!(argmax(actual), argmax(expected), "{what}");
    assert_eq!(actual.len(), expected.len(), "{what}");
    for (a, b) in actual.iter().zip(expected) {
        assert!((a - b).abs() < tolerance, "{what}: {a} vs {b}");
    }
}

#[test]
fn logits_do_not_depend_on_how_the_prompt_is_split() {
    for (quantized, mut model) in [(true, model()), (false, dense_model())] {
        let whole = process(&mut model, &PROMPT);
        for size in [1, 2, 3, 4, 5, 12] {
            model.reset();
            let mut logits = Vec::new();
            for chunk in PROMPT.chunks(size) {
                logits = process(&mut model, chunk);
            }
            assert_same_logits(&logits, &whole, quantized, &format!("chunks of {size}"));
        }
        model.reset();
        let mut logits = Vec::new();
        for token in PROMPT {
            logits = decode(&mut model, token);
        }
        assert_same_logits(&logits, &whole, quantized, "decoded tokens");
    }
}

/// The fixture's header with another context length.
fn with_context(tokens: u32) -> GgufFile {
    let mut gguf = header();
    let context = MetadataValue::Uint32(tokens);
    gguf.metadata
        .insert("qwen35.context_length".into(), context);
    gguf
}

#[test]
fn long_prompts_are_split_without_changing_the_result() {
    let long = with_context(700);
    let models = [
        (true, load(&long, MODEL).unwrap()),
        (false, load_dense(&long)),
    ];
    let prompt: Vec<u32> = (0..300u32).map(|i| i * i % 128).collect();
    for (quantized, mut model) in models {
        let whole = process(&mut model, &prompt);
        model.reset();
        let mut logits = Vec::new();
        for &token in &prompt {
            logits = decode(&mut model, token);
        }
        assert_same_logits(&logits, &whole, quantized, "one token at a time");
    }
}

#[test]
fn a_full_context_forgets_the_oldest_attention_rows() {
    // The fixture's only attention layer is its last one, so with recurrent
    // state unaffected, dropping rows must change the result, and the size of
    // the context must not grow.
    let mut small = load_dense(&with_context(8));
    let mut large = dense_model();
    let mut state = 0;
    for (i, token) in PROMPT.into_iter().enumerate() {
        let (a, b) = (decode(&mut small, token), decode(&mut large, token));
        assert!(a.iter().all(|v| v.is_finite()));
        let difference = a.iter().zip(&b).map(|(a, b)| (a - b).abs());
        let difference = difference.fold(0.0f32, f32::max);
        if i < 8 {
            assert!(difference < 1e-4, "token {i}: {difference}");
            state = state_bytes(&small);
        } else {
            assert!(difference > 1e-3, "token {i}: {difference}");
            assert_eq!(state_bytes(&small), state);
        }
    }
    // Nothing of a full context can be reused.
    assert_eq!(small.retain_kv_prefix(&PROMPT), 0);
}

#[test]
fn context_is_kept_whole_or_not_at_all() {
    let mut model = dense_model();
    let whole = process(&mut model, &PROMPT);

    // Extending the exact context.
    model.reset();
    process(&mut model, &PROMPT[..9]);
    assert_eq!(model.retain_kv_prefix(&PROMPT), 9);
    let extended = process(&mut model, &PROMPT[9..]);
    assert_same_logits(&extended, &whole, false, "extended prefix");

    // Going back even one token means starting over.
    let mut other = PROMPT;
    other[12] = 7;
    assert_eq!(model.retain_kv_prefix(&other), 0);
    assert!(model.kv_cache().is_empty());
    assert_eq!(process(&mut model, &PROMPT), whole);
    assert_eq!(model.truncate_kv_cache(PROMPT.len() - 1), 0);
    assert_eq!(process(&mut model, &PROMPT), whole);
}

#[test]
fn prompts_that_do_not_fit_leave_the_context_unchanged() {
    let mut model = dense_model();
    let whole = process(&mut model, &PROMPT);
    model.reset();
    process(&mut model, &PROMPT[..5]);
    assert!(model.forward_prefill_chunk(&[]).is_err());
    assert!(model.forward_prefill_chunk(&[1; 252]).is_err());
    let rest = process(&mut model, &PROMPT[5..]);
    assert_same_logits(&rest, &whole, false, "after refused calls");
}

fn state_bytes(model: &Model) -> u64 {
    model.weights().graph.as_ref().unwrap().state_bytes()
}

#[test]
fn only_the_attention_layers_grow_with_the_context() {
    let mut model = load(&with_context(9), MODEL).unwrap();
    // Three layers of 3 stored convolution rows (256 wide) and 4 heads of 32².
    let recurrent = 3 * (3 * 256 + 4 * 32 * 32) * 4;
    assert_eq!(state_bytes(&model), recurrent);
    process(&mut model, &PROMPT[..2]);
    // One layer of keys and values, two 32-wide KV heads, 9 tokens at most.
    assert_eq!(state_bytes(&model), recurrent + 9 * 2 * 2 * 32 * 4);
}

#[test]
fn every_loading_path_builds_the_same_model() {
    let gguf = header();
    let config = gguf.to_model_config().unwrap();
    let mut reader = Cursor::new(MODEL);
    let expected = process(&mut model(), &PROMPT);
    let (weights, _) = load_model_weights_with_raw(&gguf, &mut reader).unwrap();
    let logits = process(&mut Model::new(config.clone(), weights), &PROMPT);
    assert_eq!(logits, expected);

    let mapped = load_model_weights_zero_copy(&gguf, Arc::new(MODEL)).unwrap();
    assert!(mapped.raw_layers.is_none());
    let logits = process(&mut Model::new(config.clone(), mapped.weights), &PROMPT);
    assert_eq!(logits, expected);

    let weights = load_model_weights(&gguf, &mut reader).unwrap();
    let logits = process(&mut Model::new(config.clone(), weights), &PROMPT);
    assert_eq!(logits, expected);

    // One tensor at a time, as the browser does.
    let packed = packed_tensor_set(&gguf).unwrap();
    assert!(packed.contains("token_embd.weight"));
    let (mut tensors, mut raw) = (HashMap::new(), HashMap::new());
    for info in &gguf.tensors {
        let start = (gguf.tensor_data_offset + info.offset) as usize;
        let bytes = MODEL[start..start + info.byte_size() as usize].to_vec();
        let pack = packed.contains(&info.name);
        let (tensor, weight) = GgufFile::decode_tensor_from_bytes(info, bytes, pack, pack).unwrap();
        tensors.insert(info.name.clone(), tensor);
        raw.extend(weight.map(|w| (info.name.clone(), w)));
    }
    let weights = assemble_packed_weights(&gguf, tensors, raw).unwrap();
    let mut model = weights.into_model(&gguf, config).unwrap();
    assert_eq!(process(&mut model, &PROMPT), expected);
}

#[test]
fn recurrent_layer_list_overrides_the_interval() {
    let list = |flags: &[bool]| {
        let flags = flags.iter().map(|&f| MetadataValue::Bool(f)).collect();
        model_with(&[
            ("attention.recurrent_layers", MetadataValue::Array(flags)),
            ("full_attention_interval", MetadataValue::Uint32(2)),
        ])
    };
    assert!(list(&[true, true, true, false, false]).is_ok());
    // Wrong length, and kinds the tensors do not match.
    assert!(list(&[true, true, true, false]).is_err());
    assert!(list(&[true, false, true, false, false]).is_err());
}

#[test]
fn malformed_metadata_is_refused() {
    use MetadataValue::{Array, Bool, Float32, Int32, String as Text, Uint32};
    let sections = |s: &[i32]| Array(s.iter().copied().map(Int32).collect());
    for (key, value) in [
        ("block_count", Uint32(0)),
        ("block_count", Uint32(1)),
        ("block_count", Uint32(7)),
        ("block_count", Uint32(u32::MAX)),
        ("nextn_predict_layers", Uint32(5)),
        ("nextn_predict_layers", Uint32(9)),
        ("embedding_length", Uint32(0)),
        ("embedding_length", Uint32(96)),
        ("embedding_length", Int32(-64)),
        ("embedding_length", Float32(64.0)),
        ("feed_forward_length", Uint32(u32::MAX)),
        ("context_length", Uint32(0)),
        ("attention.head_count", Uint32(0)),
        ("attention.head_count", Uint32(3)),
        ("attention.head_count_kv", Uint32(0)),
        ("attention.head_count_kv", Uint32(3)),
        ("attention.key_length", Uint32(64)),
        ("attention.value_length", Uint32(16)),
        ("attention.layer_norm_rms_epsilon", Float32(0.0)),
        ("attention.layer_norm_rms_epsilon", Float32(f32::NAN)),
        ("attention.scale", Float32(0.5)),
        ("attention.causal", Bool(false)),
        ("expert_count", Uint32(4)),
        ("rope.dimension_count", Uint32(7)),
        ("rope.dimension_count", Uint32(34)),
        ("rope.freq_base", Float32(-1.0)),
        ("rope.freq_base", Float32(f32::INFINITY)),
        ("rope.scaling.type", Text("yarn".into())),
        ("rope.dimension_sections", sections(&[0, 0, 0, 0])),
        ("rope.dimension_sections", sections(&[2, 1, 1])),
        ("rope.dimension_sections", sections(&[1, 1, 1, 1])),
        ("rope.dimension_sections", sections(&[4, 0, 0, 0])),
        ("rope.dimension_sections", sections(&[-2, 1, 1, 0])),
        ("rope.dimension_sections", Uint32(4)),
        ("full_attention_interval", Uint32(0)),
        ("full_attention_interval", Uint32(3)),
        ("ssm.conv_kernel", Uint32(0)),
        ("ssm.conv_kernel", Uint32(3)),
        ("ssm.conv_kernel", Uint32(u32::MAX)),
        ("ssm.state_size", Uint32(0)),
        ("ssm.state_size", Uint32(u32::MAX)),
        ("ssm.inner_size", Uint32(64)),
        ("ssm.time_step_rank", Uint32(0)),
        ("ssm.group_count", Uint32(0)),
        ("ssm.group_count", Uint32(3)),
        ("ssm.group_count", Uint32(4)),
    ] {
        let label = format!("{key} = {value:?}");
        assert!(model_with(&[(key, value)]).is_err(), "{label}");
    }
    for key in header().metadata.keys() {
        let optional = [
            "qwen35.nextn_predict_layers",
            "qwen35.full_attention_interval",
            "qwen35.vocab_size",
            "tokenizer.ggml.model",
        ];
        let mut gguf = header();
        gguf.metadata.remove(key);
        let loaded = gguf.to_model_config().is_ok();
        // Without the MTP count the fifth block is an unexpected text layer.
        let expected = optional[1..].contains(&key.as_str());
        assert_eq!(loaded, expected, "without {key}");
    }
}

#[test]
fn malformed_tensors_are_refused() {
    let text: Vec<String> = header()
        .tensors
        .iter()
        .map(|t| t.name.clone())
        .filter(|name| !name.starts_with("blk.4."))
        .collect();
    assert_eq!(text.len(), 2 + 3 * 14 + 11);
    for name in &text {
        let change = |edit: fn(&mut GgufFile, usize)| {
            let mut gguf = header();
            let at = gguf.tensors.iter().position(|t| &t.name == name).unwrap();
            edit(&mut gguf, at);
            load(&gguf, MODEL).is_err()
        };
        assert!(change(|g, i| drop(g.tensors.remove(i))), "missing {name}");
        assert!(change(|g, i| g.tensors[i].dimensions[0] += 32), "{name}");
        assert!(change(|g, i| g.tensors[i].dimensions.push(1)), "{name}");
        assert!(change(|g, i| g.tensors[i].dimensions.clear()), "{name}");
        assert!(change(|g, i| g.tensors[i].offset = u64::MAX), "{name}");
        assert!(change(|g, i| g.tensors[i].offset = 1 << 40), "{name}");
        assert!(
            change(|g, i| g.tensors[i].dtype = QuantFormat::Unknown(99)),
            "{name}"
        );
        assert!(
            change(|g, i| g.tensors.push(g.tensors[i].clone())),
            "duplicate {name}"
        );
    }
    let mut gguf = header();
    let mut extra = gguf
        .find_tensor("blk.3.attn_q_norm.weight")
        .unwrap()
        .clone();
    extra.name = "blk.3.attn_q.bias".into();
    gguf.tensors.push(extra);
    let error = load(&gguf, MODEL).err().unwrap();
    assert!(error.to_string().contains("unexpected tensor"), "{error}");
}

#[test]
fn damaged_files_give_errors_instead_of_panics() {
    let try_load = |bytes: &[u8]| {
        let mut reader = Cursor::new(bytes);
        let gguf = GgufFile::parse_header(&mut reader)?;
        load(&gguf, bytes)
    };
    for len in (0..MODEL.len()).step_by(1499) {
        assert!(try_load(&MODEL[..len]).is_err(), "truncated to {len}");
    }
    // Deterministic single-byte damage across the header.
    let header_len = header().tensor_data_offset as usize;
    let mut seed = 35u32;
    let mut next = || {
        seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (seed >> 8) as usize
    };
    let mut bytes = MODEL.to_vec();
    for _ in 0..1500 {
        let at = next() % header_len;
        bytes[at] = next() as u8;
        if let Ok(mut model) = try_load(&bytes) {
            let _ = model.forward_prefill_chunk(&[1, 2, 3]);
        }
        bytes[at] = MODEL[at];
    }
}

/// Needs a local Qwen3.5 GGUF and the reference `export_reference.py` writes
/// for it:
/// `QWEN35_GGUF=model.gguf QWEN35_REFERENCE=model.reference.json
///  cargo test --release -p flarellm-loader --test qwen35 -- --ignored`
#[test]
#[ignore = "needs a downloaded model"]
fn real_model_matches_llama_cpp() {
    let path = |name: &str| std::env::var(name).unwrap_or_else(|_| panic!("set {name}"));
    let mut file = std::io::BufReader::new(std::fs::File::open(path("QWEN35_GGUF")).unwrap());
    let gguf = GgufFile::parse_header(&mut file).unwrap();
    let mut config = gguf.to_model_config().unwrap();
    config.max_seq_len = 512;
    let (weights, _) = load_model_weights_with_raw(&gguf, &mut file).unwrap();
    let mut model = Model::new(config, weights);
    let reference = std::fs::read_to_string(path("QWEN35_REFERENCE")).unwrap();
    let reference: serde_json::Value = serde_json::from_str(&reference).unwrap();
    let bound = |name: &str| reference["tolerance"][name].as_f64().unwrap() as f32;
    let (absolute, relative) = (bound("absolute"), bound("relative"));
    for run in reference["runs"].as_array().unwrap() {
        let ids: Vec<u32> = serde_json::from_value(run["promptIds"].clone()).unwrap();
        model.reset();
        let mut logits = process(&mut model, &ids);
        let mut largest = 0.0f32;
        for (i, step) in run["steps"].as_array().unwrap().iter().enumerate() {
            let token = step["token"].as_u64().unwrap() as u32;
            let indices = step["logitIndices"].as_array().unwrap();
            for (index, expected) in indices.iter().zip(step["logits"].as_array().unwrap()) {
                let actual = logits[index.as_u64().unwrap() as usize];
                let expected = expected.as_f64().unwrap() as f32;
                let error = (actual - expected).abs();
                largest = largest.max(error);
                assert!(
                    error <= absolute + relative * expected.abs(),
                    "step {i} logit {index}: {actual} vs {expected}"
                );
            }
            assert_eq!(argmax(&logits), token, "step {i}");
            logits = decode(&mut model, token);
        }
        println!("{} prompt tokens, largest error {largest}", ids.len());
    }
}
