//! Gemma 4 (E2B layout) against independent llama.cpp references. See
//! `fixtures/gemma4/README.md`.
use std::{
    collections::HashMap,
    io::Cursor,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
};

use flare_core::{
    config::Architecture,
    error::ModelError,
    generate::Generator,
    model::{Model, RawWeight},
    sampling::SamplingParams,
    tensor::Tensor,
    weight_bytes::ByteSource,
};
use flare_loader::{
    gguf::{GgufError, GgufFile, MetadataValue, TensorInfo},
    quantize::QuantFormat,
    weights::{
        assemble_file_backed_weights, assemble_packed_weights, file_backed_tensor,
        load_model_weights, load_model_weights_with_raw, load_model_weights_zero_copy,
        matmul_skip_set, packed_tensor_set,
    },
};

/// F32 matrices: rounding is small, so logits are compared closely.
const MODEL: &[u8] = include_bytes!("fixtures/gemma4/e2b-f32.gguf");
/// The tensor formats of the official Q4_0 file.
const PACKED: &[u8] = include_bytes!("fixtures/gemma4/e2b-q4_0.gguf");
const CONTEXT: usize = 512;
/// Every reference token of the F32 model wins by more than twice this.
const F32_BOUND: f32 = 0.05;
/// The reference engine rounds the inputs of packed matrices to 8 bits and
/// differs from itself by up to 0.8 when it splits the same prompt differently.
const PACKED_BOUND: f32 = 1.0;

fn parse(model: &[u8]) -> GgufFile {
    GgufFile::parse_header(&mut Cursor::new(model)).unwrap()
}

fn header() -> GgufFile {
    parse(MODEL)
}

fn try_load(gguf: &GgufFile, source: ByteSource, context: usize) -> Result<Model, GgufError> {
    let mut config = gguf.to_model_config()?;
    let loaded = load_model_weights_zero_copy(gguf, source)?;
    config.max_seq_len = context;
    Ok(Model::new(config, loaded.weights))
}

fn load(gguf: &GgufFile) -> Model {
    try_load(gguf, Arc::new(MODEL), CONTEXT).unwrap()
}

/// Process one chunk after the current context.
fn feed(model: &mut Model, tokens: &[u32]) -> Vec<f32> {
    model.forward_prefill_chunk(tokens).unwrap().data().to_vec()
}

struct Case {
    prompt: Vec<u32>,
    steps: Vec<(u32, Vec<f32>)>,
}

fn cases() -> Vec<Case> {
    parse_cases(include_str!("fixtures/gemma4/e2b-f32.json"))
}

fn parse_cases(json: &str) -> Vec<Case> {
    let reference: serde_json::Value = serde_json::from_str(json).unwrap();
    let floats = |v: &serde_json::Value| serde_json::from_value::<Vec<f32>>(v.clone()).unwrap();
    reference["cases"]
        .as_array()
        .unwrap()
        .iter()
        .map(|case| Case {
            prompt: serde_json::from_value(case["promptIds"].clone()).unwrap(),
            steps: case["steps"]
                .as_array()
                .unwrap()
                .iter()
                .map(|s| (s["token"].as_u64().unwrap() as u32, floats(&s["logits"])))
                .collect(),
        })
        .collect()
}

fn argmax(values: &[f32]) -> u32 {
    let best = values.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1));
    best.unwrap().0 as u32
}

/// Logits outside the reference bound, following the reference tokens.
/// Greedy tokens must match too when `exact`.
fn misses(model: &mut Model, case: &Case, bound: f32, exact: bool) -> usize {
    model.reset();
    let mut misses = 0;
    let mut worst = 0f32;
    let mut logits = feed(model, &case.prompt);
    for (step, (token, expected)) in case.steps.iter().enumerate() {
        if exact {
            assert_eq!(argmax(&logits), *token, "step {step}");
        }
        assert_eq!(logits.len(), expected.len());
        for (actual, value) in logits.iter().zip(expected) {
            let error = (actual - value).abs();
            worst = worst.max(error);
            misses += usize::from(error.is_nan() || error > bound);
        }
        logits = model
            .forward(*token, case.prompt.len() + step)
            .data()
            .to_vec();
    }
    eprintln!(
        "{} prompt tokens: {misses} misses, max error {worst}",
        case.prompt.len()
    );
    misses
}

#[test]
fn matches_the_independent_reference() {
    let mut model = load(&header());
    for case in cases() {
        assert_eq!(misses(&mut model, &case, F32_BOUND, true), 0);
    }
}

#[test]
fn packed_formats_match_the_independent_reference() {
    let mut model = try_load(&parse(PACKED), Arc::new(PACKED), CONTEXT).unwrap();
    for case in parse_cases(include_str!("fixtures/gemma4/e2b-q4_0.json")) {
        assert_eq!(misses(&mut model, &case, PACKED_BOUND, false), 0);
    }
}

#[test]
fn each_architecture_feature_is_needed_to_match() {
    let set = |key: &str, value: MetadataValue| {
        let mut gguf = header();
        gguf.metadata.insert(format!("gemma4.{key}"), value);
        gguf
    };
    let variants = [
        (
            "wider sliding window",
            set("attention.sliding_window", MetadataValue::Uint32(9)),
        ),
        (
            "sliding rope base",
            set("rope.freq_base_swa", MetadataValue::Float32(1e6)),
        ),
        (
            "global rope base",
            set("rope.freq_base", MetadataValue::Float32(1e4)),
        ),
        (
            "logit cap",
            set("final_logit_softcapping", MetadataValue::Float32(60.0)),
        ),
        ("output scale", {
            let mut gguf = header();
            gguf.tensors
                .retain(|t| t.name != "blk.5.layer_output_scale.weight");
            // The last layer's scale cancels in the output norm, so drop another.
            gguf.tensors
                .retain(|t| t.name != "blk.0.layer_output_scale.weight");
            gguf
        }),
    ];
    let case = &cases()[1];
    for (name, gguf) in variants {
        let misses = misses(&mut load(&gguf), case, F32_BOUND, false);
        assert!(misses > 50, "{name}: only {misses} misses");
    }
}

#[test]
fn chunking_does_not_change_logits() {
    let mut model = load(&header());
    for case in cases() {
        model.reset();
        let whole = feed(&mut model, &case.prompt);
        for size in [1, 7, 299] {
            model.reset();
            let mut logits = Vec::new();
            for chunk in case.prompt.chunks(size) {
                logits = feed(&mut model, chunk);
            }
            assert_eq!(whole, logits, "chunks of {size}");
        }
    }
}

#[test]
fn reused_context_matches_a_fresh_one() {
    let mut model = load(&header());
    let prompt = &cases()[2].prompt;
    let next = [5, 6, 7];
    // 300 tokens leave positions 36.. in the 264-position sliding caches, so
    // a kept prefix must end at 43 or later for a window of 8.
    for (keep, kept) in [(299, 299), (100, 100), (43, 43), (42, 0), (1, 0)] {
        model.reset();
        feed(&mut model, &prompt[..keep]);
        let expected = feed(&mut model, &next);
        model.reset();
        feed(&mut model, prompt);
        assert_eq!(model.truncate_kv_cache(keep), kept, "keep {keep}");
        assert_eq!(model.kv_cache().len(), kept);
        if kept == 0 {
            feed(&mut model, &prompt[..keep]);
        }
        assert_eq!(feed(&mut model, &next), expected, "keep {keep}");
    }
    // A second cut must still account for what the longest run overwrote.
    model.reset();
    feed(&mut model, prompt);
    assert_eq!(model.truncate_kv_cache(100), 100);
    assert_eq!(model.truncate_kv_cache(42), 0);
    // A short context keeps everything.
    feed(&mut model, &prompt[..200]);
    let mut changed = prompt[..200].to_vec();
    changed[1] ^= 1;
    assert_eq!(model.retain_kv_prefix(&changed), 1);
}

#[test]
fn a_full_context_drops_the_oldest_positions() {
    let long = &cases()[2].prompt[..60];
    let graph = || {
        let loaded = load_model_weights_zero_copy(&header(), Arc::new(MODEL)).unwrap();
        let mut graph = loaded.weights.graph.unwrap();
        graph.allocate(16);
        graph
    };
    let expected = graph().forward(long, 0);
    let mut single = graph();
    let mut logits = Vec::new();
    for (pos, &token) in long.iter().enumerate() {
        logits = single.forward(&[token], pos);
    }
    assert_eq!(expected, logits);
    // Positions before the context are gone, so only the full length is kept.
    assert_eq!(single.keep_prefix(60), 60);
    assert_eq!(single.keep_prefix(50), 0);
    assert!(logits.iter().all(|v| v.is_finite()));
}

#[test]
fn config_describes_the_model() {
    let gguf = header();
    let config = gguf.to_model_config().unwrap();
    assert_eq!(config.architecture, Architecture::Gemma4);
    assert_eq!((config.num_layers, config.head_dim), (6, 64));
    assert_eq!(config.max_seq_len, 1024);
    for token in [1, 106, 50] {
        assert!(config.is_eos_token(token, None));
    }
    assert!(!config.is_eos_token(2, Some(1)));
    // Two sliding layers of 264 positions and two global ones of 512, each
    // with one head of keys and one of values.
    let expected = (2 * 264 * 32 + 2 * 512 * 64) * 2 * 4;
    let model = load(&gguf);
    let graph = model.weights().graph.as_ref().unwrap();
    assert_eq!(graph.state_bytes(), expected);
}

#[test]
fn loaders_that_copy_tensors_refuse_the_model() {
    let gguf = parse(PACKED);
    let mut reader = Cursor::new(PACKED);
    assert!(load_model_weights(&gguf, &mut reader).is_err());
    assert!(load_model_weights_with_raw(&gguf, &mut reader).is_err());
    assert!(matmul_skip_set(&gguf).is_err());
    // Without a way to read the file.
    let (tensors, raw) = stream_tensors(&gguf);
    assert!(assemble_packed_weights(&gguf, tensors, raw).is_err());
    // A tensor that was never loaded, even an optional one.
    let (mut tensors, raw) = stream_tensors(&gguf);
    tensors.remove("blk.0.layer_output_scale.weight").unwrap();
    let read = Box::new(|_: u64, _: &mut [u8]| Ok(()));
    assert!(assemble_file_backed_weights(&gguf, tensors, raw, read).is_err());
    // Any other tensor formats.
    assert!(packed_tensor_set(&header()).is_err());
}

type Loaded = (HashMap<String, Tensor>, HashMap<String, RawWeight>);

/// Load one tensor at a time, as the browser does, except the per-layer table.
fn stream_tensors(gguf: &GgufFile) -> Loaded {
    let table = file_backed_tensor(gguf).unwrap();
    assert_eq!(table.name, "per_layer_token_embd.weight");
    let keep_packed = packed_tensor_set(gguf).unwrap();
    let (mut tensors, mut raw) = Loaded::default();
    for info in gguf.tensors.iter().filter(|t| t.name != table.name) {
        let start = (gguf.tensor_data_offset + info.offset) as usize;
        let bytes = PACKED[start..start + info.byte_size() as usize].to_vec();
        let packed = keep_packed.contains(&info.name);
        let (tensor, weight) =
            GgufFile::decode_tensor_from_bytes(info, bytes, packed, packed).unwrap();
        raw.extend(weight.map(|w| (info.name.clone(), w)));
        tensors.insert(info.name.clone(), tensor);
    }
    (tensors, raw)
}

/// `fail` makes every read of the file fail while it is set.
fn load_streamed(fail: Arc<AtomicBool>) -> Result<Model, GgufError> {
    let gguf = parse(PACKED);
    let (tensors, raw) = stream_tensors(&gguf);
    let table = file_backed_tensor(&gguf).unwrap();
    let first = gguf.tensor_data_offset + table.offset;
    let range = first..first + table.byte_size();
    let read = move |offset: u64, out: &mut [u8]| {
        assert!(range.contains(&offset) && offset + out.len() as u64 <= range.end);
        if fail.load(Ordering::Relaxed) {
            return Err("the file is gone".to_string());
        }
        out.copy_from_slice(&PACKED[offset as usize..][..out.len()]);
        Ok(())
    };
    let loaded = assemble_file_backed_weights(&gguf, tensors, raw, Box::new(read))?;
    let mut config = gguf.to_model_config()?;
    config.max_seq_len = CONTEXT;
    Ok(Model::new(config, loaded.weights))
}

#[test]
fn a_model_loaded_one_tensor_at_a_time_equals_the_mapped_one() {
    let mut streamed = load_streamed(Arc::default()).unwrap();
    let mut mapped = try_load(&parse(PACKED), Arc::new(PACKED), CONTEXT).unwrap();
    for case in parse_cases(include_str!("fixtures/gemma4/e2b-q4_0.json")) {
        assert_eq!(misses(&mut streamed, &case, PACKED_BOUND, false), 0);
        mapped.reset();
        streamed.reset();
        assert_eq!(
            feed(&mut streamed, &case.prompt),
            feed(&mut mapped, &case.prompt)
        );
    }
}

#[test]
fn a_failed_file_read_is_an_error_for_a_gpu_too() {
    let fail = Arc::new(AtomicBool::new(false));
    let model = load_streamed(fail.clone()).unwrap();
    let graph = model.weights().graph.as_ref().unwrap();
    // A row is the token's embedding and its row of the per-layer table.
    let width = graph.gpu_graph().unwrap().scratch;
    let input = graph.gpu_input(&[3, 4]).unwrap();
    assert!(width.contains(&(input.len() / 2)));
    assert_eq!(graph.gpu_input(&[4]).unwrap(), input[input.len() / 2..]);
    fail.store(true, Ordering::Relaxed);
    let error = graph.gpu_input(&[3]).unwrap_err();
    assert!(matches!(&error, ModelError::WeightRead(e) if e.contains("gone")));
}

#[test]
fn a_failed_file_read_is_an_error_and_leaves_a_usable_model() {
    let fail = Arc::new(AtomicBool::new(false));
    let mut model = load_streamed(fail.clone()).unwrap();
    let expected = feed(&mut model, &[1, 2, 3]);
    fail.store(true, Ordering::Relaxed);

    let error = model.forward_prefill_chunk(&[4]).unwrap_err();
    assert!(matches!(&error, ModelError::WeightRead(e) if e.contains("gone")));
    assert_eq!(model.kv_cache().len(), 0);
    assert!(!model.has_error());

    // Methods without an error result keep it, however often they are called.
    model.forward(1, 0);
    model.forward(2, 1);
    assert!(matches!(
        model.take_error(),
        Some(ModelError::WeightRead(_))
    ));
    model.warmup();
    assert!(model.take_error().is_some());

    let mut generator = Generator::new(&mut model, SamplingParams::default());
    let tokens = generator.generate(&[1, 2, 3], 4, None, || 0.5, |_, _| true);
    assert!(tokens.is_empty());
    assert!(model.take_error().is_some());

    // The first token comes from the prompt, the next one needs a read.
    fail.store(false, Ordering::Relaxed);
    model.reset();
    let mut generator = Generator::new(&mut model, SamplingParams::default());
    let tokens = generator.generate(
        &[1, 2, 3],
        4,
        None,
        || 0.5,
        |_, _| {
            fail.store(true, Ordering::Relaxed);
            true
        },
    );
    assert_eq!(tokens.len(), 1);
    assert!(model.take_error().is_some());

    fail.store(false, Ordering::Relaxed);
    model.reset();
    assert_eq!(feed(&mut model, &[1, 2, 3]), expected);
}

#[test]
fn unsupported_and_malformed_files_are_errors() {
    use MetadataValue::{Array, Bool, Float32, String as Text, Uint32};
    let changed = |edit: &dyn Fn(&mut GgufFile)| {
        let mut gguf = header();
        edit(&mut gguf);
        gguf
    };
    for (key, value) in [
        ("expert_count", Uint32(8)),
        ("attention.causal", Bool(false)),
        ("rope.scaling.type", Text("yarn".into())),
        ("block_count", Uint32(0)),
        ("block_count", Uint32(u32::MAX)),
        ("block_count", Uint32(5)),
        ("attention.shared_kv_layers", Uint32(6)),
        ("attention.shared_kv_layers", Uint32(5)),
        ("attention.shared_kv_layers", Uint32(3)),
        ("embedding_length_per_layer_input", Uint32(0)),
        ("embedding_length", Uint32(u32::MAX)),
        ("attention.key_length", Uint32(32)),
        ("rope.dimension_count", Uint32(16)),
        ("attention.head_count", Uint32(0)),
        ("attention.head_count_kv", Uint32(0)),
        ("attention.head_count_kv", Uint32(2)),
        ("attention.sliding_window", Uint32(0)),
        ("attention.sliding_window", Float32(8.0)),
        ("attention.sliding_window_pattern", Array(vec![Bool(true)])),
        ("feed_forward_length", Array(vec![Uint32(64); 5])),
        ("rope.freq_base", Float32(f32::NAN)),
        ("rope.freq_base_swa", Float32(-1.0)),
        ("final_logit_softcapping", Float32(f32::INFINITY)),
        ("attention.layer_norm_rms_epsilon", Float32(0.0)),
        ("context_length", Uint32(0)),
    ] {
        let gguf = changed(&|g| {
            g.metadata.insert(format!("gemma4.{key}"), value.clone());
        });
        assert!(gguf.to_model_config().is_err(), "{key} = {value:?}");
    }
    let keys: Vec<String> = header().metadata.keys().cloned().collect();
    for key in keys {
        let optional = [
            "gemma4.vocab_size",
            "gemma4.rope.freq_base_swa",
            "gemma4.final_logit_softcapping",
            "tokenizer.ggml.model",
        ];
        let gguf = changed(&|g| {
            g.metadata.remove(&key);
        });
        let ok = gguf.to_model_config().is_ok();
        assert_eq!(ok, optional.contains(&key.as_str()), "without {key}");
    }
    for index in 0..header().tensors.len() {
        let name = header().tensors[index].name.clone();
        let removed = changed(&|g| {
            g.tensors.remove(index);
        });
        assert_eq!(
            removed.to_model_config().is_ok(),
            name.contains("layer_output_scale"),
            "without {name}"
        );
        for edit in [
            (|t: &mut TensorInfo| t.dimensions[0] += 32) as fn(&mut TensorInfo),
            |t| t.dimensions.push(2),
            |t| t.dimensions.clear(),
            |t| t.dtype = QuantFormat::Unknown(99),
        ] {
            let gguf = changed(&|g| edit(&mut g.tensors[index]));
            assert!(gguf.to_model_config().is_err(), "{name}");
        }
        for offset in [u64::MAX, u64::MAX / 2, MODEL.len() as u64] {
            let gguf = changed(&|g| g.tensors[index].offset = offset);
            let loaded = load_model_weights_zero_copy(&gguf, Arc::new(MODEL));
            assert!(loaded.is_err(), "{name} at {offset}");
        }
    }
    for name in [
        "blk.0.ffn_gate_inp.weight",
        "blk.0.attn_q.bias",
        "output.weight",
        "output_norm.weight",
    ] {
        let gguf = changed(&|g| {
            g.tensors.push(TensorInfo {
                name: name.into(),
                dimensions: vec![64],
                dtype: QuantFormat::F32,
                offset: 0,
            })
        });
        assert!(gguf.to_model_config().is_err(), "extra {name}");
    }
    let truncated = Arc::new(&MODEL[..MODEL.len() - 1]);
    assert!(load_model_weights_zero_copy(&header(), truncated).is_err());
}

#[test]
fn sharing_layers_may_carry_unused_key_value_tensors() {
    let mut gguf = header();
    for part in ["attn_k", "attn_v", "attn_k_norm"] {
        let mut extra = gguf
            .find_tensor(&format!("blk.2.{part}.weight"))
            .unwrap()
            .clone();
        extra.name = format!("blk.4.{part}.weight");
        gguf.tensors.push(extra);
    }
    assert_eq!(misses(&mut load(&gguf), &cases()[0], F32_BOUND, true), 0);
}

/// Any gemma4 GGUF against a JSON file written by `export_reference.py`.
#[test]
#[ignore = "requires a gemma4 GGUF and its llama.cpp reference; set GEMMA4_GGUF and GEMMA4_REFERENCE"]
fn real_model_matches_its_reference() {
    let path = std::env::var("GEMMA4_GGUF").expect("GEMMA4_GGUF");
    let json = std::env::var("GEMMA4_REFERENCE").expect("GEMMA4_REFERENCE");
    let bound = std::env::var("GEMMA4_BOUND").map_or(1.0, |v| v.parse().unwrap());
    let (gguf, source) = flare_loader::mmap::open_gguf(path).unwrap();
    let mut model = try_load(&gguf, source, CONTEXT).unwrap();
    for case in parse_cases(&std::fs::read_to_string(json).unwrap()) {
        assert_eq!(misses(&mut model, &case, bound, true), 0);
    }
}
