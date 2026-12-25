//! Nanbeige 4.x against independent llama.cpp and Hugging Face references.
//! See `fixtures/nanbeige/README.md`.
use std::sync::Arc;

use flare_core::arch::nanbeige::NanbeigeModel;
use flare_core::chat::{ChatMessage, ChatTemplate};
use flare_core::tokenizer::Tokenizer;
use flare_loader::arch::nanbeige::{config_from_gguf, load};
use flare_loader::arch::nanbeige_tokenizer::NanbeigeTokenizer;
use flare_loader::gguf::{GgufFile, MetadataValue, TensorInfo};
use flare_loader::quantize::QuantFormat;
use serde_json::Value;

const GQA: &[u8] = include_bytes!("fixtures/nanbeige/gqa.gguf");
const Q4KM: &[u8] = include_bytes!("fixtures/nanbeige/q4km.gguf");

fn header(model: &'static [u8]) -> GgufFile {
    GgufFile::parse_header(&mut std::io::Cursor::new(model)).unwrap()
}

fn set(gguf: &mut GgufFile, key: &str, value: MetadataValue) {
    gguf.metadata.insert(format!("nanbeige.{key}"), value);
}

fn model(bytes: &'static [u8], loops: u32, skip: bool) -> NanbeigeModel {
    let mut gguf = header(bytes);
    set(&mut gguf, "num_loops", MetadataValue::Uint32(loops));
    set(&mut gguf, "skip_loop_final_norm", MetadataValue::Bool(skip));
    load(&gguf, Arc::new(bytes), 64).unwrap()
}

fn argmax(values: &[f32]) -> u32 {
    values
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .unwrap()
        .0 as u32
}

fn ids(value: &Value) -> Vec<u32> {
    serde_json::from_value(value.clone()).unwrap()
}

struct Comparison {
    max_error: f32,
    logits_outside: usize,
    tokens_wrong: usize,
}

/// Feed the reference's own tokens and compare every decision and logit.
fn compare(model: &mut NanbeigeModel, case: &Value, tolerance: &Value) -> Comparison {
    let bound = |key: &str| tolerance[key].as_f64().unwrap() as f32;
    let (absolute, relative) = (bound("absolute"), bound("relative"));
    let prompt = ids(&case["promptIds"]);
    let mut result = Comparison {
        max_error: 0.0,
        logits_outside: 0,
        tokens_wrong: 0,
    };
    model.reset();
    let mut logits = model.forward(&prompt, 0).unwrap();
    for step in case["steps"].as_array().unwrap() {
        let token = step["token"].as_u64().unwrap() as u32;
        result.tokens_wrong += usize::from(argmax(&logits) != token);
        if let Some(expected) = step["logits"].as_array() {
            let indices: Vec<usize> = match step["logitIndices"].as_array() {
                Some(list) => list.iter().map(|i| i.as_u64().unwrap() as usize).collect(),
                None => (0..logits.len()).collect(),
            };
            assert_eq!(indices.len(), expected.len());
            for (i, value) in indices.into_iter().zip(expected) {
                let value = value.as_f64().unwrap() as f32;
                let error = (logits[i] - value).abs();
                result.max_error = result.max_error.max(error);
                result.logits_outside += usize::from(error > absolute + relative * value.abs());
            }
        }
        logits = model.forward(&[token], model.len()).unwrap();
    }
    result
}

fn check_fixture(bytes: &'static [u8], json: &str) {
    let reference: Value = serde_json::from_str(json).unwrap();
    for case in reference["cases"].as_array().unwrap() {
        let loops = case["numLoops"].as_u64().unwrap() as u32;
        let skip = case["skipLoopFinalNorm"].as_bool().unwrap();
        let result = compare(
            &mut model(bytes, loops, skip),
            case,
            &reference["tolerance"],
        );
        let label = format!("loops={loops} skip={skip}");
        eprintln!("{label}: max logit error {:.4}", result.max_error);
        assert_eq!(result.tokens_wrong, 0, "{label}: greedy tokens");
        assert_eq!(result.logits_outside, 0, "{label}: logits");
    }
}

#[test]
fn q8_0_and_f32_match_llama_cpp_for_every_loop_setting() {
    check_fixture(GQA, include_str!("fixtures/nanbeige/gqa.json"));
}

#[test]
fn the_official_q4_k_m_type_mix_matches_llama_cpp() {
    check_fixture(Q4KM, include_str!("fixtures/nanbeige/q4km.json"));
}

/// The references tell the loop settings apart, so a model that ignored one
/// of them could not pass.
#[test]
fn other_loop_settings_fail_the_reference() {
    let reference: Value =
        serde_json::from_str(include_str!("fixtures/nanbeige/gqa.json")).unwrap();
    let case = &reference["cases"][1];
    assert_eq!(case["numLoops"], 2);
    for (loops, skip) in [(1, false), (3, false), (2, true)] {
        let result = compare(&mut model(GQA, loops, skip), case, &reference["tolerance"]);
        assert!(
            result.logits_outside > 192,
            "loops={loops} skip={skip}: only {} logits differ",
            result.logits_outside
        );
    }
}

fn max_difference(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max)
}

fn assert_close(a: &[f32], b: &[f32], bound: f32, label: &str) {
    let error = max_difference(a, b);
    eprintln!("{label}: max difference {error:e}");
    assert!(error <= bound, "{label}: {error}");
    assert_eq!(argmax(a), argmax(b), "{label}");
}

/// The same model with every matrix stored as f32.
fn dense(bytes: &'static [u8]) -> NanbeigeModel {
    let mut gguf = header(bytes);
    let tensors = gguf
        .load_all_tensors(&mut std::io::Cursor::new(bytes))
        .unwrap();
    let mut data: Vec<u8> = Vec::new();
    for info in &mut gguf.tensors {
        info.offset = data.len() as u64;
        info.dtype = QuantFormat::F32;
        data.extend(
            tensors[&info.name]
                .data()
                .iter()
                .flat_map(|x| x.to_le_bytes()),
        );
    }
    gguf.tensor_data_offset = 0;
    load(&gguf, Arc::new(data), 64).unwrap()
}

/// Splitting a prompt must not change the result.
///
/// Batches under four tokens use other kernels, which add in another order.
/// For f32 matrices that is all there is. Packed kernels also round their
/// input to 8 bits, so a difference of 1e-7 can now and then move an input
/// value to the next step, hence their wider bound.
#[test]
fn whole_chunked_and_single_token_prompts_agree() {
    let prompt: Vec<u32> = (0..40).map(|i| (i * i * 7 + 3 * i + 1) % 128).collect();
    for (name, mut model, bound) in [
        ("gqa", model(GQA, 2, false), 0.05),
        ("gqa as f32", dense(GQA), 1e-4),
        ("q4km as f32", dense(Q4KM), 1e-4),
        ("q4km", model(Q4KM, 2, false), 0.05),
    ] {
        let whole = model.forward(&prompt, 0).unwrap();
        let next_whole = model.forward(&[5], 40).unwrap();
        for size in [1, 3, 4, 17] {
            model.reset();
            let mut last = Vec::new();
            for chunk in prompt.chunks(size) {
                last = model.forward(chunk, model.len()).unwrap();
            }
            assert_close(&whole, &last, bound, &format!("{name}, chunks of {size}"));
            let next = model.forward(&[5], 40).unwrap();
            assert_close(&next_whole, &next, bound, &format!("{name}, after {size}"));
        }
    }
}

#[test]
fn reusing_a_prefix_equals_a_fresh_context() {
    for bytes in [GQA, Q4KM] {
        let mut model = model(bytes, 2, false);
        let first: Vec<u32> = (0..30).map(|i| (i * 11 + 5) % 128).collect();
        model.forward(&first, 0).unwrap();
        // Keep 12 tokens and continue with others: nothing of the dropped
        // ones may remain in either loop.
        assert_eq!(model.keep_prefix(12), 12);
        let tail = [9, 100, 3, 77];
        let reused = model.forward(&tail, 12).unwrap();
        model.reset();
        let fresh = [&first[..12], &tail].concat();
        assert_close(
            &reused,
            &model.forward(&fresh, 0).unwrap(),
            0.05,
            "reused context",
        );
    }
}

#[test]
fn weights_are_borrowed_and_only_the_context_grows_with_loops() {
    let two = model(GQA, 2, false);
    let four = model(GQA, 4, false);
    // 2 layers x loops x (keys + values) x 2 heads x 32 x 64 tokens x f32.
    assert_eq!(two.state_bytes(), 2 * 2 * 2 * 2 * 32 * 64 * 4);
    assert_eq!(four.state_bytes(), 2 * two.state_bytes());
    let source: flare_core::weight_bytes::ByteSource = Arc::new(GQA);
    let _model = load(&header(GQA), source.clone(), 8).unwrap();
    // 14 Q8_0 matrices for 2 layers and 2 loops: one view each, no copies.
    assert_eq!(Arc::strong_count(&source), 1 + 14);
}

#[test]
fn malformed_files_are_errors() {
    use MetadataValue::*;
    let good = header(GQA);
    let config = config_from_gguf(&good).unwrap();
    assert_eq!((config.num_layers, config.num_loops), (2, 2));
    assert_eq!((config.hidden_dim, config.num_heads), (64, 4));
    assert_eq!((config.head_dim, config.rope_theta), (32, 1.2e8));
    for (key, value) in [
        ("num_loops", Uint32(0)),
        ("num_loops", Uint32(257)),
        ("num_loops", Uint32(u32::MAX)),
        ("num_loops", Uint64(u64::MAX)),
        ("num_loops", Int32(-1)),
        ("num_loops", Float32(2.0)),
        ("skip_loop_final_norm", Uint32(0)),
        ("block_count", Uint32(0)),
        ("block_count", Uint32(1)),
        ("block_count", Uint32(3)),
        ("block_count", Uint32(u32::MAX)),
        ("embedding_length", Uint32(0)),
        ("embedding_length", Uint32(128)),
        ("embedding_length", Uint64(u64::MAX)),
        ("feed_forward_length", Uint32(95)),
        ("attention.head_count", Uint32(0)),
        ("attention.head_count", Uint32(8)),
        ("attention.head_count_kv", Uint32(0)),
        ("attention.head_count_kv", Uint32(3)),
        ("attention.head_count_kv", Array(vec![Uint32(2), Uint32(2)])),
        ("attention.key_length", Uint32(0)),
        ("attention.key_length", Uint32(31)),
        ("attention.value_length", Uint32(16)),
        ("rope.dimension_count", Uint32(16)),
        ("rope.freq_base", Float32(0.0)),
        ("rope.freq_base", Float32(f32::NAN)),
        ("rope.scaling.type", String("yarn".into())),
        ("attention.layer_norm_rms_epsilon", Float32(-1.0)),
        ("attention.scale", Float32(0.5)),
        ("context_length", Uint32(0)),
        ("context_length", Uint64(u64::MAX)),
        ("expert_count", Uint32(4)),
        ("vocab_size", Uint32(127)),
    ] {
        let mut gguf = header(GQA);
        let label = format!("{key} = {value:?}");
        set(&mut gguf, key, value);
        assert!(config_from_gguf(&gguf).is_err(), "{label}");
        assert!(load(&gguf, Arc::new(GQA), 64).is_err(), "{label}");
    }
    for key in [
        "embedding_length",
        "block_count",
        "feed_forward_length",
        "context_length",
        "attention.head_count",
        "attention.key_length",
        "attention.layer_norm_rms_epsilon",
        "rope.freq_base",
    ] {
        let mut gguf = header(GQA);
        gguf.metadata.remove(&format!("nanbeige.{key}"));
        assert!(config_from_gguf(&gguf).is_err(), "without {key}");
    }
    for name in [
        "blk.0.attn_q.bias",
        "rope_freqs.weight",
        "blk.2.ffn_up.weight",
    ] {
        let mut gguf = header(GQA);
        gguf.tensors.push(TensorInfo {
            name: name.into(),
            dimensions: vec![64],
            dtype: QuantFormat::F32,
            offset: 0,
        });
        let error = config_from_gguf(&gguf).unwrap_err().to_string();
        assert!(error.contains(name), "{error}");
    }
    for index in 0..good.tensors.len() {
        type Edit = fn(&mut GgufFile, usize);
        let edits: [Edit; 5] = [
            |g, i| drop(g.tensors.remove(i)),
            |g, i| g.tensors[i].dimensions[0] += 1,
            |g, i| g.tensors[i].dimensions = vec![u64::MAX, u64::MAX],
            |g, i| g.tensors[i].dtype = QuantFormat::Unknown(99),
            |g, i| {
                let copy = g.tensors[i].name.clone();
                let other = (i + 1) % g.tensors.len();
                g.tensors[other].name = copy;
            },
        ];
        for (case, edit) in edits.iter().enumerate() {
            let mut gguf = header(GQA);
            let name = gguf.tensors[index].name.clone();
            edit(&mut gguf, index);
            // Without an output layer the embedding is used for it.
            if case == 0 && name == "output.weight" {
                assert!(load(&gguf, Arc::new(GQA), 64).is_ok());
                continue;
            }
            assert!(config_from_gguf(&gguf).is_err(), "{name} edit {case}");
        }
        let mut gguf = header(GQA);
        gguf.tensors[index].offset = u64::MAX - 8;
        assert!(load(&gguf, Arc::new(GQA), 64).is_err());
    }
    // A truncated file, and a context the model was not trained for.
    assert!(load(&good, Arc::new(&GQA[..GQA.len() - 64]), 64).is_err());
    assert!(load(&good, Arc::new(GQA), 0).is_err());
    assert!(load(&good, Arc::new(GQA), 257).is_err());
}

// Tokenizer and chat prompts.

fn prompts() -> Value {
    serde_json::from_str(include_str!("fixtures/nanbeige/prompts.json")).unwrap()
}

/// The recorded part of the real vocabulary, at its real IDs.
fn vocabulary() -> GgufFile {
    let recorded: Value =
        serde_json::from_str(include_str!("fixtures/nanbeige/vocabulary.json")).unwrap();
    let count = recorded["vocabSize"].as_u64().unwrap() as usize;
    let mut tokens: Vec<MetadataValue> = (0..count)
        .map(|i| MetadataValue::String(format!("[PAD{i}]")))
        .collect();
    let mut scores = vec![MetadataValue::Float32(-10000.0); count];
    let mut types = vec![MetadataValue::Int32(5); count];
    for token in recorded["tokens"].as_array().unwrap() {
        let id = token[0].as_u64().unwrap() as usize;
        tokens[id] = MetadataValue::String(token[1].as_str().unwrap().into());
        scores[id] = MetadataValue::Float32(token[2].as_f64().unwrap() as f32);
        types[id] = MetadataValue::Int32(token[3].as_i64().unwrap() as i32);
    }
    let mut gguf = header(GQA);
    for (key, value) in [
        ("model", MetadataValue::String("llama".into())),
        ("tokens", MetadataValue::Array(tokens)),
        ("scores", MetadataValue::Array(scores)),
        ("token_type", MetadataValue::Array(types)),
        ("bos_token_id", MetadataValue::Uint32(166100)),
        ("eos_token_id", MetadataValue::Uint32(166101)),
        ("add_space_prefix", MetadataValue::Bool(true)),
        (
            "metaspace.prepend_scheme",
            MetadataValue::String("first".into()),
        ),
    ] {
        gguf.metadata.insert(format!("tokenizer.ggml.{key}"), value);
    }
    gguf
}

fn check_tokenizer(tokenizer: &NanbeigeTokenizer) {
    let reference = prompts();
    assert_eq!(tokenizer.eos_token_id(), Some(166101));
    assert_eq!(tokenizer.vocab_size(), 166144);
    assert!(tokenizer.is_control(166101) && !tokenizer.is_control(166103));
    for sample in reference["samples"].as_array().unwrap() {
        let text = sample["text"].as_str().unwrap();
        let expected = ids(&sample["ids"]);
        assert_eq!(tokenizer.encode(text).unwrap(), expected, "{text:?}");
        assert_eq!(
            tokenizer.decode(&expected).unwrap(),
            sample["decoded"].as_str().unwrap(),
            "{text:?}"
        );
    }
    for conversation in reference["conversations"].as_array().unwrap() {
        let prompt = conversation["prompt"].as_str().unwrap();
        assert_eq!(
            tokenizer.encode(prompt).unwrap(),
            ids(&conversation["ids"]),
            "{prompt:?}"
        );
    }
}

#[test]
fn tokenizer_matches_hugging_face_ids() {
    check_tokenizer(&NanbeigeTokenizer::from_gguf(&vocabulary()).unwrap());
}

#[test]
fn malformed_vocabularies_are_errors() {
    use MetadataValue::*;
    for (key, value) in [
        ("model", String("gpt2".into())),
        ("scores", Array(vec![Float32(0.0)])),
        ("scores", Array(vec![Float32(f32::NAN); 166144])),
        ("token_type", Array(vec![Int32(6); 166144])),
        ("token_type", Array(vec![Int32(1); 166144])),
        ("eos_token_id", Uint32(166144)),
        ("add_space_prefix", Uint32(1)),
        ("metaspace.prepend_scheme", String("always".into())),
    ] {
        let mut gguf = vocabulary();
        gguf.metadata.insert(format!("tokenizer.ggml.{key}"), value);
        assert!(NanbeigeTokenizer::from_gguf(&gguf).is_err(), "{key}");
    }
    let tokenizer = NanbeigeTokenizer::from_gguf(&vocabulary()).unwrap();
    assert!(tokenizer.decode(&[166144]).is_err());
}

#[test]
fn chat_prompts_match_the_official_template() {
    for conversation in prompts()["conversations"].as_array().unwrap() {
        let messages: Vec<ChatMessage> =
            serde_json::from_value(conversation["messages"].clone()).unwrap();
        assert_eq!(
            ChatTemplate::Nanbeige.apply(&messages),
            conversation["prompt"].as_str().unwrap()
        );
    }
    assert_eq!(
        ChatTemplate::from_gguf_template("{{- '<|im_start|>system\\n' }}", "nanbeige"),
        ChatTemplate::Nanbeige
    );
}

#[test]
#[ignore = "needs the header (first 4 MB) of the official GGUF; set NANBEIGE_HEADER"]
fn real_header_and_vocabulary() {
    let path = std::env::var("NANBEIGE_HEADER").expect("NANBEIGE_HEADER");
    let mut reader = std::io::BufReader::new(std::fs::File::open(path).unwrap());
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let config = config_from_gguf(&gguf).unwrap();
    assert_eq!((config.num_layers, config.num_loops), (22, 2));
    assert_eq!((config.hidden_dim, config.intermediate_dim), (3072, 10752));
    assert_eq!((config.num_heads, config.num_kv_heads), (48, 8));
    assert_eq!((config.head_dim, config.vocab_size), (128, 166144));
    assert_eq!((config.max_seq_len, config.rope_theta), (524288, 1.2e8));
    assert!(!config.skip_loop_final_norm);
    // 352 KiB per token: 44 sets of 2 x 8 x 128 f32 values.
    assert_eq!(config.kv_bytes(1), 44 * 2 * 8 * 128 * 4);
    check_tokenizer(&NanbeigeTokenizer::from_gguf(&gguf).unwrap());
}

#[test]
#[ignore = "needs the official 2.8 GB Q4_K_M file and its llama.cpp references; set NANBEIGE_GGUF and NANBEIGE_REFERENCE"]
fn real_model_matches_llama_cpp() {
    let path = std::env::var("NANBEIGE_GGUF").expect("NANBEIGE_GGUF");
    // Directory with the real-*.json files `export_reference.py` writes.
    let references = std::env::var("NANBEIGE_REFERENCE").expect("NANBEIGE_REFERENCE");
    let (gguf, source) = flare_loader::mmap::open_gguf(path).unwrap();
    let mut model = load(&gguf, source, 256).unwrap();
    for index in 0..3 {
        let file = std::path::Path::new(&references).join(format!("real-{index}.json"));
        let reference: Value =
            serde_json::from_str(&std::fs::read_to_string(file).unwrap()).unwrap();
        let result = compare(&mut model, &reference, &reference["tolerance"]);
        eprintln!("prompt {index}: max logit error {:.4}", result.max_error);
        assert_eq!(result.tokens_wrong, 0, "prompt {index}: greedy tokens");
        assert_eq!(result.logits_outside, 0, "prompt {index}: logits");
    }
}
