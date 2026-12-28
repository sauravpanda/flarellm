use super::*;
use crate::weights::file_backed_tensor;

const QWEN3_FIXTURE: &[u8] = include_bytes!("../../tests/fixtures/qwen3/gqa.gguf");

/// Minimal GGUF writer for header-only fixtures.
struct Builder {
    meta: Vec<u8>,
    meta_count: u64,
    tensors: Vec<(String, Vec<u64>, u32)>,
}

impl Builder {
    fn new() -> Self {
        Self {
            meta: Vec::new(),
            meta_count: 0,
            tensors: Vec::new(),
        }
    }
    fn key(&mut self, key: &str, ty: u32) -> &mut Vec<u8> {
        self.meta_count += 1;
        put_str(&mut self.meta, key);
        self.meta.extend_from_slice(&ty.to_le_bytes());
        &mut self.meta
    }
    fn u32(mut self, key: &str, v: u32) -> Self {
        self.key(key, 4).extend_from_slice(&v.to_le_bytes());
        self
    }
    fn f32(mut self, key: &str, v: f32) -> Self {
        self.key(key, 6).extend_from_slice(&v.to_le_bytes());
        self
    }
    fn string(mut self, key: &str, v: &str) -> Self {
        put_str(self.key(key, 8), v);
        self
    }
    fn strings(mut self, key: &str, values: &[&str]) -> Self {
        let buf = self.key(key, 9);
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&(values.len() as u64).to_le_bytes());
        for v in values {
            put_str(buf, v);
        }
        self
    }
    fn tensor(mut self, name: &str, dims: &[u64], ty: u32) -> Self {
        self.tensors.push((name.into(), dims.to_vec(), ty));
        self
    }
    /// Returns (header bytes padded to alignment, total file size).
    fn build(&self) -> (Vec<u8>, u64) {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&self.meta_count.to_le_bytes());
        out.extend_from_slice(&self.meta);
        let mut offset = 0u64;
        for (name, dims, ty) in &self.tensors {
            put_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for d in dims {
                out.extend_from_slice(&d.to_le_bytes());
            }
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&offset.to_le_bytes());
            let info = TensorInfo {
                name: name.clone(),
                dimensions: dims.clone(),
                dtype: QuantFormat::from_gguf_type(*ty),
                offset,
            };
            offset += tensor_bytes(&info).unwrap_or(0).next_multiple_of(32);
        }
        out.resize(out.len().next_multiple_of(32), 0);
        let size = out.len() as u64 + offset;
        (out, size)
    }
}

fn put_str(buf: &mut Vec<u8>, s: &str) {
    buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
    buf.extend_from_slice(s.as_bytes());
}

const F32: u32 = 0;
const Q4_0: u32 = 2;
const Q8_0: u32 = 8;
const Q4_K: u32 = 12;

/// Tiny Llama: hidden 64, 2 layers, 4 heads (2 KV), vocab 32.
fn llama(layer_type: u32) -> Builder {
    let tokens: Vec<String> = (0..32).map(|i| format!("t{i}")).collect();
    let tokens: Vec<&str> = tokens.iter().map(String::as_str).collect();
    let mut b = Builder::new()
        .string("general.architecture", "llama")
        .string("general.name", "tiny")
        .u32("general.file_type", 7)
        .u32("llama.embedding_length", 64)
        .u32("llama.block_count", 2)
        .u32("llama.attention.head_count", 4)
        .u32("llama.attention.head_count_kv", 2)
        .u32("llama.feed_forward_length", 128)
        .u32("llama.context_length", 4096)
        .string("tokenizer.ggml.model", "llama")
        .strings("tokenizer.ggml.tokens", &tokens)
        .u32("tokenizer.ggml.bos_token_id", 1)
        .string("tokenizer.chat_template", "{{ messages }}")
        .tensor("token_embd.weight", &[64, 32], F32)
        .tensor("output_norm.weight", &[64], F32);
    for i in 0..2 {
        for (name, dims) in [
            ("attn_q", [64u64, 64]),
            ("attn_k", [64, 32]),
            ("attn_v", [64, 32]),
            ("attn_output", [64, 64]),
            ("ffn_gate", [64, 128]),
            ("ffn_up", [64, 128]),
            ("ffn_down", [128, 64]),
        ] {
            b = b.tensor(&format!("blk.{i}.{name}.weight"), &dims, layer_type);
        }
        b = b
            .tensor(&format!("blk.{i}.attn_norm.weight"), &[64], F32)
            .tensor(&format!("blk.{i}.ffn_norm.weight"), &[64], F32);
    }
    b
}

fn complete(prefix: &[u8], size: Option<u64>, options: &InspectOptions) -> ModelReport {
    match inspect_gguf_prefix(prefix, size, options) {
        Ok(InspectStatus::Complete { report }) => *report,
        other => panic!("expected a report, got {other:?}"),
    }
}

#[test]
fn reports_supported_q8_model() {
    let (header, size) = llama(Q8_0).build();
    let r = complete(&header, Some(size), &InspectOptions::default());
    assert_eq!(r.architecture.as_deref(), Some("llama"));
    assert!(r.architecture_supported);
    assert_eq!(r.name.as_deref(), Some("tiny"));
    assert_eq!(r.header_bytes, header.len() as u64);
    assert_eq!(r.expected_file_bytes, size);
    assert_eq!(r.quantization.dominant, "Q8_0");
    assert_eq!(r.quantization.file_type.as_deref(), Some("Q8_0"));
    assert!(!r.quantization.mixed);
    assert!((r.quantization.bits_per_weight - 8.5).abs() < 1e-9);
    assert_eq!(r.context.trained, Some(4096));
    assert_eq!(r.context.estimated, 4096);
    assert!(r.tokenizer.embedded_usable);
    assert!(r.tokenizer.chat_template);
    assert_eq!(r.tokenizer.vocab_size, Some(32));
    assert_eq!(r.compatibility.cpu.status, SupportLevel::Supported);
    assert_eq!(r.compatibility.webgpu.status, SupportLevel::Supported);
    assert!(r.loadable);
    let dims = r.dimensions.as_ref().expect("dimensions");
    assert_eq!((dims.layers, dims.kv_heads, dims.head_dim), (2, 2, 16));
    let mem = r.memory.as_ref().expect("memory estimate");
    assert_eq!(mem.kv_dtype, KvDtype::F32);
    // 2 layers * K/V * 2 heads * 16 dims * 4096 tokens * 4 bytes
    assert_eq!(mem.kv_cache_bytes, 2 * 2 * 2 * 16 * 4096 * 4);
    assert!(mem.fits);
    assert!(r.recommendation.is_none());
}

#[test]
fn header_only_prefix_is_enough_and_short_prefixes_ask_for_more() {
    let (header, size) = llama(Q8_0).build();
    for len in 0..header.len() {
        match inspect_gguf_prefix(&header[..len], Some(size), &InspectOptions::default()) {
            Ok(InspectStatus::NeedMoreData { min_bytes }) => {
                assert!(min_bytes > len as u64 && min_bytes <= size)
            }
            // The final padding bytes are not part of the parsed header.
            Ok(InspectStatus::Complete { .. }) => assert!(len >= header.len() - 32),
            Err(e) => panic!("prefix {len}: {e}"),
        }
    }
}

#[test]
fn growth_loop_converges_on_real_fixture() {
    let size = QWEN3_FIXTURE.len() as u64;
    let mut have = 16usize;
    let report = loop {
        match inspect_gguf_prefix(
            &QWEN3_FIXTURE[..have],
            Some(size),
            &InspectOptions::default(),
        )
        .expect("valid fixture")
        {
            InspectStatus::NeedMoreData { min_bytes } => {
                assert!(min_bytes as usize > have);
                have = min_bytes as usize;
            }
            InspectStatus::Complete { report } => break report,
        }
    };
    assert!(
        have < QWEN3_FIXTURE.len(),
        "header must not need the weights"
    );
    assert_eq!(report.architecture.as_deref(), Some("qwen3"));
    assert_eq!(report.expected_file_bytes, size);
    assert_eq!(
        report.context.engine_default.min(512),
        report.context.engine_default
    );
    assert_eq!(
        report.compatibility.webgpu.status,
        SupportLevel::Experimental
    );
    assert_ne!(report.compatibility.cpu.status, SupportLevel::Unsupported);
}

#[test]
fn q4_0_is_supported_like_q8_0() {
    for target in [Target::Browser, Target::Native] {
        let options = InspectOptions {
            target,
            ..Default::default()
        };
        let [q4, q8] = [Q4_0, Q8_0].map(|format| {
            let (header, size) = llama(format).build();
            complete(&header, Some(size), &options)
        });
        assert!(q4.loadable);
        assert_eq!(q4.compatibility.cpu.status, SupportLevel::Supported);
        assert_eq!(
            q4.compatibility.webgpu.status,
            q8.compatibility.webgpu.status
        );
    }
}

#[test]
fn removed_type_is_unsupported_not_truncated() {
    let (header, size) = llama(32).build(); // Q4_0_4_8
    for target in [Target::Browser, Target::Native] {
        let options = InspectOptions {
            target,
            ..Default::default()
        };
        let r = complete(&header, Some(size), &options);
        assert!(!r.loadable);
        let reasons = r.compatibility.cpu.reasons.join("; ");
        assert!(reasons.contains("removed from ggml"), "{reasons}");
        assert!(!reasons.contains("truncated"), "{reasons}");
    }
    // The memory-mapped loader names the type too.
    let gguf = GgufFile::parse_header(&mut std::io::Cursor::new(&header)).unwrap();
    let mut file = header;
    file.resize(size as usize, 0);
    let error = crate::weights::load_model_weights_zero_copy(&gguf, std::sync::Arc::new(file))
        .err()
        .unwrap();
    assert!(error.to_string().contains("removed from ggml"), "{error}");
}

#[test]
fn mixed_quantization_is_reported() {
    let (header, size) = llama(Q4_K)
        .tensor("blk.9.ffn_down.weight", &[256, 64], 14) // Q6_K
        .build();
    let r = complete(&header, Some(size), &InspectOptions::default());
    assert!(r.quantization.mixed);
    assert_eq!(r.quantization.dominant, "Q4_K");
    assert!(r.quantization.formats.iter().any(|f| f.format == "Q6_K"));
    // Browser CI runs this Q4_K_M mix, and Q5_0 on the CPU; formats it does not
    // run stay experimental.
    assert_eq!(r.compatibility.cpu.status, SupportLevel::Supported);
    let with_companion = |kind| {
        let (header, size) = llama(Q8_0)
            .tensor("blk.9.ffn_down.weight", &[256, 64], kind)
            .build();
        complete(&header, Some(size), &InspectOptions::default())
    };
    let q5_0 = with_companion(6);
    assert_eq!(q5_0.compatibility.cpu.status, SupportLevel::Supported);
    assert_eq!(q5_0.compatibility.webgpu.status, SupportLevel::Experimental);
    assert!(q5_0
        .warnings
        .iter()
        .any(|w| w.contains("converted to Q8_0")));
    let q4_1 = with_companion(3);
    assert_eq!(q4_1.compatibility.cpu.status, SupportLevel::Experimental);
}

#[test]
fn browser_estimates_f16_layers_as_f32_and_refuses_undecodable_formats() {
    let report = |kind| {
        let (header, size) = llama(kind).build();
        complete(&header, Some(size), &InspectOptions::default())
    };
    let (f32, f16, q8) = (report(F32), report(1), report(Q8_0));
    assert_eq!(f16.compatibility.cpu.status, SupportLevel::Supported);
    assert!(f16.warnings.iter().any(|w| w.contains("as f32")));
    let weights = |r: &ModelReport| r.memory.as_ref().unwrap().weights_bytes;
    assert_eq!(weights(&f16), weights(&f32));
    assert!(weights(&q8) < weights(&f16));
    // Q5_1 has no decoder, so refuse it before the download.
    assert_eq!(
        report(7).compatibility.cpu.status,
        SupportLevel::Unsupported
    );
}

#[test]
fn browser_estimate_keeps_vocabulary_tables_packed() {
    let report = |embedding, output: Option<u32>| {
        let mut b = llama(Q8_0);
        b.tensors[0].2 = embedding; // token_embd.weight
        if let Some(kind) = output {
            b = b.tensor("output.weight", &[64, 32], kind);
        }
        let (header, size) = b.build();
        complete(&header, Some(size), &InspectOptions::default())
            .memory
            .unwrap()
    };
    let elements = 64 * 32u64;
    let (f32_tied, q8_tied) = (report(F32, None), report(Q8_0, None));
    // A tied Q8_0 table is stored once; an f32 one twice.
    assert_eq!(
        f32_tied.weights_bytes - q8_tied.weights_bytes,
        elements * 8 - elements / 32 * 34
    );
    let q8_untied = report(Q8_0, Some(Q8_0));
    assert_eq!(
        q8_untied.weights_bytes - q8_tied.weights_bytes,
        elements / 32 * 34
    );
    // The file never sits in WASM memory whole.
    assert!(q8_tied.wasm_peak_bytes < f32_tied.wasm_peak_bytes);
}

/// A 6 GB file needs no 4 GiB of WASM memory natively.
#[test]
fn the_wasm_limit_applies_only_to_browsers() {
    let (header, _) = llama(Q8_0).build();
    let size = Some(6 << 30);
    let report = |target| {
        let options = InspectOptions {
            target,
            budget_bytes: Some(32 << 30),
            ..Default::default()
        };
        complete(&header, size, &options)
    };
    let native = report(Target::Native);
    assert!(native.memory.unwrap().fits && native.recommendation.is_none());
    let limit = |target| report(target).memory.unwrap().wasm_limit_bytes;
    assert_eq!(limit(Target::Browser), 4 << 30);
}

#[test]
fn byte_level_bpe_requires_tokenizer_json() {
    let (header, size) = llama(Q8_0).string("tokenizer.ggml.model", "gpt2").build();
    let r = complete(&header, Some(size), &InspectOptions::default());
    // The later key wins in the metadata map.
    assert!(r.tokenizer.requires_tokenizer_json);
    assert!(!r.tokenizer.embedded_usable);
}

#[test]
fn unsupported_architecture_is_not_loadable() {
    let (header, size) = Builder::new()
        .string("general.architecture", "mamba")
        .tensor("token_embd.weight", &[8, 8], F32)
        .build();
    let r = complete(&header, Some(size), &InspectOptions::default());
    assert!(!r.architecture_supported);
    assert!(!r.loadable);
    assert!(r.memory.is_none());
    assert!(r.tokenizer.vocab_size.is_none());
}

#[test]
fn truncated_file_is_unsupported() {
    let (header, size) = llama(Q8_0).build();
    let r = complete(&header, Some(size - 1), &InspectOptions::default());
    assert!(!r.loadable);
    assert!(r.compatibility.cpu.reasons[0].contains("truncated"));
}

#[test]
fn whole_file_ending_inside_header_is_malformed() {
    let (header, _) = llama(Q8_0).build();
    let cut = &header[..100];
    assert!(inspect_gguf_prefix(cut, Some(100), &InspectOptions::default()).is_err());
    assert!(inspect_gguf_prefix(&header, Some(10), &InspectOptions::default()).is_err());
}

#[test]
fn over_budget_recommends_context_then_quantization() {
    let (header, size) = llama(Q8_0).build();
    let base = complete(&header, Some(size), &InspectOptions::default());
    let peak = base.memory.as_ref().map(|m| m.peak_bytes).unwrap_or(0);
    let kv = base.memory.as_ref().map(|m| m.kv_cache_bytes).unwrap_or(0);
    // Budget with room for weights but only part of the KV cache.
    let options = InspectOptions {
        budget_bytes: Some(peak - kv / 2),
        ..Default::default()
    };
    let r = complete(&header, Some(size), &options);
    let rec = r.recommendation.expect("recommendation");
    let ctx = rec.context_length.expect("context");
    assert!((1024..4096).contains(&ctx), "{ctx}");
    assert!(rec.quantization.is_none());

    // No useful (1024-token) context fits, but Q4_K_M weights would.
    let at_1024 = InspectOptions {
        context_length: Some(1024),
        ..Default::default()
    };
    let peak_1024 = complete(&header, Some(size), &at_1024)
        .memory
        .map(|m| m.peak_bytes)
        .unwrap_or(0);
    let options = InspectOptions {
        budget_bytes: Some(peak_1024 - 10_000),
        ..at_1024
    };
    let r = complete(&header, Some(size), &options);
    let rec = r.recommendation.expect("recommendation");
    assert_eq!(rec.quantization.as_deref(), Some("Q4_K_M"));

    let options = InspectOptions {
        budget_bytes: Some(1),
        ..Default::default()
    };
    let r = complete(&header, Some(size), &options);
    let rec = r.recommendation.expect("recommendation");
    assert!(rec.quantization.is_none() && rec.context_length.is_none());
}

/// The header of Nanbeige 4.3 3B (22 layers, run twice) with Q4_K layers.
fn nanbeige_3b(loops: u32) -> Builder {
    const Q6_K: u32 = 14;
    let mut b = Builder::new()
        .string("general.architecture", "nanbeige")
        .u32("nanbeige.block_count", 22)
        .u32("nanbeige.num_loops", loops)
        .u32("nanbeige.context_length", 524_288)
        .u32("nanbeige.embedding_length", 3072)
        .u32("nanbeige.feed_forward_length", 10752)
        .u32("nanbeige.attention.head_count", 48)
        .u32("nanbeige.attention.head_count_kv", 8)
        .u32("nanbeige.attention.key_length", 128)
        .f32("nanbeige.rope.freq_base", 1.2e8)
        .f32("nanbeige.attention.layer_norm_rms_epsilon", 1e-5)
        .strings("tokenizer.ggml.tokens", &["a"])
        .string("tokenizer.ggml.model", "llama")
        .tensor("token_embd.weight", &[3072, 166_144], Q4_K)
        .tensor("output.weight", &[3072, 166_144], Q6_K)
        .tensor("output_norm.weight", &[3072], F32);
    for i in 0..22 {
        for (name, dims, ty) in [
            ("attn_norm", vec![3072], F32),
            ("attn_q", vec![3072, 6144], Q4_K),
            ("attn_k", vec![3072, 1024], Q4_K),
            ("attn_v", vec![3072, 1024], Q4_K),
            ("attn_output", vec![6144, 3072], Q4_K),
            ("ffn_norm", vec![3072], F32),
            ("ffn_gate", vec![3072, 10752], Q4_K),
            ("ffn_up", vec![3072, 10752], Q4_K),
            ("ffn_down", vec![10752, 3072], Q4_K),
        ] {
            b = b.tensor(&format!("blk.{i}.{name}.weight"), &dims, ty);
        }
    }
    b
}

#[test]
fn nanbeige_counts_every_loop_and_just_fits_in_a_browser() {
    let (header, size) = nanbeige_3b(2).build();
    let options = InspectOptions::default();
    let r = complete(&header, Some(size), &options);
    assert_eq!(r.dimensions.map(|d| d.layers), Some(22));
    assert_eq!(r.context.engine_default, 512);
    assert_eq!(r.compatibility.webgpu.status, SupportLevel::Experimental);
    assert_eq!(r.compatibility.cpu.status, SupportLevel::Experimental);
    let memory = r.memory.expect("memory");
    // 352 KiB per token: 22 layers x 2 loops x (keys + values) x 8 x 128 x f32.
    assert_eq!(memory.kv_cache_bytes, 512 * 352 * 1024);
    // Every tensor is held as stored, once: no f32 embedding or output layer.
    assert!(memory.weights_bytes.abs_diff(size - header.len() as u64) < 32 * 250);
    // The GPU gets the same weights once, without the embedding.
    let on_cpu = 3072 * 166_144 / 256 * 144;
    let uploaded = memory.weights_bytes - on_cpu;
    assert_eq!(memory.gpu_upload_bytes, Some(uploaded));
    assert_eq!(memory.gpu_state_bytes, Some(memory.kv_cache_bytes));
    assert_eq!(memory.gpu_fits, Some(true));
    // Loaded a tensor at a time, so the file is never in WASM memory as a whole.
    let output = 3072 * 166_144 / 256 * 210;
    let load = memory.wasm_peak_bytes
        - memory.weights_bytes
        - memory.kv_cache_bytes
        - memory.activation_bytes;
    assert_eq!(load, output + r.header_bytes);
    assert!(memory.wasm_peak_bytes < memory.wasm_limit_bytes);

    // A long context does not fit: the second loop's keys and values decide.
    let long = InspectOptions {
        context_length: Some(4096),
        ..options.clone()
    };
    let r = complete(&header, Some(size), &long);
    let memory = r.memory.expect("memory");
    assert!(memory.wasm_peak_bytes > memory.wasm_limit_bytes);
    assert!(memory.wasm_peak_bytes - memory.kv_cache_bytes / 2 < memory.wasm_limit_bytes);

    let (header, size) = nanbeige_3b(1).build();
    let once = complete(&header, Some(size), &options);
    let once = once.memory.expect("memory");
    assert_eq!(once.kv_cache_bytes, 512 * 176 * 1024);
    assert_eq!(once.gpu_state_bytes, Some(512 * 176 * 1024));
    assert_eq!(once.gpu_upload_bytes, Some(uploaded));

    let native = InspectOptions {
        target: Target::Native,
        context_length: Some(4096),
        ..Default::default()
    };
    let (header, size) = nanbeige_3b(2).build();
    let r = complete(&header, Some(size), &native);
    assert_eq!(r.compatibility.cpu.status, SupportLevel::Experimental);
    assert!(r.memory.expect("memory").fits);

    // Loops outside the supported range are refused, not estimated.
    for loops in [0, 24, u32::MAX] {
        let (header, size) = nanbeige_3b(loops).build();
        let r = complete(&header, Some(size), &options);
        assert!(!r.loadable && r.memory.is_none(), "{loops}");
    }
}

/// The loader turns Q5_K into Q8_0 on every target.
#[test]
fn own_graphs_count_converted_matrices_natively() {
    let model: &[u8] = include_bytes!("../../tests/fixtures/nanbeige/q4km.gguf");
    let gguf = GgufFile::parse_header(&mut std::io::Cursor::new(model)).unwrap();
    let q5 = gguf.tensors.iter().filter(|t| t.dtype == QuantFormat::Q5K);
    assert!(q5.count() > 0);
    let expected: u64 = gguf
        .tensors
        .iter()
        .map(|t| match (crate::gguf::can_pack_for_cpu(t), t.dtype) {
            (true, QuantFormat::Q5K) => t.numel() / 32 * 34,
            (true, _) => t.byte_size(),
            (false, _) => t.numel() * 4,
        })
        .sum();
    for target in [Target::Native, Target::Browser] {
        let options = InspectOptions {
            target,
            ..Default::default()
        };
        let report = complete(model, Some(model.len() as u64), &options);
        assert_eq!(report.memory.unwrap().weights_bytes, expected);
        let converted = |w: &String| w.contains("converted to Q8_0");
        assert!(report.warnings.iter().any(converted));
    }
}

/// Bytes that the loaded model hands to the GPU, and preflight's estimate.
fn uploaded_and_estimated(model: &[u8]) -> (u64, u64) {
    use flare_core::arch::gpu::GpuMatrix;
    use flare_core::model::GpuOutputHead;
    let mut reader = std::io::Cursor::new(model);
    let gguf = GgufFile::parse_header(&mut reader).unwrap();
    let weights = crate::arch::load(&gguf, &mut reader).unwrap().unwrap();
    let graph = weights.graph.as_ref().unwrap().gpu_graph().unwrap();
    let matrices = graph.matrices.iter().map(|m| match m {
        GpuMatrix::Packed(raw) => raw.data.len(),
        GpuMatrix::Dense { data, .. } => data.len() * 4,
    });
    let head = match graph.output_head {
        GpuOutputHead::Packed(raw) => raw.data.len(),
        GpuOutputHead::F32(data) => data.len() * 4,
    };
    let vectors = graph.vectors.iter().map(|v| v.len() * 4);
    let uploaded = matrices.chain(vectors).sum::<usize>() + head + graph.output_norm.len() * 4;
    let report = complete(model, Some(model.len() as u64), &InspectOptions::default());
    let estimate = report.memory.unwrap().gpu_upload_bytes.unwrap();
    (uploaded as u64, estimate)
}

#[test]
fn lfm3_upload_estimate_matches_the_graph() {
    let f32_model: &[u8] = include_bytes!("../../tests/fixtures/lfm3/f32.gguf");
    let q8_0: &[u8] = include_bytes!("../../tests/fixtures/lfm3/q8_0.gguf");
    for model in [f32_model, q8_0] {
        let gguf = GgufFile::parse_header(&mut std::io::Cursor::new(model)).unwrap();
        assert!(gguf.find_tensor("output.weight").is_none());
        let (uploaded, estimate) = uploaded_and_estimated(model);
        // Two tables of 8 frequencies instead of the file's one of 8 factors.
        assert_eq!(uploaded, estimate + 8 * 4);
    }
}

#[test]
fn qwen35_upload_estimate_matches_the_graph() {
    let model: &[u8] = include_bytes!("../../tests/fixtures/qwen35/hybrid.gguf");
    let mut gguf = GgufFile::parse_header(&mut std::io::Cursor::new(model)).unwrap();
    // The prediction block is in the file, but not in the graph.
    let unused = |t: &&TensorInfo| crate::arch::is_unused(&gguf, &t.name);
    let unused: Vec<_> = gguf.tensors.iter().filter(unused).collect();
    assert!(!unused.is_empty() && unused.iter().all(|t| t.name.starts_with("blk.4.")));
    assert!(gguf.find_tensor("output.weight").is_none());
    let (uploaded, estimate) = uploaded_and_estimated(model);
    // The graph adds 4 frequencies and 32 unit-norm values per linear layer.
    assert_eq!(uploaded, estimate + (4 + 3 * 32) * 4);

    // A tied embedding that stays f32 counts too, next to packed layers.
    let upload = |gguf: &GgufFile| {
        let r = build_report(gguf, None, &InspectOptions::default()).unwrap();
        r.memory.unwrap().gpu_upload_bytes.unwrap()
    };
    let before = upload(&gguf);
    let embedding = gguf.tensors.iter_mut();
    let embedding = embedding
        .into_iter()
        .find(|t| t.name == "token_embd.weight");
    let embedding = embedding.unwrap();
    let (packed, values) = (embedding.byte_size(), embedding.numel());
    embedding.dtype = QuantFormat::F16;
    embedding.offset = 1 << 30; // room for the larger tensor
    assert_eq!(upload(&gguf), before - packed + 4 * values);
}

#[test]
fn gpu_limits_downgrade_webgpu() {
    let (header, size) = llama(Q8_0).build();
    let options = InspectOptions {
        gpu_max_binding_bytes: Some(16),
        ..Default::default()
    };
    let r = complete(&header, Some(size), &options);
    assert_eq!(r.compatibility.webgpu.status, SupportLevel::Experimental);
    assert_eq!(r.compatibility.cpu.status, SupportLevel::Supported);
    let options = InspectOptions {
        webgpu_available: Some(false),
        ..Default::default()
    };
    let r = complete(&header, Some(size), &options);
    assert_eq!(r.compatibility.webgpu.status, SupportLevel::Unsupported);
}

fn header_with(tensor_count: u64, metadata_count: u64, body: &[u8]) -> Vec<u8> {
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&tensor_count.to_le_bytes());
    out.extend_from_slice(&metadata_count.to_le_bytes());
    out.extend_from_slice(body);
    out
}

fn assert_malformed(bytes: &[u8]) {
    let result = inspect_gguf_prefix(bytes, Some(bytes.len() as u64), &InspectOptions::default());
    assert!(result.is_err(), "expected rejection, got {result:?}");
}

#[test]
fn rejects_malformed_headers() {
    assert_malformed(b"GGUX\x03\0\0\0");
    // Unsupported version.
    let mut v = header_with(0, 0, &[]);
    v[4] = 9;
    assert_malformed(&v);
    // Absurd counts.
    assert_malformed(&header_with(u64::MAX, 0, &[]));
    assert_malformed(&header_with(0, u64::MAX, &[]));

    // Array claiming 2^60 elements must fail without reserving memory.
    let mut body = Vec::new();
    put_str(&mut body, "tokenizer.ggml.tokens");
    body.extend_from_slice(&9u32.to_le_bytes());
    body.extend_from_slice(&0u32.to_le_bytes());
    body.extend_from_slice(&(1u64 << 60).to_le_bytes());
    assert_malformed(&header_with(0, 1, &body));

    // Huge string length.
    let mut body = Vec::new();
    body.extend_from_slice(&u64::MAX.to_le_bytes());
    assert_malformed(&header_with(0, 1, &body));

    // Bad value type.
    let mut body = Vec::new();
    put_str(&mut body, "k");
    body.extend_from_slice(&99u32.to_le_bytes());
    assert_malformed(&header_with(0, 1, &body));

    // Too many dimensions.
    let mut body = Vec::new();
    put_str(&mut body, "t");
    body.extend_from_slice(&u32::MAX.to_le_bytes());
    assert_malformed(&header_with(1, 0, &body));

    // Overflowing element count.
    let mut body = Vec::new();
    put_str(&mut body, "t");
    body.extend_from_slice(&2u32.to_le_bytes());
    body.extend_from_slice(&u64::MAX.to_le_bytes());
    body.extend_from_slice(&3u64.to_le_bytes());
    body.extend_from_slice(&0u32.to_le_bytes());
    body.extend_from_slice(&0u64.to_le_bytes());
    assert_malformed(&header_with(1, 0, &body));

    // Bad alignment.
    let (header, _) = Builder::new().u32("general.alignment", 3).build();
    assert_malformed(&header);
}

#[test]
fn rejects_duplicate_and_overflowing_tensors() {
    let (header, size) = Builder::new()
        .string("general.architecture", "llama")
        .tensor("a", &[4], F32)
        .tensor("a", &[4], F32)
        .build();
    assert!(inspect_gguf_prefix(&header, Some(size), &InspectOptions::default()).is_err());

    // Offset near u64::MAX.
    let mut body = Vec::new();
    put_str(&mut body, "t");
    body.extend_from_slice(&1u32.to_le_bytes());
    body.extend_from_slice(&1024u64.to_le_bytes());
    body.extend_from_slice(&F32.to_le_bytes());
    body.extend_from_slice(&(u64::MAX - 8).to_le_bytes());
    let bytes = header_with(1, 0, &body);
    assert!(inspect_gguf_prefix(&bytes, None, &InspectOptions::default()).is_err());
}

#[test]
fn honours_general_alignment() {
    let (header, _) = Builder::new().u32("general.alignment", 256).build();
    let Ok(InspectStatus::Complete { report }) =
        inspect_gguf_prefix(&header, None, &InspectOptions::default())
    else {
        panic!("expected a report")
    };
    assert_eq!(report.header_bytes % 256, 0);
}

#[test]
fn random_corruption_never_panics() {
    let (header, size) = llama(Q8_0).build();
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..3000 {
        let mut bytes = header.clone();
        for _ in 0..(next() % 4 + 1) {
            let i = (next() as usize) % bytes.len();
            bytes[i] = next() as u8;
        }
        let len = (next() as usize) % (bytes.len() + 1);
        let _ = inspect_gguf_prefix(&bytes[..len], Some(size), &InspectOptions::default());
        let _ = inspect_gguf_prefix(&bytes[..len], None, &InspectOptions::default());
    }
}

#[test]
fn report_serializes_with_camel_case_keys() {
    let (header, size) = llama(Q8_0).build();
    let status =
        inspect_gguf_prefix(&header, Some(size), &InspectOptions::default()).expect("valid header");
    let json = serde_json::to_value(&status).expect("serializable");
    assert_eq!(json["status"], "complete");
    assert_eq!(
        json["report"]["compatibility"]["cpu"]["status"],
        "supported"
    );
    assert!(json["report"]["memory"]["kvCacheBytes"].is_u64());
    let need =
        serde_json::to_value(InspectStatus::NeedMoreData { min_bytes: 7 }).expect("serializable");
    assert_eq!(
        need,
        serde_json::json!({"status": "need_more_data", "minBytes": 7})
    );
    let options: InspectOptions =
        serde_json::from_str(r#"{"contextLength": 512, "kvDtype": "f16", "target": "native"}"#)
            .expect("options parse");
    assert_eq!(options.context_length, Some(512));
    assert_eq!(options.kv_dtype, Some(KvDtype::F16));
}

#[test]
fn gemma4_runs_in_browsers_from_the_official_layout() {
    let model = include_bytes!("../../tests/fixtures/gemma4/e2b-q4_0.gguf");
    let size = Some(model.len() as u64);
    let native = InspectOptions {
        target: Target::Native,
        ..InspectOptions::default()
    };
    let native = complete(model, size, &native);
    assert!(native.architecture_supported && native.loadable);
    assert_eq!(native.compatibility.cpu.status, SupportLevel::Experimental);
    assert_eq!(
        native.compatibility.webgpu.status,
        SupportLevel::Experimental
    );
    // The state is rounded up to whole layers of the reported shape.
    let gguf = GgufFile::parse_header(&mut std::io::Cursor::new(&model[..])).unwrap();
    let state = own_state_bytes(&gguf, native.context.estimated)
        .unwrap()
        .unwrap();
    let memory = native.memory.unwrap();
    let dims = native.dimensions.unwrap();
    let kv_layer = 2 * dims.kv_heads * dims.head_dim * 4 * native.context.estimated;
    assert_eq!(memory.kv_cache_bytes, state.div_ceil(kv_layer) * kv_layer);
    // Every tensor counts once: packed as in the file, or as f32.
    let expected: u64 = gguf
        .tensors
        .iter()
        .map(|t| match crate::gguf::can_pack_for_cpu(t) {
            true => t.byte_size(),
            false => t.numel() * 4,
        })
        .sum();
    assert_eq!(memory.weights_bytes, expected);
    // The GPU gets everything but the table whose rows are looked up.
    let table = file_backed_tensor(&gguf).unwrap().byte_size();
    assert_eq!(memory.gpu_upload_bytes, Some(expected - table));
    // The file is mapped, not copied.
    assert_eq!(memory.js_staging_bytes, 0);

    assert!(!native.requires_stored_file);

    let browser = InspectOptions::default();
    let report = complete(model, size, &browser);
    assert!(report.loadable && report.requires_stored_file);
    assert_eq!(report.compatibility.cpu.status, SupportLevel::Experimental);
    let webgpu = &report.compatibility.webgpu;
    assert_eq!(webgpu.status, SupportLevel::Experimental);
    assert!(webgpu.reasons[0].contains("Gemma 4 on WebGPU"));
    assert_eq!(report.context.engine_default, 512);
    // The per-layer table stays in the file; everything else is loaded.
    let memory = report.memory.unwrap();
    assert_eq!(memory.weights_bytes, expected - table);
    assert_eq!(memory.gpu_upload_bytes, Some(expected - table));
    assert_eq!(memory.js_staging_bytes, 0);

    // Only the official formats are checked in browsers.
    let model = include_bytes!("../../tests/fixtures/gemma4/e2b-f32.gguf");
    let limited = InspectOptions {
        wasm_limit_bytes: Some(1 << 18),
        ..browser
    };
    let report = complete(model, Some(model.len() as u64), &limited);
    assert!(!report.loadable);
    for backend in [&report.compatibility.cpu, &report.compatibility.webgpu] {
        assert_eq!(backend.status, SupportLevel::Unsupported);
        let reasons = backend.reasons.join("; ");
        assert!(reasons.contains("official E2B Q4_0"), "{reasons}");
    }
    let reasons = report.compatibility.cpu.reasons.join("; ");
    // No advice about formats or contexts: none would make it load.
    assert!(!reasons.contains("Q8_0 or Q4_K_M"), "{reasons}");
    assert!(report.recommendation.is_none());
}

#[test]
fn qwen35_counts_recurrent_state_and_is_experimental() {
    let fixture: &[u8] = include_bytes!("../../tests/fixtures/qwen35/hybrid.gguf");
    let size = Some(fixture.len() as u64);
    let options = InspectOptions {
        context_length: Some(100),
        ..Default::default()
    };
    let r = complete(fixture, size, &options);
    assert_eq!(r.architecture.as_deref(), Some("qwen35"));
    assert_eq!(r.compatibility.cpu.status, SupportLevel::Experimental);
    assert_eq!(r.compatibility.webgpu.status, SupportLevel::Experimental);
    assert!(r.compatibility.webgpu.reasons[0].contains("Qwen3.5 on WebGPU"));
    assert_eq!(r.quantization.dominant, "Q8_0");
    // The fixture has no vocabulary. No matrix is reported as f32 or converted.
    assert_eq!(r.warnings, ["no embedded vocabulary; provide tokenizerUrl"]);
    // Only one of the four layers stores keys and values: 2 heads of 32 floats.
    // The other three keep 3 convolution rows and 4 heads of 32 x 32. The
    // estimate rounds the sum up to whole K/V layers.
    let memory = r.memory.unwrap();
    let kv_layer = 2 * 2 * 32 * 4 * 100u64;
    let state = kv_layer + 3 * (3 * 256 + 4 * 32 * 32) * 4;
    assert_eq!(memory.kv_cache_bytes, state.div_ceil(kv_layer) * kv_layer);
    // The tied embedding counts once, packed; only small tensors are f32.
    let gguf = GgufFile::parse_header(&mut std::io::Cursor::new(fixture)).unwrap();
    let (packed, dense): (Vec<_>, Vec<_>) = gguf
        .tensors
        .iter()
        .partition(|t| crate::gguf::can_pack_for_cpu(t));
    assert!(packed.iter().any(|t| t.name == "token_embd.weight"));
    assert!(gguf.find_tensor("output.weight").is_none());
    let packed: u64 = packed.iter().map(|t| t.byte_size()).sum();
    let dense: u64 = dense.iter().map(|t| t.numel() * 4).sum();
    assert_eq!(memory.weights_bytes, packed + dense);

    let mut gguf = GgufFile::parse_header(&mut std::io::Cursor::new(fixture)).unwrap();
    gguf.metadata.insert(
        "qwen35.context_length".into(),
        MetadataValue::Uint32(262_144),
    );
    let r = build_report(&gguf, size, &InspectOptions::default()).unwrap();
    assert_eq!(r.context.engine_default, 512);

    // An unusable model is a reason, not a failed inspection.
    gguf.tensors.retain(|t| t.name != "blk.1.ssm_a");
    let r = build_report(&gguf, None, &InspectOptions::default()).unwrap();
    assert!(!r.loadable);
    assert!(r.compatibility.cpu.reasons[0].contains("blk.1.ssm_a"));
}
