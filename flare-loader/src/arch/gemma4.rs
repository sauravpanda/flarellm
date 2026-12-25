//! Load Gemma 4 dense text models (`general.architecture` = `gemma4`).
//!
//! Metadata keys and tensor names follow llama.cpp's `src/models/gemma4.cpp`
//! and `conversion/gemma.py`. A file is used only if every tensor is known and
//! has the expected shape, so variants that need other maths (mixture of
//! experts, fused projections, models without per-layer embeddings) are
//! errors instead of wrong output.

use std::collections::HashMap;

use flare_core::arch::gemma4::{
    Gemma4Config, Gemma4Layer, Gemma4Model, Gemma4Tokenizer, Gemma4Vocab, Gemma4Weights,
    KvProjection, Matrix, RowTable,
};
use flare_core::config::{Architecture, ModelConfig};
use flare_core::error::ModelError;
use flare_core::memory::ModelShape;
use flare_core::model::{ByteSource, ModelWeights, RawWeight};
use flare_core::weight_bytes::WeightBytes;

use crate::gguf::{
    can_pack_for_cpu, dequantize_tensor, has_cpu_kernel, pack_for_cpu, quant_to_weight_format,
    GgufError, GgufFile, MetadataValue, TensorInfo,
};
use crate::inspect::can_dequantize;
use crate::quantize::QuantFormat;
use crate::tokenizer::string_array;

/// `general.architecture` of these files.
pub(crate) const ARCHITECTURE: &str = "gemma4";

/// Context allocated unless the caller changes `ModelConfig::max_seq_len`. The
/// trained context (131072 for E2B) would need gigabytes of cache.
const DEFAULT_CONTEXT: usize = 4096;

const LAYER_TENSORS: [&str; 13] = [
    "attn_norm",
    "attn_q",
    "attn_q_norm",
    "attn_output",
    "post_attention_norm",
    "ffn_norm",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
    "post_ffw_norm",
    "inp_gate",
    "proj",
    "post_norm",
];
const KV_TENSORS: [&str; 3] = ["attn_k", "attn_v", "attn_k_norm"];
const OUTPUT_SCALE: &str = "layer_output_scale";

const TOKEN_EMBEDDING: &str = "token_embd.weight";
const PER_LAYER_EMBEDDING: &str = "per_layer_token_embd.weight";
const PER_LAYER_MODEL_PROJ: &str = "per_layer_model_proj.weight";
const PER_LAYER_PROJ_NORM: &str = "per_layer_proj_norm.weight";
const ROPE_FACTORS: &str = "rope_freqs.weight";
const OUTPUT_NORM: &str = "output_norm.weight";

fn invalid(message: impl std::fmt::Display) -> GgufError {
    GgufError::InvalidFormat(format!("gemma4: {message}"))
}

/// Read and check the model's dimensions and tensor table, without touching
/// tensor data. `max_seq_len` in the result is the trained context length.
fn graph_config(gguf: &GgufFile) -> Result<Gemma4Config, GgufError> {
    match gguf.architecture() {
        Some(ARCHITECTURE) => {}
        other => return Err(invalid(format!("unexpected architecture {other:?}"))),
    }
    let meta = Meta(gguf);
    // Variants with other maths.
    for key in ["expert_count", "expert_used_count"] {
        if meta.optional(key, integer)?.is_some_and(|n| n != 0) {
            return Err(GgufError::UnsupportedArchitecture(
                "gemma4 mixture-of-experts models".into(),
            ));
        }
    }
    if meta.optional("attention.causal", |v| v.as_bool())? == Some(false) {
        return Err(invalid("non-causal attention is not supported"));
    }
    let scaling = |key: &&String| {
        key.starts_with("gemma4.rope.scaling") || key.starts_with("gemma4.rope.scale")
    };
    if let Some(key) = gguf.metadata.keys().find(scaling) {
        return Err(invalid(format!("{key} is not supported")));
    }

    let layers = meta.integer("block_count")?;
    if layers == 0 || layers > 1 << 10 {
        return Err(invalid(format!("block_count {layers} is out of range")));
    }
    let shared = meta
        .optional("attention.shared_kv_layers", integer)?
        .unwrap_or(0);
    let head_dim_global = meta.integer("attention.key_length")?;
    let head_dim_sliding = meta.integer("attention.key_length_swa")?;
    for (key, expected) in [
        ("attention.value_length", head_dim_global),
        ("attention.value_length_swa", head_dim_sliding),
        // The global layers rotate all pairs; `rope_freqs` stops most of them.
        ("rope.dimension_count", head_dim_global),
        ("rope.dimension_count_swa", head_dim_sliding),
    ] {
        let value = meta.integer(key)?;
        if value != expected {
            return Err(invalid(format!("{key} is {value}, expected {expected}")));
        }
    }
    let embedding = tensor(gguf, TOKEN_EMBEDDING)?;
    let &[_, vocab_size] = embedding.dimensions.as_slice() else {
        return Err(invalid(format!("{TOKEN_EMBEDDING} is not a matrix")));
    };
    let config = Gemma4Config {
        vocab_size: usize::try_from(vocab_size).map_err(invalid)?,
        hidden_dim: meta.integer("embedding_length")?,
        per_layer_dim: meta.integer("embedding_length_per_layer_input")?,
        num_heads: meta.integer("attention.head_count")?,
        num_kv_heads: meta.per_layer("attention.head_count_kv", layers)?,
        ffn_dims: meta.per_layer("feed_forward_length", layers)?,
        sliding: meta.pattern("attention.sliding_window_pattern", layers)?,
        num_kv_layers: layers.saturating_sub(shared),
        sliding_window: meta.integer("attention.sliding_window")?,
        head_dim_sliding,
        head_dim_global,
        // llama.cpp's default when the key is absent.
        rope_theta_sliding: meta.optional("rope.freq_base_swa", float)?.unwrap_or(1e4),
        rope_theta_global: meta.float("rope.freq_base")?,
        rms_norm_eps: meta.float("attention.layer_norm_rms_epsilon")?,
        final_logit_softcap: meta
            .optional("final_logit_softcapping", float)?
            .filter(|&cap| cap != 0.0),
        max_seq_len: meta.integer("context_length")?,
    };
    config.validate().map_err(model_error)?;
    check_tensors(gguf, &config)?;
    Ok(config)
}

/// The shared description of the model, with the largest value where layers
/// differ and a context of at most [`DEFAULT_CONTEXT`].
pub(crate) fn config(gguf: &GgufFile) -> Result<ModelConfig, GgufError> {
    let config = graph_config(gguf)?;
    let largest = |values: &[usize]| values.iter().copied().max().unwrap_or(0);
    Ok(ModelConfig {
        architecture: Architecture::Gemma4,
        vocab_size: config.vocab_size,
        hidden_dim: config.hidden_dim,
        intermediate_dim: largest(&config.ffn_dims),
        num_layers: config.num_layers(),
        num_heads: config.num_heads,
        num_kv_heads: largest(&config.num_kv_heads),
        head_dim: config.head_dim_global,
        max_seq_len: config.max_seq_len.min(DEFAULT_CONTEXT),
        rope_theta: config.rope_theta_global,
        rms_norm_eps: config.rms_norm_eps,
        final_logit_softcap: config.final_logit_softcap.unwrap_or(0.0),
        ..ModelConfig::default()
    })
}

/// Build the model from `source`, the complete file, typically a memory map
/// ([`crate::mmap::open_gguf`]).
///
/// Matrices with a CPU kernel and both embedding tables are used in place;
/// other quantized matrices are converted to Q8_0, and F32, F16 and BF16
/// matrices to f32.
pub(crate) fn load_mapped(gguf: &GgufFile, source: ByteSource) -> Result<ModelWeights, GgufError> {
    let config = graph_config(gguf)?;
    let file = File {
        tensors: gguf.tensors.iter().map(|t| (t.name.as_str(), t)).collect(),
        data_offset: gguf.tensor_data_offset,
        source,
    };
    let mut layers = Vec::with_capacity(config.num_layers());
    for i in 0..config.num_layers() {
        let name = |part: &str| format!("blk.{i}.{part}.weight");
        let kv = if i < config.num_kv_layers {
            Some(KvProjection {
                wk: file.matrix(&name("attn_k"))?,
                wv: file.matrix(&name("attn_v"))?,
                k_norm: file.vector(&name("attn_k_norm"))?,
            })
        } else {
            None
        };
        let scale = name(OUTPUT_SCALE);
        let output_scale = if file.tensors.contains_key(scale.as_str()) {
            file.vector(&scale)?.first().copied().unwrap_or(1.0)
        } else {
            1.0
        };
        layers.push(Gemma4Layer {
            attn_norm: file.vector(&name("attn_norm"))?,
            wq: file.matrix(&name("attn_q"))?,
            q_norm: file.vector(&name("attn_q_norm"))?,
            kv,
            wo: file.matrix(&name("attn_output"))?,
            post_attn_norm: file.vector(&name("post_attention_norm"))?,
            ffn_norm: file.vector(&name("ffn_norm"))?,
            w_gate: file.matrix(&name("ffn_gate"))?,
            w_up: file.matrix(&name("ffn_up"))?,
            w_down: file.matrix(&name("ffn_down"))?,
            post_ffn_norm: file.vector(&name("post_ffw_norm"))?,
            per_layer_gate: file.matrix(&name("inp_gate"))?,
            per_layer_proj: file.matrix(&name("proj"))?,
            per_layer_post_norm: file.vector(&name("post_norm"))?,
            output_scale,
        });
    }
    let weights = Gemma4Weights {
        token_embedding: Box::new(file.table(TOKEN_EMBEDDING)?),
        output: file.matrix(TOKEN_EMBEDDING)?,
        per_layer_embedding: Box::new(file.table(PER_LAYER_EMBEDDING)?),
        per_layer_model_proj: file.matrix(PER_LAYER_MODEL_PROJ)?,
        per_layer_proj_norm: file.vector(PER_LAYER_PROJ_NORM)?,
        rope_factors: file.vector(ROPE_FACTORS)?,
        output_norm: file.vector(OUTPUT_NORM)?,
        layers,
    };
    let model = Gemma4Model::new(config, weights).map_err(model_error)?;
    Ok(ModelWeights::from_graph(Box::new(model)))
}

/// What the memory estimate needs to know about a valid file.
pub(crate) struct Footprint {
    /// Shape whose key/value cache grows with the context: only the global
    /// layers that write keys and values.
    pub shape: ModelShape,
    /// Tensors kept in their file format, or converted to Q8_0.
    pub packed_bytes: u64,
    /// Tensors decoded to f32, plus the fixed-size sliding-window caches.
    pub f32_bytes: u64,
}

pub(crate) fn footprint(gguf: &GgufFile, context: u64) -> Result<Footprint, GgufError> {
    let mut config = graph_config(gguf)?;
    let mut packed_bytes = 0u64;
    let mut f32_bytes = 0u64;
    for info in &gguf.tensors {
        let table = [TOKEN_EMBEDDING, PER_LAYER_EMBEDDING].contains(&info.name.as_str());
        let converted = info.numel() / 32 * 34;
        // An F32, F16 or BF16 embedding is also decoded once as the output head.
        if info.name != PER_LAYER_EMBEDDING && !can_pack_for_cpu(info) {
            f32_bytes = f32_bytes.saturating_add(info.numel().saturating_mul(4));
        }
        if table || has_cpu_kernel(info.dtype) {
            packed_bytes = packed_bytes.saturating_add(info.byte_size());
        }
        if info.name != PER_LAYER_EMBEDDING && can_pack_for_cpu(info) && !has_cpu_kernel(info.dtype)
        {
            packed_bytes = packed_bytes.saturating_add(converted);
        }
    }
    let global_layers = (0..config.num_kv_layers)
        .filter(|&layer| !config.sliding[layer])
        .count();
    let kv_heads = config.num_kv_heads.iter().copied().max().unwrap_or(0);
    let ffn = config.ffn_dims.iter().copied().max().unwrap_or(0);
    let shape = ModelShape {
        num_layers: global_layers as u64,
        num_heads: config.num_heads as u64,
        num_kv_heads: kv_heads as u64,
        head_dim: config.head_dim_global as u64,
        hidden_dim: config.hidden_dim as u64,
        intermediate_dim: ffn as u64,
        vocab_size: config.vocab_size as u64,
    };
    config.max_seq_len = usize::try_from(context).unwrap_or(usize::MAX);
    // Without the global head size, only the sliding caches are counted.
    config.head_dim_global = 0;
    Ok(Footprint {
        shape,
        packed_bytes,
        f32_bytes: f32_bytes.saturating_add(config.kv_cache_bytes()),
    })
}

/// Build the tokenizer from the embedded vocabulary.
pub(crate) fn tokenizer(gguf: &GgufFile) -> Result<Gemma4Tokenizer, GgufError> {
    let model = gguf
        .metadata
        .get("tokenizer.ggml.model")
        .and_then(|v| v.as_str());
    if model != Some(ARCHITECTURE) {
        return Err(invalid(format!("unexpected tokenizer model {model:?}")));
    }
    let token_types = match gguf.metadata.get("tokenizer.ggml.token_type") {
        Some(MetadataValue::Array(values)) => values
            .iter()
            .map(|v| integer(v).and_then(|v| u32::try_from(v).ok()))
            .collect::<Option<Vec<u32>>>(),
        _ => None,
    }
    .ok_or_else(|| invalid("tokenizer.ggml.token_type is missing or invalid"))?;
    Gemma4Tokenizer::from_gguf_vocab(Gemma4Vocab {
        tokens: &string_array(gguf, "tokenizer.ggml.tokens")?,
        token_types: &token_types,
        merges: &string_array(gguf, "tokenizer.ggml.merges")?,
    })
    .map_err(invalid)
}

fn model_error(error: ModelError) -> GgufError {
    GgufError::InvalidFormat(error.to_string())
}

fn integer(value: &MetadataValue) -> Option<usize> {
    match value {
        MetadataValue::Uint8(v) => Some(usize::from(*v)),
        MetadataValue::Uint16(v) => Some(usize::from(*v)),
        MetadataValue::Uint32(v) => usize::try_from(*v).ok(),
        MetadataValue::Uint64(v) => usize::try_from(*v).ok(),
        MetadataValue::Int32(v) => usize::try_from(*v).ok(),
        MetadataValue::Int64(v) => usize::try_from(*v).ok(),
        _ => None,
    }
}

fn float(value: &MetadataValue) -> Option<f32> {
    match value {
        MetadataValue::Float32(v) => Some(*v),
        MetadataValue::Float64(v) => Some(*v as f32),
        _ => None,
    }
}

/// Typed access to `gemma4.*` keys. A key with the wrong type is an error,
/// also when it is optional.
struct Meta<'a>(&'a GgufFile);

impl Meta<'_> {
    fn optional<T>(
        &self,
        key: &str,
        read: impl Fn(&MetadataValue) -> Option<T>,
    ) -> Result<Option<T>, GgufError> {
        match self.0.metadata.get(&format!("{ARCHITECTURE}.{key}")) {
            None => Ok(None),
            Some(value) => read(value)
                .map(Some)
                .ok_or_else(|| invalid(format!("{key} has an invalid value"))),
        }
    }

    fn required<T>(
        &self,
        key: &str,
        read: impl Fn(&MetadataValue) -> Option<T>,
    ) -> Result<T, GgufError> {
        self.optional(key, read)?
            .ok_or_else(|| GgufError::MissingMetadata(format!("{ARCHITECTURE}.{key}")))
    }

    fn integer(&self, key: &str) -> Result<usize, GgufError> {
        self.required(key, integer)
    }

    fn float(&self, key: &str) -> Result<f32, GgufError> {
        self.required(key, float)
    }

    /// One value per layer, or a single value for all of them.
    fn per_layer(&self, key: &str, layers: usize) -> Result<Vec<usize>, GgufError> {
        self.required(key, |value| match value {
            MetadataValue::Array(values) if values.len() == layers => {
                values.iter().map(integer).collect()
            }
            MetadataValue::Array(_) => None,
            value => integer(value).map(|v| vec![v; layers]),
        })
    }

    fn pattern(&self, key: &str, layers: usize) -> Result<Vec<bool>, GgufError> {
        self.required(key, |value| match value {
            MetadataValue::Array(values) if values.len() == layers => {
                values.iter().map(MetadataValue::as_bool).collect()
            }
            _ => None,
        })
    }
}

fn tensor<'a>(gguf: &'a GgufFile, name: &str) -> Result<&'a TensorInfo, GgufError> {
    gguf.find_tensor(name)
        .ok_or_else(|| invalid(format!("missing tensor {name}")))
}

/// Check that the file has every tensor the model needs, with the right shape
/// and a readable format, and none that Flare would silently ignore.
fn check_tensors(gguf: &GgufFile, config: &Gemma4Config) -> Result<(), GgufError> {
    let (dim, layers) = (config.hidden_dim, config.num_layers());
    let per_layer = layers * config.per_layer_dim;
    let mut expected: HashMap<String, (Vec<usize>, bool)> = HashMap::new();
    let mut expect = |name: String, shape: &[usize], required: bool| {
        expected.insert(name, (shape.to_vec(), required));
    };
    expect(TOKEN_EMBEDDING.into(), &[dim, config.vocab_size], true);
    expect(
        PER_LAYER_EMBEDDING.into(),
        &[per_layer, config.vocab_size],
        true,
    );
    expect(PER_LAYER_MODEL_PROJ.into(), &[dim, per_layer], true);
    expect(PER_LAYER_PROJ_NORM.into(), &[config.per_layer_dim], true);
    expect(ROPE_FACTORS.into(), &[config.head_dim_global / 2], true);
    expect(OUTPUT_NORM.into(), &[dim], true);
    for i in 0..layers {
        let head_dim = config.head_dim(i);
        let q_dim = config.num_heads * head_dim;
        let kv_dim = config.num_kv_heads[i] * head_dim;
        let ffn = config.ffn_dims[i];
        for part in LAYER_TENSORS {
            let shape: &[usize] = match part {
                "attn_q" => &[dim, q_dim],
                "attn_q_norm" => &[head_dim],
                "attn_output" => &[q_dim, dim],
                "ffn_gate" | "ffn_up" => &[dim, ffn],
                "ffn_down" => &[ffn, dim],
                "inp_gate" => &[dim, config.per_layer_dim],
                "proj" => &[config.per_layer_dim, dim],
                _ => &[dim],
            };
            expect(format!("blk.{i}.{part}.weight"), shape, true);
        }
        for part in KV_TENSORS {
            let shape: &[usize] = match part {
                "attn_k_norm" => &[head_dim],
                _ => &[dim, kv_dim],
            };
            // Some files keep these in the sharing layers, which never use them.
            let used = i < config.num_kv_layers;
            expect(format!("blk.{i}.{part}.weight"), shape, used);
        }
        expect(format!("blk.{i}.{OUTPUT_SCALE}.weight"), &[1], false);
    }
    for info in &gguf.tensors {
        if info.name.contains("_exps.") || info.name.contains("ffn_gate_inp") {
            return Err(GgufError::UnsupportedArchitecture(
                "gemma4 mixture-of-experts models".into(),
            ));
        }
        let Some((shape, _)) = expected.remove(&info.name) else {
            return Err(invalid(format!(
                "unexpected or duplicate tensor {}",
                info.name
            )));
        };
        if !info
            .dimensions
            .iter()
            .copied()
            .eq(shape.iter().map(|&d| d as u64))
        {
            return Err(invalid(format!(
                "{} has shape {:?}, expected {shape:?}",
                info.name, info.dimensions
            )));
        }
        info.check_supported()?;
        if !can_dequantize(info.dtype) {
            return Err(GgufError::UnsupportedQuant(info.dtype));
        }
        if shape[0] % info.dtype.block_size() != 0 {
            return Err(invalid(format!(
                "{} rows are not whole {:?} blocks",
                info.name, info.dtype
            )));
        }
    }
    match expected.iter().find(|(_, (_, required))| *required) {
        Some((name, _)) => Err(invalid(format!("missing tensor {name}"))),
        None => Ok(()),
    }
}

/// Tensor data by name. Used after [`check_tensors`].
struct File<'a> {
    tensors: HashMap<&'a str, &'a TensorInfo>,
    data_offset: u64,
    source: ByteSource,
}

impl File<'_> {
    /// Bounds-checked view of a tensor's bytes.
    fn bytes(&self, name: &str) -> Result<(&TensorInfo, WeightBytes), GgufError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| invalid(format!("missing tensor {name}")))?;
        let start = self.data_offset.checked_add(info.offset);
        let bytes = start
            .and_then(|start| usize::try_from(start).ok())
            .zip(usize::try_from(info.byte_size()).ok())
            .and_then(|(start, len)| WeightBytes::shared(self.source.clone(), start, len))
            .ok_or_else(|| invalid(format!("tensor {name} lies outside the file")))?;
        Ok((info, bytes))
    }

    fn vector(&self, name: &str) -> Result<Vec<f32>, GgufError> {
        let (info, bytes) = self.bytes(name)?;
        dequantize_tensor(&bytes, info.dtype, info.numel() as usize)
    }

    fn matrix(&self, name: &str) -> Result<Matrix, GgufError> {
        let (info, data) = self.bytes(name)?;
        let (cols, rows) = (info.dimensions[0] as usize, info.dimensions[1] as usize);
        if !can_pack_for_cpu(info) {
            return Ok(Matrix::Dense {
                data: dequantize_tensor(&data, info.dtype, info.numel() as usize)?,
                rows,
                cols,
            });
        }
        match quant_to_weight_format(info.dtype) {
            Some(format) if has_cpu_kernel(info.dtype) => Ok(Matrix::Packed(RawWeight {
                data,
                format,
                num_rows: rows,
                blocks_per_row: cols / format.weights_per_block(),
            })),
            _ => pack_for_cpu(info, data.to_vec()).map(Matrix::Packed),
        }
    }

    fn table(&self, name: &str) -> Result<PackedRows, GgufError> {
        let (info, data) = self.bytes(name)?;
        let (cols, rows) = (info.dimensions[0] as usize, info.dimensions[1] as usize);
        let row_bytes = info.dtype.bytes_for_elements(cols as u64) as usize;
        if row_bytes.checked_mul(rows) != Some(data.len()) {
            return Err(invalid(format!("{name} rows are not whole blocks")));
        }
        // Report an undecodable format now rather than on the first token.
        dequantize_tensor(&data[..row_bytes], info.dtype, cols)?;
        Ok(PackedRows {
            data,
            dtype: info.dtype,
            rows,
            cols,
            row_bytes,
        })
    }
}

/// An embedding table left in its file format.
struct PackedRows {
    data: WeightBytes,
    dtype: QuantFormat,
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

impl RowTable for PackedRows {
    fn rows(&self) -> usize {
        self.rows
    }

    fn cols(&self) -> usize {
        self.cols
    }

    fn row_into(&self, row: usize, out: &mut [f32]) {
        let bytes = &self.data[row * self.row_bytes..(row + 1) * self.row_bytes];
        let values = dequantize_tensor(bytes, self.dtype, self.cols)
            .expect("`File::table` decoded a row of this format and size");
        out.copy_from_slice(&values);
    }
}
