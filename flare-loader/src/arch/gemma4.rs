//! Load Gemma 4 dense text models (`general.architecture` = `gemma4`).
//!
//! Metadata keys and tensor names follow llama.cpp's `src/models/gemma4.cpp`
//! and `conversion/gemma.py`. A file is used only if every tensor is known and
//! has the expected shape, so variants that need other maths (mixture of
//! experts, fused projections, models without per-layer embeddings) are
//! errors instead of wrong output.

use std::collections::{HashMap, HashSet};

use flare_core::arch::gemma4::{
    Gemma4Config, Gemma4Layer, Gemma4Model, Gemma4Tokenizer, Gemma4Vocab, Gemma4Weights,
    KvProjection, Matrix, RowTable,
};
use flare_core::config::{Architecture, ModelConfig};
use flare_core::error::ModelError;
use flare_core::model::{ByteSource, ModelWeights, RawWeight};
use flare_core::tensor::Tensor;
use flare_core::weight_bytes::WeightBytes;

use crate::gguf::{
    can_pack_for_cpu, dequantize_tensor, has_cpu_kernel, pack_for_cpu, quant_to_weight_format,
    GgufError, GgufFile, MetadataValue, TensorInfo,
};
use crate::inspect::can_dequantize;
use crate::quantize::QuantFormat;
use crate::tokenizer::string_array;
use crate::weights::FileReader;

/// `general.architecture` of these files.
pub(crate) const ARCHITECTURE: &str = "gemma4";

/// Context allocated unless the caller changes `ModelConfig::max_seq_len`. The
/// trained context (131072 for E2B) would need gigabytes of cache.
const DEFAULT_CONTEXT: usize = 4096;

/// Size of the largest model whose layout [`check_streamed_layout`] accepts.
const E2B_LAYERS: usize = 35;
const E2B_HIDDEN_DIM: usize = 1536;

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
    build(config, file)
}

/// Build the model from tensors loaded one at a time, with the per-layer table
/// left in the file: `read` fetches its rows. `dense` and `packed` hold the
/// other tensors, decoded as [`packed_tensors`] says.
pub(crate) fn assemble_file_backed(
    gguf: &GgufFile,
    dense: &mut HashMap<String, Tensor>,
    packed: &mut HashMap<String, RawWeight>,
    read: FileReader,
) -> Result<ModelWeights, GgufError> {
    check_streamed_layout(gguf)?;
    let config = graph_config(gguf)?;
    let loaded = Loaded {
        gguf,
        dense,
        packed,
        read: Some(read),
    };
    build(config, loaded)
}

/// The table that [`assemble_file_backed`] leaves in the file.
pub(crate) fn file_backed_tensor(gguf: &GgufFile) -> Option<&TensorInfo> {
    gguf.find_tensor(PER_LAYER_EMBEDDING)
}

/// Accept only the tensor formats of the official E2B Q4_0 file, the ones whose
/// output is checked in browsers.
pub(crate) fn check_streamed_layout(gguf: &GgufFile) -> Result<(), GgufError> {
    let unsupported = |what: String| {
        GgufError::UnsupportedArchitecture(format!(
            "Gemma 4 loads one tensor at a time, as in a browser, only from a file with the layout of the official E2B Q4_0 file: {what}"
        ))
    };
    let config = graph_config(gguf)?;
    if config.num_layers() > E2B_LAYERS || config.hidden_dim > E2B_HIDDEN_DIM {
        return Err(unsupported(format!(
            "it has {} layers of width {}",
            config.num_layers(),
            config.hidden_dim
        )));
    }
    for info in &gguf.tensors {
        let expected = match info.name.as_str() {
            TOKEN_EMBEDDING => QuantFormat::Q8_0,
            PER_LAYER_MODEL_PROJ => QuantFormat::BF16,
            _ if info.dimensions.len() == 2 => QuantFormat::Q4_0,
            _ => QuantFormat::F32,
        };
        if info.dtype != expected {
            return Err(unsupported(format!(
                "{} is {:?}, not {expected:?}",
                info.name, info.dtype
            )));
        }
    }
    Ok(())
}

/// Where [`build`] gets a model's tensors. Used after [`check_tensors`].
trait Tensors {
    fn contains(&self, name: &str) -> bool;
    fn vector(&mut self, name: &str) -> Result<Vec<f32>, GgufError>;
    fn matrix(&mut self, name: &str) -> Result<Matrix, GgufError>;
    fn table(&mut self, name: &str) -> Result<Box<dyn RowTable>, GgufError>;
}

fn build(config: Gemma4Config, mut file: impl Tensors) -> Result<ModelWeights, GgufError> {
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
        let output_scale = if file.contains(&scale) {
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
        token_embedding: file.table(TOKEN_EMBEDDING)?,
        output: file.matrix(TOKEN_EMBEDDING)?,
        per_layer_embedding: file.table(PER_LAYER_EMBEDDING)?,
        per_layer_model_proj: file.matrix(PER_LAYER_MODEL_PROJ)?,
        per_layer_proj_norm: file.vector(PER_LAYER_PROJ_NORM)?,
        rope_factors: file.vector(ROPE_FACTORS)?,
        output_norm: file.vector(OUTPUT_NORM)?,
        layers,
    };
    let model = Gemma4Model::new(config, weights).map_err(model_error)?;
    Ok(ModelWeights::from_graph(Box::new(model)))
}

/// Bytes of keys and values allocated for a context of `tokens` tokens.
pub(crate) fn state_bytes(gguf: &GgufFile, tokens: u64) -> Result<u64, GgufError> {
    let mut config = graph_config(gguf)?;
    config.max_seq_len = usize::try_from(tokens).unwrap_or(usize::MAX);
    Ok(config.kv_cache_bytes())
}

/// Every quantized matrix, both embedding tables included. Preflight sizes the
/// model with this; [`load_mapped`] also leaves other tables in their format.
pub(crate) fn packed_tensors(gguf: &GgufFile) -> Result<HashSet<String>, GgufError> {
    graph_config(gguf)?;
    Ok(gguf
        .tensors
        .iter()
        .filter(|info| can_pack_for_cpu(info))
        .map(|info| info.name.clone())
        .collect())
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

/// The complete file.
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
}

impl Tensors for File<'_> {
    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn vector(&mut self, name: &str) -> Result<Vec<f32>, GgufError> {
        let (info, bytes) = self.bytes(name)?;
        dequantize_tensor(&bytes, info.dtype, info.numel() as usize)
    }

    fn matrix(&mut self, name: &str) -> Result<Matrix, GgufError> {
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

    fn table(&mut self, name: &str) -> Result<Box<dyn RowTable>, GgufError> {
        let (info, data) = self.bytes(name)?;
        Ok(Box::new(PackedRows::new(info, data)?))
    }
}

/// Tensors loaded one at a time.
struct Loaded<'a> {
    gguf: &'a GgufFile,
    dense: &'a mut HashMap<String, Tensor>,
    packed: &'a mut HashMap<String, RawWeight>,
    /// Taken by the per-layer table.
    read: Option<FileReader>,
}

impl Tensors for Loaded<'_> {
    fn contains(&self, name: &str) -> bool {
        // By the file, so that a tensor nobody loaded is an error.
        self.gguf.find_tensor(name).is_some()
    }

    fn vector(&mut self, name: &str) -> Result<Vec<f32>, GgufError> {
        self.dense
            .remove(name)
            .map(Tensor::into_data)
            .ok_or_else(|| invalid(format!("tensor {name} was not loaded")))
    }

    fn matrix(&mut self, name: &str) -> Result<Matrix, GgufError> {
        if let Some(weight) = self.packed.remove(name) {
            return Ok(Matrix::Packed(weight));
        }
        let info = tensor(self.gguf, name)?;
        Ok(Matrix::Dense {
            rows: info.dimensions[1] as usize,
            cols: info.dimensions[0] as usize,
            data: self.vector(name)?,
        })
    }

    /// The per-layer table stays in the file; the token embedding shares its
    /// bytes with the output head, which takes them out of the map later.
    fn table(&mut self, name: &str) -> Result<Box<dyn RowTable>, GgufError> {
        let info = tensor(self.gguf, name)?;
        if name != PER_LAYER_EMBEDDING {
            let weight = self
                .packed
                .get(name)
                .filter(|_| has_cpu_kernel(info.dtype))
                .ok_or_else(|| invalid(format!("tensor {name} was not loaded packed")))?;
            return Ok(Box::new(PackedRows::new(info, weight.data.clone())?));
        }
        let read = self.read.take().ok_or_else(|| invalid("no file reader"))?;
        let layout = RowLayout::new(info)?;
        let start = self
            .gguf
            .tensor_data_offset
            .checked_add(info.offset)
            .filter(|start| start.checked_add(info.byte_size()).is_some())
            .ok_or_else(|| invalid(format!("tensor {name} lies outside the file")))?;
        Ok(Box::new(FileRows {
            layout,
            start,
            read,
        }))
    }
}

/// Shape and format of a table whose rows are decoded one at a time.
struct RowLayout {
    dtype: QuantFormat,
    rows: usize,
    cols: usize,
    row_bytes: usize,
}

impl RowLayout {
    fn new(info: &TensorInfo) -> Result<Self, GgufError> {
        let (cols, rows) = (info.dimensions[0] as usize, info.dimensions[1] as usize);
        let row_bytes = info.dtype.bytes_for_elements(cols as u64) as usize;
        if (row_bytes as u64).checked_mul(rows as u64) != Some(info.byte_size()) {
            return Err(invalid(format!("{} rows are not whole blocks", info.name)));
        }
        let layout = Self {
            dtype: info.dtype,
            rows,
            cols,
            row_bytes,
        };
        // Report an undecodable format now rather than on the first token.
        dequantize_tensor(&vec![0; row_bytes], info.dtype, cols)?;
        Ok(layout)
    }

    fn decode(&self, bytes: &[u8], out: &mut [f32]) -> Result<(), ModelError> {
        let values = dequantize_tensor(bytes, self.dtype, self.cols)
            .map_err(|e| ModelError::WeightRead(e.to_string()))?;
        out.copy_from_slice(&values);
        Ok(())
    }
}

/// An embedding table left in its file format, in memory or in a memory map.
struct PackedRows {
    layout: RowLayout,
    data: WeightBytes,
}

impl PackedRows {
    fn new(info: &TensorInfo, data: WeightBytes) -> Result<Self, GgufError> {
        let layout = RowLayout::new(info)?;
        if data.len() as u64 != info.byte_size() {
            return Err(invalid(format!("tensor {} has the wrong size", info.name)));
        }
        Ok(Self { layout, data })
    }
}

impl RowTable for PackedRows {
    fn rows(&self) -> usize {
        self.layout.rows
    }

    fn cols(&self) -> usize {
        self.layout.cols
    }

    fn row_into(&self, row: usize, out: &mut [f32]) -> Result<(), ModelError> {
        let size = self.layout.row_bytes;
        self.layout
            .decode(&self.data[row * size..(row + 1) * size], out)
    }
}

/// An embedding table that stays in the model file.
struct FileRows {
    layout: RowLayout,
    /// File offset of the first row.
    start: u64,
    read: FileReader,
}

impl RowTable for FileRows {
    fn rows(&self) -> usize {
        self.layout.rows
    }

    fn cols(&self) -> usize {
        self.layout.cols
    }

    fn row_into(&self, row: usize, out: &mut [f32]) -> Result<(), ModelError> {
        assert!(row < self.layout.rows, "row {row} is outside the table");
        let mut bytes = vec![0; self.layout.row_bytes];
        let offset = self.start + row as u64 * bytes.len() as u64;
        (self.read)(offset, &mut bytes).map_err(ModelError::WeightRead)?;
        self.layout.decode(&bytes, out)
    }
}
