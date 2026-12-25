//! Loads Nanbeige GGUF files (`general.architecture = nanbeige`).
//!
//! Metadata keys and tensor names follow llama.cpp
//! `src/models/nanbeige.cpp` and `conversion/nanbeige.py` at
//! `f3f1a8f2760f28325a5ec20c05b171e5b7c83a29`. Anything the forward pass does
//! not implement is an error, never ignored.

use std::collections::HashMap;

use flare_core::arch::nanbeige::{
    Matrix, NanbeigeConfig, NanbeigeLayer, NanbeigeModel, NanbeigeWeights,
};
use flare_core::model::RawWeight;
use flare_core::weight_bytes::{ByteSource, WeightBytes};

use crate::gguf::{
    can_pack_for_cpu, dequantize_tensor, has_cpu_kernel, pack_for_cpu, quant_to_weight_format,
    GgufError, GgufFile, MetadataValue, TensorInfo,
};
use crate::quantize::QuantFormat;

/// `general.architecture` of these files.
pub const ARCHITECTURE: &str = "nanbeige";

const LAYER_TENSORS: [&str; 9] = [
    "attn_norm",
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_norm",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
];

fn invalid(message: impl std::fmt::Display) -> GgufError {
    GgufError::InvalidFormat(format!("Nanbeige: {message}"))
}

/// `nanbeige.<key>`, if present.
fn value<'a>(gguf: &'a GgufFile, key: &str) -> Option<&'a MetadataValue> {
    gguf.metadata.get(&format!("{ARCHITECTURE}.{key}"))
}

/// A non-negative integer, if present. Other types are errors.
fn optional_size(gguf: &GgufFile, key: &str) -> Result<Option<usize>, GgufError> {
    let wide = match value(gguf, key) {
        None => return Ok(None),
        Some(MetadataValue::Uint8(v)) => Some(u64::from(*v)),
        Some(MetadataValue::Uint16(v)) => Some(u64::from(*v)),
        Some(MetadataValue::Uint32(v)) => Some(u64::from(*v)),
        Some(MetadataValue::Uint64(v)) => Some(*v),
        Some(MetadataValue::Int32(v)) => u64::try_from(*v).ok(),
        Some(MetadataValue::Int64(v)) => u64::try_from(*v).ok(),
        Some(_) => None,
    };
    wide.and_then(|v| usize::try_from(v).ok())
        .map(Some)
        .ok_or_else(|| invalid(format!("{ARCHITECTURE}.{key} is not a valid size")))
}

fn size(gguf: &GgufFile, key: &str) -> Result<usize, GgufError> {
    optional_size(gguf, key)?
        .ok_or_else(|| GgufError::MissingMetadata(format!("{ARCHITECTURE}.{key}")))
}

fn float(gguf: &GgufFile, key: &str) -> Result<f32, GgufError> {
    match value(gguf, key) {
        Some(MetadataValue::Float32(v)) => Ok(*v),
        Some(MetadataValue::Float64(v)) => Ok(*v as f32),
        Some(_) => Err(invalid(format!("{ARCHITECTURE}.{key} is not a number"))),
        None => Err(GgufError::MissingMetadata(format!("{ARCHITECTURE}.{key}"))),
    }
}

/// Read and check the hyperparameters and the shape of every tensor, from the
/// header alone.
///
/// `max_seq_len` is the trained context (524,288 tokens for Nanbeige 4.3).
/// Lower it before loading: the key/value memory of all loops is reserved for
/// that many tokens.
///
/// # Errors
///
/// Returns an error for missing, mistyped or inconsistent metadata, for
/// missing, duplicate, unknown or misshapen tensors, and for features the
/// forward pass does not implement.
pub fn config_from_gguf(gguf: &GgufFile) -> Result<NanbeigeConfig, GgufError> {
    if gguf.architecture() != Some(ARCHITECTURE) {
        return Err(invalid("not a nanbeige file"));
    }
    let mut tensors: HashMap<&str, &TensorInfo> = HashMap::with_capacity(gguf.tensors.len());
    for info in &gguf.tensors {
        if tensors.insert(info.name.as_str(), info).is_some() {
            return Err(invalid(format!("duplicate tensor {}", info.name)));
        }
    }

    let head_dim = size(gguf, "attention.key_length")?;
    let num_heads = size(gguf, "attention.head_count")?;
    for key in ["attention.value_length", "rope.dimension_count"] {
        if optional_size(gguf, key)?.is_some_and(|n| n != head_dim) {
            return Err(invalid(format!(
                "{key} must equal the key length {head_dim}"
            )));
        }
    }
    if optional_size(gguf, "expert_count")?.is_some_and(|n| n > 0) {
        return Err(invalid("mixture-of-experts files are not supported"));
    }
    if value(gguf, "rope.scaling.type")
        .is_some_and(|v| !matches!(v, MetadataValue::String(s) if s == "none"))
    {
        return Err(invalid("RoPE scaling is not supported"));
    }
    if value(gguf, "attention.scale").is_some() {
        return Err(invalid("a custom attention scale is not supported"));
    }
    let vocab_size = match tensors
        .get("token_embd.weight")
        .map(|t| t.dimensions.as_slice())
    {
        Some(&[_, rows]) => usize::try_from(rows).map_err(|_| invalid("vocabulary too large"))?,
        Some(_) => return Err(invalid("token_embd.weight is not a matrix")),
        None => return Err(GgufError::TensorNotFound("token_embd.weight".into())),
    };
    if optional_size(gguf, "vocab_size")?.is_some_and(|n| n != vocab_size) {
        return Err(invalid("vocab_size does not match token_embd.weight"));
    }
    let config = NanbeigeConfig {
        vocab_size,
        hidden_dim: size(gguf, "embedding_length")?,
        intermediate_dim: size(gguf, "feed_forward_length")?,
        num_layers: size(gguf, "block_count")?,
        // llama.cpp also runs files without this key once.
        num_loops: optional_size(gguf, "num_loops")?.unwrap_or(1),
        num_heads,
        num_kv_heads: optional_size(gguf, "attention.head_count_kv")?.unwrap_or(num_heads),
        head_dim,
        max_seq_len: size(gguf, "context_length")?,
        rope_theta: float(gguf, "rope.freq_base")?,
        rms_norm_eps: float(gguf, "attention.layer_norm_rms_epsilon")?,
        skip_loop_final_norm: match value(gguf, "skip_loop_final_norm") {
            None => false,
            Some(MetadataValue::Bool(skip)) => *skip,
            Some(_) => return Err(invalid("skip_loop_final_norm is not a boolean")),
        },
    };
    // Also bounds the layer count before the loop below.
    config.validate().map_err(invalid)?;

    let mut known = 2; // the token embedding and the output norm
    for (name, shape) in [
        ("token_embd.weight", vec![config.hidden_dim, vocab_size]),
        ("output_norm.weight", vec![config.hidden_dim]),
    ] {
        check_shape(&tensors, name, &shape)?;
    }
    if tensors.contains_key("output.weight") {
        check_shape(&tensors, "output.weight", &[config.hidden_dim, vocab_size])?;
        known += 1;
    }
    for layer in 0..config.num_layers {
        for tensor in LAYER_TENSORS {
            let name = format!("blk.{layer}.{tensor}.weight");
            check_shape(&tensors, &name, &layer_shape(&config, tensor))?;
            known += 1;
        }
    }
    if known != tensors.len() {
        // Biases, RoPE factors, extra layers: running without them would
        // silently give wrong output.
        let unknown = gguf
            .tensors
            .iter()
            .map(|t| t.name.as_str())
            .find(|name| !is_known(name, config.num_layers))
            .unwrap_or("?");
        return Err(invalid(format!("unsupported tensor {unknown}")));
    }
    Ok(config)
}

fn is_known(name: &str, num_layers: usize) -> bool {
    if ["token_embd.weight", "output_norm.weight", "output.weight"].contains(&name) {
        return true;
    }
    name.strip_prefix("blk.")
        .and_then(|rest| rest.strip_suffix(".weight"))
        .and_then(|rest| rest.split_once('.'))
        .is_some_and(|(layer, tensor)| {
            layer.parse::<usize>().is_ok_and(|n| n < num_layers) && LAYER_TENSORS.contains(&tensor)
        })
}

/// GGUF dimensions: `[inputs, outputs]` for a matrix.
fn layer_shape(c: &NanbeigeConfig, tensor: &str) -> Vec<usize> {
    let (q, kv) = (c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim);
    match tensor {
        "attn_q" => vec![c.hidden_dim, q],
        "attn_k" | "attn_v" => vec![c.hidden_dim, kv],
        "attn_output" => vec![q, c.hidden_dim],
        "ffn_gate" | "ffn_up" => vec![c.hidden_dim, c.intermediate_dim],
        "ffn_down" => vec![c.intermediate_dim, c.hidden_dim],
        _ => vec![c.hidden_dim],
    }
}

fn check_shape(
    tensors: &HashMap<&str, &TensorInfo>,
    name: &str,
    shape: &[usize],
) -> Result<(), GgufError> {
    let info = tensors
        .get(name)
        .ok_or_else(|| GgufError::TensorNotFound(name.into()))?;
    if !info
        .dimensions
        .iter()
        .copied()
        .eq(shape.iter().map(|&n| n as u64))
    {
        return Err(invalid(format!(
            "{name} has shape {:?}, expected {shape:?}",
            info.dimensions
        )));
    }
    let dense = matches!(
        info.dtype,
        QuantFormat::F32 | QuantFormat::F16 | QuantFormat::BF16
    );
    if shape.len() == 1 && info.dtype != QuantFormat::F32 {
        return Err(invalid(format!("{name} must be F32")));
    }
    if !dense && !can_pack_for_cpu(info) {
        return Err(invalid(format!(
            "{name} is stored as {:?}, which cannot be used at this width",
            info.dtype
        )));
    }
    Ok(())
}

/// Load a model from `source`, the complete GGUF file (a memory map or bytes
/// in memory), with room for `context` tokens.
///
/// Matrices with a CPU kernel (Q8_0, Q4_0, Q4_1, Q4_K, Q6_K) are borrowed
/// from `source`; other quantized ones are converted to Q8_0, and F16 and
/// BF16 ones to f32. Each is held once, however many loops use it.
///
/// # Errors
///
/// As [`config_from_gguf`], and when a tensor lies outside `source`, when
/// `context` is zero or exceeds the trained context, or when the key/value
/// memory cannot be reserved.
pub fn load(
    gguf: &GgufFile,
    source: ByteSource,
    context: usize,
) -> Result<NanbeigeModel, GgufError> {
    let mut config = config_from_gguf(gguf)?;
    if context == 0 || context > config.max_seq_len {
        return Err(invalid(format!(
            "context {context} is not between 1 and the trained {}",
            config.max_seq_len
        )));
    }
    config.max_seq_len = context;
    let tensors: HashMap<&str, &TensorInfo> =
        gguf.tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let reader = Reader {
        gguf,
        tensors,
        source,
    };
    let mut layers = Vec::with_capacity(config.num_layers);
    for layer in 0..config.num_layers {
        let name = |tensor: &str| format!("blk.{layer}.{tensor}.weight");
        layers.push(NanbeigeLayer {
            attn_norm: reader.values(&name("attn_norm"))?,
            wq: reader.matrix(&name("attn_q"))?,
            wk: reader.matrix(&name("attn_k"))?,
            wv: reader.matrix(&name("attn_v"))?,
            wo: reader.matrix(&name("attn_output"))?,
            ffn_norm: reader.values(&name("ffn_norm"))?,
            w_gate: reader.matrix(&name("ffn_gate"))?,
            w_up: reader.matrix(&name("ffn_up"))?,
            w_down: reader.matrix(&name("ffn_down"))?,
        });
    }
    let output = if gguf.find_tensor("output.weight").is_some() {
        Some(reader.matrix("output.weight")?)
    } else {
        None
    };
    let weights = NanbeigeWeights {
        token_embedding: reader.matrix("token_embd.weight")?,
        layers,
        output_norm: reader.values("output_norm.weight")?,
        output,
    };
    NanbeigeModel::new(config, weights).map_err(invalid)
}

/// Reads tensors whose shapes [`config_from_gguf`] has checked.
struct Reader<'a> {
    gguf: &'a GgufFile,
    tensors: HashMap<&'a str, &'a TensorInfo>,
    source: ByteSource,
}

impl Reader<'_> {
    fn locate(&self, name: &str) -> Result<(&TensorInfo, usize, usize), GgufError> {
        let info = *self
            .tensors
            .get(name)
            .ok_or_else(|| GgufError::TensorNotFound(name.into()))?;
        let file_len = (*self.source).as_ref().len() as u64;
        let bytes = (info.numel() / info.dtype.block_size().max(1) as u64)
            .checked_mul(info.dtype.block_bytes() as u64);
        self.gguf
            .tensor_data_offset
            .checked_add(info.offset)
            .and_then(|start| Some((start, start.checked_add(bytes?)?)))
            .filter(|&(_, end)| end <= file_len)
            .map(|(start, end)| (info, start as usize, end as usize))
            .ok_or_else(|| invalid(format!("tensor {name} lies outside the file")))
    }

    fn values(&self, name: &str) -> Result<Vec<f32>, GgufError> {
        let (info, start, end) = self.locate(name)?;
        let bytes = &(*self.source).as_ref()[start..end];
        dequantize_tensor(bytes, info.dtype, info.numel() as usize)
    }

    fn matrix(&self, name: &str) -> Result<Matrix, GgufError> {
        let (info, start, end) = self.locate(name)?;
        if !can_pack_for_cpu(info) {
            return Ok(Matrix::Dense(self.values(name)?));
        }
        let format = quant_to_weight_format(info.dtype).filter(|_| has_cpu_kernel(info.dtype));
        let Some(format) = format else {
            let bytes = (*self.source).as_ref()[start..end].to_vec();
            return pack_for_cpu(info, bytes).map(Matrix::Packed);
        };
        let data = WeightBytes::shared(self.source.clone(), start, end - start)
            .ok_or_else(|| invalid(format!("tensor {name} lies outside the file")))?;
        Ok(Matrix::Packed(RawWeight {
            data,
            format,
            num_rows: info.dimensions[1] as usize,
            blocks_per_row: info.dimensions[0] as usize / format.weights_per_block(),
        }))
    }
}
