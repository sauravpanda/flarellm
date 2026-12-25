//! Loads Nanbeige GGUF files (`general.architecture = nanbeige`).
//!
//! Metadata keys and tensor names follow llama.cpp
//! `src/models/nanbeige.cpp` and `conversion/nanbeige.py` at
//! `f3f1a8f2760f28325a5ec20c05b171e5b7c83a29`. Anything the forward pass does
//! not implement is an error, never ignored.

use std::collections::{HashMap, HashSet};

use flare_core::arch::nanbeige::{
    Matrix, NanbeigeConfig, NanbeigeLayer, NanbeigeModel, NanbeigeWeights,
};
use flare_core::config::{Architecture, ModelConfig};
use flare_core::model::{ModelWeights, RawWeight};
use flare_core::tensor::Tensor;

use crate::gguf::{can_pack_for_cpu, GgufError, GgufFile, MetadataValue, TensorInfo};
use crate::quantize::QuantFormat;

/// `general.architecture` of these files.
pub(crate) const ARCHITECTURE: &str = "nanbeige";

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
/// Lower it before creating the model: key/value memory for that many tokens is
/// reserved in every loop.
///
/// # Errors
///
/// Returns an error for missing, mistyped or inconsistent metadata, for
/// missing, duplicate, unknown or misshapen tensors, and for features the
/// forward pass does not implement.
pub(crate) fn config_from_gguf(gguf: &GgufFile) -> Result<NanbeigeConfig, GgufError> {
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

/// Configuration for the shared code. `num_layers` counts stored layers; every
/// loop adds its own keys and values, see [`state_bytes`].
pub(crate) fn config(gguf: &GgufFile) -> Result<ModelConfig, GgufError> {
    let c = config_from_gguf(gguf)?;
    Ok(ModelConfig {
        architecture: Architecture::Nanbeige,
        vocab_size: c.vocab_size,
        hidden_dim: c.hidden_dim,
        intermediate_dim: c.intermediate_dim,
        num_layers: c.num_layers,
        num_heads: c.num_heads,
        num_kv_heads: c.num_kv_heads,
        head_dim: c.head_dim,
        max_seq_len: c.max_seq_len,
        rope_theta: c.rope_theta,
        rms_norm_eps: c.rms_norm_eps,
        ..ModelConfig::default()
    })
}

/// Bytes of f32 keys and values for `tokens` tokens, over all loops.
pub(crate) fn state_bytes(gguf: &GgufFile, tokens: u64) -> Result<u64, GgufError> {
    let c = config_from_gguf(gguf)?;
    let per_token = [2, c.num_kv_heads, c.head_dim, std::mem::size_of::<f32>()]
        .iter()
        .fold(c.kv_layers() as u64, |n, &x| n.saturating_mul(x as u64));
    Ok(per_token.saturating_mul(tokens))
}

/// Every quantized matrix, the embedding and output layer included.
pub(crate) fn packed_tensors(gguf: &GgufFile) -> Result<HashSet<String>, GgufError> {
    config_from_gguf(gguf)?;
    Ok(gguf
        .tensors
        .iter()
        .filter(|info| can_pack_for_cpu(info))
        .map(|info| info.name.clone())
        .collect())
}

/// Build the graph. Each matrix is held once, however many loops use it.
pub(crate) fn assemble(
    gguf: &GgufFile,
    dense: &mut HashMap<String, Tensor>,
    packed: &mut HashMap<String, RawWeight>,
) -> Result<ModelWeights, GgufError> {
    let config = config_from_gguf(gguf)?;
    let mut values = |name: &str| {
        dense
            .remove(name)
            .map(|tensor| tensor.data().to_vec())
            .ok_or_else(|| GgufError::TensorNotFound(name.into()))
    };
    let mut matrix = |name: &str| match packed.remove(name) {
        Some(raw) => Ok(Matrix::Packed(raw)),
        None => values(name).map(Matrix::Dense),
    };
    let token_embedding = matrix("token_embd.weight")?;
    let output = gguf
        .find_tensor("output.weight")
        .map(|info| matrix(&info.name))
        .transpose()?;
    let mut layers = Vec::with_capacity(config.num_layers);
    for layer in 0..config.num_layers {
        let name = |tensor: &str| format!("blk.{layer}.{tensor}.weight");
        layers.push(NanbeigeLayer {
            wq: matrix(&name("attn_q"))?,
            wk: matrix(&name("attn_k"))?,
            wv: matrix(&name("attn_v"))?,
            wo: matrix(&name("attn_output"))?,
            w_gate: matrix(&name("ffn_gate"))?,
            w_up: matrix(&name("ffn_up"))?,
            w_down: matrix(&name("ffn_down"))?,
            attn_norm: Vec::new(),
            ffn_norm: Vec::new(),
        });
    }
    for (i, layer) in layers.iter_mut().enumerate() {
        layer.attn_norm = values(&format!("blk.{i}.attn_norm.weight"))?;
        layer.ffn_norm = values(&format!("blk.{i}.ffn_norm.weight"))?;
    }
    let weights = NanbeigeWeights {
        token_embedding,
        layers,
        output_norm: values("output_norm.weight")?,
        output,
    };
    let model = NanbeigeModel::new(config, weights).map_err(invalid)?;
    Ok(ModelWeights::from_graph(Box::new(model)))
}
