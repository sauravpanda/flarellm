//! Loads the text part of Qwen3.5 GGUF files (`general.architecture` =
//! `qwen35`) into [`Qwen35Model`].
//!
//! Metadata keys, tensor names and shapes follow llama.cpp
//! `f3f1a8f2760f28325a5ec20c05b171e5b7c83a29` (`src/models/qwen35.cpp`,
//! `src/llama-arch.cpp`). MTP blocks after the text layers are skipped. Every
//! other tensor must be one the model uses, so that a variant with extra
//! weights is refused instead of giving wrong output.

use std::collections::{HashMap, HashSet};

use flare_core::arch::qwen35::{
    FullAttention, LayerKind, LinearAttention, Matrix, Mixer, Qwen35Config, Qwen35Layer,
    Qwen35Model, Qwen35Weights,
};
use flare_core::config::{Architecture, ModelConfig};
use flare_core::model::{ModelWeights, RawWeight};
use flare_core::tensor::Tensor;

use crate::gguf::{
    can_pack_for_cpu, dequantize_tensor, GgufError, GgufFile, MetadataValue, TensorInfo,
};

/// The value of `general.architecture`.
pub(super) const ARCHITECTURE: &str = "qwen35";

const LINEAR_TENSORS: [&str; 9] = [
    "attn_qkv.weight",
    "attn_gate.weight",
    "ssm_conv1d.weight",
    "ssm_a",
    "ssm_dt.bias",
    "ssm_alpha.weight",
    "ssm_beta.weight",
    "ssm_norm.weight",
    "ssm_out.weight",
];
const FULL_TENSORS: [&str; 6] = [
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_output.weight",
    "attn_q_norm.weight",
    "attn_k_norm.weight",
];
const SHARED_TENSORS: [&str; 5] = [
    "attn_norm.weight",
    "post_attention_norm.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_down.weight",
];

fn invalid(message: impl Into<String>) -> GgufError {
    GgufError::InvalidFormat(format!("Qwen3.5: {}", message.into()))
}

/// A `qwen35.*` metadata value, if present.
fn meta<'a>(gguf: &'a GgufFile, key: &str) -> Option<&'a MetadataValue> {
    gguf.metadata.get(&format!("{ARCHITECTURE}.{key}"))
}

fn as_size(value: &MetadataValue) -> Option<usize> {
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

fn optional_size(gguf: &GgufFile, key: &str) -> Result<Option<usize>, GgufError> {
    meta(gguf, key)
        .map(|v| as_size(v).ok_or_else(|| invalid(format!("{key} is not a valid size"))))
        .transpose()
}

fn size(gguf: &GgufFile, key: &str) -> Result<usize, GgufError> {
    optional_size(gguf, key)?
        .ok_or_else(|| GgufError::MissingMetadata(format!("{ARCHITECTURE}.{key}")))
}

fn float(gguf: &GgufFile, key: &str) -> Result<f32, GgufError> {
    match meta(gguf, key) {
        Some(MetadataValue::Float32(v)) => Ok(*v),
        Some(MetadataValue::Float64(v)) => Ok(*v as f32),
        Some(_) => Err(invalid(format!("{key} is not a number"))),
        None => Err(GgufError::MissingMetadata(format!("{ARCHITECTURE}.{key}"))),
    }
}

/// Which text layers are recurrent, from the explicit list or the interval.
fn layer_kinds(
    gguf: &GgufFile,
    text_layers: usize,
    all_layers: usize,
) -> Result<Vec<LayerKind>, GgufError> {
    let kind = |recurrent| match recurrent {
        true => LayerKind::Linear,
        false => LayerKind::Full,
    };
    if let Some(value) = meta(gguf, "attention.recurrent_layers") {
        let MetadataValue::Array(flags) = value else {
            return Err(invalid("attention.recurrent_layers is not a list"));
        };
        if flags.len() != all_layers {
            return Err(invalid(format!(
                "attention.recurrent_layers has {} entries for {all_layers} blocks",
                flags.len()
            )));
        }
        return flags[..text_layers]
            .iter()
            .map(|flag| match flag {
                MetadataValue::Bool(recurrent) => Ok(kind(*recurrent)),
                other => as_size(other)
                    .map(|n| kind(n != 0))
                    .ok_or_else(|| invalid("attention.recurrent_layers is not a list of flags")),
            })
            .collect();
    }
    let interval = optional_size(gguf, "full_attention_interval")?.unwrap_or(4);
    if interval == 0 {
        return Err(invalid("full_attention_interval is 0"));
    }
    Ok((1..=text_layers).map(|i| kind(i % interval != 0)).collect())
}

/// Interleaved M-RoPE assigns every rotary pair to the time, height or width
/// position, which are equal for text, or to a fourth position that is always
/// 0 for text. Refuse layouts that use the fourth one: only without it is
/// M-RoPE the same as ordinary RoPE (`ggml_mrope_cache_init`, `is_imrope`).
fn check_rope_sections(gguf: &GgufFile, rope_dim: usize) -> Result<(), GgufError> {
    let Some(MetadataValue::Array(values)) = meta(gguf, "rope.dimension_sections") else {
        return Err(GgufError::MissingMetadata(format!(
            "{ARCHITECTURE}.rope.dimension_sections"
        )));
    };
    let sections: Option<Vec<usize>> = values.iter().map(as_size).collect();
    let bad = || invalid("rope.dimension_sections is not a text-compatible M-RoPE layout");
    let sections = sections
        .filter(|s| s.len() == 4 && s.iter().all(|&n| n <= rope_dim))
        .ok_or_else(bad)?;
    let total: usize = sections.iter().sum();
    let covered = |pair: usize| {
        let sector = pair % total;
        sector < 3 * sections[sector % 3]
    };
    if total == 0 || !(0..rope_dim / 2).all(covered) {
        return Err(bad());
    }
    Ok(())
}

/// Refuse settings that change the computation in ways the model ignores.
fn check_unsupported(gguf: &GgufFile) -> Result<(), GgufError> {
    let prefix = format!("{ARCHITECTURE}.rope.scaling.");
    for (key, value) in &gguf.metadata {
        let Some(name) = key.strip_prefix(&prefix) else {
            continue;
        };
        let neutral = match (name, value) {
            ("type", MetadataValue::String(s)) => s == "none",
            ("factor" | "attn_factor", MetadataValue::Float32(v)) => *v == 1.0,
            _ => false,
        };
        if !neutral {
            return Err(invalid(format!("{key} is not supported")));
        }
    }
    for key in ["expert_count", "expert_used_count"] {
        if optional_size(gguf, key)?.unwrap_or(0) != 0 {
            return Err(invalid("mixture-of-experts models are not supported"));
        }
    }
    if meta(gguf, "attention.scale").is_some() && float(gguf, "attention.scale")? != 0.0 {
        return Err(invalid("a custom attention scale is not supported"));
    }
    if matches!(
        meta(gguf, "attention.causal"),
        Some(MetadataValue::Bool(false))
    ) {
        return Err(invalid("non-causal attention is not supported"));
    }
    Ok(())
}

/// The block number and the rest of a `blk.N.rest` tensor name.
fn block_tensor(name: &str) -> Option<(usize, &str)> {
    let (block, rest) = name.strip_prefix("blk.")?.split_once('.')?;
    Some((block.parse().ok()?, rest))
}

/// Whether a tensor belongs to the multi-token prediction blocks at the end of
/// the file, which are not run.
pub(super) fn is_mtp(gguf: &GgufFile, name: &str) -> bool {
    let sizes = (
        size(gguf, "block_count"),
        optional_size(gguf, "nextn_predict_layers"),
    );
    let (Ok(all), Ok(Some(mtp))) = sizes else {
        return false;
    };
    block_tensor(name).is_some_and(|(block, _)| (all.saturating_sub(mtp)..all).contains(&block))
}

/// GGUF dimensions (columns first) a text-layer tensor must have.
fn tensor_shape(config: &Qwen35Config, name: &str) -> Vec<usize> {
    let (dim, ffn) = (config.hidden_dim, config.intermediate_dim);
    let (inner, heads) = (config.inner_dim(), config.value_heads);
    let q_dim = config.num_heads * config.head_dim;
    let kv_dim = config.num_kv_heads * config.head_dim;
    match name {
        "ffn_gate.weight" | "ffn_up.weight" => vec![dim, ffn],
        "ffn_down.weight" => vec![ffn, dim],
        "attn_qkv.weight" => vec![dim, config.conv_dim()],
        "attn_gate.weight" => vec![dim, inner],
        "ssm_conv1d.weight" => vec![config.conv_kernel, config.conv_dim()],
        "ssm_a" | "ssm_dt.bias" => vec![heads],
        "ssm_alpha.weight" | "ssm_beta.weight" => vec![dim, heads],
        "ssm_norm.weight" => vec![config.state_dim],
        "ssm_out.weight" => vec![inner, dim],
        "attn_q.weight" => vec![dim, 2 * q_dim],
        "attn_k.weight" | "attn_v.weight" => vec![dim, kv_dim],
        "attn_output.weight" => vec![q_dim, dim],
        "attn_q_norm.weight" | "attn_k_norm.weight" => vec![config.head_dim],
        // attn_norm, post_attention_norm
        _ => vec![dim],
    }
}

fn check_tensor(
    tensors: &HashMap<&str, &TensorInfo>,
    name: &str,
    shape: &[usize],
) -> Result<(), GgufError> {
    let info = tensors
        .get(name)
        .ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
    let expected: Vec<u64> = shape.iter().map(|&n| n as u64).collect();
    if info.dimensions != expected {
        return Err(invalid(format!(
            "{name} has shape {:?}, expected {shape:?}",
            info.dimensions
        )));
    }
    // Decoding nothing still reports formats that have no decoder.
    dequantize_tensor(&[], info.dtype, 0).map(|_| ())
}

/// Refuse sizes no address space holds, so that readers can compute with them.
fn check_extent(gguf: &GgufFile, info: &TensorInfo) -> Result<(), GgufError> {
    let limit = isize::MAX as u64 / size_of::<f32>() as u64;
    info.dimensions
        .iter()
        .try_fold(1u64, |n, &d| n.checked_mul(d))
        .filter(|&n| n <= limit)
        .and_then(|_| gguf.tensor_data_offset.checked_add(info.offset))
        .and_then(|start| start.checked_add(info.byte_size()))
        .map(|_| ())
        .ok_or_else(|| invalid(format!("{} lies outside any file", info.name)))
}

/// The model as the rest of Flare sees it, after checking the whole header.
pub(super) fn config(gguf: &GgufFile) -> Result<ModelConfig, GgufError> {
    let config = read_config(gguf)?;
    Ok(ModelConfig {
        architecture: Architecture::Qwen35,
        vocab_size: config.vocab_size,
        hidden_dim: config.hidden_dim,
        intermediate_dim: config.intermediate_dim,
        num_layers: config.layers.len(),
        num_heads: config.num_heads,
        num_kv_heads: config.num_kv_heads,
        head_dim: config.head_dim,
        max_seq_len: config.max_seq_len,
        rope_theta: config.rope_theta,
        rms_norm_eps: config.rms_norm_eps,
        ..ModelConfig::default()
    })
}

/// Every matrix a CPU kernel can read, including those of MTP blocks: they are
/// not used, but some loaders read every tensor and f32 copies are larger.
pub(super) fn packed_tensors(gguf: &GgufFile) -> HashSet<String> {
    let packable = gguf.tensors.iter().filter(|t| can_pack_for_cpu(t));
    packable.map(|t| t.name.clone()).collect()
}

pub(super) fn state_bytes(gguf: &GgufFile, tokens: u64) -> Result<u64, GgufError> {
    Ok(read_config(gguf)?.state_bytes(tokens))
}

/// Read the model's dimensions and check the whole header: every tensor the
/// model needs is present with the right shape and a readable format, and
/// there is none it does not know.
///
/// # Errors
///
/// Returns an error for malformed or unsupported files.
fn read_config(gguf: &GgufFile) -> Result<Qwen35Config, GgufError> {
    match gguf.architecture() {
        Some(ARCHITECTURE) => {}
        Some(other) => return Err(GgufError::UnsupportedArchitecture(other.to_string())),
        None => return Err(GgufError::MissingMetadata("general.architecture".into())),
    }
    check_unsupported(gguf)?;

    let mut tensors: HashMap<&str, &TensorInfo> = HashMap::new();
    for info in &gguf.tensors {
        check_extent(gguf, info)?;
        if tensors.insert(&info.name, info).is_some() {
            return Err(invalid(format!("duplicate tensor {}", info.name)));
        }
    }
    let all_layers = size(gguf, "block_count")?;
    let mtp_layers = optional_size(gguf, "nextn_predict_layers")?.unwrap_or(0);
    let text_layers = all_layers
        .checked_sub(mtp_layers)
        .filter(|&n| n > 0 && n <= gguf.tensors.len())
        .ok_or_else(|| invalid("block_count does not match the file"))?;

    let head_dim = size(gguf, "attention.key_length")?;
    if size(gguf, "attention.value_length")? != head_dim {
        return Err(invalid("attention key and value lengths differ"));
    }
    let state_dim = size(gguf, "ssm.state_size")?;
    let value_heads = size(gguf, "ssm.time_step_rank")?;
    if state_dim.checked_mul(value_heads) != Some(size(gguf, "ssm.inner_size")?) {
        return Err(invalid(
            "ssm.inner_size is not ssm.state_size * ssm.time_step_rank",
        ));
    }
    let vocab_size = match tensors.get("token_embd.weight") {
        Some(info) => match info.dimensions[..] {
            [_, rows] => usize::try_from(rows).map_err(|_| invalid("vocabulary is too large"))?,
            _ => return Err(invalid("token_embd.weight is not a matrix")),
        },
        None => return Err(GgufError::TensorNotFound("token_embd.weight".into())),
    };
    if let Some(MetadataValue::Array(tokens)) = gguf.metadata.get("tokenizer.ggml.tokens") {
        if tokens.len() != vocab_size {
            return Err(invalid(format!(
                "{} vocabulary entries for {vocab_size} embeddings",
                tokens.len()
            )));
        }
    }
    let config = Qwen35Config {
        vocab_size,
        hidden_dim: size(gguf, "embedding_length")?,
        intermediate_dim: size(gguf, "feed_forward_length")?,
        layers: layer_kinds(gguf, text_layers, all_layers)?,
        num_heads: size(gguf, "attention.head_count")?,
        num_kv_heads: size(gguf, "attention.head_count_kv")?,
        head_dim,
        rope_dim: size(gguf, "rope.dimension_count")?,
        rope_theta: float(gguf, "rope.freq_base")?,
        rms_norm_eps: float(gguf, "attention.layer_norm_rms_epsilon")?,
        max_seq_len: size(gguf, "context_length")?,
        conv_kernel: size(gguf, "ssm.conv_kernel")?,
        state_dim,
        key_heads: size(gguf, "ssm.group_count")?,
        value_heads,
    };
    config.validate().map_err(|e| invalid(e.to_string()))?;
    check_rope_sections(gguf, config.rope_dim)?;

    let mut known: HashSet<String> = HashSet::new();
    let mut need = |name: String, shape: &[usize]| {
        check_tensor(&tensors, &name, shape)?;
        known.insert(name);
        Ok::<_, GgufError>(())
    };
    need("token_embd.weight".into(), &[config.hidden_dim, vocab_size])?;
    need("output_norm.weight".into(), &[config.hidden_dim])?;
    if tensors.contains_key("output.weight") {
        need("output.weight".into(), &[config.hidden_dim, vocab_size])?;
    }
    for (i, kind) in config.layers.iter().enumerate() {
        let own: &[&str] = match kind {
            LayerKind::Linear => &LINEAR_TENSORS,
            LayerKind::Full => &FULL_TENSORS,
        };
        for name in SHARED_TENSORS.iter().chain(own) {
            need(format!("blk.{i}.{name}"), &tensor_shape(&config, name))?;
        }
    }
    for info in &gguf.tensors {
        let mtp = block_tensor(&info.name)
            .is_some_and(|(block, _)| (text_layers..all_layers).contains(&block));
        if !mtp && !known.contains(&info.name) {
            return Err(invalid(format!("unexpected tensor {}", info.name)));
        }
    }
    Ok(config)
}

/// Build the model from its loaded tensors, which are taken out of the maps.
pub(super) fn assemble(
    gguf: &GgufFile,
    dense: &mut HashMap<String, Tensor>,
    packed: &mut HashMap<String, RawWeight>,
) -> Result<ModelWeights, GgufError> {
    let config = read_config(gguf)?;
    let mut tensors = Tensors { dense, packed };
    let mut layers = Vec::with_capacity(config.layers.len());
    for (i, kind) in config.layers.iter().enumerate() {
        let name = |rest: &str| format!("blk.{i}.{rest}");
        let mixer = match kind {
            LayerKind::Linear => Mixer::Linear(LinearAttention {
                qkv: tensors.matrix(&name("attn_qkv.weight"))?,
                gate: tensors.matrix(&name("attn_gate.weight"))?,
                conv: tensors.values(&name("ssm_conv1d.weight"))?,
                a: tensors.values(&name("ssm_a"))?,
                dt: tensors.values(&name("ssm_dt.bias"))?,
                alpha: tensors.matrix(&name("ssm_alpha.weight"))?,
                beta: tensors.matrix(&name("ssm_beta.weight"))?,
                norm: tensors.values(&name("ssm_norm.weight"))?,
                output: tensors.matrix(&name("ssm_out.weight"))?,
            }),
            LayerKind::Full => Mixer::Full(FullAttention {
                query_gate: tensors.matrix(&name("attn_q.weight"))?,
                key: tensors.matrix(&name("attn_k.weight"))?,
                value: tensors.matrix(&name("attn_v.weight"))?,
                query_norm: tensors.values(&name("attn_q_norm.weight"))?,
                key_norm: tensors.values(&name("attn_k_norm.weight"))?,
                output: tensors.matrix(&name("attn_output.weight"))?,
            }),
        };
        layers.push(Qwen35Layer {
            input_norm: tensors.values(&name("attn_norm.weight"))?,
            mixer,
            post_norm: tensors.values(&name("post_attention_norm.weight"))?,
            ffn_gate: tensors.matrix(&name("ffn_gate.weight"))?,
            ffn_up: tensors.matrix(&name("ffn_up.weight"))?,
            ffn_down: tensors.matrix(&name("ffn_down.weight"))?,
        });
    }
    let weights = Qwen35Weights {
        token_embedding: tensors.matrix("token_embd.weight")?,
        layers,
        output_norm: tensors.values("output_norm.weight")?,
        output: match gguf.find_tensor("output.weight") {
            Some(_) => Some(tensors.matrix("output.weight")?),
            None => None,
        },
    };
    let model = Qwen35Model::new(config, weights).map_err(|e| invalid(e.to_string()))?;
    Ok(ModelWeights::from_graph(Box::new(model)))
}

/// The loaded tensors of a file.
struct Tensors<'a> {
    dense: &'a mut HashMap<String, Tensor>,
    packed: &'a mut HashMap<String, RawWeight>,
}

impl Tensors<'_> {
    fn values(&mut self, name: &str) -> Result<Vec<f32>, GgufError> {
        let tensor = self.dense.remove(name);
        let tensor = tensor.ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        Ok(tensor.into_data())
    }

    /// The packed matrix if the loader kept it, else its f32 values.
    fn matrix(&mut self, name: &str) -> Result<Matrix, GgufError> {
        if let Some(weight) = self.packed.remove(name) {
            // Some loaders also keep the bytes of matrices without a kernel.
            if self.dense.get(name).is_none_or(|t| t.data().is_empty()) {
                return Ok(Matrix::Packed(weight));
            }
        }
        let tensor = self.dense.remove(name);
        let tensor = tensor.ok_or_else(|| GgufError::TensorNotFound(name.to_string()))?;
        let &[cols, rows] = tensor.shape() else {
            return Err(invalid(format!("{name} is not a matrix")));
        };
        Ok(Matrix::Dense {
            data: tensor.into_data(),
            rows,
            cols,
        })
    }
}
