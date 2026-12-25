//! Loading Liquid LFM3 (text only) from GGUF.
//!
//! The file is untrusted. Everything is checked before a tensor is read, and
//! whatever this module does not implement is an error: a key or tensor that
//! were silently ignored would give wrong text instead of a message.

use std::collections::{HashMap, HashSet};

use flare_core::arch::lfm3::{
    Lfm3Config, Lfm3Layer, Lfm3LayerKind, Lfm3Matrix, Lfm3Model, Lfm3Operator, Lfm3Weights,
};
use flare_core::config::{Architecture, ModelConfig};
use flare_core::model::{ModelWeights, RawWeight};
use flare_core::tensor::Tensor;

use crate::gguf::{self, GgufError, GgufFile, MetadataValue, TensorInfo};
use crate::quantize::QuantFormat;

/// `general.architecture` of these files.
pub(crate) const ARCHITECTURE: &str = "lfm3";
const OUTPUT: &str = "output.weight";
const CONV_KERNEL: &str = ".shortconv.conv.weight";
/// More layers than any plausible model; bounds work on a hostile header.
const MAX_LAYERS: usize = 1024;

fn invalid(what: impl std::fmt::Display) -> GgufError {
    GgufError::InvalidFormat(format!("LFM3: {what}"))
}

fn key(name: &str) -> String {
    format!("{ARCHITECTURE}.{name}")
}

fn integer(value: &MetadataValue) -> Option<usize> {
    match *value {
        MetadataValue::Uint8(v) => Some(v.into()),
        MetadataValue::Uint16(v) => Some(v.into()),
        MetadataValue::Uint32(v) => v.try_into().ok(),
        MetadataValue::Uint64(v) => v.try_into().ok(),
        MetadataValue::Int32(v) => v.try_into().ok(),
        MetadataValue::Int64(v) => v.try_into().ok(),
        _ => None,
    }
}

fn required<'a>(gguf: &'a GgufFile, name: &str) -> Result<&'a MetadataValue, GgufError> {
    let key = key(name);
    gguf.metadata
        .get(&key)
        .ok_or(GgufError::MissingMetadata(key))
}

fn size(gguf: &GgufFile, name: &str) -> Result<usize, GgufError> {
    integer(required(gguf, name)?).ok_or_else(|| invalid(format!("{name} is not a size")))
}

fn float(gguf: &GgufFile, name: &str) -> Result<f32, GgufError> {
    match required(gguf, name)? {
        MetadataValue::Float32(v) => Ok(*v),
        MetadataValue::Float64(v) => Ok(*v as f32),
        _ => Err(invalid(format!("{name} is not a number"))),
    }
}

/// A per-layer array with exactly one entry per layer.
fn per_layer<'a>(
    gguf: &'a GgufFile,
    name: &str,
    layers: usize,
) -> Result<&'a [MetadataValue], GgufError> {
    match required(gguf, name)? {
        MetadataValue::Array(values) if values.len() == layers => Ok(values),
        _ => Err(invalid(format!("{name} must list all {layers} layers"))),
    }
}

/// Keys that change the computation in ways this module does not implement.
fn reject_unsupported_keys(gguf: &GgufFile) -> Result<(), GgufError> {
    let present = |name: &str| gguf.metadata.get(&key(name));
    if present("attention.causal").is_some_and(|v| !matches!(v, MetadataValue::Bool(true))) {
        return Err(invalid("decision models (d1) are unsupported"));
    }
    if present("rope.scaling.type").is_some_and(|v| v.as_str() != Some("none")) {
        return Err(invalid("RoPE scaling is unsupported"));
    }
    if present("expert_count").is_some_and(|v| integer(v) != Some(0)) {
        return Err(invalid("mixture-of-experts is unsupported"));
    }
    if gguf
        .metadata
        .keys()
        .any(|k| k.starts_with("prism.hadamard."))
    {
        return Err(invalid("Hadamard-folded weights are unsupported"));
    }
    Ok(())
}

fn tensor<'a>(
    tensors: &HashMap<&str, &'a TensorInfo>,
    name: &str,
) -> Result<&'a TensorInfo, GgufError> {
    tensors
        .get(name)
        .copied()
        .ok_or_else(|| GgufError::TensorNotFound(name.into()))
}

/// Model shape and a check of every tensor in the header. `rope_freqs` is
/// weight data, so its factors are still empty here.
struct Header<'a> {
    config: Lfm3Config,
    sandwich: bool,
    tensors: HashMap<&'a str, &'a TensorInfo>,
}

fn read_header(gguf: &GgufFile) -> Result<Header<'_>, GgufError> {
    if gguf.architecture() != Some(ARCHITECTURE) {
        return Err(GgufError::UnsupportedArchitecture(
            gguf.architecture().unwrap_or("(none)").into(),
        ));
    }
    reject_unsupported_keys(gguf)?;

    let count = size(gguf, "block_count")?;
    if count == 0 || count > MAX_LAYERS {
        return Err(invalid(format!("{count} layers")));
    }
    let head_dim = size(gguf, "attention.key_length")?;
    if size(gguf, "attention.value_length")? != head_dim
        || size(gguf, "rope.dimension_count")? != head_dim
    {
        return Err(invalid("key, value and rotary dimensions must be equal"));
    }

    // Zero KV heads mark a convolution; attention layers share one count.
    let mut num_kv_heads = 0;
    let mut layers = Vec::with_capacity(count);
    let kv_heads = per_layer(gguf, "attention.head_count_kv", count)?;
    let sliding = per_layer(gguf, "attention.sliding_window_pattern", count)?;
    for (i, (kv, sliding)) in kv_heads.iter().zip(sliding).enumerate() {
        let kv = integer(kv).ok_or_else(|| invalid("head_count_kv is not a size"))?;
        let sliding = sliding
            .as_bool()
            .ok_or_else(|| invalid("sliding_window_pattern is not true or false"))?;
        layers.push(match (kv, sliding) {
            (0, false) => Lfm3LayerKind::ShortConv,
            (0, true) => return Err(invalid(format!("layer {i} is a sliding convolution"))),
            (_, true) => Lfm3LayerKind::SlidingAttention,
            (_, false) => Lfm3LayerKind::FullAttention,
        });
        if kv != 0 && num_kv_heads != 0 && kv != num_kv_heads {
            return Err(invalid("attention layers differ in their KV heads"));
        }
        num_kv_heads = num_kv_heads.max(kv);
    }
    // The reference refuses models without sliding layers, and nothing tests
    // one without full attention.
    for kind in [
        Lfm3LayerKind::FullAttention,
        Lfm3LayerKind::SlidingAttention,
    ] {
        if !layers.contains(&kind) {
            return Err(invalid(format!("no {kind:?} layer")));
        }
    }

    let mut tensors = HashMap::with_capacity(gguf.tensors.len());
    for info in &gguf.tensors {
        if tensors.insert(info.name.as_str(), info).is_some() {
            return Err(invalid(format!("duplicate tensor {}", info.name)));
        }
    }
    let hidden_dim = size(gguf, "embedding_length")?;
    let vocab_size = match tensor(&tensors, "token_embd.weight")?.dimensions[..] {
        [_, rows] => usize::try_from(rows).map_err(|_| invalid("the vocabulary is too large"))?,
        _ => return Err(invalid("token_embd.weight is not a matrix")),
    };
    let config = Lfm3Config {
        vocab_size,
        hidden_dim,
        intermediate_dim: size(gguf, "feed_forward_length")?,
        num_heads: size(gguf, "attention.head_count")?,
        num_kv_heads,
        head_dim,
        layers,
        norm_eps: float(gguf, "attention.layer_norm_rms_epsilon")?,
        rope_theta_full: float(gguf, "rope.freq_base")?,
        rope_theta_sliding: float(gguf, "rope.freq_base_swa")?,
        full_rope_factors: Vec::new(),
        sliding_window: size(gguf, "attention.sliding_window")?,
        conv_kernel: size(gguf, "shortconv.l_cache")?,
        max_seq_len: size(gguf, "context_length")?,
    };
    // Bounds every dimension before the shapes below multiply them.
    let placeholder = Lfm3Config {
        full_rope_factors: vec![1.0; head_dim.min(1 << 20) / 2],
        ..config.clone()
    };
    placeholder.validate().map_err(invalid)?;

    let sandwich = tensors.contains_key("blk.0.post_attention_norm.weight");
    check_tensors(&config, sandwich, &tensors)?;
    Ok(Header {
        config,
        sandwich,
        tensors,
    })
}

/// Name and GGUF dimensions of every tensor of the model, `output.weight`
/// excepted because it is optional.
fn expected_tensors(c: &Lfm3Config, sandwich: bool) -> Vec<(String, Vec<usize>)> {
    let (dim, ffn) = (c.hidden_dim, c.intermediate_dim);
    let (q_dim, kv_dim) = (c.num_heads * c.head_dim, c.num_kv_heads * c.head_dim);
    let mut all = vec![
        ("token_embd.weight".to_owned(), vec![dim, c.vocab_size]),
        ("output_norm.weight".to_owned(), vec![dim]),
        ("rope_freqs.weight".to_owned(), vec![c.head_dim / 2]),
    ];
    for (i, kind) in c.layers.iter().enumerate() {
        let mut add = |name: &str, dims: &[usize]| {
            all.push((format!("blk.{i}.{name}.weight"), dims.to_vec()));
        };
        add("attn_norm", &[dim]);
        add("ffn_norm", &[dim]);
        if sandwich {
            add("post_attention_norm", &[dim]);
            add("post_ffw_norm", &[dim]);
        }
        add("ffn_gate", &[dim, ffn]);
        add("ffn_up", &[dim, ffn]);
        add("ffn_down", &[ffn, dim]);
        if *kind == Lfm3LayerKind::ShortConv {
            add("shortconv.conv", &[c.conv_kernel, dim]);
            add("shortconv.in_proj", &[dim, 3 * dim]);
            add("shortconv.out_proj", &[dim, dim]);
        } else {
            add("attn_q", &[dim, q_dim]);
            add("attn_k", &[dim, kv_dim]);
            add("attn_v", &[dim, kv_dim]);
            add("attn_output", &[q_dim, dim]);
            add("attn_gate", &[dim, c.num_heads]);
            add("attn_q_norm", &[c.head_dim]);
            add("attn_k_norm", &[c.head_dim]);
        }
    }
    all
}

fn check_tensors(
    c: &Lfm3Config,
    sandwich: bool,
    tensors: &HashMap<&str, &TensorInfo>,
) -> Result<(), GgufError> {
    let mut expected = expected_tensors(c, sandwich);
    if tensors.contains_key(OUTPUT) {
        expected.push((OUTPUT.into(), vec![c.hidden_dim, c.vocab_size]));
    }
    for (name, dims) in &expected {
        let info = tensor(tensors, name)?;
        if !info
            .dimensions
            .iter()
            .eq(dims.iter().map(|&d| d as u64).collect::<Vec<_>>().iter())
        {
            return Err(invalid(format!(
                "{name} has shape {:?} instead of {dims:?}",
                info.dimensions
            )));
        }
        info.check_supported()?;
        let whole_blocks = dims[0] % info.dtype.block_size().max(1) == 0;
        if is_float(info.dtype) || (dims.len() == 2 && gguf::can_pack_for_cpu(info)) {
            continue;
        }
        return Err(invalid(format!(
            "{name} cannot be read as {:?}{}",
            info.dtype,
            if whole_blocks {
                ""
            } else {
                ": its rows are not whole blocks"
            }
        )));
    }
    if tensors.len() != expected.len() {
        let known: HashSet<&str> = expected.iter().map(|(name, _)| name.as_str()).collect();
        let mut extra: Vec<&str> = tensors
            .keys()
            .copied()
            .filter(|name| !known.contains(name))
            .collect();
        extra.sort_unstable();
        return Err(invalid(format!("unsupported tensor {}", extra[0])));
    }
    Ok(())
}

fn is_float(format: QuantFormat) -> bool {
    matches!(
        format,
        QuantFormat::F32 | QuantFormat::F16 | QuantFormat::BF16
    )
}

/// Validated configuration for the engine around the graph. `num_kv_heads`,
/// `rope_theta` and the norm epsilon describe the full-attention layers.
pub(crate) fn config(gguf: &GgufFile) -> Result<ModelConfig, GgufError> {
    let c = read_header(gguf)?.config;
    Ok(ModelConfig {
        architecture: Architecture::Lfm3,
        vocab_size: c.vocab_size,
        hidden_dim: c.hidden_dim,
        intermediate_dim: c.intermediate_dim,
        num_layers: c.layers.len(),
        num_heads: c.num_heads,
        num_kv_heads: c.num_kv_heads,
        head_dim: c.head_dim,
        max_seq_len: c.max_seq_len,
        rope_theta: c.rope_theta_full,
        rms_norm_eps: c.norm_eps,
        ..ModelConfig::default()
    })
}

/// Bytes of state after `tokens` tokens.
pub(crate) fn state_bytes(gguf: &GgufFile, tokens: u64) -> Result<u64, GgufError> {
    let tokens = usize::try_from(tokens).unwrap_or(usize::MAX);
    Ok(read_header(gguf)?.config.state_bytes(tokens))
}

/// Every quantized matrix, the embedding included, runs on its packed bytes.
pub(crate) fn packed_tensors(gguf: &GgufFile) -> Result<HashSet<String>, GgufError> {
    let Header {
        config, sandwich, ..
    } = read_header(gguf)?;
    Ok(expected_tensors(&config, sandwich)
        .into_iter()
        .map(|(name, _)| name)
        .chain([OUTPUT.to_owned()])
        .filter(|name| !name.ends_with(CONV_KERNEL))
        .filter(|name| gguf.find_tensor(name).is_some_and(gguf::can_pack_for_cpu))
        .collect())
}

/// Build the graph, taking its tensors out of `dense` and `packed`.
pub(crate) fn assemble(
    gguf: &GgufFile,
    dense: &mut HashMap<String, Tensor>,
    packed: &mut HashMap<String, RawWeight>,
) -> Result<ModelWeights, GgufError> {
    let Header {
        mut config,
        sandwich,
        tensors,
    } = read_header(gguf)?;
    let mut take = |name: &str| {
        let tensor = dense.remove(name);
        tensor.ok_or_else(|| GgufError::TensorNotFound(name.into()))
    };
    let mut vector = |name: &str| take(name).map(|t| t.data().to_vec());
    config.full_rope_factors = vector("rope_freqs.weight")?;
    let output_norm = vector("output_norm.weight")?;
    let mut norms = Vec::with_capacity(config.layers.len());
    for (i, kind) in config.layers.iter().enumerate() {
        let mut norm = |name: &str| vector(&format!("blk.{i}.{name}.weight"));
        let pre = (norm("attn_norm")?, norm("ffn_norm")?);
        let post = match sandwich {
            true => Some((norm("post_attention_norm")?, norm("post_ffw_norm")?)),
            false => None,
        };
        let inner = match kind {
            Lfm3LayerKind::ShortConv => (norm("shortconv.conv")?, Vec::new()),
            _ => (norm("attn_q_norm")?, norm("attn_k_norm")?),
        };
        norms.push((pre, post, inner));
    }
    let mut matrix = |name: &str| -> Result<Lfm3Matrix, GgufError> {
        let tensor = take(name)?;
        if let Some(raw) = packed.remove(name) {
            return Ok(Lfm3Matrix::Packed(raw));
        }
        let &[cols, rows] = tensor.shape() else {
            return Err(invalid(format!("{name} is not a matrix")));
        };
        let data = tensor.data().to_vec();
        Ok(Lfm3Matrix::Dense { data, rows, cols })
    };
    let mut layers = Vec::with_capacity(config.layers.len());
    for (i, (kind, ((operator_norm, ffn_norm), post_norms, inner))) in
        config.layers.iter().zip(norms).enumerate()
    {
        let mut part = |name: &str| matrix(&format!("blk.{i}.{name}.weight"));
        let operator = match kind {
            Lfm3LayerKind::ShortConv => Lfm3Operator::ShortConv {
                in_proj: part("shortconv.in_proj")?,
                out_proj: part("shortconv.out_proj")?,
                conv: inner.0,
            },
            _ => Lfm3Operator::Attention {
                q: part("attn_q")?,
                k: part("attn_k")?,
                v: part("attn_v")?,
                out: part("attn_output")?,
                gate: part("attn_gate")?,
                q_norm: inner.0,
                k_norm: inner.1,
            },
        };
        layers.push(Lfm3Layer {
            operator_norm,
            operator,
            ffn_norm,
            ffn_gate: part("ffn_gate")?,
            ffn_up: part("ffn_up")?,
            ffn_down: part("ffn_down")?,
            post_norms,
        });
    }
    let weights = Lfm3Weights {
        token_embedding: matrix("token_embd.weight")?,
        output: match tensors.contains_key(OUTPUT) {
            true => Some(matrix(OUTPUT)?),
            false => None,
        },
        layers,
        output_norm,
    };
    let model = Lfm3Model::new(config, weights).map_err(invalid)?;
    Ok(ModelWeights::from_graph(Box::new(model)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    const F32: &[u8] = include_bytes!("../../tests/fixtures/lfm3/f32.gguf");

    #[test]
    fn header_describes_the_layers() {
        use Lfm3LayerKind::{FullAttention as Full, ShortConv as Conv, SlidingAttention as Slide};
        let gguf = GgufFile::parse_header(&mut Cursor::new(F32)).unwrap();
        let c = read_header(&gguf).unwrap().config;
        assert_eq!(c.layers, [Conv, Conv, Full, Conv, Slide, Conv, Full, Slide]);
        assert_eq!((c.sliding_window, c.conv_kernel), (8, 7));
        assert_eq!((c.num_heads, c.num_kv_heads), (4, 2));
        assert_eq!((c.hidden_dim, c.head_dim), (32, 16));
        assert_eq!((c.rope_theta_full, c.rope_theta_sliding), (1e6, 1e4));
    }

    #[test]
    fn enormous_contexts_do_not_overflow_preflight() {
        use crate::inspect::{inspect_gguf_prefix, InspectOptions, InspectStatus};
        let mut gguf = GgufFile::parse_header(&mut Cursor::new(F32)).unwrap();
        let context = "lfm3.context_length".to_owned();
        let huge = MetadataValue::Uint64(usize::MAX as u64);
        gguf.metadata.insert(context, huge);
        assert_eq!(state_bytes(&gguf, u64::MAX).unwrap(), u64::MAX);
        let options = InspectOptions {
            context_length: Some(u64::MAX),
            ..Default::default()
        };
        let status = inspect_gguf_prefix(F32, None, &options).unwrap();
        assert!(matches!(status, InspectStatus::Complete { .. }));
    }

    #[test]
    fn state_stays_below_the_estimate() {
        let mut reader = Cursor::new(F32);
        let gguf = GgufFile::parse_header(&mut reader).unwrap();
        let config = read_header(&gguf).unwrap().config;
        let mut graph = super::super::load(&gguf, &mut reader)
            .unwrap()
            .unwrap()
            .graph
            .unwrap();
        for context in [100, 256, 700] {
            // Convolutions keep 6 rows of 32 values from the start.
            graph.allocate(context);
            assert_eq!(graph.state_bytes(), 4 * 6 * 32 * 4);
            let limit = Lfm3Config {
                max_seq_len: context,
                ..config.clone()
            };
            assert_eq!(limit.state_bytes(0), graph.state_bytes());
            let mut len = 0;
            for chunk in [1, 40, 59, 1, 200, 600, 1, 1] {
                graph.forward(&vec![5; chunk], len);
                len += chunk;
                let (now, bound) = (graph.state_bytes(), limit.state_bytes(len));
                assert!(now <= bound, "{len} of {context}: {now} > {bound}");
            }
            graph.reset();
            assert_eq!(graph.state_bytes(), limit.state_bytes(0));
        }
    }
}
