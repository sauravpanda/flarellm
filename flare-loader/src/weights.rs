use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek};

use flare_core::config::{Architecture, ModelConfig};
use flare_core::error::ModelError;
use flare_core::model::{
    quantize_matrix_q8_0, ByteSource, ExpertWeights, LayerWeights, Model, ModelWeights,
    MoeLayerWeights, RawLayerWeights, RawWeight, WeightBytes, WeightFormat,
};
use flare_core::tensor::Tensor;

use crate::gguf::{GgufError, GgufFile, TensorInfo};
use crate::quantize::QuantFormat;
use crate::safetensors::{SafeTensorInfo, SafeTensorsError, SafeTensorsFile};

/// Load ModelWeights from a parsed GGUF file.
///
/// Maps GGUF tensor names (e.g., "blk.0.attn_q.weight") to the
/// LayerWeights / ModelWeights structure expected by the model.
pub fn load_model_weights<R: Read + Seek>(
    gguf: &GgufFile,
    reader: &mut R,
) -> Result<ModelWeights, GgufError> {
    load_model_weights_with_progress(gguf, reader, |_, _| {})
}

/// Load ModelWeights with a layer-by-layer progress callback.
///
/// `on_layer(current, total)` is called after each layer is loaded.
/// Useful for updating a progress bar in the browser demo.
pub fn load_model_weights_with_progress<R, F>(
    gguf: &GgufFile,
    reader: &mut R,
    on_layer: F,
) -> Result<ModelWeights, GgufError>
where
    R: Read + Seek,
    F: Fn(usize, usize),
{
    if let Some(weights) = crate::arch::load(gguf, reader)? {
        return Ok(weights);
    }
    let mut tensors = gguf.load_all_tensors(reader)?;
    crate::rope_layout::normalize_maps(gguf, &mut tensors, &mut HashMap::new())?;
    let config = gguf.to_model_config()?;

    // Token embedding — try common name variants
    let token_embedding = find_tensor(
        &tensors,
        &["token_embd.weight", "model.embed_tokens.weight"],
    )?;

    // Output norm
    let output_norm = find_tensor(&tensors, &["output_norm.weight", "model.norm.weight"])?;

    // Output projection — may share weights with embedding
    let output_weight = find_tensor(&tensors, &["output.weight", "lm_head.weight"])
        .unwrap_or_else(|_| token_embedding.clone());

    // Load layer weights
    let total = config.num_layers;
    let mut layers = Vec::with_capacity(total);
    for i in 0..total {
        let layer = load_layer_weights(&tensors, i, &config)?;
        layers.push(layer);
        on_layer(i + 1, total);
    }

    Ok(ModelWeights {
        token_embedding,
        layers,
        output_norm,
        output_weight,
        rope_factors: rope_factors(&tensors, &config)?,
        graph: None,
    })
}

/// Give `model` a quantized logits projection when the GGUF is quantized.
///
/// Prefers the packed `output.weight` / `lm_head.weight` when it is Q8_0 or
/// Q4_K.  Otherwise — tied embeddings, or a head stored in a format the CPU
/// logits kernels cannot read (e.g. Q6_K) — the model's f32 output matrix is
/// quantized to Q8_0, provided the source head was itself quantized.  F32,
/// F16 and BF16 heads are left in f32 so unquantized models keep their
/// precision.
///
/// Works whether or not per-layer raw weights are attached (mixed-quant files
/// keep f32 layers but still benefit from a quantized head).
///
/// Returns whether a quantized output weight is attached afterwards.
pub fn attach_quantized_output_weight<R: Read + Seek>(
    gguf: &GgufFile,
    reader: &mut R,
    model: &mut Model,
) -> Result<bool, GgufError> {
    if model.has_own_graph() {
        return Ok(false); // the graph holds its own output layer
    }
    for name in ["output.weight", "lm_head.weight"] {
        if let Some(rw) = gguf.read_raw_weight(reader, name)? {
            if matches!(rw.format, WeightFormat::Q8_0 | WeightFormat::Q4K) {
                model.set_raw_output_weight(rw);
                return Ok(model.has_raw_output_weight());
            }
        }
    }
    if output_head_is_quantized(gguf) {
        return Ok(model.ensure_quantized_output_weight());
    }
    Ok(model.has_raw_output_weight())
}

/// Whether the GGUF's logits head (`output.weight`, or the tied token
/// embedding when there is none) is stored in a quantized format.
///
/// Gate for [`Model::ensure_quantized_output_weight`] in loaders that have no
/// reader at hand (chunked/streaming assembly).
pub fn output_head_is_quantized(gguf: &GgufFile) -> bool {
    [
        "output.weight",
        "lm_head.weight",
        "token_embd.weight",
        "model.embed_tokens.weight",
    ]
    .iter()
    .find_map(|name| gguf.tensors.iter().find(|t| t.name == *name))
    .is_some_and(|t| {
        !matches!(
            t.dtype,
            QuantFormat::F32 | QuantFormat::F16 | QuantFormat::BF16
        )
    })
}

/// Load ModelWeights AND per-layer raw quantized weights in a single pass
/// over the tensor data.
///
/// Use this when the caller wants both the f32 Tensor representation (for
/// code paths that aren't SIMD-accelerated) AND the raw quantized bytes (for
/// the int8 SIMD matvec kernels).  `load_model_weights` does one pass, and
/// before this existed callers that also wanted raw weights had to do a
/// second full pass via `load_raw_layer_weights` — roughly doubling load
/// time on a 100+MB model.
///
/// Returns `(weights, Some(raw_layers))` when every layer has the full set
/// of 7 raw tensors in a supported format.  If any layer is missing a raw
/// tensor (e.g. mixed-quant model with a Q6_K layer), raw_layers is `None`
/// and the caller should fall back to the f32 path.
pub fn load_model_weights_with_raw<R: Read + Seek>(
    gguf: &GgufFile,
    reader: &mut R,
) -> Result<(ModelWeights, Option<Vec<RawLayerWeights>>), GgufError> {
    load_model_weights_with_raw_opt(gguf, reader, false)
}

/// Like [`load_model_weights_with_raw`] but when `skip_f32_for_matmul` is true,
/// per-layer matmul weights (wq/wk/wv/wo/w_gate/w_up/w_down) skip the f32
/// dequantization step and keep only their raw quantized bytes.
///
/// On a 138 MB SmolLM2 Q8_0 model this drops peak WASM memory during parse
/// from ~680 MB to ~410 MB — the f32 copies of those 7 tensors per layer
/// (~270 MB across 30 layers) are never allocated.  The forward paths
/// already route through `raw_weights` whenever the backend reports
/// `supports_dequant_matmul`, so the f32 buffers are dead weight for every
/// consumer except non-SIMD CPU fallback on unsupported quant formats.
///
/// Quantized formats without a CPU kernel (Q5_0, Q5_K, ...) are converted to
/// Q8_0. If a layer matrix cannot be packed at all (F32, F16, BF16), every
/// matrix is loaded as f32 and `raw_layers` is `None`, so the returned weights
/// are always complete.
pub fn load_model_weights_with_raw_opt<R: Read + Seek>(
    gguf: &GgufFile,
    reader: &mut R,
    skip_f32_for_matmul: bool,
) -> Result<(ModelWeights, Option<Vec<RawLayerWeights>>), GgufError> {
    if let Some(weights) = crate::arch::load(gguf, reader)? {
        return Ok((weights, None));
    }
    let (tensors, raw_map) = if skip_f32_for_matmul {
        let skip = matmul_skip_set(gguf)?;
        if skip.is_empty() {
            return Ok((load_model_weights(gguf, reader)?, None));
        }
        gguf.load_all_tensors_with_raw_skipping_f32(reader, &skip)?
    } else {
        gguf.load_all_tensors_with_raw(reader)?
    };
    assemble_model_weights_from_maps(gguf, tensors, raw_map)
}

/// Weights whose packed tensors borrow from a shared byte source; see
/// [`load_model_weights_zero_copy`].
pub struct ZeroCopyWeights {
    /// f32 tensors for everything that is not packed (norms, biases, and the
    /// embedding when it has no packed CPU kernel). Packed tensors are empty placeholders
    /// with their real shapes.
    pub weights: ModelWeights,
    /// Per-layer projections, borrowed from the source; quantized formats
    /// without a packed kernel are converted to owned Q8_0. `None` if any
    /// projection cannot be packed (F32, F16, BF16); all are then f32 tensors.
    pub raw_layers: Option<Vec<RawLayerWeights>>,
    /// Packed token embedding, if the file stores it as Q8_0, Q4_0, Q4_1,
    /// Q4_K or Q6_K.
    pub token_embedding: Option<RawWeight>,
    /// Packed output projection (same formats). For tied models this shares the
    /// embedding's bytes.
    pub output: Option<RawWeight>,
}

const TOKEN_EMBEDDING: &str = "token_embd.weight";
const OUTPUT: &str = "output.weight";

/// Assemble model weights without copying packed tensors out of `source`,
/// the complete GGUF file (typically a memory map, see
/// [`crate::mmap::MappedFile`]).
///
/// Per-layer projections in any packed format, and a Q8_0 / Q4_0 / Q4_1 / Q4_K /
/// Q6_K token embedding and output projection, are returned as views into `source`; only small f32
/// tensors such as norms are decoded into owned memory. Attach the result with
/// `Model::set_raw_weights`, `Model::set_quantized_token_embedding` and
/// `Model::set_quantized_output_weight`. The views keep `source` alive.
///
/// Every tensor range is bounds-checked against `source`, so a truncated or
/// malformed file is an error rather than a panic. Gemma 4 loads only through
/// this function.
pub fn load_model_weights_zero_copy(
    gguf: &GgufFile,
    source: ByteSource,
) -> Result<ZeroCopyWeights, GgufError> {
    if let Some(weights) = crate::arch::load_mapped(gguf, &source)? {
        return Ok(ZeroCopyWeights {
            weights,
            raw_layers: None,
            token_embedding: None,
            output: None,
        });
    }
    let file_len = (*source).as_ref().len();
    let matmul = matmul_skip_set(gguf)?;
    let mut tensors = HashMap::with_capacity(gguf.tensors.len());
    let mut raw_map = HashMap::new();
    for info in &gguf.tensors {
        info.check_supported()?;
        let range = gguf
            .tensor_data_offset
            .checked_add(info.offset)
            .and_then(|start| Some((start, start.checked_add(info.byte_size())?)))
            .filter(|&(_, end)| end <= file_len as u64)
            .ok_or_else(|| {
                GgufError::InvalidFormat(format!("tensor {} lies outside the file", info.name))
            })?;
        let (start, end) = (range.0 as usize, range.1 as usize);
        let shape: Vec<usize> = info.dimensions.iter().map(|&d| d as usize).collect();
        let format = crate::gguf::quant_to_weight_format(info.dtype);
        let packed = match format {
            Some(
                WeightFormat::Q8_0
                | WeightFormat::Q4_0
                | WeightFormat::Q4_1
                | WeightFormat::Q4K
                | WeightFormat::Q6K,
            ) if [TOKEN_EMBEDDING, OUTPUT].contains(&info.name.as_str())
                || matmul.contains(&info.name) =>
            {
                format
            }
            _ => None,
        };
        if matmul.contains(&info.name) && packed.is_none() {
            // Quantized, but without a CPU kernel: an owned Q8_0 conversion.
            let bytes = (*source).as_ref()[start..end].to_vec();
            raw_map.insert(info.name.clone(), crate::gguf::pack_for_cpu(info, bytes)?);
            tensors.insert(info.name.clone(), crate::gguf::placeholder(&shape));
            continue;
        }
        if let Some(format) = packed {
            let rows = info.dimensions.last().copied().unwrap_or(1) as usize;
            let cols = info.dimensions.iter().rev().skip(1).product::<u64>().max(1) as usize;
            let data =
                WeightBytes::shared(source.clone(), start, end - start).ok_or_else(|| {
                    GgufError::InvalidFormat(format!("tensor {} lies outside the file", info.name))
                })?;
            raw_map.insert(
                info.name.clone(),
                RawWeight {
                    data,
                    format,
                    num_rows: rows,
                    blocks_per_row: cols.div_ceil(format.weights_per_block()),
                },
            );
            tensors.insert(info.name.clone(), crate::gguf::placeholder(&shape));
        } else {
            let bytes = &(*source).as_ref()[start..end];
            let data = crate::gguf::dequantize_tensor(bytes, info.dtype, info.numel() as usize)?;
            let tensor = Tensor::from_vec(data, &shape)
                .map_err(|e| GgufError::InvalidFormat(format!("tensor {}: {e}", info.name)))?;
            tensors.insert(info.name.clone(), tensor);
        }
    }
    assemble_packed_weights(gguf, tensors, raw_map)
}

/// Assemble a model whose vocabulary tables may be packed too, from tensors
/// loaded one at a time: `raw_map` holds the packed ones (see
/// [`packed_tensor_set`]), with placeholders of the same names in `tensors`.
pub fn assemble_packed_weights(
    gguf: &GgufFile,
    tensors: HashMap<String, Tensor>,
    mut raw_map: HashMap<String, RawWeight>,
) -> Result<ZeroCopyWeights, GgufError> {
    let (weights, raw_layers) = assemble_weights(gguf, tensors, &mut raw_map)?;
    let token_embedding = raw_map.remove(TOKEN_EMBEDDING);
    let output = match raw_map.remove(OUTPUT) {
        Some(output) => Some(output),
        None if gguf.find_tensor(OUTPUT).is_none() => token_embedding.as_ref().map(share_weight),
        None => None,
    };
    Ok(ZeroCopyWeights {
        weights,
        raw_layers,
        token_embedding,
        output,
    })
}

/// Fills a buffer with the bytes at an offset of the model file, or says why it
/// cannot. Called while the model runs.
pub type FileReader = Box<dyn Fn(u64, &mut [u8]) -> Result<(), String> + Send + Sync>;

/// The tensor that a loader working one tensor at a time must leave in the file,
/// because it is too large for memory: Gemma 4's per-layer table. Such a model
/// is built with [`assemble_file_backed_weights`] and keeps reading the file.
pub fn file_backed_tensor(gguf: &GgufFile) -> Option<&TensorInfo> {
    crate::arch::file_backed_tensor(gguf)
}

/// [`assemble_packed_weights`] for a model with a [`file_backed_tensor`]. The
/// maps hold every other tensor, and `read` returns parts of the file. If a read
/// fails, so does the forward pass that needed it
/// ([`flare_core::model::Model::take_error`]).
pub fn assemble_file_backed_weights(
    gguf: &GgufFile,
    mut tensors: HashMap<String, Tensor>,
    mut raw_map: HashMap<String, RawWeight>,
    read: FileReader,
) -> Result<ZeroCopyWeights, GgufError> {
    let weights = crate::arch::assemble_file_backed(gguf, &mut tensors, &mut raw_map, read)?
        .ok_or_else(|| GgufError::InvalidFormat("no tensor stays in the file".into()))?;
    Ok(ZeroCopyWeights {
        weights,
        raw_layers: None,
        token_embedding: None,
        output: None,
    })
}

/// A second handle to the same packed bytes.
fn share_weight(weight: &RawWeight) -> RawWeight {
    RawWeight {
        data: weight.data.clone(),
        format: weight.format,
        num_rows: weight.num_rows,
        blocks_per_row: weight.blocks_per_row,
    }
}

/// Names of the tensors a memory-constrained loader keeps packed: the layer
/// matrices ([`matmul_skip_set`]) and, where the CPU reads their format, the
/// token embedding and output projection.
///
/// A model with a [`file_backed_tensor`] must have a layout that
/// [`assemble_file_backed_weights`] accepts.
pub fn packed_tensor_set(gguf: &GgufFile) -> Result<HashSet<String>, GgufError> {
    crate::arch::check_streamed_layout(gguf)?;
    if let Some(packed) = crate::arch::packed_tensors(gguf)? {
        return Ok(packed);
    }
    let mut packed = matmul_skip_set(gguf)?;
    packed.extend(
        [TOKEN_EMBEDDING, OUTPUT]
            .into_iter()
            .filter(|name| {
                gguf.find_tensor(name)
                    .is_some_and(crate::gguf::can_keep_vocab_packed)
            })
            .map(str::to_string),
    );
    Ok(packed)
}

impl ZeroCopyWeights {
    /// Build the model with its packed parts attached.
    ///
    /// The output projection runs in Q8_0 or Q4_K, the formats with the fastest
    /// kernels; any other packed format is converted to Q8_0 a row at a time,
    /// never holding the whole matrix as f32.
    pub fn into_model(self, gguf: &GgufFile, config: ModelConfig) -> Result<Model, GgufError> {
        let invalid = |e: ModelError| GgufError::InvalidFormat(e.to_string());
        let mut model = Model::new(config, self.weights);
        if model.has_own_graph() {
            return Ok(model);
        }
        if let Some(embedding) = self.token_embedding {
            model
                .set_quantized_token_embedding(embedding)
                .map_err(invalid)?;
        }
        match self.output {
            Some(output) => {
                let head = match output.format {
                    WeightFormat::Q8_0 | WeightFormat::Q4K => output,
                    _ => head_as_q8_0(gguf, &output)?,
                };
                model.set_raw_output_weight(share_weight(&head));
                model.set_quantized_output_weight(head).map_err(invalid)?;
            }
            None if output_head_is_quantized(gguf) => {
                model.ensure_quantized_output_weight();
            }
            None => {}
        }
        if let Some(layers) = self.raw_layers {
            model.set_raw_weights(layers);
        }
        Ok(model)
    }
}

fn head_as_q8_0(gguf: &GgufFile, head: &RawWeight) -> Result<RawWeight, GgufError> {
    let info = gguf
        .find_tensor(OUTPUT)
        .or_else(|| gguf.find_tensor(TOKEN_EMBEDDING))
        .ok_or_else(|| GgufError::TensorNotFound(OUTPUT.into()))?;
    let cols = head.blocks_per_row * head.format.weights_per_block();
    let row_bytes = head.data.len() / head.num_rows.max(1);
    let mut data = Vec::with_capacity(head.num_rows * cols / 32 * 34);
    for row in head.data.chunks_exact(row_bytes.max(1)) {
        let values = crate::gguf::dequantize_tensor(row, info.dtype, cols)?;
        data.extend_from_slice(&quantize_matrix_q8_0(&values, 1, cols).data);
    }
    Ok(RawWeight {
        data: data.into(),
        format: WeightFormat::Q8_0,
        num_rows: head.num_rows,
        blocks_per_row: cols / 32,
    })
}

const MATMUL_TENSORS: [&str; 7] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
];

/// Name set of the 7 per-layer matmul tensors (wq/wk/wv/wo/w_gate/w_up/w_down)
/// for every layer in the model.  Passed to
/// [`GgufFile::load_all_tensors_with_raw_skipping_f32`] to skip the f32 dequant
/// pass for those weights when a raw-dispatchable backend will serve them.
///
/// Empty when any of them is missing or cannot be packed for the CPU kernels
/// (F32, F16, BF16): decoding uses packed weights for every layer or for none,
/// so then all of them need their f32 data.
pub fn matmul_skip_set(gguf: &GgufFile) -> Result<HashSet<String>, GgufError> {
    crate::arch::check_streamable(gguf)?;
    if let Some(packed) = crate::arch::packed_tensors(gguf)? {
        return Ok(packed);
    }
    let mut skip: HashSet<String> = HashSet::new();
    for i in 0..gguf.to_model_config()?.num_layers {
        for suffix in MATMUL_TENSORS {
            let name = format!("blk.{i}.{suffix}.weight");
            if !gguf
                .find_tensor(&name)
                .is_some_and(crate::gguf::can_pack_for_cpu)
            {
                return Ok(HashSet::new());
            }
            skip.insert(name);
        }
    }
    Ok(skip)
}

/// Assemble `ModelWeights` + per-layer raw weight bundles from pre-loaded
/// `tensors` and `raw_map` maps.  Exposed so streaming / chunked loaders can
/// reuse the layer-name lookup + raw-weight extraction logic after populating
/// the maps tensor-by-tensor.
pub fn assemble_model_weights_from_maps(
    gguf: &GgufFile,
    tensors: HashMap<String, flare_core::tensor::Tensor>,
    mut raw_map: HashMap<String, RawWeight>,
) -> Result<(ModelWeights, Option<Vec<RawLayerWeights>>), GgufError> {
    assemble_weights(gguf, tensors, &mut raw_map)
}

/// Shared assembly: takes the per-layer raw weights out of `raw_map` and
/// leaves any other raw entries (e.g. the embedding) for the caller.
fn assemble_weights(
    gguf: &GgufFile,
    mut tensors: HashMap<String, flare_core::tensor::Tensor>,
    raw_map: &mut HashMap<String, RawWeight>,
) -> Result<(ModelWeights, Option<Vec<RawLayerWeights>>), GgufError> {
    if let Some(weights) = crate::arch::assemble(gguf, &mut tensors, raw_map)? {
        return Ok((weights, None));
    }
    crate::rope_layout::normalize_maps(gguf, &mut tensors, raw_map)?;
    let config = gguf.to_model_config()?;

    let token_embedding = find_tensor(
        &tensors,
        &["token_embd.weight", "model.embed_tokens.weight"],
    )?;
    let output_norm = find_tensor(&tensors, &["output_norm.weight", "model.norm.weight"])?;
    let output_weight = find_tensor(&tensors, &["output.weight", "lm_head.weight"])
        .unwrap_or_else(|_| token_embedding.clone());

    let total = config.num_layers;
    let mut layers = Vec::with_capacity(total);
    let mut raw_layers: Option<Vec<RawLayerWeights>> = Some(Vec::with_capacity(total));

    for i in 0..total {
        let layer = load_layer_weights(&tensors, i, &config)?;
        layers.push(layer);

        if let Some(ref mut rl) = raw_layers {
            // Take ownership from raw_map to avoid cloning the Vec<u8> data;
            // each RawWeight is ~10-30 MB.
            match assemble_raw_layer(raw_map, i) {
                Some(raw_layer) => rl.push(raw_layer),
                None => raw_layers = None,
            }
        }
    }

    let weights = ModelWeights {
        token_embedding,
        layers,
        output_norm,
        output_weight,
        rope_factors: rope_factors(&tensors, &config)?,
        graph: None,
    };
    Ok((weights, raw_layers))
}

/// Llama 3.1/3.2 context scaling: llama.cpp's converter stores the divisor of
/// every rotary frequency in `rope_freqs.weight`, with no metadata key.
fn rope_factors(
    tensors: &HashMap<String, Tensor>,
    config: &ModelConfig,
) -> Result<Option<Vec<f32>>, GgufError> {
    if config.architecture != Architecture::Llama {
        return Ok(None);
    }
    let Some(tensor) = tensors.get("rope_freqs.weight") else {
        return Ok(None);
    };
    let factors = tensor.data();
    if factors.len() != config.head_dim / 2 || !factors.iter().all(|f| f.is_finite() && *f > 0.0) {
        return Err(GgufError::InvalidFormat(format!(
            "rope_freqs.weight must hold {} positive factors, found {}",
            config.head_dim / 2,
            factors.len()
        )));
    }
    Ok(Some(factors.to_vec()))
}

/// Take ownership of the 7 per-layer raw weight tensors from the raw-weight
/// map.  Returns `None` and leaves the map partially drained if any are
/// missing (callers discard the drained entries).
fn assemble_raw_layer(
    raw_map: &mut HashMap<String, RawWeight>,
    i: usize,
) -> Option<RawLayerWeights> {
    Some(RawLayerWeights {
        wq: raw_map.remove(&format!("blk.{i}.attn_q.weight"))?,
        wk: raw_map.remove(&format!("blk.{i}.attn_k.weight"))?,
        wv: raw_map.remove(&format!("blk.{i}.attn_v.weight"))?,
        wo: raw_map.remove(&format!("blk.{i}.attn_output.weight"))?,
        w_gate: raw_map.remove(&format!("blk.{i}.ffn_gate.weight"))?,
        w_up: raw_map.remove(&format!("blk.{i}.ffn_up.weight"))?,
        w_down: raw_map.remove(&format!("blk.{i}.ffn_down.weight"))?,
    })
}

fn load_layer_weights(
    tensors: &HashMap<String, Tensor>,
    layer_idx: usize,
    config: &ModelConfig,
) -> Result<LayerWeights, GgufError> {
    let i = layer_idx;

    let attn_norm = find_tensor(
        tensors,
        &[
            &format!("blk.{i}.attn_norm.weight"),
            &format!("model.layers.{i}.input_layernorm.weight"),
        ],
    )?;

    let wq = find_tensor(
        tensors,
        &[
            &format!("blk.{i}.attn_q.weight"),
            &format!("model.layers.{i}.self_attn.q_proj.weight"),
        ],
    )?;

    let wk = find_tensor(
        tensors,
        &[
            &format!("blk.{i}.attn_k.weight"),
            &format!("model.layers.{i}.self_attn.k_proj.weight"),
        ],
    )?;

    let wv = find_tensor(
        tensors,
        &[
            &format!("blk.{i}.attn_v.weight"),
            &format!("model.layers.{i}.self_attn.v_proj.weight"),
        ],
    )?;

    let wo = find_tensor(
        tensors,
        &[
            &format!("blk.{i}.attn_output.weight"),
            &format!("model.layers.{i}.self_attn.o_proj.weight"),
        ],
    )?;

    let ffn_norm = find_tensor(
        tensors,
        &[
            &format!("blk.{i}.ffn_norm.weight"),
            &format!("model.layers.{i}.post_attention_layernorm.weight"),
        ],
    )?;

    let w_gate = find_tensor(
        tensors,
        &[
            &format!("blk.{i}.ffn_gate.weight"),
            &format!("model.layers.{i}.mlp.gate_proj.weight"),
        ],
    )?;

    let w_up = find_tensor(
        tensors,
        &[
            &format!("blk.{i}.ffn_up.weight"),
            &format!("model.layers.{i}.mlp.up_proj.weight"),
        ],
    )?;

    let w_down = find_tensor(
        tensors,
        &[
            &format!("blk.{i}.ffn_down.weight"),
            &format!("model.layers.{i}.mlp.down_proj.weight"),
        ],
    )?;

    let (attn_q_norm, attn_k_norm) = if config.architecture == Architecture::Qwen3 {
        let q = find_tensor(
            tensors,
            &[
                &format!("blk.{i}.attn_q_norm.weight"),
                &format!("model.layers.{i}.self_attn.q_norm.weight"),
            ],
        )?;
        let k = find_tensor(
            tensors,
            &[
                &format!("blk.{i}.attn_k_norm.weight"),
                &format!("model.layers.{i}.self_attn.k_norm.weight"),
            ],
        )?;
        if q.shape() != [config.head_dim] || k.shape() != [config.head_dim] {
            return Err(GgufError::InvalidFormat(
                "Qwen3 Q/K normalization must have head_dim weights".into(),
            ));
        }
        (Some(q), Some(k))
    } else {
        (None, None)
    };

    // Optional attention biases (Qwen2 has these, Llama does not)
    let attn_q_bias = find_tensor(
        tensors,
        &[
            &format!("blk.{i}.attn_q.bias"),
            &format!("model.layers.{i}.self_attn.q_proj.bias"),
        ],
    )
    .ok();
    let attn_k_bias = find_tensor(
        tensors,
        &[
            &format!("blk.{i}.attn_k.bias"),
            &format!("model.layers.{i}.self_attn.k_proj.bias"),
        ],
    )
    .ok();
    let attn_v_bias = find_tensor(
        tensors,
        &[
            &format!("blk.{i}.attn_v.bias"),
            &format!("model.layers.{i}.self_attn.v_proj.bias"),
        ],
    )
    .ok();

    // Post-norms for Gemma 2 (absent in other architectures)
    let post_attn_norm = find_tensor(
        tensors,
        &[
            &format!("blk.{i}.post_attn_norm.weight"),
            &format!("model.layers.{i}.post_attention_layernorm.weight"),
        ],
    )
    .ok();
    let post_ffn_norm = find_tensor(
        tensors,
        &[
            &format!("blk.{i}.post_ffw_norm.weight"),
            &format!("model.layers.{i}.post_feedforward_layernorm.weight"),
        ],
    )
    .ok();

    // Load MoE expert weights if this is an MoE model.
    // Expert weight names follow the GGUF convention:
    //   blk.{layer}.ffn_gate.{expert}.weight  (gate_proj per expert)
    //   blk.{layer}.ffn_up.{expert}.weight    (up_proj per expert)
    //   blk.{layer}.ffn_down.{expert}.weight  (down_proj per expert)
    //   blk.{layer}.ffn_gate_inp.weight       (router / gating network)
    let moe = if config.moe && config.num_experts > 0 {
        let router = find_tensor(
            tensors,
            &[
                &format!("blk.{i}.ffn_gate_inp.weight"),
                &format!("model.layers.{i}.block_sparse_moe.gate.weight"),
            ],
        );
        match router {
            Ok(gate) => {
                let mut experts = Vec::with_capacity(config.num_experts);
                for e in 0..config.num_experts {
                    let expert_gate = find_tensor(
                        tensors,
                        &[
                            &format!("blk.{i}.ffn_gate.{e}.weight"),
                            &format!("model.layers.{i}.block_sparse_moe.experts.{e}.w1.weight"),
                        ],
                    )?;
                    let expert_up = find_tensor(
                        tensors,
                        &[
                            &format!("blk.{i}.ffn_up.{e}.weight"),
                            &format!("model.layers.{i}.block_sparse_moe.experts.{e}.w3.weight"),
                        ],
                    )?;
                    let expert_down = find_tensor(
                        tensors,
                        &[
                            &format!("blk.{i}.ffn_down.{e}.weight"),
                            &format!("model.layers.{i}.block_sparse_moe.experts.{e}.w2.weight"),
                        ],
                    )?;
                    experts.push(ExpertWeights {
                        w_gate: expert_gate,
                        w_up: expert_up,
                        w_down: expert_down,
                        loaded: true,
                    });
                }
                Some(MoeLayerWeights { gate, experts })
            }
            Err(_) => None, // No router found; fall back to dense FFN
        }
    } else {
        None
    };

    Ok(LayerWeights {
        attn_norm,
        wq,
        wk,
        wv,
        wo,
        ffn_norm,
        w_gate,
        w_up,
        w_down,
        attn_q_norm,
        attn_k_norm,
        attn_q_bias,
        attn_k_bias,
        attn_v_bias,
        post_attn_norm,
        post_ffn_norm,
        moe,
    })
}

/// Try multiple name variants and return the first matching tensor.
fn find_tensor(tensors: &HashMap<String, Tensor>, names: &[&str]) -> Result<Tensor, GgufError> {
    for name in names {
        if let Some(t) = tensors.get(*name) {
            return Ok(t.clone());
        }
    }
    Err(GgufError::TensorNotFound(
        names
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
            .join(" | "),
    ))
}

// ---------------------------------------------------------------------------
// SafeTensors loading
// ---------------------------------------------------------------------------

/// Infer a `ModelConfig` from the tensor shapes in a SafeTensors file.
///
/// Values that cannot be derived from weights alone (`rope_theta`,
/// `rms_norm_eps`, `max_seq_len`) use standard defaults. For production use,
/// parse the accompanying `config.json` and override these fields.
pub fn infer_model_config_from_safetensors(
    tensors: &HashMap<String, SafeTensorInfo>,
) -> Result<ModelConfig, SafeTensorsError> {
    // Embedding → [vocab_size, hidden_dim]
    let emb = tensors
        .get("model.embed_tokens.weight")
        .ok_or_else(|| SafeTensorsError::TensorNotFound("model.embed_tokens.weight".into()))?;
    let vocab_size = emb.shape[0];
    let hidden_dim = emb.shape[1];

    // Count transformer layers by probing for input_layernorm weights
    let num_layers = (0usize..)
        .take_while(|&i| tensors.contains_key(&format!("model.layers.{i}.input_layernorm.weight")))
        .count();
    if num_layers == 0 {
        return Err(SafeTensorsError::TensorNotFound(
            "model.layers.0.input_layernorm.weight".into(),
        ));
    }

    if tensors
        .keys()
        .any(|name| name.ends_with("self_attn.q_norm.weight"))
    {
        return Err(SafeTensorsError::UnsupportedConfig(
            "Qwen3 SafeTensors config inference is unsupported; use the documented Q8_0 GGUF"
                .into(),
        ));
    }

    // WQ shape → [num_heads * head_dim, hidden_dim]
    let wq = tensors
        .get("model.layers.0.self_attn.q_proj.weight")
        .ok_or_else(|| {
            SafeTensorsError::TensorNotFound("model.layers.0.self_attn.q_proj.weight".into())
        })?;
    let q_proj_out = wq.shape[0];

    // WK shape → [num_kv_heads * head_dim, hidden_dim]
    let wk = tensors
        .get("model.layers.0.self_attn.k_proj.weight")
        .ok_or_else(|| {
            SafeTensorsError::TensorNotFound("model.layers.0.self_attn.k_proj.weight".into())
        })?;
    let k_proj_out = wk.shape[0];

    // Infer head_dim: try common values in order of prevalence
    let head_dim = [128usize, 64, 96, 48, 32]
        .iter()
        .copied()
        .find(|&hd| q_proj_out % hd == 0 && k_proj_out % hd == 0)
        .unwrap_or(64); // fallback — may be wrong for unusual architectures
    let num_heads = q_proj_out / head_dim;
    let num_kv_heads = k_proj_out / head_dim;

    // Intermediate dim from gate proj shape → [intermediate_dim, hidden_dim]
    let w_gate = tensors
        .get("model.layers.0.mlp.gate_proj.weight")
        .ok_or_else(|| {
            SafeTensorsError::TensorNotFound("model.layers.0.mlp.gate_proj.weight".into())
        })?;
    let intermediate_dim = w_gate.shape[0];

    Ok(ModelConfig {
        architecture: Architecture::Llama,
        vocab_size,
        hidden_dim,
        intermediate_dim,
        num_layers,
        num_heads,
        num_kv_heads,
        head_dim,
        max_seq_len: 2048,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
        attn_logit_softcap: 0.0,
        final_logit_softcap: 0.0,
        kv_cache_bits: 32,
        moe: false,
        num_experts: 0,
        num_experts_per_token: 0,
        attention_scale: None,
    })
}

/// Like `find_tensor` but returns `SafeTensorsError`.
fn find_st_tensor(
    tensors: &HashMap<String, Tensor>,
    names: &[&str],
) -> Result<Tensor, SafeTensorsError> {
    for name in names {
        if let Some(t) = tensors.get(*name) {
            return Ok(t.clone());
        }
    }
    Err(SafeTensorsError::TensorNotFound(
        names
            .iter()
            .map(|s| s.to_string())
            .collect::<Vec<_>>()
            .join(" | "),
    ))
}

fn load_st_layer_weights(
    tensors: &HashMap<String, Tensor>,
    layer_idx: usize,
) -> Result<LayerWeights, SafeTensorsError> {
    let i = layer_idx;

    let attn_norm = find_st_tensor(
        tensors,
        &[&format!("model.layers.{i}.input_layernorm.weight")],
    )?;
    let wq = find_st_tensor(
        tensors,
        &[&format!("model.layers.{i}.self_attn.q_proj.weight")],
    )?;
    let wk = find_st_tensor(
        tensors,
        &[&format!("model.layers.{i}.self_attn.k_proj.weight")],
    )?;
    let wv = find_st_tensor(
        tensors,
        &[&format!("model.layers.{i}.self_attn.v_proj.weight")],
    )?;
    let wo = find_st_tensor(
        tensors,
        &[&format!("model.layers.{i}.self_attn.o_proj.weight")],
    )?;
    let ffn_norm = find_st_tensor(
        tensors,
        &[&format!("model.layers.{i}.post_attention_layernorm.weight")],
    )?;
    let w_gate = find_st_tensor(
        tensors,
        &[&format!("model.layers.{i}.mlp.gate_proj.weight")],
    )?;
    let w_up = find_st_tensor(tensors, &[&format!("model.layers.{i}.mlp.up_proj.weight")])?;
    let w_down = find_st_tensor(
        tensors,
        &[&format!("model.layers.{i}.mlp.down_proj.weight")],
    )?;

    let attn_q_bias = find_st_tensor(
        tensors,
        &[&format!("model.layers.{i}.self_attn.q_proj.bias")],
    )
    .ok();
    let attn_k_bias = find_st_tensor(
        tensors,
        &[&format!("model.layers.{i}.self_attn.k_proj.bias")],
    )
    .ok();
    let attn_v_bias = find_st_tensor(
        tensors,
        &[&format!("model.layers.{i}.self_attn.v_proj.bias")],
    )
    .ok();
    let post_attn_norm = find_st_tensor(
        tensors,
        &[&format!("model.layers.{i}.post_attention_layernorm.weight")],
    )
    .ok();
    let post_ffn_norm = find_st_tensor(
        tensors,
        &[&format!(
            "model.layers.{i}.post_feedforward_layernorm.weight"
        )],
    )
    .ok();

    // SafeTensors path does not load MoE experts yet (would require config.json parsing).
    Ok(LayerWeights {
        attn_norm,
        wq,
        wk,
        wv,
        wo,
        ffn_norm,
        w_gate,
        w_up,
        w_down,
        attn_q_norm: None,
        attn_k_norm: None,
        attn_q_bias,
        attn_k_bias,
        attn_v_bias,
        post_attn_norm,
        post_ffn_norm,
        moe: None,
    })
}

/// Load `ModelWeights` and infer `ModelConfig` from a SafeTensors file.
///
/// Reads all tensors from `reader` in one pass, then maps them to the
/// `LayerWeights` / `ModelWeights` structure using HuggingFace-style names
/// (`model.layers.{i}.self_attn.q_proj.weight` etc.).
///
/// # Config inference
/// `ModelConfig` fields that can be derived from tensor shapes are inferred
/// automatically. Fields that require a separate `config.json`
/// (`rope_theta`, `rms_norm_eps`, `max_seq_len`) are set to safe defaults.
pub fn load_model_weights_from_safetensors<R: Read + Seek>(
    sf: &SafeTensorsFile,
    reader: &mut R,
) -> Result<(ModelWeights, ModelConfig), SafeTensorsError> {
    // Load all tensors into memory up front
    let mut tensors: HashMap<String, Tensor> = HashMap::with_capacity(sf.tensors.len());
    for name in sf.tensor_names() {
        let tensor = sf.read_tensor(reader, name)?;
        tensors.insert(name.to_string(), tensor);
    }

    let config = infer_model_config_from_safetensors(&sf.tensors)?;

    let token_embedding = find_st_tensor(&tensors, &["model.embed_tokens.weight"])?;
    let output_norm = find_st_tensor(&tensors, &["model.norm.weight"])?;
    let output_weight =
        find_st_tensor(&tensors, &["lm_head.weight"]).unwrap_or_else(|_| token_embedding.clone());

    let mut layers = Vec::with_capacity(config.num_layers);
    for i in 0..config.num_layers {
        layers.push(load_st_layer_weights(&tensors, i)?);
    }

    Ok((
        ModelWeights {
            token_embedding,
            layers,
            output_norm,
            output_weight,
            rope_factors: None,
            graph: None,
        },
        config,
    ))
}

/// Load one raw layer in Flare's split-half rotary order for later attachment.
/// Low-level `GgufFile` tensor readers retain GGUF file order; do not attach
/// their Llama Q/K bytes directly to a model or normalize assembled weights twice.
pub fn load_raw_layer_weights<R: Read + Seek>(
    gguf: &GgufFile,
    reader: &mut R,
    layer: usize,
) -> Result<Option<RawLayerWeights>, GgufError> {
    let mut raw = gguf.load_raw_layer_weights(reader, layer)?;
    if let Some(ref mut weights) = raw {
        crate::rope_layout::normalize_raw_layer(gguf, layer, weights)?;
    }
    Ok(raw)
}

/// Like [`load_raw_layer_weights`], but in formats the CPU kernels run:
/// quantized formats without a kernel are converted to Q8_0. Use it when the
/// model was loaded without f32 copies of its layer matrices.
///
/// Returns `None` when a matrix is missing or cannot be packed (see
/// [`matmul_skip_set`]).
pub fn load_packed_layer_weights<R: Read + Seek>(
    gguf: &GgufFile,
    reader: &mut R,
    layer: usize,
) -> Result<Option<RawLayerWeights>, GgufError> {
    let mut packed = HashMap::new();
    for suffix in MATMUL_TENSORS {
        let name = format!("blk.{layer}.{suffix}.weight");
        let Some(info) = gguf
            .find_tensor(&name)
            .filter(|t| crate::gguf::can_pack_for_cpu(t))
        else {
            return Ok(None);
        };
        if let (_, Some(raw)) = gguf.read_tensor_data_with_raw_opt(reader, info, true, true)? {
            packed.insert(name, raw);
        }
    }
    let mut weights = assemble_raw_layer(&mut packed, layer);
    if let Some(weights) = &mut weights {
        crate::rope_layout::normalize_raw_layer(gguf, layer, weights)?;
    }
    Ok(weights)
}

#[cfg(test)]
mod tests {
    use super::*;
    use flare_core::tensor::Tensor;

    fn small_tensor(size: usize) -> Tensor {
        Tensor::from_vec(vec![0.1; size], &[size]).unwrap()
    }

    fn build_gguf_tensors(layer_count: usize) -> HashMap<String, Tensor> {
        let dim = 4;
        let inter = 8;
        let vocab = 8;
        let nh = 2;
        let nkvh = 1;
        let hd = 2;

        let mut m = HashMap::new();
        m.insert("token_embd.weight".into(), small_tensor(vocab * dim));
        m.insert("output_norm.weight".into(), small_tensor(dim));
        m.insert("output.weight".into(), small_tensor(vocab * dim));

        for i in 0..layer_count {
            m.insert(format!("blk.{i}.attn_norm.weight"), small_tensor(dim));
            m.insert(
                format!("blk.{i}.attn_q.weight"),
                small_tensor(nh * hd * dim),
            );
            m.insert(
                format!("blk.{i}.attn_k.weight"),
                small_tensor(nkvh * hd * dim),
            );
            m.insert(
                format!("blk.{i}.attn_v.weight"),
                small_tensor(nkvh * hd * dim),
            );
            m.insert(
                format!("blk.{i}.attn_output.weight"),
                small_tensor(dim * nh * hd),
            );
            m.insert(format!("blk.{i}.ffn_norm.weight"), small_tensor(dim));
            m.insert(
                format!("blk.{i}.ffn_gate.weight"),
                small_tensor(inter * dim),
            );
            m.insert(format!("blk.{i}.ffn_up.weight"), small_tensor(inter * dim));
            m.insert(
                format!("blk.{i}.ffn_down.weight"),
                small_tensor(dim * inter),
            );
        }
        m
    }

    #[test]
    fn test_load_layer_gguf_names() {
        let tensors = build_gguf_tensors(1);
        let layer = load_layer_weights(&tensors, 0, &ModelConfig::default()).unwrap();
        assert_eq!(layer.attn_norm.numel(), 4);
        assert_eq!(layer.wq.numel(), 16); // 2 * 2 * 4
        assert_eq!(layer.wk.numel(), 8); // 1 * 2 * 4
        assert_eq!(layer.w_gate.numel(), 32); // 8 * 4
    }

    #[test]
    fn test_load_layer_hf_names() {
        let dim = 4;
        let inter = 8;
        let mut m = HashMap::new();
        m.insert(
            "model.layers.0.input_layernorm.weight".into(),
            small_tensor(dim),
        );
        m.insert(
            "model.layers.0.self_attn.q_proj.weight".into(),
            small_tensor(16),
        );
        m.insert(
            "model.layers.0.self_attn.k_proj.weight".into(),
            small_tensor(8),
        );
        m.insert(
            "model.layers.0.self_attn.v_proj.weight".into(),
            small_tensor(8),
        );
        m.insert(
            "model.layers.0.self_attn.o_proj.weight".into(),
            small_tensor(16),
        );
        m.insert(
            "model.layers.0.post_attention_layernorm.weight".into(),
            small_tensor(dim),
        );
        m.insert(
            "model.layers.0.mlp.gate_proj.weight".into(),
            small_tensor(inter * dim),
        );
        m.insert(
            "model.layers.0.mlp.up_proj.weight".into(),
            small_tensor(inter * dim),
        );
        m.insert(
            "model.layers.0.mlp.down_proj.weight".into(),
            small_tensor(dim * inter),
        );

        let layer = load_layer_weights(&m, 0, &ModelConfig::default()).unwrap();
        assert_eq!(layer.wq.numel(), 16);
        assert_eq!(layer.w_down.numel(), 32);
    }

    #[test]
    fn test_find_tensor_fallback() {
        let mut m = HashMap::new();
        m.insert("second_name".into(), small_tensor(4));
        // First name missing, should fall back to second
        let t = find_tensor(&m, &["first_name", "second_name"]).unwrap();
        assert_eq!(t.numel(), 4);
    }

    #[test]
    fn test_find_tensor_missing() {
        let m: HashMap<String, Tensor> = HashMap::new();
        let result = find_tensor(&m, &["a", "b", "c"]);
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("a | b | c"));
    }

    #[test]
    fn test_load_multiple_layers() {
        let tensors = build_gguf_tensors(3);
        for i in 0..3 {
            let layer = load_layer_weights(&tensors, i, &ModelConfig::default()).unwrap();
            assert_eq!(layer.attn_norm.numel(), 4);
        }
    }

    #[test]
    fn test_missing_layer_tensor_errors() {
        let tensors = build_gguf_tensors(1);
        // Layer 5 doesn't exist
        let result = load_layer_weights(&tensors, 5, &ModelConfig::default());
        assert!(result.is_err());
    }

    // ---- SafeTensors config inference ----

    fn make_st_info(shape: Vec<usize>) -> SafeTensorInfo {
        let numel: usize = shape.iter().product::<usize>().max(1);
        SafeTensorInfo {
            name: String::new(),
            dtype: crate::safetensors::Dtype::F32,
            shape,
            start: 0,
            end: numel * 4,
        }
    }

    fn build_st_tensors(
        vocab: usize,
        hidden: usize,
        inter: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        num_layers: usize,
    ) -> HashMap<String, SafeTensorInfo> {
        let mut m = HashMap::new();
        m.insert(
            "model.embed_tokens.weight".into(),
            make_st_info(vec![vocab, hidden]),
        );
        m.insert("model.norm.weight".into(), make_st_info(vec![hidden]));
        m.insert("lm_head.weight".into(), make_st_info(vec![vocab, hidden]));
        for i in 0..num_layers {
            m.insert(
                format!("model.layers.{i}.input_layernorm.weight"),
                make_st_info(vec![hidden]),
            );
            m.insert(
                format!("model.layers.{i}.self_attn.q_proj.weight"),
                make_st_info(vec![num_heads * head_dim, hidden]),
            );
            m.insert(
                format!("model.layers.{i}.self_attn.k_proj.weight"),
                make_st_info(vec![num_kv_heads * head_dim, hidden]),
            );
            m.insert(
                format!("model.layers.{i}.self_attn.v_proj.weight"),
                make_st_info(vec![num_kv_heads * head_dim, hidden]),
            );
            m.insert(
                format!("model.layers.{i}.self_attn.o_proj.weight"),
                make_st_info(vec![hidden, num_heads * head_dim]),
            );
            m.insert(
                format!("model.layers.{i}.post_attention_layernorm.weight"),
                make_st_info(vec![hidden]),
            );
            m.insert(
                format!("model.layers.{i}.mlp.gate_proj.weight"),
                make_st_info(vec![inter, hidden]),
            );
            m.insert(
                format!("model.layers.{i}.mlp.up_proj.weight"),
                make_st_info(vec![inter, hidden]),
            );
            m.insert(
                format!("model.layers.{i}.mlp.down_proj.weight"),
                make_st_info(vec![hidden, inter]),
            );
        }
        m
    }

    #[test]
    fn test_infer_config_from_safetensors() {
        let tensors = build_st_tensors(32000, 4096, 11008, 32, 8, 128, 32);
        let cfg = infer_model_config_from_safetensors(&tensors).unwrap();
        assert_eq!(cfg.vocab_size, 32000);
        assert_eq!(cfg.hidden_dim, 4096);
        assert_eq!(cfg.intermediate_dim, 11008);
        assert_eq!(cfg.num_layers, 32);
        assert_eq!(cfg.num_heads, 32);
        assert_eq!(cfg.num_kv_heads, 8);
        assert_eq!(cfg.head_dim, 128);
    }

    #[test]
    fn test_infer_config_gqa() {
        // Llama-3.1-8B: hidden=4096, heads=32, kv_heads=8, head_dim=128
        let tensors = build_st_tensors(128256, 4096, 14336, 32, 8, 128, 32);
        let cfg = infer_model_config_from_safetensors(&tensors).unwrap();
        assert_eq!(cfg.num_heads, 32);
        assert_eq!(cfg.num_kv_heads, 8);
        assert_eq!(cfg.head_dim, 128);
    }

    #[test]
    fn test_infer_config_missing_embedding_fails() {
        let m: HashMap<String, SafeTensorInfo> = HashMap::new();
        assert!(infer_model_config_from_safetensors(&m).is_err());
    }

    #[test]
    fn test_infer_config_mha() {
        // Multi-head attention: num_kv_heads == num_heads (no GQA, like Llama 1/2 7B)
        let tensors = build_st_tensors(32000, 4096, 11008, 32, 32, 128, 4);
        let cfg = infer_model_config_from_safetensors(&tensors).unwrap();
        assert_eq!(cfg.num_heads, 32);
        assert_eq!(cfg.num_kv_heads, 32, "MHA: kv_heads should equal num_heads");
        assert_eq!(cfg.head_dim, 128);
    }

    #[test]
    fn test_infer_config_missing_q_proj_fails() {
        // Build tensors but omit q_proj — inference should return an error
        let mut tensors = build_st_tensors(32000, 4096, 11008, 32, 8, 128, 1);
        tensors.remove("model.layers.0.self_attn.q_proj.weight");
        assert!(infer_model_config_from_safetensors(&tensors).is_err());
    }

    #[test]
    fn test_infer_config_no_layers_fails() {
        // Embedding and output present, but no input_layernorm tensors → num_layers=0 → error
        let mut tensors = HashMap::new();
        tensors.insert(
            "model.embed_tokens.weight".into(),
            make_st_info(vec![32000, 4096]),
        );
        tensors.insert("model.norm.weight".into(), make_st_info(vec![4096]));
        tensors.insert("lm_head.weight".into(), make_st_info(vec![32000, 4096]));
        assert!(infer_model_config_from_safetensors(&tensors).is_err());
    }

    #[test]
    fn test_load_layer_optional_bias_absent() {
        // When no bias tensors are present, attn_q_bias / k_bias / v_bias must be None
        let tensors = build_gguf_tensors(1);
        let layer = load_layer_weights(&tensors, 0, &ModelConfig::default()).unwrap();
        assert!(layer.attn_q_bias.is_none(), "no q_bias in gguf tensors");
        assert!(layer.attn_k_bias.is_none(), "no k_bias in gguf tensors");
        assert!(layer.attn_v_bias.is_none(), "no v_bias in gguf tensors");
    }

    #[test]
    fn test_load_layer_optional_bias_present() {
        // When bias tensors exist, they should be loaded into Some(...)
        let mut tensors = build_gguf_tensors(1);
        tensors.insert("blk.0.attn_q.bias".into(), small_tensor(4));
        tensors.insert("blk.0.attn_k.bias".into(), small_tensor(4));
        tensors.insert("blk.0.attn_v.bias".into(), small_tensor(4));
        let layer = load_layer_weights(&tensors, 0, &ModelConfig::default()).unwrap();
        assert!(layer.attn_q_bias.is_some(), "q_bias should be loaded");
        assert!(layer.attn_k_bias.is_some(), "k_bias should be loaded");
        assert!(layer.attn_v_bias.is_some(), "v_bias should be loaded");
    }

    #[test]
    fn test_find_tensor_first_name_wins() {
        // When both names exist, the first one takes priority
        let mut m = HashMap::new();
        m.insert("first".into(), small_tensor(2));
        m.insert("second".into(), small_tensor(4));
        let t = find_tensor(&m, &["first", "second"]).unwrap();
        assert_eq!(t.numel(), 2, "first matching name should be returned");
    }

    #[test]
    fn test_infer_config_small_head_dim_64() {
        // Use 7 heads × 64 = 448 projection dim; 448 % 128 ≠ 0, so 64 is selected.
        let tensors = build_st_tensors(32000, 2048, 5504, 7, 7, 64, 4);
        let cfg = infer_model_config_from_safetensors(&tensors).unwrap();
        assert_eq!(cfg.head_dim, 64);
        assert_eq!(cfg.num_heads, 7);
        assert_eq!(cfg.num_kv_heads, 7);
    }

    #[test]
    fn test_infer_config_missing_gate_proj_fails() {
        // gate_proj is required; its absence must return an error
        let mut tensors = build_st_tensors(32000, 4096, 11008, 32, 8, 128, 1);
        tensors.remove("model.layers.0.mlp.gate_proj.weight");
        assert!(
            infer_model_config_from_safetensors(&tensors).is_err(),
            "missing gate_proj should fail"
        );
    }
}
