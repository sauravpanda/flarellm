//! Pre-download compatibility inspection of GGUF models.
//!
//! [`inspect_gguf_prefix`] parses only the GGUF header (metadata and tensor
//! table) from a byte prefix of the file, such as the result of an HTTP Range
//! request. It reports architecture, quantization, context, tokenizer and
//! backend compatibility, plus a peak-memory estimate, without allocating any
//! weights. When the prefix ends inside the header it asks for more bytes
//! instead of failing, so callers can grow the prefix geometrically.
//!
//! All input is untrusted: sizes are checked with saturating or checked
//! arithmetic and header parsing has bounded allocations.

use std::collections::{BTreeMap, HashSet};
use std::io::{Cursor, ErrorKind};

use flare_core::config::Architecture;
use flare_core::memory::{
    estimate_peak_memory, format_bytes_u64, kv_cache_bytes, max_fitting_context, GpuPlanInput,
    KvDtype, ModelShape, PeakMemoryEstimate, PeakMemoryInput,
};
use serde::{Deserialize, Serialize};

use crate::gguf::{GgufError, GgufFile, MetadataValue, TensorInfo};
use crate::quantize::QuantFormat;

/// Largest header the inspector will read. Real headers (including a
/// 256k-token vocabulary with merges) stay well below this.
pub const MAX_HEADER_BYTES: u64 = 64 << 20;
/// WebGPU default `maxStorageBufferBindingSize`.
pub const WEBGPU_DEFAULT_MAX_BINDING: u64 = 128 << 20;
/// WebGPU default `maxBufferSize`.
pub const WEBGPU_DEFAULT_MAX_BUFFER: u64 = 256 << 20;
/// Per-layer matrices kept as raw quantized bytes by the browser loader.
const MATMUL_SUFFIXES: [&str; 7] = [
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_gate",
    "ffn_up",
    "ffn_down",
];

/// Where the model will run. Browser rules are stricter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Target {
    #[default]
    Browser,
    Native,
}

/// Caller-provided environment for the estimate. Every field is optional.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct InspectOptions {
    pub target: Target,
    /// Context the caller intends to allocate; defaults to the engine's.
    pub context_length: Option<u64>,
    /// Memory budget; defaults to 2 GiB in the browser, 16 GiB natively.
    pub budget_bytes: Option<u64>,
    /// WASM linear-memory ceiling; defaults to 4 GiB in the browser, none natively.
    pub wasm_limit_bytes: Option<u64>,
    pub kv_dtype: Option<KvDtype>,
    /// File copies held outside WASM during load; defaults to 1.
    pub staging_copies: Option<u64>,
    /// `None`: unknown. `Some(false)`: WebGPU is unavailable here.
    pub webgpu_available: Option<bool>,
    pub gpu_max_binding_bytes: Option<u64>,
    pub gpu_max_buffer_bytes: Option<u64>,
    pub gpu_budget_bytes: Option<u64>,
}

/// Outcome of inspecting a prefix.
#[derive(Debug, Clone, Serialize)]
#[serde(tag = "status", rename_all = "snake_case")]
pub enum InspectStatus {
    /// The header extends past the prefix. Fetch at least `min_bytes`.
    NeedMoreData {
        #[serde(rename = "minBytes")]
        min_bytes: u64,
    },
    Complete {
        report: Box<ModelReport>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SupportLevel {
    Supported,
    Experimental,
    Unsupported,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct BackendSupport {
    pub status: SupportLevel,
    pub reasons: Vec<String>,
}

impl BackendSupport {
    fn new() -> Self {
        Self {
            status: SupportLevel::Supported,
            reasons: Vec::new(),
        }
    }
    fn downgrade(&mut self, level: SupportLevel, reason: impl Into<String>) {
        self.status = self.status.max(level);
        let reason = reason.into();
        if !self.reasons.contains(&reason) {
            self.reasons.push(reason);
        }
    }
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Compatibility {
    pub cpu: BackendSupport,
    pub webgpu: BackendSupport,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct FormatUsage {
    pub format: String,
    pub tensors: u64,
    pub elements: u64,
    pub bytes: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Quantization {
    /// GGUF `general.file_type` label, if present.
    pub file_type: Option<String>,
    /// Format holding most layer-matrix bytes.
    pub dominant: String,
    /// More than one format among the layer matrices.
    pub mixed: bool,
    pub bits_per_weight: f64,
    pub formats: Vec<FormatUsage>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ContextInfo {
    /// `<arch>.context_length` from the file.
    pub trained: Option<u64>,
    /// What the engine allocates by default on this target.
    pub engine_default: u64,
    /// Context used for the memory estimate.
    pub estimated: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TokenizerInfo {
    pub model: Option<String>,
    pub vocab_size: Option<u64>,
    pub has_merges: bool,
    pub has_scores: bool,
    pub bos_token_id: Option<u64>,
    pub eos_token_id: Option<u64>,
    pub chat_template: bool,
    /// The embedded vocabulary can drive generation without a tokenizer.json.
    pub embedded_usable: bool,
    /// Byte-level BPE (`gpt2`) models need the original tokenizer.json.
    pub requires_tokenizer_json: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Dimensions {
    pub layers: u64,
    pub hidden: u64,
    pub heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub feed_forward: u64,
    pub vocab: u64,
    pub experts: u64,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Recommendation {
    /// Largest context that fits the budget with the current file.
    pub context_length: Option<u64>,
    /// A smaller quantization to look for when no useful context fits.
    pub quantization: Option<String>,
    pub message: String,
}

/// Everything known about a model before its weights are downloaded.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelReport {
    pub gguf_version: u32,
    pub name: Option<String>,
    pub architecture: Option<String>,
    pub architecture_supported: bool,
    /// Bytes before tensor data (what was needed to inspect).
    pub header_bytes: u64,
    /// File size the tensor table implies.
    pub expected_file_bytes: u64,
    /// File size reported by the server, if known.
    pub file_bytes: Option<u64>,
    pub tensor_count: u64,
    pub parameters: u64,
    pub dimensions: Option<Dimensions>,
    pub quantization: Quantization,
    pub context: ContextInfo,
    pub tokenizer: TokenizerInfo,
    pub compatibility: Compatibility,
    /// At least one backend is supported or experimental.
    pub loadable: bool,
    /// The model keeps reading its file while it runs, so a browser must store
    /// the file first (in the origin-private file system).
    pub requires_stored_file: bool,
    pub memory: Option<PeakMemoryEstimate>,
    pub recommendation: Option<Recommendation>,
    pub warnings: Vec<String>,
}

/// Inspect a GGUF file from a prefix of its bytes.
///
/// `file_size` is the total size when known (from `Content-Range` or
/// `Content-Length`). Returns an error for malformed headers; returns
/// [`InspectStatus::NeedMoreData`] if the prefix ends inside the header.
pub fn inspect_gguf_prefix(
    prefix: &[u8],
    file_size: Option<u64>,
    options: &InspectOptions,
) -> Result<InspectStatus, GgufError> {
    let have = prefix.len() as u64;
    if let Some(size) = file_size {
        if have > size {
            return Err(GgufError::InvalidFormat(format!(
                "prefix ({have} bytes) is longer than the file ({size} bytes)"
            )));
        }
    }
    let mut cursor = Cursor::new(prefix);
    let gguf = match GgufFile::parse_header(&mut cursor) {
        Ok(gguf) => gguf,
        Err(GgufError::Io(e)) if e.kind() == ErrorKind::UnexpectedEof => {
            let whole_file = file_size.is_some_and(|s| have >= s);
            if whole_file {
                return Err(GgufError::InvalidFormat(
                    "file ends inside the GGUF header".into(),
                ));
            }
            if have >= MAX_HEADER_BYTES {
                return Err(GgufError::InvalidFormat(format!(
                    "GGUF header exceeds {}",
                    format_bytes_u64(MAX_HEADER_BYTES)
                )));
            }
            let mut want = have.saturating_mul(2).clamp(64 << 10, MAX_HEADER_BYTES);
            if let Some(size) = file_size {
                want = want.min(size);
            }
            return Ok(InspectStatus::NeedMoreData { min_bytes: want });
        }
        Err(e) => return Err(e),
    };
    let report = build_report(&gguf, file_size, options)?;
    Ok(InspectStatus::Complete {
        report: Box::new(report),
    })
}

fn meta_u64(gguf: &GgufFile, key: &str) -> Option<u64> {
    match gguf.metadata.get(key)? {
        MetadataValue::Uint8(v) => Some(u64::from(*v)),
        MetadataValue::Uint16(v) => Some(u64::from(*v)),
        MetadataValue::Uint32(v) => Some(u64::from(*v)),
        MetadataValue::Uint64(v) => Some(*v),
        MetadataValue::Int32(v) => u64::try_from(*v).ok(),
        MetadataValue::Int64(v) => u64::try_from(*v).ok(),
        _ => None,
    }
}

fn meta_str<'a>(gguf: &'a GgufFile, key: &str) -> Option<&'a str> {
    gguf.metadata.get(key).and_then(|v| v.as_str())
}

fn array_len(gguf: &GgufFile, key: &str) -> Option<u64> {
    match gguf.metadata.get(key)? {
        MetadataValue::Array(values) => Some(values.len() as u64),
        _ => None,
    }
}

fn format_name(format: QuantFormat) -> String {
    match format {
        QuantFormat::Q2K => "Q2_K".into(),
        QuantFormat::Q3K => "Q3_K".into(),
        QuantFormat::Q4K => "Q4_K".into(),
        QuantFormat::Q5K => "Q5_K".into(),
        QuantFormat::Q6K => "Q6_K".into(),
        QuantFormat::IQ4NL => "IQ4_NL".into(),
        QuantFormat::IQ4XS => "IQ4_XS".into(),
        QuantFormat::IQ3S => "IQ3_S".into(),
        QuantFormat::IQ2XXS => "IQ2_XXS".into(),
        QuantFormat::IQ2XS => "IQ2_XS".into(),
        QuantFormat::IQ3XXS => "IQ3_XXS".into(),
        QuantFormat::IQ2S => "IQ2_S".into(),
        QuantFormat::IQ1S => "IQ1_S".into(),
        QuantFormat::Unknown(id) => format!("unknown({id})"),
        other => format!("{other:?}"),
    }
}

/// llama.cpp `LLAMA_FTYPE` labels.
fn file_type_name(id: u64) -> String {
    let name = match id {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        _ => return format!("unknown({id})"),
    };
    name.into()
}

/// Whether the loader can dequantize this format to f32 (needed for
/// embeddings, norms and the output head).
pub(crate) fn can_dequantize(format: QuantFormat) -> bool {
    matches!(
        format,
        QuantFormat::F32
            | QuantFormat::F16
            | QuantFormat::BF16
            | QuantFormat::Q8_0
            | QuantFormat::Q8_1
            | QuantFormat::Q4_0
            | QuantFormat::Q4_1
            | QuantFormat::Q5_0
            | QuantFormat::IQ4NL
            | QuantFormat::Q2K
            | QuantFormat::Q3K
            | QuantFormat::Q4K
            | QuantFormat::Q5K
            | QuantFormat::Q6K
            | QuantFormat::Ternary
    )
}

/// Browser support of a format for the raw layer-matrix path.
fn browser_matmul_support(format: QuantFormat) -> (SupportLevel, Option<String>) {
    match format {
        QuantFormat::F32
        | QuantFormat::F16
        | QuantFormat::Q4_0
        | QuantFormat::Q5_0
        | QuantFormat::Q8_0
        | QuantFormat::Q4K
        | QuantFormat::Q6K => (SupportLevel::Supported, None),
        QuantFormat::Unknown(_) => (
            SupportLevel::Unsupported,
            Some(format!("unsupported {format}")),
        ),
        other if !can_dequantize(other) => (
            SupportLevel::Unsupported,
            Some(format!(
                "{} layer weights cannot be decoded in the browser; use a Q8_0 or Q4_K_M file",
                format_name(other)
            )),
        ),
        other => (
            SupportLevel::Experimental,
            Some(format!(
                "{} layer weights are not covered by browser tests",
                format_name(other)
            )),
        ),
    }
}

fn is_matmul(name: &str) -> bool {
    name.strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .and_then(|(_, rest)| rest.strip_suffix(".weight"))
        .is_some_and(|suffix| MATMUL_SUFFIXES.contains(&suffix))
}

fn tensor_bytes(t: &TensorInfo) -> Option<u64> {
    // Size unknown: a guess could make an unsupported file look truncated.
    if matches!(t.dtype, QuantFormat::Unknown(_)) {
        return Some(0);
    }
    let elements = t
        .dimensions
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))?;
    let block = t.dtype.block_size() as u64;
    let blocks = elements.div_ceil(block.max(1));
    blocks.checked_mul(t.dtype.block_bytes() as u64)
}

fn tensor_elements(t: &TensorInfo) -> u64 {
    t.dimensions
        .iter()
        .try_fold(1u64, |acc, &d| acc.checked_mul(d))
        .unwrap_or(u64::MAX)
}

/// Bytes of state a model with its own graph keeps after `tokens` tokens. `None`
/// for other models, whose K/V size follows from their configuration.
pub fn own_state_bytes(gguf: &GgufFile, tokens: u64) -> Result<Option<u64>, GgufError> {
    crate::arch::state_bytes(gguf, tokens)
}

fn build_report(
    gguf: &GgufFile,
    file_size: Option<u64>,
    options: &InspectOptions,
) -> Result<ModelReport, GgufError> {
    let mut warnings = Vec::new();
    let browser = options.target == Target::Browser;

    // Set when the model runs on its own graph, which names its packed tensors.
    let own_packed = crate::arch::packed_tensors(gguf).ok().flatten();
    let is_matmul = |name: &str| match &own_packed {
        Some(packed) => packed.contains(name),
        None => is_matmul(name),
    };
    // Never copied into browser memory.
    let in_file = crate::weights::file_backed_tensor(gguf).filter(|_| browser);
    // Tensor table: validate bounds and tally formats.
    let mut names = HashSet::with_capacity(gguf.tensors.len());
    let mut by_format: BTreeMap<String, FormatUsage> = BTreeMap::new();
    let mut matmul_bytes_by_format: BTreeMap<String, u64> = BTreeMap::new();
    let mut matmul_formats: Vec<QuantFormat> = Vec::new();
    let mut data_end = 0u64;
    let mut parameters = 0u64;
    let mut raw_bytes = 0u64;
    let mut f32_bytes = 0u64;
    let mut largest_raw = 0u64;
    let mut largest_tensor = 0u64;
    let mut embedding_f32 = 0u64;
    let mut has_output = false;
    let mut cpu = BackendSupport::new();
    let mut webgpu = BackendSupport::new();

    for t in &gguf.tensors {
        if !names.insert(t.name.as_str()) {
            return Err(GgufError::InvalidFormat(format!(
                "duplicate tensor name {}",
                t.name
            )));
        }
        let bytes = tensor_bytes(t)
            .ok_or_else(|| GgufError::InvalidFormat(format!("tensor {} size overflows", t.name)))?;
        let end = gguf
            .tensor_data_offset
            .checked_add(t.offset)
            .and_then(|start| start.checked_add(bytes))
            .ok_or_else(|| {
                GgufError::InvalidFormat(format!("tensor {} offset overflows", t.name))
            })?;
        data_end = data_end.max(end);
        if in_file.is_none_or(|in_file| in_file.name != t.name) {
            largest_tensor = largest_tensor.max(bytes);
        }
        let elements = tensor_elements(t);
        parameters = parameters.saturating_add(elements);
        let label = format_name(t.dtype);
        let usage = by_format.entry(label.clone()).or_insert(FormatUsage {
            format: label.clone(),
            tensors: 0,
            elements: 0,
            bytes: 0,
        });
        usage.tensors += 1;
        usage.elements = usage.elements.saturating_add(elements);
        usage.bytes = usage.bytes.saturating_add(bytes);

        if is_matmul(&t.name) {
            raw_bytes = raw_bytes.saturating_add(bytes);
            // The GPU splits the output projection, and embeds on the CPU.
            if !matches!(t.name.as_str(), "token_embd.weight" | "output.weight") {
                largest_raw = largest_raw.max(bytes);
            }
            // A packed embedding is not a layer matrix.
            if t.name.starts_with("blk.") {
                *matmul_bytes_by_format.entry(label).or_insert(0) += bytes;
            }
            if !matmul_formats.contains(&t.dtype) {
                matmul_formats.push(t.dtype);
            }
        } else {
            let as_f32 = elements.saturating_mul(4);
            f32_bytes = f32_bytes.saturating_add(as_f32);
            if matches!(
                t.name.as_str(),
                "token_embd.weight" | "model.embed_tokens.weight"
            ) {
                embedding_f32 = as_f32;
            }
            if matches!(t.name.as_str(), "output.weight" | "lm_head.weight") {
                has_output = true;
            }
            if !can_dequantize(t.dtype) {
                let reason = format!(
                    "{} cannot be dequantized for {}",
                    format_name(t.dtype),
                    t.name
                );
                cpu.downgrade(SupportLevel::Unsupported, reason.clone());
                webgpu.downgrade(SupportLevel::Unsupported, reason);
            }
        }
    }
    if !has_output && own_packed.is_none() {
        // Tied head: the loader clones the embedding.
        f32_bytes = f32_bytes.saturating_add(embedding_f32);
    }
    let mut truncated = false;
    if let Some(size) = file_size {
        if size < data_end {
            truncated = true;
            let reason = format!(
                "file is {size} bytes but its tensor table needs {data_end}; it is truncated or corrupt"
            );
            cpu.downgrade(SupportLevel::Unsupported, reason.clone());
            webgpu.downgrade(SupportLevel::Unsupported, reason);
        } else if size > data_end.saturating_add(64 << 20) {
            warnings.push(format!(
                "file has {} after the last tensor",
                format_bytes_u64(size - data_end)
            ));
        }
    }

    // Quantization summary over layer matrices (falls back to all tensors).
    let dominant = matmul_bytes_by_format
        .iter()
        .max_by_key(|(_, b)| **b)
        .map(|(f, _)| f.clone())
        .or_else(|| {
            by_format
                .values()
                .max_by_key(|u| u.bytes)
                .map(|u| u.format.clone())
        })
        .unwrap_or_else(|| "none".into());
    let matmul_elements: u64 = gguf
        .tensors
        .iter()
        .filter(|t| is_matmul(&t.name))
        .map(tensor_elements)
        .fold(0u64, u64::saturating_add);
    let bits_per_weight = if matmul_elements > 0 {
        raw_bytes as f64 * 8.0 / matmul_elements as f64
    } else if parameters > 0 {
        by_format.values().map(|u| u.bytes).sum::<u64>() as f64 * 8.0 / parameters as f64
    } else {
        0.0
    };
    let quantization = Quantization {
        file_type: meta_u64(gguf, "general.file_type").map(file_type_name),
        dominant,
        mixed: matmul_formats.len() > 1,
        bits_per_weight,
        formats: by_format.into_values().collect(),
    };

    // Per-format backend support.
    for &format in &matmul_formats {
        if in_file.is_some() {
            // `check_streamed_layout` decides below.
        } else if browser {
            let (level, reason) = browser_matmul_support(format);
            if let Some(reason) = reason {
                cpu.downgrade(level, reason.clone());
                webgpu.downgrade(level, reason);
            }
            if format == QuantFormat::Q4_0 && own_packed.is_some() {
                let reason =
                    "Q4_0 layer weights are not covered by browser tests of this architecture";
                cpu.downgrade(SupportLevel::Experimental, reason.to_string());
                webgpu.downgrade(SupportLevel::Experimental, reason.to_string());
            }
            if format == QuantFormat::Q5_0 {
                webgpu.downgrade(
                    SupportLevel::Experimental,
                    "Q5_0 layer weights are not covered by browser GPU tests".to_string(),
                );
            }
        } else if let QuantFormat::Unknown(_) = format {
            let reason = format!("unsupported {format}");
            cpu.downgrade(SupportLevel::Unsupported, reason.clone());
            webgpu.downgrade(SupportLevel::Unsupported, reason);
        }
    }
    // What the GPU gets from a model with its own graph: every tensor it uses
    // once, as the loader holds it, packed or f32. The embedding stays on the
    // CPU unless it is also the output.
    let mut upload_bytes = raw_bytes;
    if let Some(packed) = &own_packed {
        let resident = |t: &TensorInfo| {
            if !packed.contains(&t.name) {
                tensor_elements(t).saturating_mul(4)
            } else if crate::gguf::has_cpu_kernel(t.dtype) {
                tensor_bytes(t).unwrap_or(0)
            } else {
                (tensor_elements(t) / 32).saturating_mul(34)
            }
        };
        let untied = gguf.find_tensor("output.weight").is_some();
        (upload_bytes, largest_raw) = (0, 0);
        for t in &gguf.tensors {
            // Rows of the per-layer table are looked up on the CPU.
            let on_cpu = (untied && t.name == "token_embd.weight")
                || (gguf.architecture() == Some("gemma4")
                    && t.name == "per_layer_token_embd.weight");
            if on_cpu || crate::arch::is_unused(gguf, &t.name) {
                continue;
            }
            upload_bytes = upload_bytes.saturating_add(resident(t));
            // The output is split over several buffers when it is too large.
            if !matches!(t.name.as_str(), "token_embd.weight" | "output.weight") {
                largest_raw = largest_raw.max(resident(t));
            }
        }
    }
    // What the browser loader (see `weights::matmul_skip_set`) and, on every
    // target, a model with its own graph keep in memory.
    let mut resident_raw_bytes = raw_bytes;
    if browser || own_packed.is_some() {
        // This table is never converted.
        let in_file = crate::weights::file_backed_tensor(gguf).map(|t| t.name.as_str());
        let matmul = || gguf.tensors.iter().filter(|t| is_matmul(&t.name));
        if matmul().any(|t| !crate::gguf::can_pack_for_cpu(t)) {
            resident_raw_bytes = 0;
            f32_bytes = f32_bytes.saturating_add(matmul_elements.saturating_mul(4));
            warnings.push(
                "layer matrices in F32, F16 or BF16 make the browser run every layer matrix as f32 (4 bytes per weight); a Q8_0 or Q4_K_M file uses far less memory".into(),
            );
        } else {
            let mut converted: Vec<String> = Vec::new();
            resident_raw_bytes = matmul()
                .map(|t| {
                    if crate::gguf::has_cpu_kernel(t.dtype) || in_file == Some(t.name.as_str()) {
                        return tensor_bytes(t).unwrap_or(0);
                    }
                    let name = format_name(t.dtype);
                    if !converted.contains(&name) {
                        converted.push(name);
                    }
                    (tensor_elements(t) / 32).saturating_mul(34)
                })
                .fold(0, u64::saturating_add);
            if !converted.is_empty() {
                warnings.push(format!(
                    "{} layer matrices are converted to Q8_0 (about 1 byte per weight) while loading",
                    converted.join(", ")
                ));
            }
        }
    }

    if let Some(bytes) = in_file.and_then(tensor_bytes) {
        resident_raw_bytes = resident_raw_bytes.saturating_sub(bytes);
    }

    // A graph's own packed tensors, its embedding included, are counted above.
    if browser && own_packed.is_none() {
        // `ZeroCopyWeights::into_model`: packed tables, and a Q8_0 or Q4_K head
        // that shares the bytes of a tied embedding when the format allows.
        let packed = |name: &str| {
            gguf.find_tensor(name)
                .filter(|t| crate::gguf::can_keep_vocab_packed(t))
        };
        let fast_head = |t: &TensorInfo| matches!(t.dtype, QuantFormat::Q8_0 | QuantFormat::Q4K);
        let as_q8_0 = |t: &TensorInfo| (tensor_elements(t) / 32).saturating_mul(34);
        let as_f32 = |t: &TensorInfo| tensor_elements(t).saturating_mul(4);
        if let Some(embedding) = packed("token_embd.weight") {
            f32_bytes = f32_bytes.saturating_sub(as_f32(embedding));
            resident_raw_bytes =
                resident_raw_bytes.saturating_add(tensor_bytes(embedding).unwrap_or(0));
            if !has_output {
                f32_bytes = f32_bytes.saturating_sub(as_f32(embedding));
                if !fast_head(embedding) {
                    resident_raw_bytes = resident_raw_bytes.saturating_add(as_q8_0(embedding));
                }
            }
        }
        if let Some(output) = packed("output.weight") {
            f32_bytes = f32_bytes.saturating_sub(as_f32(output));
            resident_raw_bytes = resident_raw_bytes.saturating_add(if fast_head(output) {
                tensor_bytes(output).unwrap_or(0)
            } else {
                as_q8_0(output)
            });
        }
    }

    // Architecture and engine config.
    let architecture = gguf.architecture().map(str::to_string);
    let prefix = architecture.as_deref().unwrap_or("").to_lowercase();
    let trained_context = meta_u64(gguf, &format!("{prefix}.context_length"));
    let config = match &architecture {
        None => {
            let reason = "missing general.architecture".to_string();
            cpu.downgrade(SupportLevel::Unsupported, reason.clone());
            webgpu.downgrade(SupportLevel::Unsupported, reason);
            None
        }
        Some(_) => match gguf.to_model_config() {
            Ok(config) => Some(config),
            Err(e) => {
                let reason = e.to_string();
                cpu.downgrade(SupportLevel::Unsupported, reason.clone());
                webgpu.downgrade(SupportLevel::Unsupported, reason);
                None
            }
        },
    };
    let architecture_supported = config.is_some();
    let gemma4 = config
        .as_ref()
        .is_some_and(|c| c.architecture == Architecture::Gemma4);
    let streamed_layout = match in_file {
        Some(_) => crate::arch::check_streamed_layout(gguf),
        None => Ok(()),
    };
    if let Some(config) = &config {
        if own_packed.is_some() && !crate::arch::supports_webgpu(gguf) {
            webgpu.downgrade(
                SupportLevel::Unsupported,
                format!(
                    "{:?} WebGPU execution is unsupported; select backend: cpu",
                    config.architecture
                ),
            );
        }
        if config.architecture == Architecture::Lfm3 {
            cpu.downgrade(
                SupportLevel::Experimental,
                "LFM3 has run the official 1.7B weights only on one Mac",
            );
            webgpu.downgrade(
                SupportLevel::Experimental,
                "LFM3 on WebGPU has run the official 1.7B weights only on an Apple GPU",
            );
        }
        if config.architecture == Architecture::Qwen35 {
            cpu.downgrade(
                SupportLevel::Experimental,
                "Qwen3.5 has run the released 0.8B weights only on one Mac",
            );
            webgpu.downgrade(
                SupportLevel::Experimental,
                "Qwen3.5 on WebGPU has run the released 0.8B weights only on an Apple GPU",
            );
        }
        if config.architecture == Architecture::Nanbeige {
            cpu.downgrade(
                SupportLevel::Experimental,
                "Nanbeige has run the official 3B weights only on one Mac",
            );
            webgpu.downgrade(
                SupportLevel::Experimental,
                "Nanbeige on WebGPU has run the official 3B weights only on an Apple GPU",
            );
        }
        if config.architecture == Architecture::Qwen3 {
            webgpu.downgrade(
                SupportLevel::Experimental,
                "Qwen3 on WebGPU is new and tested only on Apple GPUs and software adapters",
            );
        }
        if config.architecture == Architecture::Qwen2 {
            webgpu.downgrade(
                SupportLevel::Unsupported,
                "Qwen2 WebGPU execution is unsupported; select backend: cpu (GPU paths do not apply its Q/K/V biases)",
            );
        }
        if config.architecture == Architecture::Granite {
            webgpu.downgrade(
                SupportLevel::Experimental,
                "Granite on WebGPU has run the released 3B weights only on an Apple GPU",
            );
        }
        if let Err(error) = &streamed_layout {
            let reason = match error {
                GgufError::UnsupportedArchitecture(reason) => reason.clone(),
                other => other.to_string(),
            };
            cpu.downgrade(SupportLevel::Unsupported, reason.clone());
            webgpu.downgrade(SupportLevel::Unsupported, reason);
        } else if gemma4 {
            cpu.downgrade(
                SupportLevel::Experimental,
                "Gemma 4 has run the released E2B weights only on one Mac",
            );
            webgpu.downgrade(
                SupportLevel::Experimental,
                "Gemma 4 on WebGPU has run the released E2B weights only on an Apple GPU",
            );
        }
        if config.moe {
            cpu.downgrade(
                SupportLevel::Experimental,
                "mixture-of-experts models are experimental",
            );
            webgpu.downgrade(
                SupportLevel::Experimental,
                "mixture-of-experts models are experimental",
            );
        }
    }
    if options.webgpu_available == Some(false) {
        webgpu.downgrade(
            SupportLevel::Unsupported,
            "WebGPU is not available in this context",
        );
    }

    // Tokenizer.
    let tokenizer_model = meta_str(gguf, "tokenizer.ggml.model").map(str::to_string);
    let vocab_size = array_len(gguf, "tokenizer.ggml.tokens");
    let has_merges = array_len(gguf, "tokenizer.ggml.merges").is_some_and(|n| n > 0);
    let requires_tokenizer_json = tokenizer_model.as_deref() == Some("gpt2");
    let tokenizer = TokenizerInfo {
        embedded_usable: vocab_size.is_some_and(|n| n > 0) && !requires_tokenizer_json,
        requires_tokenizer_json,
        has_merges,
        has_scores: array_len(gguf, "tokenizer.ggml.scores").is_some_and(|n| n > 0),
        bos_token_id: meta_u64(gguf, "tokenizer.ggml.bos_token_id"),
        eos_token_id: meta_u64(gguf, "tokenizer.ggml.eos_token_id"),
        chat_template: meta_str(gguf, "tokenizer.chat_template").is_some(),
        model: tokenizer_model,
        vocab_size,
    };
    if vocab_size.is_none() {
        warnings.push("no embedded vocabulary; provide tokenizerUrl".into());
    } else if requires_tokenizer_json {
        warnings.push(
            "byte-level BPE vocabulary: provide the original tokenizer.json as tokenizerUrl".into(),
        );
    }

    // Context and memory.
    let engine_default = config
        .as_ref()
        .map_or(trained_context.unwrap_or(2048), |c| {
            let ctx = c.max_seq_len as u64;
            if browser
                && matches!(
                    c.architecture,
                    Architecture::Qwen3
                        | Architecture::Qwen35
                        | Architecture::Granite
                        | Architecture::Lfm3
                        | Architecture::Nanbeige
                        | Architecture::Gemma4
                )
            {
                ctx.min(512)
            } else {
                ctx
            }
        });
    let estimated = options.context_length.unwrap_or(engine_default).max(1);
    if let Some(trained) = trained_context {
        if estimated > trained {
            warnings.push(format!(
                "requested context {estimated} exceeds the trained context {trained}"
            ));
        }
    }
    let context = ContextInfo {
        trained: trained_context,
        engine_default,
        estimated,
    };

    let file_bytes = file_size.unwrap_or(data_end);
    let dimensions = config.as_ref().map(|c| Dimensions {
        layers: c.num_layers as u64,
        hidden: c.hidden_dim as u64,
        heads: c.num_heads as u64,
        kv_heads: c.num_kv_heads as u64,
        head_dim: c.head_dim as u64,
        feed_forward: c.intermediate_dim as u64,
        vocab: c.vocab_size as u64,
        experts: c.num_experts as u64,
    });
    let mut memory = None;
    let mut recommendation = None;
    if let (Some(dims), false) = (&dimensions, truncated) {
        let default_budget = if browser { 2 << 30 } else { 16 << 30 };
        let gpu = (webgpu.status != SupportLevel::Unsupported).then(|| GpuPlanInput {
            upload_bytes,
            largest_buffer_bytes: largest_raw,
            max_binding_bytes: options
                .gpu_max_binding_bytes
                .unwrap_or(WEBGPU_DEFAULT_MAX_BINDING),
            max_buffer_bytes: options
                .gpu_max_buffer_bytes
                .unwrap_or(WEBGPU_DEFAULT_MAX_BUFFER),
            budget_bytes: options.gpu_budget_bytes,
        });
        let mut shape = ModelShape {
            num_layers: dims.layers,
            num_heads: dims.heads,
            num_kv_heads: dims.kv_heads,
            head_dim: dims.head_dim,
            hidden_dim: dims.hidden,
            intermediate_dim: dims.feed_forward,
            vocab_size: dims.vocab,
        };
        let mut kv_dtype = options.kv_dtype.unwrap_or(KvDtype::F32);
        if let Some(state) = crate::arch::state_bytes(gguf, estimated)? {
            // The estimator counts full K/V layers: use as many as hold the state.
            kv_dtype = KvDtype::F32;
            shape.num_layers = 1;
            shape.num_layers = state.div_ceil(kv_cache_bytes(&shape, estimated, kv_dtype).max(1));
        }
        let mut input = PeakMemoryInput {
            file_bytes,
            resident_raw_bytes,
            resident_f32_bytes: f32_bytes,
            load_bytes: if browser {
                largest_tensor.saturating_add(gguf.tensor_data_offset)
            } else {
                file_bytes
            },
            shape,
            context_len: estimated,
            kv_dtype,
            staging_copies: options.staging_copies.unwrap_or(1),
            budget_bytes: options.budget_bytes.unwrap_or(default_budget),
            wasm_limit_bytes: options.wasm_limit_bytes.unwrap_or(if browser {
                4 << 30
            } else {
                u64::MAX
            }),
            gpu,
        };
        if gemma4 {
            // The file is mapped natively and stays on disk in a browser.
            input.file_bytes = 0;
            if !browser {
                input.load_bytes = 0;
            }
        }
        let estimate = estimate_peak_memory(&input);
        if estimate.gpu_fits == Some(false) {
            webgpu.downgrade(
                SupportLevel::Experimental,
                format!(
                    "largest weight buffer ({}) exceeds the GPU buffer limits; WebGPU upload may fail",
                    format_bytes_u64(largest_raw)
                ),
            );
        }
        // No context or format makes an unsupported architecture load.
        if !estimate.fits && streamed_layout.is_ok() {
            recommendation = Some(recommend(&input, &estimate, &quantization, browser));
        }
        memory = Some(estimate);
    }

    let loadable =
        cpu.status != SupportLevel::Unsupported || webgpu.status != SupportLevel::Unsupported;
    Ok(ModelReport {
        gguf_version: gguf.version,
        name: meta_str(gguf, "general.name").map(str::to_string),
        architecture,
        architecture_supported,
        header_bytes: gguf.tensor_data_offset,
        expected_file_bytes: data_end,
        file_bytes: file_size,
        tensor_count: gguf.tensors.len() as u64,
        parameters,
        dimensions,
        quantization,
        context,
        tokenizer,
        compatibility: Compatibility { cpu, webgpu },
        loadable,
        requires_stored_file: in_file.is_some(),
        memory,
        recommendation,
        warnings,
    })
}

/// Formats worth recommending, best quality first, with approximate bits per
/// weight. Browser targets only get formats covered by browser tests.
const QUANT_LADDER: [(&str, f64, bool); 6] = [
    ("Q8_0", 8.5, true),
    ("Q6_K", 6.5625, false),
    ("Q5_K_M", 5.5, false),
    ("Q4_K_M", 4.85, true),
    ("Q3_K_M", 3.9, false),
    ("Q2_K", 2.625, false),
];

/// Contexts below this are rarely useful for chat.
const USEFUL_CONTEXT: u64 = 1024;

fn recommend(
    input: &PeakMemoryInput,
    estimate: &PeakMemoryEstimate,
    quantization: &Quantization,
    browser: bool,
) -> Recommendation {
    let requested = input.context_len;
    let context = max_fitting_context(input, requested);
    let useful = requested.min(USEFUL_CONTEXT);
    if let Some(ctx) = context.filter(|&c| c >= useful) {
        return Recommendation {
            context_length: Some(ctx),
            quantization: None,
            message: format!(
                "Estimated peak {} exceeds the {} budget at {requested} tokens; a {ctx}-token context fits",
                format_bytes_u64(estimate.peak_bytes),
                format_bytes_u64(input.budget_bytes),
            ),
        };
    }
    // Scale the quantized layer bytes to each smaller format.
    let current = quantization.bits_per_weight;
    for (name, bits, browser_ok) in QUANT_LADDER {
        if (browser && !browser_ok) || current <= 0.0 || bits >= current {
            continue;
        }
        let ratio = bits / current;
        let raw = (input.resident_raw_bytes as f64 * ratio) as u64;
        let saved = input.resident_raw_bytes.saturating_sub(raw);
        let mut probe = input.clone();
        probe.resident_raw_bytes = raw;
        probe.file_bytes = input.file_bytes.saturating_sub(saved);
        probe.context_len = useful;
        probe.gpu = None;
        if estimate_peak_memory(&probe).fits {
            return Recommendation {
                context_length: Some(useful),
                quantization: Some(name.into()),
                message: format!(
                    "Too large for the {} budget; a {name} file of this model should fit with a {useful}-token context",
                    format_bytes_u64(input.budget_bytes)
                ),
            };
        }
    }
    Recommendation {
        context_length: context,
        quantization: None,
        message: format!(
            "Estimated peak {} exceeds the {} budget; choose a smaller model",
            format_bytes_u64(estimate.peak_bytes),
            format_bytes_u64(input.budget_bytes)
        ),
    }
}

#[cfg(test)]
mod tests;
