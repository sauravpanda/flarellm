//! Memory planning for model inference.
//!
//! Estimates memory requirements and checks if a model fits within
//! available memory constraints (browser WASM ~4GB, WebGPU ~2GB).

use crate::config::ModelConfig;
use serde::{Deserialize, Serialize};

/// Memory budget for different deployment targets.
#[derive(Debug, Clone)]
pub struct MemoryBudget {
    /// Maximum total memory in bytes.
    pub total_bytes: usize,
    /// Maximum GPU buffer memory in bytes.
    pub gpu_bytes: usize,
    /// Label for this budget (e.g., "Chrome WASM", "Native").
    pub label: String,
}

impl MemoryBudget {
    /// Conservative browser budget: 2GB WASM + 1.5GB WebGPU.
    pub fn browser() -> Self {
        Self {
            total_bytes: 2 * 1024 * 1024 * 1024, // 2GB
            gpu_bytes: 1536 * 1024 * 1024,       // 1.5GB
            label: "Browser (Chrome)".into(),
        }
    }

    /// Mobile browser budget: tighter limits.
    pub fn mobile() -> Self {
        Self {
            total_bytes: 1024 * 1024 * 1024, // 1GB
            gpu_bytes: 512 * 1024 * 1024,    // 512MB
            label: "Mobile Browser".into(),
        }
    }

    /// Native budget: effectively unlimited for small models.
    pub fn native() -> Self {
        // On wasm32, usize is 32-bit so we cap at safe values; native gets 16GB/8GB.
        #[cfg(target_pointer_width = "64")]
        const TOTAL: usize = 16 * 1024 * 1024 * 1024; // 16GB
        #[cfg(not(target_pointer_width = "64"))]
        const TOTAL: usize = 3500 * 1024 * 1024; // 3.5GB (max safe on 32-bit)

        #[cfg(target_pointer_width = "64")]
        const GPU: usize = 8 * 1024 * 1024 * 1024; // 8GB
        #[cfg(not(target_pointer_width = "64"))]
        const GPU: usize = 2 * 1024 * 1024 * 1024; // 2GB

        Self {
            total_bytes: TOTAL,
            gpu_bytes: GPU,
            label: "Native".into(),
        }
    }
}

/// Detailed memory breakdown for a model configuration.
#[derive(Debug, Clone)]
pub struct MemoryPlan {
    /// Weight memory in bytes.
    pub weights_bytes: usize,
    /// KV cache memory in bytes.
    pub kv_cache_bytes: usize,
    /// Activation memory (intermediate buffers) in bytes.
    pub activation_bytes: usize,
    /// Total estimated memory.
    pub total_bytes: usize,
    /// Whether this plan fits in the given budget.
    pub fits: bool,
    /// Recommended context length (may be reduced to fit).
    pub recommended_context: usize,
    /// Recommended quantization bits per weight.
    pub recommended_quant_bits: f32,
}

/// Plan memory usage for a model with given quantization and context length.
pub fn plan_memory(
    config: &ModelConfig,
    quant_bits: f32,
    context_len: usize,
    budget: &MemoryBudget,
) -> MemoryPlan {
    let weights_bytes = config.estimate_weight_memory(quant_bits);
    let kv_cache_bytes = config.estimate_kv_cache_memory(context_len, 16.0); // F16 KV cache

    // Activation memory: roughly 2 * batch_size * hidden_dim * sizeof(f32)
    // For single-token generation, this is small
    let activation_bytes = (2 * config.hidden_dim * 4 // residual + hidden state
        + config.intermediate_dim * 4 * 3) // FFN gate + up + hidden
        .saturating_add(
            config
                .num_heads
                .saturating_mul(context_len)
                .saturating_mul(4),
        ); // attention scores

    // Saturating: on wasm32 a sum past 4 GiB would wrap and seem to fit.
    let total_bytes = weights_bytes
        .saturating_add(kv_cache_bytes)
        .saturating_add(activation_bytes);
    let fits = total_bytes <= budget.total_bytes;

    // Find recommended context if it doesn't fit
    let recommended_context = if fits {
        context_len
    } else {
        find_max_context(config, quant_bits, budget)
    };

    // Find recommended quantization if it doesn't fit
    let recommended_quant_bits = if fits {
        quant_bits
    } else {
        find_min_quant(config, context_len, budget)
    };

    MemoryPlan {
        weights_bytes,
        kv_cache_bytes,
        activation_bytes,
        total_bytes,
        fits,
        recommended_context,
        recommended_quant_bits,
    }
}

/// Find the maximum context length that fits in the budget.
fn find_max_context(config: &ModelConfig, quant_bits: f32, budget: &MemoryBudget) -> usize {
    let weights = config.estimate_weight_memory(quant_bits);
    let activations_base = 2 * config.hidden_dim * 4 + config.intermediate_dim * 4 * 3;
    let remaining = budget
        .total_bytes
        .saturating_sub(weights.saturating_add(activations_base));

    // KV cache per token: 2 * num_layers * num_kv_heads * head_dim * 2 (F16)
    let kv_per_token = 2 * config.num_layers * config.num_kv_heads * config.head_dim * 2;
    let attn_per_token = config.num_heads * 4;
    let per_token = kv_per_token + attn_per_token;

    if per_token == 0 {
        return config.max_seq_len;
    }

    let max_ctx = remaining / per_token;
    max_ctx.min(config.max_seq_len).max(128) // at least 128 tokens
}

/// Find the minimum quantization bits that fits in the budget.
fn find_min_quant(config: &ModelConfig, context_len: usize, budget: &MemoryBudget) -> f32 {
    for &bits in &[2.0, 3.0, 4.0, 4.5, 5.0, 6.0, 8.0, 16.0, 32.0] {
        let weights = config.estimate_weight_memory(bits);
        let kv = config.estimate_kv_cache_memory(context_len, 16.0);
        let activations = 2 * config.hidden_dim * 4 + config.intermediate_dim * 4 * 3;
        if weights.saturating_add(kv).saturating_add(activations) <= budget.total_bytes {
            return bits;
        }
    }
    32.0 // can't fit even at lowest quant
}

/// Quick check: can this model run at all in the given budget?
pub fn can_run(config: &ModelConfig, quant_bits: f32, budget: &MemoryBudget) -> bool {
    let min_memory = config
        .estimate_weight_memory(quant_bits)
        .saturating_add(config.estimate_kv_cache_memory(128, 16.0)) // minimum 128 context
        .saturating_add(2 * config.hidden_dim * 4);
    min_memory <= budget.total_bytes
}

/// Element type of the KV cache as the engine allocates it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvDtype {
    /// Full precision; what `Model::new` allocates today (`kv_cache_bits = 32`).
    F32,
    F16,
    Q8_0,
}

impl KvDtype {
    /// Storage bytes per cached value, scaled by 64 to stay in integers
    /// (Q8_0 stores 34 bytes per 32 values).
    fn bytes_per_value_x64(self) -> u64 {
        match self {
            KvDtype::F32 => 256,
            KvDtype::F16 => 128,
            KvDtype::Q8_0 => 68,
        }
    }
}

/// Model shape needed for context-dependent memory.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelShape {
    pub num_layers: u64,
    pub num_heads: u64,
    pub num_kv_heads: u64,
    pub head_dim: u64,
    pub hidden_dim: u64,
    pub intermediate_dim: u64,
    pub vocab_size: u64,
}

/// GPU limits and the bytes the backend would upload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GpuPlanInput {
    /// Bytes of weights uploaded to GPU buffers.
    pub upload_bytes: u64,
    /// Largest single weight buffer.
    pub largest_buffer_bytes: u64,
    /// Device `maxStorageBufferBindingSize` (or the WebGPU default, 128 MiB).
    pub max_binding_bytes: u64,
    /// Device `maxBufferSize` (or the WebGPU default, 256 MiB).
    pub max_buffer_bytes: u64,
    /// Optional GPU memory budget; browsers do not expose VRAM size.
    pub budget_bytes: Option<u64>,
}

/// Inputs to [`estimate_peak_memory`]. All sizes are bytes and use `u64` so
/// 32-bit WASM hosts cannot overflow while estimating multi-GB models.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PeakMemoryInput {
    /// Size of the model file.
    pub file_bytes: u64,
    /// Quantized weights retained as raw bytes after load.
    pub resident_raw_bytes: u64,
    /// Tensors dequantized to f32 at load (norms, and vocabulary tables that
    /// cannot stay packed).
    pub resident_f32_bytes: u64,
    /// Most bytes of the file held in WASM memory at once while loading: the
    /// largest tensor plus the header when tensors are loaded one at a time.
    pub load_bytes: u64,
    pub shape: ModelShape,
    pub context_len: u64,
    pub kv_dtype: KvDtype,
    /// Copies of the file held outside the WASM heap while the engine parses
    /// it (the SDK worker keeps one `Uint8Array`).
    pub staging_copies: u64,
    /// Total memory budget for the tab.
    pub budget_bytes: u64,
    /// Linear-memory ceiling of the WASM module (4 GiB for wasm32).
    pub wasm_limit_bytes: u64,
    pub gpu: Option<GpuPlanInput>,
}

/// Result of [`estimate_peak_memory`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PeakMemoryEstimate {
    /// Peak bytes outside WASM linear memory while downloading/assembling.
    pub js_staging_bytes: u64,
    /// Weights resident after load.
    pub weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub kv_dtype: KvDtype,
    /// Forward-pass scratch buffers, logits and RoPE tables.
    pub activation_bytes: u64,
    /// WASM linear memory high-water mark during load. Linear memory never
    /// shrinks, so this is also its steady-state size.
    pub wasm_peak_bytes: u64,
    /// Highest simultaneous JS + WASM usage.
    pub peak_bytes: u64,
    pub budget_bytes: u64,
    pub wasm_limit_bytes: u64,
    pub fits: bool,
    /// Weights in GPU buffers.
    pub gpu_upload_bytes: Option<u64>,
    /// Keys, values and other state in GPU buffers, if stored as f32. Keys
    /// and values take half of it on devices with f16 support.
    pub gpu_state_bytes: Option<u64>,
    /// `None` when no GPU plan was supplied.
    pub gpu_fits: Option<bool>,
    pub context_len: u64,
    /// Human-readable assumptions behind the numbers.
    pub assumptions: Vec<String>,
}

fn activation_bytes(shape: &ModelShape, context_len: u64) -> u64 {
    let s = shape;
    let per_ctx = s.num_heads.saturating_add(s.head_dim); // attention scores + RoPE table
    let fixed = s
        .hidden_dim
        .saturating_mul(4) // residual, normed, attention out, ffn out
        .saturating_add(s.intermediate_dim.saturating_mul(3))
        .saturating_add(s.vocab_size) // logits
        .saturating_add(
            s.num_heads
                .saturating_add(s.num_kv_heads.saturating_mul(2))
                .saturating_mul(s.head_dim),
        );
    fixed
        .saturating_add(per_ctx.saturating_mul(context_len))
        .saturating_mul(4)
}

/// KV-cache bytes for `context_len` tokens.
pub fn kv_cache_bytes(shape: &ModelShape, context_len: u64, dtype: KvDtype) -> u64 {
    let values = shape
        .num_layers
        .saturating_mul(2)
        .saturating_mul(shape.num_kv_heads)
        .saturating_mul(shape.head_dim)
        .saturating_mul(context_len);
    values.saturating_mul(dtype.bytes_per_value_x64()) / 64
}

/// Estimate peak memory of loading and running a model in the browser
/// engine. It is an estimate of what Flare allocates, not a promise about
/// what the browser will grant; [`PeakMemoryEstimate::assumptions`] lists
/// what it relies on.
pub fn estimate_peak_memory(input: &PeakMemoryInput) -> PeakMemoryEstimate {
    let weights_bytes = input
        .resident_raw_bytes
        .saturating_add(input.resident_f32_bytes);
    let kv = kv_cache_bytes(&input.shape, input.context_len, input.kv_dtype);
    let activations = activation_bytes(&input.shape, input.context_len);
    // Counted on top of the finished model, which is on the safe side.
    let wasm_peak = input
        .load_bytes
        .saturating_add(weights_bytes)
        .saturating_add(kv)
        .saturating_add(activations);
    let staging = input.file_bytes.saturating_mul(input.staging_copies);
    // Assembling streamed chunks into one buffer briefly holds two copies.
    let assembly_peak = input.file_bytes.saturating_mul(2);
    let peak = assembly_peak.max(staging.saturating_add(wasm_peak));
    let fits = peak <= input.budget_bytes && wasm_peak <= input.wasm_limit_bytes;

    let mut assumptions = vec![
        format!(
            "KV cache is {:?} for {} tokens, preallocated at load",
            input.kv_dtype, input.context_len
        ),
        "Layer matrices and vocabulary tables stay quantized where a CPU kernel reads them; norms are f32".into(),
        format!(
            "The file is held {} time(s) outside WASM during load; at most {} of it is in WASM memory at once",
            input.staging_copies,
            format_bytes_u64(input.load_bytes)
        ),
        "WASM linear memory never shrinks, so the load peak is also its steady-state size".into(),
        "Allocator fragmentation, the JS engine and browser overhead are not included".into(),
    ];
    let gpu_state_bytes = input
        .gpu
        .map(|_| kv_cache_bytes(&input.shape, input.context_len, KvDtype::F32));
    let (gpu_upload_bytes, gpu_fits) = match &input.gpu {
        Some(gpu) => {
            assumptions.push(format!(
                "Each weight buffer must fit maxStorageBufferBindingSize ({}) and maxBufferSize ({})",
                format_bytes_u64(gpu.max_binding_bytes),
                format_bytes_u64(gpu.max_buffer_bytes)
            ));
            if gpu.budget_bytes.is_none() {
                assumptions
                    .push("Browsers do not report GPU memory; no GPU budget was checked".into());
            }
            let limit = gpu.max_binding_bytes.min(gpu.max_buffer_bytes);
            let fits = gpu.largest_buffer_bytes <= limit
                && gpu.budget_bytes.is_none_or(|b| {
                    gpu.upload_bytes
                        .saturating_add(gpu_state_bytes.unwrap_or(0))
                        <= b
                });
            (Some(gpu.upload_bytes), Some(fits))
        }
        None => (None, None),
    };

    PeakMemoryEstimate {
        js_staging_bytes: staging.max(assembly_peak),
        weights_bytes,
        kv_cache_bytes: kv,
        kv_dtype: input.kv_dtype,
        activation_bytes: activations,
        wasm_peak_bytes: wasm_peak,
        peak_bytes: peak,
        budget_bytes: input.budget_bytes,
        wasm_limit_bytes: input.wasm_limit_bytes,
        fits,
        gpu_upload_bytes,
        gpu_state_bytes,
        gpu_fits,
        context_len: input.context_len,
        assumptions,
    }
}

/// Largest context (rounded down to a multiple of 256, at least 128 tokens
/// below `max_context`) whose estimate fits, or `None` if even 128 does not.
pub fn max_fitting_context(input: &PeakMemoryInput, max_context: u64) -> Option<u64> {
    let fits = |ctx: u64| {
        let mut probe = input.clone();
        probe.context_len = ctx;
        probe.gpu = None;
        estimate_peak_memory(&probe).fits
    };
    let floor = 128.min(max_context.max(1));
    if !fits(floor) {
        return None;
    }
    // Memory is monotonic in context, so binary search.
    let (mut lo, mut hi) = (floor, max_context.max(floor));
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if fits(mid) {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    Some(if lo >= 256 { lo - lo % 256 } else { lo })
}

/// [`format_bytes`] for `u64` values that may not fit a 32-bit `usize`.
pub fn format_bytes_u64(bytes: u64) -> String {
    const GIB: u64 = 1 << 30;
    if bytes >= GIB {
        format!("{:.1}GB", bytes as f64 / GIB as f64)
    } else {
        format_bytes(bytes as usize)
    }
}

/// Format bytes as a human-readable string.
pub fn format_bytes(bytes: usize) -> String {
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.1}GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    } else if bytes >= 1024 * 1024 {
        format!("{:.0}MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.0}KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes}B")
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Architecture;

    fn small_model() -> ModelConfig {
        ModelConfig {
            architecture: Architecture::Llama,
            vocab_size: 32000,
            hidden_dim: 2048,
            intermediate_dim: 5504,
            num_layers: 22,
            num_heads: 32,
            num_kv_heads: 4,
            head_dim: 64,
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
        }
    }

    #[test]
    fn test_plan_fits_native() {
        let config = small_model();
        let plan = plan_memory(&config, 4.0, 2048, &MemoryBudget::native());
        assert!(plan.fits);
        assert!(plan.total_bytes > 0);
    }

    #[test]
    fn test_plan_fits_browser() {
        let config = small_model();
        let plan = plan_memory(&config, 4.0, 2048, &MemoryBudget::browser());
        // Small model at Q4 should fit in browser
        assert!(plan.fits);
    }

    #[test]
    fn test_plan_too_large_for_mobile() {
        let mut config = small_model();
        config.hidden_dim = 8192;
        config.num_layers = 80;
        config.intermediate_dim = 28672;
        // This is roughly a 70B model - won't fit in mobile
        let plan = plan_memory(&config, 4.0, 2048, &MemoryBudget::mobile());
        assert!(!plan.fits);
        // Sizes past 4 GiB must not wrap on 32-bit targets such as wasm32.
        assert!(!can_run(&config, 4.0, &MemoryBudget::browser()));
        for bits in [2.0, 8.0, 32.0] {
            assert!(!plan_memory(&config, bits, 2048, &MemoryBudget::browser()).fits);
        }
    }

    #[test]
    fn test_recommended_context() {
        let mut config = small_model();
        config.hidden_dim = 4096;
        config.num_layers = 32;
        // Force tight budget
        let tight_budget = MemoryBudget {
            total_bytes: 800 * 1024 * 1024, // 800MB
            gpu_bytes: 512 * 1024 * 1024,
            label: "tight".into(),
        };
        let plan = plan_memory(&config, 4.0, 8192, &tight_budget);
        if !plan.fits {
            assert!(plan.recommended_context < 8192);
            assert!(plan.recommended_context >= 128);
        }
    }

    #[test]
    fn test_can_run() {
        let config = small_model();
        assert!(can_run(&config, 4.0, &MemoryBudget::browser()));
        assert!(can_run(&config, 4.0, &MemoryBudget::native()));
    }

    #[test]
    fn test_format_bytes() {
        assert_eq!(format_bytes(512), "512B");
        assert_eq!(format_bytes(1024), "1KB");
        assert_eq!(format_bytes(1536 * 1024), "2MB");
        assert_eq!(format_bytes(500 * 1024 * 1024), "500MB");
        assert_eq!(format_bytes(2 * 1024 * 1024 * 1024), "2.0GB");
    }

    #[test]
    fn test_can_run_false_on_mobile() {
        // small_model at q8 ≈ 1.08GB > 1GB mobile budget
        let config = small_model();
        assert!(!can_run(&config, 8.0, &MemoryBudget::mobile()));
    }

    #[test]
    fn test_format_bytes_zero() {
        assert_eq!(format_bytes(0), "0B");
    }

    #[test]
    fn test_format_bytes_boundaries() {
        // Just below 1KB → still bytes
        assert_eq!(format_bytes(1023), "1023B");
        // Just above 1KB → KB
        assert_eq!(format_bytes(1025), "1KB");
        // Just below 1MB → KB
        assert_eq!(format_bytes(1024 * 1024 - 1), "1024KB");
    }

    #[test]
    fn test_memory_budget_browser_fields() {
        let b = MemoryBudget::browser();
        assert_eq!(b.total_bytes, 2 * 1024 * 1024 * 1024);
        assert_eq!(b.gpu_bytes, 1536 * 1024 * 1024);
        assert_eq!(b.label, "Browser (Chrome)");
    }

    #[test]
    fn test_plan_activation_bytes_positive() {
        let config = small_model();
        let plan = plan_memory(&config, 4.0, 512, &MemoryBudget::native());
        assert!(
            plan.activation_bytes > 0,
            "activation_bytes should be positive: {}",
            plan.activation_bytes
        );
    }

    #[test]
    fn test_plan_recommend_lower_quant() {
        // small_model at 16-bit (~2.2GB) exceeds the 1GB mobile budget;
        // find_min_quant should find a lower bit width (2.0 bits → ~270MB fits)
        let config = small_model();
        let plan = plan_memory(&config, 16.0, 2048, &MemoryBudget::mobile());
        assert!(!plan.fits, "small model at f16 should not fit in mobile");
        assert!(
            plan.recommended_quant_bits < 16.0,
            "expected a lower quant recommendation, got {}",
            plan.recommended_quant_bits
        );
    }

    #[test]
    fn test_memory_budget_mobile_fields() {
        let b = MemoryBudget::mobile();
        assert_eq!(b.total_bytes, 1024 * 1024 * 1024);
        assert_eq!(b.gpu_bytes, 512 * 1024 * 1024);
        assert_eq!(b.label, "Mobile Browser");
    }

    #[test]
    fn test_memory_budget_clone() {
        let b = MemoryBudget::browser();
        let c = b.clone();
        assert_eq!(b.total_bytes, c.total_bytes);
        assert_eq!(b.gpu_bytes, c.gpu_bytes);
        assert_eq!(b.label, c.label);
    }

    #[test]
    fn test_plan_zero_context_kv_is_zero() {
        // With context_len=0, kv_cache_bytes must be 0
        let config = small_model();
        let plan = plan_memory(&config, 4.0, 0, &MemoryBudget::native());
        assert_eq!(plan.kv_cache_bytes, 0, "zero context → zero KV cache");
    }

    #[test]
    fn test_can_run_false_on_one_byte_budget() {
        // A 1-byte budget must reject any non-trivial model
        let config = small_model();
        let tiny_budget = MemoryBudget {
            total_bytes: 1,
            gpu_bytes: 1,
            label: "1B".into(),
        };
        assert!(!can_run(&config, 4.0, &tiny_budget));
    }

    #[test]
    fn test_format_bytes_exact_mb() {
        // Exactly 1 MiB → "1MB"
        assert_eq!(format_bytes(1024 * 1024), "1MB");
        // Exactly 1 GiB → "1.0GB"
        assert_eq!(format_bytes(1024 * 1024 * 1024), "1.0GB");
    }
    fn peak_input() -> PeakMemoryInput {
        PeakMemoryInput {
            file_bytes: 100 << 20,
            resident_raw_bytes: 80 << 20,
            resident_f32_bytes: 40 << 20,
            load_bytes: 100 << 20,
            shape: ModelShape {
                num_layers: 30,
                num_heads: 9,
                num_kv_heads: 3,
                head_dim: 64,
                hidden_dim: 576,
                intermediate_dim: 1536,
                vocab_size: 49152,
            },
            context_len: 8192,
            kv_dtype: KvDtype::F32,
            staging_copies: 1,
            budget_bytes: 2 << 30,
            wasm_limit_bytes: 4 << 30,
            gpu: None,
        }
    }

    #[test]
    fn peak_estimate_counts_kv_dtype_and_staging() {
        let input = peak_input();
        let est = estimate_peak_memory(&input);
        // 30 layers * 2 * 3 heads * 64 * 8192 tokens * 4 bytes
        assert_eq!(est.kv_cache_bytes, 30 * 2 * 3 * 64 * 8192 * 4);
        assert_eq!(est.weights_bytes, 120 << 20);
        assert_eq!(
            est.wasm_peak_bytes,
            (100 << 20) + (120 << 20) + est.kv_cache_bytes + est.activation_bytes
        );
        assert_eq!(est.peak_bytes, (100 << 20) + est.wasm_peak_bytes);
        assert!(est.fits);
        assert!(!est.assumptions.is_empty());

        let f16 = estimate_peak_memory(&PeakMemoryInput {
            kv_dtype: KvDtype::F16,
            ..input.clone()
        });
        assert_eq!(f16.kv_cache_bytes * 2, est.kv_cache_bytes);
        let q8 = estimate_peak_memory(&PeakMemoryInput {
            kv_dtype: KvDtype::Q8_0,
            ..input
        });
        assert!(q8.kv_cache_bytes < f16.kv_cache_bytes);
    }

    #[test]
    fn peak_estimate_respects_wasm_limit_and_budget() {
        let mut input = peak_input();
        input.wasm_limit_bytes = 200 << 20;
        assert!(!estimate_peak_memory(&input).fits);
        let mut input = peak_input();
        input.budget_bytes = 300 << 20;
        assert!(!estimate_peak_memory(&input).fits);
    }

    #[test]
    fn peak_estimate_saturates_instead_of_overflowing() {
        let mut input = peak_input();
        input.file_bytes = u64::MAX;
        input.context_len = u64::MAX;
        input.shape.num_layers = u64::MAX;
        let est = estimate_peak_memory(&input);
        assert_eq!(est.peak_bytes, u64::MAX);
        assert!(!est.fits);
        assert_eq!(max_fitting_context(&input, u64::MAX), None);
    }

    #[test]
    fn gpu_plan_checks_binding_limit() {
        let mut input = peak_input();
        input.gpu = Some(GpuPlanInput {
            upload_bytes: 80 << 20,
            largest_buffer_bytes: 200 << 20,
            max_binding_bytes: 128 << 20,
            max_buffer_bytes: 256 << 20,
            budget_bytes: None,
        });
        assert_eq!(estimate_peak_memory(&input).gpu_fits, Some(false));
        if let Some(gpu) = input.gpu.as_mut() {
            gpu.largest_buffer_bytes = 64 << 20;
        }
        assert_eq!(estimate_peak_memory(&input).gpu_fits, Some(true));
    }

    #[test]
    fn max_fitting_context_shrinks_to_budget() {
        let mut input = peak_input();
        input.budget_bytes = 400 << 20;
        assert!(!estimate_peak_memory(&input).fits);
        let ctx = max_fitting_context(&input, 8192).expect("some context fits");
        assert!((128..8192).contains(&ctx));
        assert_eq!(ctx % 256, 0);
        input.context_len = ctx;
        assert!(estimate_peak_memory(&input).fits);
        input.context_len = ctx + 512;
        assert!(!estimate_peak_memory(&input).fits);
    }
}
