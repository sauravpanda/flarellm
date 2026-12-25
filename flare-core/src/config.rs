use serde::{Deserialize, Serialize};

/// Model architecture configuration parsed from GGUF metadata or config.json.
///
/// # Examples
///
/// ```
/// use flare_core::config::{ModelConfig, Architecture};
///
/// let cfg = ModelConfig::default();
/// assert_eq!(cfg.architecture, Architecture::Llama);
/// assert_eq!(cfg.num_heads, 32);
/// assert!(cfg.vocab_size > 0);
/// assert!(cfg.rope_theta > 0.0);
/// ```
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub architecture: Architecture,
    pub vocab_size: usize,
    pub hidden_dim: usize,
    pub intermediate_dim: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    /// Attention logit soft-cap for Gemma 2 (`tanh(score / cap) * cap`).
    /// Zero means no capping (Llama, Qwen, Mistral, Phi-3).
    #[serde(default)]
    pub attn_logit_softcap: f32,
    /// Final logit soft-cap for Gemma 2.
    /// Zero means no capping.
    #[serde(default)]
    pub final_logit_softcap: f32,
    /// KV cache quantization bits.  Default is 32 (full f32 precision).
    /// Set to 2 to enable KIVI-style 2-bit quantization for ~8x memory savings.
    #[serde(default = "default_kv_cache_bits")]
    pub kv_cache_bits: u8,
    /// Whether this model uses Mixture-of-Experts (MoE) architecture.
    /// When true, the FFN block uses a gating router to select a subset of
    /// experts per token instead of a single shared FFN.
    #[serde(default)]
    pub moe: bool,
    /// Total number of experts per MoE layer (e.g., 8 for Mixtral).
    /// Only meaningful when `moe` is true.
    #[serde(default)]
    pub num_experts: usize,
    /// Number of experts activated per token (e.g., 2 for Mixtral).
    /// Only meaningful when `moe` is true.
    #[serde(default)]
    pub num_experts_per_token: usize,
    /// Attention score multiplier replacing the default `1 / sqrt(head_dim)`
    /// (Granite's `attention_multiplier`). `None` keeps the default.
    #[serde(default)]
    pub attention_scale: Option<f32>,
}

fn default_kv_cache_bits() -> u8 {
    32
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Architecture {
    Llama,
    Qwen2,
    /// Dense Qwen3 with per-head Q/K RMSNorm and independent head dimensions.
    Qwen3,
    /// Qwen3.5 text models: Gated DeltaNet layers with full attention in between
    /// ([`crate::arch::qwen35`]).
    Qwen35,
    Mistral,
    /// Phi-3 / Phi-3.5 mini — forward pass identical to Llama, different chat template.
    Phi3,
    /// Gemma 2 — post-norms, logit soft-capping, GELU activation, alternating attention.
    Gemma2,
    /// Dense IBM Granite (e.g. Granite 4.2): the Llama graph with a custom
    /// attention scale. Embedding/residual/logit multipliers other than 1 are
    /// rejected at load time.
    Granite,
    /// Gemma 4 dense text models, on their own graph ([`crate::arch::gemma4`]).
    Gemma4,
    /// Liquid LFM3 text models: short convolutions plus full and sliding-window
    /// attention, on their own graph ([`crate::arch::lfm3`]).
    Lfm3,
    /// Nanbeige 4.x, whose layers run more than once
    /// ([`crate::arch::nanbeige`]).
    Nanbeige,
}

impl ModelConfig {
    /// The end-of-text token that official Qwen3 and Qwen3.5 configurations use
    /// besides the end-of-turn token named in GGUF files.
    pub fn secondary_eos_token(&self) -> Option<u32> {
        match self.architecture {
            Architecture::Qwen3 => Some(151643),
            Architecture::Qwen35 => Some(248044),
            _ => None,
        }
    }

    /// Recognize the configured EOS plus [`Self::secondary_eos_token`]. Gemma 4
    /// files name one of three end tokens.
    pub fn is_eos_token(&self, token: u32, configured_eos: Option<u32>) -> bool {
        configured_eos == Some(token)
            || self.secondary_eos_token() == Some(token)
            || (self.architecture == Architecture::Gemma4
                && crate::arch::gemma4::GEMMA4_END_TOKENS.contains(&token))
    }

    /// Factor applied to query vectors so that the standard
    /// `1 / sqrt(head_dim)` attention kernels compute `attention_scale`.
    /// RoPE is linear, so scaling before or after it is equivalent.
    /// Returns `None` when the default scale is used.
    pub fn query_scale(&self) -> Option<f32> {
        self.attention_scale
            .map(|scale| scale * (self.head_dim as f32).sqrt())
    }

    /// Estimate total memory needed for model weights at a given quantization.
    ///
    /// Saturates at `usize::MAX`, which a large model reaches on wasm32.
    pub fn estimate_weight_memory(&self, bits_per_weight: f32) -> usize {
        // Float-to-integer casts saturate.
        (self.param_count_wide() as f64 * bits_per_weight as f64 / 8.0) as usize
    }

    /// Estimate total parameter count, saturating at `usize::MAX`.
    pub fn estimate_param_count(&self) -> usize {
        usize::try_from(self.param_count_wide()).unwrap_or(usize::MAX)
    }

    /// Parameter count in 128 bits: models above 4 billion parameters overflow
    /// a 32-bit `usize`.
    fn param_count_wide(&self) -> u128 {
        let [vocab, hidden, intermediate, layers, heads, kv_heads, head_dim, experts] = [
            self.vocab_size,
            self.hidden_dim,
            self.intermediate_dim,
            self.num_layers,
            self.num_heads,
            self.num_kv_heads,
            self.head_dim,
            self.num_experts,
        ]
        .map(|v| v as u128);
        let embed = vocab * hidden;
        let per_layer = {
            let attn_qkv = hidden * (heads + 2 * kv_heads) * head_dim;
            let attn_out = heads * head_dim * hidden;
            let ffn_per_expert = 3 * hidden * intermediate; // gate + up + down
            let ffn = if self.moe {
                // MoE: router + num_experts * expert FFN
                hidden * experts + experts * ffn_per_expert
            } else {
                ffn_per_expert
            };
            let norms = 2 * hidden;
            attn_qkv + attn_out + ffn + norms
        };
        let output_head = vocab * hidden;
        embed + layers * per_layer + output_head
    }

    /// Estimate KV cache memory for a given sequence length and quantization
    /// bits, saturating at `usize::MAX`.
    pub fn estimate_kv_cache_memory(&self, seq_len: usize, bits_per_value: f32) -> usize {
        let [seq_len, kv_heads, head_dim, layers] =
            [seq_len, self.num_kv_heads, self.head_dim, self.num_layers].map(|v| v as u128);
        let total_elements = layers * 2 * seq_len * kv_heads * head_dim;
        (total_elements as f64 * bits_per_value as f64 / 8.0) as usize
    }
}

impl Default for ModelConfig {
    fn default() -> Self {
        // Roughly Llama-3.2-1B dimensions
        Self {
            architecture: Architecture::Llama,
            vocab_size: 128256,
            hidden_dim: 2048,
            intermediate_dim: 8192,
            num_layers: 16,
            num_heads: 32,
            num_kv_heads: 8,
            head_dim: 64,
            max_seq_len: 2048,
            rope_theta: 500000.0,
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
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_config() -> ModelConfig {
        // vocab=100 hidden=4 intermediate=8 layers=1 heads=2 kv_heads=1 head_dim=2
        // embed=400 per_layer=152 output=400 → total=952
        ModelConfig {
            architecture: Architecture::Llama,
            vocab_size: 100,
            hidden_dim: 4,
            intermediate_dim: 8,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 2,
            max_seq_len: 128,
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
    fn qwen3_stops_on_both_official_eos_tokens() {
        let config = ModelConfig {
            architecture: Architecture::Qwen3,
            ..ModelConfig::default()
        };
        assert!(config.is_eos_token(151645, Some(151645)));
        assert!(config.is_eos_token(151643, Some(151645)));
        assert!(!config.is_eos_token(151644, Some(151645)));
        assert!(!ModelConfig::default().is_eos_token(151643, Some(2)));

        let config = ModelConfig {
            architecture: Architecture::Qwen35,
            ..ModelConfig::default()
        };
        assert!(config.is_eos_token(248046, Some(248046)));
        assert!(config.is_eos_token(248044, Some(248046)));
        assert!(!config.is_eos_token(151643, Some(248046)));
    }

    #[test]
    fn test_memory_estimates() {
        let config = ModelConfig::default();
        let weight_mem = config.estimate_weight_memory(4.0);
        // ~1B params at 4 bits = ~500MB
        assert!(weight_mem > 400_000_000);
        assert!(weight_mem < 800_000_000);
    }

    #[test]
    fn test_kv_cache_estimate() {
        let config = ModelConfig::default();
        let kv_mem = config.estimate_kv_cache_memory(2048, 8.0);
        // Should be in the tens of MB range
        assert!(kv_mem > 10_000_000);
        assert!(kv_mem < 200_000_000);
    }

    #[test]
    fn test_estimate_param_count_tiny_model() {
        // Manually computed: embed=400, per_layer=152, output=400 → 952
        // per_layer: attn_qkv=4*(2+2)*2=32, attn_out=2*2*4=16, ffn=3*4*8=96, norms=2*4=8
        let config = tiny_config();
        assert_eq!(config.estimate_param_count(), 952);
    }

    #[test]
    fn test_architecture_equality() {
        assert_eq!(Architecture::Llama, Architecture::Llama);
        assert_eq!(Architecture::Qwen2, Architecture::Qwen2);
        assert_eq!(Architecture::Mistral, Architecture::Mistral);
        assert_eq!(Architecture::Phi3, Architecture::Phi3);
        assert_eq!(Architecture::Gemma2, Architecture::Gemma2);
        assert_ne!(Architecture::Llama, Architecture::Gemma2);
    }

    #[test]
    fn test_architecture_clone() {
        let arch = Architecture::Phi3;
        let cloned = arch;
        assert_eq!(arch, cloned);
    }

    #[test]
    fn test_default_softcap_zero() {
        let config = ModelConfig::default();
        assert_eq!(config.attn_logit_softcap, 0.0);
        assert_eq!(config.final_logit_softcap, 0.0);
    }

    #[test]
    fn test_kv_cache_zero_seq_len() {
        let config = tiny_config();
        assert_eq!(config.estimate_kv_cache_memory(0, 8.0), 0);
    }

    #[test]
    fn test_kv_cache_one_token() {
        // layers=1, kv_heads=1, head_dim=2, seq_len=1, bits=8
        // kv_per_layer=2*1*1*2=4 elements, total=4, bytes=(4*8/8)=4
        let config = tiny_config();
        assert_eq!(config.estimate_kv_cache_memory(1, 8.0), 4);
    }

    #[test]
    fn test_weight_memory_scales_with_bits() {
        let config = tiny_config();
        let mem8 = config.estimate_weight_memory(8.0);
        let mem16 = config.estimate_weight_memory(16.0);
        // 16-bit should be exactly 2× 8-bit
        assert_eq!(mem16, mem8 * 2);
        // 8-bit should equal param count (1 byte per param)
        assert_eq!(mem8, config.estimate_param_count());
    }

    #[test]
    fn test_config_clone_is_equal() {
        let config = tiny_config();
        let cloned = config.clone();
        assert_eq!(cloned.vocab_size, config.vocab_size);
        assert_eq!(cloned.hidden_dim, config.hidden_dim);
        assert_eq!(cloned.num_layers, config.num_layers);
        assert_eq!(cloned.architecture, config.architecture);
        assert_eq!(cloned.max_seq_len, config.max_seq_len);
    }

    #[test]
    fn test_default_config_dimensions() {
        // Smoke-test that the Default impl reflects Llama-3.2-1B dimensions
        let config = ModelConfig::default();
        assert_eq!(config.hidden_dim, 2048);
        assert_eq!(config.num_layers, 16);
        assert_eq!(config.vocab_size, 128256);
        assert_eq!(config.architecture, Architecture::Llama);
    }

    #[test]
    fn test_estimate_param_count_two_layers() {
        // Same tiny_config but with 2 layers: params = embed + 2*per_layer + output
        let config = ModelConfig {
            num_layers: 2,
            ..tiny_config()
        };
        // per_layer = 152 (from tiny_config comment)
        let single = tiny_config().estimate_param_count();
        let per_layer = 152usize;
        let expected = single + per_layer; // +1 layer
        assert_eq!(config.estimate_param_count(), expected);
    }

    #[test]
    fn test_weight_memory_zero_bits() {
        // 0 bits_per_weight → 0 bytes regardless of param count
        let config = tiny_config();
        assert_eq!(config.estimate_weight_memory(0.0), 0);
    }

    #[test]
    fn test_kv_cache_scales_linearly_with_seq_len() {
        // Doubling seq_len must exactly double the KV cache estimate
        let config = tiny_config();
        let mem1 = config.estimate_kv_cache_memory(64, 8.0);
        let mem2 = config.estimate_kv_cache_memory(128, 8.0);
        assert_eq!(mem2, mem1 * 2, "KV cache should be proportional to seq_len");
    }

    #[test]
    fn test_moe_param_count_includes_experts() {
        let dense = tiny_config();
        let dense_params = dense.estimate_param_count();

        let mut moe = tiny_config();
        moe.moe = true;
        moe.num_experts = 4;
        moe.num_experts_per_token = 2;
        let moe_params = moe.estimate_param_count();

        // MoE should have more params: 4 expert FFNs + router vs 1 shared FFN
        assert!(
            moe_params > dense_params,
            "MoE params ({moe_params}) should exceed dense params ({dense_params})"
        );
        // Router params = hidden_dim * num_experts = 4 * 4 = 16
        // Dense FFN = 3 * hidden_dim * intermediate_dim = 3 * 4 * 8 = 96
        // MoE FFN = router + 4 * 96 = 16 + 384 = 400
        // Difference = 400 - 96 = 304
        assert_eq!(moe_params - dense_params, 304);
    }

    #[test]
    fn test_default_config_is_not_moe() {
        let config = ModelConfig::default();
        assert!(!config.moe);
        assert_eq!(config.num_experts, 0);
        assert_eq!(config.num_experts_per_token, 0);
    }
}
