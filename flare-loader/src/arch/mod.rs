//! Loaders for models with their own graph ([`flare_core::arch::ArchGraph`]).
//!
//! Each model has a submodule with the three functions used here. Files are
//! untrusted: `config` must check every tensor name, shape and format, so that
//! `assemble` and the graph can rely on them.

mod qwen35;

use std::collections::{HashMap, HashSet};

use flare_core::config::ModelConfig;
use flare_core::model::{ModelWeights, RawWeight};
use flare_core::tensor::Tensor;

use crate::gguf::{GgufError, GgufFile};

/// Validated configuration, or `None` when `gguf` uses the shared graph (or an
/// unknown architecture).
pub(crate) fn config(gguf: &GgufFile) -> Result<Option<ModelConfig>, GgufError> {
    // Add an arm per model: `Some("name") => name::config(gguf).map(Some)`.
    match gguf.architecture() {
        Some(qwen35::ARCHITECTURE) => qwen35::config(gguf).map(Some),
        _ => Ok(None),
    }
}

/// Names of the tensors to keep packed, or `None` for the shared graph. Every
/// name must satisfy [`crate::gguf::can_pack_for_cpu`]; all others are decoded
/// to f32. An empty set loads the whole model as f32.
pub(crate) fn packed_tensors(gguf: &GgufFile) -> Result<Option<HashSet<String>>, GgufError> {
    match gguf.architecture() {
        Some(qwen35::ARCHITECTURE) => Ok(Some(qwen35::packed_tensors(gguf))),
        _ => Ok(None),
    }
}

/// What a model with its own graph keeps in memory for its context.
pub(crate) struct StateSize {
    /// Layers that store keys and values for every token.
    pub kv_layers: u64,
    /// State that does not grow with the context.
    pub fixed_bytes: u64,
}

/// Context state, or `None` for the shared graph.
pub(crate) fn state_size(gguf: &GgufFile) -> Result<Option<StateSize>, GgufError> {
    match gguf.architecture() {
        Some(qwen35::ARCHITECTURE) => qwen35::state_size(gguf).map(Some),
        _ => Ok(None),
    }
}

/// Build the graph from loaded tensors and wrap it with
/// [`ModelWeights::from_graph`]; `None` for the shared graph. Packed tensors
/// are in `packed`, with an empty placeholder of the right shape in `dense`.
pub(crate) fn assemble(
    gguf: &GgufFile,
    dense: &mut HashMap<String, Tensor>,
    packed: &mut HashMap<String, RawWeight>,
) -> Result<Option<ModelWeights>, GgufError> {
    match gguf.architecture() {
        Some(qwen35::ARCHITECTURE) => qwen35::assemble(gguf, dense, packed).map(Some),
        _ => Ok(None),
    }
}
