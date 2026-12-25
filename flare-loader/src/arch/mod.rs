//! Loaders for models with their own graph ([`flare_core::arch::ArchGraph`]).
//!
//! Each model has a submodule with the three functions used here. Files are
//! untrusted: `config` must check every tensor name, shape and format, so that
//! `assemble` and the graph can rely on them.
//!
//! Gemma 4 has tables too large to copy or decode, so it is only built from a
//! complete, usually memory-mapped file ([`load_mapped`]).

use std::collections::{HashMap, HashSet};

use flare_core::config::ModelConfig;
use flare_core::model::{ByteSource, ModelWeights, RawWeight};
use flare_core::tensor::Tensor;

use crate::gguf::{GgufError, GgufFile};

pub(crate) mod gemma4;

/// Build a model directly from the complete file; `None` for every other model.
pub(crate) fn load_mapped(
    gguf: &GgufFile,
    source: &ByteSource,
) -> Result<Option<ModelWeights>, GgufError> {
    match gguf.architecture() {
        Some(gemma4::ARCHITECTURE) => gemma4::load_mapped(gguf, source.clone()).map(Some),
        _ => Ok(None),
    }
}

/// Fail before reading tensors one by one if the model needs [`load_mapped`].
pub(crate) fn check_streamable(gguf: &GgufFile) -> Result<(), GgufError> {
    match gguf.architecture() {
        Some(gemma4::ARCHITECTURE) => Err(GgufError::UnsupportedArchitecture(
            "gemma4 without a memory-mapped file (it runs only in the native engine)".into(),
        )),
        _ => Ok(()),
    }
}

/// Validated configuration, or `None` when `gguf` uses the shared graph (or an
/// unknown architecture).
pub(crate) fn config(gguf: &GgufFile) -> Result<Option<ModelConfig>, GgufError> {
    // Add an arm per model: `Some("name") => name::config(gguf).map(Some)`.
    match gguf.architecture() {
        Some(gemma4::ARCHITECTURE) => gemma4::config(gguf).map(Some),
        _ => Ok(None),
    }
}

/// Names of the tensors to keep packed, or `None` for the shared graph. Every
/// name must satisfy [`crate::gguf::can_pack_for_cpu`]; all others are decoded
/// to f32. An empty set loads the whole model as f32.
pub(crate) fn packed_tensors(gguf: &GgufFile) -> Result<Option<HashSet<String>>, GgufError> {
    check_streamable(gguf)?;
    #[allow(clippy::match_single_binding)]
    match gguf.architecture() {
        _ => Ok(None),
    }
}

/// Build the graph from loaded tensors and wrap it with
/// [`ModelWeights::from_graph`]; `None` for the shared graph. Packed tensors
/// are in `packed`, with an empty placeholder of the right shape in `dense`.
pub(crate) fn assemble(
    gguf: &GgufFile,
    _dense: &mut HashMap<String, Tensor>,
    _packed: &mut HashMap<String, RawWeight>,
) -> Result<Option<ModelWeights>, GgufError> {
    check_streamable(gguf)?;
    #[allow(clippy::match_single_binding)]
    match gguf.architecture() {
        _ => Ok(None),
    }
}
