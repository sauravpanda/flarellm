//! Loaders for models with their own graph ([`flare_core::arch::ArchGraph`]).
//!
//! Each model has a submodule with the three functions used here. Files are
//! untrusted: `config` must check every tensor name, shape and format, so that
//! `assemble` and the graph can rely on them.
//!
//! Gemma 4 has a table too large to copy or decode. It is built from a complete,
//! usually memory-mapped file ([`load_mapped`]), or from tensors loaded one at a
//! time while that table stays in the file ([`assemble_file_backed`]).

use std::collections::{HashMap, HashSet};
use std::io::{Read, Seek, SeekFrom};

use flare_core::config::ModelConfig;
use flare_core::model::{ByteSource, ModelWeights, RawWeight};
use flare_core::tensor::Tensor;

use crate::gguf::{GgufError, GgufFile, TensorInfo};
use crate::weights::FileReader;

pub(crate) mod gemma4;
mod lfm3;
pub(crate) mod nanbeige;
pub(crate) mod nanbeige_tokenizer;
mod qwen35;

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

/// Fail before reading tensors one by one if some must stay in the file, which
/// only [`load_mapped`] and [`assemble_file_backed`] allow.
pub(crate) fn check_streamable(gguf: &GgufFile) -> Result<(), GgufError> {
    match gguf.architecture() {
        Some(gemma4::ARCHITECTURE) => Err(GgufError::UnsupportedArchitecture(
            "gemma4 without a memory-mapped or stored file to read its per-layer table from".into(),
        )),
        _ => Ok(()),
    }
}

/// The tensor to leave in the file for [`assemble_file_backed`], if any.
pub(crate) fn file_backed_tensor(gguf: &GgufFile) -> Option<&TensorInfo> {
    match gguf.architecture() {
        Some(gemma4::ARCHITECTURE) => gemma4::file_backed_tensor(gguf),
        _ => None,
    }
}

/// Fail before reading tensors one by one if [`assemble_file_backed`] would
/// refuse the file.
pub(crate) fn check_streamed_layout(gguf: &GgufFile) -> Result<(), GgufError> {
    match gguf.architecture() {
        Some(gemma4::ARCHITECTURE) => gemma4::check_streamed_layout(gguf),
        _ => Ok(()),
    }
}

/// [`assemble`] for a model with a [`file_backed_tensor`], whose rows `read`
/// fetches; `None` for every other model.
pub(crate) fn assemble_file_backed(
    gguf: &GgufFile,
    dense: &mut HashMap<String, Tensor>,
    packed: &mut HashMap<String, RawWeight>,
    read: FileReader,
) -> Result<Option<ModelWeights>, GgufError> {
    match gguf.architecture() {
        Some(gemma4::ARCHITECTURE) => {
            gemma4::assemble_file_backed(gguf, dense, packed, read).map(Some)
        }
        _ => Ok(None),
    }
}

/// Validated configuration, or `None` when `gguf` uses the shared graph (or an
/// unknown architecture).
pub(crate) fn config(gguf: &GgufFile) -> Result<Option<ModelConfig>, GgufError> {
    // Add an arm per model: `Some("name") => name::config(gguf).map(Some)`.
    match gguf.architecture() {
        Some(gemma4::ARCHITECTURE) => gemma4::config(gguf).map(Some),
        Some(lfm3::ARCHITECTURE) => lfm3::config(gguf).map(Some),
        Some(nanbeige::ARCHITECTURE) => nanbeige::config(gguf).map(Some),
        Some(qwen35::ARCHITECTURE) => qwen35::config(gguf).map(Some),
        _ => Ok(None),
    }
}

/// Bytes of state a graph keeps after `tokens` tokens, or `None` for the shared
/// graph, whose K/V size follows from its configuration.
pub(crate) fn state_bytes(gguf: &GgufFile, tokens: u64) -> Result<Option<u64>, GgufError> {
    match gguf.architecture() {
        Some(gemma4::ARCHITECTURE) => gemma4::state_bytes(gguf, tokens).map(Some),
        Some(lfm3::ARCHITECTURE) => lfm3::state_bytes(gguf, tokens).map(Some),
        Some(nanbeige::ARCHITECTURE) => nanbeige::state_bytes(gguf, tokens).map(Some),
        Some(qwen35::ARCHITECTURE) => qwen35::state_bytes(gguf, tokens).map(Some),
        _ => Ok(None),
    }
}

/// Whether the graph can run on WebGPU ([`flare_core::arch::ArchGraph::gpu_graph`]).
pub(crate) fn supports_webgpu(gguf: &GgufFile) -> bool {
    matches!(
        gguf.architecture(),
        Some(
            gemma4::ARCHITECTURE
                | lfm3::ARCHITECTURE
                | nanbeige::ARCHITECTURE
                | qwen35::ARCHITECTURE
        )
    )
}

/// Whether the file has this tensor but the graph does not run it.
pub(crate) fn is_unused(gguf: &GgufFile, name: &str) -> bool {
    gguf.architecture() == Some(qwen35::ARCHITECTURE) && qwen35::is_mtp(gguf, name)
}

/// Names of the tensors to keep packed, or `None` for the shared graph. Every
/// name must satisfy [`crate::gguf::can_pack_for_cpu`]; all others are decoded
/// to f32. An empty set loads the whole model as f32.
pub(crate) fn packed_tensors(gguf: &GgufFile) -> Result<Option<HashSet<String>>, GgufError> {
    match gguf.architecture() {
        Some(gemma4::ARCHITECTURE) => gemma4::packed_tensors(gguf).map(Some),
        Some(lfm3::ARCHITECTURE) => lfm3::packed_tensors(gguf).map(Some),
        Some(nanbeige::ARCHITECTURE) => nanbeige::packed_tensors(gguf).map(Some),
        Some(qwen35::ARCHITECTURE) => Ok(Some(qwen35::packed_tensors(gguf))),
        _ => Ok(None),
    }
}

/// Load a model with its own graph from a seekable file, keeping packed tensors
/// packed; `None` for the shared graph.
pub(crate) fn load<R: Read + Seek>(
    gguf: &GgufFile,
    reader: &mut R,
) -> Result<Option<ModelWeights>, GgufError> {
    check_streamable(gguf)?;
    let Some(packed) = packed_tensors(gguf)? else {
        return Ok(None);
    };
    // Before allocating: sizes in a damaged header can be enormous.
    let end = reader.seek(SeekFrom::End(0))?;
    for info in &gguf.tensors {
        gguf.tensor_data_offset
            .checked_add(info.offset)
            .and_then(|start| start.checked_add(info.byte_size()))
            .filter(|&stop| stop <= end)
            .ok_or_else(|| {
                GgufError::InvalidFormat(format!("tensor {} lies outside the file", info.name))
            })?;
    }
    let (mut dense, mut raw) = gguf.load_all_tensors_with_raw_skipping_f32(reader, &packed)?;
    assemble(gguf, &mut dense, &mut raw)
}

/// Build the graph from loaded tensors and wrap it with
/// [`ModelWeights::from_graph`]; `None` for the shared graph. Packed tensors
/// are in `packed`, with an empty placeholder of the right shape in `dense`.
pub(crate) fn assemble(
    gguf: &GgufFile,
    dense: &mut HashMap<String, Tensor>,
    packed: &mut HashMap<String, RawWeight>,
) -> Result<Option<ModelWeights>, GgufError> {
    check_streamable(gguf)?;
    match gguf.architecture() {
        Some(lfm3::ARCHITECTURE) => lfm3::assemble(gguf, dense, packed).map(Some),
        Some(nanbeige::ARCHITECTURE) => nanbeige::assemble(gguf, dense, packed).map(Some),
        Some(qwen35::ARCHITECTURE) => qwen35::assemble(gguf, dense, packed).map(Some),
        _ => Ok(None),
    }
}
