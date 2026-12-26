//! Hook for models that do not run on the shared Llama-style layer graph.
//!
//! Such a model lives in its own submodule and implements [`ArchGraph`]. It
//! owns its weights and all of its state (K/V, recurrent or convolution
//! state). [`crate::model::Model`] keeps the position and the processed tokens,
//! and routes every full forward pass to the graph, so generation, context
//! reuse and the browser SDK work without knowing the architecture.
//!
//! These models run on the CPU, and on a GPU when the graph describes itself
//! with [`ArchGraph::gpu_graph`]; otherwise [`crate::model::Model::set_backend`]
//! keeps the CPU backend. Layer skipping is unavailable and LoRA adapters are
//! refused.

pub mod gemma4;
pub mod gpu;
pub mod lfm3;
pub mod nanbeige;
pub mod qwen35;

use crate::error::ModelError;

/// A complete model graph: embedding to logits, plus its state.
pub trait ArchGraph: Send + Sync {
    /// Allocate state for `max_seq_len` positions. `Model::new` calls this once,
    /// before any other method.
    fn allocate(&mut self, max_seq_len: usize);

    /// Process `tokens`, a non-empty chunk that starts at position `start`, and
    /// return the last token's logits (one per vocabulary entry).
    ///
    /// `start` is 0 only after `allocate`, `reset` or `keep_prefix(0)`;
    /// otherwise the chunk continues from the previous one. Splitting a prompt
    /// differently must not change the result beyond rounding. Once a
    /// conversation is longer than `max_seq_len`, attention drops the oldest
    /// position for each new one.
    ///
    /// Validate weights and shapes while loading. Only weights that stay in a
    /// file can still fail here: see [`Self::take_error`].
    fn forward(&mut self, tokens: &[u32], start: usize) -> Vec<f32>;

    /// Why the last [`Self::forward`] failed. Its logits are then meaningless
    /// and [`crate::model::Model`] resets the graph.
    fn take_error(&mut self) -> Option<ModelError> {
        None
    }

    /// Forget all processed tokens.
    fn reset(&mut self);

    /// Shorten the context to its first `len` tokens, or to fewer when the state
    /// cannot be rolled back that far, and return the length really kept.
    ///
    /// `len` never exceeds the current length. Keeping the current length must
    /// succeed; a graph with recurrent state may return 0 for anything shorter.
    fn keep_prefix(&mut self, len: usize) -> usize;

    /// Bytes of state currently allocated.
    fn state_bytes(&self) -> u64;

    /// The same graph for a GPU backend, which then keeps the state; `None`
    /// when the model runs on the CPU only. Called after `allocate`.
    fn gpu_graph(&self) -> Option<gpu::GpuGraph<'_>> {
        None
    }

    /// Input rows of the GPU graph, usually the token embeddings. Required with
    /// [`Self::gpu_graph`].
    ///
    /// # Errors
    /// [`ModelError::WeightRead`] if weights that stay in a file cannot be read.
    fn gpu_input(&self, _tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        Ok(Vec::new())
    }
}

#[cfg(test)]
mod tests;
