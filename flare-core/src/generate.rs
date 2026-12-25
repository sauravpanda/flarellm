use std::collections::HashMap;

use crate::error::ModelError;
use crate::json_constraint::{ConstraintError, JsonConstraint};
use crate::model::Model;
use crate::sampling::{self, SamplingParams};

/// Maximum number of entries in the n-gram cache to prevent unbounded memory growth.
const NGRAM_CACHE_MAX_ENTRIES: usize = 10_000;

/// Maximum number of draft tokens to propose per speculation attempt.
const MAX_DRAFT_TOKENS: usize = 5;

/// N-gram sizes to record (2, 3, and 4-gram).
const NGRAM_SIZES: &[usize] = &[2, 3, 4];

/// Result of generating a single token.
pub struct GenerationStep {
    pub token_id: u32,
    pub logits: Vec<f32>,
}

/// Statistics for speculative decoding.
#[derive(Debug, Default, Clone)]
pub struct SpeculativeStats {
    /// Total number of speculation attempts.
    pub attempts: usize,
    /// Total number of draft tokens proposed across all attempts.
    pub drafted: usize,
    /// Total number of draft tokens accepted (verified correct).
    pub accepted: usize,
}

/// Cache of n-gram patterns seen during generation.
///
/// Maps an n-gram context (last N tokens) to the list of tokens that followed
/// that context during generation.  Used to propose draft tokens for
/// speculative decoding.
struct NgramCache {
    /// Maps context n-gram → list of next tokens seen after that n-gram.
    table: HashMap<Vec<u32>, Vec<u32>>,
    /// Total number of entries across all keys, used for eviction.
    total_entries: usize,
}

impl NgramCache {
    fn new() -> Self {
        Self {
            table: HashMap::new(),
            total_entries: 0,
        }
    }

    /// Record n-grams of all configured sizes from the token sequence.
    /// Call this after each new token is appended to the context.
    fn record(&mut self, tokens: &[u32]) {
        for &n in NGRAM_SIZES {
            // Need at least n tokens for the context and 1 for the next token.
            if tokens.len() < n + 1 {
                continue;
            }
            let start = tokens.len() - n - 1;
            let context = &tokens[start..start + n];
            let next_token = tokens[tokens.len() - 1];

            let entry = self.table.entry(context.to_vec()).or_default();
            entry.push(next_token);
            self.total_entries += 1;
        }

        // Evict if we exceed the maximum size.
        if self.total_entries > NGRAM_CACHE_MAX_ENTRIES {
            self.evict();
        }
    }

    /// Look up draft tokens for the given context suffix.
    /// Tries the longest n-gram first for better matches.
    fn lookup_drafts(&self, tokens: &[u32]) -> Vec<u32> {
        // Try longest n-gram first (4-gram, then 3-gram, then 2-gram).
        for &n in NGRAM_SIZES.iter().rev() {
            if tokens.len() < n {
                continue;
            }
            let context = &tokens[tokens.len() - n..];
            if let Some(continuations) = self.table.get(context) {
                // Return up to MAX_DRAFT_TOKENS from the most recent continuations.
                let start = continuations.len().saturating_sub(MAX_DRAFT_TOKENS);
                return continuations[start..].to_vec();
            }
        }
        Vec::new()
    }

    /// Evict entries to bring the cache below the maximum size.
    /// Uses a simple strategy: clear the entire table and reset.
    fn evict(&mut self) {
        // Keep only the most recent half by clearing old entries.
        // A simple but effective strategy: clear everything and rebuild
        // from subsequent tokens.  This avoids complex LRU overhead.
        self.table.clear();
        self.total_entries = 0;
    }
}

/// Autoregressive text generation loop.
pub struct Generator<'a> {
    model: &'a mut Model,
    params: SamplingParams,
    tokens: Vec<u32>,
    position: usize,
    /// Logits for a fully processed prompt, consumed by the next step.
    pending_logits: Option<Vec<f32>>,
    ngram_cache: NgramCache,
    speculative_stats: SpeculativeStats,
    /// Optional JSON-schema constraint applied before every sampling step.
    constraint: Option<JsonConstraint>,
    constraint_error: Option<ConstraintError>,
}

impl<'a> Generator<'a> {
    pub fn new(model: &'a mut Model, params: SamplingParams) -> Self {
        let position = model.kv_cache().position();
        Self {
            model,
            params,
            tokens: Vec::new(),
            position,
            pending_logits: None,
            ngram_cache: NgramCache::new(),
            speculative_stats: SpeculativeStats::default(),
            constraint: None,
            constraint_error: None,
        }
    }

    /// Constrain subsequent tokens to a JSON document matching a schema
    /// (see [`crate::json_constraint`]). Speculative decoding is disabled while
    /// a constraint is set; greedy, sampled and streaming steps share the
    /// same mask. Pass `None` to remove it.
    pub fn set_json_constraint(&mut self, constraint: Option<JsonConstraint>) {
        self.constraint = constraint;
        self.constraint_error = None;
    }

    /// The active constraint, e.g. to check [`JsonConstraint::is_complete`].
    pub fn json_constraint(&self) -> Option<&JsonConstraint> {
        self.constraint.as_ref()
    }

    /// The error that stopped constrained generation, if any.
    pub fn constraint_error(&self) -> Option<&ConstraintError> {
        self.constraint_error.as_ref()
    }

    /// Returns whether n-gram speculative decoding is active for the current params.
    fn is_speculative(&self) -> bool {
        self.params.speculative
            && self.params.temperature == 0.0
            && self.constraint.is_none()
            && !self.model.has_own_graph()
    }

    /// Returns whether self-speculative (layer-skipping) decoding is active.
    fn is_self_speculative(&self) -> bool {
        self.params.self_speculative
            && self.params.temperature == 0.0
            && self.constraint.is_none()
            && !self.model.has_own_graph()
    }

    /// Prefill: process the prompt as a batch, returning logits for the last token.
    ///
    /// Uses `Model::forward_prefill` which computes all Q/K/V projections
    /// in-order for the full sequence and does causal attention inline,
    /// then writes the entire K/V batch into the KV cache at once.
    /// The next `step` samples these logits without forwarding a token again.
    pub fn prefill(&mut self, prompt_tokens: &[u32]) -> Vec<f32> {
        if prompt_tokens.is_empty() {
            return Vec::new();
        }
        let output = self.model.forward_prefill(prompt_tokens);
        self.tokens.extend_from_slice(prompt_tokens);
        self.position += prompt_tokens.len();

        // Seed the n-gram cache from the prompt tokens.
        if self.is_speculative() {
            for i in 0..prompt_tokens.len() {
                let end = i + 1;
                if end <= self.tokens.len() {
                    // We record incrementally: for each token position in the
                    // prompt, treat the tokens up to that point as the context.
                    // But we only need the final few tokens for each n-gram size.
                }
            }
            // Record n-grams from the full prompt at once.
            self.record_prompt_ngrams();
        }

        let logits = output.data().to_vec();
        self.pending_logits = Some(logits.clone());
        logits
    }

    /// Like [`Self::prefill`], but processes the prompt `chunk_size` tokens at
    /// a time and calls `keep_going` before each chunk, so a long prompt can be
    /// abandoned. Returns `Ok(false)` when `keep_going` stopped it; reset the
    /// model before reusing it in that case.
    ///
    /// The prompt's logits stay pending, so `generate(&[], ...)` or `step`
    /// continues from here.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::ContextLengthExceeded`] when the prompt does not
    /// fit in the context after the tokens already cached.
    pub fn prefill_chunked(
        &mut self,
        prompt_tokens: &[u32],
        chunk_size: usize,
        mut keep_going: impl FnMut() -> bool,
    ) -> Result<bool, ModelError> {
        let mut logits = None;
        for chunk in prompt_tokens.chunks(chunk_size.max(1)) {
            if !keep_going() {
                return Ok(false);
            }
            logits = Some(self.model.forward_prefill_chunk(chunk)?);
            self.tokens.extend_from_slice(chunk);
            self.position += chunk.len();
        }
        if let Some(logits) = logits {
            self.pending_logits = Some(logits.data().to_vec());
            if self.is_speculative() {
                self.record_prompt_ngrams();
            }
        }
        Ok(true)
    }

    /// Like [`Self::prefill_chunked`] for a whole conversation: keeps the part
    /// of `prompt_tokens` the model has already processed (see
    /// [`Model::retain_kv_prefix`]) and prefills only the rest. Do not reset
    /// the model between turns, and pass the complete prompt every time.
    ///
    /// Returns the number of reused tokens, or `Ok(None)` when `keep_going`
    /// stopped it. The model needs no reset after stopping: what was processed
    /// can be reused by the next call.
    ///
    /// # Errors
    ///
    /// Returns [`ModelError::ContextLengthExceeded`] when the prompt does not
    /// fit in the context.
    pub fn prefill_reusing(
        &mut self,
        prompt_tokens: &[u32],
        chunk_size: usize,
        keep_going: impl FnMut() -> bool,
    ) -> Result<Option<usize>, ModelError> {
        let reused = self.model.retain_kv_prefix(prompt_tokens);
        self.tokens = prompt_tokens[..reused].to_vec();
        self.position = reused;
        self.pending_logits = None;
        self.ngram_cache = NgramCache::new();
        let finished = self.prefill_chunked(&prompt_tokens[reused..], chunk_size, keep_going)?;
        Ok(finished.then_some(reused))
    }

    /// Record n-grams from the entire current token sequence (used after prefill).
    fn record_prompt_ngrams(&mut self) {
        for &n in NGRAM_SIZES {
            if self.tokens.len() < n + 1 {
                continue;
            }
            for i in 0..=(self.tokens.len() - n - 1) {
                let context = self.tokens[i..i + n].to_vec();
                let next_token = self.tokens[i + n];
                let entry = self.ngram_cache.table.entry(context).or_default();
                entry.push(next_token);
                self.ngram_cache.total_entries += 1;
            }
        }
        if self.ngram_cache.total_entries > NGRAM_CACHE_MAX_ENTRIES {
            self.ngram_cache.evict();
        }
    }

    /// Generate a single next token, returning the token ID.
    /// Samples pending prefill logits first; otherwise forwards the last sampled
    /// token. Without a prompt, token 0 seeds the first forward pass.
    ///
    /// With a JSON constraint, a step that finds no valid token records
    /// [`Self::constraint_error`] and returns the constraint's first EOS id
    /// without adding it to the sequence; use [`Self::try_step`] to get the
    /// error directly.
    pub fn step(&mut self, rng_val: f32) -> GenerationStep {
        match self.try_step(rng_val) {
            Ok(step) => step,
            Err(error) => {
                let token_id = self
                    .constraint
                    .as_ref()
                    .and_then(|c| c.eos_tokens().first().copied())
                    .unwrap_or(0);
                self.constraint_error = Some(error);
                GenerationStep {
                    token_id,
                    logits: Vec::new(),
                }
            }
        }
    }

    /// Like [`Self::step`], but returns constraint failures as errors. On
    /// error no token is added and the logits stay pending for a retry.
    pub fn try_step(&mut self, rng_val: f32) -> Result<GenerationStep, ConstraintError> {
        let last_token = *self.tokens.last().unwrap_or(&0);

        // Fast path: greedy decoding without repeat penalty can use
        // forward_greedy() which fuses the argmax into the output projection,
        // avoiding a 512KB+ logits buffer write and the subsequent scan.
        if self.pending_logits.is_none()
            && self.params.temperature == 0.0
            && self.params.repeat_penalty == 1.0
            && self.constraint.is_none()
        {
            let (token_id, _logit_val) = self.model.forward_greedy(last_token, self.position);

            self.tokens.push(token_id);
            self.position += 1;

            if self.is_speculative() {
                self.ngram_cache.record(&self.tokens);
            }

            // Return empty logits vec since we skipped full logits computation.
            return Ok(GenerationStep {
                token_id,
                logits: Vec::new(),
            });
        }

        // Standard path: compute full logits for sampling or repeat penalty.
        let mut logits = if let Some(logits) = self.pending_logits.take() {
            logits
        } else {
            let output = self.model.forward(last_token, self.position);
            self.position += 1;
            output.data().to_vec()
        };

        // Apply sampling transforms
        let raw = self.constraint.as_ref().map(|_| logits.clone());
        sampling::apply_repeat_penalty(&mut logits, &self.tokens, self.params.repeat_penalty);
        sampling::apply_temperature(&mut logits, self.params.temperature);

        // Constrained: mask invalid continuations, then sample as usual.
        if let Some(constraint) = self.constraint.as_mut() {
            let chosen = if self.params.temperature == 0.0 {
                constraint.select_greedy(&logits)
            } else {
                constraint
                    .apply_mask(&mut logits)
                    .map(|_| sampling::sample_with_params(&logits, &self.params, rng_val))
            };
            let token_id = match chosen.and_then(|id| constraint.advance(id).map(|_| id)) {
                Ok(id) => id,
                Err(error) => {
                    self.pending_logits = raw;
                    return Err(error);
                }
            };
            self.tokens.push(token_id);
            return Ok(GenerationStep { token_id, logits });
        }

        // Sample — priority: greedy > top_p > min_p > top_k > full nucleus
        let token_id = if self.params.temperature == 0.0 {
            sampling::sample_greedy(&logits)
        } else if self.params.top_p < 1.0 {
            sampling::sample_top_p(&logits, self.params.top_p, rng_val)
        } else if self.params.min_p > 0.0 {
            sampling::sample_min_p(&logits, self.params.min_p, rng_val)
        } else if self.params.top_k > 0 {
            sampling::sample_top_k(&logits, self.params.top_k, rng_val)
        } else {
            sampling::sample_top_p(&logits, 1.0, rng_val)
        };

        self.tokens.push(token_id);

        // Update n-gram cache after generating a token.
        if self.is_speculative() {
            self.ngram_cache.record(&self.tokens);
        }

        Ok(GenerationStep { token_id, logits })
    }

    /// Attempt speculative decoding: look up draft tokens from the n-gram
    /// cache, run forward passes to verify each one, and return all accepted
    /// tokens.  Returns an empty vec if no drafts are available or none match.
    fn speculative_step(&mut self, budget: usize, eos: Option<u32>) -> Vec<GenerationStep> {
        // A callback may stop inside the batch. Rollback is only valid before
        // the ring buffer overwrites entries from the existing context.
        let budget = budget.min(
            self.model
                .config()
                .max_seq_len
                .saturating_sub(self.model.kv_cache().len() + 1),
        );
        if budget == 0 {
            return Vec::new();
        }
        let drafts = self.ngram_cache.lookup_drafts(&self.tokens);
        if drafts.is_empty() {
            return Vec::new();
        }

        self.speculative_stats.attempts += 1;
        self.speculative_stats.drafted += drafts.len().min(budget);

        let mut accepted = Vec::new();

        // Use the fused greedy path when no repeat penalty is active.
        let use_greedy_fused = self.params.repeat_penalty == 1.0;

        for &draft_token in drafts.iter().take(budget) {
            let last_token = *self.tokens.last().unwrap_or(&0);

            let (verified_token, logits) = if use_greedy_fused {
                // Fast path: fused argmax in the output projection.
                let (tid, _val) = self.model.forward_greedy(last_token, self.position);
                (tid, Vec::new())
            } else {
                // Standard path: full logits needed for repeat penalty.
                let logits_tensor = self.model.forward(last_token, self.position);
                let mut logits = logits_tensor.data().to_vec();
                sampling::apply_repeat_penalty(
                    &mut logits,
                    &self.tokens,
                    self.params.repeat_penalty,
                );
                let tid = sampling::sample_greedy(&logits);
                (tid, logits)
            };

            if verified_token == draft_token {
                // Draft matches — accept it.
                self.tokens.push(verified_token);
                self.position += 1;
                self.ngram_cache.record(&self.tokens);
                self.speculative_stats.accepted += 1;

                accepted.push(GenerationStep {
                    token_id: verified_token,
                    logits,
                });
                if self.model.config().is_eos_token(verified_token, eos) {
                    break;
                }
            } else {
                // Mismatch — accept the verified token (which differs from
                // the draft) and stop speculation.  The verified token is the
                // correct greedy output for this position.
                self.tokens.push(verified_token);
                self.position += 1;
                self.ngram_cache.record(&self.tokens);

                accepted.push(GenerationStep {
                    token_id: verified_token,
                    logits,
                });
                break;
            }
        }

        accepted
    }

    /// Attempt self-speculative decoding: generate draft tokens using a
    /// layer-skipping forward pass, then verify each with the full model.
    ///
    /// Returns all accepted tokens (at least one — the verified token at
    /// the first position).  Returns an empty vec if the model has fewer
    /// than 2 layers (layer skipping would be pointless).
    fn self_speculative_step(&mut self, budget: usize, eos: Option<u32>) -> Vec<GenerationStep> {
        let budget = budget.min(
            self.model
                .config()
                .max_seq_len
                .saturating_sub(self.model.kv_cache().len() + 1),
        );
        let num_layers = self.model.config().num_layers;
        if num_layers < 2 || budget == 0 {
            return Vec::new();
        }

        let draft_skip = self.params.draft_skip.max(2);
        let max_drafts = self.params.draft_tokens.max(1).min(budget);

        // Build the set of layer indices to use for drafting (skip layers).
        let draft_layers: Vec<usize> = (0..num_layers).step_by(draft_skip).collect();

        // Save KV cache state so we can roll back after drafting.
        let saved_kv_len = self.model.kv_cache().len();
        let saved_position = self.position;

        // --- Draft phase: generate tokens with the reduced model ---
        let mut draft_tokens = Vec::with_capacity(max_drafts);
        let mut draft_last_token = *self.tokens.last().unwrap_or(&0);

        for _ in 0..max_drafts {
            let logits_tensor =
                self.model
                    .forward_skip_layers(draft_last_token, self.position, &draft_layers);
            let draft_token = sampling::sample_greedy(logits_tensor.data());
            draft_tokens.push(draft_token);
            draft_last_token = draft_token;
            self.position += 1;
        }

        // --- Roll back KV cache and position to pre-draft state ---
        self.model.truncate_kv_cache(saved_kv_len);
        self.position = saved_position;

        // --- Verify phase: run full forward pass for each draft position ---
        self.speculative_stats.attempts += 1;
        self.speculative_stats.drafted += draft_tokens.len();

        let mut accepted = Vec::new();

        for &draft_token in &draft_tokens {
            let last_token = *self.tokens.last().unwrap_or(&0);

            let (verified_token, logits) = if self.params.repeat_penalty == 1.0 {
                let (tid, _val) = self.model.forward_greedy(last_token, self.position);
                (tid, Vec::new())
            } else {
                let logits_tensor = self.model.forward(last_token, self.position);
                let mut logits = logits_tensor.data().to_vec();
                sampling::apply_repeat_penalty(
                    &mut logits,
                    &self.tokens,
                    self.params.repeat_penalty,
                );
                let tid = sampling::sample_greedy(&logits);
                (tid, logits)
            };

            if verified_token == draft_token {
                // Draft matches — accept it.
                self.tokens.push(verified_token);
                self.position += 1;
                self.speculative_stats.accepted += 1;

                if self.is_speculative() {
                    self.ngram_cache.record(&self.tokens);
                }

                accepted.push(GenerationStep {
                    token_id: verified_token,
                    logits,
                });
                if self.model.config().is_eos_token(verified_token, eos) {
                    break;
                }
            } else {
                // Mismatch — accept the verified token (correct output for
                // this position) and stop.
                self.tokens.push(verified_token);
                self.position += 1;

                if self.is_speculative() {
                    self.ngram_cache.record(&self.tokens);
                }

                accepted.push(GenerationStep {
                    token_id: verified_token,
                    logits,
                });
                break;
            }
        }

        accepted
    }

    /// Generate up to `max_tokens` tokens, calling the callback for each.
    /// Returns the full list of generated token IDs.
    /// The callback receives (token_id, step_number) and returns true to continue.
    /// Even with a zero budget, the prompt is prefilled and its logits remain
    /// available to `step`. Reset the model before starting a new conversation.
    /// Stops early if the model fails: see [`Model::take_error`].
    pub fn generate<F>(
        &mut self,
        prompt_tokens: &[u32],
        max_tokens: usize,
        eos_token: Option<u32>,
        mut rng: impl FnMut() -> f32,
        mut on_token: F,
    ) -> Vec<u32>
    where
        F: FnMut(u32, usize) -> bool,
    {
        // Prefill
        self.prefill(prompt_tokens);
        if self.model.has_error() {
            return Vec::new();
        }

        let initial_tokens = self.tokens.len();
        let initial_position = self.position;
        let has_prefill_logits = self.pending_logits.is_some();
        let mut generated = Vec::new();
        let mut step = 0;
        let use_speculation = self.is_speculative();
        let use_self_speculation = self.is_self_speculative();

        while step < max_tokens {
            // Self-speculative decoding (layer-skipping draft + full verify)
            if use_self_speculation && step > 0 {
                let spec_results = self.self_speculative_step(max_tokens - step, eos_token);
                if !spec_results.is_empty() {
                    let mut should_break = false;
                    for result in spec_results {
                        generated.push(result.token_id);

                        if self.model.config().is_eos_token(result.token_id, eos_token) {
                            should_break = true;
                            break;
                        }

                        if !on_token(result.token_id, step) {
                            should_break = true;
                            break;
                        }

                        step += 1;
                        if step >= max_tokens {
                            should_break = true;
                            break;
                        }
                    }
                    if should_break {
                        break;
                    }
                    continue;
                }
            }

            // N-gram speculative decoding
            if use_speculation && step > 0 {
                // Try speculative decoding first.
                let spec_results = self.speculative_step(max_tokens - step, eos_token);
                if !spec_results.is_empty() {
                    let mut should_break = false;
                    for result in spec_results {
                        generated.push(result.token_id);

                        // Check EOS
                        if self.model.config().is_eos_token(result.token_id, eos_token) {
                            should_break = true;
                            break;
                        }

                        if !on_token(result.token_id, step) {
                            should_break = true;
                            break;
                        }

                        step += 1;
                        if step >= max_tokens {
                            should_break = true;
                            break;
                        }
                    }
                    if should_break {
                        break;
                    }
                    continue;
                }
            }

            // Normal (non-speculative) step.
            let result = match self.try_step(rng()) {
                Ok(result) => result,
                Err(error) => {
                    self.constraint_error = Some(error);
                    break;
                }
            };
            if self.model.has_error() {
                self.tokens.pop();
                break;
            }
            generated.push(result.token_id);

            // Check EOS
            if self.model.config().is_eos_token(result.token_id, eos_token)
                || self
                    .constraint
                    .as_ref()
                    .is_some_and(|c| c.eos_tokens().contains(&result.token_id))
            {
                break;
            }

            // Callback — return false to stop
            if !on_token(result.token_id, step) {
                break;
            }

            // A closed JSON value can only be followed by EOS: stop now
            // rather than spend a forward pass on it.
            if self.constraint.as_ref().is_some_and(|c| c.must_end()) {
                break;
            }

            step += 1;
        }

        // A callback can stop inside a verified speculative batch. Discard the
        // unreturned suffix so subsequent steps resume at the returned token.
        let unused = self.tokens.len() - initial_tokens - generated.len();
        if unused > 0 {
            self.tokens.truncate(initial_tokens + generated.len());
            self.position = initial_position + generated.len()
                - usize::from(has_prefill_logits && !generated.is_empty());
            self.model
                .truncate_kv_cache(self.model.kv_cache().len() - unused);
            self.ngram_cache = NgramCache::new();
            if self.is_speculative() {
                self.record_prompt_ngrams();
            }
        }
        generated
    }

    pub fn tokens(&self) -> &[u32] {
        &self.tokens
    }

    /// Number of tokens forwarded to the model; the newest sampled token is pending.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Returns statistics about speculative decoding performance.
    pub fn speculative_stats(&self) -> &SpeculativeStats {
        &self.speculative_stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::ModelConfig;
    use crate::model::{LayerWeights, Model, ModelWeights};
    use crate::tensor::Tensor;

    /// Build a tiny model for testing the generation loop.
    fn tiny_model() -> Model {
        let config = ModelConfig {
            vocab_size: 8,
            hidden_dim: 4,
            intermediate_dim: 8,
            num_layers: 1,
            num_heads: 2,
            num_kv_heads: 2,
            head_dim: 2,
            max_seq_len: 16,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            ..Default::default()
        };

        let dim = config.hidden_dim;
        let vocab = config.vocab_size;
        let inter = config.intermediate_dim;
        let nh = config.num_heads;
        let nkvh = config.num_kv_heads;
        let hd = config.head_dim;

        // Initialize with small random-ish values
        let make_tensor = |size: usize| -> Tensor {
            let data: Vec<f32> = (0..size).map(|i| (i as f32 * 0.1).sin() * 0.1).collect();
            Tensor::from_vec(data, &[size]).unwrap()
        };

        let layer = LayerWeights {
            attn_norm: Tensor::from_vec(vec![1.0; dim], &[dim]).unwrap(),
            wq: make_tensor(nh * hd * dim),
            wk: make_tensor(nkvh * hd * dim),
            wv: make_tensor(nkvh * hd * dim),
            wo: make_tensor(dim * nh * hd),
            ffn_norm: Tensor::from_vec(vec![1.0; dim], &[dim]).unwrap(),
            w_gate: make_tensor(inter * dim),
            w_up: make_tensor(inter * dim),
            w_down: make_tensor(dim * inter),
            attn_q_norm: None,
            attn_k_norm: None,
            attn_q_bias: None,
            attn_k_bias: None,
            attn_v_bias: None,
            post_attn_norm: None,
            post_ffn_norm: None,
            moe: None,
        };

        let weights = ModelWeights {
            token_embedding: make_tensor(vocab * dim),
            layers: vec![layer],
            output_norm: Tensor::from_vec(vec![1.0; dim], &[dim]).unwrap(),
            output_weight: make_tensor(vocab * dim),
            rope_factors: None,
            graph: None,
        };

        Model::new(config, weights)
    }

    #[test]
    fn test_prefill_chunked_matches_prefill_and_can_stop() {
        let prompt = [1, 2, 3, 4, 5, 6, 7];
        let params = SamplingParams {
            temperature: 0.0,
            repeat_penalty: 1.0,
            ..Default::default()
        };
        let mut whole_model = tiny_model();
        let mut whole = Generator::new(&mut whole_model, params.clone());
        let expected = whole.generate(&prompt, 6, None, || 0.0, |_, _| true);

        let mut chunked_model = tiny_model();
        let mut chunked = Generator::new(&mut chunked_model, params.clone());
        assert!(chunked.prefill_chunked(&prompt, 3, || true).unwrap());
        assert_eq!(chunked.position(), prompt.len());
        let actual = chunked.generate(&[], 6, None, || 0.0, |_, _| true);
        assert_eq!(actual, expected);

        let mut stopped_model = tiny_model();
        let mut stopped = Generator::new(&mut stopped_model, params);
        let mut calls = 0;
        let finished = stopped
            .prefill_chunked(&prompt, 3, || {
                calls += 1;
                calls < 2
            })
            .unwrap();
        assert!(!finished);
        assert_eq!(stopped.position(), 3);
    }

    fn greedy() -> SamplingParams {
        SamplingParams {
            temperature: 0.0,
            repeat_penalty: 1.0,
            ..Default::default()
        }
    }

    /// Prefill `prompt` on `model`, reusing its cache, and check the logits and
    /// a greedy continuation against a fresh model. Returns the reuse count.
    fn check_turn(model: &mut Model, prompt: &[u32]) -> (usize, Vec<u32>) {
        let mut fresh_model = tiny_model_multi_layer();
        let mut fresh = Generator::new(&mut fresh_model, greedy());
        let expected = fresh.prefill(prompt);
        let expected_tokens = fresh.generate(&[], 3, None, || 0.0, |_, _| true);

        let mut gen = Generator::new(model, greedy());
        let reused = gen.prefill_reusing(prompt, 2, || true).unwrap().unwrap();
        assert_eq!(gen.tokens(), prompt);
        assert_eq!(gen.position(), prompt.len());
        let logits = gen.pending_logits.clone().unwrap();
        for (a, b) in logits.iter().zip(&expected) {
            assert!((a - b).abs() < 1e-4, "{a} vs {b}");
        }
        let tokens = gen.generate(&[], 3, None, || 0.0, |_, _| true);
        assert_eq!(tokens, expected_tokens);
        (reused, tokens)
    }

    #[test]
    fn test_prefill_reusing_appended_edited_and_reset_turns() {
        let mut model = tiny_model_multi_layer();
        let mut prompt = vec![1, 2, 3, 4];
        let (reused, reply) = check_turn(&mut model, &prompt);
        assert_eq!(reused, 0);

        // Append the reply and a new message. The last reply token was sampled
        // but never processed, so it is not cached.
        prompt.extend(&reply);
        prompt.push(5);
        let (reused, _) = check_turn(&mut model, &prompt);
        assert_eq!(reused, 4 + reply.len() - 1);

        // The same prompt again still needs one token for its logits.
        assert_eq!(check_turn(&mut model, &prompt).0, prompt.len() - 1);

        // An edit keeps only what comes before it, also for a shorter prompt.
        let edited = [1, 2, 6, 4, 5];
        assert_eq!(check_turn(&mut model, &edited).0, 2);
        assert_eq!(check_turn(&mut model, &[7, 2, 3]).0, 0);

        model.reset();
        assert_eq!(check_turn(&mut model, &[7, 2, 3]).0, 0);
    }

    #[test]
    fn test_prefill_reusing_after_cancel_and_overflow() {
        let mut model = tiny_model_multi_layer();
        let prompt = [1, 2, 3, 4, 5, 6];
        let mut calls = 0;
        let stopped = Generator::new(&mut model, greedy())
            .prefill_reusing(&prompt, 2, || {
                calls += 1;
                calls < 3
            })
            .unwrap();
        assert_eq!(stopped, None);
        // The chunks finished before the cancellation are reused.
        assert_eq!(check_turn(&mut model, &prompt).0, 4);

        // Once the ring is full, old entries may be gone: start over.
        let max = model.config().max_seq_len;
        Generator::new(&mut model, greedy()).generate(&[], max + 2, None, || 0.0, |_, _| true);
        assert_eq!(check_turn(&mut model, &prompt).0, 0);

        let too_long = vec![1; max + 1];
        assert!(Generator::new(&mut model, greedy())
            .prefill_reusing(&too_long, 2, || true)
            .is_err());
    }

    #[test]
    fn test_prefill_reusing_ignores_untrusted_cache_content() {
        let prompt = [1, 2, 3, 4, 5];
        type Change = fn(&mut Model);
        let changes: [(&str, Change, usize); 6] = [
            (
                "backend",
                |m| drop(m.set_backend(Box::new(crate::model::CpuBackend))),
                0,
            ),
            ("raw weights", |m| m.clear_raw_weights(), 0),
            ("direct cache access", |m| m.kv_cache_mut().advance(), 0),
            ("wrong position", |m| drop(m.forward(1, 9)), 0),
            // Unrecorded entries are dropped; the ones before them stay.
            (
                "skipped layers",
                |m| drop(m.forward_skip_layers(5, 4, &[0])),
                4,
            ),
            (
                "full pass after skipped layers",
                |m| {
                    m.forward_skip_layers(5, 4, &[0]);
                    m.forward(6, 5);
                },
                0,
            ),
        ];
        for (name, change, expected) in changes {
            let mut model = tiny_model_multi_layer();
            model.forward_prefill(&prompt[..4]);
            change(&mut model);
            assert_eq!(check_turn(&mut model, &prompt).0, expected, "{name}");
        }
    }

    #[test]
    fn test_prefill_reusing_after_speculative_decoding() {
        for self_speculative in [false, true] {
            let mut model = tiny_model_multi_layer();
            let params = SamplingParams {
                speculative: !self_speculative,
                self_speculative,
                ..greedy()
            };
            let mut prompt = vec![1, 2, 1, 2];
            let mut gen = Generator::new(&mut model, params);
            gen.prefill_reusing(&prompt, 8, || true).unwrap();
            let reply = gen.generate(&[], 5, None, || 0.0, |_, _| true);
            prompt.extend(&reply);
            prompt.push(3);
            let (reused, _) = check_turn(&mut model, &prompt);
            assert_eq!(reused, 4 + reply.len() - 1);
        }
    }

    #[test]
    fn test_json_constraint_greedy_and_sampled() {
        use crate::json_constraint::{JsonConstraint, JsonSchema, TokenBytes};
        use std::sync::Arc;
        // id 0 = EOS; the rest are single JSON bytes.
        let bytes: &[u8] = b"[],7x-5";
        let mut table: Vec<Option<Vec<u8>>> = vec![None];
        table.extend(bytes.iter().map(|&b| Some(vec![b])));
        let vocab = Arc::new(TokenBytes::new(table));
        let schema = Arc::new(
            JsonSchema::parse(r#"{"type":"array","items":{"enum":[7,5]},"maxItems":3}"#)
                .expect("schema"),
        );
        for temperature in [0.0, 0.9] {
            let mut model = tiny_model();
            let params = SamplingParams {
                temperature,
                top_p: 1.0,
                top_k: 0,
                repeat_penalty: 1.0,
                ..Default::default()
            };
            let mut gen = Generator::new(&mut model, params);
            let constraint =
                JsonConstraint::new(schema.clone(), vocab.clone(), vec![0]).expect("constraint");
            gen.set_json_constraint(Some(constraint));
            let mut seed = 7u32;
            let generated = gen.generate(
                &[1],
                12,
                Some(0),
                || {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    seed as f32 / u32::MAX as f32
                },
                |_, _| true,
            );
            let c = gen.json_constraint().expect("constraint");
            assert!(gen.constraint_error().is_none());
            assert!(c.is_complete(), "temperature {temperature}: {generated:?}");
            let text: String = generated
                .iter()
                .filter(|&&id| id != 0)
                .map(|&id| bytes[id as usize - 1] as char)
                .collect();
            let value: serde_json::Value = serde_json::from_str(&text).expect("valid JSON");
            assert!(value.as_array().is_some_and(|a| a.len() <= 3), "{text}");
        }
    }

    #[test]
    fn test_generation_loop() {
        let mut model = tiny_model();
        let params = SamplingParams {
            temperature: 0.0, // greedy
            ..Default::default()
        };

        let mut gen = Generator::new(&mut model, params);
        let prompt = vec![1u32, 2];
        let generated = gen.generate(&prompt, 3, None, || 0.5, |_token, _step| true);

        assert_eq!(generated.len(), 3);
        // Total tokens should be prompt + generated
        assert_eq!(gen.tokens().len(), 2 + 3);
    }

    #[test]
    fn test_eos_stops_generation() {
        let mut model = tiny_model();
        let params = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };

        let _gen = Generator::new(&mut model, params);
        // Generate with EOS = the token we expect to get (greedy will pick same token)
        let prompt = vec![0u32];

        // First find what greedy gives us
        let logits_tensor = model.forward(0, 0);
        let first_token = sampling::sample_greedy(logits_tensor.data());
        model.reset();

        let mut gen = Generator::new(
            &mut model,
            SamplingParams {
                // used in generate() below
                temperature: 0.0,
                ..Default::default()
            },
        );

        let generated = gen.generate(
            &prompt,
            100, // high max, but EOS should stop us
            Some(first_token),
            || 0.5,
            |_token, _step| true,
        );

        // Should stop after first generated token (which matches EOS)
        assert_eq!(generated.len(), 1);
        assert_eq!(generated[0], first_token);
    }

    /// Verify that batched prefill (forward_prefill) produces the same first
    /// generated token as the legacy token-by-token forward loop.
    #[test]
    fn test_batched_prefill_matches_sequential() {
        let prompt = vec![1u32, 2, 3, 4];

        // --- Sequential path: token-by-token ---
        let seq_token = {
            let mut model = tiny_model();
            // Reset and run cleanly using the generator's sequential path
            model.reset();
            let params = crate::sampling::SamplingParams {
                temperature: 0.0,
                ..Default::default()
            };
            let mut gen = Generator::new(&mut model, params);
            // Use old sequential path directly: call forward() for each token
            let mut logits = Vec::new();
            for &tok in &prompt {
                let out = gen.model.forward(tok, gen.position);
                logits = out.data().to_vec();
                gen.tokens.push(tok);
                gen.position += 1;
            }
            crate::sampling::sample_greedy(&logits)
        };

        // --- Batched path: forward_prefill ---
        let batch_token = {
            let mut model = tiny_model();
            let params = crate::sampling::SamplingParams {
                temperature: 0.0,
                ..Default::default()
            };
            let mut gen = Generator::new(&mut model, params);
            // prefill() now calls forward_prefill() internally
            let logits = gen.prefill(&prompt);
            crate::sampling::sample_greedy(&logits)
        };

        assert_eq!(
            seq_token, batch_token,
            "batched prefill must produce the same greedy token as sequential: seq={seq_token}, batch={batch_token}"
        );
    }

    /// Single-token prefill edge case: must behave identically to forward().
    #[test]
    fn test_batched_prefill_single_token() {
        let token = 3u32;

        let seq_logits = {
            let mut model = tiny_model();
            model.forward(token, 0).data().to_vec()
        };

        let batch_logits = {
            let mut model = tiny_model();
            model.forward_prefill(&[token]).data().to_vec()
        };

        for (i, (&s, &b)) in seq_logits.iter().zip(batch_logits.iter()).enumerate() {
            assert!(
                (s - b).abs() < 1e-4,
                "single-token prefill mismatch at logit[{i}]: seq={s}, batch={b}"
            );
        }
    }

    #[test]
    fn test_generate_callback_early_stop() {
        let mut model = tiny_model();
        let params = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let mut gen = Generator::new(&mut model, params);
        let prompt = vec![1u32];

        // Callback returns false after the 2nd generated token (step 1)
        let generated = gen.generate(&prompt, 10, None, || 0.5, |_tok, step| step < 1);

        // step 0: callback returns true (0 < 1), step 1: callback returns false
        // So we get 2 tokens generated
        assert_eq!(
            generated.len(),
            2,
            "should stop when callback returns false"
        );
    }

    #[test]
    fn test_prefill_empty_returns_empty() {
        let mut model = tiny_model();
        let params = SamplingParams::default();
        let mut gen = Generator::new(&mut model, params);

        let logits = gen.prefill(&[]);
        assert!(
            logits.is_empty(),
            "empty prefill should return empty logits"
        );
        assert_eq!(gen.position(), 0);
        assert!(gen.tokens().is_empty());
    }

    #[test]
    fn test_position_and_tokens_after_generation() {
        let mut model = tiny_model();
        let params = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let mut gen = Generator::new(&mut model, params);
        let prompt = vec![1u32, 2u32];

        let generated = gen.generate(&prompt, 3, None, || 0.5, |_, _| true);

        assert_eq!(gen.position(), prompt.len() + generated.len() - 1);
        assert_eq!(gen.tokens().len(), prompt.len() + generated.len());
        // First tokens are the prompt
        assert_eq!(&gen.tokens()[..prompt.len()], &prompt[..]);
    }

    #[test]
    fn test_generate_max_tokens_respected() {
        // Output must never exceed max_tokens regardless of EOS or callback
        let mut model = tiny_model();
        let params = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let mut gen = Generator::new(&mut model, params);
        let max = 5;
        let generated = gen.generate(&[1u32], max, None, || 0.5, |_, _| true);
        assert!(
            generated.len() <= max,
            "generated {} tokens but max was {}",
            generated.len(),
            max
        );
        assert_eq!(
            generated.len(),
            max,
            "should generate exactly max tokens when no EOS"
        );
    }

    #[test]
    fn test_generate_deterministic_with_greedy() {
        // Greedy (temperature=0) + same prompt must produce identical token sequences
        let prompt = vec![2u32, 3u32];
        let max = 4;

        let run = |prompt: &[u32]| -> Vec<u32> {
            let mut model = tiny_model();
            let params = SamplingParams {
                temperature: 0.0,
                ..Default::default()
            };
            let mut gen = Generator::new(&mut model, params);
            gen.generate(prompt, max, None, || 0.5, |_, _| true)
        };

        let first = run(&prompt);
        let second = run(&prompt);
        assert_eq!(
            first, second,
            "greedy generation must be deterministic: {first:?} vs {second:?}"
        );
    }

    #[test]
    fn test_step_without_prefill_does_not_panic() {
        // Calling step() directly without prefill should not panic (uses token 0 as fallback)
        let mut model = tiny_model();
        let params = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let mut gen = Generator::new(&mut model, params);
        let result = gen.step(0.5);
        assert!(result.token_id < 8, "token_id must be in vocab range");
    }

    #[test]
    fn test_position_advances_per_step() {
        // Each step() call must increment position by exactly 1
        let mut model = tiny_model();
        let params = SamplingParams {
            temperature: 0.0,
            ..Default::default()
        };
        let mut gen = Generator::new(&mut model, params);
        gen.tokens.push(1); // seed one token so step() has something to work with
        gen.position = 1;

        for expected_pos in 2..=5 {
            gen.step(0.5);
            assert_eq!(
                gen.position(),
                expected_pos,
                "position should be {expected_pos} after step"
            );
        }
    }

    // -----------------------------------------------------------------------
    // Speculative decoding tests
    // -----------------------------------------------------------------------

    #[test]
    fn test_ngram_cache_record_and_lookup() {
        let mut cache = NgramCache::new();

        // Record tokens [1, 2, 3, 4, 5]
        let tokens: &[u32] = &[1, 2, 3, 4, 5];
        for i in 1..=tokens.len() {
            cache.record(&tokens[..i]);
        }

        // Look up the 2-gram [4, 5] — nothing follows yet.
        // Look up the 2-gram [3, 4] — should find [5].
        let drafts = cache.lookup_drafts(&[3, 4]);
        assert!(
            drafts.contains(&5),
            "n-gram cache should find 5 after [3, 4], got {drafts:?}"
        );
    }

    #[test]
    fn test_ngram_cache_eviction() {
        let mut cache = NgramCache::new();

        // Fill cache past the limit.
        let mut tokens = Vec::new();
        for i in 0..=(NGRAM_CACHE_MAX_ENTRIES as u32 + 100) {
            tokens.push(i);
            cache.record(&tokens);
        }

        // After eviction, total_entries should be manageable.
        assert!(
            cache.total_entries <= NGRAM_CACHE_MAX_ENTRIES,
            "cache should have been evicted: {} entries",
            cache.total_entries
        );
    }

    #[test]
    fn test_speculative_disabled_with_temperature() {
        // Speculative decoding should not activate with temperature > 0.
        let mut model = tiny_model();
        let params = SamplingParams {
            temperature: 0.7,
            speculative: true,
            ..Default::default()
        };
        let gen = Generator::new(&mut model, params);
        assert!(
            !gen.is_speculative(),
            "speculation should be disabled with temperature > 0"
        );
    }

    #[test]
    fn test_speculative_disabled_by_flag() {
        let mut model = tiny_model();
        let params = SamplingParams {
            temperature: 0.0,
            speculative: false,
            ..Default::default()
        };
        let gen = Generator::new(&mut model, params);
        assert!(
            !gen.is_speculative(),
            "speculation should be disabled when flag is false"
        );
    }

    #[test]
    fn test_speculative_enabled() {
        let mut model = tiny_model();
        let params = SamplingParams {
            temperature: 0.0,
            speculative: true,
            ..Default::default()
        };
        let gen = Generator::new(&mut model, params);
        assert!(
            gen.is_speculative(),
            "speculation should be enabled with greedy + flag"
        );
    }

    #[test]
    fn test_speculative_output_matches_greedy() {
        // The most critical test: speculative decoding must produce the
        // exact same output as non-speculative greedy decoding.
        let prompt = vec![1u32, 2, 3];
        let max = 8;

        // Run without speculation.
        let baseline = {
            let mut model = tiny_model();
            let params = SamplingParams {
                temperature: 0.0,
                speculative: false,
                ..Default::default()
            };
            let mut gen = Generator::new(&mut model, params);
            gen.generate(&prompt, max, None, || 0.5, |_, _| true)
        };

        // Run with speculation.
        let speculative = {
            let mut model = tiny_model();
            let params = SamplingParams {
                temperature: 0.0,
                speculative: true,
                ..Default::default()
            };
            let mut gen = Generator::new(&mut model, params);
            gen.generate(&prompt, max, None, || 0.5, |_, _| true)
        };

        assert_eq!(
            baseline, speculative,
            "speculative output must match greedy baseline: baseline={baseline:?} vs speculative={speculative:?}"
        );
    }

    #[test]
    fn test_forward_greedy_matches_forward_argmax() {
        // forward_greedy must produce the same token as forward + argmax.
        // This test uses repeat_penalty=1.0 + temperature=0.0 to exercise
        // the fused greedy code path in Generator::step().
        let prompt = vec![1u32, 2, 3];
        let max = 6;

        // Run with forward_greedy path (repeat_penalty == 1.0).
        let greedy_fused = {
            let mut model = tiny_model();
            let params = SamplingParams {
                temperature: 0.0,
                repeat_penalty: 1.0,
                speculative: false,
                ..Default::default()
            };
            let mut gen = Generator::new(&mut model, params);
            gen.generate(&prompt, max, None, || 0.5, |_, _| true)
        };

        // Run with standard forward path (repeat_penalty == 1.0 but
        // force through the normal code path by using a tiny temperature
        // that behaves like greedy for practical purposes, but != 0.0).
        // Actually, just verify consistency by running forward + argmax
        // directly.
        let standard = {
            let mut model = tiny_model();
            let prompt_tokens = &prompt;
            let mut position = 0;
            // Prefill
            for &t in prompt_tokens {
                model.forward(t, position);
                position += 1;
            }
            let mut tokens = prompt.to_vec();
            let mut result = Vec::new();
            for _ in 0..max {
                let last = *tokens.last().unwrap();
                let logits_tensor = model.forward(last, position);
                let logits = logits_tensor.data();
                let token = crate::sampling::sample_greedy(logits);
                tokens.push(token);
                result.push(token);
                position += 1;
            }
            result
        };

        assert_eq!(
            greedy_fused, standard,
            "forward_greedy must match forward+argmax: fused={greedy_fused:?} vs standard={standard:?}"
        );
    }

    #[test]
    fn test_speculative_stats_populated() {
        let mut model = tiny_model();
        let params = SamplingParams {
            temperature: 0.0,
            speculative: true,
            ..Default::default()
        };
        let mut gen = Generator::new(&mut model, params);
        let prompt = vec![1u32, 2];
        let _generated = gen.generate(&prompt, 10, None, || 0.5, |_, _| true);

        // Stats should be accessible (may or may not have attempts depending
        // on whether the tiny model produces repetitive output).
        let stats = gen.speculative_stats();
        assert!(
            stats.accepted <= stats.drafted,
            "accepted ({}) must not exceed drafted ({})",
            stats.accepted,
            stats.drafted
        );
    }

    #[test]
    fn test_ngram_cache_prefers_longer_match() {
        let mut cache = NgramCache::new();

        // Record a 2-gram match: [1, 2] → 99
        cache.table.insert(vec![1, 2], vec![99]);
        cache.total_entries += 1;

        // Record a 4-gram match: [0, 0, 1, 2] → 42
        cache.table.insert(vec![0, 0, 1, 2], vec![42]);
        cache.total_entries += 1;

        // Lookup with context [0, 0, 1, 2] should prefer the 4-gram.
        let drafts = cache.lookup_drafts(&[0, 0, 1, 2]);
        assert_eq!(
            drafts,
            vec![42],
            "should prefer longer n-gram match, got {drafts:?}"
        );
    }

    // -----------------------------------------------------------------------
    // Self-speculative decoding tests
    // -----------------------------------------------------------------------

    /// Build a tiny model with multiple layers for self-speculative tests.
    fn tiny_model_multi_layer() -> Model {
        let config = ModelConfig {
            vocab_size: 8,
            hidden_dim: 4,
            intermediate_dim: 8,
            num_layers: 4,
            num_heads: 2,
            num_kv_heads: 2,
            head_dim: 2,
            max_seq_len: 32,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            ..Default::default()
        };

        let dim = config.hidden_dim;
        let vocab = config.vocab_size;
        let inter = config.intermediate_dim;
        let nh = config.num_heads;
        let nkvh = config.num_kv_heads;
        let hd = config.head_dim;

        let make_tensor = |size: usize| -> Tensor {
            let data: Vec<f32> = (0..size).map(|i| (i as f32 * 0.1).sin() * 0.1).collect();
            Tensor::from_vec(data, &[size]).unwrap()
        };

        let make_layer = || LayerWeights {
            attn_norm: Tensor::from_vec(vec![1.0; dim], &[dim]).unwrap(),
            wq: make_tensor(nh * hd * dim),
            wk: make_tensor(nkvh * hd * dim),
            wv: make_tensor(nkvh * hd * dim),
            wo: make_tensor(dim * nh * hd),
            ffn_norm: Tensor::from_vec(vec![1.0; dim], &[dim]).unwrap(),
            w_gate: make_tensor(inter * dim),
            w_up: make_tensor(inter * dim),
            w_down: make_tensor(dim * inter),
            attn_q_norm: None,
            attn_k_norm: None,
            attn_q_bias: None,
            attn_k_bias: None,
            attn_v_bias: None,
            post_attn_norm: None,
            post_ffn_norm: None,
            moe: None,
        };

        let weights = ModelWeights {
            token_embedding: make_tensor(vocab * dim),
            layers: (0..config.num_layers).map(|_| make_layer()).collect(),
            output_norm: Tensor::from_vec(vec![1.0; dim], &[dim]).unwrap(),
            output_weight: make_tensor(vocab * dim),
            rope_factors: None,
            graph: None,
        };

        Model::new(config, weights)
    }

    #[test]
    fn test_self_speculative_output_matches_greedy() {
        // Self-speculative decoding must produce the exact same output
        // as non-speculative greedy decoding.
        let prompt = vec![1u32, 2, 3];
        let max = 8;

        // Run without self-speculation.
        let baseline = {
            let mut model = tiny_model_multi_layer();
            let params = SamplingParams {
                temperature: 0.0,
                speculative: false,
                self_speculative: false,
                ..Default::default()
            };
            let mut gen = Generator::new(&mut model, params);
            gen.generate(&prompt, max, None, || 0.5, |_, _| true)
        };

        // Run with self-speculation.
        let self_spec = {
            let mut model = tiny_model_multi_layer();
            let params = SamplingParams {
                temperature: 0.0,
                speculative: false,
                self_speculative: true,
                draft_skip: 2,
                draft_tokens: 4,
                ..Default::default()
            };
            let mut gen = Generator::new(&mut model, params);
            gen.generate(&prompt, max, None, || 0.5, |_, _| true)
        };

        assert_eq!(
            baseline, self_spec,
            "self-speculative output must match greedy baseline: baseline={baseline:?} vs self_spec={self_spec:?}"
        );
    }

    #[test]
    fn test_self_speculative_disabled_with_temperature() {
        let mut model = tiny_model_multi_layer();
        let params = SamplingParams {
            temperature: 0.7,
            self_speculative: true,
            ..Default::default()
        };
        let gen = Generator::new(&mut model, params);
        assert!(
            !gen.is_self_speculative(),
            "self-speculation should be disabled with temperature > 0"
        );
    }

    #[test]
    fn test_self_speculative_disabled_by_flag() {
        let mut model = tiny_model_multi_layer();
        let params = SamplingParams {
            temperature: 0.0,
            self_speculative: false,
            ..Default::default()
        };
        let gen = Generator::new(&mut model, params);
        assert!(
            !gen.is_self_speculative(),
            "self-speculation should be disabled when flag is false"
        );
    }

    #[test]
    fn test_self_speculative_stats_populated() {
        let mut model = tiny_model_multi_layer();
        let params = SamplingParams {
            temperature: 0.0,
            speculative: false,
            self_speculative: true,
            draft_skip: 2,
            draft_tokens: 3,
            ..Default::default()
        };
        let mut gen = Generator::new(&mut model, params);
        let prompt = vec![1u32, 2];
        let _generated = gen.generate(&prompt, 10, None, || 0.5, |_, _| true);

        let stats = gen.speculative_stats();
        // With 10 max_tokens and step>0 trigger, we should have attempts
        assert!(
            stats.attempts > 0,
            "self-speculation should have at least one attempt"
        );
        assert!(
            stats.drafted > 0,
            "self-speculation should have drafted tokens"
        );
        assert!(
            stats.accepted <= stats.drafted,
            "accepted ({}) must not exceed drafted ({})",
            stats.accepted,
            stats.drafted
        );
    }

    #[test]
    fn test_self_speculative_single_layer_model_noop() {
        // With only 1 layer, self-speculative step should return empty
        // and fall through to normal generation.
        let prompt = vec![1u32, 2];
        let max = 4;

        let baseline = {
            let mut model = tiny_model(); // 1 layer
            let params = SamplingParams {
                temperature: 0.0,
                speculative: false,
                self_speculative: false,
                ..Default::default()
            };
            let mut gen = Generator::new(&mut model, params);
            gen.generate(&prompt, max, None, || 0.5, |_, _| true)
        };

        let self_spec = {
            let mut model = tiny_model(); // 1 layer
            let params = SamplingParams {
                temperature: 0.0,
                speculative: false,
                self_speculative: true,
                ..Default::default()
            };
            let mut gen = Generator::new(&mut model, params);
            gen.generate(&prompt, max, None, || 0.5, |_, _| true)
        };

        assert_eq!(
            baseline, self_spec,
            "single-layer model should produce same output with self-spec enabled"
        );
    }

    #[test]
    fn decode_profile_counts_tokens_and_is_off_by_default() {
        fn clock() -> f64 {
            use std::sync::atomic::{AtomicU64, Ordering};
            static T: AtomicU64 = AtomicU64::new(0);
            T.fetch_add(1, Ordering::Relaxed) as f64
        }
        let mut model = tiny_model();
        assert!(model.take_decode_profile().is_none());

        model.enable_decode_profiling(clock);
        let logits = model.forward(1, 0).data().to_vec();
        let _ = model.forward_greedy(2, 1);
        let p = model.take_decode_profile().expect("profiling enabled");
        assert_eq!(p.tokens, 2);
        assert!(p.total_ms > 0.0);
        assert!(p.qkv_ms > 0.0 && p.down_ms > 0.0 && p.logits_ms > 0.0);
        assert!(p.matvec_ms() + p.attention_ms + p.logits_ms <= p.total_ms);
        // Taking the profile starts a fresh one.
        assert_eq!(model.take_decode_profile().map(|p| p.tokens), Some(0));

        // Profiling does not change results.
        model.disable_decode_profiling();
        assert!(model.take_decode_profile().is_none());
        model.reset();
        assert_eq!(model.forward(1, 0).data(), &logits[..]);
    }
}
