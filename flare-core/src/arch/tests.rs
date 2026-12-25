use super::ArchGraph;
use crate::config::ModelConfig;
use crate::generate::Generator;
use crate::model::{Model, ModelWeights};
use crate::sampling::SamplingParams;

const VOCAB: usize = 16;

/// A recurrent toy: every token changes one number, which cannot be undone.
#[derive(Default)]
struct Recurrent {
    state: u64,
    len: usize,
    allocated: usize,
}

impl ArchGraph for Recurrent {
    fn allocate(&mut self, max_seq_len: usize) {
        self.allocated = max_seq_len;
    }

    fn forward(&mut self, tokens: &[u32], start: usize) -> Vec<f32> {
        assert_eq!(start, self.len, "chunks must continue the context");
        for &token in tokens {
            self.state = self.state.wrapping_mul(31).wrapping_add(token as u64 + 1) % 1_000_003;
        }
        self.len += tokens.len();
        (0..VOCAB as u64)
            .map(|i| ((self.state * (i + 7)) % 101) as f32)
            .collect()
    }

    fn reset(&mut self) {
        self.state = 0;
        self.len = 0;
    }

    fn keep_prefix(&mut self, len: usize) -> usize {
        if len != self.len {
            self.reset();
        }
        self.len
    }

    fn state_bytes(&self) -> u64 {
        8
    }
}

fn model() -> Model {
    let config = ModelConfig {
        vocab_size: VOCAB,
        hidden_dim: 8,
        intermediate_dim: 16,
        num_layers: 2,
        num_heads: 2,
        num_kv_heads: 2,
        head_dim: 4,
        max_seq_len: 64,
        ..ModelConfig::default()
    };
    Model::new(
        config,
        ModelWeights::from_graph(Box::<Recurrent>::default()),
    )
}

const PROMPT: [u32; 7] = [3, 1, 4, 1, 5, 9, 2];

#[test]
fn chunks_single_tokens_and_whole_prompts_agree() {
    let mut whole = model();
    let expected = whole.forward_prefill(&PROMPT).data().to_vec();
    assert_eq!(whole.kv_cache().len(), PROMPT.len());

    let mut chunked = model();
    chunked.warmup();
    chunked.forward_prefill_chunk(&PROMPT[..3]).unwrap();
    let last = chunked.forward_prefill_chunk(&PROMPT[3..]).unwrap();
    assert_eq!(last.data(), expected);

    let mut single = model();
    for (pos, &token) in PROMPT[..6].iter().enumerate() {
        single.forward(token, pos);
    }
    let (token, value) = single.forward_greedy(PROMPT[6], 6);
    assert_eq!(expected[token as usize], value);
    assert!(expected.iter().all(|&l| l <= value));

    // A whole-prompt prefill starts a new context.
    assert_eq!(whole.forward_prefill(&PROMPT).data(), expected);
}

#[test]
fn reuse_extends_a_prefix_or_starts_over() {
    let mut m = model();
    m.forward_prefill(&PROMPT[..4]);
    assert_eq!(m.retain_kv_prefix(&PROMPT), 4);
    let reused = m.forward_prefill_chunk(&PROMPT[4..]).unwrap();
    let expected = model().forward_prefill(&PROMPT);
    assert_eq!(reused.data(), expected.data());

    // The state cannot go back to a shorter prefix.
    assert_eq!(m.retain_kv_prefix(&[3, 1, 4, 8]), 0);
    assert!(m.kv_cache().is_empty());
    let restarted = m.forward_prefill_chunk(&PROMPT).unwrap();
    assert_eq!(restarted.data(), expected.data());
}

#[test]
fn speculation_is_off_because_it_rolls_back() {
    let run = |speculative: bool, self_speculative: bool| {
        let mut m = model();
        let params = SamplingParams {
            temperature: 0.0,
            speculative,
            self_speculative,
            ..Default::default()
        };
        let mut generator = Generator::new(&mut m, params);
        generator.generate(&PROMPT, 20, None, || 0.5, |_, _| true)
    };
    let expected = run(false, false);
    assert_eq!(expected.len(), 20);
    assert_eq!(run(true, false), expected);
    assert_eq!(run(false, true), expected);
}
