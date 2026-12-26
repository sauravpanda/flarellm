use super::gpu::{GpuGraph, GpuLastToken, GpuOp};
use super::ArchGraph;
use crate::config::ModelConfig;
use crate::error::ModelError;
use crate::generate::Generator;
use crate::model::{ComputeBackend, ComputeError, GpuOutputHead, Model, ModelWeights};
use crate::sampling::SamplingParams;
use crate::tensor::Tensor;
use std::sync::{Arc, Mutex};

const VOCAB: usize = 16;

/// A recurrent toy: every token changes one number, which cannot be undone.
#[derive(Default)]
struct Recurrent {
    state: u64,
    len: usize,
    allocated: usize,
    gpu: bool,
    /// A token whose input row cannot be read for the GPU.
    unreadable: Option<u32>,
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

    fn gpu_graph(&self) -> Option<GpuGraph<'_>> {
        self.gpu
            .then(|| GpuGraph::new(1, &[1.0], 1e-5, GpuOutputHead::F32(&[0.0; VOCAB])))
    }

    fn gpu_input(&self, tokens: &[u32]) -> Result<Vec<f32>, ModelError> {
        if tokens.iter().any(|&t| Some(t) == self.unreadable) {
            return Err(ModelError::WeightRead("the file is gone".into()));
        }
        Ok(tokens.iter().map(|&t| t as f32).collect())
    }
}

/// What a [`ToyGpu`] did, seen from outside the model.
#[derive(Default)]
struct ToyGpuState {
    graph: Recurrent,
    uploaded: bool,
    /// Tokens per call.
    calls: Vec<usize>,
    fail_next: bool,
}

/// Runs the toy as a GPU would, with its own state.
struct ToyGpu(Arc<Mutex<ToyGpuState>>);

impl ComputeBackend for ToyGpu {
    fn matmul(&self, _: &Tensor, _: &Tensor, _: &mut Tensor) {
        unreachable!("the graph runs as a whole")
    }
    fn rmsnorm(&self, _: &Tensor, _: &Tensor, _: f32, _: &mut Tensor) {
        unreachable!("the graph runs as a whole")
    }
    fn rope(&self, _: &mut Tensor, _: &mut Tensor, _: usize, _: usize, _: f32) {
        unreachable!("the graph runs as a whole")
    }
    fn softmax(&self, _: &mut Tensor) {
        unreachable!("the graph runs as a whole")
    }
    fn silu_mul(&self, _: &Tensor, _: &Tensor, _: &mut Tensor) {
        unreachable!("the graph runs as a whole")
    }
    fn supports_gpu_forward(&self) -> bool {
        true
    }
    fn has_gpu_weights(&self) -> bool {
        self.0.lock().unwrap().uploaded
    }
    fn upload_graph(&self, graph: &GpuGraph<'_>) -> bool {
        graph.validate().unwrap();
        self.0.lock().unwrap().uploaded = true;
        true
    }
    fn forward_graph_gpu(
        &self,
        input: &[f32],
        start: usize,
    ) -> Result<Option<Vec<f32>>, ComputeError> {
        let mut gpu = self.0.lock().unwrap();
        if std::mem::take(&mut gpu.fail_next) {
            return Err(ComputeError::Gpu("lost".into()));
        }
        if start == 0 {
            gpu.graph.reset();
        }
        let tokens: Vec<u32> = input.iter().map(|&t| t as u32).collect();
        gpu.calls.push(tokens.len());
        Ok(Some(gpu.graph.forward(&tokens, start)))
    }
    fn name(&self) -> &'static str {
        "toy-gpu"
    }
}

/// A model on the toy GPU, and the GPU's side of it.
fn gpu_model() -> (Model, Arc<Mutex<ToyGpuState>>) {
    gpu_model_with(None)
}

fn gpu_model_with(unreadable: Option<u32>) -> (Model, Arc<Mutex<ToyGpuState>>) {
    let mut m = model_with(Recurrent {
        gpu: true,
        unreadable,
        ..Default::default()
    });
    let state = Arc::default();
    m.set_backend(Box::new(ToyGpu(Arc::clone(&state))));
    m.reset();
    assert_eq!(m.backend().name(), "toy-gpu");
    (m, state)
}

fn model() -> Model {
    model_with(Recurrent::default())
}

fn model_with(graph: Recurrent) -> Model {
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
    Model::new(config, ModelWeights::from_graph(Box::new(graph)))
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

#[test]
fn a_graph_runs_on_the_gpu_and_continues_there() {
    let expected = model().forward_prefill(&PROMPT).data().to_vec();
    let (mut m, gpu) = gpu_model();
    m.forward_prefill_chunk(&PROMPT[..3]).unwrap();
    m.forward_prefill_chunk(&PROMPT[3..6]).unwrap();
    assert_eq!(m.forward(PROMPT[6], 6).data(), expected);
    assert_eq!(gpu.lock().unwrap().calls, [3, 3, 1]);

    // Extended, then edited: the second starts over.
    let longer: Vec<u32> = PROMPT.into_iter().chain([8, 8]).collect();
    assert_eq!(m.retain_kv_prefix(&longer), PROMPT.len());
    m.forward_prefill_chunk(&longer[PROMPT.len()..]).unwrap();
    assert_eq!(m.retain_kv_prefix(&PROMPT), 0);
    let restarted = ready(m.forward_prefill_chunk_async(&PROMPT)).unwrap();
    assert_eq!(restarted.data(), expected);
    // A whole prompt starts over by itself.
    assert_eq!(m.forward_prefill(&PROMPT).data(), expected);

    // Decoding continues past the context length; a longer prompt does not fit
    // and runs on the CPU.
    let long: Vec<u32> = (0..70).map(|i| i % 16).collect();
    let mut cpu = model();
    let mut logits = m.forward_prefill(&long[..60]).data().to_vec();
    let mut wanted = cpu.forward_prefill(&long[..60]).data().to_vec();
    for (pos, &token) in long.iter().enumerate().skip(60) {
        assert_eq!(logits, wanted);
        logits = m.forward(token, pos).data().to_vec();
        wanted = cpu.forward(token, pos).data().to_vec();
    }
    assert_eq!(logits, wanted);
    let calls = gpu.lock().unwrap().calls.len();
    assert_eq!(m.forward_prefill(&long).data(), wanted);
    assert_eq!(gpu.lock().unwrap().calls.len(), calls);
}

#[test]
fn a_graph_without_a_gpu_version_stays_on_the_cpu() {
    let mut m = model();
    assert!(!m.graph_supports_gpu());
    let gpu: Arc<Mutex<ToyGpuState>> = Arc::default();
    m.set_backend(Box::new(ToyGpu(Arc::clone(&gpu))));
    assert_eq!(m.backend().name(), "cpu");
    assert!(!gpu.lock().unwrap().uploaded);
}

#[test]
fn a_failed_gpu_loses_the_context_and_leaves_the_cpu() {
    let expected = model().forward_prefill(&PROMPT).data().to_vec();

    // A new prompt continues on the CPU.
    let (mut m, gpu) = gpu_model();
    gpu.lock().unwrap().fail_next = true;
    assert_eq!(m.forward_prefill_chunk(&PROMPT).unwrap().data(), expected);
    assert_eq!(m.backend().name(), "cpu");

    // Anything that needs the lost state is an error, then starts over.
    for decode in [false, true] {
        let (mut m, gpu) = gpu_model();
        m.forward_prefill_chunk(&PROMPT[..6]).unwrap();
        gpu.lock().unwrap().fail_next = true;
        if decode {
            assert!(ready(m.try_forward_async(PROMPT[6], 6)).is_err());
        } else {
            let error = m.forward_prefill_chunk(&PROMPT[6..]).unwrap_err();
            assert!(matches!(error, ModelError::GpuContextLost(_)), "{error}");
        }
        assert_eq!(m.backend().name(), "cpu");
        assert!(m.kv_cache().is_empty());
        assert_eq!(m.forward_prefill_chunk(&PROMPT).unwrap().data(), expected);
    }
}

#[test]
fn a_failed_read_for_the_gpu_is_an_error_and_starts_over() {
    let expected = model().forward_prefill(&PROMPT).data().to_vec();
    let (mut m, gpu) = gpu_model_with(Some(7));
    let is_read_error = |error: &ModelError| matches!(error, ModelError::WeightRead(_));
    for fed in [0, 3] {
        m.reset();
        if fed > 0 {
            m.forward_prefill_chunk(&PROMPT[..fed]).unwrap();
        }
        let error = m.forward_prefill_chunk(&[7]).unwrap_err();
        assert!(is_read_error(&error), "{error}");
        assert!(m.kv_cache().is_empty() && !m.has_error());
        if fed > 0 {
            m.forward_prefill_chunk(&PROMPT[..fed]).unwrap();
        }
        let error = ready(m.forward_prefill_chunk_async(&[7])).unwrap_err();
        assert!(is_read_error(&error), "{error}");
    }

    // The async method for one token reports it instead of returning logits.
    m.forward_prefill(&PROMPT);
    let error = ready(m.try_forward_async(7, PROMPT.len())).unwrap_err();
    assert!(matches!(error, ComputeError::WeightRead(_)), "{error}");
    assert!(m.kv_cache().is_empty() && !m.has_error());

    // Methods without an error result keep it, and do not continue without the
    // lost context.
    m.forward_prefill(&PROMPT);
    let calls = gpu.lock().unwrap().calls.len();
    m.forward(7, PROMPT.len());
    m.forward(1, PROMPT.len() + 1);
    assert_eq!(gpu.lock().unwrap().calls.len(), calls);
    assert!(is_read_error(&m.take_error().unwrap()));

    // The GPU is still there.
    m.reset();
    assert_eq!(m.forward_prefill(&PROMPT).data(), expected);
    assert_eq!(gpu.lock().unwrap().calls.len(), calls + 1);
    assert!(!m.has_error());
}

#[test]
fn the_last_token_part_of_a_graph_is_checked() {
    let check = |first_op: usize, widths: [usize; 2], append_last: bool| {
        let mut g = GpuGraph::new(8, &[1.0; 8], 1e-5, GpuOutputHead::F32(&[0.0; 8]));
        let [from, to] = widths.map(|width| g.scratch(width));
        let state = g.state(4, 8, true);
        let append = GpuOp::Append {
            input: g.input,
            state,
        };
        let add = GpuOp::AddScaled {
            input: g.input,
            data: g.scratch(8),
            scale: 0.5,
        };
        g.ops = match append_last {
            true => vec![add, append],
            false => vec![append, add],
        };
        g.last_token = Some(GpuLastToken {
            first_op,
            rows: vec![(from, to)],
        });
        g.validate()
    };
    assert_eq!(check(1, [8, 8], false), Ok(()));
    assert_eq!(check(2, [8, 8], true), Ok(()));
    for (error, invalid) in [
        ("writes state", check(1, [8, 8], true)),
        ("does not fit", check(1, [8, 4], false)),
        ("starts after", check(3, [8, 8], false)),
    ] {
        let message = invalid.unwrap_err();
        assert!(message.contains(error), "{message}");
    }
}

/// Finish a future that never waits, as those of the toy.
fn ready<T>(future: impl std::future::Future<Output = T>) -> T {
    let mut future = std::pin::pin!(future);
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    match future.as_mut().poll(&mut context) {
        std::task::Poll::Ready(value) => value,
        std::task::Poll::Pending => panic!("the toy GPU never waits"),
    }
}
