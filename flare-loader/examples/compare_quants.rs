//! Compare two quantizations of one model on short texts, on the native CPU.
//!
//! `cargo run --release -p flarellm-loader --example compare_quants -- \
//!     BASELINE.gguf CANDIDATE.gguf tokenizer.json [TEXTS.json]`
//!
//! `TEXTS.json` is an array of strings (default: `compare_quants_texts.json`
//! next to this file). Each text is one teacher-forced sequence after BOS.
//! Reported per text and overall: mean negative log-likelihood of the text under
//! each file, mean KL divergence from baseline to candidate, and how often both
//! pick the same top token.
use flare_core::{
    model::Model,
    tokenizer::{BpeTokenizer, Tokenizer},
};
use flare_loader::{mmap::open_gguf, weights::load_model_weights_zero_copy};

type Error = Box<dyn std::error::Error>;

const DEFAULT_TEXTS: &str = include_str!("compare_quants_texts.json");
const CONTEXT: usize = 512;

fn load(path: &str) -> Result<Model, Error> {
    let start = std::time::Instant::now();
    let (gguf, source) = open_gguf(path)?;
    let mut config = gguf.to_model_config()?;
    config.max_seq_len = CONTEXT;
    let loaded = load_model_weights_zero_copy(&gguf, source)?;
    let mut model = Model::new(config, loaded.weights);
    if let Some(raw) = loaded.raw_layers {
        model.set_raw_weights(raw);
    }
    if let Some(embedding) = loaded.token_embedding {
        model.set_quantized_token_embedding(embedding)?;
    }
    if let Some(output) = loaded.output {
        model.set_quantized_output_weight(output)?;
    }
    eprintln!("{path}: loaded in {:.2?}", start.elapsed());
    Ok(model)
}

fn log_softmax(logits: &[f32]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f64 = logits.iter().map(|&x| f64::from(x - max).exp()).sum();
    let log_sum = sum.ln();
    logits
        .iter()
        .map(|&x| f64::from(x - max) - log_sum)
        .collect()
}

fn argmax(values: &[f64]) -> usize {
    let mut best = 0;
    for (i, value) in values.iter().enumerate() {
        if *value > values[best] {
            best = i;
        }
    }
    best
}

#[derive(Default)]
struct Totals {
    tokens: usize,
    nll: [f64; 2],
    kl: f64,
    same_top: usize,
}

impl Totals {
    fn print(&self, label: &str) {
        let n = self.tokens as f64;
        println!(
            "{label:>8} {:>6} {:>9.4} {:>9.4} {:>+8.4} {:>8.4} {:>7.1}%",
            self.tokens,
            self.nll[0] / n,
            self.nll[1] / n,
            (self.nll[1] - self.nll[0]) / n,
            self.kl / n,
            100.0 * self.same_top as f64 / n
        );
    }
}

fn main() -> Result<(), Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [baseline, candidate, tokenizer, rest @ ..] = args.as_slice() else {
        return Err(
            "usage: compare_quants BASELINE.gguf CANDIDATE.gguf tokenizer.json [TEXTS.json]".into(),
        );
    };
    let texts: Vec<String> = match rest.first() {
        Some(path) => serde_json::from_str(&std::fs::read_to_string(path)?)?,
        None => serde_json::from_str(DEFAULT_TEXTS)?,
    };
    let tokenizer = BpeTokenizer::from_json(&std::fs::read_to_string(tokenizer)?)?;
    let bos = open_gguf(baseline)?
        .0
        .metadata
        .get("tokenizer.ggml.bos_token_id")
        .and_then(|v| v.as_u32());
    let mut models = [load(baseline)?, load(candidate)?];

    println!("    text tokens  nll base  nll cand     diff       KL same top");
    let mut all = Totals::default();
    for (index, text) in texts.iter().enumerate() {
        let mut ids: Vec<u32> = bos.into_iter().collect();
        ids.extend(tokenizer.encode(text)?);
        ids.truncate(CONTEXT);
        let mut part = Totals::default();
        models.iter_mut().for_each(Model::reset);
        for (pos, pair) in ids.windows(2).enumerate() {
            let [a, b] = [0, 1].map(|m| log_softmax(models[m].forward(pair[0], pos).data()));
            let next = pair[1] as usize;
            part.tokens += 1;
            part.nll[0] -= a[next];
            part.nll[1] -= b[next];
            part.kl += a
                .iter()
                .zip(&b)
                .map(|(p, q)| p.exp() * (p - q))
                .sum::<f64>();
            part.same_top += usize::from(argmax(&a) == argmax(&b));
        }
        part.print(&index.to_string());
        all.tokens += part.tokens;
        all.nll[0] += part.nll[0];
        all.nll[1] += part.nll[1];
        all.kl += part.kl;
        all.same_top += part.same_top;
    }
    all.print("all");
    Ok(())
}
