//! CPU attention microbenchmark (`flare_core::attention::causal_attention`)
//! on SmolLM2-135M and Qwen3-0.6B head shapes: causal prefill of N tokens
//! and one decode step over an N-token cache. Best of 7, per layer.
//!
//! ```text
//! cargo run -p flarellm-core --example attention_bench --release -- [n...]
//! ```

use std::time::Instant;

use flare_core::attention::{causal_attention, AttentionShape};

fn main() {
    let ns: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let ns = if ns.is_empty() {
        vec![128, 512, 2048]
    } else {
        ns
    };
    println!(
        "{:<8} {:>6} {:>8} {:>12} {:>12}",
        "model", "n", "mode", "ms/layer", "GFLOP/s"
    );
    for &(label, nh, nkv, hd) in &[("smollm2", 9, 3, 64), ("qwen3", 16, 8, 128)] {
        for &n in &ns {
            for &decode in &[false, true] {
                let n_q = if decode { 1 } else { n };
                let s = AttentionShape {
                    n_q,
                    n_kv: n,
                    num_heads: nh,
                    num_kv_heads: nkv,
                    head_dim: hd,
                    softcap: 0.0,
                };
                let q: Vec<f32> = (0..n_q * nh * hd).map(|i| (i % 7) as f32 * 0.1).collect();
                let kv: Vec<f32> = (0..n * nkv * hd).map(|i| (i % 5) as f32 * 0.1).collect();
                let mut out = vec![0.0f32; n_q * nh * hd];
                let mut best = f64::MAX;
                for _ in 0..7 {
                    let t = Instant::now();
                    causal_attention(&q, &kv, &kv, s, &mut out);
                    best = best.min(t.elapsed().as_secs_f64());
                    std::hint::black_box(&out);
                }
                // QK and PV, 2 flops per MAC, causal half for prefill.
                let pairs = if decode {
                    n as f64
                } else {
                    (n * (n + 1) / 2) as f64
                };
                let flops = 4.0 * pairs * (nh * hd) as f64;
                println!(
                    "{:<8} {:>6} {:>8} {:>12.3} {:>12.1}",
                    label,
                    n,
                    if decode { "decode" } else { "prefill" },
                    best * 1e3,
                    flops / best / 1e9
                );
            }
        }
    }
}
