//! Prefill matmul microbenchmark: the blocked Q8_0 GEMM (`flare_core::gemm`)
//! against the previous 4/2-token matvec tiles, on the projection shapes of
//! SmolLM2-135M and Qwen3-0.6B.
//!
//! ```text
//! cargo run -p flarellm-core --example prefill_gemm_bench --release -- [batch...]
//! ```
//!
//! The two paths run interleaved, best of 7 each, so a busy machine affects
//! both alike; the ratio is the number to read.

use std::time::Instant;

use flare_core::gemm::{gemm_q8_0, PackedActivations};
use flare_core::model::{batched_q8_0_matvec_tiles, quantize_matrix_q8_0};

fn pseudo(n: usize, seed: u32) -> Vec<f32> {
    let mut x = seed.wrapping_mul(2_654_435_761).max(1);
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as f32 / u32::MAX as f32) * 2.0 - 1.0
        })
        .collect()
}

fn main() {
    let batches: Vec<usize> = std::env::args()
        .skip(1)
        .filter_map(|a| a.parse().ok())
        .collect();
    let batches = if batches.is_empty() {
        vec![64, 128, 512]
    } else {
        batches
    };
    // (label, rows, cols)
    let shapes = [
        ("smollm2 qkv", 960, 576),
        ("smollm2 gate", 1536, 576),
        ("smollm2 down", 576, 1536),
        ("qwen3 qkv", 4096, 1024),
        ("qwen3 gate", 3072, 1024),
        ("qwen3 down", 1024, 3072),
    ];
    println!(
        "{:<14} {:>6} {:>10} {:>10} {:>7} {:>9}",
        "shape", "batch", "tiles ms", "gemm ms", "ratio", "GMAC/s"
    );
    for &(label, rows, cols) in &shapes {
        let w = quantize_matrix_q8_0(&pseudo(rows * cols, 1), rows, cols);
        for &batch in &batches {
            let x = pseudo(batch * cols, 2);
            let mut out = vec![0.0f32; batch * rows];
            let mut best_tiles = f64::MAX;
            let mut best_gemm = f64::MAX;
            for _ in 0..7 {
                let t = Instant::now();
                let r = batched_q8_0_matvec_tiles(&w, &x, batch);
                best_tiles = best_tiles.min(t.elapsed().as_secs_f64());
                std::hint::black_box(r);
                let t = Instant::now();
                let acts = PackedActivations::new(&x, batch, cols);
                gemm_q8_0(&w.data, rows, &acts, &mut out);
                best_gemm = best_gemm.min(t.elapsed().as_secs_f64());
                std::hint::black_box(&out);
            }
            let macs = (rows * cols * batch) as f64;
            println!(
                "{:<14} {:>6} {:>10.2} {:>10.2} {:>6.2}x {:>9.1}",
                label,
                batch,
                best_tiles * 1e3,
                best_gemm * 1e3,
                best_tiles / best_gemm,
                macs / best_gemm / 1e9
            );
        }
    }
}
