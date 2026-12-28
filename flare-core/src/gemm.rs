//! Cache-blocked quantized GEMM for batched prefill: Q8_0 and Q4_0 here, Q4_K and Q6_K
//! in `gemm/kquant.rs`.
//!
//! Prefill multiplies one weight matrix by every prompt token. Running it as
//! a sequence of 2- or 4-token matvecs re-streams the whole weight matrix
//! `batch / tile` times. This module computes the product as a real GEMM
//! instead:
//!
//! * the activations are quantized to Q8_0 once (`PackedActivations`), with
//!   the batch padded to a multiple of four tokens;
//! * the output is split into tasks of (row block × token block) that run in
//!   parallel on rayon (native, or wasm32 with `wasm_threads`);
//! * inside a task a panel of weight rows small enough to stay in L1 is
//!   multiplied against every token of the task, four tokens at a time, so
//!   each weight byte is fetched from memory once per token block rather
//!   than once per token tile.
//!
//! Microkernels: NEON SDOT (2 rows × 4 tokens), NEON i8mm SMMLA (2 × 4, when
//! the CPU has FEAT_I8MM), AVX2 (1 × 4), WASM SIMD128 (2 × 4, i16 `extmul`
//! pairs) and a scalar fallback. Every kernel sums each 32-wide
//! block in exact int32 and applies `weight_scale * token_scale` once per
//! block, the same arithmetic as the single-token Q8_0 kernels.

use crate::model::{f16_to_f32_inline, quantize_input_q8_0_into, QuantizedInput};
#[cfg(target_arch = "aarch64")]
use crate::model::{ggml_vdotq_s32, with_sdot};

mod kquant;
pub use kquant::{gemm_q4k, gemm_q6k};

const QK: usize = 32;
const BLOCK_BYTES: usize = 34;
const Q4_0_BLOCK_BYTES: usize = 18;
/// Tokens per microkernel call.
pub const TG: usize = 4;
/// Smallest batch routed to the GEMM; smaller batches use the matvec tiles.
pub const MIN_BATCH: usize = 4;
/// Target size of the weight panel a task keeps hot while it walks its
/// tokens. Well inside the 128 KiB L1D of Apple P-cores and the 32–48 KiB
/// L1D of x86 cores' L1+L2 working set.
const PANEL_BYTES: usize = 32 * 1024;
/// Tokens per task (in groups of `TG`). Activations for this many tokens
/// (`TOKEN_BLOCK * cols` bytes) stay in L2 while a task walks its rows.
const TOKEN_BLOCK_GROUPS: usize = 32;
/// Below this many multiply-adds the rayon dispatch costs more than it saves.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm_threads"))]
const PARALLEL_MIN_MACS: usize = 1 << 21;
/// Activation elements above which quantization runs on the workers.
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm_threads"))]
const PARALLEL_PACK_MIN: usize = 1 << 16;

/// A batch of activation rows quantized to Q8_0, padded to a multiple of
/// four tokens with zero rows.
pub struct PackedActivations {
    batch: usize,
    groups: usize,
    blocks: usize,
    /// `[padded_batch][cols]` int8 quants, token-contiguous.
    quants: Vec<i8>,
    /// `[padded_batch][blocks]` per-token block scales.
    scales: Vec<f32>,
    /// `[groups][blocks][TG]`: the four tokens' scales of one block next to
    /// each other, so a kernel loads them as one vector. Only the SIMD
    /// kernels read it.
    #[cfg(any(
        target_arch = "aarch64",
        target_arch = "x86_64",
        all(target_arch = "wasm32", target_feature = "simd128")
    ))]
    scales4: Vec<f32>,
}

impl PackedActivations {
    /// Quantizes `input` (`[batch][cols]`, row-major) to Q8_0.
    ///
    /// `cols` must be a multiple of 32.
    pub fn new(input: &[f32], batch: usize, cols: usize) -> Self {
        debug_assert_eq!(cols % QK, 0);
        debug_assert_eq!(input.len(), batch * cols);
        let blocks = cols / QK;
        let groups = batch.div_ceil(TG);
        let padded = groups * TG;
        let mut quants = vec![0i8; padded * cols];
        let mut scales = vec![0.0f32; padded * blocks];
        // Tokens are quantized independently (in parallel for big batches)
        // with the same routine as the single-token kernels.
        let quantize = |(x, (q, s)): (&[f32], (&mut [i8], &mut [f32]))| {
            let mut preq = QuantizedInput {
                scales: vec![0.0; blocks],
                quants: vec![0; cols],
                blocks_per_row: blocks,
            };
            quantize_input_q8_0_into(x, &mut preq);
            q.copy_from_slice(&preq.quants);
            s.copy_from_slice(&preq.scales);
        };
        let (x, q, s) = (
            &input[..batch * cols],
            &mut quants[..batch * cols],
            &mut scales[..batch * blocks],
        );
        #[cfg(any(not(target_arch = "wasm32"), feature = "wasm_threads"))]
        let parallel = batch * cols >= PARALLEL_PACK_MIN;
        #[cfg(all(target_arch = "wasm32", not(feature = "wasm_threads")))]
        let parallel = false;
        if parallel {
            #[cfg(any(not(target_arch = "wasm32"), feature = "wasm_threads"))]
            {
                use rayon::prelude::*;
                x.par_chunks(cols)
                    .zip(q.par_chunks_mut(cols).zip(s.par_chunks_mut(blocks)))
                    .for_each(quantize);
            }
        } else {
            x.chunks(cols)
                .zip(q.chunks_mut(cols).zip(s.chunks_mut(blocks)))
                .for_each(quantize);
        }
        #[cfg(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        ))]
        let scales4 = {
            let mut scales4 = vec![0.0f32; groups * blocks * TG];
            for g in 0..groups {
                for b in 0..blocks {
                    for i in 0..TG {
                        scales4[(g * blocks + b) * TG + i] = scales[(g * TG + i) * blocks + b];
                    }
                }
            }
            scales4
        };
        Self {
            batch,
            groups,
            blocks,
            quants,
            scales,
            #[cfg(any(
                target_arch = "aarch64",
                target_arch = "x86_64",
                all(target_arch = "wasm32", target_feature = "simd128")
            ))]
            scales4,
        }
    }

    fn cols(&self) -> usize {
        self.blocks * QK
    }
}

/// Raw output pointer shared by the GEMM tasks. Each task writes only the
/// `(token, row)` cells of its own disjoint (token block × row block) tile.
#[derive(Clone, Copy)]
struct OutPtr(*mut f32);
// SAFETY: tasks write disjoint cells (see `run_task`), and the pointer
// outlives every task because `gemm_q8_0` joins them before returning.
unsafe impl Send for OutPtr {}
unsafe impl Sync for OutPtr {}

impl OutPtr {
    /// # Safety
    /// `idx` is in bounds of the output and no other task writes it.
    #[inline(always)]
    unsafe fn write(self, idx: usize, v: f32) {
        *self.0.add(idx) = v;
    }
}

/// `output[t * rows + r] = dot(weight row r, input token t)` for a Q8_0
/// weight of `rows` rows (`blocks` 34-byte blocks each).
///
/// `output` must hold `acts.batch * rows` floats. Returns without writing
/// anything when the weight bytes are too short for the shape.
pub fn gemm_q8_0(weight: &[u8], rows: usize, acts: &PackedActivations, output: &mut [f32]) {
    let blocks = acts.blocks;
    let row_bytes = blocks * BLOCK_BYTES;
    if weight.len() < rows * row_bytes || output.len() < acts.batch * rows || acts.batch == 0 {
        debug_assert!(false, "gemm_q8_0: inconsistent shapes");
        return;
    }
    gemm_q8_0_with(Kernel::detect(), weight, rows, acts, output);
}

/// [`gemm_q8_0`] with a given microkernel (tests force each available one).
fn gemm_q8_0_with(
    kernel: Kernel,
    weight: &[u8],
    rows: usize,
    acts: &PackedActivations,
    output: &mut [f32],
) {
    let row_bytes = acts.blocks * BLOCK_BYTES;
    let panel = (PANEL_BYTES / row_bytes.max(1)).clamp(2, 64) & !1;
    let out = OutPtr(output.as_mut_ptr());
    run_grid(rows, acts, panel, |r, g| {
        run_task(kernel, weight, 0, rows, acts, out, r, g, panel)
    });
}

/// As [`gemm_q8_0`], for a Q4_0 weight (`blocks` 18-byte blocks per row).
///
/// A Q4_0 block is a Q8_0 block with its quants in nibbles, so each panel is
/// unpacked to Q8_0 once and multiplied by every token of the task.
pub fn gemm_q4_0(weight: &[u8], rows: usize, acts: &PackedActivations, output: &mut [f32]) {
    let q4_row_bytes = acts.blocks * Q4_0_BLOCK_BYTES;
    if weight.len() < rows * q4_row_bytes || output.len() < acts.batch * rows || acts.batch == 0 {
        debug_assert!(false, "gemm_q4_0: inconsistent shapes");
        return;
    }
    gemm_q4_0_with(Kernel::detect(), weight, rows, acts, output);
}

/// [`gemm_q4_0`] with a given microkernel (tests force each available one).
fn gemm_q4_0_with(
    kernel: Kernel,
    weight: &[u8],
    rows: usize,
    acts: &PackedActivations,
    output: &mut [f32],
) {
    let q4_row_bytes = acts.blocks * Q4_0_BLOCK_BYTES;
    let row_bytes = acts.blocks * BLOCK_BYTES;
    let panel = (PANEL_BYTES / row_bytes.max(1)).clamp(2, 64) & !1;
    let out = OutPtr(output.as_mut_ptr());
    run_grid(rows, acts, panel, |r, g| {
        let mut unpacked = vec![0u8; panel * row_bytes];
        for first in r.clone().step_by(panel) {
            let end = (first + panel).min(r.end);
            unpack_q4_0(
                &weight[first * q4_row_bytes..end * q4_row_bytes],
                &mut unpacked,
            );
            run_task(
                kernel,
                &unpacked,
                first,
                rows,
                acts,
                out,
                first..end,
                g.clone(),
                panel,
            );
        }
    });
}

/// Rewrites Q4_0 blocks as Q8_0 blocks with the same scales and values.
// Clippy 1.100 suggests `as_chunks`, which needs Rust 1.88; the MSRV is 1.85.
#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
fn unpack_q4_0(q4: &[u8], q8: &mut [u8]) {
    let blocks = q4.chunks_exact(Q4_0_BLOCK_BYTES);
    for (src, dst) in blocks.zip(q8.chunks_exact_mut(BLOCK_BYTES)) {
        let (scale, quants) = dst.split_at_mut(2);
        scale.copy_from_slice(&src[..2]);
        let (low, high) = quants.split_at_mut(QK / 2);
        for ((&q, l), h) in src[2..].iter().zip(low).zip(high) {
            *l = (q & 0x0F).wrapping_sub(8);
            *h = (q >> 4).wrapping_sub(8);
        }
    }
}

/// Splits `rows × token groups` into tasks of whole `panel`s × up to
/// `TOKEN_BLOCK_GROUPS` groups and runs `task(rows, groups)` for each, in
/// parallel when the work is large enough.
fn run_grid<F>(rows: usize, acts: &PackedActivations, panel: usize, task: F)
where
    F: Fn(std::ops::Range<usize>, std::ops::Range<usize>) + Sync,
{
    let token_block = TOKEN_BLOCK_GROUPS.min(acts.groups);
    let n_token_blocks = acts.groups.div_ceil(token_block);
    let threads = worker_threads();
    let macs = rows * acts.batch * acts.cols();
    let row_block = if threads <= 1 || !parallel_worth_it(macs) {
        rows
    } else {
        let want_tasks = threads * 3;
        let n_row_blocks = want_tasks.div_ceil(n_token_blocks).max(1);
        // Whole panels per task, at least one.
        rows.div_ceil(n_row_blocks).div_ceil(panel).max(1) * panel
    };
    let n_row_blocks = rows.div_ceil(row_block);
    let n_tasks = n_token_blocks * n_row_blocks;
    let one = |i: usize| {
        let tb = i % n_token_blocks;
        let rb = i / n_token_blocks;
        let g0 = tb * token_block;
        let g1 = (g0 + token_block).min(acts.groups);
        let r0 = rb * row_block;
        task(r0..(r0 + row_block).min(rows), g0..g1);
    };
    #[cfg(any(not(target_arch = "wasm32"), feature = "wasm_threads"))]
    if n_tasks > 1 {
        use rayon::prelude::*;
        (0..n_tasks).into_par_iter().for_each(one);
        return;
    }
    (0..n_tasks).for_each(one);
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm_threads"))]
fn worker_threads() -> usize {
    rayon::current_num_threads()
}

#[cfg(all(target_arch = "wasm32", not(feature = "wasm_threads")))]
fn worker_threads() -> usize {
    1
}

#[cfg(any(not(target_arch = "wasm32"), feature = "wasm_threads"))]
fn parallel_worth_it(macs: usize) -> bool {
    macs >= PARALLEL_MIN_MACS
}

#[cfg(all(target_arch = "wasm32", not(feature = "wasm_threads")))]
fn parallel_worth_it(_macs: usize) -> bool {
    false
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Kernel {
    #[cfg(target_arch = "aarch64")]
    Sdot,
    #[cfg(target_arch = "aarch64")]
    Smmla,
    #[cfg(target_arch = "x86_64")]
    Avx2,
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    Simd128,
    #[allow(dead_code)]
    Scalar,
}

impl Kernel {
    /// Every kernel this CPU can run, best first.
    #[cfg(test)]
    fn available() -> Vec<Self> {
        let mut all = vec![Self::detect()];
        #[cfg(target_arch = "aarch64")]
        all.push(Kernel::Sdot);
        all.push(Kernel::Scalar);
        all.dedup();
        all
    }

    fn detect() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("i8mm") {
                return Kernel::Smmla;
            }
            Kernel::Sdot
        }
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
            {
                return Kernel::Avx2;
            }
            Kernel::Scalar
        }
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        {
            Kernel::Simd128
        }
        #[cfg(not(any(
            target_arch = "aarch64",
            target_arch = "x86_64",
            all(target_arch = "wasm32", target_feature = "simd128")
        )))]
        {
            Kernel::Scalar
        }
    }
}

/// One task: rows `rows_range` × token groups `groups_range`. `weight` starts
/// at row `first_row`.
#[allow(clippy::too_many_arguments)]
fn run_task(
    kernel: Kernel,
    weight: &[u8],
    first_row: usize,
    rows: usize,
    acts: &PackedActivations,
    out: OutPtr,
    rows_range: std::ops::Range<usize>,
    groups_range: std::ops::Range<usize>,
    panel: usize,
) {
    let blocks = acts.blocks;
    let row_bytes = blocks * BLOCK_BYTES;
    let mut wscales = vec![0.0f32; panel * blocks];
    let row = |r: usize| &weight[(r - first_row) * row_bytes..(r - first_row + 1) * row_bytes];
    let mut p0 = rows_range.start;
    while p0 < rows_range.end {
        let p1 = (p0 + panel).min(rows_range.end);
        // Weight scales of the panel, converted once and reused for every
        // token of the task.
        for r in p0..p1 {
            let rb = row(r);
            let dst = &mut wscales[(r - p0) * blocks..(r - p0 + 1) * blocks];
            for (b, s) in dst.iter_mut().enumerate() {
                let o = b * BLOCK_BYTES;
                *s = f16_to_f32_inline(u16::from_le_bytes([rb[o], rb[o + 1]]));
            }
        }
        for g in groups_range.clone() {
            let valid = (acts.batch - g * TG).min(TG);
            let mut r = p0;
            while r < p1 {
                let two = r + 1 < p1;
                let ws0 = &wscales[(r - p0) * blocks..(r - p0 + 1) * blocks];
                let w0 = row(r);
                let res = if two {
                    let ws1 = &wscales[(r + 1 - p0) * blocks..(r + 2 - p0) * blocks];
                    let w1 = row(r + 1);
                    tile_2x4(kernel, w0, w1, ws0, ws1, acts, g)
                } else {
                    [tile_1x4(kernel, w0, ws0, acts, g), [0.0; TG]]
                };
                for (i, row_vals) in res.iter().enumerate().take(if two { 2 } else { 1 }) {
                    for (t, &v) in row_vals.iter().enumerate().take(valid) {
                        let idx = (g * TG + t) * rows + r + i;
                        // SAFETY: `idx < batch * rows <= output.len()` (checked
                        // in `gemm_q8_0` and `gemm_q4_0`), and only this task writes rows
                        // `rows_range` of tokens `groups_range`.
                        unsafe { out.write(idx, v) };
                    }
                }
                r += if two { 2 } else { 1 };
            }
        }
        p0 = p1;
    }
}

/// Token `g * TG + i`'s quants and scales.
#[inline(always)]
fn token(acts: &PackedActivations, g: usize, i: usize) -> (&[i8], &[f32]) {
    let t = g * TG + i;
    let cols = acts.cols();
    (
        &acts.quants[t * cols..(t + 1) * cols],
        &acts.scales[t * acts.blocks..(t + 1) * acts.blocks],
    )
}

#[cfg(any(
    target_arch = "aarch64",
    target_arch = "x86_64",
    all(target_arch = "wasm32", target_feature = "simd128")
))]
#[inline(always)]
fn scales4(acts: &PackedActivations, g: usize) -> &[f32] {
    &acts.scales4[g * acts.blocks * TG..(g + 1) * acts.blocks * TG]
}

#[cfg(target_arch = "aarch64")]
use neon::{sdot_1x4, sdot_2x4};

#[inline(always)]
fn tile_2x4(
    kernel: Kernel,
    w0: &[u8],
    w1: &[u8],
    ws0: &[f32],
    ws1: &[f32],
    acts: &PackedActivations,
    g: usize,
) -> [[f32; TG]; 2] {
    match kernel {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is baseline on aarch64 and `with_sdot!` checks for SDOT;
        // slices cover `blocks` blocks.
        Kernel::Sdot => unsafe { with_sdot!(sdot_2x4(w0, w1, ws0, ws1, acts, g)) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `Kernel::Smmla` is only chosen when FEAT_I8MM is detected.
        Kernel::Smmla => unsafe { neon::smmla_2x4(w0, w1, ws0, ws1, acts, g) },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: compiled with simd128; slices cover `blocks` blocks.
        Kernel::Simd128 => unsafe { simd128::dot_2x4(w0, w1, ws0, ws1, acts, g) },
        #[allow(unreachable_patterns)]
        _ => [
            tile_1x4(kernel, w0, ws0, acts, g),
            tile_1x4(kernel, w1, ws1, acts, g),
        ],
    }
}

#[inline(always)]
fn tile_1x4(kernel: Kernel, w: &[u8], ws: &[f32], acts: &PackedActivations, g: usize) -> [f32; TG] {
    match kernel {
        #[cfg(target_arch = "aarch64")]
        // SAFETY: as in `tile_2x4`.
        Kernel::Sdot | Kernel::Smmla => unsafe { with_sdot!(sdot_1x4(w, ws, acts, g)) },
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `Kernel::Avx2` is only chosen when AVX2 and FMA are detected.
        Kernel::Avx2 => unsafe { avx2::dot_1x4(w, ws, acts, g) },
        #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
        // SAFETY: compiled with simd128; slices cover `blocks` blocks.
        Kernel::Simd128 => unsafe { simd128::dot_1x4(w, ws, acts, g) },
        Kernel::Scalar => scalar_1x4(w, ws, acts, g),
    }
}

fn scalar_1x4(w: &[u8], ws: &[f32], acts: &PackedActivations, g: usize) -> [f32; TG] {
    let toks: [(&[i8], &[f32]); TG] = std::array::from_fn(|i| token(acts, g, i));
    let mut acc = [0.0f32; TG];
    for (b, &wsb) in ws.iter().enumerate().take(acts.blocks) {
        let wq = &w[b * BLOCK_BYTES + 2..(b + 1) * BLOCK_BYTES];
        for (i, (q, s)) in toks.iter().enumerate() {
            let tq = &q[b * QK..(b + 1) * QK];
            let mut isum = 0i32;
            for j in 0..QK {
                isum += (wq[j] as i8) as i32 * tq[j] as i32;
            }
            acc[i] += isum as f32 * (wsb * s[b]);
        }
    }
    acc
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use std::arch::aarch64::*;

    /// Full 32-element block dot: lanes hold partial sums.
    #[inline(always)]
    unsafe fn block_dot<const SDOT: bool>(wl: int8x16_t, wh: int8x16_t, t: *const i8) -> int32x4_t {
        ggml_vdotq_s32::<SDOT>(
            ggml_vdotq_s32::<SDOT>(vdupq_n_s32(0), wl, vld1q_s8(t)),
            wh,
            vld1q_s8(t.add(16)),
        )
    }

    /// Horizontal sums of four vectors, one per lane.
    #[inline(always)]
    unsafe fn hsum4(a: int32x4_t, b: int32x4_t, c: int32x4_t, d: int32x4_t) -> int32x4_t {
        vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d))
    }

    /// # Safety
    /// NEON (baseline), and SDOT when `SDOT` is true. `w*` cover `acts.blocks`
    /// Q8_0 blocks, `ws*` as many scales; `g < acts.groups`.
    #[inline(always)]
    pub(super) unsafe fn sdot_2x4<const SDOT: bool>(
        w0: &[u8],
        w1: &[u8],
        ws0: &[f32],
        ws1: &[f32],
        acts: &PackedActivations,
        g: usize,
    ) -> [[f32; TG]; 2] {
        let blocks = acts.blocks;
        let cols = acts.cols();
        let q = acts.quants.as_ptr().add(g * TG * cols);
        let (q0, q1, q2, q3) = (q, q.add(cols), q.add(2 * cols), q.add(3 * cols));
        let s4 = scales4(acts, g).as_ptr();
        let (p0, p1) = (w0.as_ptr(), w1.as_ptr());
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        for b in 0..blocks {
            let o = b * BLOCK_BYTES + 2;
            let w0l = vld1q_s8(p0.add(o) as *const i8);
            let w0h = vld1q_s8(p0.add(o + 16) as *const i8);
            let w1l = vld1q_s8(p1.add(o) as *const i8);
            let w1h = vld1q_s8(p1.add(o + 16) as *const i8);
            let k = b * QK;
            let r0 = hsum4(
                block_dot::<SDOT>(w0l, w0h, q0.add(k)),
                block_dot::<SDOT>(w0l, w0h, q1.add(k)),
                block_dot::<SDOT>(w0l, w0h, q2.add(k)),
                block_dot::<SDOT>(w0l, w0h, q3.add(k)),
            );
            let r1 = hsum4(
                block_dot::<SDOT>(w1l, w1h, q0.add(k)),
                block_dot::<SDOT>(w1l, w1h, q1.add(k)),
                block_dot::<SDOT>(w1l, w1h, q2.add(k)),
                block_dot::<SDOT>(w1l, w1h, q3.add(k)),
            );
            let ts = vld1q_f32(s4.add(b * TG));
            acc0 = vfmaq_f32(
                acc0,
                vcvtq_f32_s32(r0),
                vmulq_n_f32(ts, *ws0.get_unchecked(b)),
            );
            acc1 = vfmaq_f32(
                acc1,
                vcvtq_f32_s32(r1),
                vmulq_n_f32(ts, *ws1.get_unchecked(b)),
            );
        }
        let mut out = [[0.0f32; TG]; 2];
        vst1q_f32(out[0].as_mut_ptr(), acc0);
        vst1q_f32(out[1].as_mut_ptr(), acc1);
        out
    }

    /// # Safety
    /// As [`sdot_2x4`].
    #[inline(always)]
    pub(super) unsafe fn sdot_1x4<const SDOT: bool>(
        w: &[u8],
        ws: &[f32],
        acts: &PackedActivations,
        g: usize,
    ) -> [f32; TG] {
        let blocks = acts.blocks;
        let cols = acts.cols();
        let q = acts.quants.as_ptr().add(g * TG * cols);
        let s4 = scales4(acts, g).as_ptr();
        let p = w.as_ptr();
        let mut acc = vdupq_n_f32(0.0);
        for b in 0..blocks {
            let o = b * BLOCK_BYTES + 2;
            let wl = vld1q_s8(p.add(o) as *const i8);
            let wh = vld1q_s8(p.add(o + 16) as *const i8);
            let k = b * QK;
            let r = hsum4(
                block_dot::<SDOT>(wl, wh, q.add(k)),
                block_dot::<SDOT>(wl, wh, q.add(cols + k)),
                block_dot::<SDOT>(wl, wh, q.add(2 * cols + k)),
                block_dot::<SDOT>(wl, wh, q.add(3 * cols + k)),
            );
            let ts = vld1q_f32(s4.add(b * TG));
            acc = vfmaq_f32(acc, vcvtq_f32_s32(r), vmulq_n_f32(ts, *ws.get_unchecked(b)));
        }
        let mut out = [0.0f32; TG];
        vst1q_f32(out.as_mut_ptr(), acc);
        out
    }

    #[target_feature(enable = "i8mm")]
    #[inline]
    unsafe fn smmla(c: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        let mut c = c;
        core::arch::asm!(
            "smmla {c:v}.4s, {a:v}.16b, {b:v}.16b",
            c = inout(vreg) c,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack, preserves_flags),
        );
        c
    }

    /// 2 rows × 4 tokens with SMMLA: each instruction is a 2×8 · 8×2 int8
    /// tile, so one block is 4 instructions per token pair.
    ///
    /// # Safety
    /// Requires FEAT_I8MM; otherwise as [`sdot_2x4`].
    #[target_feature(enable = "i8mm")]
    pub(super) unsafe fn smmla_2x4(
        w0: &[u8],
        w1: &[u8],
        ws0: &[f32],
        ws1: &[f32],
        acts: &PackedActivations,
        g: usize,
    ) -> [[f32; TG]; 2] {
        let blocks = acts.blocks;
        let cols = acts.cols();
        let q = acts.quants.as_ptr().add(g * TG * cols);
        let (q0, q1, q2, q3) = (q, q.add(cols), q.add(2 * cols), q.add(3 * cols));
        let s4 = scales4(acts, g).as_ptr();
        let (p0, p1) = (w0.as_ptr(), w1.as_ptr());
        // Lanes: [r0·tA, r0·tB, r1·tA, r1·tB] for token pairs (0,1) and (2,3).
        let mut acc01 = vdupq_n_f32(0.0);
        let mut acc23 = vdupq_n_f32(0.0);
        for b in 0..blocks {
            let o = b * BLOCK_BYTES + 2;
            let k = b * QK;
            let wq0 = p0.add(o) as *const i8;
            let wq1 = p1.add(o) as *const i8;
            let mut i01 = vdupq_n_s32(0);
            let mut i23 = vdupq_n_s32(0);
            for j in (0..QK).step_by(8) {
                let a = vcombine_s8(vld1_s8(wq0.add(j)), vld1_s8(wq1.add(j)));
                let b01 = vcombine_s8(vld1_s8(q0.add(k + j)), vld1_s8(q1.add(k + j)));
                let b23 = vcombine_s8(vld1_s8(q2.add(k + j)), vld1_s8(q3.add(k + j)));
                i01 = smmla(i01, a, b01);
                i23 = smmla(i23, a, b23);
            }
            let ts = vld1q_f32(s4.add(b * TG));
            let wsv = vcombine_f32(
                vdup_n_f32(*ws0.get_unchecked(b)),
                vdup_n_f32(*ws1.get_unchecked(b)),
            );
            let ts01 = vcombine_f32(vget_low_f32(ts), vget_low_f32(ts));
            let ts23 = vcombine_f32(vget_high_f32(ts), vget_high_f32(ts));
            acc01 = vfmaq_f32(acc01, vcvtq_f32_s32(i01), vmulq_f32(wsv, ts01));
            acc23 = vfmaq_f32(acc23, vcvtq_f32_s32(i23), vmulq_f32(wsv, ts23));
        }
        let row0 = vcombine_f32(vget_low_f32(acc01), vget_low_f32(acc23));
        let row1 = vcombine_f32(vget_high_f32(acc01), vget_high_f32(acc23));
        let mut out = [[0.0f32; TG]; 2];
        vst1q_f32(out[0].as_mut_ptr(), row0);
        vst1q_f32(out[1].as_mut_ptr(), row1);
        out
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    /// # Safety
    /// Requires AVX2 and FMA. `w` covers `acts.blocks` Q8_0 blocks, `ws` as
    /// many scales; `g < acts.groups`.
    #[target_feature(enable = "avx2,fma")]
    pub(super) unsafe fn dot_1x4(
        w: &[u8],
        ws: &[f32],
        acts: &PackedActivations,
        g: usize,
    ) -> [f32; TG] {
        let blocks = acts.blocks;
        let cols = acts.cols();
        let q = acts.quants.as_ptr().add(g * TG * cols);
        let s4 = scales4(acts, g).as_ptr();
        let p = w.as_ptr();
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm_setzero_ps();
        // |w| · sign(t, w) == w · t, with |w| as the unsigned operand of
        // maddubs. Pairs of products fit i16 (2 · 128 · 127 < 32768).
        let dot = |ax: __m256i, wv: __m256i, t: *const i8| {
            let tv = _mm256_loadu_si256(t as *const __m256i);
            _mm256_madd_epi16(_mm256_maddubs_epi16(ax, _mm256_sign_epi8(tv, wv)), ones)
        };
        for b in 0..blocks {
            let wv = _mm256_loadu_si256(p.add(b * BLOCK_BYTES + 2) as *const __m256i);
            let ax = _mm256_sign_epi8(wv, wv);
            let k = b * QK;
            let d0 = dot(ax, wv, q.add(k));
            let d1 = dot(ax, wv, q.add(cols + k));
            let d2 = dot(ax, wv, q.add(2 * cols + k));
            let d3 = dot(ax, wv, q.add(3 * cols + k));
            // Per 128-bit lane: [Σd0, Σd1, Σd2, Σd3]; add the two lanes.
            let h = _mm256_hadd_epi32(_mm256_hadd_epi32(d0, d1), _mm256_hadd_epi32(d2, d3));
            let s = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
            let sc = _mm_mul_ps(
                _mm_loadu_ps(s4.add(b * TG)),
                _mm_set1_ps(*ws.get_unchecked(b)),
            );
            acc = _mm_fmadd_ps(_mm_cvtepi32_ps(s), sc, acc);
        }
        let mut out = [0.0f32; TG];
        _mm_storeu_ps(out.as_mut_ptr(), acc);
        out
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod simd128 {
    use super::*;
    use core::arch::wasm32::*;

    /// Partial sums (4 lanes) of one 32-element int8 block dot product.
    ///
    /// SIMD128 has no int8 dot product. Each `extmul` gives eight exact i16
    /// products; two of them always fit in i16 (|w·t| <= 128·127, and the
    /// activations never reach -128), so the two halves of the block are
    /// added in i16 before one widening pairwise add per half: 9 ops per 32
    /// multiply-adds.
    #[inline(always)]
    fn block_dot(wl: v128, wh: v128, tl: v128, th: v128) -> v128 {
        let lo = i16x8_add(
            i16x8_extmul_low_i8x16(wl, tl),
            i16x8_extmul_low_i8x16(wh, th),
        );
        let hi = i16x8_add(
            i16x8_extmul_high_i8x16(wl, tl),
            i16x8_extmul_high_i8x16(wh, th),
        );
        i32x4_add(
            i32x4_extadd_pairwise_i16x8(lo),
            i32x4_extadd_pairwise_i16x8(hi),
        )
    }

    /// Sum of the four lanes.
    #[inline(always)]
    fn lanes_sum(v: v128) -> f32 {
        (f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v))
            + (f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v))
    }

    /// Two rows × four tokens; each activation block is loaded once for
    /// both rows. Lane partial sums are scaled per block and reduced once
    /// at the end (no per-block shuffles).
    ///
    /// # Safety
    /// simd128. `w*` cover `acts.blocks` Q8_0 blocks, `ws*` as many scales;
    /// `g < acts.groups`.
    #[inline(always)]
    pub(super) unsafe fn dot_2x4(
        w0: &[u8],
        w1: &[u8],
        ws0: &[f32],
        ws1: &[f32],
        acts: &PackedActivations,
        g: usize,
    ) -> [[f32; TG]; 2] {
        let blocks = acts.blocks;
        let cols = acts.cols();
        let q = acts.quants.as_ptr().add(g * TG * cols);
        let s4 = scales4(acts, g).as_ptr();
        let (p0, p1) = (w0.as_ptr(), w1.as_ptr());
        let mut out = [[0.0f32; TG]; 2];
        // Two 2 × 2 passes: four accumulators fit V8's register allocator,
        // eight make it spill (measured ~10% slower); the second pass
        // re-reads the weights from L1.
        for pair in 0..TG / 2 {
            let (i0, i1) = (2 * pair, 2 * pair + 1);
            let (qa, qb) = (q.add(i0 * cols), q.add(i1 * cols));
            let mut acc = [f32x4_splat(0.0); 4];
            for b in 0..blocks {
                let o = b * BLOCK_BYTES + 2;
                let w0l = v128_load(p0.add(o) as *const v128);
                let w0h = v128_load(p0.add(o + 16) as *const v128);
                let w1l = v128_load(p1.add(o) as *const v128);
                let w1h = v128_load(p1.add(o + 16) as *const v128);
                let k = b * QK;
                let tal = v128_load(qa.add(k) as *const v128);
                let tah = v128_load(qa.add(k + 16) as *const v128);
                let tbl = v128_load(qb.add(k) as *const v128);
                let tbh = v128_load(qb.add(k + 16) as *const v128);
                let (a0, a1) = (*ws0.get_unchecked(b), *ws1.get_unchecked(b));
                let (sa, sb) = (*s4.add(b * TG + i0), *s4.add(b * TG + i1));
                let fold = |acc: v128, d: v128, s: f32| {
                    f32x4_add(acc, f32x4_mul(f32x4_convert_i32x4(d), f32x4_splat(s)))
                };
                acc[0] = fold(acc[0], block_dot(w0l, w0h, tal, tah), a0 * sa);
                acc[1] = fold(acc[1], block_dot(w0l, w0h, tbl, tbh), a0 * sb);
                acc[2] = fold(acc[2], block_dot(w1l, w1h, tal, tah), a1 * sa);
                acc[3] = fold(acc[3], block_dot(w1l, w1h, tbl, tbh), a1 * sb);
            }
            out[0][i0] = lanes_sum(acc[0]);
            out[0][i1] = lanes_sum(acc[1]);
            out[1][i0] = lanes_sum(acc[2]);
            out[1][i1] = lanes_sum(acc[3]);
        }
        out
    }

    /// One row × four tokens (odd trailing row).
    ///
    /// # Safety
    /// As [`dot_2x4`].
    #[inline(always)]
    pub(super) unsafe fn dot_1x4(
        w: &[u8],
        ws: &[f32],
        acts: &PackedActivations,
        g: usize,
    ) -> [f32; TG] {
        let blocks = acts.blocks;
        let cols = acts.cols();
        let q = acts.quants.as_ptr().add(g * TG * cols);
        let s4 = scales4(acts, g).as_ptr();
        let p = w.as_ptr();
        let mut acc = [f32x4_splat(0.0); TG];
        for (b, &wsb) in ws.iter().enumerate().take(blocks) {
            let o = b * BLOCK_BYTES + 2;
            let wl = v128_load(p.add(o) as *const v128);
            let wh = v128_load(p.add(o + 16) as *const v128);
            let k = b * QK;
            for (i, a) in acc.iter_mut().enumerate() {
                let t = q.add(i * cols + k);
                let d = block_dot(
                    wl,
                    wh,
                    v128_load(t as *const v128),
                    v128_load(t.add(16) as *const v128),
                );
                let sc = f32x4_splat(wsb * *s4.add(b * TG + i));
                *a = f32x4_add(*a, f32x4_mul(f32x4_convert_i32x4(d), sc));
            }
        }
        acc.map(lanes_sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::quantize_matrix_q8_0;

    fn reference(weight: &[u8], rows: usize, acts: &PackedActivations) -> Vec<f32> {
        let blocks = acts.blocks;
        let row_bytes = blocks * BLOCK_BYTES;
        let mut out = vec![0.0f32; acts.batch * rows];
        for t in 0..acts.batch {
            let q = &acts.quants[t * acts.cols()..(t + 1) * acts.cols()];
            let s = &acts.scales[t * blocks..(t + 1) * blocks];
            for r in 0..rows {
                let w = &weight[r * row_bytes..(r + 1) * row_bytes];
                let mut sum = 0.0f64;
                for b in 0..blocks {
                    let o = b * BLOCK_BYTES;
                    let ws = f16_to_f32_inline(u16::from_le_bytes([w[o], w[o + 1]]));
                    let mut isum = 0i64;
                    for j in 0..QK {
                        isum += (w[o + 2 + j] as i8) as i64 * q[b * QK + j] as i64;
                    }
                    sum += isum as f64 * ws as f64 * s[b] as f64;
                }
                out[t * rows + r] = sum as f32;
            }
        }
        out
    }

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

    fn check(rows: usize, cols: usize, batch: usize) {
        let w = quantize_matrix_q8_0(&pseudo(rows * cols, 7), rows, cols);
        let x = pseudo(batch * cols, 11);
        let acts = PackedActivations::new(&x, batch, cols);
        let want = reference(&w.data, rows, &acts);
        for kernel in Kernel::available() {
            let mut out = vec![f32::NAN; batch * rows];
            gemm_q8_0_with(kernel, &w.data, rows, &acts, &mut out);
            for (i, (a, b)) in out.iter().zip(&want).enumerate() {
                assert!(
                    (a - b).abs() <= 1e-4 * (1.0 + b.abs()),
                    "{kernel:?} rows {rows} cols {cols} batch {batch} idx {i}: {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn q4_0_unpacks_to_the_same_values() {
        // Weight j is the low nibble of byte j, weight j + 16 the high one.
        let mut q4 = vec![0x34, 0x12];
        q4.extend((0..16u8).map(|j| j | (15 - j) << 4));
        let mut q8 = [0u8; BLOCK_BYTES];
        unpack_q4_0(&q4, &mut q8);
        assert_eq!(q8[..2], [0x34, 0x12]);
        for j in 0..16 {
            assert_eq!(q8[2 + j] as i8, j as i8 - 8);
            assert_eq!(q8[18 + j] as i8, 7 - j as i8);
        }
    }

    #[test]
    fn q4_0_is_bit_identical_to_its_q8_0_form() {
        // Panels hold 2 to 64 rows; the last shape takes the parallel path.
        for (rows, cols, batch) in [
            (1, 32, 1),
            (3, 64, 5),
            (67, 96, 7),
            (191, 576, 13),
            (31, 8192, 6),
            (1024, 1024, 130),
        ] {
            let blocks = rows * cols / QK;
            let noise = pseudo(blocks * Q4_0_BLOCK_BYTES, 9);
            let mut q4: Vec<u8> = noise.iter().map(|v| (v * 127.0) as i8 as u8).collect();
            for (b, block) in q4.chunks_mut(Q4_0_BLOCK_BYTES).enumerate() {
                // f16 scales from 0.002 to 0.03, of both signs.
                let scale = (0x1400 + b * 37 % 0x1000 + ((b % 2) << 15)) as u16;
                block[..2].copy_from_slice(&scale.to_le_bytes());
            }
            let mut q8 = vec![0u8; blocks * BLOCK_BYTES];
            unpack_q4_0(&q4, &mut q8);
            let acts = PackedActivations::new(&pseudo(batch * cols, 11), batch, cols);
            for kernel in Kernel::available() {
                let mut want = vec![f32::NAN; batch * rows];
                let mut got = want.clone();
                gemm_q8_0_with(kernel, &q8, rows, &acts, &mut want);
                gemm_q4_0_with(kernel, &q4, rows, &acts, &mut got);
                assert!(want.iter().all(|v| v.is_finite()));
                let bits = |v: &[f32]| v.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
                assert!(
                    bits(&got) == bits(&want),
                    "{kernel:?} {rows}x{cols}x{batch}"
                );
            }
        }
    }

    /// `FLARE_REQUIRE_GEMM_KERNEL=Smmla` (or `Avx2`, `Sdot`, ...) fails the
    /// run unless that kernel is detected, so a CI job meant to cover it
    /// cannot pass without running it.
    #[test]
    fn required_gemm_kernel_is_detected() {
        let available = Kernel::available();
        eprintln!("gemm kernels: {available:?}");
        if let Ok(want) = std::env::var("FLARE_REQUIRE_GEMM_KERNEL") {
            assert!(
                available.iter().any(|k| format!("{k:?}") == want),
                "FLARE_REQUIRE_GEMM_KERNEL={want}, but this CPU runs {available:?}"
            );
        }
    }

    #[test]
    fn gemm_matches_reference_on_ragged_shapes() {
        for &(rows, cols, batch) in &[
            (1, 32, 1),
            (3, 64, 5),
            (17, 96, 7),
            (64, 576, 4),
            (191, 576, 13),
            (130, 1536, 66),
        ] {
            check(rows, cols, batch);
        }
    }

    #[test]
    fn gemm_parallel_grid_matches_reference() {
        // Large enough to take the multi-task rayon path.
        check(1024, 1024, 130);
    }

    #[test]
    fn gemm_scalar_kernel_matches_reference() {
        let (rows, cols, batch) = (9, 128, 6);
        let w = quantize_matrix_q8_0(&pseudo(rows * cols, 3), rows, cols);
        let acts = PackedActivations::new(&pseudo(batch * cols, 5), batch, cols);
        let want = reference(&w.data, rows, &acts);
        let row_bytes = acts.blocks * BLOCK_BYTES;
        for g in 0..acts.groups {
            for r in 0..rows {
                let wr = &w.data[r * row_bytes..(r + 1) * row_bytes];
                let ws: Vec<f32> = (0..acts.blocks)
                    .map(|b| {
                        let o = b * BLOCK_BYTES;
                        f16_to_f32_inline(u16::from_le_bytes([wr[o], wr[o + 1]]))
                    })
                    .collect();
                let got = scalar_1x4(wr, &ws, &acts, g);
                for (i, v) in got.iter().enumerate() {
                    let t = g * TG + i;
                    if t < batch {
                        let b = want[t * rows + r];
                        assert!((v - b).abs() <= 1e-4 * (1.0 + b.abs()));
                    }
                }
            }
        }
    }
}
