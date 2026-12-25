//! Tiled causal attention on the CPU, for prefill and decode.
//!
//! One routine serves a whole-prompt prefill, a continuation chunk and a
//! single decode step: `n_q` queries attend causally to `n_kv` keys, query
//! `i` seeing keys `0..=n_kv - n_q + i`.
//!
//! The work is split into tasks of (KV head × query block × key range). A
//! task handles every query head that shares its KV head (GQA), so each key
//! and value row is loaded once per block for all of them. Keys are walked
//! in blocks of 64 (`KEY_BLOCK`): scores for the block are computed in one go,
//! the running maximum is updated once per block (not once per key), and
//! the probabilities are accumulated into the output. Fully masked blocks
//! are skipped. Long single-query decodes split the keys across tasks
//! (flash-decoding) and merge the partial softmaxes, so decode attention
//! over a long context also runs in parallel.
//!
//! The inner loops are written as fixed-width lane arrays, which LLVM turns
//! into NEON, SSE/AVX or SIMD128 code without `unsafe`.

/// Keys per softmax block.
const KEY_BLOCK: usize = 64;
/// Queries per task (each with all heads of a KV group).
const QUERY_BLOCK: usize = 16;
/// Fewest keys per task when a decode step is split over the key range.
const DECODE_SPLIT_MIN_KEYS: usize = 2 * KEY_BLOCK;
/// Below this many query·key multiply-adds the work runs on the calling
/// thread (a Qwen3-0.6B decode step reaches it at 32 cached tokens).
#[cfg(any(not(target_arch = "wasm32"), feature = "wasm_threads"))]
const PARALLEL_MIN_WORK: usize = 1 << 16;

const LANES: usize = 8;

/// `a * b + c`, fused where the hardware always has FMA (aarch64). On
/// wasm32 and baseline x86_64 `mul_add` is a libm call, so it stays split.
#[inline(always)]
fn fma(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a * b + c
    }
}

/// `o += p * v`
#[inline(always)]
pub(crate) fn axpy(o: &mut [f32], p: f32, v: &[f32]) {
    for (o, &v) in o.iter_mut().zip(v) {
        *o = fma(p, v, *o);
    }
}

/// Dot product with `LANES` independent accumulators (vectorizes; the
/// summation order differs from a serial loop only by rounding).
// `as_chunks` (which clippy's `chunks_exact_to_as_chunks` suggests) needs
// Rust 1.88; the MSRV is 1.85. `unknown_lints` keeps older clippy quiet.
#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
#[inline(always)]
pub(crate) fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let b = &b[..n];
    let mut acc = [0.0f32; LANES];
    let full = n / LANES * LANES;
    for (ca, cb) in a[..full]
        .chunks_exact(LANES)
        .zip(b[..full].chunks_exact(LANES))
    {
        for l in 0..LANES {
            acc[l] = fma(ca[l], cb[l], acc[l]);
        }
    }
    let mut t = acc.iter().sum::<f32>();
    for d in full..n {
        t = fma(a[d], b[d], t);
    }
    t
}

/// Below this many query rows per task the scores use direct dot products
/// over contiguous key rows instead of a transposed key block: transposing
/// is a strided gather that only pays off when many rows reuse it (decode
/// has one row per head of the GQA group).
const TRANSPOSE_MIN_ROWS: usize = 4;

/// `o += p[0] * v[0] + p[1] * v[1] + p[2] * v[2] + p[3] * v[3]`: one load
/// and store of `o` per four value rows.
#[inline(always)]
fn axpy4(o: &mut [f32], p: [f32; 4], v: [&[f32]; 4]) {
    let n = o.len();
    let (v0, v1, v2, v3) = (&v[0][..n], &v[1][..n], &v[2][..n], &v[3][..n]);
    for d in 0..n {
        let mut x = o[d];
        x = fma(p[0], v0[d], x);
        x = fma(p[1], v1[d], x);
        x = fma(p[2], v2[d], x);
        x = fma(p[3], v3[d], x);
        o[d] = x;
    }
}

#[inline(always)]
pub(crate) fn scale_in_place(o: &mut [f32], s: f32) {
    for o in o.iter_mut() {
        *o *= s;
    }
}

/// `exp(x)` for `x <= 0` (softmax logits minus their max), branch-free so
/// the loops over it vectorize: Cephes `expf` range reduction and degree-5
/// polynomial, about 1 ulp from libm on the range softmax uses.
#[inline(always)]
pub(crate) fn exp_nonpos(x: f32) -> f32 {
    const LOG2E: f32 = std::f32::consts::LOG2_E;
    const C1: f32 = 0.693_359_4;
    const C2: f32 = -2.121_944_4e-4;
    // 1.5 * 2^23: adding and subtracting rounds to the nearest integer.
    const ROUND: f32 = 12_582_912.0;
    let xc = x.max(-87.0);
    let n = (xc * LOG2E + ROUND) - ROUND;
    let r = xc - n * C1 - n * C2;
    let mut p = 1.987_569_1e-4f32;
    p = fma(p, r, 1.398_199_9e-3);
    p = fma(p, r, 8.333_452e-3);
    p = fma(p, r, 4.166_579_6e-2);
    p = fma(p, r, 1.666_666_5e-1);
    p = fma(p, r, 0.5);
    let e = fma(p * r, r, r) + 1.0;
    let pow2 = f32::from_bits(((n as i32 + 127) << 23) as u32);
    if x < -87.0 {
        0.0
    } else {
        e * pow2
    }
}

/// Replaces each `x` by `exp(x - m)` and returns their sum.
// `as_chunks` (which clippy's `chunks_exact_to_as_chunks` suggests) needs
// Rust 1.88; the MSRV is 1.85. `unknown_lints` keeps older clippy quiet.
#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
#[inline(always)]
fn exp_shift_sum(xs: &mut [f32], m: f32) -> f32 {
    let mut acc = [0.0f32; LANES];
    let mut chunks = xs.chunks_exact_mut(LANES);
    for c in &mut chunks {
        for l in 0..LANES {
            c[l] = exp_nonpos(c[l] - m);
            acc[l] += c[l];
        }
    }
    let mut s = acc.iter().sum::<f32>();
    for x in chunks.into_remainder() {
        *x = exp_nonpos(*x - m);
        s += *x;
    }
    s
}

/// Shape of one attention call.
#[derive(Clone, Copy, Debug)]
pub struct AttentionShape {
    pub n_q: usize,
    pub n_kv: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    /// Tanh soft-cap on the logits (Gemma 2); 0 disables it.
    pub softcap: f32,
}

/// Partial softmax state of one task: per row (query, head-in-group) the
/// running max, the running sum and the unnormalized output.
struct Partial {
    kv_head: usize,
    q0: usize,
    nq: usize,
    max: Vec<f32>,
    sum: Vec<f32>,
    out: Vec<f32>,
}

/// Causal grouped-query attention.
///
/// * `q`: `[n_q][num_heads * head_dim]`
/// * `k`, `v`: `[n_kv][num_kv_heads * head_dim]`, `n_kv >= n_q`
/// * `output`: `[n_q][num_heads * head_dim]`
pub fn causal_attention(q: &[f32], k: &[f32], v: &[f32], s: AttentionShape, output: &mut [f32]) {
    let hd = s.head_dim;
    let q_dim = s.num_heads * hd;
    let kv_dim = s.num_kv_heads * hd;
    if s.n_q == 0
        || s.n_kv < s.n_q
        || s.num_kv_heads == 0
        || s.num_kv_heads * (s.num_heads / s.num_kv_heads) != s.num_heads
        || q.len() < s.n_q * q_dim
        || k.len() < s.n_kv * kv_dim
        || v.len() < s.n_kv * kv_dim
        || output.len() < s.n_q * q_dim
    {
        debug_assert!(false, "causal_attention: inconsistent shapes {s:?}");
        return;
    }

    let n_qblocks = s.n_q.div_ceil(QUERY_BLOCK);
    let base_tasks = s.num_kv_heads * n_qblocks;
    // Split the key range only for short query sets over long contexts
    // (decode, small continuation chunks) where heads alone give too few
    // tasks to fill the workers.
    let threads = worker_threads();
    let splits = if s.n_q <= QUERY_BLOCK && base_tasks < threads {
        (threads.div_ceil(base_tasks))
            .min(s.n_kv / DECODE_SPLIT_MIN_KEYS)
            .max(1)
    } else {
        1
    };
    let keys_per_split = s.n_kv.div_ceil(splits);
    let n_tasks = base_tasks * splits;

    let task = |i: usize| -> Partial {
        let split = i % splits;
        let rest = i / splits;
        let qb = rest % n_qblocks;
        let kv_head = rest / n_qblocks;
        let q0 = qb * QUERY_BLOCK;
        let nq = (s.n_q - q0).min(QUERY_BLOCK);
        let k0 = split * keys_per_split;
        let k1 = ((split + 1) * keys_per_split).min(s.n_kv);
        attend_block(q, k, v, s, kv_head, q0, nq, k0..k1)
    };

    let work = s.n_q * s.n_kv * s.num_heads * s.head_dim;
    let partials: Vec<Partial> = run_tasks(n_tasks, work, task);

    let group = s.num_heads / s.num_kv_heads;
    if splits == 1 {
        for p in &partials {
            for qi in 0..p.nq {
                for g in 0..group {
                    let row = qi * group + g;
                    let h = p.kv_head * group + g;
                    let dst = &mut output[(p.q0 + qi) * q_dim + h * hd..][..hd];
                    dst.copy_from_slice(&p.out[row * hd..(row + 1) * hd]);
                    let l = p.sum[row];
                    scale_in_place(dst, if l > 0.0 { 1.0 / l } else { 0.0 });
                }
            }
        }
        return;
    }

    // Merge the key-range splits of each (kv head, query block).
    for chunk in partials.chunks(splits) {
        let first = &chunk[0];
        let rows = first.nq * group;
        for row in 0..rows {
            let m = chunk
                .iter()
                .map(|p| p.max[row])
                .fold(f32::NEG_INFINITY, f32::max);
            let qi = row / group;
            let h = first.kv_head * group + row % group;
            let dst = &mut output[(first.q0 + qi) * q_dim + h * hd..][..hd];
            dst.fill(0.0);
            let mut l = 0.0f32;
            for p in chunk {
                if p.max[row] == f32::NEG_INFINITY {
                    continue;
                }
                let c = (p.max[row] - m).exp();
                l += p.sum[row] * c;
                axpy(dst, c, &p.out[row * hd..(row + 1) * hd]);
            }
            scale_in_place(dst, if l > 0.0 { 1.0 / l } else { 0.0 });
        }
    }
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
fn run_tasks<F>(n: usize, work: usize, f: F) -> Vec<Partial>
where
    F: Fn(usize) -> Partial + Sync + Send,
{
    if n > 1 && work >= PARALLEL_MIN_WORK {
        use rayon::prelude::*;
        (0..n).into_par_iter().map(f).collect()
    } else {
        (0..n).map(f).collect()
    }
}

#[cfg(all(target_arch = "wasm32", not(feature = "wasm_threads")))]
fn run_tasks<F>(n: usize, _work: usize, f: F) -> Vec<Partial>
where
    F: Fn(usize) -> Partial,
{
    (0..n).map(f).collect()
}

/// Queries `q0..q0 + nq` × all heads of `kv_head` against keys `keys`.
#[allow(clippy::too_many_arguments)]
fn attend_block(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    s: AttentionShape,
    kv_head: usize,
    q0: usize,
    nq: usize,
    keys: std::ops::Range<usize>,
) -> Partial {
    let hd = s.head_dim;
    let group = s.num_heads / s.num_kv_heads;
    let q_dim = s.num_heads * hd;
    let kv_dim = s.num_kv_heads * hd;
    let rows = nq * group;
    let scale = 1.0 / (hd as f32).sqrt();
    // Query i sees keys 0..=offset + i.
    let offset = s.n_kv - s.n_q;

    // Gather the task's query rows (row = qi * group + g), pre-scaled.
    let mut qrows = vec![0.0f32; rows * hd];
    for qi in 0..nq {
        for g in 0..group {
            let h = kv_head * group + g;
            let src = &q[(q0 + qi) * q_dim + h * hd..][..hd];
            let dst = &mut qrows[(qi * group + g) * hd..][..hd];
            for (d, &x) in dst.iter_mut().zip(src) {
                *d = x * scale;
            }
        }
    }

    let mut max = vec![f32::NEG_INFINITY; rows];
    let mut sum = vec![0.0f32; rows];
    let mut out = vec![0.0f32; rows * hd];
    let mut sc = vec![0.0f32; rows * KEY_BLOCK];
    let mut kt = if rows < TRANSPOSE_MIN_ROWS {
        Vec::new()
    } else {
        vec![0.0f32; hd * KEY_BLOCK]
    };

    // Last key any query of the block can see.
    let last_visible = offset + q0 + nq - 1;
    let end = keys.end.min(last_visible + 1);
    let mut kb = keys.start;
    while kb < end {
        let kn = (end - kb).min(KEY_BLOCK);
        // Scores for every (row, key) of the block. With the key block
        // transposed to `[dim][key]`, each row's scores are a sum of
        // `q[d] * kt[d]` vectors: no horizontal reductions in the hot loop.
        if rows < TRANSPOSE_MIN_ROWS {
            for j in 0..kn {
                let krow = &k[(kb + j) * kv_dim + kv_head * hd..][..hd];
                for row in 0..rows {
                    sc[row * KEY_BLOCK + j] = dot(&qrows[row * hd..(row + 1) * hd], krow);
                }
            }
        } else {
            for d in 0..hd {
                let dst = &mut kt[d * KEY_BLOCK..(d + 1) * KEY_BLOCK];
                for (j, x) in dst.iter_mut().enumerate().take(kn) {
                    *x = k[(kb + j) * kv_dim + kv_head * hd + d];
                }
                dst[kn..].fill(0.0);
            }
            for row in 0..rows {
                let qr = &qrows[row * hd..(row + 1) * hd];
                let mut acc = [0.0f32; KEY_BLOCK];
                for (d, &qd) in qr.iter().enumerate() {
                    let ktr = &kt[d * KEY_BLOCK..(d + 1) * KEY_BLOCK];
                    for j in 0..KEY_BLOCK {
                        acc[j] = fma(qd, ktr[j], acc[j]);
                    }
                }
                sc[row * KEY_BLOCK..(row + 1) * KEY_BLOCK].copy_from_slice(&acc);
            }
        }
        for row in 0..rows {
            let limit = offset + q0 + row / group; // last visible key
            let visible = if limit < kb {
                0
            } else {
                (limit - kb + 1).min(kn)
            };
            if visible == 0 {
                continue;
            }
            let srow = &mut sc[row * KEY_BLOCK..row * KEY_BLOCK + visible];
            if s.softcap > 0.0 {
                let cap = s.softcap;
                // `scale` is folded into the queries; the cap applies to the
                // scaled logit, as in the reference implementation.
                for x in srow.iter_mut() {
                    *x = (*x / cap).tanh() * cap;
                }
            }
            let bmax = srow.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let new_max = max[row].max(bmax);
            let o = &mut out[row * hd..(row + 1) * hd];
            if max[row] != f32::NEG_INFINITY && max[row] != new_max {
                let c = (max[row] - new_max).exp();
                sum[row] *= c;
                scale_in_place(o, c);
            }
            max[row] = new_max;
            sum[row] += exp_shift_sum(srow, new_max);
            let vrow = |j: usize| &v[(kb + j) * kv_dim + kv_head * hd..][..hd];
            let quads = visible / 4 * 4;
            for j in (0..quads).step_by(4) {
                axpy4(
                    o,
                    [srow[j], srow[j + 1], srow[j + 2], srow[j + 3]],
                    [vrow(j), vrow(j + 1), vrow(j + 2), vrow(j + 3)],
                );
            }
            for (j, &p) in srow.iter().enumerate().skip(quads) {
                axpy(o, p, vrow(j));
            }
        }
        kb += kn;
    }

    Partial {
        kv_head,
        q0,
        nq,
        max,
        sum,
        out,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo(n: usize, seed: u32) -> Vec<f32> {
        let mut x = seed.wrapping_mul(2_654_435_761).max(1);
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x as f32 / u32::MAX as f32) * 4.0 - 2.0
            })
            .collect()
    }

    /// Straightforward two-pass softmax attention in f64.
    fn reference(q: &[f32], k: &[f32], v: &[f32], s: AttentionShape) -> Vec<f32> {
        let hd = s.head_dim;
        let group = s.num_heads / s.num_kv_heads;
        let (q_dim, kv_dim) = (s.num_heads * hd, s.num_kv_heads * hd);
        let mut out = vec![0.0f32; s.n_q * q_dim];
        for i in 0..s.n_q {
            let visible = s.n_kv - s.n_q + i + 1;
            for h in 0..s.num_heads {
                let kvh = h / group;
                let qv = &q[i * q_dim + h * hd..][..hd];
                let mut sc: Vec<f64> = (0..visible)
                    .map(|t| {
                        let kr = &k[t * kv_dim + kvh * hd..][..hd];
                        let d: f64 = qv
                            .iter()
                            .zip(kr)
                            .map(|(a, b)| (*a as f64) * (*b as f64))
                            .sum();
                        let x = d / (hd as f64).sqrt();
                        if s.softcap > 0.0 {
                            (x / s.softcap as f64).tanh() * s.softcap as f64
                        } else {
                            x
                        }
                    })
                    .collect();
                let m = sc.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let mut l = 0.0;
                for x in sc.iter_mut() {
                    *x = (*x - m).exp();
                    l += *x;
                }
                for d in 0..hd {
                    let mut acc = 0.0;
                    for (t, p) in sc.iter().enumerate() {
                        acc += p * v[t * kv_dim + kvh * hd + d] as f64;
                    }
                    out[i * q_dim + h * hd + d] = (acc / l) as f32;
                }
            }
        }
        out
    }

    fn check(s: AttentionShape) {
        let hd = s.head_dim;
        let q = pseudo(s.n_q * s.num_heads * hd, 1);
        let k = pseudo(s.n_kv * s.num_kv_heads * hd, 2);
        let v = pseudo(s.n_kv * s.num_kv_heads * hd, 3);
        let mut out = vec![f32::NAN; s.n_q * s.num_heads * hd];
        causal_attention(&q, &k, &v, s, &mut out);
        let want = reference(&q, &k, &v, s);
        for (i, (a, b)) in out.iter().zip(&want).enumerate() {
            assert!((a - b).abs() < 1e-4, "{s:?} idx {i}: {a} vs {b}");
        }
    }

    fn shape(
        n_q: usize,
        n_kv: usize,
        nh: usize,
        nkv: usize,
        hd: usize,
        cap: f32,
    ) -> AttentionShape {
        AttentionShape {
            n_q,
            n_kv,
            num_heads: nh,
            num_kv_heads: nkv,
            head_dim: hd,
            softcap: cap,
        }
    }

    #[test]
    fn exp_nonpos_matches_libm() {
        let mut x = 0.0f32;
        while x > -100.0 {
            let (a, b) = (exp_nonpos(x), x.exp());
            assert!((a - b).abs() <= 2e-7 * b + 1e-37, "{x}: {a} vs {b}");
            x -= 0.001_37;
        }
        assert_eq!(exp_nonpos(f32::NEG_INFINITY), 0.0);
    }

    #[test]
    fn prefill_matches_reference() {
        for &(n, nh, nkv, hd) in &[(1, 1, 1, 4), (5, 4, 2, 8), (70, 9, 3, 64), (130, 4, 4, 13)] {
            check(shape(n, n, nh, nkv, hd, 0.0));
        }
    }

    #[test]
    fn continuation_chunk_matches_reference() {
        check(shape(7, 100, 6, 2, 16, 0.0));
        check(shape(33, 200, 4, 1, 32, 0.0));
    }

    #[test]
    fn decode_split_matches_reference() {
        // Long single-query decode takes the key-split path.
        check(shape(1, 3000, 9, 3, 64, 0.0));
        check(shape(1, 1, 2, 1, 8, 0.0));
        check(shape(2, 1500, 16, 8, 128, 0.0));
    }

    #[test]
    fn softcap_matches_reference() {
        check(shape(40, 40, 4, 2, 16, 5.0));
        check(shape(1, 900, 4, 2, 16, 5.0));
    }
}
