//! Blocked GEMM for the k-quant formats of Q4_K_M files: Q4_K and Q6_K.
//!
//! Unpacking these formats (nibbles or 6-bit values, plus packed sub-block
//! scales) costs more than the dot products themselves. Each task therefore
//! unpacks a panel of weight rows once, into int8 blocks laid out like Q8_0,
//! and multiplies it against every token of the task:
//!
//! * Q4_K: 32 weights share a scale and a min, so the panel runs on the Q8_0
//!   microkernels. The mins contribute `min * sum(x)` per block, which needs
//!   only the activations' block sums, computed once per batch.
//! * Q6_K: 16 weights share a scale, so it has its own 2 × 4 kernel with two
//!   scales per 32-wide block.

// Clippy 1.100 suggests `as_chunks`, which needs Rust 1.88; the MSRV is 1.85.
#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]

use super::*;
use crate::model::{unpack_q4k_scales, Q4K_BLOCK_BYTES, Q6K_BLOCK_BYTES};

/// 32-wide blocks per 256-weight super-block.
const SUBS: usize = 8;

/// One unpacked weight row.
struct UnpackedRow<'a> {
    /// `[blocks]` Q8_0-shaped blocks: two unused bytes, then 32 int8 quants.
    quants: &'a [u8],
    /// `[blocks]` scales (Q6_K: of the first 16 weights of each block).
    scales: &'a [f32],
    /// `[blocks]` Q4_K mins, or Q6_K scales of the last 16 weights.
    aux: &'a [f32],
}

/// `output[t * rows + r] = dot(weight row r, input token t)` for a Q4_K
/// weight. `output` must hold `batch * rows` floats.
///
/// # Panics
/// When the activations are not whole super-blocks, or `weight` or `output`
/// is too short for the shape.
pub fn gemm_q4k(weight: &[u8], rows: usize, acts: &PackedActivations, output: &mut [f32]) {
    gemm_q4k_with(Kernel::detect(), weight, rows, acts, output);
}

pub(super) fn gemm_q4k_with(
    kernel: Kernel,
    weight: &[u8],
    rows: usize,
    acts: &PackedActivations,
    output: &mut [f32],
) {
    let sums = block_sums4(acts);
    let group = acts.blocks * TG;
    gemm_unpacked(
        weight,
        Q4K_BLOCK_BYTES,
        rows,
        acts,
        output,
        unpack_q4k_block,
        |a, b, g| {
            let mut out = tile_2x4(kernel, a.quants, b.quants, a.scales, b.scales, acts, g);
            let sums = &sums[g * group..(g + 1) * group];
            for (row, mins) in out.iter_mut().zip([a.aux, b.aux]) {
                for (v, m) in row.iter_mut().zip(min_terms(mins, sums)) {
                    *v -= m;
                }
            }
            out
        },
    );
}

/// As [`gemm_q4k`], for a Q6_K weight.
///
/// # Panics
/// As [`gemm_q4k`].
pub fn gemm_q6k(weight: &[u8], rows: usize, acts: &PackedActivations, output: &mut [f32]) {
    gemm_q6k_with(Kernel::detect(), weight, rows, acts, output);
}

pub(super) fn gemm_q6k_with(
    kernel: Kernel,
    weight: &[u8],
    rows: usize,
    acts: &PackedActivations,
    output: &mut [f32],
) {
    gemm_unpacked(
        weight,
        Q6K_BLOCK_BYTES,
        rows,
        acts,
        output,
        unpack_q6k_block,
        |a, b, g| match kernel {
            #[cfg(target_arch = "aarch64")]
            // SAFETY: NEON is baseline on aarch64 and `with_sdot!` checks for
            // SDOT; `gemm_unpacked` passes rows of `acts.blocks` blocks and
            // `g < acts.groups`.
            Kernel::Sdot | Kernel::Smmla => unsafe { with_sdot!(q6k_2x4_neon(a, b, acts, g)) },
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            // SAFETY: compiled with simd128; shapes as above.
            Kernel::Simd128 => unsafe { q6k_2x4_simd128(a, b, acts, g) },
            _ => [q6k_1x4(a, acts, g), q6k_1x4(b, acts, g)],
        },
    );
}

/// Shared driver: unpacks panels of rows with `unpack(super-block, quants,
/// scales, aux)` and runs `tile` on row pairs against each token group.
fn gemm_unpacked<U, K>(
    weight: &[u8],
    super_block_bytes: usize,
    rows: usize,
    acts: &PackedActivations,
    output: &mut [f32],
    unpack: U,
    tile: K,
) where
    U: Fn(&[u8], &mut [u8], &mut [f32], &mut [f32]) + Sync,
    K: Fn(&UnpackedRow, &UnpackedRow, usize) -> [[f32; TG]; 2] + Sync,
{
    let blocks = acts.blocks;
    assert_eq!(blocks % SUBS, 0, "columns must be whole super-blocks");
    let row_bytes = blocks / SUBS * super_block_bytes;
    assert!(
        weight.len() >= rows * row_bytes && output.len() >= acts.batch * rows,
        "weight or output is shorter than {rows} rows"
    );
    if rows == 0 || blocks == 0 || acts.batch == 0 {
        return;
    }
    let unpacked_bytes = blocks * BLOCK_BYTES;
    let panel = (PANEL_BYTES / unpacked_bytes).clamp(2, 64) & !1;
    let out = OutPtr(output.as_mut_ptr());
    run_grid(rows, acts, panel, |rows_range, groups| {
        let mut quants = vec![0u8; panel * unpacked_bytes];
        let mut scales = vec![0.0f32; panel * blocks];
        let mut aux = vec![0.0f32; panel * blocks];
        for p0 in rows_range.clone().step_by(panel) {
            let p1 = (p0 + panel).min(rows_range.end);
            weight[p0 * row_bytes..p1 * row_bytes]
                .chunks_exact(super_block_bytes)
                .zip(quants.chunks_exact_mut(SUBS * BLOCK_BYTES))
                .zip(scales.chunks_exact_mut(SUBS))
                .zip(aux.chunks_exact_mut(SUBS))
                .for_each(|(((src, q), s), a)| unpack(src, q, s, a));
            let row = |r: usize| {
                let i = r - p0;
                UnpackedRow {
                    quants: &quants[i * unpacked_bytes..(i + 1) * unpacked_bytes],
                    scales: &scales[i * blocks..(i + 1) * blocks],
                    aux: &aux[i * blocks..(i + 1) * blocks],
                }
            };
            for g in groups.clone() {
                let valid = (acts.batch - g * TG).min(TG);
                for r in (p0..p1).step_by(2) {
                    // An odd last row is paired with itself.
                    let n = (p1 - r).min(2);
                    let res = tile(&row(r), &row(r + n - 1), g);
                    for (i, vals) in res.iter().enumerate().take(n) {
                        for (t, &v) in vals.iter().enumerate().take(valid) {
                            // SAFETY: in bounds (`output` holds `batch * rows`,
                            // checked above), and this task alone owns these
                            // rows × tokens.
                            unsafe { out.write((g * TG + t) * rows + r + i, v) };
                        }
                    }
                }
            }
        }
    });
}

fn f16_at(block: &[u8], at: usize) -> f32 {
    f16_to_f32_inline(u16::from_le_bytes([block[at], block[at + 1]]))
}

/// ggml `block_q4_K`: value = `scale * q - min`, with q in 0..=15.
fn unpack_q4k_block(src: &[u8], quants: &mut [u8], scales: &mut [f32], mins: &mut [f32]) {
    let (d, dmin) = (f16_at(src, 0), f16_at(src, 2));
    let (sc, mn) = unpack_q4k_scales(&src[4..16]);
    let pairs = quants.chunks_exact_mut(2 * BLOCK_BYTES);
    for (g, (bytes, pair)) in src[16..].chunks_exact(QK).zip(pairs).enumerate() {
        // Byte group g: low nibbles are block 2g, high nibbles block 2g + 1.
        let (lo, hi) = pair.split_at_mut(BLOCK_BYTES);
        for ((&b, l), h) in bytes.iter().zip(&mut lo[2..]).zip(&mut hi[2..]) {
            *l = b & 0x0F;
            *h = b >> 4;
        }
        scales[2 * g] = d * sc[g] as f32;
        scales[2 * g + 1] = d * sc[g + 4] as f32;
        mins[2 * g] = dmin * mn[g] as f32;
        mins[2 * g + 1] = dmin * mn[g + 4] as f32;
    }
}

/// ggml `block_q6_K`: value = `scale * q`, with q in -32..=31.
fn unpack_q6k_block(src: &[u8], quants: &mut [u8], scales: &mut [f32], scales_hi: &mut [f32]) {
    let d = f16_at(src, 208);
    for (k, block) in quants.chunks_exact_mut(BLOCK_BYTES).enumerate() {
        // Block k: low 4 bits from a nibble of ql, top 2 bits from qh.
        let (half, quarter) = (k / 4, k % 4);
        let ql = &src[half * 64 + (quarter % 2) * 32..][..QK];
        let qh = &src[128 + half * 32..][..QK];
        let (low_shift, high_shift) = (quarter / 2 * 4, quarter * 2);
        for ((q, &l), &h) in block[2..].iter_mut().zip(ql).zip(qh) {
            let v = ((l >> low_shift) & 0x0F) | (((h >> high_shift) & 3) << 4);
            *q = v.wrapping_sub(32);
        }
        scales[k] = d * (src[192 + 2 * k] as i8) as f32;
        scales_hi[k] = d * (src[193 + 2 * k] as i8) as f32;
    }
}

/// `[groups][blocks][TG]`: each token's `scale * sum(quants)` per block.
fn block_sums4(acts: &PackedActivations) -> Vec<f32> {
    let blocks = acts.blocks;
    let mut sums = vec![0.0f32; acts.groups * blocks * TG];
    for (g, group) in sums.chunks_exact_mut(blocks * TG).enumerate() {
        for i in 0..TG {
            let (quants, scales) = token(acts, g, i);
            for (b, (q, s)) in quants.chunks_exact(QK).zip(scales).enumerate() {
                let sum: i32 = q.iter().map(|&v| v as i32).sum();
                group[b * TG + i] = s * sum as f32;
            }
        }
    }
    sums
}

/// Per token, the sum over blocks of `min * block sum`. Four blocks are
/// accumulated side by side so the loop vectorizes without waiting on one
/// chain of additions.
#[inline(always)]
fn min_terms(mins: &[f32], sums: &[f32]) -> [f32; TG] {
    let mut acc = [[0.0f32; TG]; 4];
    // Blocks come in super-blocks of eight, so there is no remainder.
    for (m, s) in mins.chunks_exact(4).zip(sums.chunks_exact(4 * TG)) {
        for (j, lane) in acc.iter_mut().enumerate() {
            for (i, a) in lane.iter_mut().enumerate() {
                *a += m[j] * s[j * TG + i];
            }
        }
    }
    std::array::from_fn(|i| (acc[0][i] + acc[1][i]) + (acc[2][i] + acc[3][i]))
}

/// Portable Q6_K kernel: one unpacked row × four tokens.
fn q6k_1x4(row: &UnpackedRow, acts: &PackedActivations, g: usize) -> [f32; TG] {
    let dot16 = |w: &[u8], t: &[i8]| -> f32 {
        let sum: i32 = w
            .iter()
            .zip(t)
            .map(|(&w, &t)| (w as i8) as i32 * t as i32)
            .sum();
        sum as f32
    };
    std::array::from_fn(|i| {
        let (quants, scales) = token(acts, g, i);
        let mut acc = 0.0f32;
        for (b, t) in quants.chunks_exact(QK).enumerate() {
            let w = &row.quants[b * BLOCK_BYTES + 2..(b + 1) * BLOCK_BYTES];
            let lo = dot16(&w[..16], &t[..16]) * row.scales[b];
            let hi = dot16(&w[16..], &t[16..]) * row.aux[b];
            acc += scales[b] * (lo + hi);
        }
        acc
    })
}

/// Two unpacked Q6_K rows × four tokens.
///
/// # Safety
/// NEON (baseline), and SDOT when `SDOT` is true. Rows hold `acts.blocks`
/// blocks, scales and aux values; `g < acts.groups`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn q6k_2x4_neon<const SDOT: bool>(
    a: &UnpackedRow,
    b: &UnpackedRow,
    acts: &PackedActivations,
    g: usize,
) -> [[f32; TG]; 2] {
    use std::arch::aarch64::*;
    let cols = acts.cols();
    let q = acts.quants.as_ptr().add(g * TG * cols);
    let s4 = scales4(acts, g).as_ptr();
    let mut acc = [vdupq_n_f32(0.0); 2];
    for k in 0..acts.blocks {
        let ts = vld1q_f32(s4.add(k * TG));
        for (row, acc) in [a, b].into_iter().zip(&mut acc) {
            let w = row.quants.as_ptr().add(k * BLOCK_BYTES + 2) as *const i8;
            let (w0, w1) = (vld1q_s8(w), vld1q_s8(w.add(16)));
            // Dot products of one 16-wide half, one lane per token.
            let half = |w: int8x16_t, at: usize| {
                let dot = |t: usize| {
                    let x = vld1q_s8(q.add(t * cols + at));
                    ggml_vdotq_s32::<SDOT>(vdupq_n_s32(0), w, x)
                };
                let d = vpaddq_s32(vpaddq_s32(dot(0), dot(1)), vpaddq_s32(dot(2), dot(3)));
                vcvtq_f32_s32(d)
            };
            let lo = vmulq_n_f32(half(w0, k * QK), *row.scales.get_unchecked(k));
            let sum = vfmaq_n_f32(lo, half(w1, k * QK + 16), *row.aux.get_unchecked(k));
            *acc = vfmaq_f32(*acc, sum, ts);
        }
    }
    let mut out = [[0.0f32; TG]; 2];
    vst1q_f32(out[0].as_mut_ptr(), acc[0]);
    vst1q_f32(out[1].as_mut_ptr(), acc[1]);
    out
}

/// Two unpacked Q6_K rows × four tokens, in two 2 × 2 passes like the Q8_0
/// `simd128::dot_2x4`. Lane partial sums are reduced once at the end.
///
/// # Safety
/// simd128. Rows hold `acts.blocks` blocks, scales and aux values;
/// `g < acts.groups`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn q6k_2x4_simd128(
    a: &UnpackedRow,
    b: &UnpackedRow,
    acts: &PackedActivations,
    g: usize,
) -> [[f32; TG]; 2] {
    use core::arch::wasm32::*;
    let cols = acts.cols();
    let q = acts.quants.as_ptr().add(g * TG * cols);
    let s4 = scales4(acts, g).as_ptr();
    // 16 weights: |w * t| <= 32 * 128, so two products fit in i16.
    let dot16 = |w: v128, t: v128| {
        f32x4_convert_i32x4(i32x4_extadd_pairwise_i16x8(i16x8_add(
            i16x8_extmul_low_i8x16(w, t),
            i16x8_extmul_high_i8x16(w, t),
        )))
    };
    let mut out = [[0.0f32; TG]; 2];
    for pair in 0..TG / 2 {
        let mut acc = [[f32x4_splat(0.0); 2]; 2];
        for k in 0..acts.blocks {
            let x = |t: usize, at: usize| {
                v128_load(q.add((2 * pair + t) * cols + k * QK + at) as *const v128)
            };
            let tokens = [(x(0, 0), x(0, 16)), (x(1, 0), x(1, 16))];
            for (row, acc) in [a, b].into_iter().zip(&mut acc) {
                let w = row.quants.as_ptr().add(k * BLOCK_BYTES + 2);
                let w0 = v128_load(w as *const v128);
                let w1 = v128_load(w.add(16) as *const v128);
                let lo = f32x4_splat(*row.scales.get_unchecked(k));
                let hi = f32x4_splat(*row.aux.get_unchecked(k));
                for (t, (&(x0, x1), acc)) in tokens.iter().zip(acc).enumerate() {
                    let dot = f32x4_add(f32x4_mul(dot16(w0, x0), lo), f32x4_mul(dot16(w1, x1), hi));
                    let scale = f32x4_splat(*s4.add(k * TG + 2 * pair + t));
                    *acc = f32x4_add(*acc, f32x4_mul(dot, scale));
                }
            }
        }
        for (out, acc) in out.iter_mut().zip(acc) {
            for (t, v) in acc.into_iter().enumerate() {
                out[2 * pair + t] = (f32x4_extract_lane::<0>(v) + f32x4_extract_lane::<1>(v))
                    + (f32x4_extract_lane::<2>(v) + f32x4_extract_lane::<3>(v));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{dot_q4k_q8_0_scalar, dot_q6k_q8_0_scalar};

    fn bytes(n: usize, seed: u32) -> Vec<u8> {
        let mut x = seed.wrapping_mul(2_654_435_761).max(1);
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                (x >> 16) as u8
            })
            .collect()
    }

    /// Random blocks (every nibble, high bit and signed scale occurs) with
    /// finite f16 scales at `scale_offsets`.
    fn weight(rows: usize, cols: usize, block: usize, scale_offsets: &[usize]) -> Vec<u8> {
        let mut data = bytes(rows * cols / 256 * block, (rows + cols) as u32);
        for (i, b) in data.chunks_exact_mut(block).enumerate() {
            for &at in scale_offsets {
                let bits = 0x1400 + ((i * 397 + at) % 0x0C00) as u16;
                b[at..at + 2].copy_from_slice(&bits.to_le_bytes());
            }
        }
        data
    }

    type Gemm = fn(Kernel, &[u8], usize, &PackedActivations, &mut [f32]);
    type RowDot = fn(&[u8], &[f32], &[i8], usize) -> f32;

    fn check(block: usize, scale_offsets: &[usize], gemm: Gemm, scalar: RowDot) {
        // The last shape is large enough for the multi-task rayon path and
        // two token blocks.
        for &(rows, cols, batch) in &[
            (1, 256, 1),
            (3, 256, 5),
            (17, 512, 7),
            (65, 2048, 4),
            (131, 1024, 130),
        ] {
            let w = weight(rows, cols, block, scale_offsets);
            let x: Vec<f32> = bytes(batch * cols, 9)
                .iter()
                .map(|&v| v as f32 / 100.0 - 1.0)
                .collect();
            let acts = PackedActivations::new(&x, batch, cols);
            let row_bytes = cols / 256 * block;
            for kernel in Kernel::available() {
                let mut out = vec![f32::NAN; batch * rows];
                gemm(kernel, &w, rows, &acts, &mut out);
                for (i, got) in out.iter().enumerate() {
                    let (t, r) = (i / rows, i % rows);
                    let (quants, scales) = token(&acts, t / TG, t % TG);
                    let row = &w[r * row_bytes..(r + 1) * row_bytes];
                    let want = scalar(row, scales, quants, cols / 256);
                    assert!(
                        (got - want).abs() <= 1e-4 * (1.0 + want.abs()),
                        "{kernel:?} {rows}x{cols} token {t} row {r}: {got} vs {want}"
                    );
                }
            }
        }
    }

    /// A `RUSTFLAGS` variable silently replaces the simd128 flag of
    /// `.cargo/config.toml`; the other tests would then pass on scalar code.
    #[cfg(target_arch = "wasm32")]
    #[test]
    fn wasm_gemm_tests_run_the_simd_kernels() {
        assert_eq!(format!("{:?}", Kernel::detect()), "Simd128");
    }

    #[test]
    fn q4k_gemm_matches_scalar_reference() {
        check(Q4K_BLOCK_BYTES, &[0, 2], gemm_q4k_with, dot_q4k_q8_0_scalar);
    }

    #[test]
    fn q6k_gemm_matches_scalar_reference() {
        check(Q6K_BLOCK_BYTES, &[208], gemm_q6k_with, dot_q6k_q8_0_scalar);
    }

    /// CPUs without SDOT must get the same bits as those with it.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn sdot_and_fallback_are_bit_identical() {
        if !crate::model::has_sdot() {
            return;
        }
        let cols = 512;
        let x: Vec<f32> = bytes(4 * cols, 3)
            .iter()
            .map(|&v| v as f32 - 99.0)
            .collect();
        let acts = PackedActivations::new(&x, 4, cols);
        let quants = bytes(acts.blocks * BLOCK_BYTES, 4);
        let scales: Vec<f32> = (0..acts.blocks).map(|b| b as f32 * 0.01 - 0.05).collect();
        let row = UnpackedRow {
            quants: &quants,
            scales: &scales,
            aux: &scales,
        };
        // SAFETY: SDOT was detected; the row covers `acts.blocks` blocks.
        let (fast, slow) = unsafe {
            (
                q6k_2x4_neon::<true>(&row, &row, &acts, 0),
                q6k_2x4_neon::<false>(&row, &row, &acts, 0),
            )
        };
        assert_eq!(fast, slow);
        // The Q8_0 kernel that Q4_K panels and Q8_0 weights share.
        let (q, s) = (row.quants, row.scales);
        // SAFETY: as above.
        let (fast, slow) = unsafe {
            (
                sdot_2x4::<true>(q, q, s, s, &acts, 0),
                sdot_2x4::<false>(q, q, s, s, &acts, 0),
            )
        };
        assert_eq!(fast, slow);
    }

    #[test]
    #[should_panic(expected = "shorter than")]
    fn short_weight_panics_before_reading() {
        let acts = PackedActivations::new(&[0.0; 256], 1, 256);
        gemm_q6k(&[0; Q6K_BLOCK_BYTES], 2, &acts, &mut [0.0; 2]);
    }
}
