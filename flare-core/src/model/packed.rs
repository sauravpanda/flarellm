//! CPU kernels for packed 4-bit and 6-bit GGUF weights against a Q8_0
//! quantized input, plus per-format dispatch shared by decode, prefill and
//! the vocabulary matrices.
//!
//! Q4_0, Q4_1 and Q6_K are added here; Q8_0 and Q4_K keep their tuned kernels in
//! the parent module and are dispatched to from [`matvec_packed_q8_into`] and
//! [`matvec_argmax_packed_q8`]. Block layouts follow ggml exactly
//! (`block_q4_0`, `block_q4_1`, `block_q6_K`), so bytes can be borrowed straight from a
//! memory-mapped GGUF file without repacking.

// Clippy 1.100 suggests `as_chunks`, which needs Rust 1.88; the MSRV is 1.85.
#![allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]

use super::{
    dequant_q8_0_row_into, f16_to_f32_inline, matvec_argmax_q4k_q8_preq, matvec_argmax_q8_0_preq,
    matvec_q4k_q8_into, matvec_q8_0_preq_into, unpack_q4k_scales, QuantizedInput, RawWeight,
    WeightFormat, Q4K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_SIZE,
};

#[cfg(target_arch = "aarch64")]
use super::with_sdot;

/// `block_q4_0`: f16 scale + 16 bytes of nibbles (32 weights).
pub(crate) const Q4_0_BLOCK_BYTES: usize = 18;
/// `block_q4_1`: f16 scale + f16 min + 16 bytes of nibbles (32 weights).
pub(crate) const Q4_1_BLOCK_BYTES: usize = 20;
/// `block_q6_K`: ql[128] + qh[64] + i8 scales[16] + f16 d (256 weights).
pub(crate) const Q6K_BLOCK_BYTES: usize = 210;
const K_BLOCK_VALUES: usize = 256;

/// Formats with a CPU matvec kernel against a Q8_0 input.
#[inline]
pub(crate) fn is_cpu_packed_format(format: WeightFormat) -> bool {
    matches!(
        format,
        WeightFormat::Q8_0
            | WeightFormat::Q4_0
            | WeightFormat::Q4_1
            | WeightFormat::Q4K
            | WeightFormat::Q6K
    )
}

/// Bytes in one row of `cols` weights, or `None` for formats without a CPU
/// kernel or a `cols` that is not a whole number of blocks.
pub(crate) fn packed_row_bytes(format: WeightFormat, cols: usize) -> Option<usize> {
    let (values, bytes) = match format {
        WeightFormat::Q8_0 => (Q8_0_BLOCK_SIZE, Q8_0_BLOCK_BYTES),
        WeightFormat::Q4_0 => (Q8_0_BLOCK_SIZE, Q4_0_BLOCK_BYTES),
        WeightFormat::Q4_1 => (Q8_0_BLOCK_SIZE, Q4_1_BLOCK_BYTES),
        WeightFormat::Q4K => (K_BLOCK_VALUES, Q4K_BLOCK_BYTES),
        WeightFormat::Q6K => (K_BLOCK_VALUES, Q6K_BLOCK_BYTES),
        _ => return None,
    };
    // `is_multiple_of` needs Rust 1.87; the MSRV is 1.85.
    #[allow(unknown_lints, clippy::manual_is_multiple_of)]
    if cols == 0 || cols % values != 0 {
        return None;
    }
    (cols / values).checked_mul(bytes)
}

/// Dequantize one packed row into `out` (its length is the column count).
/// Used for token-embedding lookups, one row per token.
pub(crate) fn dequant_packed_row_into(format: WeightFormat, bytes: &[u8], out: &mut [f32]) {
    match format {
        WeightFormat::Q8_0 => dequant_q8_0_row_into(bytes, out),
        WeightFormat::Q4_0 => {
            for (block, values) in bytes
                .chunks_exact(Q4_0_BLOCK_BYTES)
                .zip(out.chunks_exact_mut(Q8_0_BLOCK_SIZE))
            {
                let d = f16_to_f32_inline(u16::from_le_bytes([block[0], block[1]]));
                for (j, &q) in block[2..].iter().enumerate() {
                    values[j] = ((q & 0x0F) as i32 - 8) as f32 * d;
                    values[j + 16] = ((q >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        WeightFormat::Q4_1 => {
            for (block, values) in bytes
                .chunks_exact(Q4_1_BLOCK_BYTES)
                .zip(out.chunks_exact_mut(Q8_0_BLOCK_SIZE))
            {
                let d = f16_to_f32_inline(u16::from_le_bytes([block[0], block[1]]));
                let m = f16_to_f32_inline(u16::from_le_bytes([block[2], block[3]]));
                for (j, &q) in block[4..].iter().enumerate() {
                    values[j] = (q & 0x0F) as f32 * d + m;
                    values[j + 16] = (q >> 4) as f32 * d + m;
                }
            }
        }
        WeightFormat::Q4K => {
            for (block, values) in bytes
                .chunks_exact(Q4K_BLOCK_BYTES)
                .zip(out.chunks_exact_mut(K_BLOCK_VALUES))
            {
                let d = f16_to_f32_inline(u16::from_le_bytes([block[0], block[1]]));
                let dmin = f16_to_f32_inline(u16::from_le_bytes([block[2], block[3]]));
                // Group order: [g] = low nibbles of byte-group g, [g + 4] = high.
                let (sc, mn) = unpack_q4k_scales(&block[4..16]);
                let qs = &block[16..Q4K_BLOCK_BYTES];
                for g in 0..4 {
                    for l in 0..32 {
                        let q = qs[g * 32 + l];
                        values[g * 64 + l] =
                            d * sc[g] as f32 * (q & 0x0F) as f32 - dmin * mn[g] as f32;
                        values[g * 64 + 32 + l] =
                            d * sc[g + 4] as f32 * (q >> 4) as f32 - dmin * mn[g + 4] as f32;
                    }
                }
            }
        }
        WeightFormat::Q6K => {
            for (block, values) in bytes
                .chunks_exact(Q6K_BLOCK_BYTES)
                .zip(out.chunks_exact_mut(K_BLOCK_VALUES))
            {
                let d = f16_to_f32_inline(u16::from_le_bytes([block[208], block[209]]));
                for (w, value) in values.iter_mut().enumerate() {
                    let (q, scale) = q6k_value(block, w);
                    *value = d * scale as f32 * q as f32;
                }
            }
        }
        other => unreachable!("no packed row dequant for {other:?}"),
    }
}

/// Weight `w` (0..256) of a Q6_K block as (signed 6-bit value, i8 sub-block
/// scale), per ggml `dequantize_row_q6_K`.
#[inline]
fn q6k_value(block: &[u8], w: usize) -> (i32, i32) {
    let (ql, qh, scales) = (&block[..128], &block[128..192], &block[192..208]);
    let n = w / 128; // 128-value half
    let k = (w % 128) / 32; // quarter within the half
    let l = w % 32;
    let low = ql[n * 64 + (k % 2) * 32 + l];
    let low = if k < 2 { low & 0x0F } else { low >> 4 };
    let high = (qh[n * 32 + l] >> (2 * k)) & 3;
    let q = (low | (high << 4)) as i32 - 32;
    let scale = scales[n * 8 + 2 * k + l / 16] as i8 as i32;
    (q, scale)
}

// ---------------------------------------------------------------------------
// Q4_0 × Q8_0
// ---------------------------------------------------------------------------

/// Scalar Q4_0 × Q8_0 dot product for one row of `blocks` blocks.
#[cfg_attr(any(target_arch = "aarch64", target_arch = "wasm32"), allow(dead_code))] // tests; targets without SIMD
fn dot_q4_0_q8_0_scalar(row: &[u8], xs: &[f32], xq: &[i8], blocks: usize) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let blk = &row[b * Q4_0_BLOCK_BYTES..(b + 1) * Q4_0_BLOCK_BYTES];
        let d = f16_to_f32_inline(u16::from_le_bytes([blk[0], blk[1]]));
        let x = &xq[b * Q8_0_BLOCK_SIZE..(b + 1) * Q8_0_BLOCK_SIZE];
        let mut isum = 0i32;
        for (j, &q) in blk[2..].iter().enumerate() {
            isum += ((q & 0x0F) as i32 - 8) * x[j] as i32;
            isum += ((q >> 4) as i32 - 8) * x[j + 16] as i32;
        }
        sum += d * xs[b] * isum as f32;
    }
    sum
}

/// NEON Q4_0 × Q8_0 dot product: two SDOTs per 32-weight block.
///
/// # Safety
/// `row` must hold `blocks * 18` bytes, `xs` `blocks` scales and `xq`
/// `blocks * 32` quants (checked by the safe callers).
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_q4_0_q8_0_neon(row: &[u8], xs: &[f32], xq: &[i8], blocks: usize) -> f32 {
    with_sdot!(dot_q4_0_q8_0_neon_impl(row, xs, xq, blocks))
}

/// # Safety
/// As [`dot_q4_0_q8_0_neon`], and `SDOT` requires [`has_sdot`].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_q4_0_q8_0_neon_impl<const SDOT: bool>(
    row: &[u8],
    xs: &[f32],
    xq: &[i8],
    blocks: usize,
) -> f32 {
    use std::arch::aarch64::*;
    let mask = vdupq_n_u8(0x0F);
    let eight = vdupq_n_s8(8);
    let mut acc0 = vdupq_n_f32(0.0);
    let mut acc1 = vdupq_n_f32(0.0);
    let row_ptr = row.as_ptr();
    let xq_ptr = xq.as_ptr();
    let block = |b: usize| -> (f32, int32x4_t) {
        let blk = row_ptr.add(b * Q4_0_BLOCK_BYTES);
        let d = f16_to_f32_inline(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = vld1q_u8(blk.add(2));
        let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qs, mask)), eight);
        let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8::<4>(qs)), eight);
        let x = xq_ptr.add(b * Q8_0_BLOCK_SIZE);
        let dot = super::ggml_vdotq_s32::<SDOT>(vdupq_n_s32(0), lo, vld1q_s8(x));
        (
            d * xs[b],
            super::ggml_vdotq_s32::<SDOT>(dot, hi, vld1q_s8(x.add(16))),
        )
    };
    let mut b = 0;
    while b + 2 <= blocks {
        let (s0, p0) = block(b);
        let (s1, p1) = block(b + 1);
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(p0), s0);
        acc1 = vfmaq_n_f32(acc1, vcvtq_f32_s32(p1), s1);
        b += 2;
    }
    if b < blocks {
        let (s0, p0) = block(b);
        acc0 = vfmaq_n_f32(acc0, vcvtq_f32_s32(p0), s0);
    }
    vaddvq_f32(vaddq_f32(acc0, acc1))
}

/// simd128 Q4_0 × Q8_0 dot product, equal to [`dot_q4_0_q8_0_scalar`].
///
/// # Safety
/// The target must have simd128. As the scalar version, `row` must hold
/// `blocks * 18` bytes, `xs` `blocks` scales and `xq` `blocks * 32` quants.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn dot_q4_0_q8_0_simd128(row: &[u8], xs: &[f32], xq: &[i8], blocks: usize) -> f32 {
    use core::arch::wasm32::*;
    let mask = u8x16_splat(0x0F);
    let eight = i8x16_splat(8);
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let blk = row.as_ptr().add(b * Q4_0_BLOCK_BYTES);
        let d = f16_to_f32_inline(u16::from_le_bytes([*blk, *blk.add(1)]));
        let qs = v128_load(blk.add(2) as *const v128);
        let x = xq.as_ptr().add(b * Q8_0_BLOCK_SIZE);
        // A product is at most 8 * 128, so the four that meet in an i16 lane
        // cannot overflow.
        let dot = |w: v128, x: v128| {
            i16x8_add(i16x8_extmul_low_i8x16(w, x), i16x8_extmul_high_i8x16(w, x))
        };
        let lo = dot(
            i8x16_sub(v128_and(qs, mask), eight),
            v128_load(x as *const v128),
        );
        let hi = dot(
            i8x16_sub(u8x16_shr(qs, 4), eight),
            v128_load(x.add(16) as *const v128),
        );
        let v = i32x4_extadd_pairwise_i16x8(i16x8_add(lo, hi));
        let isum = i32x4_extract_lane::<0>(v)
            + i32x4_extract_lane::<1>(v)
            + i32x4_extract_lane::<2>(v)
            + i32x4_extract_lane::<3>(v);
        sum += d * *xs.get_unchecked(b) * isum as f32;
    }
    sum
}

#[inline]
fn dot_q4_0_q8_0(row: &[u8], xs: &[f32], xq: &[i8], blocks: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: lengths are checked by `check_shapes` before any row is
        // dispatched; NEON is baseline on aarch64.
        unsafe { dot_q4_0_q8_0_neon(row, xs, xq, blocks) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: compiled with simd128; lengths are checked as above.
        unsafe { dot_q4_0_q8_0_simd128(row, xs, xq, blocks) }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        dot_q4_0_q8_0_scalar(row, xs, xq, blocks)
    }
}

// ---------------------------------------------------------------------------
// Q4_1 × Q8_0
// ---------------------------------------------------------------------------
//
// w = d * q + m with unsigned 4-bit q, so against x = s * xq:
//   sum(w * x) = d * s * sum(q * xq) + m * s * sum(xq)

/// Scalar Q4_1 × Q8_0 dot product for one row of `blocks` blocks.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))] // tests; non-NEON targets
fn dot_q4_1_q8_0_scalar(row: &[u8], xs: &[f32], xq: &[i8], blocks: usize) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let blk = &row[b * Q4_1_BLOCK_BYTES..(b + 1) * Q4_1_BLOCK_BYTES];
        let d = f16_to_f32_inline(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32_inline(u16::from_le_bytes([blk[2], blk[3]]));
        let x = &xq[b * Q8_0_BLOCK_SIZE..(b + 1) * Q8_0_BLOCK_SIZE];
        let (mut dot, mut xsum) = (0i32, 0i32);
        for (j, &q) in blk[4..].iter().enumerate() {
            dot += (q & 0x0F) as i32 * x[j] as i32 + (q >> 4) as i32 * x[j + 16] as i32;
            xsum += x[j] as i32 + x[j + 16] as i32;
        }
        sum += xs[b] * (d * dot as f32 + m * xsum as f32);
    }
    sum
}

/// NEON Q4_1 × Q8_0 dot product.
///
/// # Safety
/// `row` must hold `blocks * 20` bytes, `xs` `blocks` scales and `xq`
/// `blocks * 32` quants (checked by the safe callers).
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_q4_1_q8_0_neon(row: &[u8], xs: &[f32], xq: &[i8], blocks: usize) -> f32 {
    with_sdot!(dot_q4_1_q8_0_neon_impl(row, xs, xq, blocks))
}

/// # Safety
/// As [`dot_q4_1_q8_0_neon`], and `SDOT` requires [`has_sdot`].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_q4_1_q8_0_neon_impl<const SDOT: bool>(
    row: &[u8],
    xs: &[f32],
    xq: &[i8],
    blocks: usize,
) -> f32 {
    use std::arch::aarch64::*;
    let mask = vdupq_n_u8(0x0F);
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let blk = row.as_ptr().add(b * Q4_1_BLOCK_BYTES);
        let d = f16_to_f32_inline(u16::from_le_bytes([*blk, *blk.add(1)]));
        let m = f16_to_f32_inline(u16::from_le_bytes([*blk.add(2), *blk.add(3)]));
        let qs = vld1q_u8(blk.add(4));
        let lo = vreinterpretq_s8_u8(vandq_u8(qs, mask));
        let hi = vreinterpretq_s8_u8(vshrq_n_u8::<4>(qs));
        let x = xq.as_ptr().add(b * Q8_0_BLOCK_SIZE);
        let (x0, x1) = (vld1q_s8(x), vld1q_s8(x.add(16)));
        let dot = super::ggml_vdotq_s32::<SDOT>(
            super::ggml_vdotq_s32::<SDOT>(vdupq_n_s32(0), lo, x0),
            hi,
            x1,
        );
        let xsum = vaddvq_s16(vaddq_s16(vpaddlq_s8(x0), vpaddlq_s8(x1))) as i32;
        sum += xs[b] * (d * vaddvq_s32(dot) as f32 + m * xsum as f32);
    }
    sum
}

#[inline]
fn dot_q4_1_q8_0(row: &[u8], xs: &[f32], xq: &[i8], blocks: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: lengths are checked by `check_shapes` before any row is
        // dispatched; NEON is baseline on aarch64.
        unsafe { dot_q4_1_q8_0_neon(row, xs, xq, blocks) }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        dot_q4_1_q8_0_scalar(row, xs, xq, blocks)
    }
}

// ---------------------------------------------------------------------------
// Q6_K × Q8_0
// ---------------------------------------------------------------------------
//
// A Q6_K block (256 weights) splits into two halves of 128; each half has 4
// quarters of 32 weights, which line up with one Q8_0 input block each.
// Quarter k of half n: low 4 bits from ql[64n + 32(k % 2) ..] (low nibble for
// k < 2, high nibble otherwise), top 2 bits from qh[32n ..] >> 2k, and the
// i8 scales[8n + 2k] / [8n + 2k + 1] for its first / second 16 weights.

/// Scalar Q6_K × Q8_0 dot product for one row of `blocks` super-blocks.
#[cfg_attr(any(target_arch = "aarch64", target_arch = "wasm32"), allow(dead_code))] // tests; targets without SIMD
pub(crate) fn dot_q6k_q8_0_scalar(row: &[u8], xs: &[f32], xq: &[i8], blocks: usize) -> f32 {
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let blk = &row[b * Q6K_BLOCK_BYTES..(b + 1) * Q6K_BLOCK_BYTES];
        let d = f16_to_f32_inline(u16::from_le_bytes([blk[208], blk[209]]));
        let mut bsum = 0.0f32;
        for sub in 0..8 {
            let xi = b * 8 + sub;
            let x = &xq[xi * Q8_0_BLOCK_SIZE..(xi + 1) * Q8_0_BLOCK_SIZE];
            let mut isum = 0i32;
            for (half, xs16) in x.chunks_exact(16).enumerate() {
                let mut dot = 0i32;
                let mut scale = 0i32;
                for (i, &xv) in xs16.iter().enumerate() {
                    let (q, s) = q6k_value(blk, sub * 32 + half * 16 + i);
                    dot += q * xv as i32;
                    scale = s;
                }
                isum += dot * scale;
            }
            bsum += xs[xi] * isum as f32;
        }
        sum += d * bsum;
    }
    sum
}

/// NEON Q6_K × Q8_0 dot product.
///
/// # Safety
/// `row` must hold `blocks * 210` bytes, `xs` `blocks * 8` scales and `xq`
/// `blocks * 256` quants (checked by the safe callers).
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn dot_q6k_q8_0_neon(row: &[u8], xs: &[f32], xq: &[i8], blocks: usize) -> f32 {
    with_sdot!(dot_q6k_q8_0_neon_impl(row, xs, xq, blocks))
}

/// # Safety
/// As [`dot_q6k_q8_0_neon`], and `SDOT` requires [`has_sdot`].
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn dot_q6k_q8_0_neon_impl<const SDOT: bool>(
    row: &[u8],
    xs: &[f32],
    xq: &[i8],
    blocks: usize,
) -> f32 {
    use std::arch::aarch64::*;
    let m4 = vdupq_n_u8(0x0F);
    let m3 = vdupq_n_u8(0x03);
    let m32 = vdupq_n_s8(32);
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let blk = row.as_ptr().add(b * Q6K_BLOCK_BYTES);
        let qh_base = blk.add(128);
        let scales = blk.add(192) as *const i8;
        let d = f16_to_f32_inline(u16::from_le_bytes([*blk.add(208), *blk.add(209)]));
        let mut bsum = 0.0f32;
        for n in 0..2 {
            let ql = blk.add(n * 64);
            let qh = qh_base.add(n * 32);
            let ql0 = vld1q_u8(ql);
            let ql1 = vld1q_u8(ql.add(16));
            let ql2 = vld1q_u8(ql.add(32));
            let ql3 = vld1q_u8(ql.add(48));
            let qh0 = vld1q_u8(qh);
            let qh1 = vld1q_u8(qh.add(16));
            // (first 16, second 16) unsigned 6-bit values for each quarter.
            let quarters = [
                (
                    vorrq_u8(vandq_u8(ql0, m4), vshlq_n_u8::<4>(vandq_u8(qh0, m3))),
                    vorrq_u8(vandq_u8(ql1, m4), vshlq_n_u8::<4>(vandq_u8(qh1, m3))),
                ),
                (
                    vorrq_u8(
                        vandq_u8(ql2, m4),
                        vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh0), m3)),
                    ),
                    vorrq_u8(
                        vandq_u8(ql3, m4),
                        vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<2>(qh1), m3)),
                    ),
                ),
                (
                    vorrq_u8(
                        vshrq_n_u8::<4>(ql0),
                        vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh0), m3)),
                    ),
                    vorrq_u8(
                        vshrq_n_u8::<4>(ql1),
                        vshlq_n_u8::<4>(vandq_u8(vshrq_n_u8::<4>(qh1), m3)),
                    ),
                ),
                (
                    vorrq_u8(vshrq_n_u8::<4>(ql2), vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh0))),
                    vorrq_u8(vshrq_n_u8::<4>(ql3), vshlq_n_u8::<4>(vshrq_n_u8::<6>(qh1))),
                ),
            ];
            for (k, &(first, second)) in quarters.iter().enumerate() {
                let xi = b * 8 + n * 4 + k;
                let x = xq.as_ptr().add(xi * Q8_0_BLOCK_SIZE);
                let w0 = vsubq_s8(vreinterpretq_s8_u8(first), m32);
                let w1 = vsubq_s8(vreinterpretq_s8_u8(second), m32);
                let d0 = vaddvq_s32(super::ggml_vdotq_s32::<SDOT>(
                    vdupq_n_s32(0),
                    w0,
                    vld1q_s8(x),
                ));
                let d1 = vaddvq_s32(super::ggml_vdotq_s32::<SDOT>(
                    vdupq_n_s32(0),
                    w1,
                    vld1q_s8(x.add(16)),
                ));
                let isum = d0 * *scales.add(n * 8 + 2 * k) as i32
                    + d1 * *scales.add(n * 8 + 2 * k + 1) as i32;
                bsum += xs[xi] * isum as f32;
            }
        }
        sum += d * bsum;
    }
    sum
}

/// WASM SIMD128 Q6_K × Q8_0 dot product, block by block as the scalar kernel.
///
/// # Safety
/// simd128. As [`dot_q6k_q8_0_scalar`], `row` must hold `blocks * 210` bytes,
/// `xs` `blocks * 8` scales and `xq` `blocks * 256` quants.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline]
unsafe fn dot_q6k_q8_0_simd128(row: &[u8], xs: &[f32], xq: &[i8], blocks: usize) -> f32 {
    use core::arch::wasm32::*;
    let m4 = u8x16_splat(0x0F);
    let m3 = u8x16_splat(0x03);
    let m32 = i8x16_splat(32);
    let load = |p: *const u8| v128_load(p as *const v128);
    let mut sum = 0.0f32;
    for b in 0..blocks {
        let blk = row.as_ptr().add(b * Q6K_BLOCK_BYTES);
        let scales = blk.add(192) as *const i8;
        let d = f16_to_f32_inline(u16::from_le_bytes([*blk.add(208), *blk.add(209)]));
        let mut bsum = 0.0f32;
        for n in 0..2 {
            // Scaled integer dot of 16 weights, in four lanes. A 6-bit weight
            // times an i8 is at most 32 * 128, so adding two products in i16
            // cannot overflow.
            let dot = |low: v128, high: v128, k: usize, half: usize| {
                let w = i8x16_sub(v128_or(low, i8x16_shl(v128_and(high, m3), 4)), m32);
                let xi = b * 8 + n * 4 + k;
                let x = v128_load(xq.as_ptr().add(xi * Q8_0_BLOCK_SIZE + half * 16) as *const v128);
                let pairs = i16x8_add(i16x8_extmul_low_i8x16(w, x), i16x8_extmul_high_i8x16(w, x));
                let scale = *scales.add(n * 8 + 2 * k + half) as i32;
                i32x4_mul(i32x4_extadd_pairwise_i16x8(pairs), i32x4_splat(scale))
            };
            let ql = blk.add(n * 64);
            let qh = blk.add(128 + n * 32);
            let (ql0, ql1) = (load(ql), load(ql.add(16)));
            let (ql2, ql3) = (load(ql.add(32)), load(ql.add(48)));
            let (qh0, qh1) = (load(qh), load(qh.add(16)));
            let quarters = [
                i32x4_add(
                    dot(v128_and(ql0, m4), qh0, 0, 0),
                    dot(v128_and(ql1, m4), qh1, 0, 1),
                ),
                i32x4_add(
                    dot(v128_and(ql2, m4), u8x16_shr(qh0, 2), 1, 0),
                    dot(v128_and(ql3, m4), u8x16_shr(qh1, 2), 1, 1),
                ),
                i32x4_add(
                    dot(u8x16_shr(ql0, 4), u8x16_shr(qh0, 4), 2, 0),
                    dot(u8x16_shr(ql1, 4), u8x16_shr(qh1, 4), 2, 1),
                ),
                i32x4_add(
                    dot(u8x16_shr(ql2, 4), u8x16_shr(qh0, 6), 3, 0),
                    dot(u8x16_shr(ql3, 4), u8x16_shr(qh1, 6), 3, 1),
                ),
            ];
            for (k, &v) in quarters.iter().enumerate() {
                let isum = i32x4_extract_lane::<0>(v)
                    + i32x4_extract_lane::<1>(v)
                    + i32x4_extract_lane::<2>(v)
                    + i32x4_extract_lane::<3>(v);
                bsum += *xs.get_unchecked(b * 8 + n * 4 + k) * isum as f32;
            }
        }
        sum += d * bsum;
    }
    sum
}

#[inline]
fn dot_q6k_q8_0(row: &[u8], xs: &[f32], xq: &[i8], blocks: usize) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: lengths are checked by `check_shapes` before any row is
        // dispatched; NEON is baseline on aarch64.
        unsafe { dot_q6k_q8_0_neon(row, xs, xq, blocks) }
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // SAFETY: compiled with simd128; lengths are checked as above.
        unsafe { dot_q6k_q8_0_simd128(row, xs, xq, blocks) }
    }
    #[cfg(not(any(
        target_arch = "aarch64",
        all(target_arch = "wasm32", target_feature = "simd128")
    )))]
    {
        dot_q6k_q8_0_scalar(row, xs, xq, blocks)
    }
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

/// Columns of `rw`, from its block count.
#[inline]
pub(crate) fn packed_cols(rw: &RawWeight) -> usize {
    rw.blocks_per_row * rw.format.weights_per_block()
}

/// Panics (instead of reading out of bounds) when `rw` and `preq` disagree.
fn check_shapes(rw: &RawWeight, preq: &QuantizedInput) -> usize {
    let cols = packed_cols(rw);
    let row_bytes = packed_row_bytes(rw.format, cols)
        .unwrap_or_else(|| panic!("no CPU kernel for {:?} with {cols} columns", rw.format));
    assert!(
        preq.blocks_per_row * Q8_0_BLOCK_SIZE == cols
            && preq.scales.len() >= preq.blocks_per_row
            && preq.quants.len() >= cols,
        "quantized input does not cover {cols} columns"
    );
    assert!(
        rw.data.len() >= rw.num_rows * row_bytes,
        "packed weight is shorter than {} rows",
        rw.num_rows
    );
    row_bytes
}

/// One row of a Q4_0 / Q4_1 / Q6_K weight against the quantized input.
#[inline]
fn row_dot(format: WeightFormat, row: &[u8], preq: &QuantizedInput) -> f32 {
    let (xs, xq) = (&preq.scales[..], &preq.quants[..]);
    match format {
        WeightFormat::Q4_0 => dot_q4_0_q8_0(row, xs, xq, preq.blocks_per_row),
        WeightFormat::Q4_1 => dot_q4_1_q8_0(row, xs, xq, preq.blocks_per_row),
        WeightFormat::Q6K => dot_q6k_q8_0(row, xs, xq, preq.blocks_per_row / 8),
        other => unreachable!("row_dot does not handle {other:?}"),
    }
}

/// Rows `first..first + out.len()` of `rw · x`.
#[cfg(target_arch = "aarch64")]
fn packed_rows_into(
    rw: &RawWeight,
    row_bytes: usize,
    first: usize,
    preq: &QuantizedInput,
    out: &mut [f32],
) {
    let rows = &rw.data[first * row_bytes..(first + out.len()) * row_bytes];
    let (xs, xq) = (&preq.scales[..], &preq.quants[..]);
    let rows = rows.chunks_exact(row_bytes).zip(out);
    // SAFETY: `check_shapes` checked the row and input lengths; NEON is
    // baseline on aarch64.
    match rw.format {
        WeightFormat::Q8_0 => rows.for_each(|(row, value)| {
            *value = unsafe { super::dot_q8_0_q8_0_neon(row, xs, xq, preq.blocks_per_row) }
        }),
        WeightFormat::Q4K => rows.for_each(|(row, value)| {
            *value = unsafe { super::dot_q4k_q8_0_neon(row, xs, xq, preq.blocks_per_row / 8) }
        }),
        format => rows.for_each(|(row, value)| *value = row_dot(format, row, preq)),
    }
}

/// Several matvecs that share one input (Q/K/V, or gate and up), as one
/// parallel region: waking the pool costs about as much as a small projection,
/// and rows of the big projection fill the gaps left by the small ones.
pub(crate) fn matvec_packed_q8_stacked_into<const N: usize>(
    preq: &QuantizedInput,
    parts: [(&RawWeight, &mut [f32]); N],
) {
    #[cfg(target_arch = "aarch64")]
    {
        let rows: usize = parts.iter().map(|(rw, _)| rw.num_rows).sum();
        if let Some(chunk_rows) = super::matvec_chunk_rows(rows, preq.quants.len()) {
            use rayon::prelude::*;
            let mut tasks = Vec::with_capacity(rows / chunk_rows + N);
            for (rw, out) in parts {
                assert_eq!(out.len(), rw.num_rows, "output length must equal rows");
                let row_bytes = check_shapes(rw, preq);
                for (i, chunk) in out.chunks_mut(chunk_rows).enumerate() {
                    tasks.push((rw, row_bytes, i * chunk_rows, chunk));
                }
            }
            tasks
                .into_par_iter()
                .with_max_len(1)
                .for_each(|(rw, row_bytes, first, out)| {
                    packed_rows_into(rw, row_bytes, first, preq, out)
                });
            return;
        }
    }
    for (rw, out) in parts {
        matvec_packed_q8_into(rw, preq, out);
    }
}

/// `out = rw · x` for any CPU-packed weight (Q8_0, Q4_0, Q4_1, Q4_K, Q6_K), with `x` already
/// quantized to Q8_0 (`quantize_input_q8_0_into`).
pub fn matvec_packed_q8_into(rw: &RawWeight, preq: &QuantizedInput, out: &mut [f32]) {
    assert_eq!(out.len(), rw.num_rows, "output length must equal rows");
    let row_bytes = check_shapes(rw, preq);
    let cols = packed_cols(rw);
    match rw.format {
        WeightFormat::Q8_0 => return matvec_q8_0_preq_into(&rw.data, preq, rw.num_rows, out),
        WeightFormat::Q4K => return matvec_q4k_q8_into(&rw.data, preq, rw.num_rows, cols, out),
        _ => {}
    }
    let data: &[u8] = &rw.data;
    let format = rw.format;
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(chunk_rows) = super::matvec_chunk_rows(rw.num_rows, cols) {
        use rayon::prelude::*;
        out.par_chunks_mut(chunk_rows)
            .enumerate()
            .for_each(|(chunk, values)| {
                let first = chunk * chunk_rows;
                for (i, value) in values.iter_mut().enumerate() {
                    let start = (first + i) * row_bytes;
                    *value = row_dot(format, &data[start..start + row_bytes], preq);
                }
            });
        return;
    }
    for (row, value) in data.chunks_exact(row_bytes).zip(out.iter_mut()) {
        *value = row_dot(format, row, preq);
    }
}

/// Greedy argmax of `rw · x` without materializing the output, for any
/// CPU-packed weight. Ties keep the lowest row.
pub fn matvec_argmax_packed_q8(rw: &RawWeight, preq: &QuantizedInput) -> (usize, f32) {
    let row_bytes = check_shapes(rw, preq);
    let cols = packed_cols(rw);
    match rw.format {
        WeightFormat::Q8_0 => return matvec_argmax_q8_0_preq(&rw.data, preq, rw.num_rows),
        WeightFormat::Q4K => return matvec_argmax_q4k_q8_preq(&rw.data, preq, rw.num_rows, cols),
        _ => {}
    }
    let data: &[u8] = &rw.data[..rw.num_rows * row_bytes];
    let format = rw.format;
    let best = |acc: (usize, f32), next: (usize, f32)| {
        if next.1 > acc.1 || (next.1 == acc.1 && next.0 < acc.0) {
            next
        } else {
            acc
        }
    };
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(chunk_rows) = super::matvec_chunk_rows(rw.num_rows, cols) {
        use rayon::prelude::*;
        return data
            .par_chunks(chunk_rows * row_bytes)
            .enumerate()
            .map(|(chunk, rows)| {
                rows.chunks_exact(row_bytes)
                    .enumerate()
                    .fold((0, f32::NEG_INFINITY), |acc, (i, row)| {
                        best(acc, (chunk * chunk_rows + i, row_dot(format, row, preq)))
                    })
            })
            .reduce(|| (0, f32::NEG_INFINITY), best);
    }
    data.chunks_exact(row_bytes)
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |acc, (i, row)| {
            best(acc, (i, row_dot(format, row, preq)))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::quantize_input_q8_0;
    use crate::weight_bytes::WeightBytes;

    /// Tiny deterministic generator (no external RNG in core tests).
    struct Lcg(u64);
    impl Lcg {
        fn next_u32(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn byte(&mut self) -> u8 {
            self.next_u32() as u8
        }
        fn f32(&mut self) -> f32 {
            (self.next_u32() % 20001) as f32 / 10000.0 - 1.0
        }
    }

    /// An f16 scale in a realistic range for weights (about 0.001..0.03).
    fn scale_bits(rng: &mut Lcg) -> [u8; 2] {
        let bits = 0x1400 + (rng.next_u32() % 0x0C00) as u16;
        bits.to_le_bytes()
    }

    fn random_rows(format: WeightFormat, rows: usize, cols: usize, rng: &mut Lcg) -> Vec<u8> {
        let row_bytes = packed_row_bytes(format, cols).unwrap();
        let mut data: Vec<u8> = (0..rows * row_bytes).map(|_| rng.byte()).collect();
        let (block_bytes, scale_offsets): (usize, &[usize]) = match format {
            WeightFormat::Q4_0 => (Q4_0_BLOCK_BYTES, &[0]),
            WeightFormat::Q4_1 => (Q4_1_BLOCK_BYTES, &[0, 2]),
            WeightFormat::Q6K => (Q6K_BLOCK_BYTES, &[208]),
            WeightFormat::Q4K => (Q4K_BLOCK_BYTES, &[0, 2]),
            _ => unreachable!(),
        };
        for block in data.chunks_exact_mut(block_bytes) {
            for &off in scale_offsets {
                block[off..off + 2].copy_from_slice(&scale_bits(rng));
            }
        }
        data
    }

    fn raw(format: WeightFormat, data: Vec<u8>, rows: usize, cols: usize) -> RawWeight {
        RawWeight {
            data: WeightBytes::from(data),
            format,
            num_rows: rows,
            blocks_per_row: cols / format.weights_per_block(),
        }
    }

    /// Reference: dequantize both sides to f32 and accumulate in f64.
    fn reference(rw: &RawWeight, preq: &QuantizedInput) -> Vec<f32> {
        let cols = packed_cols(rw);
        let row_bytes = packed_row_bytes(rw.format, cols).unwrap();
        let x: Vec<f64> = (0..cols)
            .map(|i| preq.scales[i / 32] as f64 * preq.quants[i] as f64)
            .collect();
        let mut row = vec![0.0f32; cols];
        rw.data
            .chunks_exact(row_bytes)
            .map(|bytes| {
                dequant_packed_row_into(rw.format, bytes, &mut row);
                row.iter().zip(&x).map(|(&w, &v)| w as f64 * v).sum::<f64>() as f32
            })
            .collect()
    }

    fn check_format(format: WeightFormat) {
        let mut rng = Lcg(format as u64 + 7);
        for &(rows, cols) in &[(3usize, 256usize), (64, 512), (1100, 1024)] {
            let rw = raw(
                format,
                random_rows(format, rows, cols, &mut rng),
                rows,
                cols,
            );
            let input: Vec<f32> = (0..cols).map(|_| rng.f32()).collect();
            let preq = quantize_input_q8_0(&input);
            let expected = reference(&rw, &preq);
            let mut got = vec![0.0f32; rows];
            matvec_packed_q8_into(&rw, &preq, &mut got);
            for (r, (&g, &e)) in got.iter().zip(&expected).enumerate() {
                let tol = 1e-4 * e.abs().max(1.0);
                assert!(
                    (g - e).abs() <= tol,
                    "{format:?} {rows}x{cols} row {r}: got {g}, expected {e}"
                );
            }
            // The scalar kernels agree with the SIMD ones.
            let row_bytes = packed_row_bytes(format, cols).unwrap();
            for (r, bytes) in rw.data.chunks_exact(row_bytes).enumerate().take(8) {
                let scalar = match format {
                    WeightFormat::Q4_0 => {
                        dot_q4_0_q8_0_scalar(bytes, &preq.scales, &preq.quants, cols / 32)
                    }
                    WeightFormat::Q4_1 => {
                        dot_q4_1_q8_0_scalar(bytes, &preq.scales, &preq.quants, cols / 32)
                    }
                    WeightFormat::Q6K => {
                        dot_q6k_q8_0_scalar(bytes, &preq.scales, &preq.quants, cols / 256)
                    }
                    WeightFormat::Q4K => super::super::dot_q4k_q8_0_scalar(
                        bytes,
                        &preq.scales,
                        &preq.quants,
                        cols / 256,
                    ),
                    _ => unreachable!(),
                };
                assert!((scalar - got[r]).abs() <= 1e-4 * got[r].abs().max(1.0));
            }
            let (idx, val) = matvec_argmax_packed_q8(&rw, &preq);
            let best = expected.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            assert!((val - got[idx]).abs() <= 1e-6 * val.abs().max(1.0));
            assert!((val - best).abs() <= 1e-4 * best.abs().max(1.0));
        }
    }

    #[test]
    fn q4_0_matches_dequantized_reference() {
        check_format(WeightFormat::Q4_0);
    }

    #[test]
    fn q4_0_batches_match_single_tokens() {
        use crate::model::{ComputeBackend, CpuBackend};
        let mut rng = Lcg(5);
        let (rows, cols) = (37, 512);
        let rw = raw(
            WeightFormat::Q4_0,
            random_rows(WeightFormat::Q4_0, rows, cols, &mut rng),
            rows,
            cols,
        );
        // Below four tokens each goes through the matvec, from four the GEMM.
        for batch in [1, 3, 4, 5, 13, 70] {
            let input: Vec<f32> = (0..batch * cols).map(|_| rng.f32()).collect();
            let got = CpuBackend.batched_dequant_matmul(&rw, &input, batch);
            for (x, got) in input.chunks(cols).zip(got.chunks(rows)) {
                let preq = quantize_input_q8_0(x);
                let mut want = vec![0.0; rows];
                matvec_packed_q8_into(&rw, &preq, &mut want);
                for (a, b) in got.iter().zip(&want) {
                    assert!(
                        (a - b).abs() <= 1e-4 * (1.0 + b.abs()),
                        "batch {batch}: {a} vs {b}"
                    );
                }
            }
        }
    }

    #[test]
    fn q4_1_matches_dequantized_reference() {
        check_format(WeightFormat::Q4_1);
    }

    #[test]
    fn q6k_matches_dequantized_reference() {
        check_format(WeightFormat::Q6K);
    }

    #[test]
    fn q4k_matches_dequantized_reference() {
        check_format(WeightFormat::Q4K);
    }

    /// Spot values from ggml's documented layouts, independent of the
    /// helpers above.
    #[test]
    fn dequant_follows_ggml_layouts() {
        // Q4_0: weight j < 16 is the low nibble of qs[j], j + 16 its high one.
        let mut q4_0 = vec![0u8; Q4_0_BLOCK_BYTES];
        q4_0[..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
        q4_0[2] = 0xF0; // w0 = 0 - 8, w16 = 15 - 8
        let mut out = [0.0f32; 32];
        dequant_packed_row_into(WeightFormat::Q4_0, &q4_0, &mut out);
        assert_eq!((out[0], out[16], out[1]), (-8.0, 7.0, -8.0));

        // Q6_K: w = 64 + 3 lives in the high nibble of ql[3] with qh[3] bits 4-5
        // and scale index 4.
        let mut q6 = vec![0u8; Q6K_BLOCK_BYTES];
        q6[208..210].copy_from_slice(&0x3C00u16.to_le_bytes());
        q6[3] = 0xA0; // high nibble 10
        q6[128 + 3] = 0b0010_0000; // bits 4-5 = 2 -> +32
        q6[192 + 4] = 3;
        let mut out = [0.0f32; 256];
        dequant_packed_row_into(WeightFormat::Q6K, &q6, &mut out);
        assert_eq!(out[67], 3.0 * ((10 + 32) - 32) as f32);
        assert_eq!(out[3], 0.0 * -32.0); // scale[0] = 0
    }

    #[test]
    #[should_panic(expected = "does not cover")]
    fn mismatched_input_panics_before_reading() {
        let rw = raw(WeightFormat::Q6K, vec![0; Q6K_BLOCK_BYTES], 1, 256);
        let preq = quantize_input_q8_0(&[0.0; 32]);
        let mut out = [0.0f32; 1];
        matvec_packed_q8_into(&rw, &preq, &mut out);
    }

    /// Random weight bytes with small positive scales, `cols` = 512.
    #[cfg(not(target_arch = "wasm32"))]
    fn random_weight(format: WeightFormat, rows: usize, rng: &mut Lcg) -> RawWeight {
        let cols = 512;
        let row_bytes = packed_row_bytes(format, cols).unwrap();
        let mut data: Vec<u8> = (0..rows * row_bytes).map(|_| rng.byte()).collect();
        // f16 fields at these offsets must be finite; 0x2E66 is about 0.1.
        let (block, scales): (usize, &[usize]) = match format {
            WeightFormat::Q8_0 => (Q8_0_BLOCK_BYTES, &[0]),
            WeightFormat::Q4_0 => (Q4_0_BLOCK_BYTES, &[0]),
            WeightFormat::Q4_1 => (Q4_1_BLOCK_BYTES, &[0, 2]),
            WeightFormat::Q4K => (Q4K_BLOCK_BYTES, &[0, 2]),
            WeightFormat::Q6K => (Q6K_BLOCK_BYTES, &[208]),
            other => unreachable!("{other:?}"),
        };
        for b in data.chunks_mut(block) {
            for &at in scales {
                b[at..at + 2].copy_from_slice(&0x2E66u16.to_le_bytes());
            }
        }
        RawWeight {
            data: WeightBytes::from(data),
            format,
            num_rows: rows,
            blocks_per_row: cols / format.weights_per_block(),
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    const FORMATS: [WeightFormat; 5] = [
        WeightFormat::Q8_0,
        WeightFormat::Q4_0,
        WeightFormat::Q4_1,
        WeightFormat::Q4K,
        WeightFormat::Q6K,
    ];

    #[cfg(not(target_arch = "wasm32"))]
    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    /// Splitting rows over any number of threads must not change a single bit.
    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn stacked_matvec_is_bit_identical_at_every_thread_count() {
        let mut rng = Lcg(11);
        let x: Vec<f32> = (0..512).map(|_| rng.f32()).collect();
        let preq = quantize_input_q8_0(&x);
        for format in FORMATS {
            // Odd and unequal row counts exercise the chunk edges.
            let (a, b) = (
                random_weight(format, 2049, &mut rng),
                random_weight(format, 515, &mut rng),
            );
            let run = |threads: usize| {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                pool.install(|| {
                    let (mut out_a, mut out_b) = (vec![0.0; 2049], vec![0.0; 515]);
                    matvec_packed_q8_stacked_into(&preq, [(&a, &mut out_a), (&b, &mut out_b)]);
                    let argmax = matvec_argmax_packed_q8(&a, &preq);
                    (bits(&out_a), bits(&out_b), argmax.0, argmax.1.to_bits())
                })
            };
            let serial = run(1);
            for threads in [2, 3, 6] {
                assert_eq!(run(threads), serial, "{format:?} with {threads} threads");
            }
        }
    }

    /// Builds for CPUs without SDOT must produce the same bits as SDOT ones.
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn sdot_and_fallback_kernels_are_bit_identical() {
        use crate::model::{dot_q4k_q8_0_neon_impl, dot_q8_0_q8_0_neon_impl, has_sdot};
        if !has_sdot() {
            return;
        }
        let mut rng = Lcg(5);
        let x: Vec<f32> = (0..512).map(|_| rng.f32()).collect();
        let preq = quantize_input_q8_0(&x);
        let (xs, xq) = (&preq.scales[..], &preq.quants[..]);
        for format in FORMATS {
            let w = random_weight(format, 8, &mut rng);
            let n = w.blocks_per_row;
            for row in w.data.chunks_exact(w.data.len() / 8) {
                // SAFETY: SDOT was detected and every slice covers `n` blocks.
                let (fast, slow) = unsafe {
                    match format {
                        WeightFormat::Q8_0 => (
                            dot_q8_0_q8_0_neon_impl::<true>(row, xs, xq, n),
                            dot_q8_0_q8_0_neon_impl::<false>(row, xs, xq, n),
                        ),
                        WeightFormat::Q4_0 => (
                            dot_q4_0_q8_0_neon_impl::<true>(row, xs, xq, n),
                            dot_q4_0_q8_0_neon_impl::<false>(row, xs, xq, n),
                        ),
                        WeightFormat::Q4_1 => (
                            dot_q4_1_q8_0_neon_impl::<true>(row, xs, xq, n),
                            dot_q4_1_q8_0_neon_impl::<false>(row, xs, xq, n),
                        ),
                        WeightFormat::Q4K => (
                            dot_q4k_q8_0_neon_impl::<true>(row, xs, xq, n),
                            dot_q4k_q8_0_neon_impl::<false>(row, xs, xq, n),
                        ),
                        _ => (
                            dot_q6k_q8_0_neon_impl::<true>(row, xs, xq, n),
                            dot_q6k_q8_0_neon_impl::<false>(row, xs, xq, n),
                        ),
                    }
                };
                assert!(fast.is_finite());
                assert_eq!(fast.to_bits(), slow.to_bits(), "{format:?}");
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn attention_is_bit_identical_at_every_thread_count() {
        let (heads, kv_heads, dim, seq) = (7, 7, 36, 400);
        let mut rng = Lcg(3);
        let mut random = |n: usize| (0..n).map(|_| rng.f32()).collect::<Vec<f32>>();
        let q = random(heads * dim);
        let (k, v) = (random(seq * kv_heads * dim), random(seq * kv_heads * dim));
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| {
                    bits(&crate::model::cpu_grouped_query_attention(
                        &q, &k, &v, heads, kv_heads, dim, seq, 0.0,
                    ))
                })
        };
        let serial = run(1);
        for threads in [2, 4] {
            assert_eq!(run(threads), serial, "{threads} threads");
        }
    }
}
