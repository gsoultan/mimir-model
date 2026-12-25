//! Decoding every dtype to f32, and reference encoders for a few block
//! dtypes (spec/dtypes.md §3).
//!
//! The block layouts are ggml's, and the decoders reproduce ggml's
//! `dequantize_row_*` bit for bit, including the order of the f32
//! operations. Rust never fuses a multiply and an add into one FMA unless
//! asked to, so the arithmetic below is written as the spec gives it.

use crate::dtype::DType;
use crate::error::{bail, Result};
use crate::float::*;

fn check(dt: DType, elems: usize, bytes: usize) -> Result<()> {
    if !dt.is_valid() {
        bail!(BadDType, "unknown dtype {}", dt.0);
    }
    let (be, bb) = (dt.block_elems(), dt.block_bytes());
    let n = elems as u64;
    if n & (be - 1) != 0 {
        bail!(
            SizeMismatch,
            "{dt}: {n} elements is not a multiple of the block size {be}"
        );
    }
    let want = (n >> be.trailing_zeros()).checked_mul(bb);
    if want != Some(bytes as u64) {
        bail!(
            SizeMismatch,
            "{dt}: {n} elements need {} bytes, got {bytes}",
            want.unwrap_or(u64::MAX)
        );
    }
    Ok(())
}

/// Decodes `dst.len()` elements of dtype `dt` from `src` into `dst`, on the
/// calling thread and without allocating.
///
/// `src` must hold exactly the bytes those elements occupy, and for a block
/// dtype `dst.len()` must be a multiple of the block size; otherwise the
/// error is `size-mismatch`. An unknown dtype is `bad-dtype`. Integers and
/// f64 are converted with round-to-nearest, so 64-bit values may lose
/// precision.
pub fn dequantize(dt: DType, src: &[u8], dst: &mut [f32]) -> Result<()> {
    check(dt, dst.len(), src.len())?;
    decode(dt, src, dst);
    Ok(())
}

/// The fewest elements each thread of [`dequantize_par`] decodes: below
/// this, starting a thread costs more than it saves.
pub const PARALLEL_DEQUANTIZE_MIN: usize = 1 << 18;

/// As [`dequantize`], splitting a large tensor into runs of whole blocks
/// decoded on up to `threads` threads. Blocks decode independently, so the
/// result is the same bits. Small inputs are decoded on the calling thread.
pub fn dequantize_par(dt: DType, src: &[u8], dst: &mut [f32], threads: usize) -> Result<()> {
    check(dt, dst.len(), src.len())?;
    let workers = threads.min(dst.len() / PARALLEL_DEQUANTIZE_MIN);
    if workers <= 1 {
        decode(dt, src, dst);
        return Ok(());
    }
    let (be, bb) = (dt.block_elems() as usize, dt.block_bytes() as usize);
    let blocks = dst.len() / be;
    let per = blocks.div_ceil(workers);
    std::thread::scope(|scope| {
        let mut parts = src.chunks(per * bb).zip(dst.chunks_mut(per * be));
        let first = parts.next();
        for (s, d) in parts {
            scope.spawn(move || decode(dt, s, d));
        }
        if let Some((s, d)) = first {
            decode(dt, s, d);
        }
    });
    Ok(())
}

/// Reads fixed-size little-endian elements of `src` into `dst`.
#[inline(always)]
fn plain<const N: usize>(src: &[u8], dst: &mut [f32], f: impl Fn([u8; N]) -> f32) {
    for (y, c) in dst.iter_mut().zip(src.chunks_exact(N)) {
        if let Some(c) = c.first_chunk::<N>() {
            *y = f(*c);
        }
    }
}

/// Decodes `src` into `dst`; [`check`] has made sure they fit.
#[inline(always)]
pub(crate) fn decode(dt: DType, src: &[u8], dst: &mut [f32]) {
    match dt {
        DType::F32 => plain(src, dst, f32::from_le_bytes),
        DType::F16 => plain(src, dst, |c| f16_to_f32(u16::from_le_bytes(c))),
        DType::BF16 => plain(src, dst, |c| bf16_to_f32(u16::from_le_bytes(c))),
        DType::F64 => plain(src, dst, |c| f64::from_le_bytes(c) as f32),
        DType::I8 => plain(src, dst, |c| f32::from(i8::from_le_bytes(c))),
        DType::U8 => plain(src, dst, |c: [u8; 1]| f32::from(c[0])),
        DType::I16 => plain(src, dst, |c| f32::from(i16::from_le_bytes(c))),
        DType::U16 => plain(src, dst, |c| f32::from(u16::from_le_bytes(c))),
        DType::I32 => plain(src, dst, |c| i32::from_le_bytes(c) as f32),
        DType::U32 => plain(src, dst, |c| u32::from_le_bytes(c) as f32),
        DType::I64 => plain(src, dst, |c| i64::from_le_bytes(c) as f32),
        DType::U64 => plain(src, dst, |c| u64::from_le_bytes(c) as f32),
        DType::BOOL => plain(src, dst, |c: [u8; 1]| if c[0] != 0 { 1.0 } else { 0.0 }),
        DType::F8_E4M3 => plain(src, dst, |c: [u8; 1]| f8_e4m3_to_f32(c[0])),
        DType::F8_E5M2 => plain(src, dst, |c: [u8; 1]| f8_e5m2_to_f32(c[0])),
        DType::Q8_0 => blocks(src, dst, q8_0),
        DType::Q4_0 => blocks(src, dst, q4_0),
        DType::Q4_K => blocks(src, dst, q4_k),
        DType::Q6_K => blocks(src, dst, q6_k),
        DType::MXFP4 => blocks(src, dst, mxfp4),
        DType::AFFINE4_G64 => blocks(src, dst, affine4),
        _ => {}
    }
}

/// Runs a block decoder over whole blocks of `B` bytes and `E` elements.
#[inline(always)]
fn blocks<const B: usize, const E: usize>(
    src: &[u8],
    dst: &mut [f32],
    f: impl Fn(&[u8; B], &mut [f32; E]),
) {
    for (s, d) in src.chunks_exact(B).zip(dst.chunks_exact_mut(E)) {
        if let (Some(s), Some(d)) = (s.first_chunk::<B>(), d.first_chunk_mut::<E>()) {
            f(s, d);
        }
    }
}

#[inline(always)]
fn f16_at(b: &[u8], off: usize) -> f32 {
    f16_to_f32(crate::bytes::u16_at(b, off))
}

/// q8_0: f16 `d`; i8 `q[32]`. `y = d * q`.
#[inline]
fn q8_0(blk: &[u8; 34], y: &mut [f32; 32]) {
    let d = f16_at(blk, 0);
    for (y, &q) in y.iter_mut().zip(&blk[2..]) {
        *y = d * f32::from(q as i8);
    }
}

/// q4_0: f16 `d`; u8 `qs[16]`. Element `j` is the low nibble of `qs[j]`,
/// element `j + 16` the high nibble. `y = d * (n - 8)`.
#[inline]
fn q4_0(blk: &[u8; 18], y: &mut [f32; 32]) {
    let d = f16_at(blk, 0);
    let (lo, hi) = y.split_at_mut(16);
    for ((lo, hi), &q) in lo.iter_mut().zip(hi).zip(&blk[2..]) {
        *lo = d * (i32::from(q & 0xF) - 8) as f32;
        *hi = d * (i32::from(q >> 4) - 8) as f32;
    }
}

/// The 6-bit scale and minimum of sub-block `j` (0..8) of a q4_k block
/// (ggml's `get_scale_min_k4`).
#[inline(always)]
fn scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    let j = j & 7;
    let at = |i: usize| q.get(i).copied().unwrap_or(0);
    if j < 4 {
        (at(j) & 63, at(j + 4) & 63)
    } else {
        (
            (at(j + 4) & 0xF) | ((at(j - 4) >> 6) << 4),
            (at(j + 4) >> 4) | ((at(j) >> 6) << 4),
        )
    }
}

/// The scales and minimums of the sub-blocks of a q4_k block.
#[inline(always)]
pub(crate) fn scales_k4(q: &[u8; 12]) -> ([u8; 8], [u8; 8]) {
    let [a0, a1, a2, a3, b0, b1, b2, b3, c0, c1, c2, c3] = *q;
    let (a, b, c) = (
        u32::from_le_bytes([a0, a1, a2, a3]),
        u32::from_le_bytes([b0, b1, b2, b3]),
        u32::from_le_bytes([c0, c1, c2, c3]),
    );
    // Four at a time, each in a byte.
    let low = 0x3F3F_3F3F;
    let sc = u64::from(a & low) | u64::from((c & 0x0F0F_0F0F) | ((a >> 2) & 0x3030_3030)) << 32;
    let min =
        u64::from(b & low) | u64::from(((c >> 4) & 0x0F0F_0F0F) | ((b >> 2) & 0x3030_3030)) << 32;
    (sc.to_le_bytes(), min.to_le_bytes())
}

/// q4_k: f16 `d`; f16 `dmin`; u8 `scales[12]`; u8 `qs[128]`. Eight
/// sub-blocks of 32; in each 64-element chunk the low nibbles are one
/// sub-block and the high nibbles the next. `y = (d*sc)*n - (dmin*m)`.
#[inline]
fn q4_k(blk: &[u8; 144], y: &mut [f32; 256]) {
    let d = f16_at(blk, 0);
    let dmin = f16_at(blk, 2);
    let Some(scales) = blk[4..16].first_chunk::<12>() else {
        return;
    };
    for (c, (q, y)) in blk[16..]
        .chunks_exact(32)
        .zip(y.chunks_exact_mut(64))
        .enumerate()
    {
        let (sc1, m1) = scale_min_k4(2 * c, scales);
        let (sc2, m2) = scale_min_k4(2 * c + 1, scales);
        let (d1, min1) = (d * f32::from(sc1), dmin * f32::from(m1));
        let (d2, min2) = (d * f32::from(sc2), dmin * f32::from(m2));
        let (lo, hi) = y.split_at_mut(32);
        for ((lo, hi), &q) in lo.iter_mut().zip(hi).zip(q) {
            *lo = d1 * f32::from(q & 0xF) - min1;
            *hi = d2 * f32::from(q >> 4) - min2;
        }
    }
}

/// q6_k: u8 `ql[128]`; u8 `qh[64]`; i8 `scales[16]`; f16 `d`. 6-bit values
/// (4 low bits in `ql`, 2 high bits in `qh`) with an 8-bit scale per 16
/// elements. `y = (d*sc) * (q - 32)`, as ggml's `dequantize_row_q6_K`.
#[inline]
fn q6_k(blk: &[u8; 210], y: &mut [f32; 256]) {
    let d = f16_at(blk, 208);
    let halves = blk[..128]
        .chunks_exact(64)
        .zip(blk[128..192].chunks_exact(32))
        .zip(blk[192..208].chunks_exact(8));
    for (((ql, qh), sc), y) in halves.zip(y.chunks_exact_mut(128)) {
        let (Some(ql), Some(qh), Some(sc)) = (
            ql.first_chunk::<64>(),
            qh.first_chunk::<32>(),
            sc.first_chunk::<8>(),
        ) else {
            continue;
        };
        let Some(y) = y.first_chunk_mut::<128>() else {
            continue;
        };
        // Sixteen elements share a scale, so each half is two runs of 16.
        for is in 0..2usize {
            let s = |k: usize| d * f32::from(sc.get(is + k).copied().unwrap_or(0) as i8);
            let (s1, s2, s3, s4) = (s(0), s(2), s(4), s(6));
            for l in 16 * is..16 * is + 16 {
                let (Some(&l0), Some(&l32), Some(&h)) = (ql.get(l), ql.get(l + 32), qh.get(l))
                else {
                    continue;
                };
                let q1 = ((l0 & 0xF) | ((h & 3) << 4)) as i8 - 32;
                let q2 = ((l32 & 0xF) | (((h >> 2) & 3) << 4)) as i8 - 32;
                let q3 = ((l0 >> 4) | (((h >> 4) & 3) << 4)) as i8 - 32;
                let q4 = ((l32 >> 4) | (((h >> 6) & 3) << 4)) as i8 - 32;
                let mut put = |i: usize, v: f32| {
                    if let Some(slot) = y.get_mut(i) {
                        *slot = v;
                    }
                };
                put(l, s1 * f32::from(q1));
                put(l + 32, s2 * f32::from(q2));
                put(l + 64, s3 * f32::from(q3));
                put(l + 96, s4 * f32::from(q4));
            }
        }
    }
}

/// ggml's E2M1 table with every value doubled, used with the half scale so
/// the decoder is bit-identical to ggml's.
const KVALUES_MXFP4: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];

/// `2^(e-127) / 2` as ggml's `ggml_e8m0_to_fp32_half`, including `0xFF` as
/// a finite scale instead of NaN.
#[inline(always)]
fn e8m0_to_f32_half(e: u8) -> f32 {
    if e < 2 {
        f32::from_bits(0x0020_0000 << e)
    } else {
        f32::from_bits(u32::from(e - 1) << 23)
    }
}

/// mxfp4: u8 `e` (E8M0 shared scale); u8 `qs[16]` of E2M1 nibbles.
/// `y = 2^(e-127) * e2m1(n)`, computed as ggml does.
#[inline]
fn mxfp4(blk: &[u8; 17], y: &mut [f32; 32]) {
    let d = e8m0_to_f32_half(blk[0]);
    let k = |n: u8| {
        f32::from(
            KVALUES_MXFP4
                .get(usize::from(n & 0xF))
                .copied()
                .unwrap_or(0),
        )
    };
    let (lo, hi) = y.split_at_mut(16);
    for ((lo, hi), &q) in lo.iter_mut().zip(hi).zip(&blk[1..]) {
        *lo = d * k(q);
        *hi = d * k(q >> 4);
    }
}

/// affine4_g64: f16 `scale`; f16 `bias`; u8 `qs[32]` of unsigned nibbles.
/// `y = scale * n + bias`, the multiplication first.
#[inline]
fn affine4(blk: &[u8; 36], y: &mut [f32; 64]) {
    let scale = f16_at(blk, 0);
    let bias = f16_at(blk, 2);
    let (lo, hi) = y.split_at_mut(32);
    for ((lo, hi), &q) in lo.iter_mut().zip(hi).zip(&blk[4..]) {
        *lo = scale * f32::from(q & 0xF) + bias;
        *hi = scale * f32::from(q >> 4) + bias;
    }
}

/// Encodes `src` into `dst` as dtype `dt` with the reference (not optimal)
/// quantizers: ggml's `quantize_row_q8_0_ref` and `quantize_row_q4_0_ref`,
/// and for `affine4_g64` the MLX min/max fit. Other dtypes are
/// `unsupported-dtype`. Sizes are checked as in [`dequantize`].
pub fn quantize(dt: DType, src: &[f32], dst: &mut [u8]) -> Result<()> {
    check(dt, src.len(), dst.len())?;
    match dt {
        DType::Q8_0 => encode(src, dst, quantize_q8_0),
        DType::Q4_0 => encode(src, dst, quantize_q4_0),
        DType::AFFINE4_G64 => encode(src, dst, quantize_affine4),
        _ => bail!(UnsupportedDType, "cannot encode {dt}"),
    }
    Ok(())
}

#[inline(always)]
fn encode<const E: usize, const B: usize>(
    src: &[f32],
    dst: &mut [u8],
    f: impl Fn(&[f32; E], &mut [u8; B]),
) {
    for (s, d) in src.chunks_exact(E).zip(dst.chunks_exact_mut(B)) {
        if let (Some(s), Some(d)) = (s.first_chunk::<E>(), d.first_chunk_mut::<B>()) {
            f(s, d);
        }
    }
}

fn quantize_q8_0(x: &[f32; 32], blk: &mut [u8; 34]) {
    let amax = x
        .iter()
        .fold(0f32, |m, v| if v.abs() > m { v.abs() } else { m });
    let d = amax / 127.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    crate::bytes::put_u16(blk, 0, f32_to_f16(d));
    for (q, &v) in blk[2..].iter_mut().zip(x) {
        *q = (v * id).round() as i8 as u8;
    }
}

fn quantize_q4_0(x: &[f32; 32], blk: &mut [u8; 18]) {
    let (mut amax, mut max) = (0f32, 0f32);
    for &v in x {
        if v.abs() > amax {
            amax = v.abs();
            max = v;
        }
    }
    let d = max / -8.0;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    crate::bytes::put_u16(blk, 0, f32_to_f16(d));
    let (lo, hi) = x.split_at(16);
    for ((q, &a), &b) in blk[2..].iter_mut().zip(lo).zip(hi) {
        let n0 = ((a * id + 8.5) as i8 as u8).min(15);
        let n1 = ((b * id + 8.5) as i8 as u8).min(15);
        *q = n0 | (n1 << 4);
    }
}

fn quantize_affine4(x: &[f32; 64], blk: &mut [u8; 36]) {
    let (mut lo, mut hi) = (x[0], x[0]);
    for &v in &x[1..] {
        if v < lo {
            lo = v;
        }
        if v > hi {
            hi = v;
        }
    }
    // Round the parameters through f16 first, so the values are chosen
    // against what the decoder will use.
    let scale = f16_to_f32(f32_to_f16((hi - lo) / 15.0));
    let bias = f16_to_f32(f32_to_f16(lo));
    let inv = if scale != 0.0 { 1.0 / scale } else { 0.0 };
    crate::bytes::put_u16(blk, 0, f32_to_f16(scale));
    crate::bytes::put_u16(blk, 2, f32_to_f16(bias));
    let q = |v: f32| -> u8 {
        let q = ((v - bias) * inv).round();
        if q < 0.0 {
            0
        } else if q > 15.0 {
            15
        } else {
            q as u8
        }
    };
    let (a, b) = x.split_at(32);
    for ((out, &a), &b) in blk[4..].iter_mut().zip(a).zip(b) {
        *out = q(a) | (q(b) << 4);
    }
}
