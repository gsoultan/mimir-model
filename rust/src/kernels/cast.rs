//! Conversions between plain dtypes (spec/primitives.md section 5.8).
//!
//! Elements go through a small buffer of f64 or i64, both of which hold
//! every source value exactly, and are rounded once on the way out.

use super::elementwise::{with_float, with_int};
use super::walk::{to_odd, Bf16, Elem, Float, F16};
use crate::error::{bail, Result};
use crate::{f8_e4m3_to_f32, f8_e5m2_to_f32, DType};

/// Elements converted at a time.
const N: usize = 128;

pub(super) fn is_storage(dt: DType) -> bool {
    matches!(dt, DType::F8_E4M3 | DType::F8_E5M2)
}

fn is_float(dt: DType) -> bool {
    is_storage(dt) || matches!(dt, DType::F64 | DType::F32 | DType::F16 | DType::BF16)
}

/// Converts every element of `src` to dtype `to`. Both are plain dtypes and
/// `dst` has room for as many elements.
pub(super) fn cast(from: DType, src: &[u8], to: DType, dst: &mut [u8]) -> Result<()> {
    if from == to && from != DType::BOOL {
        dst.copy_from_slice(src);
        return Ok(());
    }
    let (fs, ts) = (from.block_bytes() as usize, to.block_bytes() as usize);
    let chunks = src.chunks(N * fs).zip(dst.chunks_mut(N * ts));
    if is_float(from) {
        let mut buf = [0f64; N];
        for (s, d) in chunks {
            load_f64(from, s, &mut buf)?;
            store_f64(to, &buf, d)?;
        }
    } else {
        let mut buf = [0i64; N];
        let unsigned = from == DType::U64;
        for (s, d) in chunks {
            load_i64(from, s, &mut buf)?;
            store_i64(to, &buf, unsigned, d)?;
        }
    }
    Ok(())
}

fn load<T: Elem, W>(src: &[u8], buf: &mut [W], f: impl Fn(T) -> W) {
    for (b, s) in buf.iter_mut().zip(src.chunks_exact(T::SIZE)) {
        *b = f(T::get(s));
    }
}

fn store<T: Elem, W: Copy>(buf: &[W], dst: &mut [u8], f: impl Fn(W) -> T) {
    for (d, &b) in dst.chunks_exact_mut(T::SIZE).zip(buf) {
        f(b).put(d);
    }
}

fn load_f64(dt: DType, src: &[u8], buf: &mut [f64; N]) -> Result<()> {
    match dt {
        DType::F8_E4M3 => load(src, buf, |x: u8| f64::from(f8_e4m3_to_f32(x))),
        DType::F8_E5M2 => load(src, buf, |x: u8| f64::from(f8_e5m2_to_f32(x))),
        _ => with_float!(dt, T => load(src, buf, |x: T| x.f64()),
            else bail!(InvalidOp, "cannot cast from {}", dt.name())),
    }
    Ok(())
}

fn store_f64(dt: DType, buf: &[f64; N], dst: &mut [u8]) -> Result<()> {
    match dt {
        DType::BOOL => store(buf, dst, |x| u8::from(x != 0.0)),
        DType::F8_E4M3 | DType::F8_E5M2 => store(buf, dst, |x| f32_to_f8(dt, to_odd(x))),
        _ => with_float!(dt, T => store(buf, dst, T::from_f64),
            // `as` truncates, saturates and turns NaN into 0, as the spec asks.
            else with_int!(dt, T, U => store(buf, dst, |x| x as T),
                else bail!(InvalidOp, "cannot cast to {}", dt.name()))),
    }
    Ok(())
}

fn load_i64(dt: DType, src: &[u8], buf: &mut [i64; N]) -> Result<()> {
    match dt {
        DType::BOOL => load(src, buf, |x: u8| i64::from(x != 0)),
        _ => with_int!(dt, T, U => load(src, buf, |x: T| x as i64),
            else bail!(InvalidOp, "cannot cast from {}", dt.name())),
    }
    Ok(())
}

/// Stores integers; `unsigned` says they are the bits of u64 values.
fn store_i64(dt: DType, buf: &[i64; N], unsigned: bool, dst: &mut [u8]) -> Result<()> {
    let odd = |x: i64| {
        if unsigned {
            int_to_odd(false, x as u64)
        } else {
            int_to_odd(x < 0, x.unsigned_abs())
        }
    };
    match dt {
        DType::BOOL => store(buf, dst, |x| u8::from(x != 0)),
        DType::F64 if unsigned => store(buf, dst, |x| x as u64 as f64),
        DType::F64 => store(buf, dst, |x| x as f64),
        DType::F32 if unsigned => store(buf, dst, |x| x as u64 as f32),
        DType::F32 => store(buf, dst, |x| x as f32),
        DType::F16 => store(buf, dst, |x| F16::narrow(odd(x))),
        DType::BF16 => store(buf, dst, |x| Bf16::narrow(odd(x))),
        DType::F8_E4M3 | DType::F8_E5M2 => store(buf, dst, |x| f32_to_f8(dt, odd(x))),
        _ => with_int!(dt, T, U => store(buf, dst, |x| x as T),
            else bail!(InvalidOp, "cannot cast to {}", dt.name())),
    }
    Ok(())
}

/// Rounds an integer to f32 "to odd" (see [`to_odd`]).
fn int_to_odd(negative: bool, mag: u64) -> f32 {
    let shift = 40u32.saturating_sub(mag.leading_zeros()); // to 24 bits
    let lost = mag & ((1u64 << shift) - 1) != 0;
    let m = (mag >> shift | u64::from(lost)) as f32 * (1u64 << shift) as f32;
    if negative {
        -m
    } else {
        m
    }
}

/// Rounds to a storage float: nearest, ties to even, with finite overflow
/// saturating to the largest finite value (spec/dtypes.md section 2.3).
fn f32_to_f8(dt: DType, x: f32) -> u8 {
    // Fraction bits, smallest normal exponent, largest finite pattern.
    let (frac, emin, max, nan) = if dt == DType::F8_E4M3 {
        (3, -6, 0x7E, 0x7F)
    } else {
        (2, -14, 0x7B, 0x7E)
    };
    if x.is_nan() {
        return nan;
    }
    let sign = if x.is_sign_negative() { 0x80 } else { 0 };
    let a = x.abs();
    if a.is_infinite() {
        return sign | if dt == DType::F8_E4M3 { max } else { 0x7C };
    }
    let e = ((a.to_bits() >> 23) as i32 - 127).max(emin);
    // The value in units of the last place, exact in f64 before rounding.
    let unit = f64::from_bits(((1023 + frac - e) as u64) << 52);
    let n = (f64::from(a) * unit).round_ties_even() as i32;
    // The encoding is linear within and across binades, so a carry out of
    // the fraction lands in the exponent.
    let bits = ((e - emin) << frac) + n;
    sign | bits.min(i32::from(max)) as u8
}
