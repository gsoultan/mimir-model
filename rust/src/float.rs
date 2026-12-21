//! Conversions between f32 and the narrow float encodings of the plain and
//! block dtypes (spec/dtypes.md §2). Every widening conversion is exact;
//! the narrowing ones round to nearest, ties to even.

/// Converts an IEEE 754 binary16 bit pattern to f32, exactly. Subnormals,
/// infinities and NaN payloads are preserved.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let mut o = u32::from(h & 0x7FFF) << 13; // exponent and mantissa, f32-aligned
    match o & 0x0F80_0000 {
        // Infinity or NaN: the top exponent maps to the top.
        0x0F80_0000 => o += (255 - 31) << 23,
        // Zero or subnormal: mant * 2^-24, by one exact f32 subtraction.
        0 => o = (f32::from_bits(o + (113 << 23)) - f32::from_bits(113 << 23)).to_bits(),
        _ => o += (127 - 15) << 23,
    }
    f32::from_bits(o | (u32::from(h & 0x8000) << 16))
}

/// Converts an f32 to binary16, rounding to nearest with ties to even.
/// Values too large become infinity, values too small zero or a subnormal,
/// and NaN stays a quiet NaN with its top payload bits.
#[inline]
pub fn f32_to_f16(f: f32) -> u16 {
    let b = f.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xFF) as i32;
    let mut mant = b & 0x007F_FFFF;
    if exp == 0xFF {
        if mant == 0 {
            return sign | 0x7C00;
        }
        return sign | 0x7E00 | (mant >> 13) as u16;
    }
    let e = exp - 127 + 15;
    if e >= 0x1F {
        return sign | 0x7C00;
    }
    if e <= 0 {
        // Zero or subnormal in binary16: value = q * 2^-24.
        if e < -11 {
            return sign;
        }
        mant |= 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = 1u32 << (shift - 1);
        let rem = mant & ((half << 1) - 1);
        let mut q = mant >> shift;
        if rem > half || (rem == half && q & 1 == 1) {
            q += 1; // may carry into exponent 1, which is correct
        }
        return sign | q as u16;
    }
    let mut q = ((e as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && q & 1 == 1) {
        q += 1; // may carry into the exponent, up to infinity, which is correct
    }
    sign | q as u16
}

/// Converts a bfloat16 bit pattern to f32, exactly.
#[inline]
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits(u32::from(h) << 16)
}

/// Converts an f32 to bfloat16, rounding to nearest with ties to even. NaN
/// stays a quiet NaN.
#[inline]
pub fn f32_to_bf16(f: f32) -> u16 {
    let b = f.to_bits();
    if b & 0x7F80_0000 == 0x7F80_0000 && b & 0x007F_FFFF != 0 {
        return (b >> 16) as u16 | 0x40;
    }
    (b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16) as u16
}

/// Converts an OCP FP8 E4M3 ("fn") bit pattern to f32: no infinities,
/// `0x7F` and `0xFF` are NaN, the largest finite value is 448.
#[inline]
pub fn f8_e4m3_to_f32(b: u8) -> f32 {
    let sign = u32::from(b & 0x80) << 24;
    let exp = u32::from(b >> 3) & 0xF;
    let mut mant = u32::from(b & 7);
    if exp == 0xF && mant == 7 {
        return f32::from_bits(sign | 0x7FC0_0000);
    }
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: value = mant * 2^-9. At most three shifts.
        let mut e = 127 - 7 + 1;
        while mant & 8 == 0 {
            mant <<= 1;
            e -= 1;
        }
        return f32::from_bits(sign | (e << 23) | ((mant & 7) << 20));
    }
    f32::from_bits(sign | ((exp + 127 - 7) << 23) | (mant << 20))
}

/// Converts an OCP FP8 E5M2 bit pattern to f32. It is binary16 cut to its
/// upper byte.
#[inline]
pub fn f8_e5m2_to_f32(b: u8) -> f32 {
    f16_to_f32(u16::from(b) << 8)
}

/// Converts an OCP MX E8M0 shared scale to f32: `2^(e-127)` for `e` in
/// 0..=254 and NaN for `0xFF`.
#[inline]
pub fn e8m0_to_f32(e: u8) -> f32 {
    match e {
        0xFF => f32::from_bits(0x7FC0_0000),
        0 => f32::from_bits(0x0040_0000), // 2^-127
        _ => f32::from_bits(u32::from(e) << 23),
    }
}

/// Converts an OCP MX E2M1 value in the low four bits of `b` to f32: bit 3
/// is the sign and the magnitudes are 0, 0.5, 1, 1.5, 2, 3, 4 and 6.
#[inline]
pub fn e2m1_to_f32(b: u8) -> f32 {
    const TABLE: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let mag = match b & 7 {
        0 => TABLE[0],
        1 => TABLE[1],
        2 => TABLE[2],
        3 => TABLE[3],
        4 => TABLE[4],
        5 => TABLE[5],
        6 => TABLE[6],
        _ => TABLE[7],
    };
    f32::from_bits(mag.to_bits() | (u32::from(b & 8) << 28))
}
