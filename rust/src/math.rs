//! exp2, log2, sin and pow in f64.
//!
//! The standard library's versions call the platform's C library, so their
//! last bits differ between systems. These are plain arithmetic and give the
//! same bits everywhere. They follow the portable Go versions in package
//! `math`, which derive from FreeBSD's msun and from Cephes:
//!
//! > Copyright (C) 1993, 2004 by Sun Microsystems, Inc. All rights reserved.
//! > Developed at SunPro, a Sun Microsystems, Inc. business. Permission to
//! > use, copy, modify, and distribute this software is freely granted,
//! > provided that this notice is preserved.
//! >
//! > Cephes Math Library Release 2.8: June, 2000. Copyright 1984, 1987,
//! > 1989, 1992, 2000 by Stephen L. Moshier. What you see here may be used
//! > freely but it comes with no support or guarantee.
//! >
//! > Copyright (c) 2009 The Go Authors. All rights reserved. Used under the
//! > BSD 3-clause license, <https://go.dev/LICENSE>.
#![allow(clippy::excessive_precision)] // constants as published

use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_4, LN_2};

const LN2_HI: f64 = 6.93147180369123816490e-01;
const LN2_LO: f64 = 1.90821492927058770002e-10;
const EXP_MASK: u64 = 0x7FF;

/// Splits a finite non-zero x into a fraction in [0.5, 1) and a power of 2.
fn frexp(x: f64) -> (f64, i32) {
    if x == 0.0 || !x.is_finite() {
        return (x, 0);
    }
    let (x, shift) = normalize(x);
    let b = x.to_bits();
    let e = ((b >> 52) & EXP_MASK) as i32 - 1022 + shift;
    (f64::from_bits(b & !(EXP_MASK << 52) | 1022 << 52), e)
}

/// Scales a subnormal up to a normal number.
fn normalize(x: f64) -> (f64, i32) {
    if x.abs() < f64::MIN_POSITIVE {
        (x * (1u64 << 52) as f64, -52)
    } else {
        (x, 0)
    }
}

/// x * 2^e, rounded once.
fn ldexp(x: f64, e: i32) -> f64 {
    if x == 0.0 || !x.is_finite() {
        return x;
    }
    let (x, shift) = normalize(x);
    let b = x.to_bits();
    let mut e = e
        .saturating_add(shift)
        .saturating_add(((b >> 52) & EXP_MASK) as i32 - 1023);
    if e < -1075 {
        return 0f64.copysign(x);
    }
    if e > 1023 {
        return f64::INFINITY.copysign(x);
    }
    let mut m = 1.0;
    if e < -1022 {
        e += 53;
        m = 1.0 / (1u64 << 53) as f64;
    }
    m * f64::from_bits(b & !(EXP_MASK << 52) | ((e + 1023) as u64) << 52)
}

/// e^r * 2^k where r = hi - lo and |r| <= ln(2)/2.
fn expmulti(hi: f64, lo: f64, k: i32) -> f64 {
    const P1: f64 = 1.66666666666666657415e-01;
    const P2: f64 = -2.77777777770155933842e-03;
    const P3: f64 = 6.61375632143793436117e-05;
    const P4: f64 = -1.65339022054652515390e-06;
    const P5: f64 = 4.13813679705723846039e-08;
    let r = hi - lo;
    let t = r * r;
    let c = r - t * (P1 + t * (P2 + t * (P3 + t * (P4 + t * P5))));
    let y = 1.0 - ((lo - (r * c) / (2.0 - c)) - hi);
    ldexp(y, k)
}

/// e^x.
pub(crate) fn exp(x: f64) -> f64 {
    const OVERFLOW: f64 = 7.09782712893383973096e+02;
    const UNDERFLOW: f64 = -7.45133219101941108420e+02;
    const NEAR_ZERO: f64 = 1.0 / (1u64 << 28) as f64;
    if x.is_nan() {
        return x;
    }
    if x > OVERFLOW {
        return f64::INFINITY;
    }
    if x < UNDERFLOW {
        return 0.0;
    }
    if x.abs() < NEAR_ZERO {
        return 1.0 + x;
    }
    let k = (std::f64::consts::LOG2_E * x + 0.5f64.copysign(x)) as i32;
    let kf = f64::from(k);
    expmulti(x - kf * LN2_HI, kf * LN2_LO, k)
}

/// 2^x.
pub(crate) fn exp2(x: f64) -> f64 {
    const OVERFLOW: f64 = 1.0239999999999999e+03;
    const UNDERFLOW: f64 = -1.0740e+03;
    if x.is_nan() {
        return x;
    }
    if x > OVERFLOW {
        return f64::INFINITY;
    }
    if x < UNDERFLOW {
        return 0.0;
    }
    let k = (x + 0.5f64.copysign(x)) as i32;
    let t = x - f64::from(k);
    expmulti(t * LN2_HI, -t * LN2_LO, k)
}

/// The natural logarithm of x.
pub(crate) fn log(x: f64) -> f64 {
    const L1: f64 = 6.666666666666735130e-01;
    const L2: f64 = 3.999999999940941908e-01;
    const L3: f64 = 2.857142874366239149e-01;
    const L4: f64 = 2.222219843214978396e-01;
    const L5: f64 = 1.818357216161805012e-01;
    const L6: f64 = 1.531383769920937332e-01;
    const L7: f64 = 1.479819860511658591e-01;
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x < 0.0 {
        return f64::NAN;
    }
    if x == 0.0 {
        return f64::NEG_INFINITY;
    }
    let (mut f1, mut ki) = frexp(x);
    if f1 < FRAC_1_SQRT_2 {
        f1 *= 2.0;
        ki -= 1;
    }
    let f = f1 - 1.0;
    let k = f64::from(ki);
    let s = f / (2.0 + f);
    let s2 = s * s;
    let s4 = s2 * s2;
    let t1 = s2 * (L1 + s4 * (L3 + s4 * (L5 + s4 * L7)));
    let t2 = s4 * (L2 + s4 * (L4 + s4 * L6));
    let r = t1 + t2;
    let hfsq = 0.5 * f * f;
    k * LN2_HI - ((hfsq - (s * (hfsq + r) + k * LN2_LO)) - f)
}

/// The base-2 logarithm of x; exact for powers of two.
pub(crate) fn log2(x: f64) -> f64 {
    let (frac, e) = frexp(x);
    if frac == 0.5 {
        return f64::from(e - 1);
    }
    log(frac) * (1.0 / LN_2) + f64::from(e)
}

/// The sine of x radians.
pub(crate) fn sin(x: f64) -> f64 {
    // Pi/4 in three parts.
    const PI4A: f64 = 7.85398125648498535156e-1;
    const PI4B: f64 = 3.77489470793079817668e-8;
    const PI4C: f64 = 2.69515142907905952645e-15;
    /// From here on the three parts are not enough.
    const REDUCE: f64 = (1u64 << 29) as f64;
    if x == 0.0 || x.is_nan() {
        return x;
    }
    if x.is_infinite() {
        return f64::NAN;
    }
    let mut negative = x < 0.0;
    let x = x.abs();
    let (mut j, z) = if x >= REDUCE {
        trig_reduce(x)
    } else {
        // The octant, made even so that zeros map to the origin.
        let mut j = (x * (4.0 / std::f64::consts::PI)) as u64;
        j += j & 1;
        let y = j as f64;
        (j & 7, ((x - y * PI4A) - y * PI4B) - y * PI4C)
    };
    if j > 3 {
        negative = !negative;
        j -= 4;
    }
    let zz = z * z;
    let y = if j == 1 || j == 2 {
        const C: [f64; 6] = [
            -1.13585365213876817300e-11,
            2.08757008419747316778e-9,
            -2.75573141792967388112e-7,
            2.48015872888517045348e-5,
            -1.38888888888730564116e-3,
            4.16666666666665929218e-2,
        ];
        1.0 - 0.5 * zz + zz * zz * poly(zz, C)
    } else {
        const S: [f64; 6] = [
            1.58962301576546568060e-10,
            -2.50507477628578072866e-8,
            2.75573136213857245213e-6,
            -1.98412698295895385996e-4,
            8.33333333332211858878e-3,
            -1.66666666666666307295e-1,
        ];
        z + z * zz * poly(zz, S)
    };
    if negative {
        -y
    } else {
        y
    }
}

fn poly(x: f64, [a, b, c, d, e, f]: [f64; 6]) -> f64 {
    ((((a * x + b) * x + c) * x + d) * x + e) * x + f
}

/// Payne-Hanek reduction of a large x by pi/4: the octant, made even, and
/// the remainder.
fn trig_reduce(x: f64) -> (u64, f64) {
    let b = x.to_bits();
    let e = ((b >> 52) & EXP_MASK) as i32 - 1023 - 52;
    let ix = b & !(EXP_MASK << 52) | 1 << 52;
    // The three 64-bit digits of 4/pi that matter for this exponent.
    let at = (e + 61) as u32; // x >= 2^29, so e + 61 > 0
    let (digit, shift) = ((at / 64) as usize, at % 64);
    let d = |i: usize| u128::from(M_PI4.get(digit + i).copied().unwrap_or(0));
    let z = |i: usize| ((d(i) << 64 | d(i + 1)) << shift >> 64) as u64;
    let mul = |z: u64| u128::from(z) * u128::from(ix);
    let mid = (mul(z(1)) as u64).overflowing_add((mul(z(2)) >> 64) as u64);
    let lo = mid.0;
    let hi = z(0)
        .wrapping_mul(ix)
        .wrapping_add((mul(z(1)) >> 64) as u64)
        .wrapping_add(u64::from(mid.1));
    let j = hi >> 61; // the top 3 bits
    let hi = hi << 3 | lo >> 61;
    let lz = hi.leading_zeros();
    let exponent = u64::from(1023 - (lz + 1));
    // Drop the leading one and shift the fraction into place.
    let frac = ((u128::from(hi) << 64 | u128::from(lo)) << lz << 1 >> 64) as u64 >> 12;
    let z = f64::from_bits(frac | exponent << 52);
    if j & 1 == 1 {
        ((j + 1) & 7, (z - 1.0) * FRAC_PI_4)
    } else {
        (j, z * FRAC_PI_4)
    }
}

fn is_odd_int(x: f64) -> bool {
    x.abs() < (1u64 << 53) as f64 && x.trunc() == x && x as i64 & 1 == 1
}

/// x^y by IEEE 754-2019 section 9.2.1, except that a NaN operand always
/// gives NaN (spec/primitives.md section 5.13).
pub(crate) fn pow(x: f64, y: f64) -> f64 {
    if x.is_nan() || y.is_nan() {
        return f64::NAN;
    }
    if y == 0.0 || x == 1.0 {
        return 1.0;
    }
    if y == 1.0 {
        return x;
    }
    if x == 0.0 {
        let odd = is_odd_int(y);
        return match (y < 0.0, odd) {
            (true, true) => f64::INFINITY.copysign(x),
            (true, false) => f64::INFINITY,
            (false, true) => x,
            (false, false) => 0.0,
        };
    }
    // For huge |y|: 0 or infinity by whether |x| is on the shrinking side.
    let extreme = || {
        if x == -1.0 {
            1.0
        } else if (x.abs() < 1.0) == (y > 0.0) {
            0.0
        } else {
            f64::INFINITY
        }
    };
    if y.is_infinite() {
        return extreme();
    }
    if x.is_infinite() {
        if x < 0.0 {
            return pow(-0.0, -y);
        }
        return if y < 0.0 { 0.0 } else { f64::INFINITY };
    }
    if y == 0.5 {
        return x.sqrt();
    }
    if y == -0.5 {
        return 1.0 / x.sqrt();
    }
    let mut yi = y.abs().trunc();
    let mut yf = y.abs() - yi;
    if yf != 0.0 && x < 0.0 {
        return f64::NAN;
    }
    if yi >= (1u64 << 63) as f64 {
        return extreme();
    }
    let mut a = 1.0;
    let mut ae = 0i32;
    if yf != 0.0 {
        if yf > 0.5 {
            yf -= 1.0;
            yi += 1.0;
        }
        a = exp(yf * log(x));
    }
    // Multiply by x^yi by successive squaring, powers of two kept apart.
    let (mut x1, mut xe) = frexp(x);
    let mut i = yi as i64;
    while i != 0 {
        if !(-1 << 12..=1 << 12).contains(&xe) {
            ae += xe; // already certain to overflow or underflow
            break;
        }
        if i & 1 == 1 {
            a *= x1;
            ae += xe;
        }
        x1 *= x1;
        xe <<= 1;
        if x1 < 0.5 {
            x1 += x1;
            xe -= 1;
        }
        i >>= 1;
    }
    if y < 0.0 {
        a = 1.0 / a;
        ae = -ae;
    }
    ldexp(a, ae)
}

/// The binary digits of 4/pi: the sum of M_PI4[i] * 2^(-64 i).
const M_PI4: [u64; 20] = [
    0x0000_0000_0000_0001,
    0x45f3_06dc_9c88_2a53,
    0xf84e_afa3_ea69_bb81,
    0xb6c5_2b32_7887_2083,
    0xfca2_c757_bd77_8ac3,
    0x6e48_dc74_849b_a5c0,
    0x0c92_5dd4_13a3_2439,
    0xfc3b_d639_6253_4e7d,
    0xd104_6bea_5d76_8909,
    0xd338_e04d_68be_fc82,
    0x7323_ac73_06a6_73e9,
    0x3908_bf17_7bf2_5076,
    0x3ff1_2fff_bc0b_301f,
    0xde5e_2316_b414_da3e,
    0xda6c_fd9e_4f96_136e,
    0x9e8c_7ecd_3cbf_d45a,
    0xea4f_758f_d7cb_e2f6,
    0x7a0e_73ef_14a5_25d4,
    0xd7f6_bf62_3f1a_ba10,
    0xac06_608d_f8f6_d757,
];
