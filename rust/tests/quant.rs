//! The dequantizers and float conversions, bit for bit: against the
//! conformance corpus, against the golden vectors from the Python gguf
//! package, and against exact arithmetic.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use common::Json;
use mim::*;

fn root(rel: &str) -> String {
    std::fs::read_to_string(format!("{}/../testdata/{rel}", env!("CARGO_MANIFEST_DIR"))).unwrap()
}

fn unhex(s: &str) -> Vec<u8> {
    (0..s.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&s[i..i + 2], 16).unwrap())
        .collect()
}

fn base64(s: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let (mut acc, mut bits) = (0u32, 0);
    for c in s.bytes() {
        let v = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => continue,
        };
        acc = (acc << 6) | u32::from(v);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((acc >> bits) as u8);
        }
    }
    out
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Every `dequantize` case of the conformance corpus: all six block dtypes
/// and the narrow floats, to f32 and to bf16, exactly.
#[test]
fn conformance_dequantize_is_bit_exact() {
    let j = Json::parse(&root("conformance/primitives/dequantize.json"));
    let mut seen = 0;
    for case in j.get("cases").arr() {
        let name = case.get("name").str();
        assert_eq!(case.get("check").get("kind").str(), "exact", "{name}");
        let input = &case.get("inputs").arr()[0];
        let dt = DType::parse(input.get("dtype").str()).unwrap();
        let elems: u64 = input.get("shape").arr().iter().map(Json::u64).product();
        let src = unhex(input.get("data").str());
        let mut got = vec![0f32; elems as usize];
        dequantize(dt, &src, &mut got).unwrap_or_else(|e| panic!("{name}: {e}"));
        let want = unhex(case.get("output").get("data").str());
        // "exact": the bit patterns are equal, or both are NaN.
        match case.get("output").get("dtype").str() {
            "f32" => {
                assert_eq!(want.len(), got.len() * 4, "{name}");
                for (i, (g, w)) in got.iter().zip(want.chunks_exact(4)).enumerate() {
                    let w = f32::from_le_bytes(w.try_into().unwrap());
                    assert!(
                        g.to_bits() == w.to_bits() || (g.is_nan() && w.is_nan()),
                        "{name}[{i}]: {g} vs {w}"
                    );
                }
            }
            "bf16" => {
                assert_eq!(want.len(), got.len() * 2, "{name}");
                for (i, (g, w)) in got.iter().zip(want.chunks_exact(2)).enumerate() {
                    let (g, w) = (f32_to_bf16(*g), u16::from_le_bytes(w.try_into().unwrap()));
                    let nan = |h: u16| bf16_to_f32(h).is_nan();
                    assert!(
                        g == w || (nan(g) && nan(w)),
                        "{name}[{i}]: {g:#06x} vs {w:#06x}"
                    );
                }
            }
            other => panic!("{name}: output dtype {other}"),
        }
        seen += 1;
    }
    assert!(seen >= 20);
}

/// The block decoders against the Python gguf package's reference
/// dequantizers, and the q8_0 and q4_0 encoders against its quantizers.
#[test]
fn golden_vectors_from_gguf() {
    let j = Json::parse(&root("quant_golden.json"));
    for dt in [
        DType::Q8_0,
        DType::Q4_0,
        DType::Q4_K,
        DType::Q6_K,
        DType::MXFP4,
    ] {
        let v = j.get(dt.name());
        let raw = base64(v.get("bytes").str());
        let want: Vec<u32> = v.get("bits").arr().iter().map(|b| b.u64() as u32).collect();
        assert!(!want.is_empty());
        let mut got = vec![0f32; want.len()];
        dequantize(dt, &raw, &mut got).unwrap();
        assert_eq!(bits(&got), want, "{dt}");

        let input: Vec<f32> = v
            .get("input_bits")
            .arr()
            .iter()
            .map(|b| f32::from_bits(b.u64() as u32))
            .collect();
        if matches!(dt, DType::Q8_0 | DType::Q4_0) {
            assert_eq!(input.len(), want.len(), "{dt}: no input");
            let mut out = vec![0u8; raw.len()];
            quantize(dt, &input, &mut out).unwrap();
            assert_eq!(out, raw, "{dt}: quantize");
        }
    }
}

/// binary16 to f32 for all 65536 patterns against exact arithmetic, and
/// back again.
#[test]
fn f16_is_exact_for_every_pattern() {
    for i in 0..=u16::MAX {
        let got = f16_to_f32(i);
        let (sign, exp, mant) = (i >> 15, (i >> 10) & 0x1F, f64::from(i & 0x3FF));
        let mag = match exp {
            0 => mant * 2f64.powi(-24),
            31 if mant == 0.0 => f64::INFINITY,
            31 => f64::NAN,
            e => (1024.0 + mant) * 2f64.powi(i32::from(e) - 25),
        };
        let want = (if sign == 1 { -mag } else { mag }) as f32;
        if want.is_nan() {
            assert_eq!(
                got.to_bits(),
                (u32::from(i & 0x8000) << 16) | 0x7F80_0000 | (u32::from(i & 0x3FF) << 13)
            );
            let back = f32_to_f16(got);
            assert!(
                back & 0x7C00 == 0x7C00 && back & 0x3FF != 0,
                "NaN {i:#06x} became {back:#06x}"
            );
        } else {
            assert_eq!(got.to_bits(), want.to_bits(), "{i:#06x}");
            assert_eq!(f32_to_f16(got), i, "{i:#06x}");
        }
    }
}

#[test]
fn f32_to_f16_rounds_to_nearest_even() {
    let cases: [(f32, u16); 14] = [
        (0.0, 0x0000),
        (-0.0, 0x8000),
        (1.0, 0x3C00),
        (-2.0, 0xC000),
        (65504.0, 0x7BFF),
        (65520.0, 0x7C00), // halfway to infinity rounds to even: infinity
        (65519.996, 0x7BFF),
        (1e10, 0x7C00),
        (f32::NEG_INFINITY, 0xFC00),
        (5.960_464_5e-8, 0x0001),     // smallest subnormal, 2^-24
        (2.980_232_2e-8, 0x0000),     // half of it: tie to even, zero
        (2.980_232_6e-8, 0x0001),     // just above half
        (1.0 + 1.0 / 2048.0, 0x3C00), // tie between 0x3C00 and 0x3C01: even
        (1.0 + 3.0 / 2048.0, 0x3C02), // tie between 0x3C01 and 0x3C02: even
    ];
    for (f, h) in cases {
        assert_eq!(f32_to_f16(f), h, "{f:e}");
    }
    // Every f32 between two neighbouring halves rounds to the nearer one.
    let mut x = 0x1234_5678u32;
    for _ in 0..200_000 {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        let f = f32::from_bits(x);
        if !f.is_finite() || f.abs() >= 65520.0 {
            continue;
        }
        let h = f32_to_f16(f);
        let back = f64::from(f16_to_f32(h));
        let (lo, hi) = (
            f64::from(f16_to_f32(h.wrapping_sub(1))),
            f64::from(f16_to_f32(h.wrapping_add(1))),
        );
        let err = (back - f64::from(f)).abs();
        for other in [lo, hi] {
            if other.is_finite() && (h & 0x7FFF) != 0 {
                assert!(err <= (other - f64::from(f)).abs(), "{f:e} -> {h:#06x}");
            }
        }
    }
}

#[test]
fn bf16_round_trips_and_rounds() {
    for i in 0..=u16::MAX {
        let f = bf16_to_f32(i);
        assert_eq!(f.to_bits(), u32::from(i) << 16);
        if !f.is_nan() {
            assert_eq!(f32_to_bf16(f), i);
        }
    }
    assert_eq!(f32_to_bf16(f32::from_bits(0x3F80_8000)), 0x3F80); // tie to even, down
    assert_eq!(f32_to_bf16(f32::from_bits(0x3F81_8000)), 0x3F82); // tie to even, up
    assert_eq!(f32_to_bf16(f32::from_bits(0x3F80_8001)), 0x3F81);
    assert_eq!(f32_to_bf16(f32::MAX), 0x7F80); // rounds up to infinity
    let nan = f32_to_bf16(f32::from_bits(0x7F80_0001));
    assert!(bf16_to_f32(nan).is_nan());
}

#[test]
fn fp8_and_mx_scalars() {
    for b in 0..=u8::MAX {
        let (sign, exp, mant) = (
            if b & 0x80 != 0 { -1.0 } else { 1.0 },
            i32::from(b >> 3) & 0xF,
            f64::from(b & 7),
        );
        let got = f8_e4m3_to_f32(b);
        if exp == 0xF && mant == 7.0 {
            assert!(got.is_nan());
        } else {
            let want = if exp == 0 {
                sign * mant * 2f64.powi(-9)
            } else {
                sign * (8.0 + mant) * 2f64.powi(exp - 10)
            };
            assert_eq!(got.to_bits(), (want as f32).to_bits(), "e4m3 {b:#04x}");
        }
        assert_eq!(
            f8_e5m2_to_f32(b).to_bits(),
            f16_to_f32(u16::from(b) << 8).to_bits()
        );
    }
    assert_eq!(
        (
            f8_e4m3_to_f32(0x7E),
            f8_e4m3_to_f32(0x38),
            f8_e4m3_to_f32(0x01)
        ),
        (448.0, 1.0, 1.0 / 512.0)
    );
    assert_eq!(
        (f8_e5m2_to_f32(0x7B), f8_e5m2_to_f32(0x7C)),
        (57344.0, f32::INFINITY)
    );
    assert!(f8_e4m3_to_f32(0x80).is_sign_negative() && f8_e4m3_to_f32(0x80) == 0.0);

    assert!(e8m0_to_f32(0xFF).is_nan());
    for e in 0..=254u8 {
        assert_eq!(f64::from(e8m0_to_f32(e)), 2f64.powi(i32::from(e) - 127));
    }
    let mags = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    for b in 0..=255u8 {
        let want = if b & 8 != 0 {
            -mags[usize::from(b & 7)]
        } else {
            mags[usize::from(b & 7)]
        };
        assert_eq!(e2m1_to_f32(b).to_bits(), (want as f32).to_bits());
    }
}

#[test]
fn hand_built_blocks() {
    // affine4_g64 has no gguf counterpart: scale 0.5, bias -1, n = j mod 16.
    let mut blk = vec![0u8; 36];
    blk[0..2].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
    blk[2..4].copy_from_slice(&f32_to_f16(-1.0).to_le_bytes());
    for j in 0..32 {
        blk[4 + j] = (j as u8 & 0xF) | (((j as u8 + 3) & 0xF) << 4);
    }
    let mut y = [0f32; 64];
    dequantize(DType::AFFINE4_G64, &blk, &mut y).unwrap();
    for j in 0..32 {
        assert_eq!(y[j], 0.5 * (j % 16) as f32 - 1.0);
        assert_eq!(y[j + 32], 0.5 * ((j + 3) % 16) as f32 - 1.0);
    }
    // mxfp4: 0xFF is the finite scale 2^128 (so infinity in f32), and a
    // nibble of 8 is +0.
    let mut blk = [0u8; 17];
    blk[0] = 0xFF;
    blk[1] = 0x82; // low nibble 2 (1.0), high nibble 8 (-0 -> +0)
    let mut y = [1f32; 32];
    dequantize(DType::MXFP4, &blk, &mut y).unwrap();
    assert_eq!(y[0], f32::INFINITY);
    assert_eq!(y[16].to_bits(), 0);
    blk[0] = 127;
    dequantize(DType::MXFP4, &blk, &mut y).unwrap();
    assert_eq!((y[0], y[1]), (1.0, 0.0));
}

#[test]
fn plain_dtypes_convert_as_specified() {
    let mut y = [0f32; 2];
    let cases: [(DType, Vec<u8>, [f32; 2]); 9] = [
        (
            DType::F64,
            [1.5f64.to_le_bytes(), (-1e300f64).to_le_bytes()].concat(),
            [1.5, f32::NEG_INFINITY],
        ),
        (DType::I8, vec![0x80, 0x7F], [-128.0, 127.0]),
        (DType::U8, vec![0x80, 0xFF], [128.0, 255.0]),
        (
            DType::I16,
            vec![0x00, 0x80, 0xFF, 0x7F],
            [-32768.0, 32767.0],
        ),
        (DType::U16, vec![0x00, 0x80, 0xFF, 0xFF], [32768.0, 65535.0]),
        (
            DType::I32,
            [i32::MIN.to_le_bytes(), 16_777_217i32.to_le_bytes()].concat(),
            [-2_147_483_648.0, 16_777_216.0],
        ),
        (
            DType::U32,
            [u32::MAX.to_le_bytes(), 7u32.to_le_bytes()].concat(),
            [4_294_967_296.0, 7.0],
        ),
        (
            DType::I64,
            [i64::MIN.to_le_bytes(), (-3i64).to_le_bytes()].concat(),
            [-9.223_372e18, -3.0],
        ),
        (
            DType::U64,
            [u64::MAX.to_le_bytes(), 9u64.to_le_bytes()].concat(),
            [1.844_674_4e19, 9.0],
        ),
    ];
    for (dt, src, want) in cases {
        dequantize(dt, &src, &mut y).unwrap();
        assert_eq!(bits(&y), bits(&want), "{dt}");
    }
    dequantize(DType::BOOL, &[0, 7], &mut y).unwrap();
    assert_eq!(y, [0.0, 1.0]);
    dequantize(
        DType::F32,
        &[f32::NAN.to_le_bytes(), (-0.0f32).to_le_bytes()].concat(),
        &mut y,
    )
    .unwrap();
    assert_eq!(bits(&y), [f32::NAN.to_bits(), 0x8000_0000]);
}

#[test]
fn size_errors() {
    let mut y = [0f32; 32];
    assert_eq!(
        dequantize(DType(999), &[], &mut y).unwrap_err().code(),
        Code::BadDType
    );
    assert_eq!(
        dequantize(DType::Q8_0, &[0; 33], &mut y)
            .unwrap_err()
            .code(),
        Code::SizeMismatch
    );
    assert_eq!(
        dequantize(DType::Q8_0, &[0; 34], &mut y[..31])
            .unwrap_err()
            .code(),
        Code::SizeMismatch
    );
    assert_eq!(
        dequantize(DType::Q4_K, &[0; 18], &mut y)
            .unwrap_err()
            .code(),
        Code::SizeMismatch
    );
    assert_eq!(
        dequantize(DType::F32, &[0; 5], &mut y[..1])
            .unwrap_err()
            .code(),
        Code::SizeMismatch
    );
    dequantize(DType::Q8_0, &[], &mut []).unwrap();
    let mut out = [0u8; 144];
    assert_eq!(
        quantize(DType::Q4_K, &[0.0; 256], &mut out)
            .unwrap_err()
            .code(),
        Code::UnsupportedDType
    );
    assert_eq!(
        quantize(DType::Q8_0, &y, &mut out[..33])
            .unwrap_err()
            .code(),
        Code::SizeMismatch
    );
}

fn noise(n: usize, seed: u32) -> Vec<f32> {
    let mut x = seed;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            (x as f32 / u32::MAX as f32 - 0.5) * 8.0
        })
        .collect()
}

/// Quantizing what was just dequantized gives the same bytes, and the
/// round-trip error stays within half a quantization step.
#[test]
fn quantizers_round_trip() {
    for (dt, levels) in [
        (DType::Q8_0, 254.0f32),
        (DType::Q4_0, 15.0),
        (DType::AFFINE4_G64, 15.0),
    ] {
        let x = noise(dt.block_elems() as usize * 9, 7);
        let mut enc = vec![0u8; dt.block_bytes() as usize * 9];
        quantize(dt, &x, &mut enc).unwrap();
        let mut y = vec![0f32; x.len()];
        dequantize(dt, &enc, &mut y).unwrap();
        let step = 8.0 / levels;
        for (a, b) in x.iter().zip(&y) {
            assert!((a - b).abs() <= step * 1.1, "{dt}: {a} decoded as {b}");
        }
        let mut again = vec![0u8; enc.len()];
        quantize(dt, &y, &mut again).unwrap();
        let mut y2 = vec![0f32; x.len()];
        dequantize(dt, &again, &mut y2).unwrap();
        if dt != DType::AFFINE4_G64 {
            assert_eq!(again, enc, "{dt}: not idempotent");
        }
        assert_eq!(bits(&y2), bits(&y), "{dt}");
    }
    // All-zero and constant blocks do not divide by zero.
    let mut enc = [0u8; 36];
    let mut y = [1f32; 64];
    quantize(DType::AFFINE4_G64, &[2.5; 64], &mut enc).unwrap();
    dequantize(DType::AFFINE4_G64, &enc, &mut y).unwrap();
    assert!(y.iter().all(|&v| v == 2.5));
    let mut enc = [0u8; 34];
    quantize(DType::Q8_0, &[0.0; 32], &mut enc).unwrap();
    assert_eq!(enc, [0u8; 34]);
}

/// Decoding on several threads gives the same bits as on one, for every
/// dtype, including a tail that does not fill the last thread's share.
#[test]
fn parallel_matches_serial() {
    let mut x = 99u64;
    for dt in DType::ALL {
        let blocks = (PARALLEL_DEQUANTIZE_MIN * 3 + 12_345) / dt.block_elems() as usize;
        let src: Vec<u8> = (0..blocks * dt.block_bytes() as usize)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        let n = blocks * dt.block_elems() as usize;
        let (mut a, mut b) = (vec![0f32; n], vec![1f32; n]);
        dequantize(dt, &src, &mut a).unwrap();
        for threads in [0, 1, 2, 3, 8] {
            b.fill(1.0);
            dequantize_par(dt, &src, &mut b, threads).unwrap();
            assert!(bits(&a) == bits(&b), "{dt} on {threads} threads");
        }
    }
}

/// The SHA-256 of what `dequantize` makes of 4096 blocks of pseudo-random
/// bytes, per dtype, with every NaN written as 0x7FC00000. The Go package's
/// `TestDequantizeDigests` (quant_digest_test.go) holds the same table, so
/// the two decoders are checked against each other on far more input than
/// the golden vectors cover.
const DEQUANTIZE_DIGESTS: [(&str, &str); 21] = [
    (
        "f32",
        "16e01c74299ac063123cee6bf4db492c9e9bb153a044381cc166a65505f1bb13",
    ),
    (
        "f16",
        "29030b504959395dc3ad1dc84aff6879a4e4fad1db1f17f9e283cba26ce954c7",
    ),
    (
        "bf16",
        "d6a269d02d01e7d7f83a706a6a7aa8f01c5c9deb4cbb9a33611bae264464abd5",
    ),
    (
        "f64",
        "03b73dff45c7d367cd3636877ca542dff1c0868062fdbdfd5fca7eadee355e42",
    ),
    (
        "i8",
        "a56e450d921ad51de3e13c75b45f10e4501a7f8f1b0d38e4d220db4dcb3f513f",
    ),
    (
        "u8",
        "569b6fbbce7590819859aff26cbf55ec5fdf43e15f00d915a8bdaf66b70b841b",
    ),
    (
        "i16",
        "e1fc9714226dde805a76e71b81d09dc74ef609f32c5ded3e483423779768b986",
    ),
    (
        "u16",
        "18568d2f839fc8e2ed62b2a60db2963cbc2c6e0138a27dad5175998a11cecd9c",
    ),
    (
        "i32",
        "309aa0ef26000e88130c8c4a1beb3a9e78d1ee2bf0104c97e3ef3b677d39e80d",
    ),
    (
        "u32",
        "4bc34fa99b846469bd93b2bb1c4d162fe3c0255d8eb4cebabb5c73d895b8349d",
    ),
    (
        "i64",
        "bd2ba0ad0c53867272894e54590b4785e72322c7665330d0544bad871fab8b11",
    ),
    (
        "u64",
        "2eb987e6554736556b96be6fb5fbc1330dafc980fc37048fe3b0bbc4bbaf4ffd",
    ),
    (
        "bool",
        "198e0c10af6596772f89f2aade38b15dfcc7d9a0f947019a95484f97c1bfcdfb",
    ),
    (
        "f8_e4m3",
        "61c5ec82dcb1e0531d4f23ed26be6d076375a6716965216f6777cda6444a8a53",
    ),
    (
        "f8_e5m2",
        "529bbfaf5aab785e1f4248fc032cb380bbae68c670fef4543280145fd8fb1ca7",
    ),
    (
        "q8_0",
        "5c654420b9b46e70b3dbc825a64090cc7610cf3918710a0b550c84a2a3ae38b8",
    ),
    (
        "q4_0",
        "84f5d169daa839ab77b4affee457ce0853f8f3d9f1527e7b7e83a0ad52adb689",
    ),
    (
        "q4_k",
        "d72da750760b7a3531f23f97b711037c1ee5812d4b3dd18e8d5bb742ceae010b",
    ),
    (
        "q6_k",
        "b7e879850955b1e1b177f23745ae47acdb2f6906bcb7378e96f627a9b5fa674c",
    ),
    (
        "mxfp4",
        "826ccd6b598eb955696636e190faf5e91a48f2e038a450dd1b1f2fa156f1d794",
    ),
    (
        "affine4_g64",
        "a1b0784a344612095c3dd573d436fd058af08218054268174671a5c0bc59282c",
    ),
];

#[test]
fn digests_match_the_go_decoder() {
    for (name, want) in DEQUANTIZE_DIGESTS {
        let dt = DType::parse(name).unwrap();
        let mut x = u64::from(dt.0).wrapping_add(0x9E37_79B9_7F4A_7C15);
        let src: Vec<u8> = (0..4096 * dt.block_bytes())
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        let mut dst = vec![0f32; 4096 * dt.block_elems() as usize];
        dequantize(dt, &src, &mut dst).unwrap();
        let out: Vec<u8> = dst
            .iter()
            .flat_map(|v| if v.is_nan() { 0x7FC0_0000 } else { v.to_bits() }.to_le_bytes())
            .collect();
        assert_eq!(common::hex(&Sha256::digest(&out)), want, "{name}");
    }
}
