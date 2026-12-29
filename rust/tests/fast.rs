//! The fast paths stay within the tolerances of spec/stdlib.md of what the
//! composites' bodies give in f64, computed here from their definitions.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use common::graphs::{float, int, ints, named, string, Build};
use mim::graph::AttrBuf;
use mim::interp::Program;
use mim::{DType, File, Opcode, Tensor};

/// The rounding unit of f32.
const U: f64 = 1.0 / (1 << 24) as f64;
/// Every tolerance also allows the smallest normal f32.
const TINY: f64 = f32::MIN_POSITIVE as f64;

struct Rand(u64);

impl Rand {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 >> 11
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    /// Roughly normal, times `scale`.
    fn float(&mut self, scale: f32) -> f32 {
        let u = |r: &mut Self| (r.next() >> 13) as f32 / (1u64 << 40) as f32 - 0.5;
        (u(self) + u(self) + u(self)) * 2.0 * scale
    }

    fn floats(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.float(scale)).collect()
    }
}

fn f32t(shape: &[usize], v: &[f32]) -> Tensor {
    Tensor {
        dtype: DType::F32,
        shape: shape.to_vec(),
        data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}

/// A tensor in f16 or bf16.
fn halves(dt: DType, shape: &[usize], v: &[f32]) -> Tensor {
    let half = match dt {
        DType::F16 => mim::f32_to_f16,
        _ => mim::f32_to_bf16,
    };
    Tensor {
        dtype: dt,
        shape: shape.to_vec(),
        data: v.iter().flat_map(|x| half(*x).to_le_bytes()).collect(),
    }
}

/// Decodes a tensor.
fn values(t: &Tensor) -> Vec<f32> {
    let mut v = vec![0.0; t.shape.iter().product()];
    mim::dequantize(t.dtype, &t.data, &mut v).unwrap();
    v
}

/// Runs one composite, whose output is an f32, with fast paths or without.
fn call(key: &str, attrs: &[AttrBuf], inputs: &[&Tensor], out: &[usize], fast: bool) -> Vec<f32> {
    let mut b = Build::new();
    let dims = |s: &[usize]| s.iter().map(|&d| d as i64).collect::<Vec<_>>();
    let names: Vec<String> = (0..inputs.len()).map(|i| format!("in{i}")).collect();
    let named_inputs = names.iter().zip(inputs);
    let ids: Vec<u32> = (named_inputs.clone())
        .map(|(n, t)| b.input(0, n, t.dtype, &dims(&t.shape)))
        .collect();
    let y = b.temp(DType::F32, &dims(out));
    b.push(0, Opcode::CALL, &ids, &[y], named(key, attrs.to_vec()));
    b.output(0, "y", y);
    let bytes = b.bytes();
    let file = File::parse(&bytes).unwrap();
    let program = Program::load(&file).unwrap().fast_paths(fast);
    let mut s = program.session().unwrap();
    let feeds: Vec<_> = named_inputs.map(|(n, t)| (&**n, t.view())).collect();
    s.run(&feeds).unwrap();
    // The second run finds what the first left in its buffers.
    let y = s.run(&feeds).unwrap().at(0).unwrap();
    let y = y.data.chunks_exact(4);
    y.map(|b| f32::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

/// Checks one element against the reference and the tolerance.
fn check(what: &str, got: f32, want: f64, tolerance: f64) {
    let w = want as f32;
    if !w.is_finite() {
        let same = got == w || got.is_nan() && w.is_nan();
        assert!(same, "{what}: {got}, not {want}");
        return;
    }
    let off = (f64::from(got) - want).abs();
    assert!(
        off <= tolerance + TINY,
        "{what}: {got} is {off:e} from {want}, more than {tolerance:e}"
    );
}

/// Random weights of a dtype. The bytes of block dtypes without an encoder
/// are random too, but for their f16 scales.
fn weights(r: &mut Rand, dt: DType, n: usize, k: usize) -> Tensor {
    let mut t = Tensor::zeros(dt, &[n, k]).unwrap();
    let scales: &[usize] = match dt {
        DType::Q4_K => &[0, 2],
        DType::Q6_K => &[208],
        _ => {
            let v = r.floats(n * k, 1.0);
            if dt == DType::F32 {
                return f32t(&[n, k], &v);
            }
            if matches!(dt, DType::F16 | DType::BF16) {
                return halves(dt, &[n, k], &v);
            }
            mim::quantize(dt, &v, &mut t.data).unwrap();
            return t;
        }
    };
    t.data.iter_mut().for_each(|b| *b = r.next() as u8);
    for block in t.data.chunks_mut(dt.block_bytes() as usize) {
        for at in scales {
            let d = mim::f32_to_f16(r.float(0.01)).to_le_bytes();
            block[*at..at + 2].copy_from_slice(&d);
        }
    }
    t
}

/// The magnitudes of the terms that decode to each weight, before they are
/// summed (section 3.4).
fn magnitudes(w: &Tensor) -> Vec<f64> {
    let mut all: Vec<f64> = values(w).iter().map(|v| f64::from(v.abs())).collect();
    if w.dtype == DType::Q4_K {
        // Adding the largest offset of the block is enough: it is part of
        // its terms, to within the scale of the test.
        for (block, all) in w.data.chunks(144).zip(all.chunks_mut(256)) {
            let min = mim::f16_to_f32(u16::from_le_bytes([block[2], block[3]]));
            all.iter_mut()
                .for_each(|a| *a += 2.0 * 63.0 * f64::from(min.abs()));
        }
    }
    all
}

#[test]
fn products() {
    let mut r = Rand(0x1234_5678_9ABC_DEF1);
    let dtypes = [
        (DType::F32, 1),
        (DType::F16, 1),
        (DType::BF16, 1),
        (DType::Q8_0, 32),
        (DType::Q4_0, 32),
        (DType::AFFINE4_G64, 64),
        (DType::Q4_K, 256),
        (DType::Q6_K, 256),
    ];
    for case in 0..400 {
        let (dt, unit) = dtypes[case % dtypes.len()];
        let k = match unit {
            1 => 1 + r.below(200),
            _ => unit * (1 + r.below(768 / unit)),
        };
        // A few rows of x or, now and then, enough to be multiplied together.
        let most = if r.below(4) == 0 { 40 } else { 6 };
        let m = 1 + r.below(most);
        let n = 1 + r.below(150);
        let w = weights(&mut r, dt, n, k);
        // Rows of very different sizes, some with values that cannot be
        // rounded to 8 bits, and blocks of zeros.
        let mut x = vec![];
        for _ in 0..m {
            let scale = [1.0, 1e-3, 1e6, 1e25, 1e-33][r.below(5)];
            let mut row = r.floats(k, scale);
            if r.below(4) == 0 {
                row[..k.min(32)].fill(0.0);
            }
            if r.below(4) == 0 {
                row[r.below(k)] *= 100.0;
            }
            x.extend(row);
        }
        if case % 10 == 9 {
            let odd = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
            x[r.below(m * k)] = odd[r.below(3)];
        }
        let xt = f32t(&[1, m, k], &x);
        let block = if r.below(2) == 0 && k % 256 == 0 {
            256
        } else {
            32
        };
        let a8 = [int("block", block as i64)];
        let ways: &[(&str, &[AttrBuf], bool)] = match dt {
            DType::F32 => &[("linear.v1", &[], false)],
            _ => &[
                ("dequant_matmul.v1", &[], false),
                ("dequant_matmul_a8.v2", &a8, true),
            ],
        };
        let (wd, b) = (values(&w), magnitudes(&w));
        for (key, attrs, a8) in ways {
            let y = call(key, attrs, &[&xt, &w], &[1, m, n], true);
            for (i, x) in x.chunks(k).enumerate() {
                let step: Vec<f64> = x
                    .chunks(block)
                    .flat_map(|x| {
                        let most = x.iter().fold(0f32, |m, x| m.max(x.abs()));
                        vec![f64::from(most) / 127.0; x.len()]
                    })
                    .collect();
                for j in 0..n {
                    let (mut want, mut size, mut half) = (0.0, 0.0, 0.0);
                    for c in 0..k {
                        let (x, at) = (f64::from(x[c]), j * k + c);
                        want += x * f64::from(wd[at]);
                        let s = if *a8 { step[c] } else { 0.0 };
                        size += (x.abs() + s) * b[at];
                        // The spec allows the whole step; rounding to
                        // nearest needs half.
                        half += 0.5001 * s * f64::from(wd[at].abs());
                    }
                    let what = format!("case {case}: {key} {} [{n}, {k}] {i} {j}", dt.name());
                    check(&what, y[i * n + j], want, (k + 2) as f64 * U * size + half);
                }
            }
        }
    }
}

/// `matmul.v1`, with batches that broadcast.
#[test]
fn matrices() {
    let mut r = Rand(0x0BAD_5EED_1234_5678);
    for case in 0..200 {
        let (m, k, n) = (1 + r.below(120), 1 + r.below(200), 1 + r.below(150));
        let (p, q) = ([1, 3][r.below(2)], [1, 3][r.below(2)]);
        let scale = [1.0, 1e-3, 1e18, 1e-30][r.below(4)];
        let (mut a, b) = (r.floats(p * m * k, scale), r.floats(q * k * n, 1.0));
        if case % 10 == 9 {
            a[r.below(p * m * k)] = [f32::NAN, f32::INFINITY][r.below(2)];
        }
        let inputs = [&f32t(&[p, m, k], &a), &f32t(&[q, k, n], &b)];
        let batch = p.max(q);
        let y = call("matmul.v1", &[], &inputs, &[batch, m, n], true);
        for (at, y) in y.iter().enumerate() {
            let (i, row, column) = (at / n / m, at / n % m, at % n);
            let (mut want, mut size) = (0.0, 0.0);
            for t in 0..k {
                let a = f64::from(a[(i % p * m + row) * k + t]);
                let b = f64::from(b[(i % q * k + t) * n + column]);
                want += a * b;
                size += (a * b).abs();
            }
            let what = format!("case {case}: {i} {row} {column} of {m} {k} {n}");
            check(&what, *y, want, k as f64 * U * size);
        }
    }
}

/// `conv2d` from its definition, with the tolerance of each output.
#[test]
fn convolutions() {
    let mut r = Rand(0x5EED_CAFE_F00D_1234);
    for case in 0..400 {
        let (nb, groups) = (1 + r.below(2), 1 + r.below(3));
        let (per, each) = (1 + r.below(6), 1 + r.below(12));
        let (channels, filters) = (groups * per, groups * each);
        // The size, kernel, stride, dilation, and padding at both ends.
        let axis = |r: &mut Rand| loop {
            let [n, k] = [1 + r.below(24), 1 + r.below(4)];
            let [s, d, lo, hi] = [1 + r.below(3), 1 + r.below(3), r.below(4), r.below(4)];
            if let Some(room) = (n + lo + hi).checked_sub((k - 1) * d + 1) {
                return ([n, k, s, d], [lo, hi], room / s + 1);
            }
        };
        let ([h, kh, sh, dh], v, ho) = axis(&mut r);
        let ([wd, kw, sw, dw], u, wo) = axis(&mut r);
        let scale = [1.0, 1e-3, 1e12, 1e-30][r.below(4)];
        let x = r.floats(nb * channels * h * wd, scale);
        let w = r.floats(filters * per * kh * kw, 1.0);
        let b = r.floats(filters, scale);
        let (xt, wt) = (
            f32t(&[nb, channels, h, wd], &x),
            f32t(&[filters, per, kh, kw], &w),
        );
        let bt = f32t(&[filters], &b);
        let bias = r.below(2) == 0;
        let inputs = [&xt, &wt, &bt];
        let pair = |a: usize, b: usize| [a as i64, b as i64];
        let attrs = [
            ints("strides", &pair(sh, sw)),
            ints("dilations", &pair(dh, dw)),
            ints("pads", &[pair(v[0], v[1]), pair(u[0], u[1])].concat()),
            int("groups", groups as i64),
        ];
        let out = [nb, filters, ho, wo];
        let y = call(
            "conv2d.v1",
            &attrs,
            &inputs[..2 + usize::from(bias)],
            &out,
            true,
        );
        for (i, y) in y.iter().enumerate() {
            let (rest, column) = (i / wo, i % wo);
            let (f, row) = (rest / ho, rest % ho);
            let (image, f) = (f / filters, f % filters);
            let (mut want, mut size) = (0.0, 0.0);
            for t in 0..per * kh * kw {
                let (ch, k, j) = (t / kw / kh, t / kw % kh, t % kw);
                let at = [
                    (row * sh + k * dh).checked_sub(v[0]).filter(|a| *a < h),
                    (column * sw + j * dw).checked_sub(u[0]).filter(|a| *a < wd),
                ];
                let [Some(a), Some(c)] = at else { continue };
                let plane = image * channels + f / each * per + ch;
                let x = f64::from(x[(plane * h + a) * wd + c]);
                let term = x * f64::from(w[f * per * kh * kw + t]);
                want += term;
                size += term.abs();
            }
            let mut tolerance = (per * kh * kw) as f64 * U * size;
            if bias {
                // The spec allows `u |b|` for adding the bias, but doing
                // so rounds the sum with it, in the canonical body too.
                want += f64::from(b[f]);
                tolerance += U * (f64::from(b[f].abs()) + size);
            }
            check(
                &format!("case {case}: output {i} of {out:?}"),
                *y,
                want,
                tolerance,
            );
        }
    }
}

/// A weight scale that is not a number, or infinite, comes out as in the
/// exact product.
#[test]
fn scales_that_are_not_finite() {
    let mut r = Rand(77);
    for (dt, at) in [
        (DType::Q8_0, 0),
        (DType::Q4_0, 0),
        (DType::Q4_K, 2),
        (DType::Q6_K, 208),
    ] {
        for bits in [0x7C00u16, 0xFC00, 0x7E00] {
            let mut w = weights(&mut r, dt, 3, 256);
            let row = w.data.len() / 3;
            w.data[row + at..row + at + 2].copy_from_slice(&bits.to_le_bytes());
            let x = f32t(&[2, 256], &r.floats(512, 1.0));
            let run = |fast| call("dequant_matmul_a8.v1", &[], &[&x, &w], &[2, 3], fast);
            for (a, b) in run(true).iter().zip(run(false)) {
                let same = a.is_finite() == b.is_finite() && a.is_nan() == b.is_nan();
                assert!(
                    same && (a.is_finite() || a.is_nan() || *a == b),
                    "{dt}: {a}, {b}"
                );
            }
        }
    }
}

/// `attention` from its definition, and the size of its tolerance.
#[test]
fn attention() {
    let mut r = Rand(0x0DDB_1A5E_5BAD_5EED);
    for case in 0..300 {
        let (batch, groups, hkv) = (1 + r.below(2), 1 + r.below(3), 1 + r.below(3));
        let hq = groups * hkv;
        let (tk, d) = (1 + r.below(100), 1 + r.below(72));
        let dv = if r.below(2) == 0 { d } else { 1 + r.below(150) };
        // A few queries, as when a model writes, or as many as when it reads.
        let most = if r.below(4) == 0 { tk } else { tk.min(9) };
        let tq = 1 + r.below(most);
        let causal = r.below(2) == 0;
        let softcap = if r.below(4) == 0 { 30.0 } else { 0.0 };
        let scale = [1.0 / (d as f64).sqrt(), 0.7][r.below(2)];
        let q = r.floats(batch * hq * tq * d, 1.0);
        let dt = [DType::F32, DType::F16, DType::BF16][r.below(3)];
        let cells = |r: &mut Rand, d: usize| {
            let shape = [batch, hkv, tk, d];
            let v = r.floats(batch * hkv * tk * d, 1.0);
            let t = match dt {
                DType::F32 => f32t(&shape, &v),
                _ => halves(dt, &shape, &v),
            };
            let v = values(&t);
            (t, v)
        };
        let ((kt, k), (vt, v)) = (cells(&mut r, d), cells(&mut r, dv));
        // No mask, bools, or numbers to add, along any of the axes.
        let kind = r.below(4);
        let want = [batch, hq, tq, tk];
        let ms: Vec<usize> = want.map(|n| if r.below(3) == 0 { 1 } else { n }).to_vec();
        let mn: usize = ms.iter().product();
        // Most hidden at the ends, as in a cache, or anywhere.
        let last = ms[3];
        let (lo, hi) = (r.below(last), 1 + r.below(last));
        let bools: Vec<bool> = (0..mn)
            .map(|i| match kind {
                1 => i % last >= lo.min(hi - 1) && i % last < hi,
                _ => r.below(5) != 0,
            })
            .collect();
        let add = r.floats(mn, 2.0);
        let mt = match kind {
            1 | 2 => Tensor {
                dtype: DType::BOOL,
                shape: ms.clone(),
                data: bools.iter().map(|b| u8::from(*b)).collect(),
            },
            _ => f32t(&ms, &add),
        };
        let qt = f32t(&[batch, hq, tq, d], &q);
        let mut inputs = vec![&qt, &kt, &vt];
        if kind > 0 {
            inputs.push(&mt);
        }
        let attrs = [
            float("scale", scale),
            int("causal", i64::from(causal)),
            int("num_kv_heads", hkv as i64),
            float("softcap", softcap),
        ];
        let y = call("attention.v2", &attrs, &inputs, &[batch, hq, tq, dv], true);
        for (row, y) in y.chunks(dv).enumerate() {
            let (b, h, i) = (row / tq / hq, row / tq % hq, row % tq);
            let q = &q[row * d..][..d];
            let kv = (b * hkv + h / groups) * tk;
            let mut size = 0f64;
            let mut scores = vec![];
            for j in 0..tk {
                let k = &k[(kv + j) * d..][..d];
                let terms = || q.iter().zip(k).map(|(a, b)| f64::from(*a) * f64::from(*b));
                size = size.max(terms().map(f64::abs).sum::<f64>() * scale);
                let mut s = terms().sum::<f64>() * scale;
                if softcap > 0.0 {
                    s = softcap * (s / softcap).tanh();
                }
                let at = [b, h, i, j].into_iter().zip(&ms);
                let at = at.fold(0, |n, (i, m)| n * m + if *m == 1 { 0 } else { i });
                match kind {
                    0 => {}
                    3 => s += f64::from(add[at]),
                    _ if !bools[at] => s = f64::NEG_INFINITY,
                    _ => {}
                }
                if causal && j > i + (tk - tq) {
                    s = f64::NEG_INFINITY;
                }
                scores.push(s);
            }
            let m = scores.iter().fold(f64::NEG_INFINITY, |m, s| m.max(*s));
            if m == f64::NEG_INFINITY {
                assert!(y.iter().all(|y| y.is_nan()), "case {case}: nothing to see");
                continue;
            }
            let p: Vec<f64> = scores.iter().map(|s| (s - m).exp()).collect();
            let sum: f64 = p.iter().sum();
            let v = &v[kv * dv..][..tk * dv];
            let most = v.iter().fold(0f64, |m, v| m.max(f64::from(v.abs())));
            let tolerance = (4.0 * d as f64 * size + 2.0 * tk as f64 + 64.0) * U * most;
            for (c, y) in y.iter().enumerate() {
                let want: f64 = (0..tk).map(|j| p[j] * f64::from(v[j * dv + c])).sum();
                check(
                    &format!("case {case}: {row} {c}"),
                    *y,
                    want / sum,
                    tolerance,
                );
            }
        }
    }
}

#[test]
fn normalization_and_gates() {
    let mut r = Rand(0xFEED_F00D_5EED_1234);
    for case in 0..300 {
        let (m, n) = (1 + r.below(5), 1 + r.below(200));
        let scale = [1.0, 1e-6, 1e6][case % 3];
        let x = r.floats(m * n, scale);
        let by = r.floats(n, 1.0);
        let (xt, st) = (f32t(&[m, n], &x), f32t(&[n], &by));
        let y = call(
            "rms_norm.v1",
            &[float("epsilon", 1e-5)],
            &[&xt, &st],
            &[m, n],
            true,
        );
        for (i, x) in x.chunks(n).enumerate() {
            let ms = x.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / n as f64;
            for (j, x) in x.iter().enumerate() {
                let want = f64::from(*x) / (ms + 1e-5).sqrt() * f64::from(by[j]);
                let tolerance = (n + 24) as f64 * U * want.abs();
                check(
                    &format!("rms_norm {case} {i} {j}"),
                    y[i * n + j],
                    want,
                    tolerance,
                );
            }
        }

        // Up to where the results vanish, and past where e^x overflows.
        let mut a = r.floats(n, [1.0, 10.0, 100.0][case % 3]);
        if case % 5 == 0 {
            let odd = [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1e20, -1e20, 0.0];
            a[r.below(n)] = odd[r.below(6)];
        }
        let b = r.floats(n, 3.0);
        let (at, bt) = (f32t(&[1, n], &a), f32t(&[1, n], &b));
        let silu = call("swiglu.v1", &[], &[&at, &bt], &[1, n], true);
        let tanh = [string("approximate", "tanh")];
        let gelu = call("geglu.v1", &tanh, &[&at, &bt], &[1, n], true);
        for i in 0..n {
            let (a, b) = (f64::from(a[i]), f64::from(b[i]));
            let want = a / (1.0 + (-a).exp()) * b;
            let tolerance = (20.0 + 2.0 * a.abs()) * U * want.abs();
            check(&format!("swiglu {case} {a} {b}"), silu[i], want, tolerance);
            let z = (2.0 / std::f64::consts::PI).sqrt() * (a + 0.044715 * a * a * a);
            let want = 0.5 * a * (1.0 + z.tanh()) * b;
            let tolerance = 32.0 * U * a.abs().max(1.0) * b.abs() + U * want.abs();
            check(&format!("geglu {case} {a} {b}"), gelu[i], want, tolerance);
        }
    }
}

/// Turning pairs has only one order to compute in, so its fast path gives
/// the canonical bits.
#[test]
fn rope() {
    let mut r = Rand(0xABCD_EF01_2345_6789);
    for case in 0..200 {
        let (b, h, t) = (1 + r.below(2), 1 + r.below(4), 1 + r.below(7));
        let d = 2 * (1 + r.below(40));
        let rotary = 2 * (1 + r.below(d / 2));
        let x = f32t(&[b, h, t, d], &r.floats(b * h * t * d, 1.0));
        let rows = if r.below(2) == 0 { 1 } else { b };
        let pos: Vec<u8> = (0..rows * t)
            .flat_map(|_| (r.below(5000) as i64).to_le_bytes())
            .collect();
        let pos = Tensor {
            dtype: DType::I64,
            shape: vec![rows, t],
            data: pos,
        };
        let mut attrs = vec![
            int("rotary_dims", rotary as i64),
            int("interleaved", (case % 2) as i64),
        ];
        let factors = f32t(&[rotary / 2], &vec![1.5; rotary / 2]);
        let mut inputs = vec![&x, &pos];
        if case % 3 == 0 {
            attrs.push(float("attn_factor", 1.19));
            inputs.push(&factors);
        }
        let run = |fast| {
            let y = call("rope.v2", &attrs, &inputs, &[b, h, t, d], fast);
            y.iter().map(|y| y.to_bits()).collect::<Vec<_>>()
        };
        assert_eq!(run(true), run(false), "case {case}");
    }
}

/// The elementwise composites, whose bodies become one step.
#[test]
fn activations() {
    let sigmoid = |x: f64| 1.0 / (1.0 + (-x).exp());
    // The body's formula, whose own error the spec allows beside.
    let erf = |x: f64| {
        let t = 1.0 / (1.0 + 0.3275911 * x.abs());
        let terms = [
            1.061405429,
            -1.453152027,
            1.421413741,
            -0.284496736,
            0.254829592,
        ];
        let sum = terms.iter().fold(0.0, |q, a| (q + a) * t);
        (1.0 - sum * (-x * x).exp()).copysign(x)
    };
    // Each with its tolerance, for x and the result.
    type Case<'a> = (&'a str, &'a dyn Fn(f64) -> f64, &'a dyn Fn(f64, f64) -> f64);
    let relative = |x: f64, y: f64| (16.0 + 2.0 * x.abs()) * U * y.abs();
    let near = |x: f64, k: f64| k * U * x.abs().max(1.0);
    let cases: [Case<'_>; 9] = [
        ("exp.v1", &f64::exp, &relative),
        ("sigmoid.v1", &sigmoid, &relative),
        ("silu.v1", &|x| x * sigmoid(x), &|x, y| {
            (20.0 + 2.0 * x.abs()) * U * y.abs()
        }),
        ("tanh.v1", &f64::tanh, &|_, _| 16.0 * U),
        ("erf.v1", &erf, &|_, _| 16.0 * U),
        (
            "gelu_erf.v1",
            &|x| 0.5 * x * (1.0 + erf(x * std::f64::consts::FRAC_1_SQRT_2)),
            &|x, _| near(x, 32.0),
        ),
        (
            "gelu_tanh.v1",
            &|x| 0.5 * x * (1.0 + (0.7978845608028654 * (x + 0.044715 * x * x * x)).tanh()),
            &|x, _| near(x, 32.0),
        ),
        ("rsqrt.v1", &|x| 1.0 / x.sqrt(), &|_, y| 6.0 * U * y.abs()),
        ("cos.v1", &f64::cos, &|x, _| (16.0 + 2.0 * x.abs()) * U),
    ];
    let mut r = Rand(0xAC71_7A7E_0123_4567);
    for (key, f, tolerance) in cases {
        // Up to 78: the exponential of a sigmoid's body overflows from 88 on,
        // and the result is then 0.
        for scale in [1e-3, 1.0, 6.0, 26.0] {
            let n = 1 + r.below(3000);
            let x = r.floats(n, scale);
            let y = call(key, &[], &[&f32t(&[n], &x)], &[n], true);
            for (x, y) in x.iter().zip(y) {
                let x = f64::from(*x);
                let want = f(x);
                if want.is_nan() {
                    continue;
                }
                check(&format!("{key} of {x}"), y, want, tolerance(x, want));
            }
        }
    }
}
