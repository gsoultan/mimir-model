//! Fast paths of the composites of a transformer besides its matrix
//! products (see `fast.rs`) and attention: rotary positions, normalization
//! and gated activations, for tensors in f32.

use super::fast::arrays;
use super::walk::Elem;
use crate::simd::{Job, Level, Simd};

/// Which activation multiplies the other input of a gated unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Gate {
    Silu,
    GeluTanh,
}

/// `swiglu.v1`, or `geglu.v1` with the tanh form of GELU, of f32 tensors of
/// one shape.
pub(crate) fn gated(gate: Gate, x: &[u8], by: &[u8], level: Level, out: &mut [u8]) {
    level.run(Gated { gate, x, by, out });
}

struct Gated<'a> {
    gate: Gate,
    x: &'a [u8],
    by: &'a [u8],
    out: &'a mut [u8],
}

impl Job for Gated<'_> {
    type Out = ();

    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let gate = self.gate;
        let (mut x, mut by) = (self.x.chunks_exact(32), self.by.chunks_exact(32));
        let mut out = self.out.chunks_exact_mut(32);
        for ((y, x), by) in (&mut out).zip(&mut x).zip(&mut by) {
            if let (Some(x), Some(by), Some(y)) =
                (x.first_chunk(), by.first_chunk(), y.first_chunk_mut())
            {
                gate_eight(s, gate, x, by, y);
            }
        }
        // The rest, with zeros after it.
        let (mut a, mut b, mut c) = ([0; 32], [0; 32], [0; 32]);
        let y = out.into_remainder();
        for (to, from) in a.iter_mut().zip(x.remainder()) {
            *to = *from;
        }
        for (to, from) in b.iter_mut().zip(by.remainder()) {
            *to = *from;
        }
        if !y.is_empty() {
            gate_eight(s, gate, &a, &b, &mut c);
            for (y, c) in y.iter_mut().zip(c) {
                *y = c;
            }
        }
    }
}

#[inline(always)]
fn gate_eight<S: Simd>(s: S, gate: Gate, x: &[u8; 32], by: &[u8; 32], y: &mut [u8; 32]) {
    let v = s.load_le(x);
    let g = match gate {
        Gate::Silu => silu(s, v),
        Gate::GeluTanh => gelu(s, v),
    };
    let r = s.mul(g, s.load_le(by));
    s.store_le(r, y);
    if !s.store(r).iter().fold(true, |ok, r| ok & r.is_finite()) {
        exact(gate, x, by, y);
    }
}

/// `x / (1 + e^-x)`, rearranged below 0 to be accurate while the result is
/// a normal number.
#[inline(always)]
fn silu<S: Simd>(s: S, x: S::F) -> S::F {
    const K: i32 = 24;
    let size = s.abs(x);
    let t = s.exp::<K>(s.sub(s.splat(0.0), size));
    // From here on the result is 0, however large x.
    let t = s.by_sign(s.sub(s.splat(103.0), size), t, s.splat(0.0));
    let back = s.splat(1.0 / (1 << K) as f32);
    let above = s.by_sign(x, x, s.mul(s.mul(x, t), back));
    s.div(above, s.mul_add(t, back, s.splat(1.0)))
}

/// `0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3)))`.
#[inline(always)]
fn gelu<S: Simd>(s: S, x: S::F) -> S::F {
    let cube = s.mul(x, s.mul(x, x));
    let z = s.mul_add(cube, s.splat(0.044_715), x);
    let y = s.tanh(s.mul(z, s.splat(0.797_884_6)));
    s.mul(s.mul(x, s.splat(0.5)), s.add(y, s.splat(1.0)))
}

/// Eight elements of [`gated`] in f64, for inputs or results that are not
/// finite.
#[cold]
fn exact(gate: Gate, x: &[u8; 32], by: &[u8; 32], y: &mut [u8; 32]) {
    use crate::math::exp2;
    use std::f64::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI, LOG2_E};
    let inputs = x.chunks_exact(4).zip(by.chunks_exact(4));
    for (y, (x, by)) in y.chunks_exact_mut(4).zip(inputs) {
        let (x, by) = (f64::from(f32::get(x)), f64::from(f32::get(by)));
        let sigmoid = |x: f64| 1.0 / (1.0 + exp2(-x * LOG2_E));
        let g = match gate {
            Gate::Silu => x * sigmoid(x),
            Gate::GeluTanh => {
                let z = FRAC_2_SQRT_PI * FRAC_1_SQRT_2 * (x + 0.044715 * (x * x * x));
                0.5 * x * (2.0 * sigmoid(2.0 * z))
            }
        };
        ((g as f32) * by as f32).put(y);
    }
}

/// `rms_norm.v1` of f32 rows of n elements, with a scale of n elements or
/// none.
pub(crate) fn rms_norm(
    x: &[u8],
    n: usize,
    epsilon: f64,
    scale: Option<&[u8]>,
    level: Level,
    out: &mut [u8],
) {
    level.run(RmsNorm {
        x,
        n,
        epsilon,
        scale,
        out,
    });
}

struct RmsNorm<'a> {
    x: &'a [u8],
    n: usize,
    epsilon: f64,
    scale: Option<&'a [u8]>,
    out: &'a mut [u8],
}

impl Job for RmsNorm<'_> {
    type Out = ();

    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let bytes = self.n.max(1) * 4;
        let rows = self.x.chunks_exact(bytes);
        for (x, y) in rows.zip(self.out.chunks_exact_mut(bytes)) {
            let mut sum = [s.splat(0.0); 4];
            let whole = x.len() / 128 * 128;
            let (fours, rest) = x.split_at(whole);
            for x in arrays::<128, _>(fours) {
                for (sum, x) in sum.iter_mut().zip(arrays::<32, _>(x)) {
                    let x = s.load_le(x);
                    *sum = s.mul_add(x, x, *sum);
                }
            }
            let [a, b, c, d] = sum;
            let sum = s.sum(s.add(s.add(a, b), s.add(c, d)));
            let sum = rest.chunks_exact(4).fold(sum, |n, x| {
                let x = f32::get(x);
                n + x * x
            });
            let mean = f64::from(sum) / self.n as f64 + self.epsilon;
            let by = (1.0 / mean.sqrt()) as f32;
            match self.scale {
                Some(scale) => {
                    let cells = x.chunks_exact(4).zip(scale.chunks_exact(4));
                    for (y, (x, scale)) in y.chunks_exact_mut(4).zip(cells) {
                        (f32::get(x) * by * f32::get(scale)).put(y);
                    }
                }
                None => {
                    for (y, x) in y.chunks_exact_mut(4).zip(x.chunks_exact(4)) {
                        (f32::get(x) * by).put(y);
                    }
                }
            }
        }
    }
}

/// `rope.v1` or v2 of an f32 [B, H, T, D].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rope {
    pub(crate) heads: usize,
    pub(crate) steps: usize,
    pub(crate) d: usize,
    /// Pairs that turn.
    pub(crate) pairs: usize,
    pub(crate) interleaved: bool,
    /// Whether the batch has positions of its own for each.
    pub(crate) each: bool,
}

/// Turns the pairs of `x` by angles whose cos and sin, for each position,
/// are the rows of `turns`: first the cos of each pair, then the sin.
pub(crate) fn rope(r: &Rope, x: &[u8], turns: [&[u8]; 2], level: Level, out: &mut [u8]) {
    level.run(Turn { r, x, turns, out });
}

struct Turn<'a> {
    r: &'a Rope,
    x: &'a [u8],
    turns: [&'a [u8]; 2],
    out: &'a mut [u8],
}

impl Job for Turn<'_> {
    type Out = ();

    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let r = self.r;
        let row = r.d.max(1) * 4;
        let half = r.pairs * 4;
        let rows = self.x.chunks_exact(row).zip(self.out.chunks_exact_mut(row));
        for (i, (x, y)) in rows.enumerate() {
            let batch = if r.each { i / (r.heads * r.steps) } else { 0 };
            let at = (batch * r.steps + i % r.steps) * half;
            let [cos, sin] = self.turns.map(|t| t.get(at..at + half).unwrap_or(&[]));
            let (x, x_rest) = x.split_at((2 * half).min(x.len()));
            let (y, y_rest) = y.split_at_mut((2 * half).min(y.len()));
            y_rest.copy_from_slice(x_rest);
            if r.interleaved {
                let turns = cos.chunks_exact(4).zip(sin.chunks_exact(4));
                let pairs = x.chunks_exact(8).zip(y.chunks_exact_mut(8));
                for ((x, y), (c, n)) in pairs.zip(turns) {
                    let ((a, b), (ya, yb)) = (x.split_at(4), y.split_at_mut(4));
                    let (a, b, c, n) = (f32::get(a), f32::get(b), f32::get(c), f32::get(n));
                    (a * c - b * n).put(ya);
                    (b * c + a * n).put(yb);
                }
                continue;
            }
            let ((a, b), (ya, yb)) = (x.split_at(half), y.split_at_mut(half));
            let whole = half / 32 * 32;
            let from = arrays::<32, _>(a)
                .zip(arrays::<32, _>(b))
                .zip(arrays::<32, _>(cos).zip(arrays::<32, _>(sin)));
            let to = ya.chunks_exact_mut(32).zip(yb.chunks_exact_mut(32));
            for (((a, b), (c, n)), (ya, yb)) in from.zip(to) {
                let (a, b, c, n) = (s.load_le(a), s.load_le(b), s.load_le(c), s.load_le(n));
                if let (Some(ya), Some(yb)) = (ya.first_chunk_mut(), yb.first_chunk_mut()) {
                    s.store_le(s.sub(s.mul(a, c), s.mul(b, n)), ya);
                    s.store_le(s.mul_add(b, c, s.mul(a, n)), yb);
                }
            }
            for i in (whole..half).step_by(4) {
                let [a, b, c, n] = [a, b, cos, sin].map(|v| v.get(i..i + 4).map_or(0.0, f32::get));
                if let (Some(ya), Some(yb)) = (ya.get_mut(i..i + 4), yb.get_mut(i..i + 4)) {
                    (a * c - b * n).put(ya);
                    (b * c + a * n).put(yb);
                }
            }
        }
    }
}
