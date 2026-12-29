//! Fast paths of the composites of a transformer besides its matrix
//! products (see `fast.rs`): attention, rotary positions, normalization and
//! gated activations, for tensors in f32.

use super::composite::{sized, Tick};
use super::fast::{arrays, dot, Cells};
use super::walk::{broadcast_strides, Elem, Float, F16};
use crate::error::{bail, Result};
use crate::simd::{Job, Level, Simd};
use crate::tensor::{TensorMut, TensorRef};
use crate::DType;

/// Little-endian f32s.
#[derive(Clone, Copy)]
struct Full<'a>(&'a [u8]);

/// Little-endian f16s.
#[derive(Clone, Copy)]
struct Half<'a>(&'a [u8]);

impl Cells for Full<'_> {
    #[inline(always)]
    fn eight<S: Simd>(self, s: S, at: usize) -> Option<S::F> {
        Some(s.load_le(self.0.get(at * 4..)?.first_chunk()?))
    }

    #[inline(always)]
    fn one(self, at: usize) -> f32 {
        self.0.get(at * 4..at * 4 + 4).map_or(0.0, f32::get)
    }
}

impl Cells for Half<'_> {
    #[inline(always)]
    fn eight<S: Simd>(self, s: S, at: usize) -> Option<S::F> {
        Some(s.half(self.0.get(at * 2..)?.first_chunk()?))
    }

    #[inline(always)]
    fn one(self, at: usize) -> f32 {
        let x = self.0.get(at * 2..at * 2 + 2);
        x.map_or(0.0, |x| F16::get(x).wide())
    }
}

/// The cells of another from an offset on.
#[derive(Clone, Copy)]
struct From<C>(C, usize);

impl<C: Cells> Cells for From<C> {
    #[inline(always)]
    fn eight<S: Simd>(self, s: S, at: usize) -> Option<S::F> {
        self.0.eight(s, self.1 + at)
    }

    #[inline(always)]
    fn one(self, at: usize) -> f32 {
        self.0.one(self.1 + at)
    }
}

/// `attention.v1` or v2, checked: q is an f32 [B, Hq, Tq, D], k and v are
/// f32 or f16 [B, Hkv, Tk, D] and [B, Hkv, Tk, Dv], and the mask, a bool or
/// f32, broadcasts to [B, Hq, Tq, Tk].
#[derive(Clone, Copy, Debug)]
pub(crate) struct Attention {
    pub(crate) scale: f32,
    pub(crate) causal: bool,
    /// 0 for none.
    pub(crate) softcap: f32,
    pub(crate) heads: usize,
    pub(crate) kv_heads: usize,
    pub(crate) queries: usize,
    pub(crate) keys: usize,
    /// Elements of a query or key, and of a value.
    pub(crate) d: usize,
    pub(crate) dv: usize,
}

impl Attention {
    /// The f32s that [`attention`] needs.
    pub(crate) fn room(&self) -> Result<usize> {
        let scores = self.keys.checked_next_multiple_of(8);
        match scores.and_then(|n| n.checked_add(self.d)?.checked_add(self.dv)) {
            Some(n) => Ok(n),
            None => bail!(Overflow, "attention over {} keys", self.keys),
        }
    }
}

/// Whether keys or values of `dt` need no conversion.
pub(crate) fn is_cell(dt: DType) -> bool {
    matches!(dt, DType::F32 | DType::F16)
}

/// Computes `attention`. Keys that a bool mask or `causal` hides at either
/// end are not looked at, which with a cache sized for the longest context
/// is most of them. The data of `out` may be only some of the heads, from
/// head `first` on.
pub(crate) fn attention(
    (a, first): (&Attention, usize),
    [q, k, v]: [&TensorRef<'_>; 3],
    mask: Option<&TensorRef<'_>>,
    level: Level,
    out: &mut TensorMut<'_>,
    floats: &mut Vec<f32>,
    tick: Tick<'_>,
) -> Result<()> {
    if out.data.is_empty() {
        return Ok(());
    }
    let strides = match mask {
        Some(m) => match *broadcast_strides(m.shape)? {
            [a, b, c, d] => [a, b, c, d],
            _ => bail!(InvalidOp, "a mask of rank {}", m.shape.len()),
        },
        None => [0; 4],
    };
    let floats = sized(floats, a.room()?)?;
    let rows = out.data.chunks_exact_mut(a.queries * a.dv * 4);
    for (head, out) in (first..).zip(rows) {
        tick()?;
        let (batch, h) = (head / a.heads, head % a.heads);
        let kv = batch * a.kv_heads + h / (a.heads / a.kv_heads);
        // Rows of a head's queries, keys or values.
        fn part<'t>(t: &TensorRef<'t>, i: usize, elems: usize) -> &'t [u8] {
            let bytes = elems * t.dtype.block_bytes() as usize;
            t.data.get(i * bytes..(i + 1) * bytes).unwrap_or(&[])
        }
        let job = Head {
            a,
            q: part(q, head, a.queries * a.d),
            k: (k.dtype, part(k, kv, a.keys * a.d)),
            v: (v.dtype, part(v, kv, a.keys * a.dv)),
            mask: mask.map(|m| Mask {
                bools: m.dtype == DType::BOOL,
                data: m.data,
                at: batch * strides[0] + h * strides[1],
                row: strides[2],
                step: strides[3],
            }),
            out,
            floats,
        };
        level.run(job);
    }
    Ok(())
}

/// The mask of a head.
#[derive(Clone, Copy)]
struct Mask<'a> {
    bools: bool,
    data: &'a [u8],
    /// The first element, and the steps between queries and between keys.
    at: usize,
    row: usize,
    step: usize,
}

impl<'a> Mask<'a> {
    /// The elements for query `i`: one for each key, or one for all.
    #[inline(always)]
    fn of(&self, i: usize, keys: usize) -> &'a [u8] {
        let size = if self.bools { 1 } else { 4 };
        let n = if self.step == 0 { 1 } else { keys };
        let at = self.at + i * self.row;
        self.data.get(at * size..(at + n) * size).unwrap_or(&[])
    }
}

/// One head of attention, over all queries.
struct Head<'a, 'b> {
    a: &'a Attention,
    q: &'a [u8],
    k: (DType, &'a [u8]),
    v: (DType, &'a [u8]),
    mask: Option<Mask<'a>>,
    out: &'b mut [u8],
    floats: &'b mut [f32],
}

impl Job for Head<'_, '_> {
    type Out = ();

    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        self.queries(s);
    }
}

/// The part of `mask` between its first and last byte that is not 0.
#[inline(always)]
fn visible(mask: &[u8]) -> (usize, usize) {
    let mut end = mask.len();
    for c in mask.rchunks(32) {
        // An array compares at once.
        if c.first_chunk::<32>() == Some(&[0; 32]) {
            end -= 32;
            continue;
        }
        end -= c.iter().rev().take_while(|b| **b == 0).count();
        if c.iter().any(|b| *b != 0) {
            break;
        }
    }
    let mut start = 0;
    for c in mask.get(..end).unwrap_or(&[]).chunks(32) {
        if c.first_chunk::<32>() == Some(&[0; 32]) {
            start += 32;
            continue;
        }
        start += c.iter().take_while(|b| **b == 0).count();
        if c.iter().any(|b| *b != 0) {
            break;
        }
    }
    (start, end)
}

impl Head<'_, '_> {
    #[inline(always)]
    fn queries<S: Simd>(self, s: S) {
        let Head { a, out, floats, .. } = self;
        let (query, rest) = floats.split_at_mut(a.d);
        let (acc, scores) = rest.split_at_mut(a.dv);
        let rows = self.q.chunks_exact(a.d.max(1) * 4);
        let rows = rows.chain(std::iter::repeat_n(
            &[][..],
            if a.d == 0 { a.queries } else { 0 },
        ));
        for (i, (q, out)) in rows.zip(out.chunks_exact_mut(a.dv * 4)).enumerate() {
            for (y, x) in query.iter_mut().zip(q.chunks_exact(4)) {
                *y = f32::get(x);
            }
            let (mut start, mut end) = (0, a.keys);
            let mut mask = self.mask.map(|m| m.of(i, a.keys));
            let bools = self.mask.is_some_and(|m| m.bools);
            let one = self.mask.is_some_and(|m| m.step == 0);
            if let (Some(m), true) = (mask, bools) {
                if !one {
                    (start, end) = visible(m);
                } else {
                    if m.first() == Some(&0) {
                        end = 0;
                    }
                    mask = None;
                }
            }
            if a.causal {
                // Key j if j <= i + (keys - queries).
                end = end.min((i + a.keys + 1).saturating_sub(a.queries));
            }
            let n = end.saturating_sub(start);
            let scores = scores.get_mut(..n.next_multiple_of(8)).unwrap_or(&mut []);
            // Beyond the last key is hidden too.
            scores.fill(f32::NEG_INFINITY);
            let some = scores.get_mut(..n).unwrap_or(&mut []);
            match self.k {
                (DType::F16, k) => products(s, query, Half(k), start, a.scale, some),
                (_, k) => products(s, query, Full(k), start, a.scale, some),
            }
            if a.softcap > 0.0 {
                let (cap, inv) = (s.splat(a.softcap), s.splat(1.0 / a.softcap));
                for y in scores.chunks_exact_mut(8) {
                    if let Some(y) = y.first_chunk_mut::<8>() {
                        *y = s.store(s.mul(cap, s.tanh(s.mul(s.load(y), inv))));
                    }
                }
                for y in scores.iter_mut().skip(n) {
                    *y = f32::NEG_INFINITY;
                }
            }
            if let Some(m) = mask {
                if bools {
                    for (y, m) in scores.iter_mut().zip(m.get(start..end).unwrap_or(&[])) {
                        *y = if *m == 0 { f32::NEG_INFINITY } else { *y };
                    }
                } else {
                    let step = usize::from(!one);
                    for (j, y) in scores.iter_mut().take(n).enumerate() {
                        let at = (start + j) * step * 4;
                        *y += m.get(at..at + 4).map_or(0.0, f32::get);
                    }
                }
            }
            let sum = soften(s, scores);
            // A score that is NaN or infinite, or none: the canonical body
            // gives NaN throughout.
            if !sum.is_finite() {
                for y in out.chunks_exact_mut(4) {
                    f32::NAN.put(y);
                }
                continue;
            }
            let weights = scores.get(..n).unwrap_or(&[]);
            match self.v {
                (DType::F16, v) => weigh(s, weights, Half(v), start, acc),
                (_, v) => weigh(s, weights, Full(v), start, acc),
            }
            for (y, x) in out.chunks_exact_mut(4).zip(acc.iter()) {
                (x / sum).put(y);
            }
        }
    }
}

/// Sets `y` to the products of a query with rows of keys, from row `start`
/// on, times `scale`.
#[inline(always)]
fn products<S: Simd>(s: S, q: &[f32], k: impl Cells, start: usize, scale: f32, y: &mut [f32]) {
    for (j, y) in y.iter_mut().enumerate() {
        *y = dot(s, q, From(k, (start + j) * q.len())) * scale;
    }
}

/// Sets each score to e^(score - m), m being the largest, and returns their
/// sum: NaN if a score is NaN or plus infinity, or all are minus infinity.
#[inline(always)]
fn soften<S: Simd>(s: S, scores: &mut [f32]) -> f32 {
    let mut most = f32::NEG_INFINITY;
    let mut bad = false;
    for x in scores.iter() {
        most = if *x > most { *x } else { most };
        bad |= x.is_nan() || *x == f32::INFINITY;
    }
    if bad || most == f32::NEG_INFINITY {
        return f32::NAN;
    }
    let (m, zero, far) = (s.splat(most), s.splat(0.0), s.splat(87.0));
    let mut sum = zero;
    for x in scores.chunks_exact_mut(8) {
        if let Some(x) = x.first_chunk_mut::<8>() {
            let d = s.sub(s.load(x), m);
            // Too small to matter, down to e^-infinity.
            let e = s.by_sign(s.add(d, far), s.exp::<0>(d), zero);
            sum = s.add(sum, e);
            *x = s.store(e);
        }
    }
    s.sum(sum)
}

/// Vectors of a row summed side by side.
const WIDE: usize = 8;

/// Sets `acc` to the sum of the rows of v from row `start` on, each times
/// its weight.
#[inline(always)]
fn weigh<S: Simd>(s: S, weights: &[f32], v: impl Cells, start: usize, acc: &mut [f32]) {
    let row = acc.len();
    let mut at = start * row;
    let mut wide = acc.chunks_exact_mut(8 * WIDE);
    for acc in &mut wide {
        let mut sums = [s.splat(0.0); WIDE];
        for (j, w) in weights.iter().enumerate() {
            let w = s.splat(*w);
            for (i, sum) in sums.iter_mut().enumerate() {
                if let Some(v) = v.eight(s, at + j * row + i * 8) {
                    *sum = s.mul_add(w, v, *sum);
                }
            }
        }
        for (acc, sum) in acc.chunks_exact_mut(8).zip(sums) {
            acc.copy_from_slice(&s.store(sum));
        }
        at += 8 * WIDE;
    }
    let mut eights = wide.into_remainder().chunks_exact_mut(8);
    for acc in &mut eights {
        let mut sum = s.splat(0.0);
        for (j, w) in weights.iter().enumerate() {
            if let Some(v) = v.eight(s, at + j * row) {
                sum = s.mul_add(s.splat(*w), v, sum);
            }
        }
        acc.copy_from_slice(&s.store(sum));
        at += 8;
    }
    for acc in eights.into_remainder() {
        *acc = 0.0;
        for (j, w) in weights.iter().enumerate() {
            *acc += w * v.one(at + j * row);
        }
        at += 1;
    }
}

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
