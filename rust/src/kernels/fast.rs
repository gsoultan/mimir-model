//! Fast paths (spec/stdlib.md section 1.2): composites computed directly
//! in f32, in an order that suits vector instructions, within the
//! composite's tolerance rather than to its body's exact bits.
//!
//! The results are still reproducible: the order of every sum is fixed by
//! the code, not by the CPU, and no multiply and add is ever fused, so each
//! CPU and any number of threads give the same bits.

use super::composite::sized;
use super::walk::Elem;
use crate::error::Result;
use crate::float::f16_to_f32;
use crate::simd::{Job, Level, Simd};
use crate::DType;

/// Rows of activations rounded to 8 bits, as `dequant_matmul_a8` allows
/// (section 3.4): each block of 32 or 256 is integers `q` and a scale `d`
/// with `|x - d q| <= d / 2`, `d` being the block's largest magnitude over
/// 127.
#[derive(Debug, Default)]
pub(crate) struct Acts {
    /// Elements of a row, and of a block.
    k: usize,
    block: usize,
    /// i8s.
    q: Vec<u8>,
    /// The scale of each run of 32.
    d: Vec<f32>,
    /// The sum of each run of 16 of `q`.
    sums: Vec<i32>,
    /// Whether each row could be rounded.
    ok: Vec<bool>,
}

/// One row of [`Acts`].
#[derive(Clone, Copy, Debug)]
struct Row<'a> {
    /// Whether the scale is the same throughout each run of 256.
    long: bool,
    q: &'a [u8],
    d: &'a [f32],
    sums: &'a [i32],
}

impl Acts {
    /// Rounds the rows of x, of k elements each, in blocks of `block`.
    /// Rows with values that are not finite, or so large or small that the
    /// scales would not do, are left for the f32 product.
    pub(crate) fn set(&mut self, level: Level, x: &[f32], k: usize, block: usize) -> Result<()> {
        (self.k, self.block) = (k, block);
        let rows = x.len().checked_div(k).unwrap_or(0);
        let q = sized(&mut self.q, x.len())?.chunks_exact_mut(k.max(1));
        let d = sized(&mut self.d, x.len() / 32)?.chunks_exact_mut((k / 32).max(1));
        let sums = sized(&mut self.sums, x.len() / 16)?.chunks_exact_mut((k / 16).max(1));
        let ok = sized(&mut self.ok, rows)?;
        if k % block != 0 {
            ok.fill(false);
            return Ok(());
        }
        for ((((x, q), d), sums), ok) in x.chunks_exact(k).zip(q).zip(d).zip(sums).zip(ok) {
            *ok = level.run(Round {
                x,
                block,
                q,
                d,
                sums,
            });
        }
        Ok(())
    }

    fn row(&self, i: usize) -> Option<Row<'_>> {
        let part = |n: usize| i * n..(i + 1) * n;
        if !*self.ok.get(i)? {
            return None;
        }
        Some(Row {
            long: self.block == 256,
            q: self.q.get(part(self.k))?,
            d: self.d.get(part(self.k / 32))?,
            sums: self.sums.get(part(self.k / 16))?,
        })
    }
}

/// Splits into arrays of N, dropping what is left.
#[inline(always)]
pub(super) fn arrays<const N: usize, T>(s: &[T]) -> impl Iterator<Item = &[T; N]> {
    s.chunks_exact(N).filter_map(|c| c.first_chunk())
}

/// The largest magnitude that is rounded: above it, sums could overflow
/// where the exact product would not.
const LARGE: u32 = 0x5D80_0000; // 2^60
/// The smallest: below it the inverse scale could overflow.
const SMALL: u32 = 0x0D80_0000; // 2^-100

/// Rounds a row of x (see [`Acts`]), or returns false.
struct Round<'a> {
    x: &'a [f32],
    block: usize,
    q: &'a mut [u8],
    d: &'a mut [f32],
    sums: &'a mut [i32],
}

impl Job for Round<'_> {
    type Out = bool;

    #[inline(always)]
    fn run<S: Simd>(self, _: S) -> bool {
        // Added to a small number, it leaves the number rounded to nearest,
        // ties to even, in the low bits.
        const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23
        let blocks = self
            .x
            .chunks_exact(self.block)
            .zip(self.q.chunks_exact_mut(self.block))
            .zip(self.d.chunks_exact_mut(self.block / 32));
        for ((x, q), d) in blocks {
            // Compared as integers, NaN is the largest of all.
            let mut most = 0u32;
            for x in x {
                most = most.max(x.to_bits() & 0x7FFF_FFFF);
            }
            if most > LARGE || (most != 0 && most < SMALL) {
                return false;
            }
            let most = f32::from_bits(most);
            let inv = if most == 0.0 { 0.0 } else { 127.0 / most };
            for (q, x) in q.iter_mut().zip(x) {
                *q = (x * inv + MAGIC).to_bits() as u8;
            }
            d.fill(most / 127.0);
        }
        for (s, q) in self.sums.iter_mut().zip(arrays::<16, _>(self.q)) {
            *s = q.iter().map(|&q| i32::from(q as i8)).sum();
        }
        true
    }
}

/// A block's scale. In integer registers, though CPUs have an instruction
/// for it: compilers use it in a way that waits for the last block's sum.
#[inline(always)]
fn scale(half: [u8; 2]) -> f32 {
    f16_to_f32(u16::from_le_bytes(half))
}

/// A row of q8_0: blocks of an f16 scale and 32 i8s.
#[inline(always)]
fn dot_q8_0<S: Simd>(s: S, w: &[u8], x: &Row<'_>) -> f32 {
    let mut acc = s.splat(0.0);
    for ((w, q), d) in arrays::<34, _>(w).zip(arrays::<32, _>(x.q)).zip(x.d) {
        if let ([a, b, ..], Some(w)) = (w, w.last_chunk()) {
            let n = s.dot(s.bytes(w), s.bytes(q));
            acc = s.mul_add(s.to_f(n), s.splat(scale([*a, *b]) * d), acc);
        }
    }
    s.sum(acc)
}

/// A row of q4_0: blocks of an f16 scale and 32 values of 4 bits, less 8.
#[inline(always)]
fn dot_q4_0<S: Simd>(s: S, w: &[u8], x: &Row<'_>) -> f32 {
    let mut acc = s.splat(0.0);
    for ((w, q), d) in arrays::<18, _>(w).zip(arrays::<32, _>(x.q)).zip(x.d) {
        if let ([a, b, ..], Some(w)) = (w, w.last_chunk()) {
            let n = s.dot(s.nibbles(w), s.bytes(q));
            acc = s.mul_add(s.to_f(n), s.splat(scale([*a, *b]) * d), acc);
        }
    }
    s.sum(acc)
}

/// Sums of a row in integers and the scales to apply to them. All products
/// of a block of 256 with one activation scale add up in an i32: at most
/// 256 * 127 * 63 * 127, below 2^28.
#[derive(Clone, Copy)]
struct Scaled<S: Simd> {
    s: S,
    acc: S::F,
    n: S::I,
}

impl<S: Simd> Scaled<S> {
    #[inline(always)]
    fn new(s: S) -> Self {
        Scaled {
            s,
            acc: s.splat(0.0),
            n: s.ints(),
        }
    }

    /// Adds products whose activations have the scale `d`, which matters
    /// only if it is not the same for the whole block.
    #[inline(always)]
    fn add(&mut self, n: S::I, long: bool, d: f32) {
        if long {
            self.n = self.s.add_i(self.n, n);
        } else {
            let (s, n) = (self.s, self.s.to_f(n));
            self.acc = s.mul_add(n, s.splat(d), self.acc);
        }
    }

    /// Ends a block with one scale.
    #[inline(always)]
    fn end(&mut self, d: f32) {
        let (s, n) = (self.s, self.s.to_f(self.n));
        self.acc = s.mul_add(n, s.splat(d), self.acc);
        self.n = s.ints();
    }
}

/// A row of q4_k (see `quant::q4_k`).
#[inline(always)]
fn dot_q4_k<S: Simd>(s: S, w: &[u8], x: &Row<'_>) -> f32 {
    let (mut acc, mut low) = (Scaled::new(s), 0f32);
    let blocks = arrays::<144, _>(w)
        .zip(arrays::<256, _>(x.q))
        .zip(arrays::<8, _>(x.d))
        .zip(arrays::<16, _>(x.sums));
    for (((w, q), d), sums) in blocks {
        let ([a, b, c, e, ..], Some(w)) = (w, w.last_chunk::<140>()) else {
            continue;
        };
        let (by, lowest) = (scale([*a, *b]), scale([*c, *e]));
        let (Some(scales), Some(w)) = (w.first_chunk(), w.last_chunk::<128>()) else {
            continue;
        };
        let (sc, mins) = crate::quant::scales_k4(scales);
        let runs = arrays::<32, _>(w).zip(arrays::<64, _>(q));
        for ((w, q), (sc, d)) in runs.zip(arrays::<2, _>(&sc).zip(arrays::<2, _>(d))) {
            let (Some(q0), Some(q1)) = (q.first_chunk(), q.last_chunk()) else {
                continue;
            };
            let ([s0, s1], [d0, d1], w) = (sc.map(i16::from), d, s.bytes(w));
            acc.add(s.dot_by(s.low(w), s.bytes(q0), [s0; 2]), x.long, by * d0);
            acc.add(s.dot_by(s.high(w), s.bytes(q1), [s1; 2]), x.long, by * d1);
        }
        let mins = arrays::<2, _>(sums).zip(mins);
        let mins = mins.map(|([a, b], min)| (a + b) * i32::from(min));
        let [d0, ..] = d;
        if x.long {
            acc.end(by * d0);
            low += mins.sum::<i32>() as f32 * (lowest * d0);
        } else {
            low += mins
                .zip(d)
                .map(|(m, d)| m as f32 * (lowest * d))
                .sum::<f32>();
        }
    }
    s.sum(acc.acc) - low
}

/// A row of q6_k (see `quant::q6_k`).
#[inline(always)]
fn dot_q6_k<S: Simd>(s: S, w: &[u8], x: &Row<'_>) -> f32 {
    let (mut acc, mut low) = (Scaled::new(s), 0f32);
    let blocks = arrays::<210, _>(w)
        .zip(arrays::<256, _>(x.q))
        .zip(arrays::<8, _>(x.d))
        .zip(arrays::<16, _>(x.sums));
    for (((w, q), d), sums) in blocks {
        let (lows, w) = w.split_at(128);
        let (highs, w) = w.split_at(64);
        let (sc, [a, b]) = (
            w.iter().map(|&b| i16::from(b as i8)),
            w.last_chunk().copied().unwrap_or([0; 2]),
        );
        let mut by = [0i16; 16];
        for (by, sc) in by.iter_mut().zip(sc) {
            *by = sc;
        }
        let by_all = scale([a, b]);
        let halves = arrays::<64, _>(lows)
            .zip(arrays::<32, _>(highs))
            .zip(arrays::<128, _>(q))
            .zip(arrays::<8, _>(&by).zip(arrays::<4, _>(d)));
        for (((lows, highs), q), ([b0, b1, b2, b3, b4, b5, b6, b7], [d0, d1, d2, d3])) in halves {
            let (Some(l0), Some(l1)) = (lows.first_chunk(), lows.last_chunk()) else {
                continue;
            };
            let (Some((q0, q)), Some(q3)) = (q.split_first_chunk(), q.last_chunk()) else {
                continue;
            };
            let Some((q1, q)) = q.split_first_chunk() else {
                continue;
            };
            let Some(q2) = q.first_chunk() else {
                continue;
            };
            let (l0, l1, h) = (s.bytes(l0), s.bytes(l1), s.bytes(highs));
            let w = s.six::<0>(s.low(l0), h);
            acc.add(s.dot_by(w, s.bytes(q0), [*b0, *b1]), x.long, by_all * d0);
            let w = s.six::<2>(s.low(l1), h);
            acc.add(s.dot_by(w, s.bytes(q1), [*b2, *b3]), x.long, by_all * d1);
            let w = s.six::<4>(s.high(l0), h);
            acc.add(s.dot_by(w, s.bytes(q2), [*b4, *b5]), x.long, by_all * d2);
            let w = s.six::<6>(s.high(l1), h);
            acc.add(s.dot_by(w, s.bytes(q3), [*b6, *b7]), x.long, by_all * d3);
        }
        // The values are stored with 32 added.
        let extra = sums
            .iter()
            .zip(by)
            .map(|(sum, by)| 32 * sum * i32::from(by));
        let [d0, ..] = d;
        if x.long {
            acc.end(by_all * d0);
            low += extra.sum::<i32>() as f32 * (by_all * d0);
        } else {
            let d = d.iter().flat_map(|d| [d, d]);
            low += extra
                .zip(d)
                .map(|(e, d)| e as f32 * (by_all * d))
                .sum::<f32>();
        }
    }
    s.sum(acc.acc) - low
}

/// Whether rows of `dt` can be multiplied by activations of 8 bits.
pub(crate) fn has_bytes(dt: DType) -> bool {
    matches!(dt, DType::Q8_0 | DType::Q4_0 | DType::Q4_K | DType::Q6_K)
}

/// Numbers that are read as f32s. A trait and not closures, since only
/// functions can be made to compile for the instructions of their caller.
pub(super) trait Cells: Copy {
    /// 8 elements from `at` on.
    fn eight<S: Simd>(self, s: S, at: usize) -> Option<S::F>;
    fn one(self, at: usize) -> f32;
}

impl Cells for &[f32] {
    #[inline(always)]
    fn eight<S: Simd>(self, s: S, at: usize) -> Option<S::F> {
        Some(s.load(self.get(at..)?.first_chunk()?))
    }

    #[inline(always)]
    fn one(self, at: usize) -> f32 {
        self.get(at).copied().unwrap_or(0.0)
    }
}

/// The sum of `a * b`.
#[inline(always)]
pub(super) fn dot<S: Simd>(s: S, a: &[f32], b: impl Cells) -> f32 {
    let mut acc = [s.splat(0.0); 4];
    let mut at = 0;
    let mut fours = a.chunks_exact(32);
    for a in &mut fours {
        for (acc, a) in acc.iter_mut().zip(arrays::<8, _>(a)) {
            if let Some(b) = b.eight(s, at) {
                *acc = s.mul_add(s.load(a), b, *acc);
            }
            at += 8;
        }
    }
    let [mut acc, a1, a2, a3] = acc;
    let mut eights = fours.remainder().chunks_exact(8);
    for a in &mut eights {
        if let (Some(a), Some(b)) = (a.first_chunk(), b.eight(s, at)) {
            acc = s.mul_add(s.load(a), b, acc);
        }
        at += 8;
    }
    let mut sum = s.sum(s.add(s.add(acc, a1), s.add(a2, a3)));
    for a in eights.remainder() {
        sum += a * b.one(at);
        at += 1;
    }
    sum
}

/// The sum of `a * b` as the canonical body gives it: products rounded to
/// f32, summed in f64. For rows whose fast sum is not finite, where only
/// this order tells an infinity from an overflow on the way.
#[cold]
fn dot_exact(a: &[f32], b: &[f32]) -> f32 {
    let s: f64 = a.iter().zip(b).map(|(a, b)| f64::from(a * b)).sum();
    s as f32
}

/// Rows of a weight, and the activations to multiply them by.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Product<'a> {
    pub(crate) dtype: DType,
    /// Elements of a row.
    pub(crate) k: usize,
    /// Bytes of a row of weights.
    pub(crate) row_bytes: usize,
    /// The rows of weights, one after another, from the first to use to the
    /// last there is.
    pub(crate) w: &'a [u8],
    /// The rows of activations.
    pub(crate) x: &'a [f32],
    /// The same rounded to 8 bits, where that is allowed.
    pub(crate) acts: Option<&'a Acts>,
}

/// Sets `y`, which has a row for each row of weights, to its products with
/// each row of activations. `row` is working memory of k elements.
pub(crate) struct Multiply<'a, 'b> {
    pub(crate) p: &'b Product<'a>,
    pub(crate) row: &'b mut [f32],
    pub(crate) y: &'b mut [f32],
}

impl Job for Multiply<'_, '_> {
    type Out = ();

    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let Multiply { p, row, y } = self;
        match p.dtype {
            DType::Q8_0 => multiply(s, p, row, y, dot_q8_0),
            DType::Q4_0 => multiply(s, p, row, y, dot_q4_0),
            DType::Q4_K => multiply(s, p, row, y, dot_q4_k),
            DType::Q6_K => multiply(s, p, row, y, dot_q6_k),
            _ => multiply(s, p, row, y, |_, _, _| f32::NAN),
        }
    }
}

const AHEAD: usize = 8192;
#[inline(always)]
fn multiply<S: Simd>(
    s: S,
    p: &Product<'_>,
    row: &mut [f32],
    y: &mut [f32],
    f: impl Fn(S, &[u8], &Row<'_>) -> f32,
) {
    let xs = || p.x.chunks_exact(p.k.max(1));
    let rows = xs().len().max(1);
    let row_bytes = p.row_bytes.max(1);
    let mut ahead = p.w.chunks_exact(row_bytes).skip(AHEAD.div_ceil(row_bytes));
    for (w, y) in p.w.chunks_exact(row_bytes).zip(y.chunks_exact_mut(rows)) {
        if let Some(next) = ahead.next() {
            s.prefetch(next);
        }
        let mut decoded = false;
        for (i, (x, y)) in xs().zip(y).enumerate() {
            if let Some(x) = p.acts.and_then(|a| a.row(i)) {
                let n = f(s, w, &x);
                // A scale that is not finite makes the sum so.
                if n.is_finite() {
                    *y = n;
                    continue;
                }
            }
            if !decoded {
                crate::quant::decode(p.dtype, w, row);
                decoded = true;
            }
            let n = dot(s, x, &*row);
            *y = if n.is_finite() { n } else { dot_exact(row, x) };
        }
    }
}

/// Reads little-endian f32s.
#[inline(always)]
pub(crate) fn load(from: &[u8], to: &mut [f32]) {
    for (y, x) in to.iter_mut().zip(from.chunks_exact(4)) {
        *y = f32::get(x);
    }
}
