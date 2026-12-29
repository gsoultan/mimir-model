//! Fast paths (spec/stdlib.md section 1.2): composites computed directly
//! in f32, in an order that suits vector instructions, within the
//! composite's tolerance rather than to its body's exact bits.
//!
//! The results are still reproducible: the order of every sum is fixed by
//! the code, not by the CPU, and whether a multiply and an add are fused too,
//! so each CPU and any number of threads give the same bits. Here they never
//! are. In [`super::conv`], [`super::quantized`] and [`super::attention`]
//! they always are, with or without an instruction for it.

use super::composite::sized;
use super::walk::Elem;
use crate::error::Result;
use crate::simd::{Job, Level, Simd};
use crate::DType;

/// Rows of activations multiplied side by side.
const ABREAST: usize = 4;

/// Rows of activations rounded to 8 bits, as `dequant_matmul_a8` allows
/// (section 3.4): each block of 32 or 256 is integers `q` and a scale `d`
/// with `|x - d q| <= d / 2`, `d` being the block's largest magnitude over
/// 127.
///
/// Rows are kept in groups of `ABREAST`, and those left over in groups of
/// one. Of each group, the first run of 32 of each row comes first, then
/// the second of each, and so on. For the weights of a k-quant the runs are
/// of 256: they are [`Block`]s.
#[derive(Debug, Default)]
pub(crate) struct Acts {
    /// Runs of a row.
    runs: usize,
    /// Whether they are blocks.
    blocks_of_8: bool,
    /// Whether there is one scale for each 256.
    long: bool,
    /// i8s, and the scale of each run.
    q: Vec<[u8; 32]>,
    d: Vec<f32>,
    blocks: Vec<Block>,
    /// Whether each row could be rounded.
    ok: Vec<bool>,
}

/// 256 activations.
#[derive(Clone, Debug, Default)]
#[repr(C, align(64))]
struct Block {
    /// i8s, in 4 pairs of runs of 32.
    q: [[[u8; 32]; 2]; 4],
    /// The scale of each run, and the sums of its halves.
    d: [f32; 8],
    sums: [i16; 16],
}

/// A group of rows of [`Acts`].
#[derive(Clone, Copy, Debug)]
struct Group<'a> {
    q: &'a [[u8; 32]],
    d: &'a [f32],
    blocks: &'a [Block],
}

impl Acts {
    /// Rounds the rows of x, of k elements each, in blocks of `block`, to
    /// be multiplied by weights of dtype `w`. Rows with values that are not
    /// finite, or so large or small that the scales would not do, are left
    /// for the f32 product.
    pub(crate) fn set(
        &mut self,
        level: Level,
        x: &[f32],
        k: usize,
        block: usize,
        w: DType,
    ) -> Result<()> {
        let rows = x.len().checked_div(k).unwrap_or(0);
        let ok = sized(&mut self.ok, rows)?;
        ok.fill(false);
        self.blocks_of_8 = matches!(w, DType::Q4_K | DType::Q6_K);
        self.long = block == 256;
        let run = if self.blocks_of_8 { 256 } else { 32 };
        self.runs = k / run;
        if !(block == 32 || block == 256) || !k.is_multiple_of(block) || !k.is_multiple_of(run) {
            self.runs = 0;
            return Ok(());
        }
        let n = self.runs * rows;
        let (runs, blocks) = if self.blocks_of_8 { (0, n) } else { (n, 0) };
        let (q, d) = (sized(&mut self.q, runs)?, sized(&mut self.d, runs)?);
        let blocks = sized(&mut self.blocks, blocks)?;
        let grouped = rows / ABREAST * ABREAST;
        for (i, (x, ok)) in x.chunks_exact(k).zip(ok).enumerate() {
            let (lane, step) = match i < grouped {
                true => (i % ABREAST, ABREAST),
                false => (0, 1),
            };
            let first = (i - lane) * self.runs + lane;
            *ok = level.run(Round {
                x,
                block,
                q: q.get_mut(first..).unwrap_or(&mut []),
                d: d.get_mut(first..).unwrap_or(&mut []),
                blocks: blocks.get_mut(first..).unwrap_or(&mut []),
                step,
            });
        }
        Ok(())
    }

    /// The `n` rows from row `first` on, which are a group.
    fn group(&self, first: usize, n: usize) -> Option<Group<'_>> {
        let at = first * self.runs..(first + n) * self.runs;
        Some(if self.blocks_of_8 {
            Group {
                q: &[],
                d: &[],
                blocks: self.blocks.get(at)?,
            }
        } else {
            Group {
                q: self.q.get(at.clone())?,
                d: self.d.get(at)?,
                blocks: &[],
            }
        })
    }

    fn is_ok(&self, row: usize) -> bool {
        self.ok.get(row) == Some(&true)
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

/// Rounds a row of x (see [`Acts`]), or returns false. The runs or blocks
/// go to every `step`th place.
struct Round<'a> {
    x: &'a [f32],
    block: usize,
    q: &'a mut [[u8; 32]],
    d: &'a mut [f32],
    blocks: &'a mut [Block],
    step: usize,
}

impl Job for Round<'_> {
    type Out = bool;

    #[inline(always)]
    fn run<S: Simd>(self, _: S) -> bool {
        for (x, b) in arrays::<256, _>(self.x).zip(self.blocks.iter_mut().step_by(self.step)) {
            let q = b.q.as_flattened_mut();
            if !round(x, self.block, q.iter_mut().zip(&mut b.d)) {
                return false;
            }
            let halves = arrays::<16, _>(b.q.as_flattened().as_flattened());
            for (s, q) in b.sums.iter_mut().zip(halves) {
                *s = q.iter().map(|&q| i16::from(q as i8)).sum();
            }
        }
        let q = self.q.iter_mut().step_by(self.step);
        round(
            self.x,
            self.block,
            q.zip(self.d.iter_mut().step_by(self.step)),
        )
    }
}

/// Rounds x, in blocks of `block`, to runs of 32 with a scale each, for as
/// long as there are any.
#[inline(always)]
fn round<'a>(
    x: &[f32],
    block: usize,
    mut to: impl ExactSizeIterator<Item = (&'a mut [u8; 32], &'a mut f32)>,
) -> bool {
    // Added to a small number, it leaves the number rounded to nearest, ties
    // to even, in the low bits.
    const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23
    for x in x.chunks_exact(block) {
        if to.len() == 0 {
            break;
        }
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
        for (x, (q, d)) in arrays::<32, _>(x).zip(&mut to) {
            for (q, x) in q.iter_mut().zip(x) {
                *q = (x * inv + MAGIC).to_bits() as u8;
            }
            *d = most / 127.0;
        }
    }
    true
}

/// The products of a row of weights with a group of N rows of activations,
/// computed side by side: the weights are fetched and unpacked once, and
/// the CPU has other rows to work on while it waits for a sum. The result
/// for each row is the same whatever N. `LONG` says that activations have
/// one scale for each 256, and not for each 32.
trait Rows {
    fn dot<S: Simd, const N: usize, const LONG: bool>(s: S, w: &[u8], x: &Group<'_>) -> [f32; N];
}

/// q8_0: blocks of an f16 scale and 32 i8s.
struct Q8_0;
/// q4_0: blocks of an f16 scale and 32 values of 4 bits, less 8.
struct Q4_0;
/// q4_k (see `quant::q4_k`).
struct Q4K;
/// q6_k (see `quant::q6_k`).
struct Q6K;

impl Rows for Q8_0 {
    #[inline(always)]
    fn dot<S: Simd, const N: usize, const LONG: bool>(s: S, w: &[u8], x: &Group<'_>) -> [f32; N] {
        let mut acc = [s.splat(0.0); N];
        let x = arrays::<N, _>(x.q).zip(arrays::<N, _>(x.d));
        for (w, (q, d)) in arrays::<34, _>(w).zip(x) {
            if let ([a, b, ..], Some(w)) = (w, w.last_chunk()) {
                add_run(s, s.bytes(w), s.splat_half([*a, *b]), q, d, &mut acc);
            }
        }
        sums(s, acc)
    }
}

impl Rows for Q4_0 {
    #[inline(always)]
    fn dot<S: Simd, const N: usize, const LONG: bool>(s: S, w: &[u8], x: &Group<'_>) -> [f32; N] {
        let mut acc = [s.splat(0.0); N];
        let x = arrays::<N, _>(x.q).zip(arrays::<N, _>(x.d));
        for (w, (q, d)) in arrays::<18, _>(w).zip(x) {
            if let ([a, b, ..], Some(w)) = (w, w.last_chunk()) {
                add_run(s, s.nibbles(w), s.splat_half([*a, *b]), q, d, &mut acc);
            }
        }
        sums(s, acc)
    }
}

/// Adds the products of 32 i8s, of scale `by`, with a run of each row.
#[inline(always)]
fn add_run<S: Simd, const N: usize>(
    s: S,
    w: S::B,
    by: S::F,
    q: &[[u8; 32]; N],
    d: &[f32; N],
    acc: &mut [S::F; N],
) {
    for ((q, d), acc) in q.iter().zip(d).zip(acc) {
        let n = s.to_f(s.dot(w, s.bytes(q)));
        *acc = s.mul_add(n, s.mul(by, s.splat(*d)), *acc);
    }
}

#[inline(always)]
fn sums<S: Simd, const N: usize>(s: S, acc: [S::F; N]) -> [f32; N] {
    let mut y = [0.0; N];
    for (y, acc) in y.iter_mut().zip(acc) {
        *y = s.sum(acc);
    }
    y
}

/// The products of a k-quant's block with a block of each of N rows.
struct Products<'x, S: Simd, const N: usize, const LONG: bool> {
    s: S,
    /// The block's scale.
    by: S::F,
    x: &'x [Block; N],
    /// Sums whose activations have one scale: at most 256 * 127 * 63 * 127,
    /// below 2^28.
    n: [S::II; N],
}

impl<'x, S: Simd, const N: usize, const LONG: bool> Products<'x, S, N, LONG> {
    #[inline(always)]
    fn new(s: S, by: S::F, x: &'x [Block; N]) -> Self {
        let n = [s.pair_of_ints(); N];
        Products { s, by, x, n }
    }

    /// Adds those of pair `i` of runs, with a factor for each half of each.
    #[inline(always)]
    fn add(&mut self, i: usize, w: S::BB, by: &[i16; 4], acc: &mut [S::F; N]) {
        let s = self.s;
        for ((x, n), acc) in self.x.iter().zip(&mut self.n).zip(acc) {
            let Some(q) = x.q.get(i) else {
                return;
            };
            let q = s.pair(q);
            if LONG {
                *n = s.add_dot_by(*n, w, q, by);
                continue;
            }
            let p = s.halves(s.add_dot_by(s.pair_of_ints(), w, q, by));
            for (p, d) in p.into_iter().zip(x.d.iter().skip(2 * i)) {
                *acc = s.mul_add(s.to_f(p), s.mul(self.by, s.splat(*d)), *acc);
            }
        }
    }

    /// Ends the block. Its weights were taken for more than they are, by
    /// `more` in each half of a run, times `of`.
    #[inline(always)]
    fn end(self, more: &[i16; 16], of: S::F, acc: &mut [S::F; N]) {
        let s = self.s;
        for ((x, n), acc) in self.x.iter().zip(self.n).zip(acc) {
            let d = s.load(&x.d);
            if LONG {
                let [a, b] = s.halves(n);
                *acc = s.mul_add(s.to_f(s.add_i(a, b)), s.mul(self.by, d), *acc);
            }
            let low = s.to_f(s.madd(&x.sums, more));
            *acc = s.sub(*acc, s.mul(low, s.mul(of, d)));
        }
    }
}

impl Rows for Q4K {
    #[inline(always)]
    fn dot<S: Simd, const N: usize, const LONG: bool>(s: S, w: &[u8], x: &Group<'_>) -> [f32; N] {
        let mut acc = [s.splat(0.0); N];
        for (w, x) in arrays::<144, _>(w).zip(arrays::<N, _>(x.blocks)) {
            let ([a, b, c, e, ..], Some(w)) = (w, w.last_chunk::<140>()) else {
                continue;
            };
            let (Some(scales), Some(w)) = (w.first_chunk(), w.last_chunk::<128>()) else {
                continue;
            };
            let (by, mins) = crate::quant::scales_k4(scales);
            let by = s.twice(by);
            let mut all = Products::<S, N, LONG>::new(s, s.splat_half([*a, *b]), x);
            // The low halves of 32 bytes are a run and the high ones the next.
            let runs = arrays::<32, _>(w).zip(arrays::<4, _>(&by));
            for (i, (w, by)) in runs.enumerate() {
                let w = s.bytes(w);
                all.add(i, s.join(s.low(w), s.high(w)), by, &mut acc);
            }
            all.end(&s.twice(mins), s.splat_half([*c, *e]), &mut acc);
        }
        sums(s, acc)
    }
}

impl Rows for Q6K {
    #[inline(always)]
    fn dot<S: Simd, const N: usize, const LONG: bool>(s: S, w: &[u8], x: &Group<'_>) -> [f32; N] {
        let mut acc = [s.splat(0.0); N];
        for (w, x) in arrays::<210, _>(w).zip(arrays::<N, _>(x.blocks)) {
            let (lows, w) = w.split_at(128);
            let (highs, w) = w.split_at(64);
            let scale = s.splat_half(w.last_chunk().copied().unwrap_or([0; 2]));
            // The values are stored with 32 added.
            let (mut by, mut more) = ([0i16; 16], [0i16; 16]);
            for ((by, more), w) in by.iter_mut().zip(&mut more).zip(w) {
                *by = i16::from(*w as i8);
                *more = 32 * *by;
            }
            let mut all = Products::<S, N, LONG>::new(s, scale, x);
            let halves = arrays::<64, _>(lows).zip(arrays::<32, _>(highs));
            for (i, ((lows, highs), by)) in halves.zip(arrays::<8, _>(&by)).enumerate() {
                let (Some(l0), Some(l1)) = (lows.first_chunk(), lows.last_chunk()) else {
                    continue;
                };
                let (Some(by0), Some(by1)) = (by.first_chunk(), by.last_chunk()) else {
                    continue;
                };
                let (l0, l1, h) = (s.bytes(l0), s.bytes(l1), s.bytes(highs));
                let w = s.join(s.six::<0>(s.low(l0), h), s.six::<2>(s.low(l1), h));
                all.add(2 * i, w, by0, &mut acc);
                let w = s.join(s.six::<4>(s.high(l0), h), s.six::<6>(s.high(l1), h));
                all.add(2 * i + 1, w, by1, &mut acc);
            }
            all.end(&more, scale, &mut acc);
        }
        sums(s, acc)
    }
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
pub(super) fn dot_exact(a: &[f32], b: &[f32]) -> f32 {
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
            DType::Q8_0 => multiply::<S, Q8_0>(s, p, row, y),
            DType::Q4_0 => multiply::<S, Q4_0>(s, p, row, y),
            DType::Q4_K => multiply::<S, Q4K>(s, p, row, y),
            DType::Q6_K => multiply::<S, Q6K>(s, p, row, y),
            // Never with rounded activations.
            _ => multiply::<S, Q8_0>(s, p, row, y),
        }
    }
}

/// How far ahead weights are asked for, which takes about twice as long as
/// multiplying them when they come from memory.
const AHEAD: usize = 4096;

#[inline(always)]
fn multiply<S: Simd, R: Rows>(s: S, p: &Product<'_>, row: &mut [f32], y: &mut [f32]) {
    let xs = || p.x.chunks_exact(p.k.max(1));
    let rows = xs().len().max(1);
    let row_bytes = p.row_bytes.max(1);
    let mut ahead = p.w.chunks_exact(row_bytes).skip(AHEAD.div_ceil(row_bytes));
    for (w, y) in p.w.chunks_exact(row_bytes).zip(y.chunks_exact_mut(rows)) {
        if let Some(next) = ahead.next() {
            s.prefetch(next);
        }
        // Whether any product is still to be made, or made again because it
        // is not finite, as it is if one of the scales is not.
        let mut left = p.acts.is_none();
        if let Some(acts) = p.acts {
            let mut fours = y.chunks_exact_mut(ABREAST);
            let mut i = 0;
            for y in &mut fours {
                left |= several::<S, R, ABREAST>(s, w, acts, i, y);
                i += ABREAST;
            }
            for y in fours.into_remainder().chunks_exact_mut(1) {
                left |= several::<S, R, 1>(s, w, acts, i, y);
                i += 1;
            }
        }
        if !left {
            continue;
        }
        crate::quant::decode(p.dtype, w, row);
        for (x, y) in xs().zip(y) {
            if p.acts.is_some() && y.is_finite() {
                continue;
            }
            let n = dot(s, x, &*row);
            *y = if n.is_finite() { n } else { dot_exact(row, x) };
        }
    }
}

/// Products with the N rows of activations from row `first` on: NaN for
/// those that were not rounded. Returns whether any is not finite.
#[inline(always)]
fn several<S: Simd, R: Rows, const N: usize>(
    s: S,
    w: &[u8],
    acts: &Acts,
    first: usize,
    y: &mut [f32],
) -> bool {
    let Some(x) = acts.group(first, N) else {
        y.fill(f32::NAN);
        return true;
    };
    let all = match acts.long {
        true => R::dot::<S, N, true>(s, w, &x),
        false => R::dot::<S, N, false>(s, w, &x),
    };
    let mut missing = false;
    for (i, (y, n)) in y.iter_mut().zip(all).enumerate() {
        *y = if acts.is_ok(first + i) { n } else { f32::NAN };
        missing |= !y.is_finite();
    }
    missing
}

/// Reads little-endian f32s.
#[inline(always)]
pub(crate) fn load(from: &[u8], to: &mut [f32]) {
    for (y, x) in to.iter_mut().zip(from.chunks_exact(4)) {
        *y = f32::get(x);
    }
}
