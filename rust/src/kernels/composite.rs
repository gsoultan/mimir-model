//! Kernels for the parts of standard-library composites that would be
//! wasteful to run as primitives: matrix products and convolutions, which
//! as primitives write out every product, running sums, and sorting, which
//! has no body.
//!
//! Each gives the bits that running the composite's canonical body
//! (spec/stdlib.md) on the kernels of this crate gives: products are
//! rounded to the computation dtype, summed in f64 in index order, and the
//! sum is rounded once.

use super::conv;
use super::elementwise::{with_float, with_int};
use super::fast;
use super::movement;
use super::walk::{broadcast_strides, run, run_mut, Bf16, Elem, Float, Walk, F16};
use crate::error::{bail, Result};
use crate::simd::Level;
use crate::tensor::{TensorMut, TensorRef};
use crate::DType;

/// Output elements computed side by side.
const LANES: usize = 64;

/// Called between pieces of a long kernel; an error ends it.
pub(crate) type Tick<'t> = &'t dyn Fn() -> Result<()>;

/// Working memory of the kernels, kept from run to run.
#[derive(Debug, Default)]
pub(crate) struct Scratch {
    pub(crate) floats: Vec<f32>,
    keys: Vec<(u64, usize)>,
    pub(crate) acts: Activations,
    pub(crate) conv: conv::Own,
}

/// The activations of a [`Linear`], as its fast paths take them.
#[derive(Debug, Default)]
pub(crate) struct Activations {
    x: Vec<f32>,
    /// The same rounded to 8 bits, if they are.
    round: fast::Acts,
}

/// `v` as `n` elements, grown if need be.
pub(crate) fn sized<T: Clone + Default>(v: &mut Vec<T>, n: usize) -> Result<&mut [T]> {
    if v.len() < n {
        if v.try_reserve_exact(n - v.len()).is_err() {
            bail!(OverBudget, "cannot allocate {n} elements of working memory");
        }
        v.resize(n, T::default());
    }
    Ok(v.get_mut(..n).unwrap_or(&mut []))
}

/// Splits a shape into the axes before the last two, and those two.
fn matrix(shape: &[usize]) -> Result<(&[usize], usize, usize)> {
    match shape {
        [batch @ .., m, n] => Ok((batch, *m, *n)),
        _ => bail!(InvalidOp, "{shape:?} is not a matrix"),
    }
}

/// How products are formed and summed in an accumulator of type A.
struct Sum<A, M, D> {
    zero: A,
    add: M,
    done: D,
}

/// `matmul.v1` in the computation dtype. The shapes were checked: a is
/// [..., M, K], b is [..., K, N], and the batch axes broadcast to those of
/// `out`, whose data may be only some of its rows, from row `first` on.
pub(crate) fn matmul(
    first: usize,
    a: &TensorRef<'_>,
    b: &TensorRef<'_>,
    out: &mut TensorMut<'_>,
    tick: Tick<'_>,
) -> Result<()> {
    with_float!(a.dtype, T => {
        let sum = Sum {
            zero: 0.0f64,
            add: |s: f64, a: T, b: T| s + T::narrow(a.wide() * b.wide()).f64(),
            done: T::from_f64,
        };
        matmul_as(&sum, first, a, b, out, tick)
    }, else with_int!(a.dtype, T, U => {
        let sum = Sum {
            zero: 0,
            add: |s: T, a: T, b: T| s.wrapping_add(a.wrapping_mul(b)),
            done: |s| s,
        };
        matmul_as(&sum, first, a, b, out, tick)
    }, else bail!(InvalidOp, "matmul: unsupported dtype {}", a.dtype.name())))
}

fn matmul_as<T: Elem, A: Copy>(
    sum: &Sum<A, impl Fn(A, T, T) -> A, impl Fn(A) -> T>,
    first: usize,
    a: &TensorRef<'_>,
    b: &TensorRef<'_>,
    out: &mut TensorMut<'_>,
    tick: Tick<'_>,
) -> Result<()> {
    let ((ba, m, k), (bb, _, n)) = (matrix(a.shape)?, matrix(b.shape)?);
    let (batch, ..) = matrix(out.shape)?;
    if out.data.is_empty() {
        return Ok(());
    }
    let (sa, sb) = (broadcast_strides(ba)?, broadcast_strides(bb)?);
    let w = Walk::new(batch, [&sa, &sb]);
    let mut rows = out.data.chunks_exact_mut(n * T::SIZE);
    // Rows still to pass over.
    let mut skip = first;
    for [oa, ob] in w.runs() {
        for i in 0..w.n {
            if skip >= m {
                skip -= m;
                continue;
            }
            if rows.len() == 0 {
                return Ok(());
            }
            let start = std::mem::take(&mut skip);
            let from_a = (oa + i * w.step[0]) * m * k;
            let from_b = (ob + i * w.step[1]) * k * n;
            for (r, y) in (start..m).zip(&mut rows) {
                tick()?;
                let x = run(a.data, T::SIZE, from_a + r * k, k);
                for (p, y) in y.chunks_mut(LANES * T::SIZE).enumerate() {
                    let (at, width) = (from_b + p * LANES, y.len() / T::SIZE);
                    let mut acc = [sum.zero; LANES];
                    for (j, x) in x.chunks_exact(T::SIZE).enumerate() {
                        let x = T::get(x);
                        let row = run(b.data, T::SIZE, at + j * n, width);
                        for (s, b) in acc.iter_mut().zip(row.chunks_exact(T::SIZE)) {
                            *s = (sum.add)(*s, x, T::get(b));
                        }
                    }
                    for (y, s) in y.chunks_exact_mut(T::SIZE).zip(acc) {
                        (sum.done)(s).put(y);
                    }
                }
            }
        }
    }
    Ok(())
}

/// The product of `linear.v1`: x is an f32 [..., M, K] and w an [N, K] of
/// any dtype that decodes to f32. Rows of w are decoded a few at a time, so
/// a quantized weight is never held decoded.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Linear {
    pub(crate) n: usize,
    pub(crate) k: usize,
    /// Rows of x.
    pub(crate) rows: usize,
    /// How far from the exact result it may be.
    pub(crate) tolerance: Tolerance,
}

/// How a [`Linear`] may be computed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Tolerance {
    /// Only the bits of the canonical body will do.
    Exact,
    /// Within the tolerance of `linear.v1`.
    Close,
    /// Within that of `dequant_matmul_a8`, whose activations are rounded in
    /// blocks of this many.
    Rounded(usize),
}

/// The rows of w multiplied between two looks at the clock.
pub(crate) const PIECE: usize = LANES;

impl Linear {
    pub(crate) fn new(x: &[usize], w: &[usize], tolerance: Tolerance) -> Result<Linear> {
        let (_, n, k) = matrix(w)?;
        let rows = x
            .iter()
            .rev()
            .skip(1)
            .fold(1usize, |a, n| a.wrapping_mul(*n));
        Ok(Linear {
            n,
            k,
            rows,
            tolerance: match tolerance {
                // A sum of nothing.
                _ if k == 0 => Tolerance::Exact,
                t => t,
            },
        })
    }

    /// Computes all of it.
    pub(crate) fn run(
        &self,
        [x, w]: [&TensorRef<'_>; 2],
        level: Level,
        out: &mut TensorMut<'_>,
        scratch: &mut Scratch,
        tick: Tick<'_>,
    ) -> Result<()> {
        if out.data.is_empty() {
            return Ok(());
        }
        self.prepare([x, w], level, &mut scratch.acts)?;
        for first in (0..self.n).step_by(PIECE) {
            let rows = (first, PIECE.min(self.n - first));
            let y = self.part(
                rows,
                [x, w],
                &scratch.acts,
                level,
                &mut scratch.floats,
                tick,
            )?;
            self.put(rows, y, out.data);
        }
        Ok(())
    }

    /// Readies the activations for [`Linear::part`].
    pub(crate) fn prepare(
        &self,
        [x, w]: [&TensorRef<'_>; 2],
        level: Level,
        to: &mut Activations,
    ) -> Result<()> {
        if self.tolerance == Tolerance::Exact {
            return Ok(());
        }
        let xs = sized(&mut to.x, x.data.len() / 4)?;
        fast::load(x.data, xs);
        match self.tolerance {
            Tolerance::Rounded(block) if fast::has_bytes(w.dtype) => {
                to.round.set(level, xs, self.k, block, w.dtype)
            }
            _ => Ok(()),
        }
    }

    /// The f32s that [`Linear::part`] needs for `count` rows.
    pub(crate) fn room(&self, count: usize) -> Result<usize> {
        let (k, rows) = (self.k, self.rows);
        let tiles = match self.tolerance {
            Tolerance::Exact => 1 + LANES,
            _ => 1,
        };
        let size = count.checked_mul(rows);
        match size.and_then(|n| k.checked_mul(tiles)?.checked_add(n)) {
            Some(n) => Ok(n),
            None => bail!(Overflow, "linear: {rows} rows of {k} features"),
        }
    }

    /// The products with rows `first..first + count` of w: a row of them
    /// for each, with an element for each row of x.
    pub(crate) fn part<'f>(
        &self,
        (first, count): (usize, usize),
        [x, w]: [&TensorRef<'_>; 2],
        acts: &Activations,
        level: Level,
        floats: &'f mut Vec<f32>,
        tick: Tick<'_>,
    ) -> Result<&'f [f32]> {
        let (k, rows) = (self.k, self.rows);
        let exact = self.tolerance == Tolerance::Exact;
        let floats = sized(floats, self.room(count)?)?;
        let (y, rest) = floats.split_at_mut(count * rows);
        let (row, tile) = rest.split_at_mut(k);
        let row_bytes = w.data.len() / self.n.max(1);
        for (i, y) in y.chunks_mut((PIECE * rows).max(1)).enumerate() {
            tick()?;
            let first = first + i * PIECE;
            if exact {
                self.exact(first, [x, w], row, tile, y, tick)?;
                continue;
            }
            let p = fast::Product {
                dtype: w.dtype,
                k,
                row_bytes,
                w: w.data.get(first * row_bytes..).unwrap_or(&[]),
                x: acts.x.get(..k * rows).unwrap_or(&[]),
                acts: match self.tolerance {
                    Tolerance::Rounded(_) if fast::has_bytes(w.dtype) => Some(&acts.round),
                    _ => None,
                },
            };
            level.run(fast::Multiply { p: &p, row, y });
        }
        Ok(y)
    }

    /// At most `LANES` rows of products as the canonical body forms them.
    fn exact(
        &self,
        first: usize,
        [x, w]: [&TensorRef<'_>; 2],
        row: &mut [f32],
        tile: &mut [f32],
        y: &mut [f32],
        tick: Tick<'_>,
    ) -> Result<()> {
        let row_bytes = w.data.len() / self.n.max(1);
        let width = y.len() / self.rows.max(1);
        // The tile holds `width` rows of w, transposed.
        for lane in 0..width {
            let from = run(w.data, row_bytes, first + lane, 1);
            crate::dequantize(w.dtype, from, row)?;
            for (t, v) in tile.iter_mut().skip(lane).step_by(LANES).zip(row.iter()) {
                *t = *v;
            }
        }
        for i in 0..self.rows {
            tick()?;
            let x = run(x.data, 4, i * self.k, self.k);
            let mut acc = [0f64; LANES];
            for (x, t) in x.chunks_exact(4).zip(tile.chunks_exact(LANES)) {
                let x = f32::get(x);
                for (s, w) in acc.iter_mut().zip(t) {
                    *s += f64::from(x * *w);
                }
            }
            for (y, s) in y.iter_mut().skip(i).step_by(self.rows).zip(acc) {
                *y = s as f32;
            }
        }
        Ok(())
    }

    /// Puts what [`Linear::part`] gave where it belongs.
    pub(crate) fn put(&self, (first, count): (usize, usize), from: &[f32], out: &mut [u8]) {
        let rows = self.rows.max(1);
        for (i, y) in out.chunks_exact_mut(self.n.max(1) * 4).enumerate() {
            let y = run_mut(y, 4, first, count).chunks_exact_mut(4);
            for (y, s) in y.zip(from.iter().skip(i).step_by(rows)) {
                s.put(y);
            }
        }
    }
}

/// The rows of a table that `ids` names, decoded to the output's dtype;
/// zeros for an id out of range.
pub(crate) fn decode_rows(
    table: &TensorRef<'_>,
    ids: &TensorRef<'_>,
    out: &mut TensorMut<'_>,
) -> Result<()> {
    let (_, rows, width) = matrix(table.shape)?;
    if out.data.is_empty() {
        return Ok(());
    }
    let row_bytes = table.data.len().checked_div(rows).unwrap_or(0);
    let each = out.dtype.block_bytes() as usize * width;
    for (id, y) in movement::indices(ids).zip(out.data.chunks_exact_mut(each)) {
        match id.filter(|i| *i < rows) {
            Some(i) => {
                let row = TensorRef {
                    dtype: table.dtype,
                    shape: &[width],
                    data: run(table.data, row_bytes, i, 1),
                };
                movement::dequantize(&row, out.dtype, y)?;
            }
            None => y.fill(0),
        }
    }
    Ok(())
}

/// The shape of a `conv2d.v1`, checked.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Conv {
    pub(crate) groups: usize,
    pub(crate) strides: [usize; 2],
    pub(crate) dilations: [usize; 2],
    /// Padding above and to the left.
    pub(crate) before: [usize; 2],
}

/// `conv2d.v1` without its bias, for f32 and f64. The data of `out` may be
/// only some of its planes, from plane `first` on.
pub(crate) fn conv2d(
    c: &Conv,
    first: usize,
    x: &TensorRef<'_>,
    w: &TensorRef<'_>,
    out: &mut TensorMut<'_>,
    tick: Tick<'_>,
) -> Result<()> {
    with_float!(x.dtype, T => conv2d_as::<T>(c, first, x, w, out, tick),
        else bail!(InvalidOp, "conv2d: unsupported dtype {}", x.dtype.name()))
}

fn conv2d_as<T: Float>(
    c: &Conv,
    first: usize,
    x: &TensorRef<'_>,
    w: &TensorRef<'_>,
    out: &mut TensorMut<'_>,
    tick: Tick<'_>,
) -> Result<()> {
    let (&[_, channels, h, wd], &[_, per, kh, kw], &[_, filters, ho, wo]) =
        (x.shape, w.shape, out.shape)
    else {
        bail!(InvalidOp, "conv2d: operands are not of rank 4");
    };
    if out.data.is_empty() {
        return Ok(());
    }
    if per == 0 {
        out.data.fill(0); // a sum of nothing
        return Ok(());
    }
    let zero = T::from_f64(0.0);
    let per_group = filters / c.groups.max(1);
    let get = |b: &[u8], at: usize| T::get(run(b, T::SIZE, at, 1));
    let planes = out.data.chunks_exact_mut(ho * wo * T::SIZE);
    for (nf, y) in (first..).zip(planes) {
        let (n, f) = (nf / filters, nf % filters);
        let from = (n * channels + f / per_group.max(1) * per) * h * wd;
        for (row, y) in y.chunks_exact_mut(wo * T::SIZE).enumerate() {
            tick()?;
            for i in 0..kh {
                // The input row, unless it is padding.
                let iy = (i * c.dilations[0] + row * c.strides[0])
                    .checked_sub(c.before[0])
                    .filter(|iy| *iy < h);
                for j in 0..kw {
                    for (p, y) in y.chunks_mut(LANES * T::SIZE).enumerate() {
                        let width = y.len() / T::SIZE;
                        // Lane l reads column at + l * stride - before.
                        let at = j * c.dilations[1] + p * LANES * c.strides[1];
                        let lo = c.before[1].saturating_sub(at).div_ceil(c.strides[1]);
                        let hi = (wd + c.before[1])
                            .saturating_sub(at)
                            .div_ceil(c.strides[1])
                            .min(width);
                        let (lo, hi) = if iy.is_some() {
                            (lo.min(hi), hi)
                        } else {
                            (0, 0)
                        };
                        let mut acc = [0f64; LANES];
                        for ch in 0..per {
                            let k = get(w.data, ((f * per + ch) * kh + i) * kw + j);
                            let mul = |x: T| T::narrow(x.wide() * k.wide()).f64();
                            let start = from + (ch * h + iy.unwrap_or(0)) * wd;
                            let pad = mul(zero);
                            let (left, rest) = acc.split_at_mut(lo);
                            let (mid, right) = rest.split_at_mut(hi - lo);
                            for s in left.iter_mut().chain(right) {
                                *s += pad;
                            }
                            if mid.is_empty() {
                                continue;
                            }
                            let first = start + at + lo * c.strides[1] - c.before[1];
                            if c.strides[1] == 1 {
                                let xs = run(x.data, T::SIZE, first, mid.len());
                                for (s, x) in mid.iter_mut().zip(xs.chunks_exact(T::SIZE)) {
                                    *s += mul(T::get(x));
                                }
                            } else {
                                for (l, s) in mid.iter_mut().enumerate() {
                                    *s += mul(get(x.data, first + l * c.strides[1]));
                                }
                            }
                        }
                        for (y, s) in y.chunks_exact_mut(T::SIZE).zip(acc) {
                            let t = T::from_f64(s);
                            if i == 0 && j == 0 {
                                t.put(y);
                            } else {
                                T::narrow(T::get(y).wide() + t.wide()).put(y);
                            }
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// The outer repetitions, length and inner size of an axis.
fn around(shape: &[usize], axis: usize) -> (usize, usize, usize) {
    let size = |s: &[usize]| s.iter().fold(1usize, |a, &n| a.wrapping_mul(n));
    (
        size(shape.get(..axis).unwrap_or(&[])),
        shape.get(axis).copied().unwrap_or(0),
        size(shape.get(axis + 1..).unwrap_or(&[])),
    )
}

/// `cumsum.v1` in the computation dtype.
pub(crate) fn cumsum(
    x: &TensorRef<'_>,
    axis: usize,
    exclusive: bool,
    reverse: bool,
    out: &mut TensorMut<'_>,
) -> Result<()> {
    if out.data.is_empty() {
        return Ok(());
    }
    let (_, n, inner) = around(x.shape, axis);
    with_float!(x.dtype, T => {
        let add = |a: T, b: T| T::narrow(a.wide() + b.wide());
        cumsum_as(x.data, n, inner, exclusive, reverse, out.data, T::from_f64(0.0), add);
        Ok(())
    }, else with_int!(x.dtype, T, U => {
        let add = |a: T, b: T| a.wrapping_add(b);
        cumsum_as(x.data, n, inner, exclusive, reverse, out.data, 0, add);
        Ok(())
    }, else bail!(InvalidOp, "cumsum: unsupported dtype {}", x.dtype.name())))
}

#[allow(clippy::too_many_arguments)]
fn cumsum_as<T: Elem>(
    x: &[u8],
    n: usize,
    inner: usize,
    exclusive: bool,
    reverse: bool,
    out: &mut [u8],
    zero: T,
    add: impl Fn(T, T) -> T,
) {
    let size = T::SIZE;
    let block = n * inner * size;
    for (x, y) in x.chunks_exact(block).zip(out.chunks_exact_mut(block)) {
        for col in 0..inner {
            let mut acc = zero;
            for i in 0..n {
                let at = if reverse { n - 1 - i } else { i } * inner + col;
                let next = add(acc, T::get(run(x, size, at, 1)));
                (if exclusive { acc } else { next }).put(run_mut(y, size, at, 1));
                acc = next;
            }
        }
    }
}

/// Element `i` as a key that sorts as spec/stdlib.md section 7 orders the
/// elements: integers by value; floats with -0 equal to +0 and every NaN
/// equal, above +inf.
fn sort_key(dt: DType, data: &[u8], i: usize) -> u64 {
    let float = |v: f64| {
        if v.is_nan() {
            return u64::MAX;
        }
        // Adding 0 turns -0 into +0.
        let b = (v + 0.0).to_bits();
        if b >> 63 == 1 {
            !b
        } else {
            b | 1 << 63
        }
    };
    let f8 = |f: fn(u8) -> f32| float(f64::from(f(u8::get(run(data, 1, i, 1)))));
    with_float!(dt, T => float(T::get(run(data, T::SIZE, i, 1)).f64()),
    else with_int!(dt, T, U => {
        // The offset maps the type's range to 0.. in order.
        i128::from(T::get(run(data, T::SIZE, i, 1))).wrapping_sub(i128::from(T::MIN)) as u64
    }, else if dt == DType::F8_E4M3 {
        f8(crate::f8_e4m3_to_f32)
    } else {
        f8(crate::f8_e5m2_to_f32)
    }))
}

/// Whether [`sort`] orders elements of a dtype.
pub(crate) fn sortable(dt: DType) -> bool {
    !dt.is_block() && dt != DType::BOOL
}

/// The first `k` indices along `axis` of the stable sort of x, and their
/// elements when `values` is given: `top_k.v1` and `argsort.v1`.
pub(crate) fn sort(
    x: &TensorRef<'_>,
    axis: usize,
    k: usize,
    descending: bool,
    mut values: Option<&mut [u8]>,
    order: &mut [u8],
    scratch: &mut Scratch,
) -> Result<()> {
    if order.is_empty() {
        return Ok(());
    }
    let (outer, n, inner) = around(x.shape, axis);
    let size = x.dtype.block_bytes() as usize;
    let keys = sized(&mut scratch.keys, n)?;
    for o in 0..outer {
        for col in 0..inner {
            let at = |i: usize| (o * n + i) * inner + col;
            for (i, slot) in keys.iter_mut().enumerate() {
                let key = sort_key(x.dtype, x.data, at(i));
                *slot = (if descending { !key } else { key }, i);
            }
            // The index breaks ties, so this is the stable order.
            if k < n {
                keys.select_nth_unstable(k);
            }
            let first = keys.get_mut(..k).unwrap_or(&mut []);
            first.sort_unstable();
            for (t, (_, i)) in first.iter().enumerate() {
                let to = (o * k + t) * inner + col;
                (*i as i64).put(run_mut(order, 8, to, 1));
                if let Some(v) = values.as_deref_mut() {
                    let v = run_mut(v, size, to, 1);
                    let from = run(x.data, size, at(*i), 1);
                    if v.len() == from.len() {
                        v.copy_from_slice(from);
                    }
                }
            }
        }
    }
    Ok(())
}

/// The mask of a causal attention over [1, 1, Tq, Tk]: query i sees key j
/// when j <= i + (Tk - Tq).
pub(crate) fn causal(out: &mut TensorMut<'_>) {
    let &[.., tq, tk] = out.shape else {
        return;
    };
    for (i, row) in out.data.chunks_exact_mut(tk.max(1)).enumerate() {
        for (j, y) in row.iter_mut().enumerate() {
            *y = u8::from(j + tq <= i + tk);
        }
    }
}

/// The frequencies of `rope.v2`: each of `freqs` divided by its factor.
pub(crate) fn divide_freqs(
    freqs: &[f64],
    factors: &TensorRef<'_>,
    out: &mut TensorMut<'_>,
) -> Result<()> {
    let to = out.dtype;
    with_float!(factors.dtype, F => {
        let factors = factors.data.chunks_exact(F::SIZE);
        with_float!(to, T => {
            let ys = out.data.chunks_exact_mut(T::SIZE);
            for ((y, f), d) in ys.zip(freqs).zip(factors) {
                T::from_f64(f / F::get(d).f64()).put(y);
            }
            Ok(())
        }, else bail!(InvalidOp, "rope: unsupported dtype {}", to.name()))
    }, else bail!(InvalidOp, "rope: unsupported dtype {}", factors.dtype.name()))
}
