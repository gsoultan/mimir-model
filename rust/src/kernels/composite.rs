//! Kernels for the parts of standard-library composites that would be
//! wasteful to run as primitives: matrix products and convolutions, which
//! as primitives write out every product, running sums, and sorting, which
//! has no body.
//!
//! Each gives the bits that running the composite's canonical body
//! (spec/stdlib.md) on the kernels of this crate gives: products are
//! rounded to the computation dtype, summed in f64 in index order, and the
//! sum is rounded once.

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
    acts: fast::Acts,
}

/// `v` as `n` elements, grown if need be.
pub(super) fn sized<T: Clone + Default>(v: &mut Vec<T>, n: usize) -> Result<&mut [T]> {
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
/// `out`.
pub(crate) fn matmul(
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
        matmul_as(&sum, a, b, out, tick)
    }, else with_int!(a.dtype, T, U => {
        let sum = Sum {
            zero: 0,
            add: |s: T, a: T, b: T| s.wrapping_add(a.wrapping_mul(b)),
            done: |s| s,
        };
        matmul_as(&sum, a, b, out, tick)
    }, else bail!(InvalidOp, "matmul: unsupported dtype {}", a.dtype.name())))
}

fn matmul_as<T: Elem, A: Copy>(
    sum: &Sum<A, impl Fn(A, T, T) -> A, impl Fn(A) -> T>,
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
    for [oa, ob] in w.runs() {
        for i in 0..w.n {
            let from_a = (oa + i * w.step[0]) * m * k;
            let from_b = (ob + i * w.step[1]) * k * n;
            for (r, y) in (0..m).zip(&mut rows) {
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

/// The product of `linear.v1` in f32: x is an f32 [..., M, K] and w an
/// [N, K] of any dtype that decodes to f32. Rows of w are decoded a few at
/// a time, so a quantized weight is never held decoded.
pub(crate) fn linear(
    x: &TensorRef<'_>,
    w: &TensorRef<'_>,
    out: &mut TensorMut<'_>,
    scratch: &mut Scratch,
    tick: Tick<'_>,
) -> Result<()> {
    let (_, n, k) = matrix(w.shape)?;
    if out.data.is_empty() {
        return Ok(());
    }
    let lanes = LANES.min(n);
    let row_bytes = w.data.len() / n;
    let (row, tile) = match k.checked_mul(lanes + 1) {
        Some(size) => sized(&mut scratch.floats, size)?.split_at_mut(k),
        None => bail!(Overflow, "linear: {k} features"),
    };
    for first in (0..n).step_by(lanes) {
        let width = lanes.min(n - first);
        // The tile holds `width` rows of w, transposed.
        for lane in 0..width {
            let from = run(w.data, row_bytes, first + lane, 1);
            crate::dequantize(w.dtype, from, row)?;
            for (t, v) in tile.iter_mut().skip(lane).step_by(lanes).zip(row.iter()) {
                *t = *v;
            }
        }
        let xs = x.data.chunks_exact((k * 4).max(1));
        // With no features there are no rows of x to go by.
        let empty: &[u8] = &[];
        let xs = xs.chain(std::iter::repeat(empty).take(if k == 0 { usize::MAX } else { 0 }));
        for (x, y) in xs.zip(out.data.chunks_exact_mut(n * 4)) {
            tick()?;
            let mut acc = [0f64; LANES];
            for (x, t) in x.chunks_exact(4).zip(tile.chunks_exact(lanes)) {
                let x = f32::get(x);
                for (s, w) in acc.iter_mut().zip(t) {
                    *s += f64::from(x * *w);
                }
            }
            let y = run_mut(y, 4, first, width).chunks_exact_mut(4);
            for (y, s) in y.zip(acc) {
                (s as f32).put(y);
            }
        }
    }
    Ok(())
}

/// Rows of weights multiplied between two looks at the clock.
const PIECE: usize = 32;

/// As [`linear`], within the tolerance of `linear.v1` or, given the length
/// of activation blocks, of `dequant_matmul_a8`.
pub(crate) fn linear_fast(
    x: &TensorRef<'_>,
    w: &TensorRef<'_>,
    block: Option<usize>,
    level: Level,
    out: &mut TensorMut<'_>,
    scratch: &mut Scratch,
    tick: Tick<'_>,
) -> Result<()> {
    let (_, n, k) = matrix(w.shape)?;
    if out.data.is_empty() || k == 0 {
        out.data.fill(0);
        return Ok(());
    }
    let (elems, row_bytes) = (x.data.len() / 4, w.data.len() / n);
    let rows = elems / k;
    let Some(size) = PIECE
        .checked_mul(rows)
        .and_then(|n| n.checked_add(k)?.checked_add(elems))
    else {
        bail!(Overflow, "linear: {rows} rows");
    };
    let (row, rest) = sized(&mut scratch.floats, size)?.split_at_mut(k);
    let (xs, tile) = rest.split_at_mut(elems);
    fast::load(x.data, xs);
    let acts = match block.filter(|_| fast::has_bytes(w.dtype)) {
        Some(block) => {
            scratch.acts.set(level, xs, k, block)?;
            Some(&scratch.acts)
        }
        None => None,
    };
    for first in (0..n).step_by(PIECE) {
        tick()?;
        let width = PIECE.min(n - first);
        let p = fast::Product {
            dtype: w.dtype,
            k,
            row_bytes,
            w: w.data.get(first * row_bytes..).unwrap_or(&[]),
            x: xs,
            acts,
        };
        let Some(tile) = tile.get_mut(..width * rows) else {
            break;
        };
        level.run(fast::Multiply {
            p: &p,
            row,
            y: tile,
        });
        for (i, y) in out.data.chunks_exact_mut(n * 4).enumerate() {
            let y = run_mut(y, 4, first, width).chunks_exact_mut(4);
            for (y, s) in y.zip(tile.iter().skip(i).step_by(rows)) {
                s.put(y);
            }
        }
    }
    Ok(())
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

/// `conv2d.v1` without its bias, for f32 and f64.
pub(crate) fn conv2d(
    c: &Conv,
    x: &TensorRef<'_>,
    w: &TensorRef<'_>,
    out: &mut TensorMut<'_>,
    tick: Tick<'_>,
) -> Result<()> {
    with_float!(x.dtype, T => conv2d_as::<T>(c, x, w, out, tick),
        else bail!(InvalidOp, "conv2d: unsupported dtype {}", x.dtype.name()))
}

fn conv2d_as<T: Float>(
    c: &Conv,
    x: &TensorRef<'_>,
    w: &TensorRef<'_>,
    out: &mut TensorMut<'_>,
    tick: Tick<'_>,
) -> Result<()> {
    let (&[_, channels, h, wd], &[_, per, kh, kw], &[_, filters, _, wo]) =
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
    let plane = out.data.len() / (x.shape.first().copied().unwrap_or(1) * filters);
    let get = |b: &[u8], at: usize| T::get(run(b, T::SIZE, at, 1));
    for (nf, y) in out.data.chunks_exact_mut(plane).enumerate() {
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
