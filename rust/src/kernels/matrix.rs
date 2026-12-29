//! Fast paths of `matmul.v1`, and of `linear.v1` where the weights are
//! floats or are decoded to them. Those that stay quantized have theirs in
//! `quantized.rs` and `fast.rs`.
//!
//! The elements are those of `dense.rs`: each is one chain of fused
//! multiply-adds or, where there are too few rows for a panel to pay, the
//! sum of 64 lanes. Which of the two it is depends on the shapes alone, so
//! the bits are the same on every CPU and for any number of threads.

use super::composite::{sized, Tick};
use super::dense::{
    add_products, add_rows, dots, lay, turn, with_cells, Brain, Cells, Full, Half, Rows, WIDE,
};
use super::fast::dot_exact;
use super::walk::{broadcast_strides, Walk};
use crate::error::{bail, Result};
use crate::simd::{Job, Level, Row, Simd};
use crate::tensor::TensorRef;
use crate::DType;

/// The most rows of a panel. It then stays in the cache nearest to a core
/// while everything there is gets multiplied by it.
const DEEP: usize = 64;

/// Weights are made into panels for this many rows of activations or more.
const MANY: usize = 8;

/// Rows of the first matrix that a thread multiplies between two looks at
/// the clock.
const MOST: usize = 96;

/// How many elements ahead of those it multiplies by one row weights are
/// asked for, which takes longer than multiplying them.
const AHEAD: usize = 2048;

/// Fewer rows of the first matrix than this take the second as it is.
const FEW: usize = 4;

/// Working memory of a thread.
#[derive(Debug, Default)]
pub(crate) struct Own {
    panel: Vec<Row>,
    /// Rows of weights that were decoded, or of the first matrix.
    rows: Vec<f32>,
    y: Vec<f32>,
}

/// Rows of weights, and the rows of activations to multiply them by.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Weights<'a> {
    pub(crate) dtype: DType,
    /// Elements of a row.
    pub(crate) k: usize,
    /// The rows of weights, one after another, from the first to use to the
    /// last there is.
    pub(crate) w: &'a [u8],
    /// Bytes of each.
    pub(crate) row_bytes: usize,
    /// How many to use: at most [`WIDE`].
    pub(crate) count: usize,
    pub(crate) x: &'a [f32],
}

/// Whether products take weights of a dtype as they are.
fn is_cell(dt: DType) -> bool {
    matches!(dt, DType::F32 | DType::F16 | DType::BF16)
}

impl Weights<'_> {
    /// Grows a thread's memory to what [`Weights::multiply`] needs for
    /// weights of a dtype in rows of k.
    pub(crate) fn ready(dtype: DType, k: usize, own: &mut Own) -> Result<()> {
        let rows = if is_cell(dtype) { 1 } else { WIDE };
        let Some(n) = rows.checked_mul(k) else {
            bail!(Overflow, "linear: rows of {k} features");
        };
        sized(&mut own.panel, DEEP)?;
        sized(&mut own.rows, n)?;
        Ok(())
    }

    /// Sets y to the products: to [`WIDE`] elements for each row of
    /// activations, one for each row of weights and then any.
    pub(crate) fn multiply(&self, level: Level, own: &mut Own, y: &mut [f32]) -> Result<()> {
        Weights::ready(self.dtype, self.k, own)?;
        level.run(Multiply { p: self, own, y });
        Ok(())
    }
}

struct Multiply<'a, 'b> {
    p: &'b Weights<'a>,
    own: &'b mut Own,
    y: &'b mut [f32],
}

impl Job for Multiply<'_, '_> {
    type Out = ();

    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let Multiply { p, own, y } = self;
        let Own { panel, rows, .. } = own;
        let (k, row_bytes) = (p.k.max(1), p.row_bytes.max(1));
        if is_cell(p.dtype) {
            with_cells!(p.dtype, p.w, w => products(s, p, w, panel, y));
        } else {
            let w = p.w.chunks_exact(row_bytes).take(p.count);
            for (w, row) in w.zip(rows.chunks_exact_mut(k)) {
                crate::quant::decode(p.dtype, w, row);
            }
            products(s, p, &**rows, panel, y);
        }
        for (x, y) in p.x.chunks_exact(k).zip(y.chunks_exact_mut(WIDE)) {
            let y = y.get_mut(..p.count).unwrap_or(&mut []);
            if finite(s, y) {
                continue;
            }
            for (y, w) in y.iter_mut().zip(p.w.chunks_exact(row_bytes)) {
                if let (false, Some(row)) = (y.is_finite(), rows.get_mut(..k)) {
                    crate::quant::decode(p.dtype, w, row);
                    *y = dot_exact(row, x);
                }
            }
        }
    }
}

/// The products of [`Weights`], w being the first of its rows and on.
#[inline(always)]
fn products<S: Simd>(s: S, p: &Weights<'_>, w: impl Cells, panel: &mut [Row], y: &mut [f32]) {
    let (k, count) = (p.k.max(1), p.count);
    let rows = p.x.len() / k;
    if rows < MANY {
        let xs = p.x.chunks_exact(k).zip(y.chunks_exact_mut(WIDE));
        for (i, (x, y)) in xs.enumerate() {
            let y = y.get_mut(..count).unwrap_or(&mut []);
            for (j, y) in y.chunks_mut(4).enumerate() {
                let at = j * 4 * k;
                if i == 0 {
                    // Rows that others follow are asked for in time.
                    w.soon(s, at + AHEAD.next_multiple_of(4 * k), 4 * k);
                }
                dots(s, x, w, at, y);
            }
        }
        return;
    }
    for start in (0..k).step_by(DEEP) {
        let deep = DEEP.min(k - start);
        let panel = panel.get_mut(..deep).unwrap_or(&mut []);
        // They come from memory, and from as many places as there are rows,
        // which the CPU does not see by itself.
        for row in 0..count {
            w.soon(s, row * k + start + DEEP, DEEP);
        }
        turn(s, w, (start, k), count, panel);
        let rows = Rows {
            a: p.x.get(start..).unwrap_or(&[]),
            a_step: k,
            count: rows,
            y: &mut *y,
            y_step: WIDE,
        };
        add_products(s, rows, panel, 0..count, start == 0);
    }
}

/// Whether all of x is.
#[inline(always)]
fn finite<S: Simd>(s: S, x: &[f32]) -> bool {
    let (zero, mut all) = (s.splat(0.0), s.splat(0.0));
    let mut wide = x.chunks_exact(S::WIDTH);
    for x in &mut wide {
        if let Some(x) = s.wide(x) {
            // 0, or NaN if it is not.
            all = s.fuse(x, zero, all);
        }
    }
    let rest = wide.remainder().iter().all(|x| x.is_finite());
    rest && !s.sum(s.fold(&[all, zero])).is_nan()
}

/// `matmul.v1` of f32s. The shapes were checked: a is [..., M, K], b is
/// [..., K, N], and the batch axes broadcast to those of `shape`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Matmul<'a> {
    pub(crate) a: TensorRef<'a>,
    pub(crate) b: TensorRef<'a>,
    pub(crate) shape: &'a [usize],
}

impl Matmul<'_> {
    /// Grows a thread's memory to what [`Matmul::run`] needs for rows of k.
    pub(crate) fn ready(k: usize, own: &mut Own) -> Result<()> {
        let Some(n) = k.checked_mul(MOST) else {
            bail!(Overflow, "matmul: rows of {k} elements");
        };
        sized(&mut own.panel, DEEP)?;
        sized(&mut own.rows, n)?;
        sized(&mut own.y, MOST * WIDE)?;
        Ok(())
    }

    /// Computes rows of the product, from row `first` on: as many as `out`
    /// has.
    pub(crate) fn run(
        &self,
        first: usize,
        level: Level,
        own: &mut Own,
        out: &mut [u8],
        tick: Tick<'_>,
    ) -> Result<()> {
        let ([ba @ .., m, k], [bb @ .., _, n]) = (self.a.shape, self.b.shape) else {
            bail!(InvalidOp, "matmul: not matrices");
        };
        let (m, k, n) = (*m, *k, *n);
        let batch = self.shape.split_last_chunk::<2>().map_or(&[][..], |s| s.0);
        let (sa, sb) = (broadcast_strides(ba)?, broadcast_strides(bb)?);
        let w = Walk::new(batch, [&sa, &sb]);
        let (a, b) = (self.a.data.as_chunks().0, self.b.data.as_chunks().0);
        let mut out = out.as_chunks_mut::<4>().0;
        if k == 0 {
            out.fill([0; 4]);
            return Ok(());
        }
        Matmul::ready(k, own)?;
        let (mut skip, each) = (first / m.max(1), first % m.max(1));
        let mut start = each;
        for [oa, ob] in w.runs() {
            for i in 0..w.n {
                if skip > 0 {
                    skip -= 1;
                    continue;
                }
                let from_a = (oa + i * w.step[0]) * m * k;
                let from_b = (ob + i * w.step[1]) * k * n;
                let b = b.get(from_b..from_b + k * n).unwrap_or(&[]);
                while start < m {
                    let rows = MOST.min(m - start).min(out.len() / n.max(1));
                    if rows == 0 {
                        return Ok(());
                    }
                    tick()?;
                    let from = from_a + start * k;
                    let (now, rest) = std::mem::take(&mut out).split_at_mut(rows * n);
                    level.run(Block {
                        a: a.get(from..from + rows * k).unwrap_or(&[]),
                        b,
                        k,
                        n,
                        few: m < FEW,
                        own: &mut *own,
                        out: now,
                    });
                    out = rest;
                    start += rows;
                }
                start = 0;
            }
        }
        Ok(())
    }
}

/// Some rows of a matrix times all of another.
struct Block<'a> {
    a: &'a [[u8; 4]],
    b: &'a [[u8; 4]],
    k: usize,
    n: usize,
    /// Whether the rows are too few to make panels for them.
    few: bool,
    own: &'a mut Own,
    out: &'a mut [[u8; 4]],
}

impl Job for Block<'_> {
    type Out = ();

    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let (k, n, b) = (self.k, self.n, Full(self.b));
        let Own { panel, rows, y } = self.own;
        let Some(a) = rows.get_mut(..self.a.len()) else {
            return;
        };
        Full(self.a).copy(s, 0, a);
        let count = a.len() / k;
        for column in (0..n).step_by(WIDE) {
            let columns = WIDE.min(n - column);
            for start in (0..k).step_by(DEEP) {
                let deep = DEEP.min(k - start);
                let at = (start * n + column, n);
                if self.few && columns.is_multiple_of(16) {
                    for (a, y) in a.chunks_exact(k).zip(y.chunks_exact_mut(WIDE)) {
                        let y = y.get_mut(..columns).unwrap_or(&mut []);
                        if start == 0 {
                            y.fill(0.0);
                        }
                        add_rows(s, a.get(start..start + deep).unwrap_or(&[]), b, at, y);
                    }
                    continue;
                }
                let panel = panel.get_mut(..deep).unwrap_or(&mut []);
                lay(s, b, at, columns, panel);
                let rows = Rows {
                    a: a.get(start..).unwrap_or(&[]),
                    a_step: k,
                    count,
                    y: &mut *y,
                    y_step: WIDE,
                };
                add_products(s, rows, panel, 0..columns, start == 0);
            }
            let to = self.out.chunks_exact_mut(n);
            for ((a, y), to) in a.chunks_exact(k).zip(y.chunks_exact_mut(WIDE)).zip(to) {
                let y = y.get_mut(..columns).unwrap_or(&mut []);
                if !finite(s, y) {
                    for (j, y) in y.iter_mut().enumerate().filter(|(_, y)| !y.is_finite()) {
                        *y = column_exact(a, b, column + j, n);
                    }
                }
                give(
                    s,
                    y,
                    to.get_mut(column..column + columns).unwrap_or(&mut []),
                );
            }
        }
    }
}

/// The sum of `a * b` for a column of b, as [`dot_exact`] gives it.
#[cold]
fn column_exact(a: &[f32], b: Full<'_>, column: usize, n: usize) -> f32 {
    let products = a.iter().enumerate();
    let sum: f64 = products
        .map(|(i, a)| f64::from(a * b.one(i * n + column)))
        .sum();
    sum as f32
}

/// Copies x to little-endian f32s.
#[inline(always)]
pub(super) fn give<S: Simd>(s: S, x: &[f32], to: &mut [[u8; 4]]) {
    let (mut x, mut to) = (x.chunks_exact(S::WIDTH), to.chunks_exact_mut(S::WIDTH));
    for (x, to) in (&mut x).zip(&mut to) {
        if let Some(x) = s.wide(x) {
            s.put_le(x, to);
        }
    }
    for (x, to) in x.remainder().iter().zip(to.into_remainder()) {
        *to = x.to_le_bytes();
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::random::{bits, bytes, Rand};

    const TIMES: usize = if cfg!(debug_assertions) { 40 } else { 600 };

    /// The sum of products with elements of b `step` apart: one chain, or 64
    /// lanes of them. In the canonical order if that is not finite.
    fn sum(a: &[f32], b: &[f32], step: usize, chain: bool) -> u32 {
        let n = if chain { 1 } else { 64 };
        let mut lanes = [0f32; 64];
        for (i, a) in a.iter().enumerate() {
            lanes[i % n] = a.mul_add(b[i * step], lanes[i % n]);
        }
        for half in [32, 16, 8, 4, 2, 1] {
            for i in 0..half {
                lanes[i] += if chain { 0.0 } else { lanes[i + half] };
            }
        }
        if lanes[0].is_finite() {
            return bits(lanes[0]);
        }
        let products = a.iter().enumerate();
        let exact: f64 = products.map(|(i, a)| f64::from(a * b[i * step])).sum();
        bits(exact as f32)
    }

    /// Now and then a number that makes sums overflow, or is not finite.
    fn odd(r: &mut Rand, x: &mut [f32]) {
        for x in x {
            if r.once_in(300) {
                *x = [f32::NAN, f32::INFINITY, f32::MAX, -3e38][r.upto(4) - 1];
            }
        }
    }

    #[test]
    fn weights_multiply_in_order() {
        let mut r = Rand(0x1357_9BDF_2468_ACE1);
        let dtypes = [DType::F32, DType::F16, DType::BF16, DType::Q8_0];
        for case in 0..TIMES {
            let dtype = dtypes[case % 4];
            let k = match dtype {
                DType::Q8_0 => 32 * r.upto(5),
                _ => r.upto(150),
            };
            let (count, rows, more) = (r.upto(WIDE), r.upto(20), r.upto(3) - 1);
            let mut values = r.floats((count + more) * k);
            if dtype != DType::Q8_0 {
                odd(&mut r, &mut values);
            }
            let w: Vec<u8> = match dtype {
                DType::F16 => {
                    let w = values.iter().map(|x| crate::f32_to_f16(*x).to_le_bytes());
                    w.flatten().collect()
                }
                DType::BF16 => {
                    let w = values.iter().map(|x| crate::f32_to_bf16(*x).to_le_bytes());
                    w.flatten().collect()
                }
                DType::Q8_0 => {
                    let mut w = vec![0; values.len() / 32 * 34];
                    crate::quantize(dtype, &values, &mut w).unwrap();
                    w
                }
                _ => bytes(&values),
            };
            crate::dequantize(dtype, &w, &mut values).unwrap();
            let mut x = r.floats(rows * k);
            odd(&mut r, &mut x);
            let p = Weights {
                dtype,
                k,
                w: &w,
                row_bytes: w.len() / (count + more),
                count,
                x: &x,
            };
            let mut own = Own::default();
            for level in Level::all() {
                let mut y = vec![f32::NAN; rows * WIDE];
                p.multiply(level, &mut own, &mut y).unwrap();
                for (i, x) in x.chunks(k).enumerate() {
                    for (j, w) in values.chunks(k).take(count).enumerate() {
                        let want = sum(x, w, 1, rows >= MANY);
                        let what = format!("{level:?} {dtype}: {i} {j} of {rows} {count} by {k}");
                        assert_eq!(bits(y[i * WIDE + j]), want, "{what}");
                    }
                }
            }
        }
    }

    #[test]
    fn matrices_multiply_in_order_from_any_row() {
        let mut r = Rand(0x0F1E_2D3C_4B5A_6978);
        for _ in 0..TIMES {
            let most = if r.once_in(4) { 200 } else { 9 };
            let (m, k) = (r.upto(most), r.upto(140));
            let n = if r.once_in(2) {
                r.upto(150)
            } else {
                16 * r.upto(9)
            };
            // Batches that broadcast one way or the other, or both.
            let (p, q) = (r.upto(3), r.upto(3));
            let one = |r: &mut Rand, n: usize| if r.once_in(3) { 1 } else { n };
            let sa = [one(&mut r, p), one(&mut r, q), m, k];
            let sb = [one(&mut r, p), one(&mut r, q), k, n];
            let shape = [sa[0].max(sb[0]), sa[1].max(sb[1]), m, n];
            let mut a = r.floats(sa.iter().product());
            let mut b = r.floats(sb.iter().product());
            odd(&mut r, &mut a);
            odd(&mut r, &mut b);
            let mut want = vec![];
            for (i, j) in (0..shape[0]).flat_map(|i| (0..shape[1]).map(move |j| (i, j))) {
                let at = |s: &[usize; 4]| (i % s[0]) * s[1] + j % s[1];
                let (a, b) = (&a[at(&sa) * m * k..], &b[at(&sb) * k * n..]);
                for row in a.chunks(k).take(m) {
                    want.extend((0..n).map(|c| sum(row, &b[c..], n, true)));
                }
            }
            let (a, b) = (bytes(&a), bytes(&b));
            let tensor = |shape, data| TensorRef {
                dtype: DType::F32,
                shape,
                data,
            };
            let p = Matmul {
                a: tensor(&sa, &a),
                b: tensor(&sb, &b),
                shape: &shape,
            };
            let rows = want.len() / n;
            let first = r.upto(rows) - 1;
            let count = r.upto(rows - first);
            let mut own = Own::default();
            for level in Level::all() {
                for (first, count) in [(0, rows), (first, count)] {
                    let mut y = vec![0xAA; count * n * 4];
                    p.run(first, level, &mut own, &mut y, &|| Ok(())).unwrap();
                    let y = y.as_chunks().0.iter().map(|y| bits(f32::from_le_bytes(*y)));
                    assert!(
                        y.eq(want[first * n..][..count * n].iter().copied()),
                        "{level:?}: {count} rows from {first} of {sa:?} by {sb:?}"
                    );
                }
            }
        }
    }
}
