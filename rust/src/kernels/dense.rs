//! Products of dense matrices, in f32.
//!
//! There are two kinds. An element of [`add_products`] and of [`add_rows`]
//! is one chain of fused multiply-adds, in the order of the index that is
//! summed over. One of [`dots`] is summed in 64 lanes, each such a chain,
//! which are then added. Either way the error is at most `K u sum |a b|`,
//! which the tolerances of `linear.v1` and `attention.v1` allow
//! (spec/stdlib.md), and the order does not depend on how the work is
//! divided nor on how many elements are computed side by side, so neither
//! do the bits.
//!
//! [`add_products`] takes the second matrix in panels of 64 columns, turned
//! or not, in f32 and in the order in which it is read. That is worth its
//! cost if there are a few rows to multiply it by.

use crate::simd::{Job, Row, Simd};
use crate::{bf16_to_f32, f16_to_f32};
use std::ops::Range;

/// Numbers that are read as f32s. A trait and not closures, since only
/// functions can be made to compile for the instructions of their caller.
pub(super) trait Cells: Copy {
    /// The n from `at` on, if there are as many.
    fn run(self, at: usize, n: usize) -> Option<Self>;
    /// As many as a wide vector has, from `at` on, if there are as many.
    fn wide<S: Simd>(self, s: S, at: usize) -> Option<S::W>;
    /// One of them; 0 if there is none.
    fn one(self, at: usize) -> f32;
    /// Asks for the n from `at` on, which are needed soon, if there are as
    /// many.
    fn soon<S: Simd>(self, s: S, at: usize, n: usize);

    /// Copies those from `at` on.
    #[inline(always)]
    fn copy<S: Simd>(self, s: S, mut at: usize, to: &mut [f32]) {
        let mut wide = to.chunks_exact_mut(S::WIDTH);
        for to in &mut wide {
            if let Some(x) = self.wide(s, at) {
                s.put(x, to);
            }
            at += S::WIDTH;
        }
        for to in wide.into_remainder() {
            *to = self.one(at);
            at += 1;
        }
    }
}

impl Cells for &[f32] {
    #[inline(always)]
    fn run(self, at: usize, n: usize) -> Option<Self> {
        self.get(at..at + n)
    }

    /// Does nothing: these were just decoded, or copied.
    #[inline(always)]
    fn soon<S: Simd>(self, _: S, _: usize, _: usize) {}

    #[inline(always)]
    fn wide<S: Simd>(self, s: S, at: usize) -> Option<S::W> {
        s.wide(self.get(at..)?)
    }

    #[inline(always)]
    fn one(self, at: usize) -> f32 {
        self.get(at).copied().unwrap_or(0.0)
    }
}

/// Little-endian f32s.
#[derive(Clone, Copy, Debug)]
pub(super) struct Full<'a>(pub(super) &'a [[u8; 4]]);

/// Little-endian f16s.
#[derive(Clone, Copy, Debug)]
pub(super) struct Half<'a>(pub(super) &'a [[u8; 2]]);

/// Little-endian bf16s.
#[derive(Clone, Copy, Debug)]
pub(super) struct Brain<'a>(pub(super) &'a [[u8; 2]]);

impl Cells for Full<'_> {
    #[inline(always)]
    fn run(self, at: usize, n: usize) -> Option<Self> {
        self.0.get(at..at + n).map(Full)
    }

    #[inline(always)]
    fn soon<S: Simd>(self, s: S, at: usize, n: usize) {
        if let Some(x) = self.0.get(at..at + n) {
            s.prefetch(x.as_flattened());
        }
    }

    #[inline(always)]
    fn wide<S: Simd>(self, s: S, at: usize) -> Option<S::W> {
        s.wide_le(self.0.get(at..)?)
    }

    #[inline(always)]
    fn one(self, at: usize) -> f32 {
        self.0.get(at).map_or(0.0, |x| f32::from_le_bytes(*x))
    }
}

impl Cells for Half<'_> {
    #[inline(always)]
    fn run(self, at: usize, n: usize) -> Option<Self> {
        self.0.get(at..at + n).map(Half)
    }

    #[inline(always)]
    fn soon<S: Simd>(self, s: S, at: usize, n: usize) {
        if let Some(x) = self.0.get(at..at + n) {
            s.prefetch(x.as_flattened());
        }
    }

    #[inline(always)]
    fn wide<S: Simd>(self, s: S, at: usize) -> Option<S::W> {
        s.wide_half(self.0.get(at..)?)
    }

    #[inline(always)]
    fn one(self, at: usize) -> f32 {
        let x = self.0.get(at);
        x.map_or(0.0, |x| f16_to_f32(u16::from_le_bytes(*x)))
    }
}

impl Cells for Brain<'_> {
    #[inline(always)]
    fn run(self, at: usize, n: usize) -> Option<Self> {
        self.0.get(at..at + n).map(Brain)
    }

    #[inline(always)]
    fn soon<S: Simd>(self, s: S, at: usize, n: usize) {
        if let Some(x) = self.0.get(at..at + n) {
            s.prefetch(x.as_flattened());
        }
    }

    #[inline(always)]
    fn wide<S: Simd>(self, s: S, at: usize) -> Option<S::W> {
        s.wide_brain(self.0.get(at..)?)
    }

    #[inline(always)]
    fn one(self, at: usize) -> f32 {
        let x = self.0.get(at);
        x.map_or(0.0, |x| bf16_to_f32(u16::from_le_bytes(*x)))
    }
}

/// Runs `$do` with the numbers of `$data`, whose dtype is `$dt`, as `$x`.
macro_rules! with_cells {
    ($dt:expr, $data:expr, $x:ident => $do:expr) => {
        match $dt {
            DType::F16 => {
                let $x = Half($data.as_chunks().0);
                $do
            }
            DType::BF16 => {
                let $x = Brain($data.as_chunks().0);
                $do
            }
            _ => {
                let $x = Full($data.as_chunks().0);
                $do
            }
        }
    };
}
pub(super) use with_cells;

/// The first n of x, aligned as wide vectors like it if x has 15 more.
pub(super) fn aligned(x: &mut [f32], n: usize) -> &mut [f32] {
    let at = x.as_ptr().align_offset(64);
    let at = if at < 16 && at + n <= x.len() { at } else { 0 };
    x.get_mut(at..at + n).unwrap_or(&mut [])
}

/// Lanes of [`dots`].
const LANES: usize = 64;

/// The products of a with b, n of each, summed in lanes: element i goes to
/// sum `i % 64`, by a fused multiply-add. If n is not a multiple of 16,
/// zeros follow. Then the sums of the second half of the lanes are added to
/// those of the first, and so on; here until eight are left.
#[inline(always)]
fn lanes<S: Simd>(s: S, n: usize, a: impl Cells, b: impl Cells) -> S::F {
    let mut sums = [s.splat(0.0); 8];
    let Some(sums) = sums.get_mut(..LANES / S::WIDTH) else {
        return s.splat(0.0);
    };
    let mut at = 0;
    while at + LANES <= n {
        for (i, sum) in sums.iter_mut().enumerate() {
            let at = at + i * S::WIDTH;
            if let (Some(a), Some(b)) = (a.wide(s, at), b.wide(s, at)) {
                *sum = s.fuse(a, b, *sum);
            }
        }
        at += LANES;
    }
    if at < n {
        for sum in sums.iter_mut() {
            if at + S::WIDTH <= n {
                if let (Some(a), Some(b)) = (a.wide(s, at), b.wide(s, at)) {
                    *sum = s.fuse(a, b, *sum);
                }
            } else if at < n.next_multiple_of(16) {
                let (mut x, mut y) = ([0.0; 16], [0.0; 16]);
                for (i, (x, y)) in x.iter_mut().zip(&mut y).enumerate() {
                    if at + i < n {
                        (*x, *y) = (a.one(at + i), b.one(at + i));
                    }
                }
                if let (Some(x), Some(y)) = (s.wide(&x), s.wide(&y)) {
                    *sum = s.fuse(x, y, *sum);
                }
            }
            at += S::WIDTH;
        }
    }
    let mut sums = sums;
    while sums.len() * S::WIDTH > 16 {
        let (low, high) = sums.split_at_mut(sums.len() / 2);
        for (low, high) in low.iter_mut().zip(high) {
            *low = s.add(*low, *high);
        }
        sums = low;
    }
    s.fold(sums)
}

/// Sets each y to the sum of the products of a with n of b: with those from
/// `at` on, then from `at + n` on, and so on.
#[inline(always)]
pub(super) fn dots<S: Simd>(s: S, a: &[f32], b: impl Cells, mut at: usize, y: &mut [f32]) {
    let n = a.len();
    let mut fours = y.chunks_exact_mut(4);
    for y in &mut fours {
        let mut sums = [s.splat(0.0); 4];
        for (i, sum) in sums.iter_mut().enumerate() {
            if let Some(b) = b.run(at + i * n, n) {
                *sum = lanes(s, n, a, b);
            }
        }
        for (y, sum) in y.iter_mut().zip(s.sums(sums)) {
            *y = sum;
        }
        at += 4 * n;
    }
    for y in fours.into_remainder() {
        if let Some(b) = b.run(at, n) {
            *y = s.sum(lanes(s, n, a, b));
        }
        at += n;
    }
}

/// Columns of a panel.
pub(super) const WIDE: usize = 64;

impl Default for Row {
    fn default() -> Self {
        Row([0.0; WIDE])
    }
}

/// Sets rows of a panel to rows of x: to `width` elements from `at` on, then
/// from `at + step` on, and so on. Zeros follow, up to a multiple of 16.
#[inline(always)]
pub(super) fn lay<S: Simd>(
    s: S,
    x: impl Cells,
    (at, step): (usize, usize),
    width: usize,
    to: &mut [Row],
) {
    for (i, to) in to.iter_mut().enumerate() {
        if let Some((to, rest)) = to.0.split_at_mut_checked(width) {
            x.copy(s, at + i * step, to);
            let n = width.next_multiple_of(16) - width;
            rest.iter_mut().take(n).for_each(|to| *to = 0.0);
        }
    }
}

/// Sets the columns of a panel to `count` rows of x, that begin at `at`, at
/// `at + step` and so on, and are as long as the panel. Zeros follow, up to a
/// multiple of 16 columns.
#[inline(always)]
pub(super) fn turn<S: Simd>(
    s: S,
    x: impl Cells,
    (at, step): (usize, usize),
    count: usize,
    to: &mut [Row],
) {
    let mut last = [Row::default(); 16];
    for (i, first) in (0..count.min(WIDE)).step_by(16).enumerate() {
        let (squares, rest) = to.as_chunks_mut::<16>();
        let mut from = at + first * step;
        for to in squares {
            let mut square = [[0.0; 16]; 16];
            for (i, row) in square.iter_mut().enumerate() {
                if first + i < count {
                    x.copy(s, from + i * step, row);
                }
            }
            s.columns(&square, to, i);
            from += 16;
        }
        if rest.is_empty() {
            continue;
        }
        let mut square = [[0.0; 16]; 16];
        for (i, row) in square.iter_mut().enumerate() {
            if let Some(row) = row.get_mut(..rest.len()).filter(|_| first + i < count) {
                x.copy(s, from + i * step, row);
            }
        }
        s.columns(&square, &mut last, i);
        for (to, from) in rest.iter_mut().zip(&last) {
            *to = *from;
        }
    }
}

/// Goes on with the products of one row of factors, the same as
/// [`add_products`] gives, with rows of b where they are: those from `at`
/// on, then from `at + step` on, and so on. There are at most 64 ys, and a
/// multiple of 16.
#[inline(always)]
pub(super) fn add_rows<S: Simd>(
    s: S,
    a: &[f32],
    b: impl Cells,
    (at, step): (usize, usize),
    y: &mut [f32],
) {
    if y.len() == WIDE {
        // Nested, as an array of 64 lanes in all cannot be named.
        match S::WIDTH {
            16 => row::<S, 4>(s, a, b, (at, step), y),
            _ => row::<S, 8>(s, a, b, (at, step), y),
        }
        return;
    }
    for (i, y) in y.chunks_exact_mut(S::WIDTH).enumerate() {
        row::<S, 1>(s, a, b, (at + i * S::WIDTH, step), y);
    }
}

/// Does so for V vectors of elements.
#[inline(always)]
fn row<S: Simd, const V: usize>(
    s: S,
    a: &[f32],
    b: impl Cells,
    (at, step): (usize, usize),
    y: &mut [f32],
) {
    let mut sums = [s.splat(0.0); V];
    for (sum, y) in sums.iter_mut().zip(y.chunks_exact(S::WIDTH)) {
        if let Some(y) = s.wide(y) {
            *sum = y;
        }
    }
    for (k, a) in a.iter().enumerate() {
        let Some(b) = b.run(at + k * step, V * S::WIDTH) else {
            return;
        };
        let a = s.splat(*a);
        for (i, sum) in sums.iter_mut().enumerate() {
            if let Some(b) = b.wide(s, i * S::WIDTH) {
                *sum = s.fuse(a, b, *sum);
            }
        }
    }
    for (sum, y) in sums.iter().zip(y.chunks_exact_mut(S::WIDTH)) {
        s.put(*sum, y);
    }
}

/// Rows of factors that are multiplied together.
pub(super) const ABREAST: usize = 6;

/// Rows of factors, and where their products go.
pub(super) struct Rows<'a> {
    /// As many as the panel is long for each row, those of a row `a_step`
    /// after those of the one before.
    pub(super) a: &'a [f32],
    pub(super) a_step: usize,
    /// How many there are.
    pub(super) count: usize,
    /// For each row an element for each of the columns.
    pub(super) y: &'a mut [f32],
    pub(super) y_step: usize,
}

/// Computes the products of rows of factors and a panel: to each y it adds
/// those of the row's factors with the elements of a column, one after
/// another. It begins with what y is, or with 0 if `anew`. The columns begin
/// at a multiple of 16. Those up to the next multiple after the last are
/// computed too.
#[inline(always)]
pub(super) fn add_products<S: Simd>(
    s: S,
    rows: Rows<'_>,
    b: &[Row],
    columns: Range<usize>,
    anew: bool,
) {
    let Rows {
        a,
        a_step,
        count,
        y,
        y_step,
    } = rows;
    let mut at = 0;
    while at < count {
        let r = match count - at {
            ABREAST.. => ABREAST,
            2.. => 2,
            _ => 1,
        };
        let mut from = columns.start;
        while from < columns.end {
            // As many as the registers hold: 32 vectors of 16 lanes, or 16
            // of 8.
            let left = (columns.end - from).div_ceil(16) * 16 / S::WIDTH;
            let v = match (S::WIDTH, r) {
                (16, _) => left.min(4),
                (_, 1) => left.min(8) / 2 * 2,
                (_, 2) => left.min(4),
                _ => 2,
            };
            let part = Rows {
                a: a.get(at * a_step..).unwrap_or(&[]),
                a_step,
                count: r,
                y: y.get_mut(at * y_step + from - columns.start..)
                    .unwrap_or(&mut []),
                y_step,
            };
            chains(s, part, b, from, v, anew);
            from += v * S::WIDTH;
        }
        at += r;
    }
}

/// Does so for as many rows as [`Chains`] can take, and v vectors of columns
/// from column `from` on.
#[inline(always)]
fn chains<S: Simd>(s: S, rows: Rows<'_>, b: &[Row], from: usize, v: usize, anew: bool) {
    macro_rules! chains {
        ($r:literal, $v:literal) => {
            s.call(Chains::<$r, $v> {
                rows,
                b,
                from,
                anew,
            })
        };
    }
    match (S::WIDTH, rows.count, v) {
        (_, 6, 2) => chains!(6, 2),
        (_, 2, 2) => chains!(2, 2),
        (_, 1, 2) => chains!(1, 2),
        (_, 2, 4) => chains!(2, 4),
        (_, 1, 4) => chains!(1, 4),
        (16, 6, 4) => chains!(6, 4),
        (16, 6, 3) => chains!(6, 3),
        (16, 6, 1) => chains!(6, 1),
        (16, 2, 3) => chains!(2, 3),
        (16, 2, 1) => chains!(2, 1),
        (16, 1, 3) => chains!(1, 3),
        (16, 1, 1) => chains!(1, 1),
        (8, 1, 8) => chains!(1, 8),
        (8, 1, 6) => chains!(1, 6),
        _ => {}
    }
}

/// [`add_products`] for R rows, and V vectors of columns from `from` on.
struct Chains<'a, const R: usize, const V: usize> {
    rows: Rows<'a>,
    b: &'a [Row],
    from: usize,
    anew: bool,
}

impl<const R: usize, const V: usize> Job for Chains<'_, R, V> {
    type Out = ();

    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let Rows {
            a,
            a_step,
            y,
            y_step,
            ..
        } = self.rows;
        // Of a length that is seen to be the panel's, so that it is not
        // looked at again for every factor.
        let mut factors = [&[][..]; R];
        for (i, to) in factors.iter_mut().enumerate() {
            let Some(a) = a.get(i * a_step..i * a_step + self.b.len()) else {
                return;
            };
            *to = a;
        }
        let mut sums = [[s.splat(0.0); V]; R];
        if !self.anew {
            let y: &[f32] = y;
            for (i, sums) in sums.iter_mut().enumerate() {
                for (j, sum) in sums.iter_mut().enumerate() {
                    if let Some(y) = y.wide(s, i * y_step + j * S::WIDTH) {
                        *sum = y;
                    }
                }
            }
        }
        for (k, b) in self.b.iter().enumerate() {
            let Some(b) = b.0.get(self.from..self.from + V * S::WIDTH) else {
                return;
            };
            let mut lanes = [s.splat(0.0); V];
            for (lane, b) in lanes.iter_mut().zip(b.chunks_exact(S::WIDTH)) {
                if let Some(b) = s.wide(b) {
                    *lane = b;
                }
            }
            for (sums, a) in sums.iter_mut().zip(&factors) {
                let Some(a) = a.get(k) else {
                    return;
                };
                let a = s.splat(*a);
                for (sum, b) in sums.iter_mut().zip(lanes) {
                    *sum = s.fuse(a, b, *sum);
                }
            }
        }
        for (i, sums) in sums.iter().enumerate() {
            for (j, sum) in sums.iter().enumerate() {
                if let Some(y) = y.get_mut(i * y_step + j * S::WIDTH..) {
                    s.put(*sum, y);
                }
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::random::{bits, bytes, Rand};
    use crate::simd::Level;
    use crate::DType;

    /// Numbers of a dtype, and the f32s they are.
    fn cells(r: &mut Rand, dt: DType, n: usize) -> (Vec<u8>, Vec<f32>) {
        let mut x = r.floats(n);
        for x in &mut x {
            if r.once_in(200) {
                *x = [f32::NAN, f32::INFINITY, -0.0, 1e-40][r.upto(4) - 1];
            }
        }
        let data = match dt {
            DType::F16 => {
                let x = x.iter().map(|x| crate::f32_to_f16(*x).to_le_bytes());
                x.flatten().collect()
            }
            DType::BF16 => {
                let x = x.iter().map(|x| crate::f32_to_bf16(*x).to_le_bytes());
                x.flatten().collect()
            }
            _ => bytes(&x),
        };
        crate::dequantize(dt, &data, &mut x).unwrap();
        (data, x)
    }

    const DTYPES: [DType; 3] = [DType::F32, DType::F16, DType::BF16];
    const TIMES: usize = if cfg!(debug_assertions) { 200 } else { 3000 };

    struct Dots<'a> {
        a: &'a [f32],
        b: (DType, &'a [u8]),
        at: usize,
        y: &'a mut [f32],
    }

    impl Job for Dots<'_> {
        type Out = ();
        #[inline(always)]
        fn run<S: Simd>(self, s: S) {
            with_cells!(self.b.0, self.b.1, b => dots(s, self.a, b, self.at, self.y));
        }
    }

    #[test]
    fn dots_are_summed_in_lanes() {
        let mut r = Rand(0x2468_1357_9ACE_BDF0);
        for case in 0..TIMES {
            let (dt, n, count, at) = (DTYPES[case % 3], r.upto(200), r.upto(9), r.upto(50) - 1);
            let a = r.floats(n);
            let (data, b) = cells(&mut r, dt, at + count * n);
            let want: Vec<_> = (0..count)
                .map(|i| {
                    let mut lanes = [0f32; 64];
                    for (j, (a, b)) in a.iter().zip(&b[at + i * n..]).enumerate() {
                        lanes[j % 64] = a.mul_add(*b, lanes[j % 64]);
                    }
                    for half in [32, 16, 8, 4, 2, 1] {
                        for i in 0..half {
                            lanes[i] += lanes[i + half];
                        }
                    }
                    bits(lanes[0])
                })
                .collect();
            for level in Level::all() {
                let mut y = vec![f32::NAN; count];
                level.run(Dots {
                    a: &a,
                    b: (dt, &data),
                    at,
                    y: &mut y,
                });
                let y: Vec<_> = y.iter().map(|y| bits(*y)).collect();
                assert_eq!(y, want, "{level:?}: {count} of {n} from {at} in {dt}");
            }
        }
    }

    /// Lays out a panel, turned or not, and multiplies rows by it.
    struct Panel<'a> {
        x: (DType, &'a [u8]),
        /// Where the panel begins in x, and the step to its next row, or
        /// column if it is turned.
        at: (usize, usize),
        turned: bool,
        /// Its columns.
        count: usize,
        panel: &'a mut [Row],
        a: &'a [f32],
        rows: usize,
        columns: Range<usize>,
        anew: bool,
        y: &'a mut [f32],
        y_step: usize,
    }

    impl Job for Panel<'_> {
        type Out = ();
        #[inline(always)]
        fn run<S: Simd>(self, s: S) {
            let panel = self.panel;
            with_cells!(self.x.0, self.x.1, x => if self.turned {
                turn(s, x, self.at, self.count, panel);
            } else {
                lay(s, x, self.at, self.count, panel);
            });
            let rows = Rows {
                a: self.a,
                a_step: panel.len() + 3,
                count: self.rows,
                y: self.y,
                y_step: self.y_step,
            };
            add_products(s, rows, panel, self.columns, self.anew);
        }
    }

    #[test]
    fn panels_multiply_in_order() {
        let mut r = Rand(0xF0E1_D2C3_B4A5_9687);
        for case in 0..TIMES {
            let dt = DTYPES[case % 3];
            let (turned, anew) = (r.once_in(2), r.once_in(2));
            let (long, count, rows) = (r.upto(90), r.upto(64), r.upto(20));
            let first = (r.upto(count.div_ceil(16)) - 1) * 16;
            let columns = first..first + r.upto(count - first);
            let start = r.upto(30) - 1;
            let step = r.upto(9) - 1 + if turned { long } else { count };
            let across = if turned { count } else { long };
            let (data, x) = cells(&mut r, dt, start + across * step);
            let element = |k: usize, column: usize| {
                let (i, j) = if turned { (column, k) } else { (k, column) };
                x[start + i * step + j]
            };
            let a = r.floats(rows * (long + 3));
            let y_step = 80;
            let before = r.floats(rows * y_step);
            let want: Vec<_> = (0..rows * columns.len())
                .map(|at| {
                    let (i, j) = (at / columns.len(), at % columns.len());
                    let y = if anew { 0.0 } else { before[i * y_step + j] };
                    let a = &a[i * (long + 3)..][..long];
                    let chain =
                        |y, (k, a): (usize, &f32)| a.mul_add(element(k, columns.start + j), y);
                    bits(a.iter().enumerate().fold(y, chain))
                })
                .collect();
            for level in Level::all() {
                let mut y = before.clone();
                let mut panel = vec![Row([f32::NAN; WIDE]); long];
                level.run(Panel {
                    x: (dt, &data),
                    at: (start, step),
                    turned,
                    count,
                    panel: &mut panel,
                    a: &a,
                    rows,
                    columns: columns.clone(),
                    anew,
                    y: &mut y,
                    y_step,
                });
                let each = y.chunks(y_step);
                let got = each.flat_map(|y| y[..columns.len()].iter().map(|y| bits(*y)));
                let what = format!("{level:?} {dt}: {rows} rows, {columns:?} of {count} by {long}");
                assert!(got.eq(want.iter().copied()), "{what}");
                // Only the rest of the last 16 may be anything.
                let end = columns.len().next_multiple_of(16);
                let mut after = y.chunks(y_step).zip(before.chunks(y_step));
                assert!(after.all(|(y, before)| y[end..] == before[end..]), "{what}");
                // What is beyond the columns is zeros.
                let end = count.next_multiple_of(16);
                let zeros = |row: &Row| row.0[count..end].iter().all(|x| *x == 0.0);
                assert!(panel.iter().all(zeros), "{what}");
            }
        }
    }

    struct OneRow<'a> {
        a: &'a [f32],
        b: (DType, &'a [u8]),
        at: (usize, usize),
        y: &'a mut [f32],
    }

    impl Job for OneRow<'_> {
        type Out = ();
        #[inline(always)]
        fn run<S: Simd>(self, s: S) {
            with_cells!(self.b.0, self.b.1, b => add_rows(s, self.a, b, self.at, self.y));
        }
    }

    #[test]
    fn a_row_multiplies_without_a_panel() {
        let mut r = Rand(0x0A1B_2C3D_4E5F_6071);
        for case in 0..TIMES {
            let dt = DTYPES[case % 3];
            let (long, columns, start) = (r.upto(90), 16 * r.upto(4), r.upto(9) - 1);
            let step = columns + r.upto(20) - 1;
            let (a, before) = (r.floats(long), r.floats(columns));
            let (data, b) = cells(&mut r, dt, start + long * step);
            let want = before.iter().enumerate().map(|(j, y)| {
                let chain = |y, (k, a): (usize, &f32)| a.mul_add(b[start + k * step + j], y);
                bits(a.iter().enumerate().fold(*y, chain))
            });
            for level in Level::all() {
                let mut y = before.clone();
                level.run(OneRow {
                    a: &a,
                    b: (dt, &data),
                    at: (start, step),
                    y: &mut y,
                });
                let got = y.iter().map(|y| bits(*y));
                assert!(got.eq(want.clone()), "{level:?} {dt}: {columns} by {long}");
            }
        }
    }
}
