//! The fast path of `conv2d.v1` (spec/stdlib.md section 3.5) for f32, and of
//! pooling, with the elementwise operations that follow them.
//!
//! Every element of a convolution's output is one chain of fused
//! multiply-adds over its receptive field, in the order of the filter's
//! weights in the file. Each rounds once, so the error is at most
//! `Q u sum |x w|`, the composite's tolerance. The order does not depend on
//! how the work is divided nor on how many elements are computed side by
//! side, so neither do the bits. Pooling, which is made of primitives, and
//! the operations that follow give the bits that the primitives give.
//!
//! The work is cut into pieces of some filters and some rows of the output.
//! A piece first copies the part of the input it reads, laid out so that
//! outputs next to each other read inputs next to each other whatever the
//! stride and dilation, with the padding around it. Then, for a few filters
//! at a time, a strip of outputs is computed in vector registers, one
//! weight after another. The weights are read where they are in the file.

use super::composite::{sized, Conv, Tick};
use super::walk::{run, run_mut, Elem, Wide};
use crate::error::{bail, Result};
use crate::graph::Opcode;
use crate::simd::{Job, Level, Simd};
use crate::tensor::TensorRef;
use std::ops::Range;

/// An axis of a convolution.
#[derive(Clone, Copy, Debug)]
struct Axis {
    /// Sizes of the input, the output and the kernel.
    input: usize,
    output: usize,
    kernel: usize,
    stride: usize,
    dilation: usize,
    /// Padding before the input.
    before: usize,
    /// How a piece keeps its input.
    lay: Lay,
}

/// How a piece of the output keeps the input it reads along an axis: in
/// runs, each of positions a stride apart, and `more` longer than the piece.
#[derive(Clone, Copy, Debug)]
struct Lay {
    runs: usize,
    more: usize,
    /// Whether each element of the kernel has a run to itself. Otherwise
    /// those that read the same positions for other outputs share one.
    own: bool,
}

impl Axis {
    fn new([[input, output, kernel], [stride, dilation, before]]: Sizes) -> Option<Axis> {
        let (mut a, mut b) = (stride, dilation);
        while b != 0 {
            (a, b) = (b, a.checked_rem(b)?);
        }
        Some(Axis {
            input,
            output,
            kernel,
            stride,
            dilation,
            before,
            lay: Lay {
                runs: kernel.min(stride.checked_div(a)?),
                more: (kernel.checked_sub(1)?.checked_mul(dilation)?).checked_div(stride)?,
                own: false,
            },
        })
    }

    /// The same, with a run for each element of the kernel.
    fn own(mut self) -> Axis {
        self.lay = Lay {
            runs: self.kernel,
            more: 0,
            own: true,
        };
        self
    }

    /// How many positions of the input a piece of `n` outputs keeps.
    fn kept(&self, n: usize) -> usize {
        let long = n.saturating_add(self.lay.more);
        self.lay.runs.saturating_mul(long)
    }

    /// The same, with the runs that keep the least for a piece of `n`.
    fn least(self, n: usize) -> Axis {
        let own = self.own();
        if own.kept(n) < self.kept(n) {
            own
        } else {
            self
        }
    }

    /// Which run element `i` of the kernel reads, and how far along it.
    fn reads(&self, i: usize) -> (usize, usize) {
        if self.lay.own {
            (i, 0)
        } else {
            (i % self.lay.runs, i * self.dilation / self.stride)
        }
    }

    /// Of run `a` of the piece from output `first` on: which of its first
    /// `len` positions are inside the input, and where the first of those
    /// is. The others are padding.
    fn inside(&self, a: usize, first: usize, len: usize) -> (Range<usize>, usize) {
        let start = match self.lay.own {
            true => a * self.dilation,
            false => a * self.dilation % self.stride,
        };
        let at = first * self.stride + start;
        let lo = self.before.saturating_sub(at).div_ceil(self.stride);
        let hi = (self.input + self.before).saturating_sub(at);
        let hi = hi.div_ceil(self.stride).min(len);
        let lo = lo.min(hi);
        (lo..hi, (at + lo * self.stride).saturating_sub(self.before))
    }
}

/// How an output is made of the inputs in its window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Of {
    /// The sum of their products with the weights of a filter.
    Products,
    /// Their sum, one after another.
    Sum,
    /// The largest.
    Most,
}

/// The sizes of an axis: of the input, the output and the kernel; and the
/// stride, dilation and padding before the input.
pub(crate) type Sizes = [[usize; 3]; 2];

/// A convolution or pooling, and how its work is divided. Pooling is a
/// group for each channel, with one filter that has no weights.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Fast {
    of: Of,
    /// The value of the padding.
    outside: f32,
    images: usize,
    groups: usize,
    /// Channels and filters of a group.
    channels: usize,
    filters: usize,
    rows: Axis,
    columns: Axis,
    /// Filters, rows and columns of a piece; the last ones may have fewer.
    piece: [usize; 3],
}

/// Part of the output: some elements of some filters, for one image.
#[derive(Clone, Copy, Debug)]
struct Piece {
    image: usize,
    group: usize,
    /// The first of each, and how many.
    filters: [usize; 2],
    rows: [usize; 2],
    columns: [usize; 2],
}

impl Piece {
    /// Elements of the output for each filter.
    fn size(&self) -> usize {
        self.rows[1] * self.columns[1]
    }
}

/// The other operand of an elementwise operation on the output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum With {
    /// It has one element,
    One,
    /// one for each channel,
    Channel,
    /// one for each place in a channel,
    Plane,
    /// or as many as the output.
    Each,
}

/// An operation that follows, and its other operand.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Then<'a> {
    pub(crate) op: Opcode,
    pub(crate) with: With,
    pub(crate) data: &'a [u8],
}

/// Whether an operation can follow.
pub(crate) fn follows(op: Opcode) -> bool {
    matches!(op, Opcode::ADD | Opcode::MUL | Opcode::MAX)
}

/// The most operations that follow a convolution.
pub(crate) const MAX_THEN: usize = 8;

/// The operands of a convolution or pooling.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Operands<'a> {
    x: &'a [u8],
    /// The weights; none for pooling.
    w: &'a [u8],
    then: [Then<'a>; MAX_THEN],
    /// How many operations follow.
    n: usize,
}

impl<'a> Operands<'a> {
    /// Sorts the inputs of a step: x, the weights if there are any, and then
    /// the operand of each operation that follows.
    pub(crate) fn new(
        c: &Fast,
        ops: impl Iterator<Item = (Opcode, With)>,
        inputs: &[TensorRef<'a>],
    ) -> Operands<'a> {
        let mut inputs = inputs.iter().map(|t| t.data);
        let mut all = Operands {
            x: inputs.next().unwrap_or(&[]),
            w: match c.of {
                Of::Products => inputs.next().unwrap_or(&[]),
                _ => &[],
            },
            then: [Then {
                op: Opcode::ADD,
                with: With::One,
                data: &[],
            }; MAX_THEN],
            n: 0,
        };
        for ((to, (op, with)), data) in all.then.iter_mut().zip(ops).zip(inputs) {
            *to = Then { op, with, data };
            all.n += 1;
        }
        all
    }
}

/// Working memory of a thread.
#[derive(Debug, Default)]
pub(crate) struct Own {
    /// The part of the input that the last piece kept, and whose it was.
    x: Vec<f32>,
    of: Option<[usize; 4]>,
    /// Where in it each weight's first input is.
    at: Vec<usize>,
    y: Vec<f32>,
}

/// f32s that a core's own cache holds with room for as many again.
const NEAR: usize = 1 << 17;

/// The most f32s of the input that a piece may keep. Only sizes that no model
/// has take more.
const MOST: usize = 1 << 26;

/// Filters of a piece: more at once gain nothing.
const PANEL: usize = 8;

/// Pieces for each thread, if there is enough to do.
const PIECES: usize = 8;

/// The least worth a piece of its own, in nanoseconds of one core or so.
const LEAST: usize = 4_000;

/// Elements kept free after those of each filter: a strip may write as many
/// beyond its end.
const SPARE: usize = 128;

impl Fast {
    /// The convolution of an x and w of the given shapes, which were
    /// checked; `None` if there is nothing to compute or its sizes are out
    /// of the ordinary.
    pub(crate) fn new(c: &Conv, x: &[usize], w: &[usize], out: &[usize]) -> Option<Fast> {
        let (&[images, channels, h, wd], &[_, per, kh, kw], &[_, filters, ho, wo]) = (x, w, out)
        else {
            return None;
        };
        if channels == 0 {
            return None;
        }
        let [[sh, sw], [dh, dw], [top, left]] = [c.strides, c.dilations, c.before];
        let each = [per, filters.checked_div(c.groups)?];
        let rows = [[h, ho, kh], [sh, dh, top]];
        let columns = [[wd, wo, kw], [sw, dw, left]];
        Fast::of(Of::Products, 0.0, [images, c.groups], each, [rows, columns])
    }

    /// Pooling that adds the elements in each window, or takes the largest,
    /// in planes: some channels of some images.
    pub(crate) fn pool(
        op: Opcode,
        outside: f32,
        planes: [usize; 2],
        axes: [Sizes; 2],
    ) -> Option<Fast> {
        let of = match op {
            Opcode::ADD => Of::Sum,
            Opcode::MAX => Of::Most,
            _ => return None,
        };
        Fast::of(of, outside, planes, [1, 1], axes)
    }

    fn of(
        of: Of,
        outside: f32,
        [images, groups]: [usize; 2],
        [channels, filters]: [usize; 2],
        [rows, columns]: [Sizes; 2],
    ) -> Option<Fast> {
        let (&[[h, ho, kh], more], &[[wd, wo, kw], other]) = (&rows, &columns);
        let sizes = [images, groups, channels, filters, h, ho, kh, wd, wo, kw];
        let mut sizes = sizes
            .iter()
            .chain(more.iter().take(2))
            .chain(other.iter().take(2));
        if sizes.any(|n| *n == 0 || *n > 1 << 30) {
            return None;
        }
        let (rows, columns) = (Axis::new(rows)?, Axis::new(columns)?);
        // Every size below is at most this one.
        [kh, kw, ho, wo, 8]
            .iter()
            .try_fold(channels, |a, n| a.checked_mul(*n))?;
        let mut fast = Fast {
            of,
            outside,
            images,
            groups,
            channels,
            filters,
            rows,
            columns,
            piece: [filters, ho, wo],
        };
        // Kept in shared runs, each row of the output has some positions
        // that are of no use, which counts when there are few of use.
        let kept = rows.least(ho).kept(ho);
        let cost = |a: &Axis| {
            let vectors = ho
                .saturating_mul(wo.saturating_add(a.lay.more))
                .div_ceil(16);
            let filters = filters.min(NEAR.div_ceil(channels * kh * kw));
            let sums = vectors.saturating_mul(kh * kw).saturating_mul(filters);
            (sums / 2).saturating_add(kept.saturating_mul(a.kept(wo)) / 2)
        };
        let own = columns.own();
        if cost(&own) < cost(&columns) {
            fast.columns = own;
        }
        let fast = fast.divided(1);
        (fast.kept(fast.piece) <= MOST).then_some(fast)
    }

    /// How many elements of the input a piece of this size keeps.
    fn kept(&self, [_, rows, columns]: [usize; 3]) -> usize {
        let one = self
            .rows
            .kept(rows)
            .saturating_mul(self.columns.kept(columns));
        self.channels.saturating_mul(one)
    }

    /// The same, in pieces that keep to a core's own cache, and enough of
    /// them for `threads`.
    pub(crate) fn divided(self, threads: usize) -> Fast {
        self.cut(threads, NEAR)
    }

    /// The same, for a cache that holds twice `near` f32s.
    fn cut(mut self, threads: usize, near: usize) -> Fast {
        let (ho, wo) = (self.rows.output, self.columns.output);
        let filters = PANEL.min(self.filters);
        // One row is divided along the other axis.
        let flat = ho == 1;
        let along = if flat { wo } else { ho };
        let piece = |n: usize| match flat {
            true => [filters, 1, n],
            false => [filters, n, wo],
        };
        if flat {
            self.rows = self.rows.least(1);
        }
        // A piece keeps a multiple of its size and something more.
        let (none, one) = (self.kept(piece(0)), self.kept(piece(1)));
        let most = (near.saturating_sub(none) / (one - none).max(1)).clamp(1, along);
        let mut parts = along.div_ceil(most);
        // More pieces along the output, each of which keeps that something
        // more, only if those by filters are few.
        let others = (self.images * self.groups).saturating_mul(self.together());
        if threads > 1 && others.saturating_mul(parts) < threads * PIECES {
            let enough = (threads * PIECES).div_ceil(others);
            let worth = self.work() / others / LEAST;
            parts = parts.max(enough.min(worth)).min(along);
        }
        let n = along.div_ceil(parts);
        if !flat {
            self.rows = self.rows.least(n);
        }
        self.piece = piece(n);
        self
    }

    /// Weights of a filter, or elements in a window.
    fn taps(&self) -> usize {
        self.channels * self.rows.kernel * self.columns.kernel
    }

    /// How many pieces there are of each kind: by filters, rows, columns.
    fn grid(&self) -> [usize; 3] {
        let [f, r, c] = self.piece;
        [
            self.filters.div_ceil(f),
            self.rows.output.div_ceil(r),
            self.columns.output.div_ceil(c),
        ]
    }

    pub(crate) fn pieces(&self) -> usize {
        let [f, r, c] = self.grid();
        self.images * self.groups * r * c * f
    }

    /// How many pieces in a row read the same input.
    pub(crate) fn together(&self) -> usize {
        self.filters.div_ceil(PANEL)
    }

    /// Nanoseconds of one core, or so.
    pub(crate) fn work(&self) -> usize {
        let outputs = self.images * self.groups * self.filters * self.rows.output;
        (outputs * self.columns.output).saturating_mul(self.taps() + 8) / 48
    }

    /// Piece `i`. Those that read the same input follow each other.
    fn piece(&self, i: usize) -> Piece {
        let [nf, nr, nc] = self.grid();
        let [filters, rows, columns] = self.piece;
        let some = |i: usize, each: usize, of: usize| {
            let first = (i * each).min(of);
            [first, each.min(of - first)]
        };
        let (i, f) = (i / nf, i % nf);
        let (i, c) = (i / nc, i % nc);
        let (i, r) = (i / nr, i % nr);
        Piece {
            image: i / self.groups,
            group: i % self.groups,
            filters: some(f, filters, self.filters),
            rows: some(r, rows, self.rows.output),
            columns: some(c, columns, self.columns.output),
        }
    }

    /// Grows a thread's memory to what any piece needs.
    pub(crate) fn ready(&self, own: &mut Own) -> Result<()> {
        let [filters, rows, columns] = self.piece;
        sized(&mut own.x, self.kept(self.piece).saturating_add(SPARE))?;
        sized(&mut own.at, self.taps())?;
        sized(&mut own.y, filters * (rows * columns + SPARE))?;
        own.of = None;
        Ok(())
    }

    /// Computes all of it.
    pub(crate) fn run(
        &self,
        operands: &Operands<'_>,
        level: Level,
        own: &mut Own,
        out: &mut [u8],
        tick: Tick<'_>,
    ) -> Result<()> {
        self.ready(own)?;
        for i in 0..self.pieces() {
            tick()?;
            self.compute(i, operands, level, own)?;
            self.put(i, own, out);
        }
        Ok(())
    }

    /// Where the elements of a piece for its `f`th filter are in the output.
    fn place(&self, p: &Piece, f: usize) -> usize {
        let plane = (p.image * self.groups + p.group) * self.filters + p.filters[0] + f;
        (plane * self.rows.output + p.rows[0]) * self.columns.output + p.columns[0]
    }

    /// Puts piece `i`, which was just computed, where it belongs.
    pub(crate) fn put(&self, i: usize, own: &Own, out: &mut [u8]) {
        let p = self.piece(i);
        let size = p.size();
        for (f, y) in own
            .y
            .chunks_exact(size + SPARE)
            .take(p.filters[1])
            .enumerate()
        {
            let to = run_mut(out, 4, self.place(&p, f), size);
            for (to, y) in to.chunks_exact_mut(4).zip(y) {
                y.put(to);
            }
        }
    }

    /// Computes piece `i` into the thread's memory, which is `ready`. The
    /// operands are those of the pieces before.
    pub(crate) fn compute(
        &self,
        i: usize,
        operands: &Operands<'_>,
        level: Level,
        own: &mut Own,
    ) -> Result<()> {
        let p = &self.piece(i);
        let taps = self.taps();
        let whose = [p.image, p.group, p.rows[0], p.columns[0]];
        if own.of != Some(whose) {
            own.of = None;
            level.run(Keep {
                c: self,
                p,
                x: operands.x,
                to: &mut own.x,
            });
            self.reads(p, &mut own.at);
            own.of = Some(whose);
        }
        let at = own.at.get(..taps).unwrap_or(&[]);
        let [rows, columns] = [p.rows[1], p.columns[1]];
        let apart = columns + self.columns.lay.more;
        if self.of == Of::Products {
            let first = (p.group * self.filters + p.filters[0]) * taps;
            let w = first * 4..(first + p.filters[1] * taps) * 4;
            let Some(w) = operands.w.get(w) else {
                bail!(
                    InvalidOp,
                    "conv2d: the weights are {} bytes",
                    operands.w.len()
                );
            };
            level.run(Sums {
                w: w.as_chunks().0,
                x: &own.x,
                at,
                rows,
                columns,
                apart,
                y: &mut own.y,
                step: p.size() + SPARE,
            });
        } else {
            level.run(Window {
                most: self.of == Of::Most,
                x: &own.x,
                at,
                rows,
                columns,
                apart,
                y: &mut own.y,
            });
        }
        let then = operands.then.get(..operands.n).unwrap_or(&[]);
        if !then.is_empty() {
            level.run(After {
                c: self,
                p,
                then,
                y: &mut own.y,
            });
        }
        Ok(())
    }

    /// Sets `at` to where in the kept input each weight's first input is.
    fn reads(&self, p: &Piece, at: &mut [usize]) {
        let width = p.columns[1] + self.columns.lay.more;
        let plane = (p.rows[1] + self.rows.lay.more) * width;
        let runs = (self.rows.lay.runs, self.columns.lay.runs);
        let mut at = at.iter_mut();
        for ch in 0..self.channels {
            for i in 0..self.rows.kernel {
                let (a, down) = self.rows.reads(i);
                for (j, at) in (0..self.columns.kernel).zip(&mut at) {
                    let (b, along) = self.columns.reads(j);
                    *at = ((ch * runs.0 + a) * runs.1 + b) * plane + down * width + along;
                }
            }
        }
    }
}

/// Copies the input that a piece reads.
struct Keep<'a> {
    c: &'a Fast,
    p: &'a Piece,
    x: &'a [u8],
    to: &'a mut [f32],
}

impl Job for Keep<'_> {
    type Out = ();

    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let Keep { c, p, x, to } = self;
        let (rows, columns) = (&c.rows, &c.columns);
        let long = p.rows[1] + rows.lay.more;
        let width = p.columns[1] + columns.lay.more;
        let runs = rows.lay.runs * columns.lay.runs;
        let w = columns.input;
        let plane = rows.input * w;
        let first = (p.image * c.groups + p.group) * c.channels;
        let (x, _) = run(x, 4, first * plane, c.channels * plane).as_chunks::<4>();
        for r in 0..runs {
            let (a, b) = (r / columns.lay.runs, r % columns.lay.runs);
            let (down, top) = rows.inside(a, p.rows[0], long);
            let (along, left) = columns.inside(b, p.columns[0], width);
            let to = to.chunks_exact_mut(long * width).skip(r).step_by(runs);
            for (x, to) in x.chunks_exact(plane).zip(to) {
                for (i, y) in down.clone().enumerate() {
                    let from = (top + i * rows.stride) * w + left;
                    let to = to.get_mut(y * width + along.start..).unwrap_or(&mut []);
                    let x = x.get(from..).unwrap_or(&[]);
                    row(s, x, columns.stride, to, along.len());
                }
                // What is not inside, and what was written past the ends.
                for (y, to) in to.chunks_exact_mut(width).enumerate() {
                    if !down.contains(&y) {
                        to.fill(c.outside);
                        continue;
                    }
                    let (before, to) = to.split_at_mut(along.start);
                    let (_, after) = to.split_at_mut(along.len());
                    before
                        .iter_mut()
                        .chain(after)
                        .for_each(|to| *to = c.outside);
                }
            }
        }
    }
}

/// Copies `n` elements of x that are `stride` apart, and maybe some of those
/// that follow.
#[inline(always)]
fn row<S: Simd>(s: S, x: &[[u8; 4]], stride: usize, to: &mut [f32], n: usize) {
    let mut at = 0;
    if stride <= 2 {
        while at < n {
            let (Some(x), Some(to)) = (x.get(at * stride..), to.get_mut(at..)) else {
                break;
            };
            if to.len() < S::WIDTH {
                break;
            }
            let Some(a) = s.wide_le(x) else {
                break;
            };
            let a = match (stride, x.get(S::WIDTH..).and_then(|x| s.wide_le(x))) {
                (1, _) => a,
                (_, Some(b)) => s.evens(a, b),
                _ => break,
            };
            s.put(a, to);
            at += S::WIDTH;
        }
    }
    let from = x.iter().skip(at * stride).step_by(stride);
    for (to, x) in to.iter_mut().take(n).skip(at).zip(from) {
        *to = f32::from_le_bytes(*x);
    }
}

/// Combines the elements in each window of a piece, in order.
struct Window<'a> {
    /// Whether to take the largest; otherwise they are added.
    most: bool,
    /// As in [`Sums`].
    x: &'a [f32],
    at: &'a [usize],
    rows: usize,
    columns: usize,
    apart: usize,
    y: &'a mut [f32],
}

impl Job for Window<'_> {
    type Out = ();

    #[inline(always)]
    fn run<S: Simd>(self, _: S) {
        match self.most {
            true => self.combine(Wide::max),
            false => self.combine(|y, x| y + x),
        }
    }
}

impl Window<'_> {
    #[inline(always)]
    fn combine(self, f: impl Fn(f32, f32) -> f32) {
        // Rows with nothing between them are one.
        let (rows, columns) = match self.columns == self.apart {
            true => (1, self.rows * self.columns),
            false => (self.rows, self.columns),
        };
        for (r, y) in self.y.chunks_exact_mut(columns).take(rows).enumerate() {
            for (i, at) in self.at.iter().enumerate() {
                let x = self.x.get(at + r * self.apart..).unwrap_or(&[]);
                for (y, x) in y.iter_mut().zip(x) {
                    *y = if i == 0 { *x } else { f(*y, *x) };
                }
            }
        }
    }
}

/// Computes the sums of a piece.
struct Sums<'a> {
    /// The weights, those of a filter after those of another.
    w: &'a [[u8; 4]],
    /// The input, and where in it each weight's first input is.
    x: &'a [f32],
    at: &'a [usize],
    /// Rows of outputs, how many of each are of use, and how many there are.
    rows: usize,
    columns: usize,
    apart: usize,
    /// The outputs of use: a filter's are `step` after the last one's.
    y: &'a mut [f32],
    step: usize,
}

/// The most that is computed side by side.
const STRIP: usize = 128;

impl Job for Sums<'_> {
    type Out = ();

    #[inline(always)]
    fn run<S: Simd>(mut self, s: S) {
        // As many as the registers hold: 32 vectors of 16 lanes, or 16 of 8.
        let mut f = 0;
        let mut spill = [0.0; 2 * STRIP];
        if S::WIDTH == 16 {
            f = self.filters::<S, 8, 3>(s, f, &mut spill);
        }
        f = self.filters::<S, 4, 3>(s, f, &mut spill);
        self.filters::<S, 1, 8>(s, f, &mut spill);
    }
}

impl Sums<'_> {
    /// Computes the filters from `f` on, M at a time and in strips of V
    /// vectors, until fewer than M are left, and returns the first of them.
    #[inline(always)]
    fn filters<S: Simd, const M: usize, const V: usize>(
        &mut self,
        s: S,
        mut f: usize,
        spill: &mut [f32; 2 * STRIP],
    ) -> usize {
        let (taps, step) = (self.at.len(), self.step);
        let lanes = self.rows * self.apart;
        while let (Some(w), Some(y)) = (
            self.w.get(f * taps..(f + M) * taps),
            self.y.get_mut(f * step..(f + M) * step),
        ) {
            let mut each = w.chunks_exact(taps);
            let w = [(); M].map(|()| each.next().unwrap_or(&[]));
            let mut strip = Strip {
                w,
                x: self.x,
                at: self.at,
                first: 0,
                rows: self.rows,
                columns: self.columns,
                apart: self.apart,
                y,
                step,
            };
            while strip.first < lanes {
                match (lanes - strip.first).div_ceil(S::WIDTH) {
                    1 => strip.compute::<S, 1>(s, spill),
                    2 => strip.compute::<S, 2>(s, spill),
                    3 | 4 if V > 4 => strip.compute::<S, 4>(s, spill),
                    _ => strip.compute::<S, V>(s, spill),
                }
                strip.first += V * S::WIDTH;
            }
            f += M;
        }
        f
    }
}

/// A strip of outputs of M filters.
struct Strip<'a, const M: usize> {
    w: [&'a [[u8; 4]]; M],
    x: &'a [f32],
    at: &'a [usize],
    /// Its first output.
    first: usize,
    /// As in [`Sums`].
    rows: usize,
    columns: usize,
    apart: usize,
    y: &'a mut [f32],
    step: usize,
}

impl<const M: usize> Strip<'_, M> {
    #[inline(always)]
    fn compute<S: Simd, const V: usize>(&mut self, s: S, spill: &mut [f32; 2 * STRIP]) {
        let width = V * S::WIDTH;
        let x = self.x.get(self.first..).unwrap_or(&[]);
        // Of a length that is seen to be the same, so that it is not looked
        // at again for every weight.
        let mut w = [&[][..]; M];
        for (to, w) in w.iter_mut().zip(self.w) {
            let Some(w) = w.get(..self.at.len()) else {
                return;
            };
            *to = w;
        }
        let mut sums = [[s.spread(0.0); V]; M];
        for (i, at) in self.at.iter().enumerate() {
            let Some(x) = x.get(*at..*at + width) else {
                return;
            };
            let mut lanes = [s.spread(0.0); V];
            for (lane, x) in lanes.iter_mut().zip(x.chunks_exact(S::WIDTH)) {
                if let Some(x) = s.wide(x) {
                    *lane = x;
                }
            }
            for (sums, w) in sums.iter_mut().zip(&w) {
                let Some(w) = w.get(i) else {
                    return;
                };
                let w = s.spread(f32::from_le_bytes(*w));
                for (sum, x) in sums.iter_mut().zip(lanes) {
                    *sum = s.fuse(w, x, *sum);
                }
            }
        }
        let y = self.y.chunks_exact_mut(self.step);
        if self.columns == self.apart {
            for (y, sums) in y.zip(sums) {
                let Some(y) = y.get_mut(self.first..self.first + width) else {
                    return;
                };
                for (y, sum) in y.chunks_exact_mut(S::WIDTH).zip(sums) {
                    s.put(sum, y);
                }
            }
            return;
        }
        // The outputs of use are some runs of these. Each is written with
        // what comes after it, where the next then goes.
        let row = self.first / self.apart;
        for (y, sums) in y.zip(sums) {
            for (y, sum) in spill.chunks_exact_mut(S::WIDTH).zip(sums) {
                s.put(sum, y);
            }
            for row in row..self.rows {
                let start = row * self.apart;
                if start >= self.first + width {
                    break;
                }
                let from = start.max(self.first);
                let len = (start + self.columns).saturating_sub(from);
                let to = row * self.columns + (from - start);
                let from = from - self.first;
                if len == 0 {
                    continue;
                }
                let n = if len <= S::WIDTH { S::WIDTH } else { width };
                if let (Some(y), Some(x)) = (y.get_mut(to..to + n), spill.get(from..from + n)) {
                    for (y, x) in y.chunks_exact_mut(S::WIDTH).zip(x.chunks_exact(S::WIDTH)) {
                        if let Some(x) = s.wide(x) {
                            s.put(x, y);
                        }
                    }
                }
            }
        }
    }
}

/// Does the operations that follow to the outputs of a piece.
struct After<'a> {
    c: &'a Fast,
    p: &'a Piece,
    then: &'a [Then<'a>],
    y: &'a mut [f32],
}

impl Job for After<'_> {
    type Out = ();

    #[inline(always)]
    fn run<S: Simd>(self, _: S) {
        let After { c, p, then, y } = self;
        let size = p.size();
        for (f, y) in y
            .chunks_exact_mut(size + SPARE)
            .take(p.filters[1])
            .enumerate()
        {
            let (y, _) = y.split_at_mut(size);
            for t in then {
                let channel = p.group * c.filters + p.filters[0] + f;
                let with = match t.with {
                    With::One => run(t.data, 4, 0, 1),
                    With::Channel => run(t.data, 4, channel, 1),
                    With::Plane => {
                        let first = p.rows[0] * c.columns.output + p.columns[0];
                        run(t.data, 4, first, size)
                    }
                    With::Each => run(t.data, 4, c.place(p, f), size),
                };
                match t.op {
                    Opcode::ADD => combine(y, with, |a, b| a + b),
                    Opcode::MUL => combine(y, with, |a, b| a * b),
                    _ => combine(y, with, Wide::max),
                }
            }
        }
    }
}

/// `y = f(y, x)`, for an x of as many elements as y, or of one.
#[inline(always)]
fn combine(y: &mut [f32], x: &[u8], f: impl Fn(f32, f32) -> f32) {
    if x.len() == 4 {
        let x = f32::get(x);
        y.iter_mut().for_each(|y| *y = f(*y, x));
    } else {
        for (y, x) in y.iter_mut().zip(x.chunks_exact(4)) {
            *y = f(*y, f32::get(x));
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    struct Rand(u64);

    impl Rand {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 >> 11
        }

        /// A number from 1 to `n`.
        fn upto(&mut self, n: usize) -> usize {
            1 + (self.next() % n as u64) as usize
        }

        fn floats(&mut self, n: usize) -> Vec<f32> {
            let one = |r: &mut Rand| (r.next() >> 20) as f32 / (1u64 << 32) as f32 - 0.5;
            (0..n).map(|_| one(self)).collect()
        }
    }

    fn bytes(x: &[f32]) -> Vec<u8> {
        x.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// An axis with a kernel that fits, and padding of up to 3 at each end.
    fn axis(r: &mut Rand, size: usize, kernel: usize) -> Sizes {
        loop {
            let (n, k) = (r.upto(size), r.upto(kernel));
            let (stride, dilation) = (r.upto(4), r.upto(3));
            let (before, after) = (r.upto(4) - 1, r.upto(4) - 1);
            if let Some(room) = (n + before + after).checked_sub((k - 1) * dilation + 1) {
                return [[n, room / stride + 1, k], [stride, dilation, before]];
            }
        }
    }

    /// Every output from its definition, which gives what any level, layout
    /// and division of the work must give, bit for bit.
    fn defined(c: &Fast, x: &[f32], w: &[f32], then: &[(Opcode, With, Vec<f32>)]) -> Vec<f32> {
        let (rows, columns) = (&c.rows, &c.columns);
        let at = |a: &Axis, i: usize, k: usize| {
            let at = (i * a.stride + k * a.dilation).checked_sub(a.before);
            at.filter(|at| *at < a.input)
        };
        let mut out = vec![];
        let filters = c.groups * c.filters;
        for f in 0..c.images * filters {
            let (image, f) = (f / filters, f % filters);
            let group = f / c.filters;
            for i in 0..rows.output * columns.output {
                let (row, column) = (i / columns.output, i % columns.output);
                let mut y = None;
                for tap in 0..c.taps() {
                    let (k, j) = (tap / columns.kernel, tap % columns.kernel);
                    let (ch, k) = (k / rows.kernel, k % rows.kernel);
                    let plane = (image * c.groups + group) * c.channels + ch;
                    let x = match (at(rows, row, k), at(columns, column, j)) {
                        (Some(a), Some(b)) => x[(plane * rows.input + a) * columns.input + b],
                        _ => c.outside,
                    };
                    y = Some(match (c.of, y) {
                        (Of::Products, y) => w[f * c.taps() + tap].mul_add(x, y.unwrap_or(0.0)),
                        (_, None) => x,
                        (Of::Sum, Some(y)) => y + x,
                        (Of::Most, Some(y)) => Wide::max(y, x),
                    });
                }
                let mut y = y.unwrap();
                for (op, with, b) in then {
                    let b = match with {
                        With::One => b[0],
                        With::Channel => b[f],
                        With::Plane => b[i],
                        With::Each => b[out.len()],
                    };
                    y = match *op {
                        Opcode::ADD => y + b,
                        Opcode::MUL => y * b,
                        _ => Wide::max(y, b),
                    };
                }
                out.push(y);
            }
        }
        out
    }

    /// Computes it at every level, for some numbers of threads, a piece at
    /// a time and in any order.
    fn check(c: &Fast, r: &mut Rand, what: &str) {
        let x = r.floats(c.images * c.groups * c.channels * c.rows.input * c.columns.input);
        let w = r.floats(c.groups * c.filters * c.taps());
        let size = c.rows.output * c.columns.output;
        let filters = c.groups * c.filters;
        let then: Vec<_> = (0..r.upto(5) - 1)
            .map(|_| {
                let op = [Opcode::ADD, Opcode::MUL, Opcode::MAX][r.upto(3) - 1];
                let (with, n) = [
                    (With::One, 1),
                    (With::Channel, filters),
                    (With::Plane, size),
                    (With::Each, c.images * filters * size),
                ][r.upto(4) - 1];
                (op, with, r.floats(n))
            })
            .collect();
        let want = defined(c, &x, &w, &then);
        let (x, w) = (bytes(&x), bytes(&w));
        let data: Vec<_> = then.iter().map(|t| bytes(&t.2)).collect();
        let mut inputs = vec![&x];
        inputs.extend((c.of == Of::Products).then_some(&w));
        inputs.extend(&data);
        let inputs: Vec<_> = (inputs.into_iter())
            .map(|data| TensorRef {
                dtype: crate::DType::F32,
                shape: &[],
                data,
            })
            .collect();
        for level in Level::all() {
            for threads in [1, 2, 5] {
                // Small caches, so that small sizes are cut too.
                let c = c.cut(threads, [NEAR, 4000, 500][r.upto(3) - 1]);
                let ops = then.iter().map(|t| (t.0, t.1));
                let operands = Operands::new(&c, ops, &inputs);
                // What was there before is of no account.
                let mut own = Own {
                    x: vec![f32::NAN; 1000],
                    y: vec![f32::NAN; 1000],
                    ..Own::default()
                };
                c.ready(&mut own).unwrap();
                let mut out = vec![0xFF; want.len() * 4];
                let mut order: Vec<usize> = (0..c.pieces()).collect();
                for i in 0..order.len() * (threads - 1).min(1) {
                    order.swap(i, r.upto(c.pieces()) - 1);
                }
                for i in order {
                    c.compute(i, &operands, level, &mut own).unwrap();
                    c.put(i, &own, &mut out);
                }
                let (out, _) = out.as_chunks::<4>();
                for (i, (y, want)) in out.iter().zip(&want).enumerate() {
                    let y = f32::from_le_bytes(*y);
                    assert!(
                        y.to_bits() == want.to_bits(),
                        "{what}: {level:?}, {threads} threads, output {i} is {y}, not {want}: {c:?} {then:?}"
                    );
                }
            }
        }
    }

    const TIMES: usize = if cfg!(debug_assertions) { 40 } else { 600 };

    #[test]
    fn convolutions_give_the_bits_of_their_definition() {
        let mut r = Rand(0x9E37_79B9_7F4A_7C15);
        for i in 0..TIMES {
            let long = [8, 20, 40][i % 3];
            let axes = [axis(&mut r, long, 4), axis(&mut r, 2 * long, 5)];
            let (planes, each) = ([r.upto(2), r.upto(3)], [r.upto(5), r.upto(21)]);
            let c = Fast::of(Of::Products, 0.0, planes, each, axes).unwrap();
            check(&c, &mut r, &format!("case {i}"));
        }
    }

    #[test]
    fn pooling_gives_the_bits_of_its_definition() {
        let mut r = Rand(0xFEED_F00D_5EED_1234);
        for i in 0..TIMES {
            let long = [8, 20, 40][i % 3];
            let axes = [axis(&mut r, long, 4), axis(&mut r, 2 * long, 5)];
            let (op, outside) = [
                (Opcode::MAX, f32::NEG_INFINITY),
                (Opcode::ADD, 0.0),
                (Opcode::MAX, 0.25),
            ][r.upto(3) - 1];
            let c = Fast::pool(op, outside, [r.upto(2), r.upto(9)], axes).unwrap();
            check(&c, &mut r, &format!("case {i}"));
        }
    }

    /// Sizes that pieces, vectors and runs have to be cut for.
    #[test]
    fn sizes_out_of_the_ordinary() {
        let mut r = Rand(77);
        let one = [[1, 1, 1], [1, 1, 0]];
        let axes = [
            // More than a piece may keep, along each axis.
            ([[3, 3, 3], [1, 1, 1]], [[500, 500, 3], [1, 1, 1]], 20),
            (one, [[5000, 4996, 5], [1, 1, 0]], 3),
            ([[900, 300, 3], [3, 1, 0]], one, 50),
            // Far apart.
            ([[70, 2, 3], [5, 32, 0]], [[90, 3, 2], [7, 70, 0]], 3),
            ([[400, 1, 3], [1, 199, 0]], [[300, 2, 4], [1, 99, 0]], 2),
            // Steps longer than the kernel, and all padding.
            ([[50, 5, 2], [12, 1, 0]], [[60, 4, 3], [19, 1, 0]], 4),
            ([[1, 7, 1], [1, 1, 3]], [[1, 40, 2], [2, 1, 40]], 2),
            // A window as large as the input.
            ([[14, 1, 14], [1, 1, 0]], [[14, 1, 14], [1, 1, 0]], 12),
        ];
        for (i, (rows, columns, channels)) in axes.into_iter().enumerate() {
            let c = Fast::of(Of::Products, 0.0, [1, 1], [channels, 9], [rows, columns]);
            check(&c.unwrap(), &mut r, &format!("case {i}"));
            let c = Fast::pool(Opcode::MAX, -1.0, [1, channels], [rows, columns]);
            check(&c.unwrap(), &mut r, &format!("pool {i}"));
        }
    }

    /// No size makes the planning panic or a piece take much memory.
    #[test]
    fn absurd_sizes_do_no_harm() {
        let mut r = Rand(0xABCD_EF01_2345_6789);
        let some = |r: &mut Rand| {
            let near = 1usize << (r.upto(31) - 1);
            (near + r.upto(3)).saturating_sub(2)
        };
        let (mut taken, mut refused) = (0, 0);
        for _ in 0..200_000 {
            let mut axis = || {
                let (n, k) = (some(&mut r), some(&mut r));
                let (stride, dilation) = (some(&mut r), some(&mut r));
                let extent = k.saturating_sub(1) * dilation + 1;
                let before = extent.saturating_sub(n) + some(&mut r);
                let room = n + before - extent.min(n + before);
                let out = room.checked_div(stride).map_or(0, |n| n + 1);
                [[n, out, k], [stride, dilation, before]]
            };
            let axes = [axis(), axis()];
            let (planes, each) = ([r.upto(9), r.upto(99)], [r.upto(999), r.upto(999)]);
            let Some(c) = Fast::of(Of::Products, 0.0, planes, each, axes) else {
                refused += 1;
                continue;
            };
            taken += 1;
            for threads in [1, 2, 64, 1024] {
                let c = c.divided(threads);
                assert!(c.kept(c.piece) <= MOST, "{c:?}");
                assert!(c.work() > 0 && c.together() > 0);
                assert!(c.grid().iter().all(|n| *n > 0), "{c:?}");
            }
        }
        assert!(taken > 1000 && refused > 1000, "{taken} {refused}");
    }
}
