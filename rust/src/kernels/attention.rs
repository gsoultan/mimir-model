//! The fast path of attention (spec/stdlib.md section 6.2), for queries in
//! f32 and keys and values in f32, f16 or bf16.
//!
//! What a query of a head gives is a row of the output. It has the same bits
//! whichever others are computed with it, and keys that a bool mask or
//! `causal` hides at either end are not looked at: with a cache sized for
//! the longest context those are most of them.

use super::composite::{sized, Tick};
use super::dense::{
    add_products, add_rows, aligned, dots, lay, turn, with_cells, Brain, Cells, Full, Half, Rows,
    ABREAST, WIDE,
};
use super::walk::broadcast_strides;
use crate::error::{bail, Result};
use crate::simd::{Job, Level, Row, Simd};
use crate::tensor::{TensorMut, TensorRef};
use crate::DType;

/// `attention.v1` or v2, checked: q is an f32 [B, Hq, Tq, D], k and v are
/// f32, f16 or bf16 [B, Hkv, Tk, D] and [B, Hkv, Tk, Dv], and the mask, a
/// bool or f32, broadcasts to [B, Hq, Tq, Tk].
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

/// Its operands.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Operands<'a> {
    pub(crate) q: &'a TensorRef<'a>,
    pub(crate) k: &'a TensorRef<'a>,
    pub(crate) v: &'a TensorRef<'a>,
    pub(crate) mask: Option<&'a TensorRef<'a>>,
    /// What [`Attention::look`] has found in the mask.
    pub(crate) shown: &'a [Shown],
}

/// Working memory of [`Attention::run`].
#[derive(Debug, Default)]
pub(crate) struct Own {
    /// Scores, sums of values, and queries.
    floats: Vec<f32>,
    panel: Vec<Row>,
}

/// From this many queries on, keys are laid out anew to be multiplied by
/// some of them at a time. The products are defined differently (see
/// `dense.rs`), so that has to depend on the shapes alone.
const MANY: usize = 4;

/// The most queries computed together, and the least; and how many scores
/// may be held for more than those.
const MOST: usize = 96;
const LEAST: usize = 24;
const SCORES: usize = 1 << 17;

/// Whether keys or values of `dt` need no conversion.
pub(crate) fn is_cell(dt: DType) -> bool {
    matches!(dt, DType::F32 | DType::F16 | DType::BF16)
}

impl Attention {
    /// How many queries of a head to compute together. The more there are,
    /// the less it matters what laying out the keys for them takes.
    pub(crate) fn together(&self) -> usize {
        if self.queries < MANY {
            return 1;
        }
        let some = (SCORES / self.keys.max(1)).clamp(LEAST, MOST);
        some - some % (2 * ABREAST)
    }

    /// The f32s for so many queries, and the rows of a panel.
    fn room(&self) -> Result<[usize; 2]> {
        let row = || {
            let keys = self.keys.checked_next_multiple_of(WIDE)?;
            let sums = self.dv.checked_next_multiple_of(16)?;
            keys.checked_add(sums)?.checked_add(self.d)
        };
        let floats = row().and_then(|n| n.checked_mul(self.together())?.checked_add(15));
        // The rows of a block of values, 64 columns after 64 others.
        let rows = self.dv.checked_next_multiple_of(WIDE);
        match (floats, rows) {
            (Some(n), Some(rows)) => Ok([n, rows.max(self.d)]),
            _ => bail!(Overflow, "attention over {} keys", self.keys),
        }
    }

    /// Grows `own` to what [`Attention::run`] needs.
    pub(crate) fn ready(&self, own: &mut Own) -> Result<()> {
        let [floats, rows] = self.room()?;
        sized(&mut own.floats, floats)?;
        sized(&mut own.panel, rows)?;
        Ok(())
    }

    /// Finds what each row of a bool mask shows. Often all heads have the
    /// same rows, so this is done once and not for each.
    pub(crate) fn look(&self, mask: Option<&TensorRef<'_>>, to: &mut Vec<Shown>) -> Result<()> {
        let Some(m) = mask.filter(|m| m.dtype == DType::BOOL) else {
            return Ok(());
        };
        let width = m.shape.last().map_or(1, |n| *n).max(1);
        let rows = m.data.chunks_exact(width);
        for (to, row) in sized(to, rows.len())?.iter_mut().zip(rows) {
            *to = match row {
                // One for all keys.
                [0] => Shown::default(),
                [_] => Shown {
                    from: 0,
                    to: self.keys,
                    all: true,
                },
                _ => Shown::new(row),
            };
        }
        Ok(())
    }

    /// Computes the rows of `out`, whose data may be only some of them: from
    /// row `first` on, there being one for each query of each head.
    pub(crate) fn run(
        &self,
        first: usize,
        x: &Operands<'_>,
        level: Level,
        out: &mut TensorMut<'_>,
        own: &mut Own,
        tick: Tick<'_>,
    ) -> Result<()> {
        if out.data.is_empty() {
            return Ok(());
        }
        self.ready(own)?;
        let mask = match x.mask {
            Some(m) => match (&*broadcast_strides(m.shape)?, m.shape) {
                ([batch, head, query, _], [.., keys]) => {
                    let width = (*keys).max(1);
                    let mask = Mask {
                        bools: m.dtype == DType::BOOL,
                        data: m.data,
                        width,
                        first: 0,
                        step: query / width,
                    };
                    Some((mask, batch / width, head / width))
                }
                _ => bail!(InvalidOp, "a mask of rank {}", m.shape.len()),
            },
            None => None,
        };
        let row = self.dv * 4;
        let (mut at, mut left) = (first, &mut *out.data);
        while !left.is_empty() {
            tick()?;
            let (head, i) = (at / self.queries, at % self.queries);
            let count = self.together().min(self.queries - i).min(left.len() / row);
            let Some((out, rest)) = left.split_at_mut_checked(count * row) else {
                break;
            };
            if count == 0 {
                break;
            }
            let (batch, h) = (head / self.heads, head % self.heads);
            let kv = batch * self.kv_heads + h / (self.heads / self.kv_heads);
            level.run(Queries {
                a: self,
                first: i,
                count,
                q: part(x.q, head * self.queries + i, count, self.d),
                k: (x.k.dtype, part(x.k, kv * self.keys, self.keys, self.d)),
                v: (x.v.dtype, part(x.v, kv * self.keys, self.keys, self.dv)),
                mask: mask.map(|(m, batches, heads)| Mask {
                    first: batch * batches + h * heads,
                    ..m
                }),
                shown: x.shown,
                out,
                own: &mut *own,
            });
            (at, left) = (at + count, rest);
        }
        Ok(())
    }
}

/// `count` rows of `width` elements, from row `first` on.
fn part<'t>(t: &TensorRef<'t>, first: usize, count: usize, width: usize) -> &'t [u8] {
    let bytes = width * t.dtype.block_bytes() as usize;
    let rows = t.data.get(first * bytes..(first + count) * bytes);
    rows.unwrap_or(&[])
}

/// What a row of a bool mask shows.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Shown {
    /// The first key, and the one after the last; both 0 if there is none.
    from: usize,
    to: usize,
    /// Whether it shows all between.
    all: bool,
}

impl Shown {
    fn new(row: &[u8]) -> Shown {
        // An array compares at once.
        let none = |c: &[u8]| c.first_chunk::<32>() == Some(&[0; 32]);
        let mut to = row.len();
        for c in row.rchunks(32) {
            if none(c) {
                to -= 32;
                continue;
            }
            to -= c.iter().rev().take_while(|m| **m == 0).count();
            if c.iter().any(|m| *m != 0) {
                break;
            }
        }
        let mut from = 0;
        for c in row.get(..to).unwrap_or(&[]).chunks(32) {
            if none(c) {
                from += 32;
                continue;
            }
            from += c.iter().take_while(|m| **m == 0).count();
            if c.iter().any(|m| *m != 0) {
                break;
            }
        }
        let inside = row.get(from..to).unwrap_or(&[]);
        Shown {
            from,
            to,
            all: inside.iter().fold(true, |all, m| all & (*m != 0)),
        }
    }
}

/// The mask of a head.
#[derive(Clone, Copy)]
struct Mask<'a> {
    bools: bool,
    data: &'a [u8],
    /// Elements of a row: one for each key, or one for all.
    width: usize,
    /// The row of the first query, and how many further that of the next is.
    first: usize,
    step: usize,
}

/// Some queries of a head.
struct Queries<'a, 'b> {
    a: &'a Attention,
    first: usize,
    count: usize,
    /// Their elements.
    q: &'a [u8],
    /// All of the head's.
    k: (DType, &'a [u8]),
    v: (DType, &'a [u8]),
    mask: Option<Mask<'a>>,
    shown: &'a [Shown],
    out: &'b mut [u8],
    own: &'b mut Own,
}

/// What a query sees.
#[derive(Clone, Copy, Default)]
struct Seen {
    /// The first key it may see, and the one after the last; both 0 if it
    /// sees none. If not `all`, the mask hides some between.
    from: usize,
    to: usize,
    all: bool,
    /// The sum of its weights, which is not finite if a score is NaN or
    /// infinite, or there is none: the canonical body gives NaN then.
    sum: f32,
}

impl Seen {
    /// The part of `keys` that is seen.
    #[inline(always)]
    fn of(&self, (from, to): (usize, usize)) -> (usize, usize) {
        let from = self.from.clamp(from, to);
        (from, self.to.clamp(from, to))
    }
}

impl Job for Queries<'_, '_> {
    type Out = ();

    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let a = self.a;
        let mut seen = [Seen::default(); MOST];
        let seen = seen.get_mut(..self.count).unwrap_or(&mut []);
        let (mut from, mut to) = (usize::MAX, 0);
        for (i, seen) in seen.iter_mut().enumerate() {
            *seen = self.sees(self.first + i);
            if seen.to > 0 {
                (from, to) = (from.min(seen.from), to.max(seen.to));
            }
        }
        // Scores begin with that of a key whose number is a multiple of 64,
        // so that each is in the same lane whoever is computed with it.
        let from = from.min(to) / WIDE * WIDE;
        let width = (to - from).next_multiple_of(WIDE);
        let columns = a.dv.next_multiple_of(16);
        let sizes = [width, columns, a.d].map(|n| n * self.count);
        let floats = aligned(&mut self.own.floats, sizes.iter().sum());
        let (scores, rest) = floats.split_at_mut(sizes[0].min(floats.len()));
        let (sums, q) = rest.split_at_mut(sizes[1].min(rest.len()));
        if width > 0 {
            let mut work = Work {
                a,
                keys: (from, to),
                panel: &mut self.own.panel,
                scores: &mut *scores,
                width,
            };
            Full(self.q.as_chunks().0).copy(s, 0, q);
            work.multiply(s, q, self.k, seen);
            for (i, seen) in seen.iter_mut().enumerate() {
                let i = (i, self.first + i);
                seen.sum = work.soften(s, i, self.mask, seen);
            }
            sums.fill(0.0);
            work.weigh(s, self.v, seen, sums);
        }
        let rows = self.out.chunks_exact_mut(a.dv * 4);
        for ((out, sums), seen) in rows.zip(sums.chunks_exact(columns)).zip(seen) {
            let out = out.as_chunks_mut::<4>().0;
            if width == 0 || !seen.sum.is_finite() {
                out.fill(f32::NAN.to_le_bytes());
                continue;
            }
            let by = s.splat(seen.sum);
            let mut wide = out.chunks_exact_mut(S::WIDTH);
            for (out, x) in (&mut wide).zip(sums.chunks_exact(S::WIDTH)) {
                if let Some(x) = s.wide(x) {
                    s.put_le(s.div(x, by), out);
                }
            }
            let done = a.dv / S::WIDTH * S::WIDTH;
            for (out, x) in wide.into_remainder().iter_mut().zip(sums.iter().skip(done)) {
                *out = (x / seen.sum).to_le_bytes();
            }
        }
    }
}

impl Queries<'_, '_> {
    /// The keys that query `i` of the head sees.
    #[inline(always)]
    fn sees(&self, i: usize) -> Seen {
        let keys = self.a.keys;
        let mut seen = Seen {
            from: 0,
            to: keys,
            all: true,
            sum: f32::NAN,
        };
        if let Some(m) = self.mask.filter(|m| m.bools) {
            let shown = self.shown.get(m.first + i * m.step);
            let Shown { from, to, all } = shown.copied().unwrap_or_default();
            (seen.from, seen.to, seen.all) = (from, to, all);
        }
        if self.a.causal {
            // Key j if j <= i + (keys - queries).
            let end = (i + keys + 1).saturating_sub(self.a.queries);
            seen.to = seen.to.min(end);
        }
        if seen.from >= seen.to {
            (seen.from, seen.to) = (0, 0);
        }
        seen
    }
}

/// What the steps of some queries have in common.
struct Work<'a> {
    a: &'a Attention,
    /// The keys that any of them sees, from a multiple of 64 on.
    keys: (usize, usize),
    panel: &'a mut Vec<Row>,
    /// The scores of the first query with those keys, and then those of the
    /// next, `width` later.
    scores: &'a mut [f32],
    width: usize,
}

impl Work<'_> {
    /// Sets the scores to the products of queries and keys. Of keys that a
    /// query does not see they may be anything.
    #[inline(always)]
    fn multiply<S: Simd>(&mut self, s: S, q: &[f32], k: (DType, &[u8]), seen: &[Seen]) {
        let (a, (from, to), width) = (self.a, self.keys, self.width);
        if a.queries < MANY {
            let rows = q
                .chunks_exact(a.d.max(1))
                .zip(self.scores.chunks_exact_mut(width));
            for ((q, y), seen) in rows.zip(seen).filter(|(_, seen)| seen.to > 0) {
                if let Some(y) = y.get_mut(seen.from - from..seen.to - from) {
                    with_cells!(k.0, k.1, k => dots(s, q, k, seen.from * a.d, y));
                }
            }
            return;
        }
        let panel = self.panel.get_mut(..a.d).unwrap_or(&mut []);
        for at in (from..to).step_by(WIDE) {
            let block = (at, to.min(at + WIDE));
            with_cells!(k.0, k.1, k => turn(s, k, (at * a.d, a.d), block.1 - at, panel));
            for (n, some) in seen.chunks(ABREAST).enumerate() {
                // The keys that any of these sees.
                let (mut first, mut end) = (block.1, at);
                for (from, to) in some.iter().map(|q| q.of(block)) {
                    if from < to {
                        (first, end) = (first.min(from), end.max(to));
                    }
                }
                if first >= end {
                    continue;
                }
                let (i, first) = (n * ABREAST, first / 16 * 16);
                let y = self.scores.get_mut(i * width + first - from..);
                let rows = Rows {
                    a: q.get(i * a.d..).unwrap_or(&[]),
                    a_step: a.d,
                    count: some.len(),
                    y: y.unwrap_or(&mut []),
                    y_step: width,
                };
                add_products(s, rows, panel, first - at..end - at, true);
            }
        }
    }

    /// Makes weights of the scores of a query: `e^(score - m)`, `m` being
    /// the largest, for the keys that it sees, and 0 for others near them.
    /// Returns their sum. The query is the first of `i` here, and the second
    /// of its head.
    #[inline(always)]
    fn soften<S: Simd>(
        &mut self,
        s: S,
        i: (usize, usize),
        mask: Option<Mask<'_>>,
        seen: &Seen,
    ) -> f32 {
        let start = i.0 * self.width + seen.from / 16 * 16;
        let end = i.0 * self.width + seen.to.next_multiple_of(16);
        let from = self.keys.0;
        let some = self
            .scores
            .get_mut(start.wrapping_sub(from)..end.wrapping_sub(from));
        let Some(scores) = some.filter(|_| seen.to > 0) else {
            return f32::NAN;
        };
        let a = self.a;
        let scale = s.splat(a.scale);
        let (cap, inv) = (s.splat(a.softcap), s.splat(1.0 / a.softcap));
        for y in scores.chunks_exact_mut(S::WIDTH) {
            if let Some(x) = s.wide(y) {
                let mut x = s.mul(x, scale);
                if a.softcap > 0.0 {
                    x = s.mul(cap, s.tanh(s.mul(x, inv)));
                }
                s.put(x, y);
            }
        }
        let (before, rest) = scores.split_at_mut(seen.from % 16);
        let (inside, after) = rest.split_at_mut((seen.to - seen.from).min(rest.len()));
        before.fill(f32::NEG_INFINITY);
        after.fill(f32::NEG_INFINITY);
        if let Some(m) = mask.filter(|m| !m.bools || !seen.all) {
            m.apply(i.1, seen, inside);
        }

        // The largest.
        let mut most = [s.splat(f32::NEG_INFINITY); 4];
        for y in scores.chunks(4 * S::WIDTH) {
            for (y, most) in y.chunks_exact(S::WIDTH).zip(&mut most) {
                if let Some(y) = s.wide(y) {
                    *most = s.max(y, *most);
                }
            }
        }
        let [m0, m1, m2, m3] = most;
        let mut lanes = [f32::NEG_INFINITY; 16];
        s.put(s.max(s.max(m0, m1), s.max(m2, m3)), &mut lanes);
        let most = lanes.iter().fold(f32::NEG_INFINITY, |a, b| a.max(*b));
        if !most.is_finite() {
            return f32::NAN;
        }

        let (m, far, zero) = (s.splat(most), s.splat(87.0), s.splat(0.0));
        let (mut sums, mut all) = ([zero; 2], [zero; 2]);
        for y in scores.chunks_exact_mut(16) {
            let lanes = y.chunks_exact_mut(S::WIDTH).zip(&mut sums).zip(&mut all);
            for ((y, sum), all) in lanes {
                if let Some(x) = s.wide(y) {
                    let d = s.sub(x, m);
                    // Too small to matter, down to e^-infinity.
                    let e = s.by_sign(s.add(d, far), power(s, d), zero);
                    *sum = s.add(*sum, e);
                    // NaN if one of them is.
                    *all = s.add(*all, d);
                    s.put(e, y);
                }
            }
        }
        if s.sum(s.fold(&all)).is_nan() {
            return f32::NAN;
        }
        s.sum(s.fold(&sums))
    }

    /// Adds to a row of `sums` for each query the values of the keys it
    /// sees, each times its weight, one key after another.
    #[inline(always)]
    fn weigh<S: Simd>(&mut self, s: S, v: (DType, &[u8]), seen: &[Seen], sums: &mut [f32]) {
        let (dv, (from, to), width) = (self.a.dv, self.keys, self.width);
        if let ([seen], 0) = (seen, dv % 16) {
            // The same, and without another place for the values.
            let weights = self.scores.get(seen.from.wrapping_sub(from)..);
            let weights = weights.and_then(|w| w.get(..seen.to - seen.from));
            let Some(weights) = weights.filter(|_| seen.sum.is_finite()) else {
                return;
            };
            for (n, y) in sums.chunks_mut(WIDE).enumerate() {
                let at = (seen.from * dv + n * WIDE, dv);
                with_cells!(v.0, v.1, v => add_rows(s, weights, v, at, y));
            }
            return;
        }
        let step = dv.next_multiple_of(16);
        for at in (from..to).step_by(WIDE) {
            let block = (at, to.min(at + WIDE));
            for column in (0..dv).step_by(WIDE) {
                let columns = WIDE.min(dv - column);
                let panel = self.panel.get_mut(..block.1 - at).unwrap_or(&mut []);
                with_cells!(v.0, v.1, v => lay(s, v, (at * dv + column, dv), columns, panel));
                for (n, some) in seen.chunks(ABREAST).enumerate() {
                    for p in pieces(some, block) {
                        if p.from >= p.to {
                            continue;
                        }
                        let i = n * ABREAST + p.query;
                        let a = self.scores.get(i * width + p.from - from..);
                        let y = sums.get_mut(i * step + column..);
                        let rows = Rows {
                            a: a.unwrap_or(&[]),
                            a_step: width,
                            count: p.count,
                            y: y.unwrap_or(&mut []),
                            y_step: step,
                        };
                        let b = panel.get(p.from - at..p.to - at).unwrap_or(&[]);
                        add_products(s, rows, b, 0..columns, false);
                    }
                }
            }
        }
    }
}

/// Keys that some queries see: none if `from` is not before `to`.
#[derive(Clone, Copy, Default)]
struct Piece {
    /// The first of the queries, and how many there are.
    query: usize,
    count: usize,
    from: usize,
    to: usize,
}

/// What to do for some queries with a block of keys: those that all of them
/// see they take together, and the rest one by one. Queries without a sum
/// take what comes.
#[inline(always)]
fn pieces(seen: &[Seen], block: (usize, usize)) -> [Piece; 2 * ABREAST + 1] {
    let mut all = [Piece::default(); 2 * ABREAST + 1];
    let (mut first, mut end, mut some) = (block.0, block.1, false);
    for q in seen.iter().filter(|q| q.sum.is_finite()) {
        let (from, to) = q.of(block);
        (first, end, some) = (first.max(from), end.min(to), true);
    }
    if !some {
        return all;
    }
    if first >= end {
        (first, end) = (block.1, block.1);
    }
    let (before, rest) = all.split_at_mut(ABREAST);
    let Some((common, after)) = rest.split_first_mut() else {
        return all;
    };
    *common = Piece {
        query: 0,
        count: seen.len(),
        from: first,
        to: end,
    };
    for (i, (q, (before, after))) in seen.iter().zip(before.iter_mut().zip(after)).enumerate() {
        if !q.sum.is_finite() {
            continue;
        }
        let (from, to) = q.of(block);
        let piece = |from, to| Piece {
            query: i,
            count: 1,
            from,
            to,
        };
        *before = piece(from, first.min(to));
        *after = piece(end, to);
    }
    all
}

impl Mask<'_> {
    /// Hides scores of query `i` of the head, or adds to them. They begin
    /// with that of the first key it sees.
    #[inline(always)]
    fn apply(&self, i: usize, seen: &Seen, scores: &mut [f32]) {
        let row = (self.first + i * self.step) * self.width;
        if self.bools {
            let mask = self.data.get(row + seen.from..row + seen.to);
            for (y, m) in scores.iter_mut().zip(mask.unwrap_or(&[])) {
                *y = if *m == 0 { f32::NEG_INFINITY } else { *y };
            }
            return;
        }
        let mask = self.data.as_chunks::<4>().0;
        let mask = mask.get(row..row + self.width).unwrap_or(&[]);
        if let [m] = mask {
            let add = f32::from_le_bytes(*m);
            scores.iter_mut().for_each(|y| *y += add);
            return;
        }
        for (y, m) in scores.iter_mut().zip(mask.iter().skip(seen.from)) {
            *y += f32::from_le_bytes(*m);
        }
    }
}

/// `e^x` for x from -87 to 0, to within 4 units of `2^-24`; for a smaller x
/// or NaN, some number.
#[inline(always)]
fn power<S: Simd>(s: S, x: S::W) -> S::W {
    // ln 2 in two parts; products of the first with n are exact.
    const HIGH: f32 = 355.0 / 512.0;
    const LOW: f32 = -2.121_944_4e-4;
    // Added and taken away, it rounds to a whole number.
    let magic = s.splat(12_582_912.0);
    let t = s.fuse(x, s.splat(std::f32::consts::LOG2_E), magic);
    let n = s.sub(t, magic);
    let r = s.fuse(n, s.splat(-HIGH), x);
    let r = s.fuse(n, s.splat(-LOW), r);
    // Of all such sums the one that is nearest where it is furthest off.
    let mut y = s.splat(0.008_312_52);
    for c in [0.041_890_157, 0.166_671_15, 0.499_992_3, 1.0, 1.0] {
        y = s.fuse(y, r, s.splat(c));
    }
    s.raise(y, t)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::random::{bits, bytes, Rand};
    use crate::simd::{Floats, Plain};

    /// Now and then makes one number NaN, infinite or very large.
    fn spoil(r: &mut Rand, x: &mut [f32]) {
        if r.once_in(6) {
            let odd = [f32::NAN, f32::INFINITY, 1e38][r.upto(3) - 1];
            let odd = if r.once_in(2) { -odd } else { odd }; // NaN too
            x[r.upto(x.len()) - 1] = odd;
        }
    }

    /// Numbers of a dtype, and the f32s they are.
    fn cells(r: &mut Rand, dt: DType, n: usize) -> (Vec<u8>, Vec<f32>) {
        let mut x = r.floats(n);
        spoil(r, &mut x);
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

    /// The sum of numbers in a power of two of lanes, those half as many
    /// apart first.
    fn add_up(lanes: &mut [f32]) -> f32 {
        let mut half = lanes.len() / 2;
        while half > 0 {
            for i in 0..half {
                lanes[i] += lanes[i + half];
            }
            half /= 2;
        }
        lanes[0]
    }

    /// One row of the output from its definition: what query q gives with
    /// keys `from..to`, of which `add` is what to add to each score if the
    /// key is not hidden.
    fn defined(
        a: &Attention,
        q: &[f32],
        [k, v]: [&[f32]; 2],
        (from, to): (usize, usize),
        add: &[Option<f32>],
    ) -> Vec<f32> {
        let nothing = vec![f32::NAN; a.dv];
        let score = |j: usize| {
            let terms = q.iter().zip(&k[j * a.d..][..a.d]);
            let score = if a.queries < MANY {
                let mut lanes = [0f32; 64];
                for (i, (q, k)) in terms.enumerate() {
                    lanes[i % 64] = q.mul_add(*k, lanes[i % 64]);
                }
                add_up(&mut lanes)
            } else {
                terms.fold(0f32, |y, (q, k)| q.mul_add(*k, y))
            };
            let mut x = score * a.scale;
            if a.softcap > 0.0 {
                x = a.softcap * Plain.tanh([x * (1.0 / a.softcap); 8])[0];
            }
            add[j].map_or(f32::NEG_INFINITY, |add| x + add)
        };
        let scores: Vec<_> = (from..to).map(score).collect();
        let most = scores.iter().fold(f32::NEG_INFINITY, |m, x| m.max(*x));
        if !most.is_finite() || scores.iter().any(|x| x.is_nan()) {
            return nothing;
        }
        let weigh = |x: &f32| match x - most {
            d if d + 87.0 >= 0.0 => power(Plain, [d; 8])[0],
            _ => 0.0,
        };
        let weights: Vec<_> = scores.iter().map(weigh).collect();
        let mut lanes = [0f32; 16];
        for (j, w) in (from..).zip(&weights) {
            lanes[j % 16] += w;
        }
        let sum = add_up(&mut lanes);
        let column = |c: usize| {
            let terms = (from..).zip(&weights);
            terms.fold(0f32, |y, (j, w)| w.mul_add(v[j * a.dv + c], y)) / sum
        };
        (0..a.dv).map(column).collect()
    }

    const TIMES: usize = if cfg!(debug_assertions) { 24 } else { 900 };

    #[test]
    fn any_level_and_any_part_gives_the_bits_of_the_definition() {
        let mut r = Rand(0x0F1E_2D3C_4B5A_6978);
        for case in 0..TIMES {
            let (batch, groups, kv_heads) = (r.upto(2), r.upto(2), r.upto(2));
            let queries = [r.upto(3), r.upto(16), r.upto(110)][case % 3];
            let a = Attention {
                scale: [0.3, 1.0, 40.0][r.upto(3) - 1],
                causal: r.once_in(2),
                softcap: if r.once_in(5) { 3.0 } else { 0.0 },
                heads: groups * kv_heads,
                kv_heads,
                queries,
                keys: queries + [0, r.upto(20), r.upto(200)][r.upto(3) - 1],
                d: r.upto(70),
                dv: [16 * r.upto(5), r.upto(150)][r.upto(2) - 1],
            };
            let dt = [DType::F32, DType::F16, DType::BF16][r.upto(3) - 1];
            let rows = batch * a.heads * a.queries;
            let mut q = r.floats(rows * a.d);
            let (kd, k) = cells(&mut r, dt, batch * a.kv_heads * a.keys * a.d);
            let (vd, v) = cells(&mut r, dt, batch * a.kv_heads * a.keys * a.dv);
            spoil(&mut r, &mut q);

            // A mask of bools or of f32s, the same along some of the axes.
            let full = [batch, a.heads, a.queries, a.keys];
            let shape = full.map(|n| if r.once_in(3) { 1 } else { n });
            let (kind, n) = (r.upto(4), shape.iter().product());
            let (lo, hi) = (r.upto(shape[3]) - 1, r.upto(shape[3]));
            let often = r.upto(40) + 1;
            let shows: Vec<bool> = (0..n)
                .map(|i| match i % shape[3] {
                    // Hidden at the ends, as in a cache, or anywhere.
                    at if kind == 2 => at >= lo && at < hi,
                    _ => !r.once_in(often),
                })
                .collect();
            let mut adds: Vec<f32> = r.floats(n).iter().map(|x| x * 9.0).collect();
            spoil(&mut r, &mut adds);
            let data = match kind {
                1 | 2 => shows.iter().map(|x| u8::from(*x)).collect(),
                _ => bytes(&adds),
            };
            let mask = TensorRef {
                dtype: [DType::BOOL, DType::F32][usize::from(kind == 3)],
                shape: &shape,
                data: &data,
            };
            let mask = (kind < 4).then_some(&mask);
            let add = |head: usize, i: usize, j: usize| {
                let at = [head / a.heads, head % a.heads, i, j]
                    .into_iter()
                    .zip(shape);
                let at = at.fold(0, |at, (i, n)| at * n + if n == 1 { 0 } else { i });
                match kind {
                    1 | 2 => shows[at].then_some(0.0),
                    3 => Some(adds[at]),
                    _ => Some(0.0),
                }
            };

            let want: Vec<_> = (0..rows)
                .flat_map(|row| {
                    let (head, i) = (row / a.queries, row % a.queries);
                    let (b, h) = (head / a.heads, head % a.heads);
                    let kv = (b * a.kv_heads + h / groups) * a.keys;
                    let add: Vec<_> = (0..a.keys).map(|j| add(head, i, j)).collect();
                    // The keys from the first to the last that the mask
                    // shows, but for those after the query. Values of others
                    // do not matter, whatever they are.
                    let shown = |j: &usize| add[*j].is_some();
                    let from = (0..a.keys).find(shown).unwrap_or(0);
                    let to = (0..a.keys).rfind(shown).map_or(0, |last| last + 1);
                    let after = i + 1 + a.keys - a.queries;
                    let to = if a.causal { to.min(after) } else { to };
                    let kv = [&k[kv * a.d..], &v[kv * a.dv..]];
                    defined(&a, &q[row * a.d..][..a.d], kv, (from, to), &add)
                })
                .map(bits)
                .collect();

            let q = bytes(&q);
            let of = |dtype, data| TensorRef {
                dtype,
                shape: &[],
                data,
            };
            let (qt, kt, vt) = (of(DType::F32, &q), of(dt, &kd), of(dt, &vd));
            for level in Level::all() {
                for parts in [1, 7] {
                    let mut shown = vec![Shown {
                        from: 9,
                        to: 9,
                        all: true,
                    }];
                    a.look(mask, &mut shown).unwrap();
                    let operands = Operands {
                        q: &qt,
                        k: &kt,
                        v: &vt,
                        mask,
                        shown: &shown,
                    };
                    // What was there before is of no account.
                    let mut own = Own {
                        floats: vec![f32::NAN; 5000],
                        panel: vec![Row([f32::NAN; 64]); 100],
                    };
                    let row = a.dv * 4;
                    let mut out = vec![0xAA; rows * row];
                    let mut first = 0;
                    while first < rows {
                        let count = r.upto(rows.div_ceil(parts)).min(rows - first);
                        let count = if parts == 1 { rows } else { count };
                        let mut to = TensorMut {
                            dtype: DType::F32,
                            shape: &[],
                            data: &mut out[first * row..(first + count) * row],
                        };
                        a.run(first, &operands, level, &mut to, &mut own, &|| Ok(()))
                            .unwrap();
                        first += count;
                    }
                    let out = out.as_chunks().0.iter();
                    let out = out.map(|y| bits(f32::from_le_bytes(*y)));
                    for (at, (y, want)) in out.zip(&want).enumerate() {
                        let (row, c) = (at / a.dv, at % a.dv);
                        assert!(
                            y == *want,
                            "case {case}, {level:?} in {parts}: {row} {c} is {}, not {}: {a:?}",
                            f32::from_bits(y),
                            f32::from_bits(*want),
                        );
                    }
                }
            }
        }
    }

    /// The weights are close to e^x, down to where they do not matter.
    #[test]
    fn powers_are_close() {
        let mut most = 0f64;
        for i in 0..=87_000 {
            let x = -(i as f32) / 1000.0;
            let want = f64::from(x).exp();
            let off = f64::from(power(Plain, [x; 8])[0]) / want - 1.0;
            most = most.max(off.abs() * f64::from(1 << 24));
        }
        assert!(most < 4.0, "{most} units");
    }
}
