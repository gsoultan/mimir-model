//! Products of k-quants with activations rounded to 8 bits in blocks of 256,
//! as `dequant_matmul_a8` allows them (spec/stdlib.md section 3.4).
//!
//! For a block of 256 weights and activations, `n` is the sum of the
//! products of the weights' integers, their scales and the activations'
//! integers, and `m` that of the minimums and the activations' integers.
//! Both are exact. Then `y += (n * d - m * dmin) * dx`, rounded as
//! [`Simd::settle`] says, block after block from 0. That is all there is to
//! a product, so it has the same bits however it is computed: by which
//! instructions, with how many other rows, by which thread.
//!
//! Activations are multiplied 16 rows at a time, by 16 rows of weights or by
//! 4. The few rows left over, and the one row of a model that writes a word
//! after another, are multiplied one by one.

use super::composite::sized;
use super::fast::{arrays, dot, dot_exact};
use crate::error::Result;
use crate::simd::{
    Factors, Group, Job, Last, Level, Margin, Planes, Ready, Scaled, Simd, Sums, Tile,
};
use crate::DType;

/// Rows that are multiplied together.
const ABREAST: usize = 16;

/// As many rows take less time one by one.
const FEW: usize = 3;

/// The activations that go over all rows of weights together, in bytes. They
/// should stay in the cache of a core meanwhile.
const NEAR: usize = 1 << 20;

/// How far ahead weights are asked for, which takes longer than multiplying
/// them when they come from memory.
const AHEAD: usize = 4096;

/// Rows of activations rounded to 8 bits: each block of 256 is integers `q`
/// and a scale `d` with `|x - d q| <= d / 2`, `d` being the block's largest
/// magnitude over 127.
#[derive(Debug, Default)]
pub(crate) struct Acts {
    /// The blocks of a row.
    blocks: usize,
    rows: usize,
    /// How many rows are in groups. The rest are in `singles`.
    grouped: usize,
    /// The blocks of the first group, then those of the second, and so on.
    groups: Vec<Group>,
    margins: Vec<Margin>,
    /// The blocks of the first row left over, then those of the next.
    singles: Vec<Single>,
    /// Whether each row could be rounded, and whether all could.
    ok: Vec<bool>,
    all_ok: bool,
}

/// A block of a row.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
struct Single {
    q: [[[u8; 32]; 2]; 4],
    /// The sum of each 16.
    sums: [i16; 16],
    d: f32,
}

impl Single {
    /// 64 of the integers, and the sum of each 16.
    #[inline(always)]
    fn quarter(&self, i: usize) -> Option<(&[[u8; 32]; 2], &[i16; 4])> {
        Some((self.q.get(i)?, self.sums.as_chunks().0.get(i)?))
    }
}

impl Default for Single {
    fn default() -> Self {
        Single {
            q: [[[0; 32]; 2]; 4],
            sums: [0; 16],
            d: 0.0,
        }
    }
}

impl Default for Margin {
    fn default() -> Self {
        Margin {
            sums: [[[0; 2]; 16]; 8],
            d: [0.0; 16],
        }
    }
}

impl Default for Tile {
    fn default() -> Self {
        Tile([[0.0; 16]; 16])
    }
}

/// Whether weights of this dtype are multiplied here, by activations with a
/// scale for each `block`.
pub(crate) fn takes(w: DType, block: usize) -> bool {
    block == 256 && matches!(w, DType::Q4_K | DType::Q6_K)
}

/// How many of `rows` rows are multiplied in groups.
fn grouped(rows: usize) -> usize {
    match rows % ABREAST {
        1..=FEW => rows - rows % ABREAST,
        _ => rows,
    }
}

/// The tiles and the f32s of [`Products`] for `count` rows of weights and
/// `rows` of activations.
pub(crate) fn room(count: usize, rows: usize) -> Option<[usize; 2]> {
    let grouped = grouped(rows);
    let tiles = count
        .div_ceil(ABREAST)
        .checked_mul(grouped.div_ceil(ABREAST))?;
    Some([tiles, count.checked_mul(rows - grouped)?])
}

impl Acts {
    /// Rounds the rows of x, of k f32s each, to be multiplied by weights of
    /// dtype `w`. Rows with values that are not finite, or so large or small
    /// that the scales would not do, are left for the f32 product.
    pub(crate) fn set(&mut self, level: Level, x: &[u8], k: usize, w: DType) -> Result<()> {
        let blocks = k / 256;
        self.blocks = blocks;
        self.rows = (x.len() / 4).checked_div(k).unwrap_or(0);
        self.grouped = grouped(self.rows);
        let ok = sized(&mut self.ok, self.rows)?;
        ok.fill(true);
        let groups = self.grouped.div_ceil(ABREAST) * blocks;
        let singles = (self.rows - self.grouped) * blocks;
        level.run(Round {
            x: x.as_chunks().0.as_chunks().0,
            blocks,
            groups: sized(&mut self.groups, groups)?,
            margins: sized(&mut self.margins, groups)?,
            singles: sized(&mut self.singles, singles)?,
            ok: &mut *ok,
            by_16: w == DType::Q6_K,
        });
        self.all_ok = ok.iter().all(|ok| *ok);
        Ok(())
    }

    fn groups(&self) -> usize {
        self.grouped.div_ceil(ABREAST)
    }
}

/// Rounds rows (see [`Acts::set`]).
struct Round<'a> {
    x: &'a [[[u8; 4]; 256]],
    blocks: usize,
    groups: &'a mut [Group],
    margins: &'a mut [Margin],
    singles: &'a mut [Single],
    ok: &'a mut [bool],
    /// Whether to sum each 16 activations, and not each 32.
    by_16: bool,
}

impl Job for Round<'_> {
    type Out = ();

    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        let blocks = self.blocks.max(1);
        let grouped = self.groups.len() / blocks * ABREAST;
        let (xs, rest) = self.x.split_at(self.x.len().min(grouped * blocks));
        let (oks, ok_rest) = self.ok.split_at_mut(self.ok.len().min(grouped));
        let groups = self.groups.chunks_exact_mut(blocks);
        let groups = groups.zip(self.margins.chunks_exact_mut(blocks));
        let rows = xs.chunks(ABREAST * blocks).zip(oks.chunks_mut(ABREAST));
        for ((groups, margins), (x, ok)) in groups.zip(rows) {
            for (b, (group, margin)) in groups.iter_mut().zip(margins).enumerate() {
                // Rows that are not there are zeros.
                let mut q = [[0; 256]; ABREAST];
                margin.d = [0.0; 16];
                let rows = x.iter().skip(b).step_by(blocks).zip(ok.iter_mut());
                for ((x, ok), (q, d)) in rows.zip(q.iter_mut().zip(&mut margin.d)) {
                    *ok &= round(x, q, d);
                }
                interleave(s, &q, group);
                sum(s, group, self.by_16, margin);
            }
        }
        let rows = rest
            .chunks(blocks)
            .zip(self.singles.chunks_exact_mut(blocks));
        for ((x, to), ok) in rows.zip(ok_rest) {
            for (x, to) in x.iter().zip(to) {
                let mut q = [0; 256];
                *ok &= round(x, &mut q, &mut to.d);
                for (to, q) in to.q.as_flattened_mut().iter_mut().zip(arrays(&q)) {
                    *to = *q;
                }
                for (sum, q) in to.sums.iter_mut().zip(arrays::<16, _>(&q)) {
                    *sum = q.iter().map(|&q| i16::from(q as i8)).sum();
                }
            }
        }
    }
}

/// The largest magnitude that is rounded: above it, sums could overflow
/// where the exact product would not.
const LARGE: u32 = 0x5D80_0000; // 2^60
/// The smallest: below it the inverse scale could overflow.
const SMALL: u32 = 0x0D80_0000; // 2^-100

/// Rounds a block, or sets it to zeros and returns false.
#[inline(always)]
fn round(x: &[[u8; 4]; 256], q: &mut [u8; 256], d: &mut f32) -> bool {
    // Compared as integers, NaN is the largest of all.
    let mut most = 0u32;
    for x in x {
        most = most.max(u32::from_le_bytes(*x) & 0x7FFF_FFFF);
    }
    if !(SMALL..=LARGE).contains(&most) {
        q.fill(0);
        *d = 0.0;
        return most == 0;
    }
    // Added to a small number, it leaves the number rounded to nearest, ties
    // to even, in the low bits.
    const MAGIC: f32 = 12_582_912.0; // 1.5 * 2^23
    let most = f32::from_bits(most);
    let inv = 127.0 / most;
    for (q, x) in q.iter_mut().zip(x) {
        *q = (f32::from_le_bytes(*x) * inv + MAGIC).to_bits() as u8;
    }
    *d = most / 127.0;
    true
}

/// Puts 4 of each row, then the next 4 of each, and so on.
#[inline(always)]
fn interleave<S: Simd>(s: S, q: &[[u8; 256]; ABREAST], to: &mut Group) {
    for (i, to) in to.0.iter_mut().enumerate() {
        let mut part = [[[0; 4]; 16]; 16];
        for (part, q) in part.iter_mut().zip(q) {
            if let Some(q) = arrays::<64, _>(q).nth(i) {
                for (part, q) in part.iter_mut().zip(arrays(q)) {
                    *part = *q;
                }
            }
        }
        let part = s.turn(&part);
        for (to, part) in to.as_flattened_mut().iter_mut().zip(&part) {
            for (to, part) in to.iter_mut().zip(arrays::<32, _>(part.as_flattened())) {
                *to = *part;
            }
        }
    }
}

/// The sums of each 16 activations of a group, or of each 32.
#[inline(always)]
fn sum<S: Simd>(s: S, x: &Group, by_16: bool, to: &mut Margin) {
    const ONES: [[u8; 4]; 4] = [[1; 4]; 4];
    let mut sums = [[0; 16]; 16];
    for (sum, x) in sums.iter_mut().zip(x.0.as_flattened()) {
        let mut n = [s.pair_of_ints()];
        s.add_products::<1, true>(&mut n, [&ONES], [1], x);
        let [n] = n;
        *sum = s.ints(n);
    }
    // All of these are at most 32 * 127.
    if by_16 {
        for (to, [a, b]) in to.sums.iter_mut().zip(sums.as_chunks().0) {
            for (to, (a, b)) in to.iter_mut().zip(a.iter().zip(b)) {
                *to = [*a as i16, *b as i16];
            }
        }
    } else {
        for (to, [a, b, c, d]) in to.sums.iter_mut().zip(sums.as_chunks().0) {
            for (to, ((a, b), (c, d))) in to.iter_mut().zip(a.iter().zip(b).zip(c.iter().zip(d))) {
                *to = [(a + b) as i16, (c + d) as i16];
            }
        }
    }
}

/// Working memory of a thread.
#[derive(Clone, Debug, Default)]
#[repr(C, align(4096))]
pub(crate) struct Bench {
    planes: Planes,
    sums: [Sums; 2],
    strips: [Strip; ABREAST],
    factors: [Factors; 2],
    /// Takes what is left in `sums` from the time before.
    spare: Tile,
}

/// A block of a row of weights, unpacked.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
struct Strip {
    /// The weights' integers, none negative.
    q: [[[u8; 32]; 2]; 4],
    /// What each 16 of them are multiplied by.
    by: [i16; 16],
    /// What to multiply the pairs of sums of a [`Margin`] by.
    less: [[i16; 2]; 8],
    d: [f32; 2],
}

impl Default for Strip {
    fn default() -> Self {
        Strip {
            q: [[[0; 32]; 2]; 4],
            by: [0; 16],
            less: [[0; 2]; 8],
            d: [0.0; 2],
        }
    }
}

impl Default for Factors {
    fn default() -> Self {
        Factors {
            d: [[0.0; 16]; 2],
            mins: [[[0; 2]; 4]; 16],
        }
    }
}

/// A dtype of weights.
trait Weights {
    /// Bytes of a block of 256.
    const BYTES: usize;
    /// Unpacks a block for `add`.
    fn unpack<S: Simd>(s: S, w: &[u8], to: &mut Strip);
    /// [`Simd::block_products`] for weights as large as these.
    fn products<S: Simd>(s: S, w: [Scaled<'_>; 4], x: &Group) -> [S::II; 4];
    /// `n` and `m`, once `n` has the sums of the products.
    fn end<S: Simd>(s: S, n: S::II, w: &Strip, x: &Margin) -> [S::II; 2];
    /// Unpacks a block of row `row` for tiles.
    fn plane<S: Simd>(s: S, tiles: &Ready, w: &[u8], row: usize, to: (&mut Planes, &mut Factors));
    /// The products of a row with N rows. `ahead` are weights to ask for
    /// meanwhile.
    fn few<S: Simd, const N: usize>(s: S, w: &[u8], ahead: &[u8], x: &[&[Single]; N]) -> [f32; N];
}

/// See `quant::q4_k`.
struct Q4K;

/// The two scales of a block, those of each 32 weights and the minimums, and
/// the weights.
type FourBits<'a> = ([u8; 4], [[u8; 8]; 2], &'a [[u8; 32]; 4]);

impl Q4K {
    #[inline(always)]
    fn parts(w: &[u8]) -> Option<FourBits<'_>> {
        let (d, w) = w.split_first_chunk()?;
        let (scales, w) = w.split_first_chunk()?;
        let (by, mins) = crate::quant::scales_k4(scales);
        Some((*d, [by, mins], w.as_chunks().0.first_chunk()?))
    }
}

impl Weights for Q4K {
    const BYTES: usize = 144;

    #[inline(always)]
    fn unpack<S: Simd>(s: S, w: &[u8], to: &mut Strip) {
        let Some((d, [by, mins], w)) = Q4K::parts(w) else {
            return;
        };
        for (to, w) in to.q.iter_mut().zip(w) {
            s.put_pair(s.split(w), to);
        }
        to.by = s.twice(by);
        for (to, m) in to.less.iter_mut().zip(mins.as_chunks().0) {
            *to = m.map(i16::from);
        }
        to.d = s.two_halves(d);
    }

    #[inline(always)]
    fn products<S: Simd>(s: S, w: [Scaled<'_>; 4], x: &Group) -> [S::II; 4] {
        s.block_products::<4, true>(w, x)
    }

    #[inline(always)]
    fn end<S: Simd>(s: S, n: S::II, w: &Strip, x: &Margin) -> [S::II; 2] {
        let mut m = s.pair_of_ints();
        for (x, by) in x.sums.iter().zip(w.less).take(4) {
            m = s.add_pairs(m, x, by);
        }
        [n, m]
    }

    #[inline(always)]
    fn plane<S: Simd>(
        s: S,
        tiles: &Ready,
        w: &[u8],
        row: usize,
        (planes, factors): (&mut Planes, &mut Factors),
    ) {
        let Some((d, [by, mins], w)) = Q4K::parts(w) else {
            return;
        };
        planes.set_4(tiles, row, w, by);
        for (to, d) in factors.d.iter_mut().zip(s.two_halves(d)) {
            if let Some(to) = to.get_mut(row) {
                *to = d;
            }
        }
        if let Some(to) = factors.mins.get_mut(row) {
            for (to, m) in to.iter_mut().zip(mins.as_chunks().0) {
                *to = m.map(i16::from);
            }
        }
    }

    #[inline(always)]
    fn few<S: Simd, const N: usize>(s: S, w: &[u8], ahead: &[u8], x: &[&[Single]; N]) -> [f32; N] {
        let mut y = [0.0; N];
        let mut ahead = ahead.chunks(Self::BYTES);
        for (b, w) in w.chunks_exact(Self::BYTES).enumerate() {
            if let Some(ahead) = ahead.next() {
                s.prefetch_near(ahead);
            }
            let Some((d, [by, mins], w)) = Q4K::parts(w) else {
                continue;
            };
            let (by, mins) = (s.twice(by), s.twice(mins));
            let mut n = [s.pair_of_ints(); N];
            for (i, (w, by)) in w.iter().zip(by.as_chunks().0).enumerate() {
                let w = s.split(w);
                for (n, x) in n.iter_mut().zip(x) {
                    if let Some((q, sums)) = x.get(b).and_then(|x| x.quarter(i)) {
                        *n = s.add_all_by::<true>(*n, w, (s.pair(q), sums), by);
                    }
                }
            }
            for ((y, n), x) in y.iter_mut().zip(n).zip(x) {
                if let Some(x) = x.get(b) {
                    let [n0, n1] = s.halves(n);
                    *y = s.settle_one(s.add_i(n0, n1), s.madd(&x.sums, &mins), d, x.d, *y);
                }
            }
        }
        y
    }
}

/// See `quant::q6_k`.
struct Q6K;

/// The low 4 bits of the weights, the high 2, the scale of each 16 weights,
/// and that of all.
type SixBits<'a> = (
    &'a [[[u8; 32]; 2]; 2],
    &'a [[u8; 32]; 2],
    &'a [u8; 16],
    [u8; 4],
);

impl Q6K {
    #[inline(always)]
    fn parts(w: &[u8]) -> Option<SixBits<'_>> {
        let (low, w) = w.split_first_chunk::<128>()?;
        let (high, w) = w.split_first_chunk::<64>()?;
        let (by, w) = w.split_first_chunk()?;
        let [a, b] = *w.first_chunk()?;
        let low = low.as_chunks().0.as_chunks().0.first_chunk()?;
        Some((low, high.as_chunks().0.first_chunk()?, by, [a, b, 0, 0]))
    }

    /// Each 64 weights: 32 more than they stand for if `S` takes no negative
    /// ones.
    #[inline(always)]
    fn quarters<S: Simd>(s: S, low: &[[[u8; 32]; 2]; 2], high: &[[u8; 32]; 2]) -> [S::BB; 4] {
        let ([a, b], [ha, hb]) = (low, high);
        let mut w = [
            s.sixes::<false>(a, ha),
            s.sixes::<true>(a, ha),
            s.sixes::<false>(b, hb),
            s.sixes::<true>(b, hb),
        ];
        if S::SIGNED {
            for w in &mut w {
                *w = s.less(*w, 32);
            }
        }
        w
    }
}

impl Weights for Q6K {
    const BYTES: usize = 210;

    #[inline(always)]
    fn unpack<S: Simd>(s: S, w: &[u8], to: &mut Strip) {
        let Some((low, high, by, d)) = Q6K::parts(w) else {
            return;
        };
        for (to, w) in to.q.iter_mut().zip(Q6K::quarters(s, low, high)) {
            s.put_pair(w, to);
        }
        to.by = by.map(|by| i16::from(by as i8));
        if !S::SIGNED {
            for (to, by) in to.less.iter_mut().zip(to.by.as_chunks().0) {
                *to = by.map(|by| -32 * by);
            }
        }
        to.d = s.two_halves(d);
    }

    #[inline(always)]
    fn products<S: Simd>(s: S, w: [Scaled<'_>; 4], x: &Group) -> [S::II; 4] {
        s.block_products::<4, false>(w, x)
    }

    #[inline(always)]
    fn end<S: Simd>(s: S, mut n: S::II, w: &Strip, x: &Margin) -> [S::II; 2] {
        if !S::SIGNED {
            for (x, by) in x.sums.iter().zip(w.less) {
                n = s.add_pairs(n, x, by);
            }
        }
        [n, s.pair_of_ints()]
    }

    #[inline(always)]
    fn plane<S: Simd>(
        s: S,
        tiles: &Ready,
        w: &[u8],
        row: usize,
        (planes, factors): (&mut Planes, &mut Factors),
    ) {
        let Some((low, high, by, d)) = Q6K::parts(w) else {
            return;
        };
        for (i, w) in Q6K::quarters(s, low, high).into_iter().enumerate() {
            let mut q = [[0; 32]; 2];
            s.put_pair(w, &mut q);
            planes.set_6(tiles, (row, i), &q, by);
        }
        for (to, d) in factors.d.iter_mut().zip(s.two_halves(d)) {
            if let Some(to) = to.get_mut(row) {
                *to = d;
            }
        }
        if let Some(to) = factors.mins.get_mut(row) {
            *to = [[0; 2]; 4];
        }
    }

    #[inline(always)]
    fn few<S: Simd, const N: usize>(s: S, w: &[u8], ahead: &[u8], x: &[&[Single]; N]) -> [f32; N] {
        let mut y = [0.0; N];
        let mut ahead = ahead.chunks(Self::BYTES);
        for (b, w) in w.chunks_exact(Self::BYTES).enumerate() {
            if let Some(ahead) = ahead.next() {
                s.prefetch_near(ahead);
            }
            let Some((low, high, by, d)) = Q6K::parts(w) else {
                continue;
            };
            let by = by.map(|by| i16::from(by as i8));
            let less = by.map(|by| if S::SIGNED { 0 } else { -32 * by });
            let mut n = [s.pair_of_ints(); N];
            let quarters = Q6K::quarters(s, low, high);
            for (i, (w, by)) in quarters.into_iter().zip(by.as_chunks().0).enumerate() {
                for (n, x) in n.iter_mut().zip(x) {
                    if let Some((q, sums)) = x.get(b).and_then(|x| x.quarter(i)) {
                        *n = s.add_all_by::<false>(*n, w, (s.pair(q), sums), by);
                    }
                }
            }
            for ((y, n), x) in y.iter_mut().zip(n).zip(x) {
                if let Some(x) = x.get(b) {
                    let ([n0, n1], [none, _]) = (s.halves(n), s.halves(s.pair_of_ints()));
                    let mut n = s.add_i(n0, n1);
                    if !S::SIGNED {
                        n = s.add_i(n, s.madd(&x.sums, &less));
                    }
                    *y = s.settle_one(n, none, d, x.d, *y);
                }
            }
        }
        y
    }
}

/// Some rows of weights, and the activations to multiply them by.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Product<'a> {
    pub(crate) dtype: DType,
    /// Bytes of a row of weights.
    pub(crate) row_bytes: usize,
    /// The rows, one after another, from the first to use to the last there
    /// is, and how many to use.
    pub(crate) w: &'a [u8],
    pub(crate) count: usize,
    pub(crate) acts: &'a Acts,
    /// The activations before they were rounded, as f32s.
    pub(crate) x: &'a [u8],
}

/// Where products go.
#[derive(Debug)]
pub(crate) struct Products<'a> {
    /// Those with the rows of activations that are in groups. There is one
    /// tile for each 16 rows of weights and each group: those with the first
    /// 16 rows come first. In the end a tile has a row for each row of
    /// activations.
    pub(crate) tiles: &'a mut [Tile],
    /// Those with the others, for each row of weights in turn.
    pub(crate) rest: &'a mut [f32],
}

/// Computes products. `rows` is working memory for two rows of f32s.
pub(crate) struct Multiply<'a, 'b> {
    pub(crate) p: Product<'a>,
    pub(crate) bench: &'b mut Bench,
    pub(crate) rows: &'b mut [f32],
    pub(crate) to: Products<'b>,
}

impl Job for Multiply<'_, '_> {
    type Out = ();

    #[inline(always)]
    fn run<S: Simd>(self, s: S) {
        match self.p.dtype {
            DType::Q4_K => multiply::<S, Q4K>(s, self),
            _ => multiply::<S, Q6K>(s, self),
        }
    }
}

#[inline(always)]
fn multiply<S: Simd, W: Weights>(s: S, m: Multiply<'_, '_>) {
    let Multiply {
        p,
        bench,
        rows,
        mut to,
    } = m;
    if p.acts.grouped > 0 {
        to.tiles.iter_mut().for_each(|t| t.0 = [[0.0; 16]; 16]);
        match s.tiles().and_then(|t| t.ready()) {
            Some(ready) => by_tiles::<S, W>(s, &ready, &p, bench, to.tiles),
            None => by_vectors::<S, W>(s, &p, bench, to.tiles),
        }
    }
    one_by_one::<S, W>(s, &p, to.rest);
    let mut fine = p.acts.all_ok;
    for t in to.tiles.iter_mut() {
        fine &= finite(t.0.as_flattened());
        s.turn_tile(t);
    }
    fine &= finite(to.rest);
    if !fine {
        mend(s, &p, rows, &mut to);
    }
}

#[inline(always)]
fn finite(x: &[f32]) -> bool {
    let mut most = 0;
    for x in x {
        most = most.max(x.to_bits() & 0x7FFF_FFFF);
    }
    most < f32::INFINITY.to_bits()
}

/// Groups that go over the rows of weights together.
fn together(blocks: usize) -> usize {
    (NEAR / size_of::<Group>())
        .checked_div(blocks)
        .unwrap_or(1)
        .max(1)
}

/// Asks for block `b` of the 16 rows after these.
#[inline(always)]
fn ask<S: Simd, W: Weights>(s: S, p: &Product<'_>, first: usize, b: usize) {
    for row in first + ABREAST..first + 2 * ABREAST {
        let at = row * p.row_bytes + b * W::BYTES;
        if let Some(w) = p.w.get(at..at + W::BYTES) {
            s.prefetch_near(w);
        }
    }
}

/// Block `b` of 16 rows, of those that are there.
#[inline(always)]
fn block<'a, W: Weights>(
    p: &Product<'a>,
    first: usize,
    b: usize,
) -> impl Iterator<Item = Option<&'a [u8]>> {
    let (p, count) = (*p, p.count);
    (first..first + ABREAST).map(move |row| {
        let at = row * p.row_bytes + b * W::BYTES;
        p.w.get(at..at + W::BYTES).filter(|_| row < count)
    })
}

#[inline(always)]
fn by_vectors<S: Simd, W: Weights>(s: S, p: &Product<'_>, bench: &mut Bench, to: &mut [Tile]) {
    let (blocks, groups) = (p.acts.blocks, p.acts.groups());
    let near = together(blocks);
    for from in (0..groups).step_by(near) {
        let near = from..groups.min(from + near);
        for (first, to) in (0..p.count)
            .step_by(ABREAST)
            .zip(to.chunks_exact_mut(groups))
        {
            for b in 0..blocks {
                if from == 0 {
                    ask::<S, W>(s, p, first, b);
                }
                for (strip, w) in bench.strips.iter_mut().zip(block::<W>(p, first, b)) {
                    match w {
                        Some(w) => W::unpack(s, w, strip),
                        None => *strip = Strip::default(),
                    }
                }
                for g in near.clone() {
                    let at = g * blocks + b;
                    if let (Some(x), Some(margin), Some(to)) =
                        (p.acts.groups.get(at), p.acts.margins.get(at), to.get_mut(g))
                    {
                        tile::<S, W>(s, &bench.strips, x, margin, to);
                    }
                }
            }
        }
    }
}

/// Adds the products of a block of 16 rows with one of 16 others.
#[inline(always)]
fn tile<S: Simd, W: Weights>(
    s: S,
    w: &[Strip; ABREAST],
    x: &Group,
    margin: &Margin,
    to: &mut Tile,
) {
    // Weights are taken by four rows: as many sums as a CPU can work on at
    // a time, with activations that are read once for all of them.
    for ([a, b, c, d], to) in w.as_chunks().0.iter().zip(to.0.as_chunks_mut::<4>().0) {
        let (Some(wa), Some(wb), Some(wc), Some(wd)) = (a.row(), b.row(), c.row(), d.row()) else {
            continue;
        };
        let n = W::products(s, [wa, wb, wc, wd], x);
        for ((n, w), to) in n.into_iter().zip([a, b, c, d]).zip(to) {
            let [n, m] = W::end(s, n, w, margin);
            s.settle(n, m, w.d, &margin.d, to);
        }
    }
}

#[inline(always)]
fn by_tiles<S: Simd, W: Weights>(
    s: S,
    ready: &Ready,
    p: &Product<'_>,
    bench: &mut Bench,
    to: &mut [Tile],
) {
    let (blocks, groups) = (p.acts.blocks, p.acts.groups());
    let Some(nothing) = p.acts.margins.first() else {
        return;
    };
    let Bench {
        planes,
        sums: [now, before],
        factors: [factors, factors_before],
        spare,
        ..
    } = bench;
    let (mut now, mut before) = (now, before);
    let (mut factors, mut factors_before) = (factors, factors_before);
    // The tile and the block of the call before, whose sums are still to be
    // settled.
    let mut left: Option<(usize, usize)> = None;
    let near = together(blocks);
    for from in (0..groups).step_by(near) {
        let near = from..groups.min(from + near);
        for (i, first) in (0..p.count).step_by(ABREAST).enumerate() {
            for b in 0..blocks {
                if from == 0 {
                    ask::<S, W>(s, p, first, b);
                }
                std::mem::swap(&mut factors, &mut factors_before);
                if first + ABREAST > p.count {
                    // Rows that are not there are zeros.
                    (*planes, *factors) = (Planes::default(), Factors::default());
                }
                for (row, w) in block::<W>(p, first, b).enumerate() {
                    if let Some(w) = w {
                        W::plane(s, ready, w, row, (&mut *planes, &mut *factors));
                    }
                }
                for g in near.clone() {
                    let at = g * blocks + b;
                    let Some(x) = p.acts.groups.get(at) else {
                        continue;
                    };
                    let last = Last {
                        sums: before,
                        by: if g == near.start {
                            factors_before
                        } else {
                            factors
                        },
                        x: left
                            .and_then(|(_, at)| p.acts.margins.get(at))
                            .unwrap_or(nothing),
                        y: match left {
                            Some((i, _)) => to.get_mut(i).unwrap_or(spare),
                            None => spare,
                        },
                    };
                    ready.multiply(planes, x, now, last);
                    left = Some((i * groups + g, at));
                    std::mem::swap(&mut now, &mut before);
                }
            }
        }
    }
    if let Some((i, at)) = left {
        if let (Some(x), Some(y)) = (p.acts.margins.get(at), to.get_mut(i)) {
            ready.settle(Last {
                sums: before,
                by: factors,
                x,
                y,
            });
        }
    }
}

/// The products with the rows that are not in groups.
#[inline(always)]
fn one_by_one<S: Simd, W: Weights>(s: S, p: &Product<'_>, to: &mut [f32]) {
    let blocks = p.acts.blocks;
    let row = |i: usize| {
        p.acts
            .singles
            .get(i * blocks..(i + 1) * blocks)
            .unwrap_or(&[])
    };
    let x = [row(0), row(1), row(2)];
    let many = p.acts.rows - p.acts.grouped;
    let rows =
        p.w.chunks_exact(p.row_bytes.max(1))
            .zip(to.chunks_exact_mut(many.max(1)));
    for (i, (w, to)) in rows.enumerate() {
        let ahead = p.w.get(i * p.row_bytes + AHEAD..).unwrap_or(&[]);
        match to {
            [a, b, c] => [*a, *b, *c] = W::few(s, w, ahead, &x),
            [a, b] => [*a, *b] = W::few(s, w, ahead, &[x[0], x[1]]),
            [a] => [*a] = W::few(s, w, ahead, &[x[0]]),
            _ => {}
        }
    }
}

/// Computes in f32 the products with rows that could not be rounded, and
/// those that are not finite, as they are not if one of the scales is not.
#[cold]
#[inline(always)]
fn mend<S: Simd>(s: S, p: &Product<'_>, rows: &mut [f32], to: &mut Products<'_>) {
    let (w, x) = rows.split_at_mut(rows.len() / 2);
    let (rows, grouped, groups) = (p.acts.rows, p.acts.grouped, p.acts.groups());
    let ys =
        p.w.chunks_exact(p.row_bytes.max(1))
            .take(p.count)
            .enumerate();
    for (j, from) in ys {
        let mut decoded = false;
        let xs = p.x.chunks_exact(x.len().max(1) * 4);
        for (i, (from_x, ok)) in xs.zip(&p.acts.ok).enumerate().take(rows) {
            let y = if i < grouped {
                let t = to.tiles.get_mut(j / ABREAST * groups + i / ABREAST);
                t.and_then(|t| t.0.get_mut(i % ABREAST)?.get_mut(j % ABREAST))
            } else {
                to.rest.get_mut(j * (rows - grouped) + i - grouped)
            };
            let Some(y) = y.filter(|y| !(*ok && y.is_finite())) else {
                continue;
            };
            if !decoded {
                crate::quant::decode(p.dtype, from, w);
                decoded = true;
            }
            for (x, from) in x.iter_mut().zip(from_x.as_chunks().0) {
                *x = f32::from_le_bytes(*from);
            }
            let n = dot(s, x, &*w);
            *y = if n.is_finite() { n } else { dot_exact(w, x) };
        }
    }
}

impl Strip {
    /// The weights, and what to multiply each 16 by.
    #[inline(always)]
    fn row(&self) -> Option<Scaled<'_>> {
        let q = self.q.as_flattened().as_flattened();
        let q = q.as_chunks().0.as_chunks().0.first_chunk()?;
        Some((q, &self.by))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::random::{bits, bytes, Rand};

    /// Random weights: any integers, and scales that are small.
    fn weights(r: &mut Rand, dt: DType, blocks: usize) -> Vec<u8> {
        let size = dt.block_bytes() as usize;
        let mut w = vec![0; blocks * size];
        r.fill(&mut w);
        for block in w.chunks_mut(size) {
            for at in scales(dt) {
                let d = crate::f32_to_f16(r.float() / 50.0);
                block[*at..at + 2].copy_from_slice(&d.to_le_bytes());
            }
        }
        w
    }

    /// Where the scales of a block are: of the weights, and of the minimums.
    fn scales(dt: DType) -> &'static [usize] {
        match dt {
            DType::Q4_K => &[0, 2],
            _ => &[208],
        }
    }

    /// The products of a block's integers with 256 activations, without and
    /// with their minimums, which the decoder tells: it gives the integers of
    /// a block whose scales are 1 and 0, or 0 and 1.
    fn sums(dt: DType, block: &[u8], q: &[i32]) -> [i32; 2] {
        let mut of = [0, 0];
        for (i, at) in scales(dt).iter().enumerate() {
            let mut block = block.to_vec();
            for other in scales(dt) {
                block[*other..other + 2].fill(0);
            }
            block[*at..at + 2].copy_from_slice(&crate::f32_to_f16(1.0).to_le_bytes());
            let mut w = [0.0; 256];
            crate::dequantize(dt, &block, &mut w).unwrap();
            // The decoder takes minimums away.
            let sign = [1, -1][i];
            of[i] = w.iter().zip(q).map(|(w, q)| sign * *w as i32 * q).sum();
        }
        of
    }

    /// A product from its definition, if the activations can be rounded.
    fn defined(dt: DType, w: &[u8], x: &[f32]) -> Option<f32> {
        let mut y = 0.0;
        for (w, x) in w.chunks(dt.block_bytes() as usize).zip(x.chunks(256)) {
            let most = x.iter().fold(0f32, |m, x| m.max(x.abs()));
            let fits = x.iter().all(|x| x.is_finite());
            let small = 2f32.powi(-100);
            if !fits || most > 2f32.powi(60) || most > 0.0 && most < small {
                return None;
            }
            if most == 0.0 {
                continue;
            }
            let (dx, inv) = (most / 127.0, 127.0 / most);
            let q: Vec<_> = x
                .iter()
                .map(|x| (x * inv).round_ties_even() as i32)
                .collect();
            let [n, m] = sums(dt, w, &q);
            let half = |at: usize| crate::f16_to_f32(u16::from_le_bytes([w[at], w[at + 1]]));
            let d = half(scales(dt)[0]);
            let less = scales(dt).get(1).map_or(0.0, |at| half(*at));
            let t = (-less).mul_add(m as f32, n as f32 * d);
            y = t.mul_add(dx, y);
        }
        Some(y)
    }

    /// The products of rows of weights and of activations, at a level.
    fn products(level: Level, dt: DType, w: &[u8], count: usize, x: &[f32], k: usize) -> Vec<f32> {
        let x = bytes(x);
        // What was there before is of no account.
        let mut acts = Acts {
            groups: vec![Group([[[[[7; 32]; 2]; 4]; 4]; 4]); 3],
            singles: vec![
                Single {
                    q: [[[7; 32]; 2]; 4],
                    sums: [7; 16],
                    d: f32::NAN,
                };
                2
            ],
            ok: vec![false; 5],
            ..Acts::default()
        };
        acts.set(level, &x, k, dt).unwrap();
        let rows = x.len() / 4 / k;
        let [tiles, rest] = room(count, rows).unwrap();
        let mut tiles = vec![Tile([[f32::NAN; 16]; 16]); tiles];
        let mut rest = vec![f32::NAN; rest];
        let mut bench = Box::new(Bench::default());
        bench.spare = Tile([[f32::NAN; 16]; 16]);
        level.run(Multiply {
            p: Product {
                dtype: dt,
                row_bytes: k / 256 * dt.block_bytes() as usize,
                w,
                count,
                acts: &acts,
                x: &x,
            },
            bench: &mut bench,
            rows: &mut vec![f32::NAN; 2 * k],
            to: Products {
                tiles: &mut tiles,
                rest: &mut rest,
            },
        });
        let (grouped, groups) = (acts.grouped, acts.groups());
        // Of rows of weights that are not there tiles have zeros.
        for (n, t) in tiles.iter().enumerate() {
            for (at, y) in t.0.as_flattened().iter().enumerate() {
                let j = n / groups * 16 + at % 16;
                assert!(j < count || *y == 0.0, "{dt}, {level:?}: {j} has {y}");
            }
        }
        let one = |i: usize, j: usize| match i.checked_sub(grouped) {
            None => tiles[j / 16 * groups + i / 16].0[i % 16][j % 16],
            Some(i) => rest[j * (rows - grouped) + i],
        };
        let all = (0..rows).flat_map(|i| (0..count).map(move |j| (i, j)));
        all.map(|(i, j)| one(i, j)).collect()
    }

    const TIMES: usize = if cfg!(debug_assertions) { 30 } else { 300 };

    #[test]
    fn products_have_the_bits_of_their_definition() {
        let mut r = Rand(0x1F2E_3D4C_5B6A_7988);
        for case in 0..TIMES {
            let dt = [DType::Q4_K, DType::Q6_K][case % 2];
            let (blocks, count, rows) = (r.upto(4), r.upto(37), r.upto(39));
            let k = 256 * blocks;
            // More rows than are used, as when there are others after them.
            let there = count + r.upto(3) - 1;
            let mut w = weights(&mut r, dt, there * blocks);
            let mut x = r.floats(rows * k);
            for row in x.chunks_mut(k) {
                let scale = [1.0, 1e-3, 1e10, 1e-20, 0.0][r.upto(5) - 1];
                row.iter_mut().for_each(|x| *x *= scale);
                if r.once_in(4) {
                    row[..256].fill(0.0);
                }
                if r.once_in(8) {
                    let odd = [f32::NAN, f32::INFINITY, 1e30, 1e-35];
                    row[256 * (r.upto(blocks) - 1)..][..256].fill(0.0);
                    row[r.upto(k) - 1] = odd[r.upto(4) - 1];
                }
            }
            // A weight of which nothing is finite.
            let broken = r.once_in(4).then(|| r.upto(count) - 1);
            if let Some(j) = broken {
                let at = j * w.len() / there + scales(dt)[0];
                w[at..at + 2].copy_from_slice(&[0x7C00u16, 0x7E00][r.upto(2) - 1].to_le_bytes());
            }
            let row_bytes = blocks * dt.block_bytes() as usize;
            let all: Vec<_> = Level::all()
                .into_iter()
                .map(|level| products(level, dt, &w, count, &x, k))
                .collect();
            for (at, y) in all[0].iter().enumerate() {
                let (i, j) = (at / count, at % count);
                let (x, w) = (&x[i * k..][..k], &w[j * row_bytes..][..row_bytes]);
                let what = format!("case {case}: {dt} {count} by {rows} of {k}: {i} {j}");
                let same = all.iter().all(|other| bits(other[at]) == bits(*y));
                assert!(same, "{what}");
                match defined(dt, w, x) {
                    Some(want) if broken != Some(j) => {
                        assert_eq!(bits(*y), bits(want), "{what}: {y}, not {want}")
                    }
                    // As the f32 product.
                    _ => {
                        let mut decoded = vec![0.0; k];
                        crate::dequantize(dt, w, &mut decoded).unwrap();
                        let terms = decoded.iter().zip(x);
                        let terms = terms.map(|(w, x)| f64::from(*w) * f64::from(*x));
                        let size: f64 = terms.clone().map(f64::abs).sum();
                        let want = terms.sum::<f64>();
                        let off = (f64::from(*y) - want).abs();
                        let near = off <= (k + 2) as f64 / (1 << 24) as f64 * size + 1e-38;
                        let same = y.is_nan() && want.is_nan() || f64::from(*y) == want;
                        assert!(near || same, "{what}: {y}, not {want}");
                    }
                }
            }
        }
    }

    /// So many activations that they go over the weights some at a time.
    #[test]
    fn more_rows_than_stay_near() {
        let mut r = Rand(0x3C5A_9617_2B4D_8EF0);
        let (blocks, count, rows) = (64, 17, 68);
        assert!(grouped(rows).div_ceil(ABREAST) > together(blocks));
        for dt in [DType::Q4_K, DType::Q6_K] {
            let k = 256 * blocks;
            let (w, x) = (weights(&mut r, dt, count * blocks), r.floats(rows * k));
            let of = |level| products(level, dt, &w, count, &x, k);
            let all: Vec<_> = Level::all().into_iter().map(of).collect();
            assert!(all.iter().all(|y| *y == all[0]), "{dt}");
            for at in (0..all[0].len()).step_by(37) {
                let (i, j) = (at / count, at % count);
                let w = &w[j * w.len() / count..][..w.len() / count];
                let want = defined(dt, w, &x[i * k..][..k]);
                assert_eq!(Some(all[0][at]), want, "{dt} {i} {j}");
            }
        }
    }

    /// The largest integers there are, all of one sign.
    #[test]
    fn the_largest_sums_fit() {
        for dt in [DType::Q4_K, DType::Q6_K] {
            let k = 1024;
            let mut w = vec![0xFF; 17 * 4 * dt.block_bytes() as usize];
            for block in w.chunks_mut(dt.block_bytes() as usize) {
                if dt == DType::Q6_K {
                    // Factors of -128.
                    block[192..208].fill(0x80);
                }
                for at in scales(dt) {
                    block[*at..at + 2].copy_from_slice(&crate::f32_to_f16(1.0).to_le_bytes());
                }
            }
            for x in [1.0, -1.0] {
                let x = vec![x; 18 * k];
                let want = defined(dt, &w[..4 * dt.block_bytes() as usize], &x[..k]).unwrap();
                assert!(want.abs() > 1e5);
                for level in Level::all() {
                    let y = products(level, dt, &w, 17, &x, k);
                    assert!(y.iter().all(|y| *y == want), "{level:?} {dt}: {want}");
                }
            }
        }
    }
}
