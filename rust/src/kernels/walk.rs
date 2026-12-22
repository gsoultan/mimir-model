//! Element types, and loops over strided tensors.

use crate::bytes::arr;
use crate::error::Result;
use crate::format::MAX_RANK;
use crate::tensor::Dims;
use crate::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};

/// An element that can be read from and written to little-endian bytes.
pub(super) trait Elem: Copy {
    const SIZE: usize;
    /// Reads from exactly SIZE bytes.
    fn get(b: &[u8]) -> Self;
    /// Writes to exactly SIZE bytes.
    fn put(self, b: &mut [u8]);
}

macro_rules! elem {
    ($($t:ty)*) => {$(
        impl Elem for $t {
            const SIZE: usize = size_of::<$t>();
            #[inline(always)]
            fn get(b: &[u8]) -> Self {
                <$t>::from_le_bytes(arr(b, 0))
            }
            #[inline(always)]
            fn put(self, b: &mut [u8]) {
                if let Some(d) = b.first_chunk_mut() {
                    *d = self.to_le_bytes();
                }
            }
        }
    )*};
}
elem!(u8 i8 u16 i16 u32 i32 u64 i64 f32 f64);

/// An f16 element.
#[derive(Clone, Copy)]
pub(super) struct F16(u16);
/// A bf16 element.
#[derive(Clone, Copy)]
pub(super) struct Bf16(u16);

macro_rules! half {
    ($t:ident) => {
        impl Elem for $t {
            const SIZE: usize = 2;
            #[inline(always)]
            fn get(b: &[u8]) -> Self {
                $t(u16::get(b))
            }
            #[inline(always)]
            fn put(self, b: &mut [u8]) {
                self.0.put(b);
            }
        }
    };
}
half!(F16);
half!(Bf16);

/// The two formats arithmetic runs in.
pub(super) trait Wide:
    Copy + PartialOrd + std::ops::Add<Output = Self> + std::ops::Mul<Output = Self>
{
    /// Bitwise AND of the two encodings.
    fn and(self, o: Self) -> Self;

    /// The larger value; NaN if either is, and +0 for zeros of two signs.
    #[inline(always)]
    fn max(self, o: Self) -> Self {
        if self == o {
            self.and(o) // the same value, or zeros: -0 only if both are
        } else if self > o || self.partial_cmp(&self).is_none() {
            self
        } else {
            o
        }
    }
}

impl Wide for f32 {
    #[inline(always)]
    fn and(self, o: Self) -> Self {
        f32::from_bits(self.to_bits() & o.to_bits())
    }
}

impl Wide for f64 {
    #[inline(always)]
    fn and(self, o: Self) -> Self {
        f64::from_bits(self.to_bits() & o.to_bits())
    }
}

/// A float element. `add`, `mul`, `max` and `trunc` run in `W`: f32 for the
/// half formats, whose 24 bits are enough that rounding a sum or product of
/// two 11-bit numbers twice gives the same bits as rounding it once.
/// Everything else runs in f64 and is rounded once.
pub(super) trait Float: Elem {
    type W: Wide;
    fn wide(self) -> Self::W;
    fn narrow(w: Self::W) -> Self;
    fn f64(self) -> f64;
    fn from_f64(x: f64) -> Self;
}

impl Float for f64 {
    type W = f64;
    #[inline(always)]
    fn wide(self) -> f64 {
        self
    }
    #[inline(always)]
    fn narrow(w: f64) -> Self {
        w
    }
    #[inline(always)]
    fn f64(self) -> f64 {
        self
    }
    #[inline(always)]
    fn from_f64(x: f64) -> Self {
        x
    }
}

impl Float for f32 {
    type W = f32;
    #[inline(always)]
    fn wide(self) -> f32 {
        self
    }
    #[inline(always)]
    fn narrow(w: f32) -> Self {
        w
    }
    #[inline(always)]
    fn f64(self) -> f64 {
        f64::from(self)
    }
    #[inline(always)]
    fn from_f64(x: f64) -> Self {
        x as f32
    }
}

macro_rules! half_float {
    ($t:ident, $up:ident, $down:ident) => {
        impl Float for $t {
            type W = f32;
            #[inline(always)]
            fn wide(self) -> f32 {
                $up(self.0)
            }
            #[inline(always)]
            fn narrow(w: f32) -> Self {
                $t($down(w))
            }
            #[inline(always)]
            fn f64(self) -> f64 {
                f64::from($up(self.0))
            }
            #[inline(always)]
            fn from_f64(x: f64) -> Self {
                $t($down(to_odd(x)))
            }
        }
    };
}
half_float!(F16, f16_to_f32, f32_to_f16);
half_float!(Bf16, bf16_to_f32, f32_to_bf16);

/// Rounds to f32 "to odd": an inexact result takes the neighbour with an
/// odd last bit. Rounding that to a format of 22 bits or fewer gives what
/// rounding x itself would, because no tie can appear on the way.
#[inline(always)]
pub(super) fn to_odd(x: f64) -> f32 {
    let y = x as f32;
    let b = y.to_bits();
    let back = f64::from(y);
    if back == x || x.is_nan() || b & 1 == 1 {
        y
    } else if back.abs() > x.abs() {
        f32::from_bits(b.wrapping_sub(1))
    } else {
        f32::from_bits(b.wrapping_add(1))
    }
}

/// A row-major walk over a box, with N operands that each have their own
/// strides. Axes that every operand walks contiguously are merged, and the
/// innermost one becomes a run of `n` elements with strides `step`.
#[derive(Clone, Copy)]
pub(super) struct Walk<const N: usize> {
    /// Outer axes, innermost first: size and strides.
    outer: [(usize, [usize; N]); MAX_RANK],
    rank: usize,
    /// Elements in a run.
    pub(super) n: usize,
    /// Each operand's stride within a run.
    pub(super) step: [usize; N],
    empty: bool,
}

impl<const N: usize> Walk<N> {
    /// A walk over `shape`; `strides` has one stride per axis and operand.
    pub(super) fn new(shape: &[usize], strides: [&[usize]; N]) -> Walk<N> {
        let mut w = Walk {
            outer: [(1, [0; N]); MAX_RANK],
            rank: 0,
            n: 1,
            step: [1; N],
            empty: shape.contains(&0),
        };
        let mut first = true;
        for (i, &size) in shape.iter().enumerate().rev() {
            if size == 1 || w.empty {
                continue;
            }
            let st = strides.map(|s| s.get(i).copied().unwrap_or(0));
            let (n, step) = match w.outer.get_mut(w.rank.wrapping_sub(1)) {
                Some((n, step)) => (n, step),
                None => (&mut w.n, &mut w.step),
            };
            if first {
                (*n, *step) = (size, st);
                first = false;
            } else if step.iter().zip(&st).all(|(a, b)| a.wrapping_mul(*n) == *b) {
                *n *= size;
            } else if let Some(slot) = w.outer.get_mut(w.rank) {
                *slot = (size, st);
                w.rank += 1;
            }
        }
        w
    }

    /// Takes an outer axis that the first operand walks contiguously out of
    /// the walk, and returns its size and strides.
    pub(super) fn take_contiguous(&mut self) -> Option<(usize, [usize; N])> {
        let axes = self.outer.iter_mut().take(self.rank);
        let axis = axes
            .into_iter()
            .find(|(size, st)| *size > 1 && st.first() == Some(&1))?;
        Some(std::mem::replace(axis, (1, [0; N])))
    }

    /// The operands' offsets at the start of each run, in order.
    pub(super) fn runs(&self) -> Runs<N> {
        Runs {
            w: *self,
            idx: [0; MAX_RANK],
            off: [0; N],
            done: self.empty,
        }
    }
}

pub(super) struct Runs<const N: usize> {
    w: Walk<N>,
    idx: [usize; MAX_RANK],
    off: [usize; N],
    done: bool,
}

impl<const N: usize> Iterator for Runs<N> {
    type Item = [usize; N];

    #[inline]
    fn next(&mut self) -> Option<[usize; N]> {
        if self.done {
            return None;
        }
        let at = self.off;
        for (i, (size, st)) in self.idx.iter_mut().zip(&self.w.outer).take(self.w.rank) {
            *i += 1;
            if *i < *size {
                for (o, s) in self.off.iter_mut().zip(st) {
                    *o += s;
                }
                return Some(at);
            }
            for (o, s) in self.off.iter_mut().zip(st) {
                *o -= s * (*size - 1);
            }
            *i = 0;
        }
        self.done = true;
        Some(at)
    }
}

/// The strides that broadcast a tensor of shape `shape`: 0 on axes of
/// size 1.
pub(super) fn broadcast_strides(shape: &[usize]) -> Result<Dims> {
    let mut st = Dims::strides(shape)?;
    for (s, &n) in st.iter_mut().zip(shape) {
        if n == 1 {
            *s = 0;
        }
    }
    Ok(st)
}

/// `n` elements of `size` bytes from element `off`; empty when out of range.
#[inline(always)]
pub(super) fn run(b: &[u8], size: usize, off: usize, n: usize) -> &[u8] {
    b.get(off * size..(off + n) * size).unwrap_or(&[])
}

/// As [`run`], to write into.
#[inline(always)]
pub(super) fn run_mut(b: &mut [u8], size: usize, off: usize, n: usize) -> &mut [u8] {
    b.get_mut(off * size..(off + n) * size).unwrap_or(&mut [])
}

/// `n` elements from `off`, `step` apart.
#[inline(always)]
pub(super) fn strided<T: Elem>(
    b: &[u8],
    off: usize,
    step: usize,
    n: usize,
) -> impl Iterator<Item = T> + '_ {
    (0..n).map(move |i| T::get(run(b, T::SIZE, off + i * step, 1)))
}
