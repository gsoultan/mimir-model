//! `reduce` (spec/primitives.md section 5.24).
//!
//! Float sums and products accumulate in f64 in row-major order and are
//! rounded once, which meets the bound of section 3.6 for every dtype.

use super::elementwise::{with_float, with_int};
use super::walk::{run, strided, Bf16, Elem, Float, Walk, Wide, F16};
use crate::error::{bail, Result};
use crate::tensor::{Dims, TensorMut, TensorRef};
use crate::DType;

/// How `reduce` combines elements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Add,
    Mul,
    Max,
}

/// Accumulators kept at a time when the innermost axis is not reduced.
const LANES: usize = 64;

struct Fold {
    /// Over the axes that stay, one output element each.
    keep: Walk<1>,
    /// Over the axes that are reduced.
    over: Walk<1>,
}

impl Fold {
    fn run<T: Elem, A: Copy>(
        &self,
        x: &[u8],
        out: &mut [u8],
        init: A,
        f: impl Fn(A, T) -> A,
        done: impl Fn(A) -> T,
    ) {
        let mut out = out.chunks_exact_mut(T::SIZE);
        let ([ks], [os]) = (self.keep.step, self.over.step);
        for [k] in self.keep.runs() {
            if ks == 1 && self.keep.n > 1 {
                // Neighbours in the output are neighbours in x: fold whole
                // rows at a time.
                let mut at = 0;
                while at < self.keep.n {
                    let m = LANES.min(self.keep.n - at);
                    let mut acc = [init; LANES];
                    for [o] in self.over.runs() {
                        for i in 0..self.over.n {
                            let row = run(x, T::SIZE, k + at + o + i * os, m);
                            for (a, v) in acc.iter_mut().zip(row.chunks_exact(T::SIZE)) {
                                *a = f(*a, T::get(v));
                            }
                        }
                    }
                    for (a, d) in acc.iter().take(m).zip(&mut out) {
                        done(*a).put(d);
                    }
                    at += m;
                }
                continue;
            }
            for (i, d) in (0..self.keep.n).zip(&mut out) {
                let mut acc = init;
                for [o] in self.over.runs() {
                    let at = k + i * ks + o;
                    acc = if os == 1 {
                        let row = run(x, T::SIZE, at, self.over.n);
                        row.chunks_exact(T::SIZE).map(T::get).fold(acc, &f)
                    } else {
                        strided(x, at, os, self.over.n).fold(acc, &f)
                    };
                }
                done(acc).put(d);
            }
        }
    }
}

pub(super) fn reduce(
    x: &TensorRef<'_>,
    mode: Mode,
    reduced: impl Fn(usize) -> bool,
    out: &mut TensorMut<'_>,
) -> Result<()> {
    let st = Dims::strides(x.shape)?;
    let (mut keep, mut over) = (Dims::new(x.shape)?, Dims::new(x.shape)?);
    for (i, (k, o)) in keep.iter_mut().zip(over.iter_mut()).enumerate() {
        *if reduced(i) { k } else { o } = 1;
    }
    let w = Fold {
        keep: Walk::new(&keep, [&st]),
        over: Walk::new(&over, [&st]),
    };
    let (src, dst) = (x.data, &mut *out.data);
    with_float!(x.dtype, T => {
        let done = T::from_f64;
        match mode {
            Mode::Add => w.run(src, dst, 0.0, |a, v: T| a + v.f64(), done),
            Mode::Mul => w.run(src, dst, 1.0, |a, v: T| a * v.f64(), done),
            Mode::Max => w.run(src, dst, f64::NEG_INFINITY, |a, v: T| Wide::max(a, v.f64()), done),
        }
    }, else with_int!(x.dtype, T, U => {
        match mode {
            Mode::Add => w.run(src, dst, 0, |a: T, v: T| a.wrapping_add(v), |a| a),
            Mode::Mul => w.run(src, dst, 1, |a: T, v: T| a.wrapping_mul(v), |a| a),
            Mode::Max => w.run(src, dst, T::MIN, |a: T, v: T| a.max(v), |a| a),
        }
    }, else bail!(InvalidOp, "reduce: unsupported dtype {}", x.dtype.name())));
    Ok(())
}
