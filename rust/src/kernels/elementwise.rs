//! Elementwise kernels: the unary, binary and comparison primitives and
//! `where`. Shapes and dtypes were checked by the caller.

use super::walk::{broadcast_strides, run, strided, Bf16, Elem, Float, Walk, Wide, F16};
use crate::error::{bail, Result};
use crate::graph::Opcode;
use crate::tensor::{TensorMut, TensorRef};
use crate::{math, DType};

/// Runs `$body` with `$T` bound to the element type of a float dtype.
macro_rules! with_float {
    ($dt:expr, $T:ident => $body:expr, else $other:expr) => {
        match $dt {
            DType::F32 => {
                type $T = f32;
                $body
            }
            DType::F64 => {
                type $T = f64;
                $body
            }
            DType::F16 => {
                type $T = F16;
                $body
            }
            DType::BF16 => {
                type $T = Bf16;
                $body
            }
            _ => $other,
        }
    };
}
pub(super) use with_float;

/// Runs `$body` with `$T` bound to the element type of an integer dtype and
/// `$U` to the unsigned type of its width.
macro_rules! with_int {
    ($dt:expr, $T:ident, $U:ident => $body:expr, else $other:expr) => {{
        macro_rules! arm {
            ($t:ty, $u:ty) => {{
                type $T = $t;
                #[allow(dead_code)]
                type $U = $u;
                $body
            }};
        }
        match $dt {
            DType::I8 => arm!(i8, u8),
            DType::U8 => arm!(u8, u8),
            DType::I16 => arm!(i16, u16),
            DType::U16 => arm!(u16, u16),
            DType::I32 => arm!(i32, u32),
            DType::U32 => arm!(u32, u32),
            DType::I64 => arm!(i64, u64),
            DType::U64 => arm!(u64, u64),
            _ => $other,
        }
    }};
}
pub(super) use with_int;

fn map1<T: Elem>(x: &[u8], out: &mut [u8], f: impl Fn(T) -> T) {
    for (d, s) in out.chunks_exact_mut(T::SIZE).zip(x.chunks_exact(T::SIZE)) {
        f(T::get(s)).put(d);
    }
}

pub(super) fn unary(op: Opcode, x: &TensorRef<'_>, out: &mut TensorMut<'_>) -> Result<()> {
    let (src, dst) = (x.data, &mut *out.data);
    with_float!(x.dtype, T => {
        let via_f64 = |f: fn(f64) -> f64| move |x: T| T::from_f64(f(x.f64()));
        match op {
            Opcode::NEG => {
                // Flip the sign bit, the top bit of the last byte.
                dst.copy_from_slice(src);
                for b in dst.iter_mut().skip(T::SIZE - 1).step_by(T::SIZE) {
                    *b ^= 0x80;
                }
            }
            Opcode::TRUNC => map1(src, dst, |x: T| T::narrow(x.wide().trunc())),
            Opcode::RECIP => map1(src, dst, |x: T| T::from_f64(1.0 / x.f64())),
            Opcode::SQRT => map1(src, dst, |x: T| T::from_f64(x.f64().sqrt())),
            Opcode::EXP2 => map1(src, dst, via_f64(math::exp2)),
            Opcode::LOG2 => map1(src, dst, via_f64(math::log2)),
            Opcode::SIN => map1(src, dst, via_f64(math::sin)),
            _ => bail!(InvalidOp, "{op}: no float kernel"),
        }
        Ok(())
    }, else with_int!(x.dtype, T, U => {
        match op {
            Opcode::NEG => map1(src, dst, |x: T| x.wrapping_neg()),
            Opcode::TRUNC => dst.copy_from_slice(src),
            _ => bail!(InvalidOp, "{op}: unsupported dtype {}", x.dtype.name()),
        }
        Ok(())
    }, else bail!(InvalidOp, "{op}: unsupported dtype {}", x.dtype.name())))
}

/// The two operands of a binary kernel and the walk that broadcasts them.
struct Pair<'a> {
    a: &'a [u8],
    b: &'a [u8],
    w: Walk<2>,
}

impl Pair<'_> {
    fn map<T: Elem, R: Elem>(&self, out: &mut [u8], f: impl Fn(T, T) -> R) {
        let (n, size) = (self.w.n, T::SIZE);
        let [sa, sb] = self.w.step;
        for ([oa, ob], out) in self
            .w
            .runs()
            .zip(out.chunks_exact_mut((n * R::SIZE).max(1)))
        {
            let dst = out.chunks_exact_mut(R::SIZE);
            let ea = |k| run(self.a, size, oa, k).chunks_exact(size).map(T::get);
            let eb = |k| run(self.b, size, ob, k).chunks_exact(size).map(T::get);
            match (sa, sb) {
                (1, 1) => dst
                    .zip(ea(n).zip(eb(n)))
                    .for_each(|(d, (a, b))| f(a, b).put(d)),
                (1, 0) => {
                    if let Some(b) = eb(1).next() {
                        dst.zip(ea(n)).for_each(|(d, a)| f(a, b).put(d));
                    }
                }
                (0, 1) => {
                    if let Some(a) = ea(1).next() {
                        dst.zip(eb(n)).for_each(|(d, b)| f(a, b).put(d));
                    }
                }
                _ => dst
                    .zip(strided(self.a, oa, sa, n).zip(strided(self.b, ob, sb, n)))
                    .for_each(|(d, (a, b))| f(a, b).put(d)),
            }
        }
    }
}

pub(super) fn binary(
    op: Opcode,
    a: &TensorRef<'_>,
    b: &TensorRef<'_>,
    out: &mut TensorMut<'_>,
) -> Result<()> {
    let (sa, sb) = (broadcast_strides(a.shape)?, broadcast_strides(b.shape)?);
    let p = Pair {
        a: a.data,
        b: b.data,
        w: Walk::new(out.shape, [&sa, &sb]),
    };
    let dst = &mut *out.data;
    let unsupported = || -> Result<()> {
        bail!(InvalidOp, "{op}: unsupported dtype {}", a.dtype.name());
    };
    if a.dtype == DType::BOOL {
        let t = |x: u8| x != 0;
        match op {
            Opcode::AND => p.map(dst, |a: u8, b: u8| u8::from(t(a) & t(b))),
            Opcode::OR => p.map(dst, |a: u8, b: u8| u8::from(t(a) | t(b))),
            Opcode::XOR => p.map(dst, |a: u8, b: u8| u8::from(t(a) ^ t(b))),
            Opcode::CMPEQ => p.map(dst, |a: u8, b: u8| u8::from(t(a) == t(b))),
            _ => return unsupported(),
        }
        return Ok(());
    }
    with_float!(a.dtype, T => {
        match op {
            Opcode::ADD => p.map(dst, |a: T, b: T| T::narrow(a.wide() + b.wide())),
            Opcode::MUL => p.map(dst, |a: T, b: T| T::narrow(a.wide() * b.wide())),
            Opcode::MAX => p.map(dst, |a: T, b: T| T::narrow(Wide::max(a.wide(), b.wide()))),
            Opcode::POW => p.map(dst, |a: T, b: T| T::from_f64(math::pow(a.f64(), b.f64()))),
            Opcode::CMPLT => p.map(dst, |a: T, b: T| u8::from(a.wide() < b.wide())),
            Opcode::CMPEQ => p.map(dst, |a: T, b: T| u8::from(a.wide() == b.wide())),
            _ => return unsupported(),
        }
        Ok(())
    }, else with_int!(a.dtype, T, U => {
        match op {
            Opcode::ADD => p.map(dst, |a: T, b: T| a.wrapping_add(b)),
            Opcode::MUL => p.map(dst, |a: T, b: T| a.wrapping_mul(b)),
            Opcode::MAX => p.map(dst, |a: T, b: T| a.max(b)),
            // By zero the result is unspecified; it is 0 here.
            Opcode::IDIV => p.map(dst, |a: T, b: T| if b == 0 { 0 } else { a.wrapping_div(b) }),
            Opcode::IMOD => p.map(dst, |a: T, b: T| if b == 0 { 0 } else { a.wrapping_rem(b) }),
            Opcode::SHL => p.map(dst, |a: T, b: T| {
                let s = b as U;
                if s >= T::BITS as U { 0 } else { a.wrapping_shl(s as u32) }
            }),
            Opcode::SHR => p.map(dst, |a: T, b: T| {
                // Shifting by w - 1 twice fills with the sign, or zeros.
                let s = b as U;
                let last = T::BITS - 1;
                if s > last as U {
                    a.wrapping_shr(last).wrapping_shr(last)
                } else {
                    a.wrapping_shr(s as u32)
                }
            }),
            Opcode::AND => p.map(dst, |a: T, b: T| a & b),
            Opcode::OR => p.map(dst, |a: T, b: T| a | b),
            Opcode::XOR => p.map(dst, |a: T, b: T| a ^ b),
            Opcode::CMPLT => p.map(dst, |a: T, b: T| u8::from(a < b)),
            Opcode::CMPEQ => p.map(dst, |a: T, b: T| u8::from(a == b)),
            _ => return unsupported(),
        }
        Ok(())
    }, else unsupported()))
}

pub(super) fn select(
    c: &TensorRef<'_>,
    a: &TensorRef<'_>,
    b: &TensorRef<'_>,
    out: &mut TensorMut<'_>,
) -> Result<()> {
    let (sc, sa, sb) = (
        broadcast_strides(c.shape)?,
        broadcast_strides(a.shape)?,
        broadcast_strides(b.shape)?,
    );
    let w = Walk::new(out.shape, [&sc, &sa, &sb]);
    match a.dtype.block_bytes() {
        1 => select_as::<u8>(&w, c.data, a.data, b.data, out.data),
        2 => select_as::<u16>(&w, c.data, a.data, b.data, out.data),
        4 => select_as::<u32>(&w, c.data, a.data, b.data, out.data),
        _ => select_as::<u64>(&w, c.data, a.data, b.data, out.data),
    }
    Ok(())
}

fn select_as<T: Elem>(w: &Walk<3>, c: &[u8], a: &[u8], b: &[u8], out: &mut [u8]) {
    let (n, size) = (w.n, T::SIZE);
    let [sc, sa, sb] = w.step;
    for ([oc, oa, ob], out) in w.runs().zip(out.chunks_exact_mut((n * size).max(1))) {
        let dst = out.chunks_exact_mut(size);
        if (sc, sa, sb) == (1, 1, 1) {
            let ea = run(a, size, oa, n).chunks_exact(size).map(T::get);
            let eb = run(b, size, ob, n).chunks_exact(size).map(T::get);
            for (d, (&c, (a, b))) in dst.zip(run(c, 1, oc, n).iter().zip(ea.zip(eb))) {
                (if c != 0 { a } else { b }).put(d);
            }
            continue;
        }
        let ab = strided::<T>(a, oa, sa, n).zip(strided::<T>(b, ob, sb, n));
        for (d, (c, (a, b))) in dst.zip(strided::<u8>(c, oc, sc, n).zip(ab)) {
            (if c != 0 { a } else { b }).put(d);
        }
    }
}
