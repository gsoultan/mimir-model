//! Kernels for the 33 primitives (spec/primitives.md).
//!
//! [`eval`] checks one operation against the type, shape and attribute
//! rules of the spec and writes its result into a buffer the caller owns.
//! It allocates nothing and no input makes it panic.
//!
//! The kernels run in IEEE mode for every float dtype: subnormals are never
//! flushed (section 3.4). Every result is the same on every platform.

pub(crate) mod attention;
mod cast;
pub(crate) mod composite;
pub(crate) mod conv;
mod dense;
mod elementwise;
pub(crate) mod fast;
pub(crate) mod map;
pub(crate) mod matrix;
mod movement;
pub(crate) mod quantized;
mod reduce;
pub(crate) mod transformer;
mod walk;

use crate::error::{bail, Result};
use crate::graph::{Attr, AttrValue, Ints, Opcode};
use crate::tensor::{Dims, Tensor, TensorMut, TensorRef};
use crate::DType;
use cast::is_storage;
use reduce::Mode;

/// How many inputs a primitive takes; `None` for an opcode that is not one.
pub fn num_inputs(op: Opcode) -> Option<usize> {
    Some(match op {
        Opcode::CONST => 0,
        Opcode::WHERE | Opcode::SCATTER => 3,
        Opcode::GATHER => 2,
        _ if (Opcode::ADD..=Opcode::CMPEQ).contains(&op) => 2,
        _ if (Opcode::NEG..=Opcode::DEQUANTIZE).contains(&op) => 1,
        _ => return None,
    })
}

/// Whether arithmetic on a dtype is float arithmetic.
fn is_arith(dt: DType) -> bool {
    matches!(dt, DType::F64 | DType::F32 | DType::F16 | DType::BF16)
}

fn is_int(dt: DType) -> bool {
    use DType as D;
    matches!(
        dt,
        D::I8 | D::U8 | D::I16 | D::U16 | D::I32 | D::U32 | D::I64 | D::U64
    )
}

/// The attributes an op may have; the flag says whether it is required.
fn attr_spec(op: Opcode) -> &'static [(&'static str, bool)] {
    match op {
        Opcode::CAST | Opcode::BITCAST => &[("to", true)],
        Opcode::REDUCE => &[("mode", true), ("axes", true)],
        Opcode::RESHAPE => &[("shape", true)],
        Opcode::PERMUTE => &[("perm", true)],
        Opcode::PAD => &[("pads", true), ("value", false)],
        Opcode::SHRINK => &[("begin", true), ("end", true)],
        Opcode::GATHER | Opcode::SCATTER => &[("axis", true)],
        Opcode::CONST => &[("value", true)],
        _ => &[],
    }
}

/// An op's attributes, checked to be the ones its spec lists, once each.
struct Attrs<'a> {
    /// Values in the order of the spec; no op has more than two.
    v: [Option<AttrValue<'a>>; 2],
}

impl<'a> Attrs<'a> {
    fn new(op: Opcode, attrs: impl Iterator<Item = Attr<'a>>) -> Result<Attrs<'a>> {
        let spec = attr_spec(op);
        let mut v = [None; 2];
        for a in attrs {
            let slot = spec.iter().zip(&mut v).find(|((k, _), _)| *k == a.key);
            match slot {
                None => bail!(InvalidOp, "{op}: unknown attribute {:?}", a.key),
                Some((_, Some(_))) => bail!(InvalidOp, "{op}: duplicate attribute {:?}", a.key),
                Some((_, slot)) => *slot = Some(a.value),
            }
        }
        for ((key, required), v) in spec.iter().zip(&v) {
            if *required && v.is_none() {
                bail!(InvalidOp, "{op}: missing attribute {key:?}");
            }
        }
        Ok(Attrs { v })
    }

    fn ints(&self, op: Opcode, i: usize) -> Result<Ints<'a>> {
        match self.v.get(i) {
            Some(Some(AttrValue::Ints(v))) => Ok(*v),
            _ => wrong_type(op, i),
        }
    }

    fn dtype(&self, op: Opcode) -> Result<DType> {
        match self.v {
            [Some(AttrValue::DType(v)), _] => Ok(v),
            _ => wrong_type(op, 0),
        }
    }

    fn string(&self, op: Opcode) -> Result<&'a str> {
        match self.v {
            [Some(AttrValue::String(v)), _] => Ok(v),
            _ => wrong_type(op, 0),
        }
    }

    fn int(&self, op: Opcode) -> Result<i64> {
        match self.v {
            [Some(AttrValue::Int(v)), _] => Ok(v),
            _ => wrong_type(op, 0),
        }
    }
}

fn wrong_type<T>(op: Opcode, i: usize) -> Result<T> {
    let key = attr_spec(op).get(i).map_or("", |s| s.0);
    bail!(InvalidOp, "{op}: attribute {key:?} has the wrong type");
}

/// A non-negative list as sizes; `None` when it has a negative entry or one
/// that does not fit.
fn sizes(v: Ints<'_>) -> Result<Option<Dims>> {
    let mut d = Dims::default();
    for x in v.iter() {
        match usize::try_from(x) {
            Ok(x) => d.push(x)?,
            Err(_) => return Ok(None),
        }
    }
    Ok(Some(d))
}

/// Whether input `i` of an op may be a storage float (section 2.2).
fn storage_ok(op: Opcode, i: usize) -> bool {
    match op {
        Opcode::CAST | Opcode::BITCAST | Opcode::DEQUANTIZE => true,
        Opcode::RESHAPE | Opcode::EXPAND | Opcode::PERMUTE | Opcode::PAD | Opcode::SHRINK => true,
        Opcode::WHERE => i != 0,
        Opcode::GATHER | Opcode::SCATTER => i != 1,
        _ => false,
    }
}

/// Runs one primitive, opcodes 1 to 33, and returns its result in a new
/// tensor of the declared type. See [`eval`].
pub fn eval_new<'a>(
    op: Opcode,
    attrs: impl IntoIterator<Item = Attr<'a>>,
    inputs: &[TensorRef<'_>],
    dtype: DType,
    shape: &[usize],
) -> Result<Tensor> {
    let mut out = Tensor::zeros(dtype, shape)?;
    eval(op, attrs, inputs, &mut out.view_mut())?;
    Ok(out)
}

/// Runs one primitive, opcodes 1 to 33, on concrete inputs.
///
/// `out` has the declared type of the result, which is checked against the
/// type and shape rules of the spec; a violation of any rule is an
/// `invalid-op` error, and `out` is then unchanged or partly written. Its
/// previous content does not matter.
pub fn eval<'a>(
    op: Opcode,
    attrs: impl IntoIterator<Item = Attr<'a>>,
    inputs: &[TensorRef<'_>],
    out: &mut TensorMut<'_>,
) -> Result<()> {
    let Some(want) = num_inputs(op) else {
        bail!(InvalidOp, "opcode {} is not a primitive", op.0);
    };
    if inputs.len() != want {
        bail!(InvalidOp, "{op}: {} inputs, want {want}", inputs.len());
    }
    for (i, t) in inputs.iter().enumerate() {
        t.check()?;
        if t.dtype.is_block() && op != Opcode::DEQUANTIZE {
            bail!(
                InvalidOp,
                "{op}: block dtype {} is only valid as the input of dequantize",
                t.dtype.name()
            );
        }
        if is_storage(t.dtype) && !storage_ok(op, i) {
            bail!(
                InvalidOp,
                "{op}: storage float {} is not valid here",
                t.dtype.name()
            );
        }
    }
    out.check()?;
    let attrs = Attrs::new(op, attrs.into_iter())?;
    match inputs {
        [] => constant(&attrs, out),
        [x] => one_input(op, &attrs, x, out),
        [a, b] if op != Opcode::GATHER => binary(op, a, b, out),
        [data, ind] => gather_scatter(op, &attrs, data, ind, None, out),
        [c, a, b] if op == Opcode::WHERE => select(c, a, b, out),
        [data, ind, upd] => gather_scatter(op, &attrs, data, ind, Some(upd), out),
        _ => Ok(()),
    }
}

/// Checks the derived type of a result against the declared one.
fn declared(op: Opcode, dt: DType, shape: &[usize], out: &TensorMut<'_>) -> Result<()> {
    if dt != out.dtype || shape != out.shape {
        bail!(
            InvalidOp,
            "{op}: result is {}{shape:?}, declared {}{:?}",
            dt.name(),
            out.dtype.name(),
            out.shape
        );
    }
    Ok(())
}

fn unsupported(op: Opcode, dt: DType) -> Result<()> {
    bail!(InvalidOp, "{op}: unsupported dtype {}", dt.name());
}

fn constant(a: &Attrs<'_>, out: &mut TensorMut<'_>) -> Result<()> {
    if is_storage(out.dtype) || out.dtype.is_block() {
        return unsupported(Opcode::CONST, out.dtype);
    }
    let [Some(v), _] = a.v else {
        return wrong_type(Opcode::CONST, 0);
    };
    let (bytes, n) = scalar(Opcode::CONST, 0, out.dtype, v)?;
    movement::fill(bytes.get(..n).unwrap_or(&[]), out.data);
    Ok(())
}

/// Converts the `value` attribute of const and pad to one element
/// (section 5.32): its bytes, and how many there are.
pub(crate) fn scalar(
    op: Opcode,
    i: usize,
    dt: DType,
    v: AttrValue<'_>,
) -> Result<([u8; 8], usize)> {
    // Which i64 and f64 values an integer dtype holds exactly.
    let exact = elementwise::with_int!(dt, T, U => match v {
        AttrValue::Int(v) => T::try_from(v).is_ok(),
        // Casting there and back changes any value that does not fit, but
        // for the top of the 64-bit range, which rounds up on the way.
        AttrValue::Float(f) => {
            f as T as f64 == f && (T::BITS < 64 || f < T::MAX as f64)
        }
        _ => true,
    }, else dt != DType::BOOL
        || matches!(v, AttrValue::Int(0 | 1))
        || matches!(v, AttrValue::Float(f) if f == 0.0 || f == 1.0));
    if !exact {
        bail!(
            InvalidOp,
            "{op}: value {v:?} is not representable in {}",
            dt.name()
        );
    }
    let mut out = [0u8; 8];
    let n = dt.block_bytes() as usize;
    let dst = out.get_mut(..n).unwrap_or(&mut []);
    match v {
        AttrValue::Int(v) => cast::cast(DType::I64, &v.to_le_bytes(), dt, dst)?,
        AttrValue::Float(v) => cast::cast(DType::F64, &v.to_le_bytes(), dt, dst)?,
        _ => return wrong_type(op, i),
    }
    Ok((out, n))
}

fn one_input(op: Opcode, a: &Attrs<'_>, x: &TensorRef<'_>, out: &mut TensorMut<'_>) -> Result<()> {
    let dt = x.dtype;
    match op {
        Opcode::CAST => {
            let to = a.dtype(op)?;
            if !to.is_valid() || to.is_block() {
                bail!(InvalidOp, "cannot cast {} to {}", dt.name(), to.name());
            }
            declared(op, to, x.shape, out)?;
            cast::cast(dt, x.data, to, out.data)
        }
        Opcode::BITCAST => {
            let to = a.dtype(op)?;
            let bad = !to.is_valid() || to.is_block() || to == DType::BOOL || dt == DType::BOOL;
            if bad || to.block_bytes() != dt.block_bytes() {
                bail!(InvalidOp, "cannot bitcast {} to {}", dt.name(), to.name());
            }
            declared(op, to, x.shape, out)?;
            out.data.copy_from_slice(x.data);
            Ok(())
        }
        Opcode::DEQUANTIZE => {
            let from = dt.is_block() || is_storage(dt) || matches!(dt, DType::F16 | DType::BF16);
            if !from || !matches!(out.dtype, DType::F32 | DType::BF16) {
                bail!(
                    InvalidOp,
                    "cannot dequantize {} to {}",
                    dt.name(),
                    out.dtype.name()
                );
            }
            declared(op, out.dtype, x.shape, out)?;
            movement::dequantize(x, out.dtype, out.data)
        }
        Opcode::REDUCE => reduce(a, x, out),
        Opcode::RESHAPE => {
            let target = a.ints(op, 0)?;
            let matches = |(d, &n): (i64, &usize)| d == -1 || usize::try_from(d) == Ok(n);
            if target.len() != out.shape.len() || !target.iter().zip(out.shape).all(matches) {
                bail!(
                    InvalidOp,
                    "reshape: attribute {target:?} does not match output {:?}",
                    out.shape
                );
            }
            // One dtype and one byte size mean one element count.
            if dt != out.dtype || x.data.len() != out.data.len() {
                return declared(op, dt, x.shape, out);
            }
            out.data.copy_from_slice(x.data);
            Ok(())
        }
        Opcode::EXPAND => {
            let fits = |(&d, &n): (&usize, &usize)| d == 1 || d == n;
            if x.shape.len() != out.shape.len() || !x.shape.iter().zip(out.shape).all(fits) {
                bail!(InvalidOp, "cannot expand {:?} to {:?}", x.shape, out.shape);
            }
            declared(op, dt, out.shape, out)?;
            movement::expand(x, out)
        }
        Opcode::PERMUTE => permute(a, x, out),
        Opcode::PAD => pad(a, x, out),
        Opcode::SHRINK => shrink(a, x, out),
        _ => {
            if !(is_arith(dt) || is_int(dt) && matches!(op, Opcode::NEG | Opcode::TRUNC)) {
                return unsupported(op, dt);
            }
            declared(op, dt, x.shape, out)?;
            elementwise::unary(op, x, out)
        }
    }
}

fn reduce(a: &Attrs<'_>, x: &TensorRef<'_>, out: &mut TensorMut<'_>) -> Result<()> {
    let op = Opcode::REDUCE;
    let mode = match a.string(op)? {
        "add" => Mode::Add,
        "mul" => Mode::Mul,
        "max" => Mode::Max,
        m => bail!(InvalidOp, "reduce: unknown mode {m:?}"),
    };
    let axes = a.ints(op, 1)?;
    let mut shape = Dims::new(x.shape)?;
    let mut mask = 0u32;
    for ax in axes.iter() {
        let slot = usize::try_from(ax).ok().and_then(|i| shape.get_mut(i));
        match slot {
            // The rank is at most 8, so the shift is in range.
            Some(s) if mask & 1 << ax == 0 => {
                mask |= 1 << ax;
                *s = 1;
            }
            _ => bail!(InvalidOp, "reduce: invalid axes {axes:?}"),
        }
    }
    if !is_arith(x.dtype) && !is_int(x.dtype) {
        return unsupported(op, x.dtype);
    }
    declared(op, x.dtype, &shape, out)?;
    reduce::reduce(x, mode, |i| mask >> i & 1 == 1, out)
}

fn permute(a: &Attrs<'_>, x: &TensorRef<'_>, out: &mut TensorMut<'_>) -> Result<()> {
    let op = Opcode::PERMUTE;
    let given = a.ints(op, 0)?;
    let perm = sizes(given)?.filter(|p| p.len() == x.shape.len());
    let Some(perm) = perm else {
        bail!(InvalidOp, "permute: {given:?} is not a permutation");
    };
    let (mut shape, mut seen) = (Dims::default(), 0u32);
    for &p in perm.iter() {
        match x.shape.get(p) {
            Some(&n) if seen & 1 << p == 0 => {
                seen |= 1 << p;
                shape.push(n)?;
            }
            _ => bail!(InvalidOp, "permute: {given:?} is not a permutation"),
        }
    }
    declared(op, x.dtype, &shape, out)?;
    movement::permute(x, &perm, out)
}

fn pad(a: &Attrs<'_>, x: &TensorRef<'_>, out: &mut TensorMut<'_>) -> Result<()> {
    let op = Opcode::PAD;
    let pads = a.ints(op, 0)?;
    if pads.len() != 2 * x.shape.len() {
        bail!(InvalidOp, "pad: {pads:?} has the wrong length");
    }
    let (mut shape, mut before) = (Dims::default(), Dims::default());
    let mut it = pads.iter().map(|p| usize::try_from(p).ok());
    for &n in x.shape {
        let (Some(Some(lo)), Some(Some(hi))) = (it.next(), it.next()) else {
            bail!(InvalidOp, "pad: negative padding {pads:?}");
        };
        match n.checked_add(lo).and_then(|n| n.checked_add(hi)) {
            Some(n) => shape.push(n)?,
            None => bail!(InvalidOp, "pad: {pads:?} overflows"),
        }
        before.push(lo)?;
    }
    declared(op, x.dtype, &shape, out)?;
    let v = match a.v {
        [_, Some(v)] => v,
        _ => AttrValue::Int(0),
    };
    let (value, n) = scalar(op, 1, x.dtype, v)?;
    movement::pad(x, &before, value.get(..n).unwrap_or(&[]), out)
}

fn shrink(a: &Attrs<'_>, x: &TensorRef<'_>, out: &mut TensorMut<'_>) -> Result<()> {
    let op = Opcode::SHRINK;
    let (begin, end) = (a.ints(op, 0)?, a.ints(op, 1)?);
    if begin.len() != x.shape.len() || end.len() != x.shape.len() {
        bail!(
            InvalidOp,
            "shrink: begin and end must have rank {}",
            x.shape.len()
        );
    }
    let (mut shape, mut from) = (Dims::default(), Dims::default());
    for ((b, e), &n) in begin.iter().zip(end.iter()).zip(x.shape) {
        let hi = if e == -1 {
            Some(n)
        } else {
            usize::try_from(e).ok()
        };
        match (usize::try_from(b).ok(), hi) {
            (Some(b), Some(e)) if b <= e && e <= n => {
                shape.push(e - b)?;
                from.push(b)?;
            }
            _ => bail!(
                InvalidOp,
                "shrink: [{b}, {e}) is outside an axis of size {n}"
            ),
        }
    }
    declared(op, x.dtype, &shape, out)?;
    movement::shrink(x, &from, out)
}

/// The shape equal-rank shapes broadcast to (section 3.1).
pub(crate) fn broadcast(op: Opcode, shapes: &[&[usize]]) -> Result<Dims> {
    let mut out = Dims::new(shapes.first().copied().unwrap_or(&[]))?;
    for s in shapes.iter().skip(1) {
        if s.len() != out.len() {
            bail!(InvalidOp, "{op}: ranks differ: {shapes:?}");
        }
        for (o, &n) in out.iter_mut().zip(*s) {
            if *o == 1 {
                *o = n;
            } else if n != 1 && n != *o {
                bail!(InvalidOp, "{op}: cannot broadcast {shapes:?}");
            }
        }
    }
    Ok(out)
}

fn binary(op: Opcode, a: &TensorRef<'_>, b: &TensorRef<'_>, out: &mut TensorMut<'_>) -> Result<()> {
    let dt = a.dtype;
    if dt != b.dtype {
        bail!(
            InvalidOp,
            "{op}: operand dtypes {} and {} differ",
            dt.name(),
            b.dtype.name()
        );
    }
    let ok = match op {
        Opcode::POW => is_arith(dt),
        Opcode::IDIV | Opcode::IMOD | Opcode::SHL | Opcode::SHR => is_int(dt),
        Opcode::AND | Opcode::OR | Opcode::XOR => is_int(dt) || dt == DType::BOOL,
        Opcode::CMPEQ => is_arith(dt) || is_int(dt) || dt == DType::BOOL,
        _ => is_arith(dt) || is_int(dt),
    };
    if !ok {
        return unsupported(op, dt);
    }
    let shape = broadcast(op, &[a.shape, b.shape])?;
    let to = if matches!(op, Opcode::CMPLT | Opcode::CMPEQ) {
        DType::BOOL
    } else {
        dt
    };
    declared(op, to, &shape, out)?;
    elementwise::binary(op, a, b, out)
}

fn select(
    c: &TensorRef<'_>,
    a: &TensorRef<'_>,
    b: &TensorRef<'_>,
    out: &mut TensorMut<'_>,
) -> Result<()> {
    let op = Opcode::WHERE;
    if c.dtype != DType::BOOL || a.dtype != b.dtype {
        bail!(
            InvalidOp,
            "where: cond must be bool and a, b must share a dtype"
        );
    }
    let shape = broadcast(op, &[c.shape, a.shape, b.shape])?;
    declared(op, a.dtype, &shape, out)?;
    elementwise::select(c, a, b, out)
}

fn gather_scatter(
    op: Opcode,
    a: &Attrs<'_>,
    data: &TensorRef<'_>,
    ind: &TensorRef<'_>,
    upd: Option<&TensorRef<'_>>,
    out: &mut TensorMut<'_>,
) -> Result<()> {
    let axis = a.int(op)?;
    let split = usize::try_from(axis)
        .ok()
        .filter(|a| *a < data.shape.len())
        .and_then(|a| Some((a, data.shape.get(..a)?, data.shape.get(a + 1..)?)));
    let Some((axis, before, after)) = split else {
        bail!(
            InvalidOp,
            "{op}: axis {axis} is invalid for rank {}",
            data.shape.len()
        );
    };
    if !matches!(ind.dtype, DType::I32 | DType::I64) {
        bail!(
            InvalidOp,
            "{op}: indices must be i32 or i64, not {}",
            ind.dtype.name()
        );
    }
    let mut shape = Dims::default();
    for &n in before.iter().chain(ind.shape).chain(after) {
        shape.push(n)?;
    }
    let Some(upd) = upd else {
        declared(op, data.dtype, &shape, out)?;
        movement::gather(data, ind, axis, out.data);
        return Ok(());
    };
    if upd.dtype != data.dtype || *upd.shape != *shape {
        bail!(
            InvalidOp,
            "scatter: updates must be {}{:?}, not {}{:?}",
            data.dtype.name(),
            &*shape,
            upd.dtype.name(),
            upd.shape
        );
    }
    declared(op, data.dtype, data.shape, out)?;
    out.data.copy_from_slice(data.data);
    movement::scatter(data.dtype, data.shape, ind, upd.data, axis, out.data);
    Ok(())
}

/// Replaces slices of `data` along `axis`, as `scatter` does, where it is,
/// and saves in `undo`, as long as `ind` and `upd` together, what
/// [`unrenew`] needs to change it back. The shapes must have been checked.
pub(crate) fn renew(
    data: &mut TensorMut<'_>,
    ind: &TensorRef<'_>,
    upd: &[u8],
    axis: usize,
    undo: &mut [u8],
) {
    let (at, old) = undo.split_at_mut(ind.data.len().min(undo.len()));
    at.copy_from_slice(ind.data);
    let before = TensorRef {
        dtype: data.dtype,
        shape: data.shape,
        data: data.data,
    };
    movement::gather(&before, ind, axis, old);
    movement::scatter(data.dtype, data.shape, ind, upd, axis, data.data);
}

/// Takes back a [`renew`]: `ind` is the type of its indices.
pub(crate) fn unrenew(data: &mut TensorMut<'_>, ind: (DType, &[usize]), axis: usize, undo: &[u8]) {
    let size = ind
        .1
        .iter()
        .fold(movement::elem_size(ind.0), |a, n| a.wrapping_mul(*n));
    let (at, old) = undo.split_at(size.min(undo.len()));
    let ind = TensorRef {
        dtype: ind.0,
        shape: ind.1,
        data: at,
    };
    movement::scatter(data.dtype, data.shape, &ind, old, axis, data.data);
}
