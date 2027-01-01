//! The standard library (spec/stdlib.md): each composite as the steps of
//! its canonical body.

use super::plan::{Builder, PlanAttr, Turns, Work, T};
use crate::error::{bail, Result};
use crate::graph::{Attr, AttrValue, Opcode};
use crate::kernels::attention::{self, Attention};
use crate::kernels::composite::{sortable, Conv, Linear, Tolerance};
use crate::kernels::conv::Fast;
use crate::kernels::transformer::{self, Gate};
use crate::tensor::Dims;
use crate::{math, DType};
use std::f64::consts::{FRAC_PI_2, LOG2_E, PI};

/// The standard-library composites this crate runs, as `name.vN`.
pub(super) const SUPPORTED: &[&str] = &[
    "argsort.v1",
    "attention.v1",
    "attention.v2",
    "conv2d.v1",
    "cos.v1",
    "cumsum.v1",
    "dequant_matmul.v1",
    "dequant_matmul_a8.v1",
    "dequant_matmul_a8.v2",
    "embedding.v1",
    "erf.v1",
    "exp.v1",
    "geglu.v1",
    "gelu_erf.v1",
    "gelu_tanh.v1",
    "layer_norm.v1",
    "linear.v1",
    "log.v1",
    "log_softmax.v1",
    "matmul.v1",
    "mean.v1",
    "rms_norm.v1",
    "rope.v1",
    "rope.v2",
    "rsqrt.v1",
    "sigmoid.v1",
    "silu.v1",
    "softmax.v1",
    "swiglu.v1",
    "tanh.v1",
    "top_k.v1",
    "variance.v1",
];

fn is_float(dt: DType) -> bool {
    matches!(dt, DType::F64 | DType::F32 | DType::F16 | DType::BF16)
}

fn is_storage(dt: DType) -> bool {
    matches!(dt, DType::F8_E4M3 | DType::F8_E5M2)
}

/// The computation dtype (section 1.4).
fn compute(dt: DType) -> DType {
    match dt {
        DType::F16 | DType::BF16 => DType::F32,
        _ => dt,
    }
}

/// The attributes of a call, but for its name and version.
struct Attrs<'a>(&'a [Attr<'a>]);

impl<'a> Attrs<'a> {
    /// Rejects attributes other than `known`.
    fn only(&self, known: &[&str]) -> Result<()> {
        match self.0.iter().find(|a| !known.contains(&a.key)) {
            Some(a) => bail!(InvalidOp, "unknown attribute {:?}", a.key),
            None => Ok(()),
        }
    }

    fn get(&self, key: &str) -> Option<AttrValue<'a>> {
        self.0.iter().rev().find(|a| a.key == key).map(|a| a.value)
    }

    fn int(&self, key: &str, default: i64) -> Result<i64> {
        match self.get(key) {
            None => Ok(default),
            Some(AttrValue::Int(v)) => Ok(v),
            _ => bail!(InvalidOp, "attribute {key:?} must be an int"),
        }
    }

    fn float(&self, key: &str, default: f64) -> Result<f64> {
        match self.get(key) {
            None => Ok(default),
            Some(AttrValue::Float(v)) => Ok(v),
            _ => bail!(InvalidOp, "attribute {key:?} must be a float"),
        }
    }

    /// A bool, which is encoded as an int.
    fn flag(&self, key: &str, default: bool) -> Result<bool> {
        match self.get(key) {
            None => Ok(default),
            Some(AttrValue::Int(v @ (0 | 1))) => Ok(v == 1),
            _ => bail!(InvalidOp, "attribute {key:?} must be an int 0 or 1"),
        }
    }

    /// Exactly N sizes of at most 2^20.
    fn sizes<const N: usize>(&self, key: &str, default: [usize; N]) -> Result<[usize; N]> {
        let list = match self.get(key) {
            None => return Ok(default),
            Some(AttrValue::Ints(v)) if v.len() == N => v,
            _ => bail!(InvalidOp, "attribute {key:?} must be {N} ints"),
        };
        let mut out = default;
        for (o, v) in out.iter_mut().zip(list.iter()) {
            *o = match usize::try_from(v) {
                Ok(v) if v <= 1 << 20 => v,
                _ => bail!(InvalidOp, "attribute {key:?} is {list:?}"),
            };
        }
        Ok(out)
    }

    /// The attribute `axis` of an operand of rank `rank`; negative values
    /// count from the end.
    fn axis(&self, default: i64, rank: usize) -> Result<usize> {
        axis(self.int("axis", default)?, rank)
    }

    /// The attribute `axes`, as [`Attrs::axis`] and without repeats.
    fn axes(&self, rank: usize) -> Result<Vec<usize>> {
        let Some(AttrValue::Ints(v)) = self.get("axes") else {
            bail!(InvalidOp, "attribute \"axes\" must be ints");
        };
        let mut axes = Vec::new();
        for a in v.iter() {
            let a = axis(a, rank)?;
            if axes.contains(&a) {
                bail!(InvalidOp, "axis {a} given twice");
            }
            axes.push(a);
        }
        Ok(axes)
    }
}

fn axis(a: i64, rank: usize) -> Result<usize> {
    let i = if a < 0 {
        a.checked_add(rank as i64)
    } else {
        Some(a)
    };
    match i.and_then(|i| usize::try_from(i).ok()) {
        Some(i) if i < rank => Ok(i),
        _ => bail!(InvalidOp, "axis {a} is out of range for rank {rank}"),
    }
}

/// How many elements there are along `axes`.
fn count(x: &T, axes: impl IntoIterator<Item = usize>) -> f64 {
    axes.into_iter().map(|a| x.dim(a) as f64).product()
}

/// `shape` with axis `ax` of size `n`.
fn with_axis(shape: &Dims, ax: usize, n: usize) -> Dims {
    let mut s = *shape;
    if let Some(d) = s.get_mut(ax) {
        *d = n;
    }
    s
}

/// `ones` axes of size 1, and then `rest`.
fn after_ones(ones: usize, rest: &[usize]) -> Result<Dims> {
    let mut s = Dims::default();
    for _ in 0..ones {
        s.push(1)?;
    }
    for &n in rest {
        s.push(n)?;
    }
    Ok(s)
}

fn arity(
    inputs: &[T],
    outputs: usize,
    want: std::ops::RangeInclusive<usize>,
    out: usize,
) -> Result<()> {
    if !want.contains(&inputs.len()) || outputs != out {
        bail!(
            InvalidOp,
            "takes {} to {} inputs and gives {out} outputs, not {} and {outputs}",
            want.start(),
            want.end(),
            inputs.len()
        );
    }
    Ok(())
}

fn float_input(x: &T) -> Result<()> {
    if !is_float(x.dtype) {
        bail!(InvalidOp, "the input must be a float, not {}", x.describe());
    }
    Ok(())
}

/// Checks an operand such as a bias against the type it must have.
fn expect(what: &str, t: &T, dtype: DType, shape: &[usize]) -> Result<()> {
    if t.dtype != dtype || *t.shape != *shape {
        bail!(
            InvalidOp,
            "{what} is {}, want {}{shape:?}",
            t.describe(),
            dtype.name()
        );
    }
    Ok(())
}

// The body macros of section 2.2.
impl Builder<'_, '_> {
    fn un(&mut self, op: Opcode, x: T) -> Result<T> {
        self.prim(op, Vec::new(), &[x], x.dtype, &x.shape)
    }

    fn add(&mut self, x: T, y: T) -> Result<T> {
        self.bin(Opcode::ADD, x, y)
    }

    fn mul(&mut self, x: T, y: T) -> Result<T> {
        self.bin(Opcode::MUL, x, y)
    }

    fn sub(&mut self, x: T, y: T) -> Result<T> {
        let y = self.un(Opcode::NEG, y)?;
        self.add(x, y)
    }

    fn div(&mut self, x: T, y: T) -> Result<T> {
        let y = self.un(Opcode::RECIP, y)?;
        self.mul(x, y)
    }

    fn exp2(&mut self, x: T) -> Result<T> {
        self.un(Opcode::EXP2, x)
    }

    /// `k(v)`: a constant of the dtype and rank of `like`.
    fn k(&mut self, v: f64, like: T) -> Result<T> {
        let value = PlanAttr::plain("value", AttrValue::Float(v));
        let shape = after_ones(like.rank(), &[])?;
        self.prim(Opcode::CONST, vec![value], &[], like.dtype, &shape)
    }

    /// `x * k(v)`.
    fn scale(&mut self, x: T, v: f64) -> Result<T> {
        let k = self.k(v, x)?;
        self.mul(x, k)
    }

    /// `x + k(v)`.
    fn offset(&mut self, x: T, v: f64) -> Result<T> {
        let k = self.k(v, x)?;
        self.add(x, k)
    }

    fn reduce(&mut self, mode: &'static str, x: T, axes: &[usize]) -> Result<T> {
        let mut shape = x.shape;
        for &a in axes {
            shape = with_axis(&shape, a, 1);
        }
        let attrs = vec![
            PlanAttr::plain("mode", AttrValue::String(mode)),
            PlanAttr::ints("axes", axes.iter().copied()),
        ];
        self.prim(Opcode::REDUCE, attrs, &[x], x.dtype, &shape)
    }

    /// The same bytes in another shape, with as many elements.
    fn reshape(&mut self, x: T, shape: &[usize]) -> Result<T> {
        Ok(T {
            shape: Dims::new(shape)?,
            ..x
        })
    }

    fn cast(&mut self, x: T, to: DType) -> Result<T> {
        if x.dtype == to {
            return Ok(x);
        }
        let attrs = vec![PlanAttr::plain("to", AttrValue::DType(to))];
        self.prim(Opcode::CAST, attrs, &[x], to, &x.shape)
    }

    fn permute(&mut self, x: T, perm: &[usize]) -> Result<T> {
        let mut shape = Dims::default();
        for &p in perm {
            shape.push(x.dim(p))?;
        }
        let attrs = vec![PlanAttr::ints("perm", perm.iter().copied())];
        self.prim(Opcode::PERMUTE, attrs, &[x], x.dtype, &shape)
    }

    /// `[lo, hi)` on axis `ax`.
    fn slice(&mut self, x: T, ax: usize, lo: usize, hi: usize) -> Result<T> {
        let begin = (0..x.rank()).map(|i| if i == ax { lo } else { 0 });
        let end = (0..x.rank()).map(|i| if i == ax { hi } else { x.dim(i) });
        let attrs = vec![PlanAttr::ints("begin", begin), PlanAttr::ints("end", end)];
        let shape = with_axis(&x.shape, ax, hi - lo);
        self.prim(Opcode::SHRINK, attrs, &[x], x.dtype, &shape)
    }

    fn pad(&mut self, x: T, ax: usize, before: usize, after: usize) -> Result<T> {
        let pads = (0..x.rank()).flat_map(|i| if i == ax { [before, after] } else { [0, 0] });
        let attrs = vec![PlanAttr::ints("pads", pads)];
        let shape = with_axis(&x.shape, ax, x.dim(ax) + before + after);
        self.prim(Opcode::PAD, attrs, &[x], x.dtype, &shape)
    }

    fn concat(&mut self, x: T, y: T, ax: usize) -> Result<T> {
        let (n, m) = (x.dim(ax), y.dim(ax));
        let x = self.pad(x, ax, 0, m)?;
        let y = self.pad(y, ax, n, 0)?;
        self.add(x, y)
    }

    /// `where(c, k(a), k(b))` in the dtype and rank of `like`.
    fn choose(&mut self, c: T, a: f64, b: f64, like: T) -> Result<T> {
        let (a, b) = (self.k(a, like)?, self.k(b, like)?);
        self.prim(Opcode::WHERE, Vec::new(), &[c, a, b], like.dtype, &c.shape)
    }

    fn matmul(&mut self, a: T, b: T) -> Result<T> {
        let r = a.rank();
        if r < 2 || b.rank() != r || a.dtype != b.dtype || a.dim(r - 1) != b.dim(r - 2) {
            bail!(
                InvalidOp,
                "cannot multiply {} by {}",
                a.describe(),
                b.describe()
            );
        }
        let mut shape = a.shape;
        for (i, (s, &n)) in shape.iter_mut().zip(b.shape.iter()).enumerate() {
            if i == r - 1 || i < r - 2 && *s == 1 {
                *s = n;
            } else if i < r - 2 && n != 1 && n != *s {
                bail!(
                    InvalidOp,
                    "cannot multiply {} by {}",
                    a.describe(),
                    b.describe()
                );
            }
        }
        let close = self.prog.fast && a.dtype == DType::F32;
        self.step(Work::Matmul { close }, &[a, b], a.dtype, &shape)
    }

    /// `linear.v1` with x, and w if it is no float, in the computation
    /// dtype. Given `block`, a fast path may round blocks of x that long to
    /// 8 bits.
    fn linear(&mut self, x: T, w: T, bias: Option<T>, block: Option<usize>) -> Result<T> {
        let r = x.rank();
        let (n, k) = (w.dim(0), w.dim(1));
        if r < 2 || w.rank() != 2 || x.dim(r - 1) != k {
            bail!(
                InvalidOp,
                "cannot multiply {} by {}",
                x.describe(),
                w.describe()
            );
        }
        let mut y = if x.dtype == DType::F32 {
            let shape = with_axis(&x.shape, r - 1, n);
            let tolerance = match (self.prog.fast, block) {
                (false, _) => Tolerance::Exact,
                (true, None) => Tolerance::Close,
                (true, Some(block)) => Tolerance::Rounded(block),
            };
            let linear = Linear::new(&x.shape, &w.shape, tolerance)?;
            self.step(Work::Linear(linear), &[x, w], x.dtype, &shape)?
        } else {
            let w = self.permute(w, &[1, 0])?;
            let w = self.reshape(w, &after_ones(r - 2, &[k, n])?)?;
            self.matmul(x, w)?
        };
        if let Some(b) = bias {
            let b = self.reshape(b, &after_ones(r - 1, &[n])?)?;
            y = self.add(y, b)?;
        }
        Ok(y)
    }

    // The elementwise bodies of section 4, in the computation dtype.

    fn exp(&mut self, x: T) -> Result<T> {
        let x = self.scale(x, LOG2_E)?;
        self.exp2(x)
    }

    fn sigmoid(&mut self, x: T) -> Result<T> {
        let x = self.un(Opcode::NEG, x)?;
        let e = self.exp(x)?;
        let one = self.k(1.0, x)?;
        let y = self.add(one, e)?;
        self.un(Opcode::RECIP, y)
    }

    fn silu(&mut self, x: T) -> Result<T> {
        let y = self.sigmoid(x)?;
        self.mul(x, y)
    }

    fn tanh(&mut self, x: T) -> Result<T> {
        let x = self.scale(x, 2.0)?;
        let y = self.sigmoid(x)?;
        let y = self.scale(y, 2.0)?;
        self.offset(y, -1.0)
    }

    fn cos(&mut self, x: T) -> Result<T> {
        let x = self.un(Opcode::NEG, x)?;
        let x = self.offset(x, FRAC_PI_2)?;
        self.un(Opcode::SIN, x)
    }

    fn erf(&mut self, x: T) -> Result<T> {
        let zero = self.k(0.0, x)?;
        let negative = self.bin(Opcode::CMPLT, x, zero)?;
        let sign = self.choose(negative, -1.0, 1.0, x)?;
        let minus = self.un(Opcode::NEG, x)?;
        let ax = self.bin(Opcode::MAX, x, minus)?;
        let t = self.scale(ax, 0.3275911)?;
        let t = self.offset(t, 1.0)?;
        let t = self.un(Opcode::RECIP, t)?;
        let mut q = self.scale(t, 1.061405429)?;
        for a in [-1.453152027, 1.421413741, -0.284496736, 0.254829592] {
            q = self.offset(q, a)?;
            q = self.mul(q, t)?;
        }
        let e = self.mul(ax, ax)?;
        let e = self.un(Opcode::NEG, e)?;
        let e = self.exp(e)?;
        let y = self.mul(q, e)?;
        let y = self.un(Opcode::NEG, y)?;
        let y = self.offset(y, 1.0)?;
        self.mul(sign, y)
    }

    /// `0.5 x (1 + y)`, the last step of both forms of GELU.
    fn gelu(&mut self, x: T, y: T) -> Result<T> {
        let half = self.scale(x, 0.5)?;
        let y = self.offset(y, 1.0)?;
        self.mul(half, y)
    }

    fn gelu_erf(&mut self, x: T) -> Result<T> {
        let y = self.scale(x, std::f64::consts::FRAC_1_SQRT_2)?;
        let y = self.erf(y)?;
        self.gelu(x, y)
    }

    fn gelu_tanh(&mut self, x: T) -> Result<T> {
        let cube = self.mul(x, x)?;
        let cube = self.mul(x, cube)?;
        let y = self.scale(cube, 0.044715)?;
        let y = self.add(x, y)?;
        let y = self.scale(y, 0.7978845608028654)?;
        let y = self.tanh(y)?;
        self.gelu(x, y)
    }

    fn softmax(&mut self, x: T, ax: usize) -> Result<T> {
        let m = self.reduce("max", x, &[ax])?;
        let e = self.sub(x, m)?;
        let e = self.exp(e)?;
        let s = self.reduce("add", e, &[ax])?;
        self.div(e, s)
    }

    /// The mean of x over `axes`.
    fn mean(&mut self, x: T, axes: &[usize]) -> Result<T> {
        let s = self.reduce("add", x, axes)?;
        // count(x, axes) sums ones, which is exact.
        let n = self.k(count(&x, axes.iter().copied()), x)?;
        self.div(s, n)
    }

    /// `rsqrt.v1(x + epsilon)`.
    fn rsqrt(&mut self, x: T, epsilon: f64) -> Result<T> {
        let x = self.offset(x, epsilon)?;
        let x = self.un(Opcode::SQRT, x)?;
        self.un(Opcode::RECIP, x)
    }

    /// Adds the steps of a standard-library composite and returns its
    /// results.
    pub(super) fn composite(
        &mut self,
        name: &str,
        version: i64,
        attrs: &[Attr<'_>],
        inputs: &[T],
        declared: &[(DType, Dims)],
    ) -> Result<Vec<T>> {
        let a = Attrs(attrs);
        let outputs = declared.len();
        let unary = |b: &mut Self, f: fn(&mut Self, T) -> Result<T>| {
            a.only(&[])?;
            arity(inputs, outputs, 1..=1, 1)?;
            let [x] = inputs else {
                return Ok(Vec::new());
            };
            float_input(x)?;
            let y = b.cast(*x, compute(x.dtype))?;
            let y = f(b, y)?;
            Ok(vec![b.cast(y, x.dtype)?])
        };
        let one = |t: Result<T>| t.map(|t| vec![t]);
        match (name, version) {
            ("exp", 1) => unary(self, Self::exp),
            ("log", 1) => unary(self, |b, x| {
                let y = b.un(Opcode::LOG2, x)?;
                b.scale(y, std::f64::consts::LN_2)
            }),
            ("cos", 1) => unary(self, Self::cos),
            ("rsqrt", 1) => unary(self, |b, x| {
                let y = b.un(Opcode::SQRT, x)?;
                b.un(Opcode::RECIP, y)
            }),
            ("sigmoid", 1) => unary(self, Self::sigmoid),
            ("silu", 1) => unary(self, Self::silu),
            ("tanh", 1) => unary(self, Self::tanh),
            ("erf", 1) => unary(self, Self::erf),
            ("gelu_erf", 1) => unary(self, Self::gelu_erf),
            ("gelu_tanh", 1) => unary(self, Self::gelu_tanh),
            ("matmul", 1) => {
                a.only(&[])?;
                arity(inputs, outputs, 2..=2, 1)?;
                one(self.matmul_v1(inputs))
            }
            ("linear", 1) => {
                a.only(&[])?;
                arity(inputs, outputs, 2..=3, 1)?;
                one(self.linear_v1(inputs))
            }
            ("dequant_matmul" | "dequant_matmul_a8", 1) | ("dequant_matmul_a8", 2) => {
                a.only(if version == 2 { &["block"] } else { &[] })?;
                let block = match a.int("block", 32)? {
                    32 => 32,
                    256 => 256,
                    other => bail!(InvalidOp, "block must be 32 or 256, got {other}"),
                };
                let block = (name == "dequant_matmul_a8").then_some(block);
                arity(inputs, outputs, 2..=3, 1)?;
                one(self.dequant_matmul(inputs, block))
            }
            ("conv2d", 1) => {
                a.only(&["strides", "dilations", "pads", "groups"])?;
                arity(inputs, outputs, 2..=3, 1)?;
                one(self.conv2d(&a, inputs))
            }
            ("swiglu", 1) | ("geglu", 1) => {
                arity(inputs, outputs, 2..=2, 1)?;
                one(self.gated(name, &a, inputs))
            }
            ("softmax", 1) | ("log_softmax", 1) => {
                a.only(&["axis"])?;
                arity(inputs, outputs, 1..=1, 1)?;
                one(self.softmax_v1(name, &a, inputs))
            }
            ("rms_norm", 1) => {
                a.only(&["axis", "epsilon"])?;
                arity(inputs, outputs, 1..=2, 1)?;
                one(self.rms_norm(&a, inputs))
            }
            ("layer_norm", 1) => {
                a.only(&["axis", "epsilon"])?;
                arity(inputs, outputs, 2..=3, 1)?;
                one(self.layer_norm(&a, inputs))
            }
            ("mean", 1) | ("variance", 1) => {
                a.only(if name == "mean" {
                    &["axes"]
                } else {
                    &["axes", "correction"]
                })?;
                arity(inputs, outputs, 1..=1, 1)?;
                one(self.statistics(name, &a, inputs))
            }
            ("cumsum", 1) => {
                a.only(&["axis", "exclusive", "reverse"])?;
                arity(inputs, outputs, 1..=1, 1)?;
                one(self.cumsum(&a, inputs))
            }
            ("rope", 1 | 2) => {
                arity(inputs, outputs, 2..=if version == 2 { 3 } else { 2 }, 1)?;
                one(self.rope(version == 2, &a, inputs))
            }
            ("attention", 1 | 2) => {
                a.only(&["scale", "causal", "num_kv_heads", "softcap"])?;
                if inputs.len() == 5 {
                    bail!(InvalidOp, "sinks are not supported");
                }
                arity(inputs, outputs, 3..=4, 1)?;
                one(self.attention(version == 2, &a, inputs))
            }
            ("embedding", 1) => {
                a.only(&[])?;
                arity(inputs, outputs, 2..=2, 1)?;
                let to = declared.first().map_or(DType::F32, |d| d.0);
                one(self.embedding(inputs, to))
            }
            ("top_k", 1) => {
                a.only(&["k", "axis", "largest"])?;
                arity(inputs, outputs, 1..=1, 2)?;
                self.top_k(&a, inputs)
            }
            ("argsort", 1) => {
                a.only(&["axis", "descending"])?;
                arity(inputs, outputs, 1..=1, 1)?;
                one(self.argsort(&a, inputs))
            }
            _ => bail!(InvalidOp, "composite is not in the standard library"),
        }
    }

    fn matmul_v1(&mut self, inputs: &[T]) -> Result<T> {
        let [x, y] = inputs else {
            bail!(InvalidOp, "takes two inputs");
        };
        let cd = compute(x.dtype);
        if x.dtype != y.dtype {
            bail!(
                InvalidOp,
                "cannot multiply {} by {}",
                x.describe(),
                y.describe()
            );
        }
        let (a, b) = (self.cast(*x, cd)?, self.cast(*y, cd)?);
        let y = self.matmul(a, b)?;
        self.cast(y, x.dtype)
    }

    fn linear_v1(&mut self, inputs: &[T]) -> Result<T> {
        let (Some(&x), Some(&w)) = (inputs.first(), inputs.get(1)) else {
            bail!(InvalidOp, "takes x and w");
        };
        if x.dtype != w.dtype {
            bail!(InvalidOp, "x is {} and w {}", x.describe(), w.describe());
        }
        self.linear_cast(x, w, inputs.get(2), None)
    }

    /// `linear.v1` with the casts of section 1.4; w may have another dtype,
    /// which decodes to f32.
    fn linear_cast(&mut self, x: T, w: T, bias: Option<&T>, block: Option<usize>) -> Result<T> {
        let cd = compute(x.dtype);
        let bias = match bias {
            Some(b) => {
                expect("the bias", b, x.dtype, &[w.dim(0)])?;
                Some(self.cast(*b, cd)?)
            }
            None => None,
        };
        let y = self.cast(x, cd)?;
        let y = self.linear(y, w, bias, block)?;
        self.cast(y, x.dtype)
    }

    fn dequant_matmul(&mut self, inputs: &[T], block: Option<usize>) -> Result<T> {
        let (Some(&x), Some(&w)) = (inputs.first(), inputs.get(1)) else {
            bail!(InvalidOp, "takes x and w");
        };
        if compute(x.dtype) != DType::F32 {
            bail!(
                InvalidOp,
                "x must be f32, f16 or bf16, not {}",
                x.dtype.name()
            );
        }
        let half = matches!(w.dtype, DType::F16 | DType::BF16);
        if !(half || w.dtype.is_block() || is_storage(w.dtype)) {
            bail!(
                InvalidOp,
                "w must be a block, f8, f16 or bf16 dtype, not {}",
                w.dtype.name()
            );
        }
        self.linear_cast(x, w, inputs.get(2), block)
    }

    fn conv2d(&mut self, a: &Attrs<'_>, inputs: &[T]) -> Result<T> {
        let (Some(&x), Some(&w)) = (inputs.first(), inputs.get(1)) else {
            bail!(InvalidOp, "takes x and w");
        };
        if !is_float(x.dtype) || w.dtype != x.dtype || x.rank() != 4 || w.rank() != 4 {
            bail!(InvalidOp, "x is {} and w {}", x.describe(), w.describe());
        }
        let strides = a.sizes("strides", [1; 2])?;
        let dilations = a.sizes("dilations", [1; 2])?;
        let [top, bottom, left, right] = a.sizes("pads", [0; 4])?;
        let groups = match usize::try_from(a.int("groups", 1)?) {
            Ok(g @ 1..=0x10_0000) => g,
            _ => bail!(InvalidOp, "invalid number of groups"),
        };
        let (channels, filters) = (x.dim(1), w.dim(0));
        if channels % groups != 0 || filters % groups != 0 || w.dim(1) != channels / groups {
            bail!(
                InvalidOp,
                "{groups} groups for x {} and w {}",
                x.describe(),
                w.describe()
            );
        }
        if strides.contains(&0) || dilations.contains(&0) || w.dim(2) == 0 || w.dim(3) == 0 {
            bail!(InvalidOp, "a stride, dilation or kernel size is 0");
        }
        // The sizes of the output.
        let size = |n: usize, pads: usize, k: usize, d: usize, s: usize| {
            let extent = d.checked_mul(k - 1)?.checked_add(1)?;
            Some(n.checked_add(pads)?.checked_sub(extent)? / s + 1)
        };
        let ho = size(x.dim(2), top + bottom, w.dim(2), dilations[0], strides[0]);
        let wo = size(x.dim(3), left + right, w.dim(3), dilations[1], strides[1]);
        let (Some(ho), Some(wo)) = (ho, wo) else {
            bail!(InvalidOp, "the kernel is larger than the padded input");
        };
        let cd = compute(x.dtype);
        let (xc, wc) = (self.cast(x, cd)?, self.cast(w, cd)?);
        let conv = Conv {
            groups,
            strides,
            dilations,
            before: [top, left],
        };
        let shape = [x.dim(0), filters, ho, wo];
        let fast = match self.prog.fast && cd == DType::F32 {
            true => Fast::new(&conv, &x.shape, &w.shape, &shape),
            false => None,
        };
        let work = match fast {
            Some(fast) => Work::FastConv(Box::new(fast), Vec::new()),
            None => Work::Conv(conv),
        };
        let mut y = self.step(work, &[xc, wc], cd, &shape)?;
        if let Some(b) = inputs.get(2) {
            expect("the bias", b, x.dtype, &[filters])?;
            let b = self.cast(*b, cd)?;
            let b = self.reshape(b, &[1, filters, 1, 1])?;
            y = self.add(y, b)?;
        }
        self.cast(y, x.dtype)
    }

    fn gated(&mut self, name: &str, a: &Attrs<'_>, inputs: &[T]) -> Result<T> {
        let gate = if name == "swiglu" {
            a.only(&[])?;
            Self::silu
        } else {
            a.only(&["approximate"])?;
            match a.get("approximate") {
                None | Some(AttrValue::String("none")) => Self::gelu_erf,
                Some(AttrValue::String("tanh")) => Self::gelu_tanh,
                _ => bail!(InvalidOp, "approximate must be \"none\" or \"tanh\""),
            }
        };
        let [x, up] = inputs else {
            bail!(InvalidOp, "takes two inputs");
        };
        float_input(x)?;
        if x.dtype != up.dtype {
            bail!(
                InvalidOp,
                "the inputs are {} and {}",
                x.describe(),
                up.describe()
            );
        }
        let quick = match (name, a.get("approximate")) {
            ("swiglu", _) => Some(Gate::Silu),
            (_, Some(AttrValue::String("tanh"))) => Some(Gate::GeluTanh),
            _ => None,
        };
        if let (Some(quick), true) = (quick, self.prog.fast) {
            if x.dtype == DType::F32 && *x.shape == *up.shape {
                return self.step(Work::Gated(quick), &[*x, *up], x.dtype, &x.shape);
            }
        }
        let cd = compute(x.dtype);
        let y = self.cast(*x, cd)?;
        let y = gate(self, y)?;
        let up = self.cast(*up, cd)?;
        let y = self.mul(y, up)?;
        self.cast(y, x.dtype)
    }

    fn softmax_v1(&mut self, name: &str, a: &Attrs<'_>, inputs: &[T]) -> Result<T> {
        let [x0] = inputs else {
            bail!(InvalidOp, "takes one input");
        };
        float_input(x0)?;
        let ax = a.axis(-1, x0.rank())?;
        let x = self.cast(*x0, compute(x0.dtype))?;
        let y = if name == "softmax" {
            self.softmax(x, ax)?
        } else {
            let m = self.reduce("max", x, &[ax])?;
            let d = self.sub(x, m)?;
            let s = self.exp(d)?;
            let s = self.reduce("add", s, &[ax])?;
            let s = self.un(Opcode::LOG2, s)?;
            let s = self.scale(s, std::f64::consts::LN_2)?;
            self.sub(d, s)?
        };
        self.cast(y, x0.dtype)
    }

    fn rms_norm(&mut self, a: &Attrs<'_>, inputs: &[T]) -> Result<T> {
        let Some(&x0) = inputs.first() else {
            bail!(InvalidOp, "takes x");
        };
        float_input(&x0)?;
        let ax = a.axis(-1, x0.rank())?;
        let epsilon = a.float("epsilon", 1e-6)?;
        let axes: Vec<usize> = (ax..x0.rank()).collect();
        if self.prog.fast && x0.dtype == DType::F32 {
            let tail = x0.shape.get(ax..).unwrap_or(&[]);
            let n = tail.iter().product();
            if let Some(s) = inputs.get(1) {
                expect("the scale", s, x0.dtype, tail)?;
            }
            return self.step(Work::RmsNorm { n, epsilon }, inputs, x0.dtype, &x0.shape);
        }
        let cd = compute(x0.dtype);
        let x = self.cast(x0, cd)?;
        let ms = self.mul(x, x)?;
        let ms = self.mean(ms, &axes)?;
        let inv = self.rsqrt(ms, epsilon)?;
        let mut y = self.mul(x, inv)?;
        if let Some(s) = inputs.get(1) {
            let tail = x0.shape.get(ax..).unwrap_or(&[]);
            expect("the scale", s, x0.dtype, tail)?;
            let s = self.cast(*s, cd)?;
            let s = self.reshape(s, &after_ones(ax, tail)?)?;
            y = self.mul(y, s)?;
        }
        self.cast(y, x0.dtype)
    }

    fn layer_norm(&mut self, a: &Attrs<'_>, inputs: &[T]) -> Result<T> {
        let (Some(&x0), Some(&scale)) = (inputs.first(), inputs.get(1)) else {
            bail!(InvalidOp, "takes X and scale");
        };
        float_input(&x0)?;
        let ax = a.axis(-1, x0.rank())?;
        let epsilon = a.float("epsilon", 1e-5)?;
        let axes: Vec<usize> = (ax..x0.rank()).collect();
        let tail = x0.shape.get(ax..).unwrap_or(&[]);
        let whole = after_ones(ax, tail)?;
        for t in inputs.iter().skip(1) {
            expect("the scale or bias", t, x0.dtype, tail)?;
        }
        let x = self.cast(x0, compute(x0.dtype))?;
        let mu = self.mean(x, &axes)?;
        let d = self.sub(x, mu)?;
        let var = self.mul(d, d)?;
        let var = self.mean(var, &axes)?;
        let inv = self.rsqrt(var, epsilon)?;
        let y = self.mul(d, inv)?;
        // The scale and bias are applied in the input's dtype.
        let y = self.cast(y, x0.dtype)?;
        let scale = self.reshape(scale, &whole)?;
        let mut y = self.mul(y, scale)?;
        if let Some(b) = inputs.get(2) {
            let b = self.reshape(*b, &whole)?;
            y = self.add(y, b)?;
        }
        Ok(y)
    }

    fn statistics(&mut self, name: &str, a: &Attrs<'_>, inputs: &[T]) -> Result<T> {
        let [x0] = inputs else {
            bail!(InvalidOp, "takes one input");
        };
        float_input(x0)?;
        let axes = a.axes(x0.rank())?;
        let x = self.cast(*x0, compute(x0.dtype))?;
        let mu = self.mean(x, &axes)?;
        if name == "mean" {
            return self.cast(mu, x0.dtype);
        }
        let correction = a.int("correction", 0)?;
        let d = self.sub(x, mu)?;
        let d = self.mul(d, d)?;
        let s = self.reduce("add", d, &axes)?;
        let n = self.k(count(&x, axes), x)?;
        let c = self.k(correction as f64, x)?;
        let n = self.sub(n, c)?;
        let y = self.div(s, n)?;
        self.cast(y, x0.dtype)
    }

    fn cumsum(&mut self, a: &Attrs<'_>, inputs: &[T]) -> Result<T> {
        let [x0] = inputs else {
            bail!(InvalidOp, "takes one input");
        };
        if a.get("axis").is_none() {
            bail!(InvalidOp, "attribute \"axis\" is required");
        }
        let work = Work::Cumsum {
            axis: a.axis(0, x0.rank())?,
            exclusive: a.flag("exclusive", false)?,
            reverse: a.flag("reverse", false)?,
        };
        let x = self.cast(*x0, compute(x0.dtype))?;
        let y = self.step(work, &[x], x.dtype, &x.shape)?;
        self.cast(y, x0.dtype)
    }

    fn embedding(&mut self, inputs: &[T], to: DType) -> Result<T> {
        let [table, ids] = inputs else {
            bail!(InvalidOp, "takes a table and ids");
        };
        if table.rank() != 2 {
            bail!(
                InvalidOp,
                "the table must be [V, E], not {}",
                table.describe()
            );
        }
        let mut shape = ids.shape;
        shape.push(table.dim(1))?;
        if !table.dtype.is_block() && !is_storage(table.dtype) {
            let attrs = vec![PlanAttr::plain("axis", AttrValue::Int(0))];
            return self.prim(Opcode::GATHER, attrs, inputs, table.dtype, &shape);
        }
        if !matches!(ids.dtype, DType::I32 | DType::I64) {
            bail!(
                InvalidOp,
                "ids must be i32 or i64, not {}",
                ids.dtype.name()
            );
        }
        if !matches!(to, DType::F32 | DType::BF16) {
            bail!(InvalidOp, "cannot dequantize to {}", to.name());
        }
        self.step(Work::DecodeRows, inputs, to, &shape)
    }

    fn top_k(&mut self, a: &Attrs<'_>, inputs: &[T]) -> Result<Vec<T>> {
        let [x] = inputs else {
            bail!(InvalidOp, "takes one input");
        };
        let axis = a.axis(-1, x.rank())?;
        let k = match (a.get("k"), usize::try_from(a.int("k", -1)?)) {
            (Some(_), Ok(k)) if k <= x.dim(axis) => k,
            _ => bail!(InvalidOp, "k must be 0 to {}", x.dim(axis)),
        };
        let descending = a.flag("largest", true)?;
        if !sortable(x.dtype) {
            bail!(InvalidOp, "sorting {} is not defined", x.dtype.name());
        }
        let shape = with_axis(&x.shape, axis, k);
        let values = self.fresh(x.dtype, &shape)?;
        let indices = self.fresh(DType::I64, &shape)?;
        let work = Work::Sort {
            axis,
            k,
            descending,
        };
        self.push(work, inputs, &[values, indices])?;
        Ok(vec![values, indices])
    }

    fn argsort(&mut self, a: &Attrs<'_>, inputs: &[T]) -> Result<T> {
        let [x] = inputs else {
            bail!(InvalidOp, "takes one input");
        };
        let axis = a.axis(-1, x.rank())?;
        let descending = a.flag("descending", false)?;
        if !sortable(x.dtype) {
            bail!(InvalidOp, "sorting {} is not defined", x.dtype.name());
        }
        let work = Work::Sort {
            axis,
            k: x.dim(axis),
            descending,
        };
        self.step(work, inputs, DType::I64, &x.shape)
    }

    fn rope(&mut self, v2: bool, a: &Attrs<'_>, inputs: &[T]) -> Result<T> {
        let (Some(&x0), Some(&pos)) = (inputs.first(), inputs.get(1)) else {
            bail!(InvalidOp, "takes x and positions");
        };
        let &[batch, heads, t, d] = &*x0.shape else {
            bail!(
                InvalidOp,
                "x must be a float [B, H, T, D], not {}",
                x0.describe()
            );
        };
        float_input(&x0)?;
        let rows = pos.dim(0);
        if !matches!(pos.dtype, DType::I32 | DType::I64)
            || pos.rank() != 2
            || pos.dim(1) != t
            || (rows != 1 && rows != batch)
        {
            bail!(
                InvalidOp,
                "positions must be i32 or i64 [B, T] or [1, T], not {} for x {}",
                pos.describe(),
                x0.describe()
            );
        }
        let (freqs, scale) = rope_freqs(v2, a, d)?;
        let h = freqs.len();
        let r = 2 * h;
        let interleaved = a.flag("interleaved", false)?;
        let cd = compute(x0.dtype);
        let x = self.cast(x0, cd)?;
        let quick = self.prog.fast && x0.dtype == DType::F32;
        let made = (self.turns.iter()).find(|t| {
            let same = t.block == self.block && t.positions == pos.st;
            quick && inputs.len() == 2 && same && t.freqs == freqs && t.scale == scale
        });
        let [c, s] = match made {
            Some(t) => t.made,
            None => {
                let made = self.turns(pos, &freqs, scale, inputs.get(2), cd)?;
                if quick && inputs.len() == 2 {
                    self.turns.push(Turns {
                        block: self.block,
                        positions: pos.st,
                        freqs,
                        scale,
                        made,
                    });
                }
                made
            }
        };
        if quick {
            let rope = transformer::Rope {
                heads,
                steps: t,
                d,
                pairs: h,
                interleaved,
                each: rows != 1,
            };
            return self.step(Work::Rope(rope), &[x, c, s], cd, &x.shape);
        }
        let xr = if r < d { self.slice(x, 3, 0, r)? } else { x };
        let (x1, x2) = if interleaved {
            let pairs = self.reshape(xr, &[batch, heads, t, h, 2])?;
            let (x1, x2) = (self.slice(pairs, 4, 0, 1)?, self.slice(pairs, 4, 1, 2)?);
            let half = [batch, heads, t, h];
            (self.reshape(x1, &half)?, self.reshape(x2, &half)?)
        } else {
            (self.slice(xr, 3, 0, h)?, self.slice(xr, 3, h, r)?)
        };
        let (a1, a2) = (self.mul(x1, c)?, self.mul(x2, s)?);
        let y1 = self.sub(a1, a2)?;
        let (b1, b2) = (self.mul(x2, c)?, self.mul(x1, s)?);
        let y2 = self.add(b1, b2)?;
        let mut y = if interleaved {
            let one = [batch, heads, t, h, 1];
            let (y1, y2) = (self.reshape(y1, &one)?, self.reshape(y2, &one)?);
            let y = self.concat(y1, y2, 4)?;
            self.reshape(y, &[batch, heads, t, r])?
        } else {
            self.concat(y1, y2, 3)?
        };
        if r < d {
            let rest = self.slice(x, 3, r, d)?;
            y = self.concat(y, rest, 3)?;
        }
        self.cast(y, x0.dtype)
    }

    /// The cos and sin, times `scale`, of the angles of `rope`: a row of
    /// one for each frequency for each position.
    fn turns(
        &mut self,
        pos: T,
        freqs: &[f64],
        scale: f64,
        factors: Option<&T>,
        cd: DType,
    ) -> Result<[T; 2]> {
        let (rows, t, h) = (pos.dim(0), pos.dim(1), freqs.len());
        let table = [1, 1, 1, h];
        let f = match factors {
            Some(factors) => {
                float_input(factors)?;
                expect("freq_factors", factors, factors.dtype, &[h])?;
                self.step(Work::DivideFreqs(freqs.to_vec()), &[*factors], cd, &table)?
            }
            None => {
                let bytes: Vec<u8> = freqs.iter().flat_map(|f| f.to_le_bytes()).collect();
                let f = self.constant(DType::F64, &table, &bytes)?;
                self.cast(f, cd)?
            }
        };
        let p = self.cast(pos, cd)?;
        let p = self.reshape(p, &[rows, 1, t, 1])?;
        let angle = self.mul(p, f)?;
        let c = self.cos(angle)?;
        let c = self.scale(c, scale)?;
        let s = self.un(Opcode::SIN, angle)?;
        Ok([c, self.scale(s, scale)?])
    }

    fn attention(&mut self, v2: bool, a: &Attrs<'_>, inputs: &[T]) -> Result<T> {
        let (Some(&q0), Some(&k0), Some(&v0)) = (inputs.first(), inputs.get(1), inputs.get(2))
        else {
            bail!(InvalidOp, "takes q, k and v");
        };
        let same = if v2 {
            is_float(k0.dtype) && is_float(v0.dtype)
        } else {
            k0.dtype == q0.dtype && v0.dtype == q0.dtype
        };
        let bad = || {
            format!(
                "q is {}, k {} and v {}",
                q0.describe(),
                k0.describe(),
                v0.describe()
            )
        };
        let (&[batch, hq, tq, d], &[bk, hkv, tk, dk], &[bv, hv, tv, dv]) =
            (&*q0.shape, &*k0.shape, &*v0.shape)
        else {
            bail!(InvalidOp, "{}", bad());
        };
        let heads = usize::try_from(a.int("num_kv_heads", hq as i64)?).unwrap_or(0);
        if !is_float(q0.dtype)
            || !same
            || heads == 0
            || hq % heads != 0
            || (hkv, hv) != (heads, heads)
            || (bk, bv) != (batch, batch)
            || dk != d
            || tv != tk
        {
            bail!(InvalidOp, "{} with {heads} key heads", bad());
        }
        let scale = a.float("scale", 1.0 / (d as f64).sqrt())?;
        let softcap = a.float("softcap", 0.0)?;
        let causal = a.flag("causal", false)?;
        if let Some(m) = inputs.get(3) {
            let fits = |(&n, want): (&usize, usize)| n == 1 || n == want;
            let want = [batch, hq, tq, tk];
            if m.rank() != 4
                || !(m.dtype == DType::BOOL || is_float(m.dtype))
                || !m.shape.iter().zip(want).all(fits)
            {
                bail!(
                    InvalidOp,
                    "the mask is {}, which does not broadcast to {want:?}",
                    m.describe()
                );
            }
        }
        let cd = compute(q0.dtype);
        if self.prog.fast && q0.dtype == DType::F32 {
            let attention = Attention {
                scale: scale as f32,
                causal,
                softcap: softcap as f32,
                heads: hq,
                kv_heads: heads,
                queries: tq,
                keys: tk,
                d,
                dv,
            };
            let mut all = vec![q0];
            for t in [k0, v0] {
                let is = attention::is_cell(t.dtype);
                all.push(if is { t } else { self.cast(t, cd)? });
            }
            if let Some(&m) = inputs.get(3) {
                let is = matches!(m.dtype, DType::BOOL | DType::F32);
                all.push(if is { m } else { self.cast(m, cd)? });
            }
            return self.step(Work::Attention(attention), &all, cd, &[batch, hq, tq, dv]);
        }
        let (q, k, v) = (self.cast(q0, cd)?, self.cast(k0, cd)?, self.cast(v0, cd)?);
        // Each key and value head serves a group of query heads.
        let kt = self.permute(k, &[0, 1, 3, 2])?;
        let kt = self.repeat_heads(kt, hq / heads)?;
        let v = self.repeat_heads(v, hq / heads)?;
        let s = self.matmul(q, kt)?;
        let mut s = self.scale(s, scale)?;
        if softcap > 0.0 {
            let cap = self.k(softcap, s)?;
            let y = self.div(s, cap)?;
            let y = self.tanh(y)?;
            s = self.mul(y, cap)?;
        }
        if let Some(m) = inputs.get(3) {
            let m = if m.dtype == DType::BOOL {
                self.choose(*m, 0.0, f64::NEG_INFINITY, s)?
            } else {
                self.cast(*m, cd)?
            };
            s = self.add(s, m)?;
        }
        if causal {
            let m = self.step(Work::Causal, &[], DType::BOOL, &[1, 1, tq, tk])?;
            let m = self.choose(m, 0.0, f64::NEG_INFINITY, s)?;
            s = self.add(s, m)?;
        }
        let p = self.softmax(s, 3)?;
        let y = self.matmul(p, v)?;
        debug_assert_eq!(*y.shape, [batch, hq, tq, dv]);
        self.cast(y, q0.dtype)
    }

    /// Repeats each head of a [B, H, M, N] tensor `times` times in a row.
    fn repeat_heads(&mut self, x: T, times: usize) -> Result<T> {
        if times == 1 {
            return Ok(x);
        }
        let (b, h, m, n) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3));
        let one = self.reshape(x, &[b, h, 1, m, n])?;
        let many = [b, h, times, m, n];
        let y = self.prim(Opcode::EXPAND, Vec::new(), &[one], x.dtype, &many)?;
        self.reshape(y, &[b, h * times, m, n])
    }
}

/// The inverse frequencies of `rope.v1` or v2, before any freq_factors, and
/// the scale of its cos and sin.
fn rope_freqs(v2: bool, a: &Attrs<'_>, d: usize) -> Result<(Vec<f64>, f64)> {
    let mut known = vec![
        "theta",
        "rotary_dims",
        "interleaved",
        "yarn_factor",
        "yarn_original_context",
        "yarn_beta_fast",
        "yarn_beta_slow",
        "yarn_attn_factor",
    ];
    if v2 {
        known.extend(["freq_scale", "attn_factor"]);
    }
    a.only(&known)?;
    let theta = a.float("theta", 10000.0)?;
    let rotary = match usize::try_from(a.int("rotary_dims", d as i64)?) {
        // More than this could not be real, and would take long to compute.
        Ok(r) if r > 0 && r % 2 == 0 && r <= d && r <= 1 << 20 => r,
        _ => bail!(InvalidOp, "invalid rotary_dims for D = {d}"),
    };
    let factor = a.float("yarn_factor", 1.0)?;
    let context = a.int("yarn_original_context", 0)?;
    let fast = a.float("yarn_beta_fast", 32.0)?;
    let slow = a.float("yarn_beta_slow", 1.0)?;
    let attn = a.float("yarn_attn_factor", 0.1 * math::log(factor) + 1.0)?;
    if factor != 1.0 && context <= 0 {
        bail!(
            InvalidOp,
            "yarn_original_context is required with yarn_factor"
        );
    }
    let r = rotary as f64;
    let freq = |i: usize| math::pow(theta, -2.0 * i as f64 / r);
    let half = 0..rotary / 2;
    let (mut freqs, mut scale): (Vec<f64>, f64) = if factor == 1.0 {
        (half.map(freq).collect(), 1.0)
    } else {
        let corr =
            |n: f64| r * math::log(context as f64 / (n * 2.0 * PI)) / (2.0 * math::log(theta));
        let lo = corr(fast).floor().max(0.0);
        let mut hi = corr(slow).ceil().min(r - 1.0);
        if lo == hi {
            hi += 0.001;
        }
        let yarn = |i: usize| {
            let f = freq(i);
            let ramp = ((i as f64 - lo) / (hi - lo)).clamp(0.0, 1.0);
            f / factor * ramp + f * (1.0 - ramp)
        };
        (half.map(yarn).collect(), attn)
    };
    if v2 {
        let by = a.float("freq_scale", 1.0)?;
        let attn = a.float("attn_factor", 1.0)?;
        if !(by > 0.0 && by.is_finite() && attn.is_finite()) {
            bail!(InvalidOp, "freq_scale is {by} and attn_factor {attn}");
        }
        if by != 1.0 && factor != 1.0 {
            bail!(InvalidOp, "freq_scale and yarn_factor are both set");
        }
        scale *= attn;
        freqs.iter_mut().for_each(|f| *f *= by);
    }
    Ok((freqs, scale))
}
