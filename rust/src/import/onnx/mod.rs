mod model;
mod pool;

use super::build::{float, int, ints, string, Builder};
use super::{Format, Source, SourceTensor};
use crate::error::{bail, Result};
use crate::graph::{AttrBuf, SymDimBuf};
use crate::metadata::{Metadata, Value};
use crate::{DType, Opcode, ValueKind, MAX_RANK};
use model::{f32_bytes, Attr, Model, Node, Size, Tensor, FLOAT};
use std::borrow::Cow;
use std::collections::HashMap;

/// The largest size arithmetic is done on, far from overflowing an i64.
const MAX_SIZE: i64 = 1 << 40;

/// Converts an ONNX model, with its graph.
///
/// It takes the operators of a convolutional network in float32, of opsets
/// 7 to 22: Conv, BatchNormalization, Relu, Clip, Sigmoid, Tanh, MaxPool,
/// AveragePool, GlobalAveragePool, GlobalMaxPool, Add, Sub, Mul, Div, Gemm,
/// MatMul, Flatten, Reshape, Transpose, Concat, Softmax, Identity, Dropout
/// (without training) and Constant. The initializers become weights, byte
/// for byte. A size that an input declares by name stays symbolic, so a
/// model with a free batch size keeps it.
pub fn parse_onnx(b: &[u8]) -> Result<Source<'_>> {
    parse(b).map_err(|e| e.context(format_args!("onnx")))
}

fn parse(b: &[u8]) -> Result<Source<'_>> {
    let m = Model::parse(b)?;
    if !(7..=22).contains(&m.opset) {
        bail!(BadSource, "opset {} is not supported, 7 to 22 are", m.opset);
    }
    let mut metadata = Metadata::new();
    metadata
        .insert("onnx.ir_version", Value::Int(m.ir_version))
        .insert("onnx.opset", Value::Int(m.opset));
    for (key, v) in [
        ("onnx.producer_name", m.producer),
        ("general.name", m.graph.name),
    ] {
        if !v.is_empty() {
            metadata.insert(key, Value::String(v.into()));
        }
    }
    let mut tensors = Vec::new();
    let mut c = Converter {
        b: Builder::new(&mut tensors),
        opset: m.opset,
        values: HashMap::new(),
        constants: HashMap::new(),
        symbols: HashMap::new(),
        // What the converter may compute, so that a small file cannot ask
        // for much.
        bytes: b.len().saturating_mul(4).max(1 << 26),
        windows: 1 << 18,
    };
    c.convert(m)?;
    let graph = c.b.finish()?;
    Ok(Source {
        format: Format::Onnx,
        tensors,
        metadata,
        graph: Some(graph),
    })
}

struct Converter<'s, 'a> {
    b: Builder<'s, 'a>,
    opset: i64,
    /// The value of each name computed so far.
    values: HashMap<&'a str, u32>,
    /// The initializers, which become weights, and what Constant nodes
    /// give, once something uses them.
    constants: HashMap<&'a str, (Tensor<'a>, ValueKind)>,
    symbols: HashMap<String, i64>,
    /// Bytes of tensors the converter may still compute.
    bytes: usize,
    /// Kernel positions that pooling may still unroll.
    windows: i64,
}

/// The sizes of a shape, which must be known.
fn known<'s>(shape: &'s [i64], what: &str) -> Result<&'s [i64]> {
    if shape.iter().any(|d| !(0..=MAX_SIZE).contains(d)) {
        bail!(BadSource, "{what} of {shape:?} needs known sizes");
    }
    Ok(shape)
}

fn axis(ax: i64, rank: usize) -> Result<usize> {
    let at = if ax < 0 { ax + rank as i64 } else { ax };
    match usize::try_from(at) {
        Ok(at) if at < rank => Ok(at),
        _ => bail!(BadSource, "axis {ax} of rank {rank}"),
    }
}

fn set(shape: &mut [i64], at: usize, to: i64) {
    if let Some(d) = shape.get_mut(at) {
        *d = to;
    }
}

/// Puts ones ahead of the shorter shape, as ONNX broadcasts.
fn align(a: &mut Vec<i64>, b: &mut Vec<i64>) {
    let rank = a.len().max(b.len());
    for s in [a, b] {
        let ones = rank - s.len();
        s.splice(..0, std::iter::repeat(1).take(ones));
    }
}

/// The number of elements, which may be one symbolic size alone.
fn product(shape: &[i64]) -> Result<i64> {
    let mut n = 1i64;
    let mut symbol = None;
    for &d in shape {
        let next = match d {
            0.. => n.checked_mul(d),
            _ if symbol.is_none() => {
                symbol = Some(d);
                Some(n)
            }
            _ => None,
        };
        match next {
            Some(next) => n = next,
            None => bail!(BadSource, "the sizes of {shape:?} do not multiply"),
        }
    }
    match symbol {
        None => Ok(n),
        Some(d) if n == 1 => Ok(d),
        _ => bail!(BadSource, "the sizes of {shape:?} do not multiply"),
    }
}

impl<'a> Node<'a> {
    fn attr<T>(&self, key: &str, default: T, get: impl Fn(&Attr<'a>) -> T) -> T {
        self.attrs.get(key).map_or(default, get)
    }

    fn int(&self, key: &str, default: i64) -> i64 {
        self.attr(key, default, |a| a.int)
    }

    fn float(&self, key: &str, default: f64) -> f64 {
        self.attr(key, default, |a| a.float.into())
    }

    /// The integers of an attribute, if it is there and not empty.
    fn ints(&self, key: &str) -> Option<&[i64]> {
        let v = &*self.attrs.get(key)?.ints;
        (!v.is_empty()).then_some(v)
    }

    /// The name of an input that is there.
    fn input(&self, i: usize) -> Option<&'a str> {
        self.inputs.get(i).copied().filter(|n| !n.is_empty())
    }

    fn output(&self) -> &'a str {
        self.outputs.first().copied().unwrap_or("")
    }

    /// What tensors computed for the node are named after.
    fn base(&self) -> &'a str {
        if self.name.is_empty() {
            self.output()
        } else {
            self.name
        }
    }

    /// Refuses attributes that are not in a list.
    fn only(&self, all: &[&str]) -> Result<()> {
        match self.attrs.keys().find(|k| !all.contains(k)) {
            Some(k) => bail!(BadSource, "attribute {k:?} is not supported"),
            None => Ok(()),
        }
    }
}

impl<'a> Converter<'_, 'a> {
    fn convert(&mut self, m: Model<'a>) -> Result<()> {
        for t in m.graph.initializers {
            let name = t.name;
            if name.is_empty() {
                bail!(BadSource, "an initializer has no name");
            }
            let t = (t, ValueKind::Weight);
            if self.constants.insert(name, t).is_some() {
                bail!(BadSource, "initializer {name:?} is there twice");
            }
        }
        for v in m.graph.inputs {
            // Until IR version 3 the initializers are inputs too.
            if self.constants.contains_key(v.name) {
                continue;
            }
            let shape = match v.shape {
                Some(s) if v.dtype == FLOAT && s.len() <= MAX_RANK => s,
                _ => bail!(
                    BadSource,
                    "input {:?} is not of float, or has no shape",
                    v.name
                ),
            };
            let shape: Vec<i64> = shape
                .iter()
                .enumerate()
                .map(|(i, d)| match d {
                    Size::Known(d) => *d,
                    Size::Named("") => self.symbol(format!("{}.d{i}", v.name)),
                    Size::Named(name) => self.symbol((*name).into()),
                })
                .collect();
            let id = self.b.input((v.name, DType::F32, &shape));
            if self.values.insert(v.name, id).is_some() {
                bail!(BadSource, "input {:?} is there twice", v.name);
            }
        }
        for n in m.graph.nodes {
            let (name, op) = (n.name, n.op);
            self.node(n)
                .map_err(|e| e.context(format_args!("node {name:?} ({op})")))?;
        }
        if m.graph.outputs.is_empty() {
            bail!(BadSource, "the graph has no outputs");
        }
        for name in m.graph.outputs {
            match self.values.get(name) {
                Some(&id) if self.b.is_intermediate(id) => self.b.output(id),
                _ => bail!(BadSource, "output {name:?} is not computed by a node"),
            }
        }
        Ok(())
    }

    /// The size that names a symbolic dimension.
    fn symbol(&mut self, name: String) -> i64 {
        if let Some(d) = self.symbols.get(&name) {
            return *d;
        }
        let bound = -1;
        self.b.sym_dims.push(SymDimBuf {
            name: name.clone(),
            bound,
        });
        let d = -(self.b.sym_dims.len() as i64);
        self.symbols.insert(name, d);
        d
    }

    fn op(
        &mut self,
        opcode: Opcode,
        inputs: &[u32],
        name: &str,
        shape: &[i64],
        attrs: impl IntoIterator<Item = AttrBuf>,
    ) -> u32 {
        self.b.op(opcode, inputs, (name, DType::F32, shape), attrs)
    }

    fn call(
        &mut self,
        composite: &str,
        inputs: &[u32],
        name: &str,
        shape: &[i64],
        attrs: impl IntoIterator<Item = AttrBuf>,
    ) -> u32 {
        let out = (name, DType::F32, shape);
        self.b.call((composite, 1), inputs, out, attrs)
    }

    /// A value of one element, of a rank.
    fn scalar(&mut self, v: f64, rank: usize) -> u32 {
        self.b.constant("", rank, DType::F32, float("value", v))
    }

    /// Stores a tensor of the model.
    fn store(
        &mut self,
        name: &str,
        kind: ValueKind,
        dims: &[i64],
        data: Cow<'a, [u8]>,
    ) -> Result<u32> {
        if name.is_empty() || name.len() > crate::MAX_NAME_LENGTH {
            bail!(BadSource, "a tensor is named {name:?}");
        }
        let shape = known(dims, "a tensor")?.iter().map(|d| *d as u64);
        let t = SourceTensor {
            name: name.into(),
            dtype: DType::F32,
            shape: shape.collect(),
            data,
        };
        self.b.add(t, kind)
    }

    /// Stores a tensor the converter computes, under a name nothing uses.
    fn computed(&mut self, name: &str, kind: ValueKind, dims: &[i64], v: &[f64]) -> Result<u32> {
        let taken = |n: &str| self.b.find(n).is_some() || self.constants.contains_key(n);
        let mut free = name.to_owned();
        for i in 2.. {
            if !taken(&free) {
                break;
            }
            free = format!("{name}.{i}");
        }
        self.bytes = match self.bytes.checked_sub(4 * v.len()) {
            Some(left) => left,
            None => bail!(BadSource, "the model needs too large computed tensors"),
        };
        self.store(&free, kind, dims, Cow::Owned(f32_bytes(v)))
    }

    /// The value of input `i`. A constant is stored when it is first used.
    fn input(&mut self, n: &Node<'a>, i: usize) -> Result<u32> {
        let Some(name) = n.input(i) else {
            bail!(BadSource, "input {i} is missing");
        };
        if let Some(id) = self.values.get(name) {
            return Ok(*id);
        }
        let Some((t, kind)) = self.constants.get(name) else {
            bail!(BadSource, "input {name:?} is not defined");
        };
        let (kind, dims, data) = (*kind, t.dims.clone(), t.f32_bytes()?);
        let id = self.store(name, kind, &dims, data)?;
        self.values.insert(name, id);
        Ok(id)
    }

    /// The constant that input `i` must be, if it is there.
    fn constant(&self, n: &Node<'a>, i: usize) -> Result<Option<&Tensor<'a>>> {
        let Some(name) = n.input(i) else {
            return Ok(None);
        };
        match self.constants.get(name) {
            Some((t, _)) => Ok(Some(t)),
            None => bail!(BadSource, "input {name:?} is not a constant"),
        }
    }

    fn reshape(&mut self, x: u32, name: &str, shape: &[i64]) -> u32 {
        let to: Vec<i64> = shape.iter().map(|d| (*d).max(-1)).collect();
        self.op(Opcode::RESHAPE, &[x], name, shape, [ints("shape", &to)])
    }

    /// Reshapes to a shape of more ones, unless it is the same.
    fn raise(&mut self, x: u32, shape: &[i64]) -> u32 {
        if shape.len() == self.b.shape(x).len() {
            return x;
        }
        self.reshape(x, "", shape)
    }

    fn binary(&mut self, opcode: Opcode, a: u32, b: u32, name: &str) -> Result<u32> {
        let (mut sa, mut sb) = (self.b.shape(a), self.b.shape(b));
        align(&mut sa, &mut sb);
        let (a, b) = (self.raise(a, &sa), self.raise(b, &sb));
        let mut out = Vec::with_capacity(sa.len());
        for pair in sa.iter().zip(&sb) {
            out.push(match pair {
                (x, y) if x == y => *x,
                (1, d) | (d, 1) => *d,
                (0, _) | (_, 0) => 0,
                _ => bail!(BadSource, "{sa:?} and {sb:?} do not broadcast"),
            });
        }
        Ok(self.op(opcode, &[a, b], name, &out, []))
    }

    fn unary(&mut self, opcode: Opcode, x: u32, name: &str) -> u32 {
        let shape = self.b.shape(x);
        self.op(opcode, &[x], name, &shape, [])
    }

    fn node(&mut self, mut n: Node<'a>) -> Result<()> {
        if !matches!(n.domain, "" | "ai.onnx") {
            bail!(BadSource, "operator domain {:?} is not supported", n.domain);
        }
        let out = n.output();
        if n.op == "Constant" {
            n.only(&["value"])?;
            let t = n.attrs.remove("value").and_then(|a| a.tensor);
            let Some(mut t) = t.filter(|_| n.outputs.len() == 1) else {
                bail!(BadSource, "only one tensor can be a Constant");
            };
            t.name = out;
            let t = (t, ValueKind::Const);
            if self.constants.insert(out, t).is_some() {
                bail!(BadSource, "{out:?} is defined twice");
            }
            return Ok(());
        }
        let n = &n;
        let id = match n.op {
            "Identity" | "Dropout" => {
                n.only(&["ratio", "seed"])?;
                if n.op == "Dropout" {
                    let training = self.constant(n, 2)?;
                    if training.is_some_and(|t| t.bool() != Some(false)) {
                        bail!(BadSource, "Dropout in training is not supported");
                    }
                }
                let x = self.input(n, 0)?;
                let shape = self.b.shape(x);
                self.reshape(x, out, &shape)
            }
            "Relu" => {
                n.only(&[])?;
                let x = self.input(n, 0)?;
                let zero = self.scalar(0.0, self.b.shape(x).len());
                self.binary(Opcode::MAX, x, zero, out)?
            }
            "Clip" => self.clip(n, out)?,
            "Sigmoid" | "Tanh" => {
                n.only(&[])?;
                let x = self.input(n, 0)?;
                let shape = self.b.shape(x);
                self.call(&n.op.to_ascii_lowercase(), &[x], out, &shape, [])
            }
            "Add" | "Sub" | "Mul" | "Div" => {
                n.only(&[])?;
                let a = self.input(n, 0)?;
                let mut b = self.input(n, 1)?;
                let mut opcode = Opcode::ADD;
                match n.op {
                    "Sub" => b = self.unary(Opcode::NEG, b, ""),
                    "Mul" => opcode = Opcode::MUL,
                    "Div" => {
                        opcode = Opcode::MUL;
                        b = self.unary(Opcode::RECIP, b, "");
                    }
                    _ => (),
                }
                self.binary(opcode, a, b, out)?
            }
            "Conv" => self.conv(n, out)?,
            "BatchNormalization" => self.batch_norm(n, out)?,
            "MaxPool" | "AveragePool" => self.pool(n, out)?,
            "GlobalAveragePool" | "GlobalMaxPool" => self.global_pool(n, out)?,
            "Gemm" => self.gemm(n, out)?,
            "MatMul" => self.matmul(n, out)?,
            "Flatten" => {
                n.only(&["axis"])?;
                let x = self.input(n, 0)?;
                let s = self.b.shape(x);
                let ax = n.int("axis", 1);
                let at = if ax < 0 { ax + s.len() as i64 } else { ax };
                let split = usize::try_from(at).ok();
                let Some((a, b)) = split.and_then(|at| s.split_at_checked(at)) else {
                    bail!(BadSource, "axis {ax} of rank {}", s.len());
                };
                self.reshape(x, out, &[product(a)?, product(b)?])
            }
            "Reshape" => self.reshape_node(n, out)?,
            "Transpose" => self.transpose(n, out)?,
            "Concat" => self.concat(n, out)?,
            "Softmax" => {
                n.only(&["axis"])?;
                let x = self.input(n, 0)?;
                let shape = self.b.shape(x);
                let default = if self.opset < 13 { 1 } else { -1 };
                let ax = axis(n.int("axis", default), shape.len())?;
                // It used to flatten the axes from this one on, which is
                // the same for the last axis alone.
                if self.opset < 13 && ax + 1 != shape.len() {
                    bail!(
                        BadSource,
                        "before opset 13, Softmax is supported over the last axis only"
                    );
                }
                self.call("softmax", &[x], out, &shape, [int("axis", ax as i64)])
            }
            _ => bail!(BadSource, "the operator is not supported"),
        };
        if out.is_empty() {
            bail!(BadSource, "the node has no output");
        }
        if let Some(o) = n.outputs.iter().skip(1).find(|o| !o.is_empty()) {
            bail!(BadSource, "the optional output {o:?} is not supported");
        }
        if self.values.insert(out, id).is_some() {
            bail!(BadSource, "{out:?} is defined twice");
        }
        Ok(())
    }

    fn clip(&mut self, n: &Node<'a>, out: &str) -> Result<u32> {
        n.only(&["min", "max"])?;
        let x = self.input(n, 0)?;
        let mut bounds = [f64::NEG_INFINITY, f64::INFINITY];
        for ((v, key), i) in bounds.iter_mut().zip(["min", "max"]).zip(1..) {
            if self.opset < 11 {
                *v = n.float(key, *v);
            } else if let Some(t) = self.constant(n, i)? {
                *v = match *t.floats()? {
                    [v] => v,
                    _ => bail!(BadSource, "{key} is not one float"),
                };
            }
        }
        let [low, high] = bounds;
        let (has_low, has_high) = (low != f64::NEG_INFINITY, high != f64::INFINITY);
        let shape = self.b.shape(x);
        let mut y = x;
        if has_low {
            let name = if has_high {
                format!("{out}.lo")
            } else {
                out.into()
            };
            let low = self.scalar(low, shape.len());
            y = self.binary(Opcode::MAX, y, low, &name)?;
        }
        if has_high {
            // The smaller of two is -max(-a, -b).
            let high = self.scalar(high, shape.len());
            let (a, b) = (
                self.unary(Opcode::NEG, y, ""),
                self.unary(Opcode::NEG, high, ""),
            );
            let m = self.binary(Opcode::MAX, a, b, "")?;
            y = self.unary(Opcode::NEG, m, out);
        }
        if y == x {
            y = self.reshape(x, out, &shape);
        }
        Ok(y)
    }

    /// y = x·a + b with a = scale/√(var+ε) and b = bias - mean·a, computed
    /// in f64 and rounded once.
    fn batch_norm(&mut self, n: &Node<'a>, out: &str) -> Result<u32> {
        n.only(&["epsilon", "momentum", "spatial", "training_mode"])?;
        if n.int("training_mode", 0) != 0 || n.int("spatial", 1) != 1 {
            bail!(BadSource, "BatchNormalization in training is not supported");
        }
        let x = self.input(n, 0)?;
        let shape = self.b.shape(x);
        let channels = match *shape {
            [_, c, ..] if c >= 0 => c,
            _ => bail!(BadSource, "input {shape:?} has no known channels"),
        };
        let mut stats: [Vec<f64>; 4] = Default::default();
        for (v, i) in stats.iter_mut().zip(1..) {
            *v = match self.constant(n, i)? {
                Some(t) => t.floats()?,
                None => bail!(BadSource, "input {i} is missing"),
            };
            if v.len() as i64 != channels {
                bail!(
                    BadSource,
                    "input {i} has {} values for {channels} channels",
                    v.len()
                );
            }
        }
        let [scale, bias, mean, var] = stats;
        let eps = n.float("epsilon", 1e-5);
        let a: Vec<f64> = scale
            .iter()
            .zip(&var)
            .map(|(s, v)| s / (v + eps).sqrt())
            .collect();
        let b: Vec<f64> = (bias.iter().zip(&mean).zip(&a))
            .map(|((b, m), a)| b - m * a)
            .collect();
        let mut dims = vec![1; shape.len()];
        set(&mut dims, 1, channels);
        let base = n.base();
        let a = self.computed(&format!("{base}.bn_scale"), ValueKind::Const, &dims, &a)?;
        let b = self.computed(&format!("{base}.bn_shift"), ValueKind::Const, &dims, &b)?;
        let y = self.binary(Opcode::MUL, x, a, &format!("{out}.scaled"))?;
        self.binary(Opcode::ADD, y, b, out)
    }

    /// The matrix `x` with its two axes swapped.
    fn swap(&mut self, x: u32) -> Result<u32> {
        match *self.b.shape(x) {
            [a, b] => Ok(self.op(Opcode::PERMUTE, &[x], "", &[b, a], [ints("perm", &[1, 0])])),
            ref s => bail!(BadSource, "{s:?} is no matrix"),
        }
    }

    fn gemm(&mut self, n: &Node<'a>, out: &str) -> Result<u32> {
        n.only(&["alpha", "beta", "transA", "transB"])?;
        let mut a = self.input(n, 0)?;
        if n.int("transA", 0) != 0 {
            a = self.swap(a)?;
        }
        // linear.v1 takes the transpose of the weight.
        let matrix = n.input(1).and_then(|name| {
            let (t, _) = self.constants.get(name)?;
            match *t.dims {
                [rows, cols] if t.dtype == FLOAT => Some((name, t, rows, cols)),
                _ => None,
            }
        });
        let w = match matrix {
            _ if n.int("transB", 0) != 0 => self.input(n, 1)?,
            Some((name, t, rows, cols)) => {
                let v = t.floats()?;
                let column = |j| v.iter().skip(j).step_by(cols.max(1) as usize).copied();
                let turned: Vec<f64> = (0..cols as usize).take(v.len()).flat_map(column).collect();
                let name = format!("{name}.T");
                self.computed(&name, ValueKind::Weight, &[cols, rows], &turned)?
            }
            None => {
                let w = self.input(n, 1)?;
                self.swap(w)?
            }
        };
        let (sa, sw) = (self.b.shape(a), self.b.shape(w));
        let (rows, cols) = match (&*sa, &*sw) {
            ([rows, k], [cols, l]) if k == l => (*rows, *cols),
            _ => bail!(BadSource, "{sa:?} and {sw:?}, turned, do not multiply"),
        };
        let shape = [rows, cols];
        let (alpha, beta) = (n.float("alpha", 1.0), n.float("beta", 1.0));
        let mut inputs = vec![a, w];
        let mut extra = None;
        if n.input(2).is_some() {
            let c = self.input(n, 2)?;
            if *self.b.shape(c) == [cols] && alpha == 1.0 && beta == 1.0 {
                inputs.push(c);
            } else {
                extra = Some(c);
            }
        }
        let scaled = alpha != 1.0;
        let name = |last: bool, suffix: &str| match last {
            true => out.to_owned(),
            false => format!("{out}.{suffix}"),
        };
        let last = !scaled && extra.is_none();
        let mut y = self.call("linear", &inputs, &name(last, "ab"), &shape, []);
        if scaled {
            let alpha = self.scalar(alpha, 2);
            let name = name(extra.is_none(), "alpha");
            y = self.op(Opcode::MUL, &[y, alpha], &name, &shape, []);
        }
        if let Some(mut c) = extra {
            if beta != 1.0 {
                let beta = self.scalar(beta, self.b.shape(c).len());
                c = self.binary(Opcode::MUL, c, beta, "")?;
            }
            y = self.binary(Opcode::ADD, y, c, out)?;
        }
        Ok(y)
    }

    fn matmul(&mut self, n: &Node<'a>, out: &str) -> Result<u32> {
        n.only(&[])?;
        let (a, b) = (self.input(n, 0)?, self.input(n, 1)?);
        let (mut sa, mut sb) = (self.b.shape(a), self.b.shape(b));
        if sa.len() < 2 || sb.len() < 2 {
            bail!(BadSource, "{sa:?} times {sb:?} is not supported");
        }
        align(&mut sa, &mut sb);
        let (a, b) = (self.raise(a, &sa), self.raise(b, &sb));
        let ([batch_a @ .., rows, k], [batch_b @ .., l, cols]) = (&*sa, &*sb) else {
            bail!(BadSource, "{sa:?} times {sb:?} is not supported");
        };
        let mut out_shape = Vec::with_capacity(sa.len());
        for pair in batch_a.iter().zip(batch_b) {
            out_shape.push(match pair {
                (x, y) if x == y => *x,
                (1, d) | (d, 1) => *d,
                _ => bail!(BadSource, "{sa:?} and {sb:?} do not broadcast"),
            });
        }
        if k != l {
            bail!(BadSource, "{sa:?} and {sb:?} do not multiply");
        }
        out_shape.extend([*rows, *cols]);
        Ok(self.call("matmul", &[a, b], out, &out_shape, []))
    }

    fn transpose(&mut self, n: &Node<'a>, out: &str) -> Result<u32> {
        n.only(&["perm"])?;
        let x = self.input(n, 0)?;
        let s = self.b.shape(x);
        let perm = match n.ints("perm") {
            Some(p) => p.to_vec(),
            None => (0..s.len() as i64).rev().collect(),
        };
        let mut sorted = perm.clone();
        sorted.sort_unstable();
        if !sorted.into_iter().eq(0..s.len() as i64) {
            bail!(BadSource, "perm {perm:?} for rank {}", s.len());
        }
        let shape: Vec<i64> = perm
            .iter()
            .filter_map(|p| s.get(*p as usize).copied())
            .collect();
        Ok(self.op(Opcode::PERMUTE, &[x], out, &shape, [ints("perm", &perm)]))
    }

    fn reshape_node(&mut self, n: &Node<'a>, out: &str) -> Result<u32> {
        n.only(&["allowzero"])?;
        if n.int("allowzero", 0) != 0 {
            bail!(BadSource, "allowzero is not supported");
        }
        let x = self.input(n, 0)?;
        let Some(spec) = self.constant(n, 1)? else {
            bail!(BadSource, "the shape is missing");
        };
        let spec = spec.ints()?.into_owned();
        if spec.len() > MAX_RANK {
            bail!(BadSource, "a shape of rank {}", spec.len());
        }
        let s = self.b.shape(x);
        let fail = || bail!(BadSource, "{s:?} does not take the shape {spec:?}");
        // The sizes of the input that those of the output do not account
        // for: what is left of the known ones and of the symbolic ones.
        let mut symbols: Vec<i64> = s.iter().copied().filter(|d| *d < 0).collect();
        let size = |n: i64, d: &i64| n.checked_mul(*d);
        let Some(from) = s.iter().filter(|d| **d >= 0).try_fold(1, size) else {
            return fail();
        };
        let mut to = 1i64;
        let mut shape = Vec::with_capacity(spec.len());
        let mut inferred = None;
        for (i, &d) in spec.iter().enumerate() {
            let d = match d {
                0 => match s.get(i) {
                    Some(d) => *d,
                    None => return fail(),
                },
                -1 if inferred.is_none() => {
                    inferred = Some(i);
                    shape.push(0);
                    continue;
                }
                1.. => d,
                _ => return fail(),
            };
            shape.push(d);
            if d < 0 {
                match symbols.iter().position(|s| *s == d) {
                    Some(at) => drop(symbols.remove(at)),
                    None => return fail(),
                }
            } else {
                match to.checked_mul(d) {
                    Some(n) => to = n,
                    None => return fail(),
                }
            }
        }
        match (inferred, &*symbols) {
            (None, []) if from == to => (),
            (Some(i), []) if to != 0 && from % to == 0 => set(&mut shape, i, from / to),
            (Some(i), [d]) if from == to => set(&mut shape, i, *d),
            _ => return fail(),
        }
        Ok(self.reshape(x, out, &shape))
    }

    /// Pads each input with zeros to the whole length, and adds them.
    fn concat(&mut self, n: &Node<'a>, out: &str) -> Result<u32> {
        n.only(&["axis"])?;
        let mut all = Vec::with_capacity(n.inputs.len());
        for i in 0..n.inputs.len() {
            all.push(self.input(n, i)?);
        }
        let Some(first) = all.first() else {
            bail!(BadSource, "there are no inputs");
        };
        let mut shape = self.b.shape(*first);
        let ax = axis(n.int("axis", 0), shape.len())?;
        let mut sizes = Vec::with_capacity(all.len());
        let mut total = 0i64;
        for x in &all {
            let s = self.b.shape(*x);
            let size = s.get(ax).copied().unwrap_or(-1);
            let mut same = s.clone();
            set(&mut same, ax, shape.get(ax).copied().unwrap_or(-1));
            if same != shape {
                bail!(BadSource, "{s:?} and {shape:?} differ off the axis {ax}");
            }
            known(&[size], "the axis")?;
            sizes.push(size);
            total = total.saturating_add(size);
        }
        set(&mut shape, ax, total);
        let mut sum = None;
        let mut before = 0;
        for (i, (&x, size)) in all.iter().zip(sizes).enumerate() {
            let after = total - before - size;
            let mut y = x;
            if before != 0 || after != 0 {
                let mut pads = vec![0; 2 * shape.len()];
                set(&mut pads, 2 * ax, before);
                set(&mut pads, 2 * ax + 1, after);
                y = self.op(Opcode::PAD, &[x], "", &shape, [ints("pads", &pads)]);
            }
            before += size;
            sum = Some(match sum {
                None => y,
                Some(sum) => {
                    let name = if i + 1 == all.len() { out } else { "" };
                    self.op(Opcode::ADD, &[sum, y], name, &shape, [])
                }
            });
        }
        match sum {
            Some(x) if all.len() == 1 => Ok(self.reshape(x, out, &shape)),
            Some(sum) => Ok(sum),
            None => bail!(BadSource, "there are no inputs"),
        }
    }
}
