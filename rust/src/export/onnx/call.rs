use super::message::{float, int, ints};
use super::{cast_to, float_attr, int_attr, is_float, is_weight, list_attr, Exporter, Scope};
use crate::error::{bail, Result};
use crate::graph::{AttrValue, Op, Subgraph};
use crate::DType;

/// The name and version of the composite an op calls.
pub(super) fn callee<'g>(op: &Op<'g>) -> (&'g str, i64) {
    let name = match op.attr("name") {
        Some(AttrValue::String(s)) => s,
        _ => "",
    };
    (name, int_attr(op, "version", 0))
}

/// The fewest and the most inputs of a composite with an ONNX form.
fn arity(name: &str) -> Option<(usize, usize)> {
    Some(match name {
        "softmax" | "log_softmax" | "exp" | "log" | "cos" | "sigmoid" | "tanh" | "erf"
        | "rsqrt" | "silu" | "gelu_erf" | "gelu_tanh" => (1, 1),
        "rms_norm" => (1, 2),
        "matmul" | "swiglu" | "geglu" | "embedding" => (2, 2),
        "linear" | "dequant_matmul" | "conv2d" | "layer_norm" => (2, 3),
        _ => return None,
    })
}

impl<'g> Exporter<'g> {
    /// Writes a call: the body of a composite of the model's own, or the
    /// operators that compute one of the standard library.
    pub(super) fn call(&mut self, s: &mut Scope, op: &Op<'g>, depth: usize) -> Result<()> {
        let (name, version) = callee(op);
        if let Some(&body) = self.composites.get(&(name, version)) {
            return self.inline(s, op, name, body, depth);
        }
        let ids = op.inputs();
        let Some((least, most)) = arity(name).filter(|_| version == 1) else {
            bail!(NoForm, "it has no ONNX form here");
        };
        if !(least..=most).contains(&ids.len()) {
            bail!(BadGraph, "{} inputs", ids.len());
        }
        let Some(out_id) = op.outputs().get(0).filter(|_| op.outputs().len() == 1) else {
            bail!(NoForm, "{} outputs", op.outputs().len());
        };
        let first = ids.get(0).unwrap_or(0);
        let dt = self.value(first)?.dtype;
        match name {
            "embedding" => return self.embedding(s, op, out_id),
            "dequant_matmul" => return self.dequant_matmul(s, op, out_id, dt),
            _ => (),
        }
        let names = self.inputs(s, op)?;
        if !is_float(dt) && name != "matmul" {
            bail!(NoForm, "on {}", dt.name());
        }
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let names = names.as_slice();
        let x = names.first().copied().unwrap_or("");
        let y = names.get(1).copied().unwrap_or("");

        // The operators of one node, whose inputs and attributes are those
        // of the composite.
        let axis = |default| int("axis", int_attr(op, "axis", default));
        let simple = match name {
            "matmul" => Some("MatMul"),
            "exp" => Some("Exp"),
            "log" => Some("Log"),
            "cos" => Some("Cos"),
            "sigmoid" => Some("Sigmoid"),
            "tanh" => Some("Tanh"),
            "erf" => Some("Erf"),
            _ => None,
        };
        if let Some(simple) = simple {
            let out = self.name(s, out_id)?;
            return self.node(simple, names, &out, []);
        }
        match name {
            "linear" => self.linear(s, x, y, names.get(2).copied(), out_id),
            "conv2d" => {
                let p = list_attr(op, "pads", &[0; 4]);
                let [top, bottom, left, right] = p[..] else {
                    bail!(NoForm, "pads {p:?}");
                };
                let out = self.name(s, out_id)?;
                let attrs = [
                    ints("strides", list_attr(op, "strides", &[1, 1])),
                    ints("dilations", list_attr(op, "dilations", &[1, 1])),
                    ints("pads", [top, left, bottom, right]),
                    int("group", int_attr(op, "groups", 1)),
                ];
                self.node("Conv", names, &out, attrs)
            }
            "softmax" => {
                let out = self.name(s, out_id)?;
                self.node("Softmax", names, &out, [axis(-1)])
            }
            "log_softmax" => {
                let out = self.name(s, out_id)?;
                self.node("LogSoftmax", names, &out, [axis(-1)])
            }
            "rsqrt" => {
                let root = self.op1("Sqrt", &[x], [])?;
                let out = self.name(s, out_id)?;
                self.node("Reciprocal", &[&root], &out, [])
            }
            "silu" => {
                let gate = self.op1("Sigmoid", &[x], [])?;
                let out = self.name(s, out_id)?;
                self.node("Mul", &[x, &gate], &out, [])
            }
            "gelu_erf" | "gelu_tanh" => {
                let gate = self.gelu(x, name == "gelu_tanh", dt)?;
                let out = self.name(s, out_id)?;
                self.node("Mul", &[&gate, x], &out, [])
            }
            "swiglu" => {
                let gate = self.op1("Sigmoid", &[x], [])?;
                let silu = self.op1("Mul", &[x, &gate], [])?;
                let out = self.name(s, out_id)?;
                self.node("Mul", &[&silu, y], &out, [])
            }
            "geglu" => {
                let tanh = match op.attr("approximate") {
                    None | Some(AttrValue::String("none")) => false,
                    Some(AttrValue::String("tanh")) => true,
                    other => bail!(NoForm, "approximate {other:?}"),
                };
                let gate = self.gelu(x, tanh, dt)?;
                let gelu = self.op1("Mul", &[&gate, x], [])?;
                let out = self.name(s, out_id)?;
                self.node("Mul", &[&gelu, y], &out, [])
            }
            "layer_norm" => {
                let out = self.name(s, out_id)?;
                let attrs = [
                    axis(-1),
                    float("epsilon", float_attr(op, "epsilon", 1e-5)),
                    int("stash_type", 1),
                ];
                self.node("LayerNormalization", names, &out, attrs)
            }
            _ => self.rms_norm(s, op, x, names.get(1).copied(), out_id, dt),
        }
    }

    /// `x · wᵀ`, plus the bias if there is one.
    fn linear(
        &mut self,
        s: &mut Scope,
        x: &str,
        w: &str,
        bias: Option<&str>,
        out_id: u32,
    ) -> Result<()> {
        let w = self.op1("Transpose", &[w], [ints("perm", [1, 0])])?;
        let Some(bias) = bias else {
            let out = self.name(s, out_id)?;
            return self.node("MatMul", &[x, &w], &out, []);
        };
        let y = self.op1("MatMul", &[x, &w], [])?;
        let out = self.name(s, out_id)?;
        self.node("Add", &[&y, bias], &out, [])
    }

    fn dequant_matmul(&mut self, s: &mut Scope, op: &Op<'g>, out_id: u32, dt: DType) -> Result<()> {
        let mut ids = op.inputs().iter();
        let (Some(x), Some(w)) = (ids.next(), ids.next()) else {
            bail!(BadGraph, "it has no weight");
        };
        let w = self.value(w)?;
        if !is_weight(&w) {
            bail!(NoForm, "the weight is computed");
        }
        let mut w = self.decode(&w)?;
        if dt != DType::F32 {
            if !is_float(dt) {
                bail!(NoForm, "on {}", dt.name());
            }
            w = self.op1("Cast", &[&w], [cast_to(dt)])?;
        }
        let x = self.input(s, x)?;
        let bias = ids.next().map(|id| self.input(s, id)).transpose()?;
        self.linear(s, &x, &w, bias.as_deref(), out_id)
    }

    fn embedding(&mut self, s: &mut Scope, op: &Op<'g>, out_id: u32) -> Result<()> {
        let mut inputs = op.inputs().iter();
        let (Some(table), Some(ids)) = (inputs.next(), inputs.next()) else {
            bail!(BadGraph, "it has no indices");
        };
        let v = self.value(table)?;
        let narrow = v.dtype.is_block() || matches!(v.dtype, DType::F8_E4M3 | DType::F8_E5M2);
        let table = match narrow && is_weight(&v) {
            true => self.decode(&v)?,
            false => self.input(s, table)?,
        };
        let ids = self.input(s, ids)?;
        let out = self.name(s, out_id)?;
        self.node("Gather", &[&table, &ids], &out, [int("axis", 0)])
    }

    /// `0.5 · (1 + erf(x/√2))`, or its tanh form: that times x is GELU
    /// (spec/stdlib.md sections 4.5 and 4.6).
    fn gelu(&mut self, x: &str, tanh: bool, dt: DType) -> Result<String> {
        let inner = if tanh {
            let square = self.op1("Mul", &[x, x], [])?;
            let cube = self.op1("Mul", &[x, &square], [])?;
            let k = self.k(0.044715, dt)?;
            let scaled = self.op1("Mul", &[&k, &cube], [])?;
            let sum = self.op1("Add", &[x, &scaled], [])?;
            let k = self.k(0.797_884_560_802_865_4, dt)?;
            let scaled = self.op1("Mul", &[&k, &sum], [])?;
            self.op1("Tanh", &[&scaled], [])?
        } else {
            let k = self.k(std::f64::consts::FRAC_1_SQRT_2, dt)?;
            let scaled = self.op1("Mul", &[x, &k], [])?;
            self.op1("Erf", &[&scaled], [])?
        };
        let half = self.k(0.5, dt)?;
        let one = self.k(1.0, dt)?;
        let sum = self.op1("Add", &[&one, &inner], [])?;
        self.op1("Mul", &[&half, &sum], [])
    }

    /// The body of rms_norm.v1, computed in f32, or in f64 on f64.
    fn rms_norm(
        &mut self,
        s: &mut Scope,
        op: &Op<'g>,
        x: &str,
        scale: Option<&str>,
        out_id: u32,
        dt: DType,
    ) -> Result<()> {
        let out = self.name(s, out_id)?;
        let rank = self.value(out_id)?.shape.len() as i64;
        let mut axis = int_attr(op, "axis", -1);
        if axis < 0 {
            axis += rank;
        }
        if !(0..rank).contains(&axis) {
            bail!(NoForm, "axis {axis} of rank {rank}");
        }
        let axes: Vec<i64> = (axis..rank).collect();
        let wide = if dt == DType::F64 { dt } else { DType::F32 };
        let widen = |e: &mut Self, x: &str| match dt == wide {
            true => Ok(x.to_owned()),
            false => e.op1("Cast", &[x], [cast_to(wide)]),
        };
        let epsilon = self.k(float_attr(op, "epsilon", 1e-6), wide)?;
        let x = widen(self, x)?;
        let square = self.op1("Mul", &[&x, &x], [])?;
        let axes = self.list(&axes)?;
        let mean = self.op1("ReduceMean", &[&square, &axes], [int("keepdims", 1)])?;
        let sum = self.op1("Add", &[&mean, &epsilon], [])?;
        let root = self.op1("Sqrt", &[&sum], [])?;
        let inverse = self.op1("Reciprocal", &[&root], [])?;
        let mut y = self.op1("Mul", &[&x, &inverse], [])?;
        if let Some(scale) = scale {
            let scale = widen(self, scale)?;
            y = self.op1("Mul", &[&y, &scale], [])?;
        }
        if dt == wide {
            self.node("Identity", &[&y], &out, [])
        } else {
            self.node("Cast", &[&y], &out, [cast_to(dt)])
        }
    }

    /// Writes the body of a composite of the model's own.
    fn inline(
        &mut self,
        s: &mut Scope,
        op: &Op<'g>,
        name: &str,
        body: Subgraph<'g>,
        depth: usize,
    ) -> Result<()> {
        if depth >= super::MAX_DEPTH {
            bail!(
                NoForm,
                "composites call one another more than {} deep",
                super::MAX_DEPTH
            );
        }
        let (inputs, outputs) = (body.inputs(), body.outputs());
        if inputs.len() != op.inputs().len() || outputs.len() != op.outputs().len() {
            bail!(
                BadGraph,
                "it takes {} inputs and gives {} outputs, not {} and {}",
                inputs.len(),
                outputs.len(),
                op.inputs().len(),
                op.outputs().len()
            );
        }
        self.calls += 1;
        let mut inner = Scope {
            prefix: format!("{}{name}.{}/", s.prefix, self.calls),
            ..Scope::default()
        };
        for (id, from) in inputs.iter().zip(op.inputs().iter()) {
            let from = self.input(s, from)?;
            inner.names.insert(id, from);
        }
        self.subgraph(&mut inner, body, depth + 1)?;
        for (id, to) in outputs.iter().zip(op.outputs().iter()) {
            // The result of an op, an input, or a weight.
            let from = match inner.names.get(&id) {
                Some(n) => n.clone(),
                None => self.input(&mut inner, id)?,
            };
            self.alias(s, to, from)?;
        }
        Ok(())
    }
}
