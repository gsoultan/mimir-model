mod call;
mod message;

use crate::error::{bail, Result};
use crate::graph::{AttrValue, Dim, Graph, Ints, Op, Subgraph, Value};
use crate::{DType, File, Opcode, ValueKind};
use message::{int, ints, string, Message};
use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::io::Write;

/// Opset 18 is the first that takes the axes of every reduction as an
/// input.
const OPSET: i64 = 18;
const IR_VERSION: i64 = 8;

/// Protocol buffers hold no more than 2 GiB.
const MAX_MODEL: u64 = (1 << 31) - 1;

/// The most elements a const is written out in full; a larger one is a
/// scalar expanded at run time.
const MAX_INLINE: u64 = 4096;

/// The deepest that composites of the model may call one another.
const MAX_DEPTH: usize = 64;

/// The most ops written: composites that call one another can stand for far
/// more of them than the file holds.
const MAX_OPS: usize = 1 << 20;

fn onnx_type(dt: DType) -> Option<i64> {
    Some(match dt {
        DType::F32 => 1,
        DType::U8 => 2,
        DType::I8 => 3,
        DType::U16 => 4,
        DType::I16 => 5,
        DType::I32 => 6,
        DType::I64 => 7,
        DType::BOOL => 9,
        DType::F16 => 10,
        DType::F64 => 11,
        DType::U32 => 12,
        DType::U64 => 13,
        DType::BF16 => 16,
        DType::F8_E4M3 => 17,
        DType::F8_E5M2 => 19,
        _ => return None,
    })
}

/// The type of a dtype known to have one.
fn cast_to(dt: DType) -> Message {
    int("to", onnx_type(dt).unwrap_or(0))
}

/// Whether arithmetic on a dtype is float arithmetic.
fn is_float(dt: DType) -> bool {
    matches!(dt, DType::F64 | DType::F32 | DType::F16 | DType::BF16)
}

/// The bytes of an initializer.
enum Data<'g> {
    /// Those of the file.
    Stored(&'g [u8]),
    Owned(Vec<u8>),
    /// One element, some number of times.
    Fill([u8; 8], usize, u64),
    /// A stored tensor, decoded to f32 as it is written.
    Decoded(DType, &'g [u8]),
}

impl Data<'_> {
    fn len(&self) -> u64 {
        match self {
            Data::Stored(b) => b.len() as u64,
            Data::Owned(b) => b.len() as u64,
            Data::Fill(_, size, n) => *size as u64 * n,
            Data::Decoded(dt, b) => {
                4 * (b.len() as u64 / dt.block_bytes()).saturating_mul(dt.block_elems())
            }
        }
    }

    fn write(&self, w: &mut impl Write) -> Result<()> {
        match self {
            Data::Stored(b) => w.write_all(b)?,
            Data::Owned(b) => w.write_all(b)?,
            Data::Fill(one, size, n) => {
                for _ in 0..*n {
                    w.write_all(one.get(..*size).unwrap_or(&[]))?;
                }
            }
            Data::Decoded(dt, b) => {
                // Whole blocks, whose size is a power of two.
                const ELEMS: usize = 4096;
                let (mut values, mut bytes) = ([0f32; ELEMS], [0u8; 4 * ELEMS]);
                let blocks = ELEMS / dt.block_elems() as usize;
                for b in b.chunks(blocks * dt.block_bytes() as usize) {
                    let n = b.len() / dt.block_bytes() as usize * dt.block_elems() as usize;
                    let values = values.get_mut(..n).unwrap_or(&mut []);
                    crate::dequantize(*dt, b, values)?;
                    for (b, v) in bytes.chunks_exact_mut(4).zip(&*values) {
                        b.copy_from_slice(&v.to_le_bytes());
                    }
                    w.write_all(bytes.get(..4 * n).unwrap_or(&[]))?;
                }
            }
        }
        Ok(())
    }
}

/// The names of the values of one subgraph, or of one inlined composite.
#[derive(Default)]
struct Scope {
    names: HashMap<u32, String>,
    prefix: String,
}

struct Exporter<'g> {
    file: &'g File<'g>,
    graph: &'g Graph<'g>,
    /// The fields of the graph's nodes.
    nodes: Message,
    /// The initializers, each without its data.
    inits: Vec<(Message, Data<'g>)>,
    /// The bytes of the initializers with their data.
    inits_len: u64,
    /// The names taken, and the suffix to try next for each.
    names: HashMap<String, u32>,
    /// The initializer of each tensor of the file, as it is and decoded.
    stored: HashMap<u32, String>,
    decoded: HashMap<u32, String>,
    /// The scalar constants, by dtype and bytes.
    scalars: HashMap<(DType, [u8; 8]), String>,
    /// The graph input and axis each symbolic dimension can be read from.
    sizes: HashMap<usize, (String, i64)>,
    /// The bodies of the model's own composites.
    composites: HashMap<(&'g str, i64), Subgraph<'g>>,
    /// Inlined composites, which name their values.
    calls: usize,
    ops: usize,
}

/// Writes the graph of `file`, and the weights it reads, as an ONNX model of
/// opset 18, and returns the number of bytes.
///
/// Weights of block dtypes, which ONNX does not have, are decoded to f32.
/// The model's own composites are inlined. Symbolic dimensions keep their
/// names, and shapes that depend on them are computed at run time from the
/// graph's inputs. It is a `no-form` error if the graph has variables, a
/// while or an if, a bitcast or a scatter, or calls a composite that has no
/// ONNX operators here, such as rope or attention.
pub fn onnx(file: &File<'_>, mut w: impl Write) -> Result<u64> {
    if file.section(crate::SectionKind::GRAPH).is_none() {
        bail!(NoForm, "onnx: the file has no graph");
    }
    let graph = file.graph()?;
    if graph.updates().len() > 0 {
        bail!(
            NoForm,
            "onnx: the graph has variables (state kept between runs, such as a key-value \
             cache), which ONNX cannot hold; export language models to GGUF"
        );
    }
    let md = file.metadata()?;
    let mut e = Exporter::new(file, &graph);
    let (inputs, outputs) = e.main()?;

    let title = md.get_str("general.name").unwrap_or("");
    let title = if title.is_empty() { "mim" } else { title };
    let title = Message::default().str(2, title);
    let len = e.nodes.0.len() + title.0.len() + inputs.0.len() + outputs.0.len();
    let len = (len as u64).saturating_add(e.inits_len);

    let mut head = Message::default().int(1, IR_VERSION).str(2, "mimir-model");
    head.start(7, len);
    let opset = Message::default().str(1, "").int(2, OPSET);
    let mut tail = Message::default().message(8, &opset);
    for key in ["general.name", "general.architecture", "general.license"] {
        if let Some(v) = md.get_str(key).filter(|v| !v.is_empty()) {
            tail = tail.message(14, &Message::default().str(1, key).str(2, v));
        }
    }
    let total = len.saturating_add((head.0.len() + tail.0.len()) as u64);
    if total > MAX_MODEL {
        return too_large();
    }
    w.write_all(&head.0)?;
    w.write_all(&e.nodes.0)?;
    w.write_all(&title.0)?;
    for (head, data) in &e.inits {
        w.write_all(&head.0)?;
        data.write(&mut w)?;
    }
    for m in [&inputs, &outputs, &tail] {
        w.write_all(&m.0)?;
    }
    Ok(total)
}

fn too_large<T>() -> Result<T> {
    bail!(
        NoForm,
        "onnx: the model takes more than the 2 GiB protocol buffers hold"
    )
}

impl<'g> Exporter<'g> {
    fn new(file: &'g File<'g>, graph: &'g Graph<'g>) -> Self {
        let mut composites = HashMap::new();
        for c in graph.composites() {
            if let Some(body) = graph.subgraph(c.subgraph as usize) {
                composites
                    .entry((c.name, i64::from(c.version)))
                    .or_insert(body);
            }
        }
        Exporter {
            file,
            graph,
            nodes: Message::default(),
            inits: Vec::new(),
            inits_len: 0,
            names: HashMap::new(),
            stored: HashMap::new(),
            decoded: HashMap::new(),
            scalars: HashMap::new(),
            sizes: HashMap::new(),
            composites,
            calls: 0,
            ops: 0,
        }
    }

    /// Writes the main graph; returns the fields of its inputs and outputs.
    fn main(&mut self) -> Result<(Message, Message)> {
        let (mut inputs, mut outputs) = (Message::default(), Message::default());
        let Some(main) = self.graph.main() else {
            bail!(BadGraph, "onnx: the graph has no main subgraph");
        };
        let mut top = Scope::default();
        for id in main.inputs().iter() {
            let name = self.name(&mut top, id)?;
            let v = self.value(id)?;
            for (axis, d) in v.shape.dims().enumerate() {
                if let Some(i) = d.sym_index() {
                    self.sizes
                        .entry(i)
                        .or_insert_with(|| (name.clone(), axis as i64));
                }
            }
            inputs = inputs.message(11, &self.value_info(&name, &v)?);
        }
        self.subgraph(&mut top, main, 0)?;
        for id in main.outputs().iter() {
            let name = self.name(&mut top, id)?;
            outputs = outputs.message(12, &self.value_info(&name, &self.value(id)?)?);
        }
        Ok((inputs, outputs))
    }

    fn value(&self, id: u32) -> Result<Value<'g>> {
        match self.graph.value(id as usize) {
            Some(v) => Ok(v),
            None => bail!(BadGraph, "onnx: there is no value {id}"),
        }
    }

    /// A name no value has yet: `base`, or that with a suffix.
    fn fresh(&mut self, base: String) -> String {
        let mut i = match self.names.entry(base.clone()) {
            Entry::Vacant(e) => {
                e.insert(2);
                return base;
            }
            Entry::Occupied(e) => *e.get(),
        };
        let name = loop {
            let name = format!("{base}_{i}");
            i += 1;
            if let Entry::Vacant(e) = self.names.entry(name.clone()) {
                e.insert(2);
                break name;
            }
        };
        self.names.insert(base, i);
        name
    }

    fn temporary(&mut self) -> String {
        self.fresh("_t".into())
    }

    /// The name of a value in a scope.
    fn name(&mut self, s: &mut Scope, id: u32) -> Result<String> {
        if let Some(n) = s.names.get(&id) {
            return Ok(n.clone());
        }
        let v = self.value(id)?;
        let name = match v.name {
            "" => format!("{}v{id}", s.prefix),
            name => format!("{}{name}", s.prefix),
        };
        let name = self.fresh(name);
        s.names.insert(id, name.clone());
        Ok(name)
    }

    /// The name of an op's input: an initializer, if it is a weight.
    fn input(&mut self, s: &mut Scope, id: u32) -> Result<String> {
        match self.initializer_of(id)? {
            Some(n) => Ok(n),
            None => self.name(s, id),
        }
    }

    fn inputs(&mut self, s: &mut Scope, op: &Op<'g>) -> Result<Vec<String>> {
        op.inputs().iter().map(|id| self.input(s, id)).collect()
    }

    /// The initializer of a weight or constant, and none for other values.
    fn initializer_of(&mut self, id: u32) -> Result<Option<String>> {
        let v = self.value(id)?;
        match v.kind {
            ValueKind::Weight | ValueKind::Const => (),
            ValueKind::Variable => bail!(
                NoForm,
                "value {:?} is a variable, and ONNX models hold no state",
                v.name
            ),
            _ => return Ok(None),
        }
        if let Some(n) = self.stored.get(&v.tensor) {
            return Ok(Some(n.clone()));
        }
        let Some(t) = self.file.tensor_at(v.tensor as usize) else {
            bail!(BadGraph, "there is no tensor {}", v.tensor);
        };
        if onnx_type(t.dtype).is_none() {
            bail!(
                NoForm,
                "tensor {:?} is {}, which ONNX takes only decoded: by dequantize, embedding \
                 and dequant_matmul",
                t.name,
                t.dtype.name()
            );
        }
        let name = self.fresh(t.name.into());
        self.stored.insert(v.tensor, name.clone());
        let data = Data::Stored(self.file.tensor_data(&t));
        self.initializer(&name, t.dtype, t.shape.dims(), data)?;
        Ok(Some(name))
    }

    /// The initializer with the values of a weight in f32.
    fn decode(&mut self, v: &Value<'g>) -> Result<String> {
        if let Some(n) = self.decoded.get(&v.tensor) {
            return Ok(n.clone());
        }
        let Some(t) = self.file.tensor_at(v.tensor as usize) else {
            bail!(BadGraph, "there is no tensor {}", v.tensor);
        };
        crate::dequantize(t.dtype, &[], &mut [])?; // whether it can be
        let name = self.fresh(t.name.into());
        self.decoded.insert(v.tensor, name.clone());
        let data = Data::Decoded(t.dtype, self.file.tensor_data(&t));
        self.initializer(&name, DType::F32, t.shape.dims(), data)?;
        Ok(name)
    }

    fn initializer(&mut self, name: &str, dt: DType, shape: &[u64], data: Data<'g>) -> Result<()> {
        let mut t = Message::default();
        if !shape.is_empty() {
            t = t.ints(1, shape.iter().map(|&d| d as i64));
        }
        t = t.int(2, onnx_type(dt).unwrap_or(0)).str(8, name);
        t.start(9, data.len());
        let mut head = Message::default();
        head.start(5, (t.0.len() as u64).saturating_add(data.len()));
        head.0.extend_from_slice(&t.0);
        let len = (head.0.len() as u64).saturating_add(data.len());
        self.inits_len = self.inits_len.saturating_add(len);
        if self.inits_len > MAX_MODEL {
            return too_large();
        }
        self.inits.push((head, data));
        Ok(())
    }

    /// A scalar initializer.
    fn k(&mut self, v: f64, dt: DType) -> Result<String> {
        self.scalar(AttrValue::Float(v), dt)
    }

    fn scalar(&mut self, v: AttrValue<'_>, dt: DType) -> Result<String> {
        let (one, size) = element(v, dt)?;
        if let Some(n) = self.scalars.get(&(dt, one)) {
            return Ok(n.clone());
        }
        let name = self.fresh("_k".into());
        self.scalars.insert((dt, one), name.clone());
        self.initializer(&name, dt, &[], Data::Fill(one, size, 1))?;
        Ok(name)
    }

    /// An initializer with a list of integers.
    fn list(&mut self, v: &[i64]) -> Result<String> {
        let name = self.fresh("_shape".into());
        let data = Data::Owned(v.iter().flat_map(|v| v.to_le_bytes()).collect());
        self.initializer(&name, DType::I64, &[v.len() as u64], data)?;
        Ok(name)
    }

    /// A list with a shape, computed at run time where it is symbolic.
    fn shape(&mut self, shape: Ints<'g>) -> Result<String> {
        let mut parts = Vec::new();
        let mut known = Vec::new();
        for d in shape.dims() {
            let Some(i) = d.sym_index() else {
                known.push(d.0);
                continue;
            };
            let Some((input, axis)) = self.sizes.get(&i).cloned() else {
                bail!(
                    NoForm,
                    "symbolic dimension {i} is not a dimension of any graph input"
                );
            };
            if !known.is_empty() {
                parts.push(self.list(&known)?);
                known.clear();
            }
            let range = [int("start", axis), int("end", axis + 1)];
            parts.push(self.op1("Shape", &[&input], range)?);
        }
        if parts.is_empty() {
            return self.list(&known);
        }
        if !known.is_empty() {
            parts.push(self.list(&known)?);
        }
        if let [one] = parts.as_slice() {
            return Ok(one.clone());
        }
        let parts: Vec<&str> = parts.iter().map(String::as_str).collect();
        self.op1("Concat", &parts, [int("axis", 0)])
    }

    fn node<const N: usize>(
        &mut self,
        op: &str,
        inputs: &[&str],
        output: &str,
        attrs: [Message; N],
    ) -> Result<()> {
        let mut n = Message::default();
        for i in inputs {
            n = n.str(1, i);
        }
        n = n.str(2, output).str(4, op);
        for a in &attrs {
            n = n.message(5, a);
        }
        self.nodes = std::mem::take(&mut self.nodes).message(1, &n);
        if self.nodes.0.len() as u64 > MAX_MODEL {
            return too_large();
        }
        Ok(())
    }

    /// Adds a node, and returns the name of its output.
    fn op1<const N: usize>(
        &mut self,
        op: &str,
        inputs: &[&str],
        attrs: [Message; N],
    ) -> Result<String> {
        let out = self.temporary();
        self.node(op, inputs, &out, attrs)?;
        Ok(out)
    }

    fn value_info(&self, name: &str, v: &Value<'g>) -> Result<Message> {
        let Some(ty) = onnx_type(v.dtype) else {
            bail!(
                NoForm,
                "onnx: graph value {name:?} is {}, which ONNX has no type for",
                v.dtype.name()
            );
        };
        let mut shape = Message::default();
        for d in v.shape.dims() {
            let dim = match d.sym_index() {
                Some(i) => {
                    let name = self.graph.sym_dims().nth(i).map_or("", |s| s.name);
                    Message::default().str(2, name)
                }
                None => Message::default().int(1, d.0),
            };
            shape = shape.message(1, &dim);
        }
        let tensor = Message::default().int(1, ty).message(2, &shape);
        let ty = Message::default().message(1, &tensor);
        Ok(Message::default().str(1, name).message(2, &ty))
    }

    fn subgraph(&mut self, s: &mut Scope, body: Subgraph<'g>, depth: usize) -> Result<()> {
        for (i, op) in body.ops().enumerate() {
            self.ops += 1;
            if self.ops > MAX_OPS {
                bail!(
                    NoForm,
                    "onnx: the graph takes more than {MAX_OPS} ops with its composites inlined"
                );
            }
            let done = match op.opcode() {
                Opcode::CALL => self.call(s, &op, depth),
                _ => self.primitive(s, &op),
            };
            done.map_err(|e| {
                let at = if depth == 0 { "onnx: " } else { "" };
                match op.opcode() {
                    Opcode::CALL => {
                        let (name, version) = call::callee(&op);
                        e.context(format_args!("{at}op {i} (call {name}.v{version})"))
                    }
                    code => e.context(format_args!("{at}op {i} ({code})")),
                }
            })?;
        }
        Ok(())
    }

    /// Gives the output `id` of an op the name of a value that is written
    /// already, or that value's content if it has a name of its own.
    fn alias(&mut self, s: &mut Scope, id: u32, name: String) -> Result<()> {
        if self.value(id)?.kind != ValueKind::Output && !s.names.contains_key(&id) {
            s.names.insert(id, name);
            return Ok(());
        }
        let out = self.name(s, id)?;
        self.node("Identity", &[&name], &out, [])
    }

    fn primitive(&mut self, s: &mut Scope, op: &Op<'g>) -> Result<()> {
        let code = op.opcode();
        let ids = op.inputs();
        if crate::kernels::num_inputs(code).is_some_and(|n| n != ids.len()) {
            bail!(BadGraph, "{} inputs", ids.len());
        }
        let Some(out_id) = op.outputs().get(0).filter(|_| op.outputs().len() == 1) else {
            bail!(NoForm, "{} outputs", op.outputs().len());
        };
        let declared = self.value(out_id)?;
        if code == Opcode::DEQUANTIZE {
            return self.dequantize(s, ids.get(0).unwrap_or(0), out_id, declared.dtype);
        }
        let dt = match ids.get(0) {
            Some(id) => self.value(id)?.dtype,
            None => declared.dtype,
        };
        let names = self.inputs(s, op)?;
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let names = names.as_slice();
        let x = names.first().copied().unwrap_or("");

        let simple = match code {
            Opcode::NEG => "Neg",
            Opcode::RECIP => "Reciprocal",
            Opcode::SQRT => "Sqrt",
            Opcode::SIN => "Sin",
            Opcode::ADD => "Add",
            Opcode::MUL => "Mul",
            Opcode::MAX => "Max",
            Opcode::POW => "Pow",
            Opcode::IDIV => "Div",
            Opcode::CMPLT => "Less",
            Opcode::CMPEQ => "Equal",
            Opcode::WHERE => "Where",
            Opcode::AND if dt == DType::BOOL => "And",
            Opcode::OR if dt == DType::BOOL => "Or",
            Opcode::XOR if dt == DType::BOOL => "Xor",
            Opcode::AND => "BitwiseAnd",
            Opcode::OR => "BitwiseOr",
            Opcode::XOR => "BitwiseXor",
            _ => "",
        };
        if !simple.is_empty() {
            let out = self.name(s, out_id)?;
            return self.node(simple, names, &out, []);
        }
        match code {
            Opcode::EXP2 => {
                let two = self.k(2.0, dt)?;
                let out = self.name(s, out_id)?;
                self.node("Pow", &[&two, x], &out, [])
            }
            Opcode::LOG2 => {
                let k = self.k(std::f64::consts::LOG2_E, dt)?;
                let ln = self.op1("Log", &[x], [])?;
                let out = self.name(s, out_id)?;
                self.node("Mul", &[&ln, &k], &out, [])
            }
            Opcode::TRUNC if !is_float(dt) => self.alias(s, out_id, x.into()),
            Opcode::TRUNC => {
                let zero = self.k(0.0, dt)?;
                let negative = self.op1("Less", &[x, &zero], [])?;
                let up = self.op1("Ceil", &[x], [])?;
                let down = self.op1("Floor", &[x], [])?;
                let out = self.name(s, out_id)?;
                self.node("Where", &[&negative, &up, &down], &out, [])
            }
            Opcode::CAST => {
                if onnx_type(declared.dtype).is_none() {
                    bail!(NoForm, "ONNX has no {}", declared.dtype.name());
                }
                let out = self.name(s, out_id)?;
                self.node("Cast", names, &out, [cast_to(declared.dtype)])
            }
            Opcode::IMOD => {
                let out = self.name(s, out_id)?;
                self.node("Mod", names, &out, [int("fmod", 1)])
            }
            Opcode::SHL | Opcode::SHR => {
                if !matches!(dt, DType::U8 | DType::U16 | DType::U32 | DType::U64) {
                    bail!(
                        NoForm,
                        "ONNX shifts only unsigned integers, not {}",
                        dt.name()
                    );
                }
                let direction = if code == Opcode::SHL { "LEFT" } else { "RIGHT" };
                let out = self.name(s, out_id)?;
                self.node("BitShift", names, &out, [string("direction", direction)])
            }
            Opcode::REDUCE => {
                let axes = list_attr(op, "axes", &[]);
                if axes.is_empty() {
                    return self.alias(s, out_id, x.into());
                }
                let reduce = match op.attr("mode") {
                    Some(AttrValue::String("add")) => "ReduceSum",
                    Some(AttrValue::String("mul")) => "ReduceProd",
                    Some(AttrValue::String("max")) => "ReduceMax",
                    mode => bail!(NoForm, "mode {mode:?}"),
                };
                let axes = self.list(&axes)?;
                let out = self.name(s, out_id)?;
                self.node(reduce, &[x, &axes], &out, [int("keepdims", 1)])
            }
            Opcode::RESHAPE => {
                let shape = self.shape(declared.shape)?;
                let out = self.name(s, out_id)?;
                self.node("Reshape", &[x, &shape], &out, [int("allowzero", 1)])
            }
            Opcode::EXPAND => {
                let shape = self.shape(declared.shape)?;
                let out = self.name(s, out_id)?;
                self.node("Expand", &[x, &shape], &out, [])
            }
            Opcode::PERMUTE => {
                let out = self.name(s, out_id)?;
                let perm = list_attr(op, "perm", &[]);
                self.node("Transpose", names, &out, [ints("perm", perm)])
            }
            Opcode::PAD => {
                // Before and after each axis; ONNX has all befores first.
                let pairs = list_attr(op, "pads", &[]);
                let pairs = pairs.chunks_exact(2);
                let before = pairs.clone().filter_map(|p| p.first());
                let after = pairs.clone().filter_map(|p| p.last());
                let pads: Vec<i64> = before.chain(after).copied().collect();
                let value = self.scalar(value_attr(op), dt)?;
                let pads = self.list(&pads)?;
                let out = self.name(s, out_id)?;
                let mode = [string("mode", "constant")];
                self.node("Pad", &[x, &pads, &value], &out, mode)
            }
            Opcode::SHRINK => {
                let begin = list_attr(op, "begin", &[]);
                let mut end = list_attr(op, "end", &[]);
                if begin.len() != end.len() {
                    bail!(BadGraph, "{} begins and {} ends", begin.len(), end.len());
                }
                for e in &mut end {
                    if *e == -1 {
                        *e = i64::MAX;
                    }
                }
                let axes: Vec<i64> = (0..begin.len() as i64).collect();
                let (begin, end) = (self.list(&begin)?, self.list(&end)?);
                let axes = self.list(&axes)?;
                let out = self.name(s, out_id)?;
                self.node("Slice", &[x, &begin, &end, &axes], &out, [])
            }
            Opcode::GATHER => {
                let out = self.name(s, out_id)?;
                self.node(
                    "Gather",
                    names,
                    &out,
                    [int("axis", int_attr(op, "axis", 0))],
                )
            }
            Opcode::CONST => self.constant(s, op, out_id, &declared),
            _ => bail!(NoForm, "it has no ONNX form here"),
        }
    }

    fn constant(&mut self, s: &mut Scope, op: &Op<'g>, id: u32, v: &Value<'g>) -> Result<()> {
        let value = value_attr(op);
        if !v.shape.dims().any(Dim::is_symbolic) {
            let shape: Vec<u64> = v.shape.iter().map(|d| d as u64).collect();
            // 0 whatever the other sizes, and no overflow.
            let n = match shape.contains(&0) {
                true => 0,
                false => shape.iter().fold(1u64, |n, d| n.saturating_mul(*d)),
            };
            if n <= MAX_INLINE {
                let (one, size) = element(value, v.dtype)?;
                let name = self.name(s, id)?;
                return self.initializer(&name, v.dtype, &shape, Data::Fill(one, size, n));
            }
        }
        let k = self.scalar(value, v.dtype)?;
        let shape = self.shape(v.shape)?;
        let out = self.name(s, id)?;
        self.node("Expand", &[&k, &shape], &out, [])
    }

    fn dequantize(&mut self, s: &mut Scope, id: u32, out_id: u32, to: DType) -> Result<()> {
        let v = self.value(id)?;
        let x = if is_weight(&v) {
            self.decode(&v)?
        } else if v.dtype.is_block() {
            bail!(NoForm, "the {} tensor is computed", v.dtype.name());
        } else {
            let x = self.input(s, id)?;
            self.op1("Cast", &[&x], [cast_to(DType::F32)])?
        };
        if to == DType::F32 {
            return self.alias(s, out_id, x);
        }
        let out = self.name(s, out_id)?;
        self.node("Cast", &[&x], &out, [cast_to(to)])
    }
}

/// Whether a value has a tensor of the file that never changes.
fn is_weight(v: &Value<'_>) -> bool {
    matches!(v.kind, ValueKind::Weight | ValueKind::Const)
}

/// The bytes of one element of value `v`, as const and pad make it, and how
/// many there are.
fn element(v: AttrValue<'_>, dt: DType) -> Result<([u8; 8], usize)> {
    if dt.is_block() || matches!(dt, DType::F8_E4M3 | DType::F8_E5M2) {
        bail!(NoForm, "there are no constants of {}", dt.name());
    }
    crate::kernels::scalar(Opcode::CONST, 0, dt, v)
}

fn value_attr<'g>(op: &Op<'g>) -> AttrValue<'g> {
    op.attr("value").unwrap_or(AttrValue::Float(0.0))
}

fn int_attr(op: &Op<'_>, key: &str, default: i64) -> i64 {
    match op.attr(key) {
        None => default,
        Some(AttrValue::Int(v)) => v,
        Some(_) => 0,
    }
}

fn float_attr(op: &Op<'_>, key: &str, default: f64) -> f64 {
    match op.attr(key) {
        None => default,
        Some(AttrValue::Float(v)) => v,
        Some(AttrValue::Int(v)) => v as f64,
        Some(_) => 0.0,
    }
}

fn list_attr(op: &Op<'_>, key: &str, default: &[i64]) -> Vec<i64> {
    match op.attr(key) {
        None => default.to_vec(),
        Some(AttrValue::Ints(v)) => v.iter().collect(),
        Some(_) => Vec::new(),
    }
}
