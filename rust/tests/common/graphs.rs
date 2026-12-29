//! Builds small models around a graph.

use mim::graph::{AttrBuf, AttrValueBuf, Dim, OpBuf, SubgraphBuf, SymDimBuf, ValueBuf};
use mim::{DType, GraphBuf, Opcode, SectionKind, Tensor, ValueKind, Writer};

/// A graph being built, with the tensors its stored values name.
pub struct Build {
    pub g: GraphBuf,
    pub tensors: Vec<(String, Tensor)>,
}

pub fn int(key: &str, v: i64) -> AttrBuf {
    at(key, AttrValueBuf::Int(v))
}
pub fn ints(key: &str, v: &[i64]) -> AttrBuf {
    at(key, AttrValueBuf::Ints(v.to_vec()))
}
pub fn float(key: &str, v: f64) -> AttrBuf {
    at(key, AttrValueBuf::Float(v))
}
pub fn string(key: &str, v: &str) -> AttrBuf {
    at(key, AttrValueBuf::String(v.into()))
}
pub fn sub(key: &str, v: usize) -> AttrBuf {
    at(key, AttrValueBuf::Subgraph(v as u32))
}
pub fn at(key: &str, value: AttrValueBuf) -> AttrBuf {
    AttrBuf {
        key: key.into(),
        value,
    }
}

impl Build {
    pub fn new() -> Build {
        Build {
            g: GraphBuf::new(),
            tensors: vec![],
        }
    }

    /// Adds a symbolic dimension and gives the size that names it.
    pub fn sym(&mut self, name: &str, bound: i64) -> i64 {
        let name = name.into();
        self.g.sym_dims.push(SymDimBuf { name, bound });
        -(self.g.sym_dims.len() as i64)
    }

    fn value(&mut self, name: &str, dtype: DType, shape: &[i64], kind: ValueKind) -> u32 {
        self.g.values.push(ValueBuf {
            name: name.into(),
            dtype,
            shape: shape.iter().map(|&d| Dim(d)).collect(),
            kind,
            tensor: 0,
            zero_init: false,
        });
        self.g.values.len() as u32 - 1
    }

    /// An empty subgraph.
    pub fn subgraph(&mut self) -> usize {
        self.g.subgraphs.push(SubgraphBuf::default());
        self.g.subgraphs.len() - 1
    }

    /// An input of subgraph `sg`.
    pub fn input(&mut self, sg: usize, name: &str, dtype: DType, shape: &[i64]) -> u32 {
        let kind = match sg {
            0 => ValueKind::Input,
            _ => ValueKind::Intermediate,
        };
        let id = self.value(name, dtype, shape, kind);
        self.g.subgraphs[sg].inputs.push(id);
        id
    }

    /// A value with a tensor of the file.
    pub fn stored(&mut self, name: &str, kind: ValueKind, t: Tensor) -> u32 {
        let shape: Vec<i64> = t.shape.iter().map(|&d| d as i64).collect();
        let id = self.value(name, t.dtype, &shape, kind);
        self.g.values[id as usize].tensor = self.tensors.len() as u32;
        self.tensors.push((name.into(), t));
        id
    }

    /// A variable that starts as zeros.
    pub fn zeros(&mut self, name: &str, dtype: DType, shape: &[i64]) -> u32 {
        let id = self.value(name, dtype, shape, ValueKind::Variable);
        self.g.values[id as usize].zero_init = true;
        id
    }

    /// Declares a value an op will produce.
    pub fn temp(&mut self, dtype: DType, shape: &[i64]) -> u32 {
        self.value("", dtype, shape, ValueKind::Intermediate)
    }

    /// Appends an op with the given outputs.
    pub fn push(
        &mut self,
        sg: usize,
        opcode: Opcode,
        inputs: &[u32],
        outputs: &[u32],
        attrs: Vec<AttrBuf>,
    ) {
        self.g.subgraphs[sg].ops.push(OpBuf {
            opcode,
            inputs: inputs.to_vec(),
            outputs: outputs.to_vec(),
            attrs,
        });
    }

    /// Appends an op with one output.
    pub fn op(
        &mut self,
        sg: usize,
        opcode: Opcode,
        inputs: &[u32],
        (dtype, shape): (DType, &[i64]),
        attrs: Vec<AttrBuf>,
    ) -> u32 {
        let out = self.temp(dtype, shape);
        self.push(sg, opcode, inputs, &[out], attrs);
        out
    }

    /// Appends a call of a composite, such as `softmax.v1`.
    pub fn call(
        &mut self,
        sg: usize,
        key: &str,
        inputs: &[u32],
        (dtype, shape): (DType, &[i64]),
        attrs: Vec<AttrBuf>,
    ) -> u32 {
        let attrs = named(key, attrs);
        self.op(sg, Opcode::CALL, inputs, (dtype, shape), attrs)
    }

    /// Makes `id` an output of subgraph `sg`; of the main graph, with a name.
    pub fn output(&mut self, sg: usize, name: &str, id: u32) {
        if sg == 0 {
            let v = &mut self.g.values[id as usize];
            v.name = name.into();
            if v.kind == ValueKind::Intermediate {
                v.kind = ValueKind::Output;
            }
        }
        self.g.subgraphs[sg].outputs.push(id);
    }

    pub fn bytes(&self) -> Vec<u8> {
        self.try_bytes().unwrap()
    }

    pub fn try_bytes(&self) -> mim::Result<Vec<u8>> {
        self.bytes_with(|_| {})
    }

    /// The file, from a writer that `set` has set up.
    pub fn bytes_with(&self, set: impl Fn(&mut Writer<'_>)) -> mim::Result<Vec<u8>> {
        // A file lists its tensors in order of name.
        let mut order: Vec<usize> = (0..self.tensors.len()).collect();
        order.sort_by_key(|&i| &self.tensors[i].0);
        let mut g = self.g.clone();
        for v in g.values.iter_mut().filter(|v| v.kind.is_stored()) {
            if let Some(at) = order.iter().position(|&i| i == v.tensor as usize) {
                v.tensor = if v.zero_init { v.tensor } else { at as u32 };
            }
        }
        let graph = g.encode()?;
        let dims: Vec<Vec<u64>> = self
            .tensors
            .iter()
            .map(|(_, t)| t.shape.iter().map(|&d| d as u64).collect())
            .collect();
        let mut w = Writer::new();
        set(&mut w);
        for ((name, t), dims) in self.tensors.iter().zip(&dims) {
            w.add_tensor(name, t.dtype, dims, &t.data)?;
        }
        w.add_section(SectionKind::GRAPH, true, &graph)?;
        w.to_vec()
    }
}

/// The attributes of a call of `key`.
pub fn named(key: &str, attrs: Vec<AttrBuf>) -> Vec<AttrBuf> {
    let (name, version) = key.split_once(".v").unwrap();
    let mut all = vec![
        string("name", name),
        int("version", version.parse().unwrap()),
    ];
    all.extend(attrs);
    all
}
