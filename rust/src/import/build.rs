use super::SourceTensor;
use crate::error::{bail, Result};
use crate::graph::{AttrBuf, AttrValueBuf, Dim, OpBuf, SubgraphBuf, SymDimBuf, Update, ValueBuf};
use crate::{DType, GraphBuf, Opcode, ValueKind};
use std::collections::HashMap;

pub(super) fn attr(key: &str, value: AttrValueBuf) -> AttrBuf {
    AttrBuf {
        key: key.into(),
        value,
    }
}

pub(super) fn int(key: &str, v: i64) -> AttrBuf {
    attr(key, AttrValueBuf::Int(v))
}

pub(super) fn ints(key: &str, v: &[i64]) -> AttrBuf {
    attr(key, AttrValueBuf::Ints(v.to_vec()))
}

pub(super) fn float(key: &str, v: f64) -> AttrBuf {
    attr(key, AttrValueBuf::Float(v))
}

pub(super) fn string(key: &str, v: &str) -> AttrBuf {
    attr(key, AttrValueBuf::String(v.into()))
}

pub(super) fn to(v: DType) -> AttrBuf {
    attr("to", AttrValueBuf::DType(v))
}

/// The name, dtype and shape of an op's output.
pub(super) type Out<'o> = (&'o str, DType, &'o [i64]);

/// A graph over a source's tensors, being written. The tensor index of a
/// value is into the source's list, which `Source::write` maps to the
/// order of the file.
pub(super) struct Builder<'s, 'a> {
    pub tensors: &'s mut Vec<SourceTensor<'a>>,
    by_name: HashMap<String, usize>,
    weights: HashMap<usize, u32>,
    values: Vec<ValueBuf>,
    main: SubgraphBuf,
    pub sym_dims: Vec<SymDimBuf>,
    pub updates: Vec<Update>,
}

impl<'s, 'a> Builder<'s, 'a> {
    pub fn new(tensors: &'s mut Vec<SourceTensor<'a>>) -> Self {
        let names = tensors.iter().map(|t| t.name.clone());
        Builder {
            by_name: names.zip(0..).collect(),
            tensors,
            weights: HashMap::new(),
            values: Vec::new(),
            main: SubgraphBuf::default(),
            sym_dims: Vec::new(),
            updates: Vec::new(),
        }
    }

    /// The tensor of a name, and its place.
    pub fn find(&self, name: &str) -> Option<(usize, &SourceTensor<'a>)> {
        let i = *self.by_name.get(name)?;
        Some((i, self.tensors.get(i)?))
    }

    fn push(&mut self, (name, dtype, shape): Out<'_>, kind: ValueKind) -> u32 {
        self.values.push(ValueBuf {
            name: name.into(),
            dtype,
            shape: shape.iter().map(|&d| Dim(d)).collect(),
            kind,
            tensor: 0,
            zero_init: false,
        });
        self.values.len() as u32 - 1
    }

    /// An input of the graph.
    pub fn input(&mut self, v: Out<'_>) -> u32 {
        let id = self.push(v, ValueKind::Input);
        self.main.inputs.push(id);
        id
    }

    /// Makes a value an output of the graph.
    pub fn output(&mut self, id: u32) {
        if let Some(v) = self.values.get_mut(id as usize) {
            v.kind = ValueKind::Output;
        }
        self.main.outputs.push(id);
    }

    pub fn is_intermediate(&self, id: u32) -> bool {
        let v = self.values.get(id as usize);
        v.is_some_and(|v| v.kind == ValueKind::Intermediate)
    }

    /// The sizes of a value; negative ones are symbolic.
    pub fn shape(&self, id: u32) -> Vec<i64> {
        let v = self.values.get(id as usize);
        v.map_or(Vec::new(), |v| v.shape.iter().map(|d| d.0).collect())
    }

    pub fn dtype(&self, id: u32) -> Option<DType> {
        self.values.get(id as usize).map(|v| v.dtype)
    }

    pub fn op(
        &mut self,
        opcode: Opcode,
        inputs: &[u32],
        out: Out<'_>,
        attrs: impl IntoIterator<Item = AttrBuf>,
    ) -> u32 {
        self.push_op(opcode, inputs, out, attrs.into_iter().collect())
    }

    /// Calls version `version` of a standard composite.
    pub fn call(
        &mut self,
        (name, version): (&str, i64),
        inputs: &[u32],
        out: Out<'_>,
        attrs: impl IntoIterator<Item = AttrBuf>,
    ) -> u32 {
        let mut all = vec![string("name", name), int("version", version)];
        all.extend(attrs);
        self.push_op(Opcode::CALL, inputs, out, all)
    }

    fn push_op(
        &mut self,
        opcode: Opcode,
        inputs: &[u32],
        out: Out<'_>,
        attrs: Vec<AttrBuf>,
    ) -> u32 {
        let id = self.push(out, ValueKind::Intermediate);
        self.main.ops.push(OpBuf {
            opcode,
            inputs: inputs.to_vec(),
            outputs: vec![id],
            attrs,
        });
        id
    }

    /// A value of one element, of `rank` dimensions.
    pub fn constant(&mut self, name: &str, rank: usize, dtype: DType, value: AttrBuf) -> u32 {
        self.op(Opcode::CONST, &[], (name, dtype, &vec![1; rank]), [value])
    }

    /// A value with the source's tensor `i`.
    pub fn stored(&mut self, i: usize, kind: ValueKind) -> Result<u32> {
        let Some(t) = self.tensors.get(i) else {
            bail!(BadSource, "there is no tensor {i}");
        };
        self.values.push(ValueBuf {
            name: t.name.clone(),
            dtype: t.dtype,
            shape: t.shape.iter().map(|&d| Dim(d as i64)).collect(),
            kind,
            tensor: i as u32,
            zero_init: false,
        });
        Ok(self.values.len() as u32 - 1)
    }

    /// A variable that starts as zeros and takes no space in the file.
    pub fn zeros(&mut self, v: Out<'_>) -> u32 {
        let id = self.push(v, ValueKind::Variable);
        if let Some(v) = self.values.last_mut() {
            v.zero_init = true;
        }
        id
    }

    /// The weight of a name, which must have the given shape.
    pub fn weight(&mut self, name: &str, shape: &[i64]) -> Result<u32> {
        let Some((i, t)) = self.find(name) else {
            bail!(BadSource, "tensor {name:?} is missing");
        };
        if !t.shape.iter().copied().eq(shape.iter().map(|&d| d as u64)) {
            bail!(
                BadSource,
                "tensor {name:?} is {:?}, where {shape:?} is needed",
                t.shape
            );
        }
        if let Some(&id) = self.weights.get(&i) {
            return Ok(id);
        }
        let id = self.stored(i, ValueKind::Weight)?;
        self.weights.insert(i, id);
        Ok(id)
    }

    /// Adds a tensor the source does not have, and a value for it.
    pub fn add(&mut self, t: SourceTensor<'a>, kind: ValueKind) -> Result<u32> {
        if self.by_name.contains_key(&t.name) {
            bail!(BadSource, "there already is a tensor {:?}", t.name);
        }
        t.check()?;
        let i = self.tensors.len();
        self.by_name.insert(t.name.clone(), i);
        self.tensors.push(t);
        self.stored(i, kind)
    }

    /// Casts a weight such as a norm's scale to f32, if it is not.
    pub fn f32_of(&mut self, w: u32) -> u32 {
        match self.values.get(w as usize) {
            Some(v) if v.dtype != DType::F32 => {
                let name = format!("{}.f32", v.name);
                let shape: Vec<i64> = v.shape.iter().map(|d| d.0).collect();
                self.op(
                    Opcode::CAST,
                    &[w],
                    (&name, DType::F32, &shape),
                    [to(DType::F32)],
                )
            }
            _ => w,
        }
    }

    /// Takes the graph, checked.
    pub fn finish(&mut self) -> Result<GraphBuf> {
        let mut g = GraphBuf::new();
        g.sym_dims = std::mem::take(&mut self.sym_dims);
        g.values = std::mem::take(&mut self.values);
        g.updates = std::mem::take(&mut self.updates);
        g.subgraphs = vec![std::mem::take(&mut self.main)];
        crate::Graph::parse(&g.encode()?)
            .map_err(|e| e.context(format_args!("the graph that was built is invalid")))?;
        Ok(g)
    }
}
