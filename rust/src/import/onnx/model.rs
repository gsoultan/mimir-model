//! The parts of an ONNX model that the converter reads.

use crate::bytes::arr;
use crate::error::{bail, Result};
use crate::import::protobuf::{Field, Fields};
use std::borrow::Cow;
use std::collections::HashMap;

// Data types of TensorProto.
pub(super) const FLOAT: i64 = 1;
pub(super) const INT64: i64 = 7;
pub(super) const BOOL: i64 = 9;
pub(super) const DOUBLE: i64 = 11;

#[derive(Default)]
pub(super) struct Tensor<'a> {
    pub name: &'a str,
    pub dtype: i64,
    pub dims: Vec<i64>,
    floats: Vec<f32>,
    doubles: Vec<f64>,
    ints: Vec<i64>,
    raw: Option<&'a [u8]>,
    /// Its data is in another file.
    external: bool,
}

#[derive(Default)]
pub(super) struct Attr<'a> {
    pub float: f32,
    pub int: i64,
    pub str: &'a [u8],
    pub tensor: Option<Tensor<'a>>,
    pub ints: Vec<i64>,
}

#[derive(Default)]
pub(super) struct Node<'a> {
    pub inputs: Vec<&'a str>,
    pub outputs: Vec<&'a str>,
    pub name: &'a str,
    pub op: &'a str,
    pub domain: &'a str,
    pub attrs: HashMap<&'a str, Attr<'a>>,
}

/// A size, or the name of a symbolic one.
pub(super) enum Size<'a> {
    Known(i64),
    Named(&'a str),
}

#[derive(Default)]
pub(super) struct ValueInfo<'a> {
    pub name: &'a str,
    pub dtype: i64,
    pub shape: Option<Vec<Size<'a>>>,
}

#[derive(Default)]
pub(super) struct Graph<'a> {
    pub name: &'a str,
    pub nodes: Vec<Node<'a>>,
    pub initializers: Vec<Tensor<'a>>,
    pub inputs: Vec<ValueInfo<'a>>,
    pub outputs: Vec<&'a str>,
}

pub(super) struct Model<'a> {
    pub ir_version: i64,
    pub producer: &'a str,
    /// The version of the default operator set.
    pub opset: i64,
    pub graph: Graph<'a>,
}

impl<'a> Model<'a> {
    pub fn parse(b: &'a [u8]) -> Result<Model<'a>> {
        let (mut ir_version, mut producer, mut opset, mut graph) = (0, "", -1, None);
        for f in Fields(b) {
            let f = f?;
            match f.number {
                1 => ir_version = f.int()?,
                2 => producer = f.str()?,
                7 => graph = Some(Graph::parse(f)?),
                8 => {
                    let (mut domain, mut version) = ("", 0);
                    for f in f.message()? {
                        let f = f?;
                        match f.number {
                            1 => domain = f.str()?,
                            2 => version = f.int()?,
                            _ => (),
                        }
                    }
                    if matches!(domain, "" | "ai.onnx") {
                        opset = version;
                    }
                }
                _ => (),
            }
        }
        match graph {
            Some(graph) => Ok(Model {
                ir_version,
                producer,
                opset,
                graph,
            }),
            None => bail!(BadSource, "the model has no graph"),
        }
    }
}

impl<'a> Graph<'a> {
    fn parse(f: Field<'a>) -> Result<Graph<'a>> {
        let mut g = Graph::default();
        for f in f.message()? {
            let f = f?;
            match f.number {
                1 => g.nodes.push(Node::parse(f)?),
                2 => g.name = f.str()?,
                5 => g.initializers.push(Tensor::parse(f)?),
                11 => g.inputs.push(ValueInfo::parse(f)?),
                12 => g.outputs.push(ValueInfo::parse(f)?.name),
                _ => (),
            }
        }
        Ok(g)
    }
}

impl<'a> Node<'a> {
    fn parse(f: Field<'a>) -> Result<Node<'a>> {
        let mut n = Node::default();
        for f in f.message()? {
            let f = f?;
            match f.number {
                1 => n.inputs.push(f.str()?),
                2 => n.outputs.push(f.str()?),
                3 => n.name = f.str()?,
                4 => n.op = f.str()?,
                5 => {
                    let (name, a) = Attr::parse(f)?;
                    if n.attrs.insert(name, a).is_some() {
                        bail!(BadSource, "a node has the attribute {name:?} twice");
                    }
                }
                7 => n.domain = f.str()?,
                _ => (),
            }
        }
        Ok(n)
    }
}

impl<'a> Attr<'a> {
    fn parse(f: Field<'a>) -> Result<(&'a str, Attr<'a>)> {
        let (mut name, mut a) = ("", Attr::default());
        for f in f.message()? {
            let f = f?;
            match f.number {
                1 => name = f.str()?,
                2 => a.float = f.float()?,
                3 => a.int = f.int()?,
                4 => a.str = f.bytes()?,
                5 => a.tensor = Some(Tensor::parse(f)?),
                6 | 10 | 11 => bail!(BadSource, "attribute {name:?} holds a graph"),
                7 => f.floats(&mut Vec::new())?,
                8 => f.ints(&mut a.ints)?,
                21 => bail!(BadSource, "attribute {name:?} refers to a function's"),
                _ => (),
            }
        }
        Ok((name, a))
    }
}

impl<'a> ValueInfo<'a> {
    fn parse(f: Field<'a>) -> Result<ValueInfo<'a>> {
        let mut v = ValueInfo::default();
        for f in f.message()? {
            let f = f?;
            match f.number {
                1 => v.name = f.str()?,
                2 => {
                    for f in f.message()? {
                        let f = f?;
                        if f.number == 1 {
                            v.tensor_type(f)?;
                        }
                    }
                }
                _ => (),
            }
        }
        Ok(v)
    }

    fn tensor_type(&mut self, f: Field<'a>) -> Result<()> {
        for f in f.message()? {
            let f = f?;
            match f.number {
                1 => self.dtype = f.int()?,
                2 => {
                    let shape = self.shape.get_or_insert_with(Vec::new);
                    for f in f.message()? {
                        let f = f?;
                        if f.number != 1 {
                            continue;
                        }
                        let (mut value, mut name) = (None, "");
                        for f in f.message()? {
                            let f = f?;
                            match f.number {
                                1 => value = Some(f.int()?),
                                2 => name = f.str()?,
                                _ => (),
                            }
                        }
                        shape.push(match value {
                            Some(v) if v >= 0 => Size::Known(v),
                            _ => Size::Named(name),
                        });
                    }
                }
                _ => (),
            }
        }
        Ok(())
    }
}

impl<'a> Tensor<'a> {
    fn parse(f: Field<'a>) -> Result<Tensor<'a>> {
        let mut t = Tensor::default();
        for f in f.message()? {
            let f = f?;
            match f.number {
                1 => f.ints(&mut t.dims)?,
                2 => t.dtype = f.int()?,
                4 => f.floats(&mut t.floats)?,
                7 => f.ints(&mut t.ints)?,
                8 => t.name = f.str()?,
                9 => t.raw = Some(f.bytes()?),
                10 => f.doubles(&mut t.doubles)?,
                13 => t.external = true,
                14 => t.external |= f.int()? == 1,
                _ => (),
            }
        }
        Ok(t)
    }

    /// Checks that there are `n` elements, as the shape says, so that a
    /// tensor without data cannot ask for memory.
    fn expect(&self, n: usize) -> Result<()> {
        let mut want = 1u64;
        for d in &self.dims {
            want = match u64::try_from(*d).ok().and_then(|d| want.checked_mul(d)) {
                Some(n) if n <= 1 << 40 => n,
                _ => bail!(BadSource, "tensor {:?} is {:?}", self.name, self.dims),
            };
        }
        if self.external {
            bail!(BadSource, "tensor {:?} is in another file", self.name);
        }
        if want != n as u64 {
            bail!(
                BadSource,
                "tensor {:?} of {want} elements has {n}",
                self.name
            );
        }
        Ok(())
    }

    /// The values of a float or double tensor.
    pub fn floats(&self) -> Result<Vec<f64>> {
        let v = match (self.dtype, self.raw) {
            (FLOAT, Some(b)) if b.len() % 4 == 0 => b
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(arr(c, 0)).into())
                .collect(),
            (DOUBLE, Some(b)) if b.len() % 8 == 0 => b
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(arr(c, 0)))
                .collect(),
            (FLOAT, None) => self.floats.iter().map(|v| f64::from(*v)).collect(),
            (DOUBLE, None) => self.doubles.clone(),
            _ => bail!(
                BadSource,
                "tensor {:?} is of data type {}, or cut short, where float is needed",
                self.name,
                self.dtype
            ),
        };
        self.expect(v.len())?;
        Ok(v)
    }

    /// The bytes of the tensor in f32, to which doubles are rounded.
    pub fn f32_bytes(&self) -> Result<Cow<'a, [u8]>> {
        match self.raw {
            Some(b) if self.dtype == FLOAT && b.len() % 4 == 0 => {
                self.expect(b.len() / 4)?;
                Ok(Cow::Borrowed(b))
            }
            _ => Ok(Cow::Owned(f32_bytes(&self.floats()?))),
        }
    }

    /// The values of an int64 tensor.
    pub fn ints(&self) -> Result<Cow<'_, [i64]>> {
        let v = match self.raw {
            _ if self.dtype != INT64 => {
                bail!(BadSource, "tensor {:?} is not of int64", self.name)
            }
            Some(b) if b.len() % 8 == 0 => {
                let all = b.chunks_exact(8).map(|c| i64::from_le_bytes(arr(c, 0)));
                Cow::Owned(all.collect())
            }
            Some(_) => bail!(BadSource, "tensor {:?} is cut short", self.name),
            None => Cow::Borrowed(&*self.ints),
        };
        self.expect(v.len())?;
        Ok(v)
    }

    /// The value of a bool scalar, which must be stored raw.
    pub fn bool(&self) -> Option<bool> {
        let raw = self.raw.filter(|_| self.dtype == BOOL && !self.external)?;
        Some(raw.first().is_some_and(|b| *b != 0))
    }
}

/// Values as F32. Every NaN is the same one, as in Go: which bits a computed
/// NaN has depends on the CPU.
pub(super) fn f32_bytes(v: &[f64]) -> Vec<u8> {
    let bits = |x: &f64| match x.is_nan() {
        true => 0x7fc0_0000,
        false => (*x as f32).to_bits(),
    };
    v.iter().flat_map(|x| bits(x).to_le_bytes()).collect()
}
