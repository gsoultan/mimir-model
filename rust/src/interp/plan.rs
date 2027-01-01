//! Compiles a graph, for given sizes of its symbolic dimensions, into a
//! flat list of steps with every shape worked out and every value given a
//! place in memory.

use super::{fuse, Program};
use crate::error::{bail, Result};
use crate::graph::{Attr, AttrValue, Ints, Op, Opcode, Value};
use crate::kernels::attention::Attention;
use crate::kernels::composite::{Conv, Linear};
use crate::kernels::conv::{Fast, With};
use crate::kernels::map::Map;
use crate::kernels::{broadcast, eval, transformer};
use crate::tensor::{tensor_size, Dims, TensorMut, TensorRef};
use crate::DType;
use std::borrow::Cow;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

/// Subgraphs and composites may nest this deep.
const MAX_DEPTH: usize = 64;

/// A constant result of at most this many bytes is computed once, when the
/// plan is made.
const FOLD_BYTES: usize = 1 << 16;

/// The bytes of constants a plan may hold.
const MAX_CONST_BYTES: usize = 1 << 26;

/// Ops and steps a plan may have beyond a multiple of the graph's own size:
/// composites that call composites could otherwise ask for any number.
const SPARE_STEPS: usize = 1 << 18;

/// The buffer behind a tensor.
pub(super) type StorageId = usize;

/// A value of a plan: a typed, shaped view of a storage.
#[derive(Clone, Copy, Debug)]
pub(super) struct T {
    pub(super) st: StorageId,
    pub(super) dtype: DType,
    pub(super) shape: Dims,
}

impl T {
    pub(super) fn rank(&self) -> usize {
        self.shape.len()
    }

    /// The size of axis `i`.
    pub(super) fn dim(&self, i: usize) -> usize {
        self.shape.get(i).copied().unwrap_or(1)
    }

    /// Such as `f32[2, 3]`.
    pub(super) fn describe(&self) -> String {
        format!("{}{:?}", self.dtype.name(), &*self.shape)
    }
}

/// Where a storage's bytes are during a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Place {
    /// Not decided yet; every storage has a place once the plan is made.
    Unplaced,
    /// A buffer of the session.
    Buf(usize),
    /// An input of the main graph.
    Input(usize),
    /// A weight or constant of the file.
    Fixed(usize),
    /// The value a variable has when the run starts.
    Var(usize),
    /// A constant of the plan, from this offset.
    Const(usize),
}

#[derive(Debug)]
pub(super) struct Storage {
    pub(super) place: Place,
    pub(super) bytes: usize,
    /// The block of steps that computes it; 0 when none does.
    block: usize,
    /// Never gives its buffer up, because it is read after the last step
    /// that names it.
    keep: bool,
    /// Has a buffer of exactly its size that nothing else uses, so that it
    /// can be exchanged with another.
    dedicated: bool,
}

impl Storage {
    /// The bytes, unless it is an input: a run's buffers and variables are
    /// given.
    pub(super) fn data<'d>(
        &self,
        prog: &'d Program<'_>,
        plan: &'d Plan,
        bufs: &'d [Vec<u8>],
        vars: &'d [Vec<u8>],
    ) -> Option<&'d [u8]> {
        match self.place {
            Place::Buf(b) => bufs.get(b)?.get(..self.bytes),
            Place::Fixed(i) => prog.fixed.get(i).map(|f| f.data),
            Place::Var(i) => vars.get(i).map(|v| v.as_slice()),
            Place::Const(at) => plan.consts.get(at..at + self.bytes),
            Place::Input(_) | Place::Unplaced => None,
        }
    }
}

/// A buffer a session needs for a plan.
#[derive(Debug)]
pub(super) struct BufSpec {
    pub(super) len: usize,
    /// Must be exactly `len` long rather than at least.
    pub(super) exact: bool,
}

/// An attribute of a primitive.
#[derive(Debug)]
pub(super) struct PlanAttr {
    key: Cow<'static, str>,
    value: PlanValue,
}

#[derive(Debug)]
enum PlanValue {
    /// A value with nothing borrowed.
    Plain(AttrValue<'static>),
    Text(Box<str>),
    Ints(Box<[u8]>),
}

impl PlanAttr {
    pub(super) fn attr(&self) -> Attr<'_> {
        Attr {
            key: &self.key,
            value: match &self.value {
                PlanValue::Plain(v) => *v,
                PlanValue::Text(s) => AttrValue::String(s),
                PlanValue::Ints(b) => AttrValue::Ints(Ints::from_le_bytes(b)),
            },
        }
    }

    /// An attribute of an op of the graph.
    fn of(a: &Attr<'_>) -> PlanAttr {
        PlanAttr {
            key: Cow::Owned(a.key.to_string()),
            value: match a.value {
                AttrValue::Int(v) => PlanValue::Plain(AttrValue::Int(v)),
                AttrValue::Float(v) => PlanValue::Plain(AttrValue::Float(v)),
                AttrValue::DType(v) => PlanValue::Plain(AttrValue::DType(v)),
                AttrValue::Subgraph(v) => PlanValue::Plain(AttrValue::Subgraph(v)),
                AttrValue::String(s) => PlanValue::Text(s.into()),
                AttrValue::Ints(v) => {
                    PlanValue::Ints(v.iter().flat_map(|x| x.to_le_bytes()).collect())
                }
            },
        }
    }

    pub(super) fn plain(key: &'static str, value: AttrValue<'static>) -> PlanAttr {
        PlanAttr {
            key: Cow::Borrowed(key),
            value: PlanValue::Plain(value),
        }
    }

    pub(super) fn ints(key: &'static str, v: impl IntoIterator<Item = usize>) -> PlanAttr {
        let bytes = v.into_iter().flat_map(|x| (x as i64).to_le_bytes());
        PlanAttr {
            key: Cow::Borrowed(key),
            value: PlanValue::Ints(bytes.collect()),
        }
    }
}

/// What a step does.
#[derive(Debug)]
pub(super) enum Work {
    /// One of the 33 primitives.
    Prim(Opcode, Vec<PlanAttr>),
    /// `scatter` along an axis into a variable that nothing reads any more:
    /// changes its value where it is. The output is what [`renew`] needs to
    /// change it back if a later step fails.
    ///
    /// [`renew`]: crate::kernels::renew
    Renew {
        var: usize,
        axis: usize,
    },
    /// Copies the input's bytes.
    Copy,
    /// Whether it may be within the tolerance of `matmul.v1`.
    Matmul {
        close: bool,
    },
    Linear(Linear),
    /// Fast paths of whole composites.
    Attention(Attention),
    Gated(transformer::Gate),
    RmsNorm {
        n: usize,
        epsilon: f64,
    },
    /// Takes x, and the cos and sin of the angles.
    Rope(transformer::Rope),
    /// Decodes the rows of a quantized table that the ids name.
    DecodeRows,
    Conv(Conv),
    /// The fast path, and elementwise operations on its output: each takes
    /// one of the inputs after the first two.
    FastConv(Box<Fast>, Vec<(Opcode, With)>),
    /// Elementwise primitives one after another.
    Map(Arc<Map>),
    Cumsum {
        axis: usize,
        exclusive: bool,
        reverse: bool,
    },
    /// Outputs the sorted elements, when it has two outputs, and indices.
    Sort {
        axis: usize,
        k: usize,
        descending: bool,
    },
    Causal,
    DivideFreqs(Vec<f64>),
    While(Box<Loop>),
    If(Box<Branches>),
}

#[derive(Debug)]
pub(super) struct Loop {
    /// The loop's state, which holds its result at the end.
    pub(super) state: Vec<T>,
    pub(super) cond: Vec<Step>,
    pub(super) test: T,
    pub(super) body: Vec<Step>,
    /// The state the body computes, to exchange with `state`.
    pub(super) next: Vec<T>,
}

#[derive(Debug)]
pub(super) struct Branches {
    pub(super) then: Vec<Step>,
    pub(super) other: Vec<Step>,
}

#[derive(Debug)]
pub(super) struct Step {
    pub(super) work: Work,
    pub(super) inputs: Vec<T>,
    pub(super) outputs: Vec<T>,
}

/// A graph compiled for one binding of its symbolic dimensions.
#[derive(Debug)]
pub(super) struct Plan {
    /// The size bound to each symbolic dimension.
    pub(super) sym: Vec<Option<usize>>,
    pub(super) steps: Vec<Step>,
    pub(super) storages: Vec<Storage>,
    pub(super) bufs: Vec<BufSpec>,
    /// The bytes of all buffers together.
    pub(super) bytes: usize,
    pub(super) consts: Vec<u8>,
    /// The main graph's outputs, each in a buffer.
    pub(super) outputs: Vec<T>,
    /// Variables and their new values, each in a dedicated buffer.
    pub(super) updates: Vec<(usize, T)>,
}

/// Builds a plan. Methods that add an operation return its result.
pub(super) struct Builder<'p, 'a> {
    pub(super) prog: &'p Program<'a>,
    sym: &'p [Option<usize>],
    /// The tensor each value of the graph has at this point of the walk.
    vals: Vec<Option<T>>,
    storages: Vec<Storage>,
    consts: Vec<u8>,
    /// The steps of the block being built, and its number.
    steps: Vec<Step>,
    pub(super) block: usize,
    blocks: usize,
    /// How many more ops and steps the plan may take.
    left: usize,
    /// The cos and sin that `rope` fast paths of a block have computed.
    pub(super) turns: Vec<Turns>,
}

/// The cos and sin of the angles of some positions, to be used again.
#[derive(Debug)]
pub(super) struct Turns {
    pub(super) block: usize,
    pub(super) positions: StorageId,
    pub(super) freqs: Vec<f64>,
    pub(super) scale: f64,
    pub(super) made: [T; 2],
}

pub(super) fn build(prog: &Program<'_>, sym: &[Option<usize>]) -> Result<Plan> {
    let g = &prog.graph;
    let ops: usize = g.subgraphs().map(|s| s.num_ops()).sum();
    let mut b = Builder {
        prog,
        sym,
        vals: vec![None; g.num_values()],
        storages: Vec::new(),
        consts: Vec::new(),
        steps: Vec::new(),
        block: 1,
        blocks: 1,
        left: ops.saturating_mul(64).saturating_add(SPARE_STEPS),
        turns: Vec::new(),
    };
    let Some(main) = g.main() else {
        bail!(BadGraph, "no main graph");
    };
    for (i, w) in prog.fixed.iter().enumerate() {
        b.place(w.value, w.dtype, w.shape, Place::Fixed(i))?;
    }
    for (i, v) in prog.vars.iter().enumerate() {
        b.place(v.value, v.dtype, v.shape, Place::Var(i))?;
    }
    for (i, id) in main.inputs().iter().enumerate() {
        if let Some(v) = g.value(id as usize) {
            let shape = b.shape(&v)?;
            b.place(id as usize, v.dtype, shape, Place::Input(i))?;
        }
    }
    b.subgraph(0, 0)?;

    // Results are read after the last step, so they keep their buffers.
    let mut outputs = Vec::new();
    for id in main.outputs().iter() {
        let mut t = b.value(id)?;
        if !b.is_computed(&t) {
            t = b.copy(t)?;
        }
        if let Some(s) = b.storages.get_mut(t.st) {
            s.keep = true;
        }
        outputs.push(t);
    }
    // A variable's new value is exchanged with its old one, so nothing else
    // may share it.
    let mut taken: HashSet<StorageId> = outputs.iter().map(|t| t.st).collect();
    let mut updates = Vec::new();
    for u in g.updates() {
        let mut t = b.value(u.value)?;
        let var = u.variable as usize;
        if let Some(v) = g.value(var) {
            b.check(&v, &t)?;
        }
        let Ok(var) = prog.vars.binary_search_by_key(&var, |x| x.value) else {
            bail!(BadGraph, "value {var} is not a variable");
        };
        if !b.is_computed(&t) || !taken.insert(t.st) {
            t = b.copy(t)?;
        }
        b.dedicate(&t);
        updates.push((var, t));
    }

    if prog.fast {
        let mut steps = std::mem::take(&mut b.steps);
        let kept = |st| {
            b.storages
                .get(st)
                .is_none_or(|s: &Storage| s.keep || s.dedicated)
        };
        fuse::fuse(&mut steps, &kept, &|t| b.known(t));
        b.steps = steps;
    }
    b.renew(&mut updates)?;
    let steps = std::mem::take(&mut b.steps);
    let mut places = Assign {
        storages: &mut b.storages,
        bufs: Vec::new(),
        free: BTreeSet::new(),
    };
    places.block(&steps);
    let bufs = places.bufs;
    Ok(Plan {
        sym: sym.to_vec(),
        steps,
        storages: b.storages,
        bytes: bufs.iter().fold(0, |a, b| a.saturating_add(b.len)),
        bufs,
        consts: b.consts,
        outputs,
        updates,
    })
}

impl Builder<'_, '_> {
    /// Takes `n` from the plan's allowance of ops and steps.
    fn spend(&mut self, n: usize) -> Result<()> {
        match self.left.checked_sub(n) {
            Some(left) => self.left = left,
            None => bail!(OverBudget, "the graph unrolls into too many steps"),
        }
        Ok(())
    }

    /// The declared shape of a value with this plan's sizes.
    fn shape(&self, v: &Value<'_>) -> Result<Dims> {
        let mut s = Dims::default();
        for d in v.shape.dims() {
            let n = match d.sym_index() {
                None => usize::try_from(d.0).ok(),
                Some(i) => match self.sym.get(i) {
                    Some(Some(n)) => Some(*n),
                    _ => bail!(
                        InvalidOp,
                        "{:?} has a symbolic dimension that no input binds",
                        v.name
                    ),
                },
            };
            match n {
                Some(n) => s.push(n)?,
                None => bail!(Overflow, "{:?} has a dimension of {}", v.name, d.0),
            }
        }
        Ok(s)
    }

    /// Checks a tensor against the declared type of a value.
    fn check(&self, v: &Value<'_>, t: &T) -> Result<()> {
        let want = self.shape(v)?;
        if t.dtype != v.dtype || *t.shape != *want {
            bail!(
                InvalidOp,
                "{:?} is {}, declared {}{:?}",
                v.name,
                t.describe(),
                v.dtype.name(),
                &*want
            );
        }
        Ok(())
    }

    /// Gives a value that is there before the run its storage.
    fn place(&mut self, id: usize, dtype: DType, shape: Dims, place: Place) -> Result<()> {
        let st = self.storage(dtype, &shape, place)?;
        if let Some(slot) = self.vals.get_mut(id) {
            *slot = Some(T { st, dtype, shape });
        }
        Ok(())
    }

    fn storage(&mut self, dtype: DType, shape: &[usize], place: Place) -> Result<StorageId> {
        self.storages.push(Storage {
            place,
            bytes: tensor_size(dtype, shape)?,
            block: if place == Place::Unplaced {
                self.block
            } else {
                0
            },
            keep: false,
            dedicated: false,
        });
        Ok(self.storages.len() - 1)
    }

    /// A new tensor for a step of the current block to compute.
    pub(super) fn fresh(&mut self, dtype: DType, shape: &[usize]) -> Result<T> {
        Ok(T {
            st: self.storage(dtype, shape, Place::Unplaced)?,
            dtype,
            shape: Dims::new(shape)?,
        })
    }

    /// Finds the variables whose new value is the old one with some slices
    /// replaced, as a cache's is, and which nothing reads afterwards. They
    /// are changed in place rather than copied, and leave `updates`.
    fn renew(&mut self, updates: &mut Vec<(usize, T)>) -> Result<()> {
        let mut steps = std::mem::take(&mut self.steps);
        let (mut made, mut last) = (HashMap::new(), HashMap::new());
        for (i, s) in steps.iter().enumerate() {
            s.outputs.iter().for_each(|t| {
                made.insert(t.st, i);
            });
            visit(s, &mut |st| {
                last.insert(st, i);
            });
        }
        let mut copied = Vec::with_capacity(updates.len());
        for (var, new) in updates.drain(..) {
            let at = made.get(&new.st).copied();
            let step = at.and_then(|i| steps.get_mut(i));
            let Some((step, axis)) = step.and_then(|s| {
                let axis = slices(s)?;
                Some((s, axis))
            }) else {
                copied.push((var, new));
                continue;
            };
            let old = |t: &T| self.storages.get(t.st).map(|s| s.place) == Some(Place::Var(var));
            let first = step.inputs.first().filter(|t| old(t));
            let ok = first.is_some_and(|t| last.get(&t.st).copied() == at);
            if !ok || step.inputs.iter().skip(1).any(old) {
                copied.push((var, new));
                continue;
            }
            let bytes = step.inputs.iter().skip(1).try_fold(0usize, |n, t| {
                n.checked_add(tensor_size(t.dtype, &t.shape).ok()?)
            });
            let undo = self.fresh(DType::U8, &[bytes.unwrap_or(usize::MAX)])?;
            if let Some(s) = self.storages.get_mut(undo.st) {
                s.keep = true;
            }
            if let Some(s) = self.storages.get_mut(new.st) {
                s.place = Place::Var(var);
            }
            step.work = Work::Renew { var, axis };
            step.outputs = vec![undo];
        }
        *updates = copied;
        self.steps = steps;
        Ok(())
    }

    /// Whether a step of the plan computes the tensor.
    fn is_computed(&self, t: &T) -> bool {
        self.storages
            .get(t.st)
            .is_some_and(|s| s.place == Place::Unplaced)
    }

    fn dedicate(&mut self, t: &T) {
        if let Some(s) = self.storages.get_mut(t.st) {
            s.dedicated = true;
        }
    }

    fn value(&self, id: u32) -> Result<T> {
        match self.vals.get(id as usize) {
            Some(Some(t)) => Ok(*t),
            _ => bail!(BadGraph, "value {id} is not available"),
        }
    }

    /// The bytes of a tensor that is known when the plan is made.
    fn known(&self, t: &T) -> Option<&[u8]> {
        let s = self.storages.get(t.st)?;
        match s.place {
            Place::Const(at) => self.consts.get(at..at + s.bytes),
            _ => None,
        }
    }

    /// Adds a step with one result.
    pub(super) fn step(
        &mut self,
        work: Work,
        inputs: &[T],
        dtype: DType,
        shape: &[usize],
    ) -> Result<T> {
        let t = self.fresh(dtype, shape)?;
        self.push(work, inputs, &[t])?;
        Ok(t)
    }

    pub(super) fn push(&mut self, work: Work, inputs: &[T], outputs: &[T]) -> Result<()> {
        self.spend(1)?;
        self.steps.push(Step {
            work,
            inputs: inputs.to_vec(),
            outputs: outputs.to_vec(),
        });
        Ok(())
    }

    fn copy(&mut self, t: T) -> Result<T> {
        self.step(Work::Copy, &[t], t.dtype, &t.shape)
    }

    /// A constant with the given bytes.
    pub(super) fn constant(&mut self, dtype: DType, shape: &[usize], data: &[u8]) -> Result<T> {
        if data.len() > MAX_CONST_BYTES - self.consts.len().min(MAX_CONST_BYTES) {
            bail!(OverBudget, "the graph has too many constants");
        }
        let at = self.consts.len();
        let st = self.storage(dtype, shape, Place::Const(at))?;
        self.consts.extend_from_slice(data);
        Ok(T {
            st,
            dtype,
            shape: Dims::new(shape)?,
        })
    }

    /// Adds a primitive, or computes it now when it is a small constant.
    pub(super) fn prim(
        &mut self,
        op: Opcode,
        attrs: Vec<PlanAttr>,
        inputs: &[T],
        dtype: DType,
        shape: &[usize],
    ) -> Result<T> {
        let size = tensor_size(dtype, shape)?;
        if size <= FOLD_BYTES && self.consts.len() < MAX_CONST_BYTES - FOLD_BYTES {
            let known: Option<Vec<_>> = inputs
                .iter()
                .map(|t| {
                    Some(TensorRef {
                        dtype: t.dtype,
                        shape: &t.shape,
                        data: self.known(t)?,
                    })
                })
                .collect();
            if let Some(inputs) = known {
                let mut data = vec![0; size];
                let mut out = TensorMut {
                    dtype,
                    shape,
                    data: &mut data,
                };
                eval(op, attrs.iter().map(|a| a.attr()), &inputs, &mut out)?;
                self.spend(1)?;
                return self.constant(dtype, shape, &data);
            }
        }
        self.step(Work::Prim(op, attrs), inputs, dtype, shape)
    }

    /// Adds the ops of subgraph `si`, whose inputs have their tensors.
    fn subgraph(&mut self, si: usize, depth: usize) -> Result<()> {
        if depth > MAX_DEPTH {
            bail!(OverBudget, "subgraphs nest more than {MAX_DEPTH} deep");
        }
        let prog = self.prog;
        let Some(sg) = prog.graph.subgraph(si) else {
            bail!(BadGraph, "subgraph {si} does not exist");
        };
        for (i, op) in sg.ops().enumerate() {
            self.spend(1)?;
            self.op(&op, depth)
                .map_err(|e| e.context(format_args!("subgraph {si} op {i} ({})", op.opcode())))?;
        }
        Ok(())
    }

    fn op(&mut self, op: &Op<'_>, depth: usize) -> Result<()> {
        let prog = self.prog;
        let mut inputs = Vec::with_capacity(op.inputs().len());
        for id in op.inputs().iter() {
            inputs.push(self.value(id)?);
        }
        let mut declared = Vec::with_capacity(op.outputs().len());
        for id in op.outputs().iter() {
            let Some(v) = prog.graph.value(id as usize) else {
                bail!(BadGraph, "value {id} does not exist");
            };
            declared.push((v, self.shape(&v)?));
        }
        let outputs = match op.opcode() {
            Opcode::WHILE => self.while_loop(op, &inputs, depth)?,
            Opcode::IF => self.branch(op, &inputs, depth)?,
            Opcode::CALL => {
                let types: Vec<_> = declared.iter().map(|(v, s)| (v.dtype, *s)).collect();
                self.call(op, &inputs, &types, depth)?
            }
            opcode => {
                let [(v, shape)] = declared.as_slice() else {
                    bail!(InvalidOp, "a primitive has exactly one output");
                };
                let attrs: Vec<_> = op.attrs().map(|a| PlanAttr::of(&a)).collect();
                vec![match (opcode, inputs.as_slice()) {
                    (Opcode::RESHAPE, [x]) => {
                        check_reshape(&attrs, x, v.dtype, shape)?;
                        T {
                            shape: *shape,
                            ..*x
                        }
                    }
                    _ => self.prim(opcode, attrs, &inputs, v.dtype, shape)?,
                }]
            }
        };
        if outputs.len() != declared.len() {
            bail!(
                InvalidOp,
                "{} results for {} outputs",
                outputs.len(),
                declared.len()
            );
        }
        for ((id, (v, _)), t) in op.outputs().iter().zip(&declared).zip(outputs) {
            self.check(v, &t)?;
            if let Some(slot) = self.vals.get_mut(id as usize) {
                *slot = Some(t);
            }
        }
        Ok(())
    }

    /// Adds subgraph `si` with the given inputs and returns its outputs.
    fn inline(&mut self, si: usize, inputs: &[T], depth: usize) -> Result<Vec<T>> {
        let prog = self.prog;
        let Some(sg) = prog.graph.subgraph(si) else {
            bail!(BadGraph, "subgraph {si} does not exist");
        };
        if sg.inputs().len() != inputs.len() {
            bail!(
                InvalidOp,
                "subgraph {si} takes {} inputs, got {}",
                sg.inputs().len(),
                inputs.len()
            );
        }
        for (id, t) in sg.inputs().iter().zip(inputs) {
            if let Some(v) = prog.graph.value(id as usize) {
                self.check(&v, t)?;
            }
            if let Some(slot) = self.vals.get_mut(id as usize) {
                *slot = Some(*t);
            }
        }
        self.subgraph(si, depth + 1)?;
        sg.outputs().iter().map(|id| self.value(id)).collect()
    }

    /// Runs `f` to build a block of its own, and returns its steps too.
    fn nested<R>(&mut self, f: impl FnOnce(&mut Self) -> Result<R>) -> Result<(Vec<Step>, R)> {
        let outer = std::mem::take(&mut self.steps);
        let outer_block = self.block;
        self.blocks += 1;
        self.block = self.blocks;
        let r = f(self);
        self.block = outer_block;
        Ok((std::mem::replace(&mut self.steps, outer), r?))
    }

    fn while_loop(&mut self, op: &Op<'_>, inputs: &[T], depth: usize) -> Result<Vec<T>> {
        let (cond, body) = subgraphs(op, "cond", "body")?;
        let mut state = Vec::with_capacity(inputs.len());
        for t in inputs {
            let s = self.copy(*t)?;
            self.dedicate(&s);
            state.push(s);
        }
        let (cond, test) = self.nested(|b| match b.inline(cond, &state, depth)?.as_slice() {
            [t] => {
                check_test(t)?;
                Ok(*t)
            }
            _ => bail!(InvalidOp, "a condition has one output"),
        })?;
        if let Some(s) = self.storages.get_mut(test.st) {
            s.keep = true;
        }
        let (body, next) = self.nested(|b| {
            let mut next = Vec::with_capacity(state.len());
            let mut taken = HashSet::new();
            let made = b.inline(body, &state, depth)?;
            if made.len() != state.len() {
                bail!(
                    InvalidOp,
                    "the body gives {} values, the loop has {}",
                    made.len(),
                    state.len()
                );
            }
            for (t, s) in made.iter().zip(&state) {
                if t.dtype != s.dtype || *t.shape != *s.shape {
                    bail!(
                        InvalidOp,
                        "the body gives {} for a value of {}",
                        t.describe(),
                        s.describe()
                    );
                }
                // The new state is exchanged with the old, so it must be the
                // body's own, and each value apart from the others.
                let own = b.is_computed(t)
                    && b.storages.get(t.st).is_some_and(|s| s.block == b.block)
                    && taken.insert(t.st);
                let t = if own { *t } else { b.copy(*t)? };
                b.dedicate(&t);
                next.push(t);
            }
            Ok(next)
        })?;
        let work = Work::While(Box::new(Loop {
            state: state.clone(),
            cond,
            test,
            body,
            next,
        }));
        self.push(work, &[], &[])?;
        Ok(state)
    }

    fn branch(&mut self, op: &Op<'_>, inputs: &[T], depth: usize) -> Result<Vec<T>> {
        let (then, other) = subgraphs(op, "then", "else")?;
        let Some((test, inputs)) = inputs.split_first() else {
            bail!(InvalidOp, "if takes a predicate");
        };
        check_test(test)?;
        let (mut then, a) = self.nested(|b| b.inline(then, inputs, depth))?;
        let (mut other, c) = self.nested(|b| b.inline(other, inputs, depth))?;
        if a.len() != c.len() {
            bail!(
                InvalidOp,
                "the branches give {} and {} values",
                a.len(),
                c.len()
            );
        }
        let mut outputs = Vec::with_capacity(a.len());
        for (x, y) in a.iter().zip(&c) {
            if x.dtype != y.dtype || *x.shape != *y.shape {
                bail!(
                    InvalidOp,
                    "the branches give {} and {}",
                    x.describe(),
                    y.describe()
                );
            }
            let out = self.fresh(x.dtype, &x.shape)?;
            for (steps, from) in [(&mut then, x), (&mut other, y)] {
                self.spend(1)?;
                steps.push(Step {
                    work: Work::Copy,
                    inputs: vec![*from],
                    outputs: vec![out],
                });
            }
            outputs.push(out);
        }
        let work = Work::If(Box::new(Branches { then, other }));
        self.push(work, &[*test], &outputs)?;
        Ok(outputs)
    }

    fn call(
        &mut self,
        op: &Op<'_>,
        inputs: &[T],
        declared: &[(DType, Dims)],
        depth: usize,
    ) -> Result<Vec<T>> {
        let (Some(AttrValue::String(name)), Some(AttrValue::Int(version))) =
            (op.attr("name"), op.attr("version"))
        else {
            bail!(InvalidOp, "call needs a string name and an int version");
        };
        let local = u32::try_from(version)
            .ok()
            .and_then(|v| self.prog.composites.get(&(name, v)).copied());
        if let Some(si) = local {
            return self.inline(si as usize, inputs, depth);
        }
        let attrs: Vec<_> = op
            .attrs()
            .filter(|a| a.key != "name" && a.key != "version")
            .collect();
        self.composite(name, version, &attrs, inputs, declared)
            .map_err(|e| e.context(format_args!("{name}.v{version}")))
    }

    /// The result type of a binary operation, by broadcasting.
    pub(super) fn bin(&mut self, op: Opcode, x: T, y: T) -> Result<T> {
        let shape = broadcast(op, &[&x.shape, &y.shape])?;
        let to = match op {
            Opcode::CMPLT | Opcode::CMPEQ => DType::BOOL,
            _ => x.dtype,
        };
        self.prim(op, Vec::new(), &[x, y], to, &shape)
    }
}

fn subgraphs(op: &Op<'_>, a: &str, b: &str) -> Result<(usize, usize)> {
    match (op.attr(a), op.attr(b), op.num_attrs()) {
        (Some(AttrValue::Subgraph(x)), Some(AttrValue::Subgraph(y)), 2) => {
            Ok((x as usize, y as usize))
        }
        _ => bail!(InvalidOp, "takes exactly the attributes {a} and {b}"),
    }
}

fn check_test(t: &T) -> Result<()> {
    if t.dtype != DType::BOOL || t.rank() != 0 {
        bail!(
            InvalidOp,
            "condition is {}, want a bool scalar",
            t.describe()
        );
    }
    Ok(())
}

/// The rules of `reshape` (spec/primitives.md section 5.25). It has no step:
/// its result is the same bytes.
fn check_reshape(attrs: &[PlanAttr], x: &T, dtype: DType, shape: &[usize]) -> Result<()> {
    let target = match attrs {
        [a] => match a.attr() {
            Attr {
                key: "shape",
                value: AttrValue::Ints(v),
            } => v,
            _ => bail!(InvalidOp, "takes an ints attribute \"shape\""),
        },
        _ => bail!(InvalidOp, "takes exactly the attribute \"shape\""),
    };
    if x.dtype.is_block() {
        bail!(
            InvalidOp,
            "block dtype {} is not valid here",
            x.dtype.name()
        );
    }
    let fits = |(d, &n): (i64, &usize)| d == -1 || usize::try_from(d) == Ok(n);
    if target.len() != shape.len() || !target.iter().zip(shape).all(fits) {
        bail!(InvalidOp, "attribute {target:?} does not match {shape:?}");
    }
    if x.dtype != dtype || tensor_size(x.dtype, &x.shape)? != tensor_size(dtype, shape)? {
        bail!(
            InvalidOp,
            "cannot reshape {} to {}{shape:?}",
            x.describe(),
            dtype.name()
        );
    }
    Ok(())
}

/// Gives storages their buffers: a buffer is used again once the last step
/// that names its storage has run.
struct Assign<'s> {
    storages: &'s mut [Storage],
    bufs: Vec<BufSpec>,
    /// Buffers nothing is using, by size.
    free: BTreeSet<(usize, usize)>,
}

/// The axis of a `scatter` that is sure to succeed; `None` for other steps.
fn slices(s: &Step) -> Option<usize> {
    let (Work::Prim(Opcode::SCATTER, attrs), [data, ind, upd], [out]) =
        (&s.work, s.inputs.as_slice(), s.outputs.as_slice())
    else {
        return None;
    };
    let [axis] = attrs.as_slice() else {
        return None;
    };
    let Attr {
        key: "axis",
        value: AttrValue::Int(axis),
    } = axis.attr()
    else {
        return None;
    };
    let axis = usize::try_from(axis).ok().filter(|a| *a < data.rank())?;
    let (before, after) = (data.shape.get(..axis)?, data.shape.get(axis + 1..)?);
    let ok = matches!(ind.dtype, DType::I32 | DType::I64)
        && upd.dtype == data.dtype
        && upd
            .shape
            .iter()
            .eq(before.iter().chain(&*ind.shape).chain(after))
        && out.dtype == data.dtype
        && *out.shape == *data.shape;
    ok.then_some(axis)
}

/// Calls `f` with every storage a step names, those of the steps inside it
/// included.
pub(super) fn visit(s: &Step, f: &mut impl FnMut(StorageId)) {
    let mut all = |ts: &[T]| ts.iter().for_each(|t| f(t.st));
    all(&s.inputs);
    all(&s.outputs);
    match &s.work {
        Work::While(l) => {
            all(&l.state);
            all(&l.next);
            all(std::slice::from_ref(&l.test));
            l.cond.iter().chain(&l.body).for_each(|s| visit(s, f));
        }
        Work::If(b) => b.then.iter().chain(&b.other).for_each(|s| visit(s, f)),
        _ => {}
    }
}

impl Assign<'_> {
    /// A buffer for `bytes`; one that is not given back if `keep`.
    fn take(&mut self, bytes: usize, exact: bool, keep: bool) -> usize {
        if !exact {
            // The smallest that is large enough, or else the largest, grown.
            // A buffer that is kept is no larger than it has to be: the undo
            // of a cache would otherwise hold a buffer of the largest step,
            // in every layer.
            let large = self.free.range((bytes, 0)..).next();
            let small = self.free.range(..=(bytes, usize::MAX)).next_back();
            let found = match keep {
                true => small,
                false => large.or(small),
            };
            if let Some(key) = found.copied() {
                self.free.remove(&key);
                if let Some(b) = self.bufs.get_mut(key.1) {
                    b.len = b.len.max(bytes);
                }
                return key.1;
            }
        }
        self.bufs.push(BufSpec { len: bytes, exact });
        self.bufs.len() - 1
    }

    fn block(&mut self, steps: &[Step]) {
        let mut last = HashMap::new();
        for (i, s) in steps.iter().enumerate() {
            visit(s, &mut |st| {
                last.insert(st, i);
            });
        }
        // What this block computes, and so may let go of.
        let mut own: HashMap<usize, Vec<(StorageId, usize)>> = HashMap::new();
        for (i, s) in steps.iter().enumerate() {
            for t in &s.outputs {
                let Some(st) = self.storages.get(t.st) else {
                    continue;
                };
                if st.place != Place::Unplaced {
                    continue;
                }
                let (bytes, exact, keep) = (st.bytes, st.dedicated, st.keep || st.dedicated);
                let buf = self.take(bytes, exact, keep);
                if let Some(st) = self.storages.get_mut(t.st) {
                    st.place = Place::Buf(buf);
                }
                if !keep {
                    let end = last.get(&t.st).copied().unwrap_or(i);
                    own.entry(end).or_default().push((t.st, buf));
                }
            }
            match &s.work {
                Work::While(l) => {
                    self.block(&l.cond);
                    self.block(&l.body);
                }
                Work::If(b) => {
                    self.block(&b.then);
                    self.block(&b.other);
                }
                _ => {}
            }
            for (_, buf) in own.remove(&i).unwrap_or_default() {
                if let Some(b) = self.bufs.get(buf) {
                    self.free.insert((b.len, buf));
                }
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::File;

    /// The plan of a file of testdata, with every symbolic dimension 2.
    fn plan_of(name: &str) -> Plan {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let bytes = std::fs::read(path.join("../testdata").join(name)).unwrap();
        let program = Program::load(&File::parse(&bytes).unwrap()).unwrap();
        let program = program.fast_paths(true);
        let sym = vec![Some(2); program.graph.sym_dims().len()];
        build(&program, &sym).unwrap()
    }

    /// Pooling as importers write it, from slices, is one step, and so is a
    /// convolution with what follows it.
    #[test]
    fn pooling_is_one_step() {
        for (name, want) in [
            ("onnx/tiny-cnn.mim", [4, 1, 2]),
            ("pytorch/tiny-cnn.mim", [3, 1, 2]),
            ("pytorch/audio.mim", [2, 0, 1]),
        ] {
            let plan = plan_of(name);
            let work = plan.steps.iter().map(|s| format!("{:?}", s.work));
            let work: Vec<String> = work.filter(|w| w.starts_with("FastConv")).collect();
            let got = ["of: Products", "of: Most", "of: Sum"]
                .map(|of| work.iter().filter(|w| w.contains(of)).count());
            assert_eq!(got, want, "{name}");
            // Nothing is left of the slices of a picture.
            let slices = plan.steps.iter().filter(|s| {
                let picture = s.outputs.iter().all(|t| t.rank() == 4 && t.dim(3) > 1);
                picture && matches!(s.work, Work::Prim(Opcode::SHRINK, _))
            });
            assert_eq!(slices.count(), 0, "{name}");
        }
    }

    /// A value that stays to the end, such as the undo of a cache, holds no
    /// more memory than it needs.
    #[test]
    fn values_that_stay_hold_what_they_need() {
        let plan = plan_of("pytorch/tiny-llama-kv.mim");
        let kept = plan.storages.iter().filter(|s| s.keep);
        let sizes: Vec<_> = kept
            .map(|s| match s.place {
                Place::Buf(b) => (s.bytes, plan.bufs[b].len),
                _ => (0, 0),
            })
            .collect();
        assert!(sizes.len() > 4, "{sizes:?}");
        assert!(sizes.iter().all(|(need, has)| need == has), "{sizes:?}");
    }
}
