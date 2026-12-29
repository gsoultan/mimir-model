//! Runs graphs.
//!
//! A [`Program`] is a file's graph with its weights resolved. A [`Session`]
//! holds the variables and working memory of one sequence of runs, such as
//! one conversation with its key-value cache:
//!
//! ```
//! # use mim::graph::{Dim, OpBuf, SubgraphBuf, SymDimBuf, ValueBuf};
//! # use mim::{DType, File, GraphBuf, Opcode, SectionKind, ValueKind, Writer};
//! use mim::interp::Program;
//! use mim::TensorRef;
//! # let value = |name: &str, kind| ValueBuf {
//! #     name: name.into(),
//! #     dtype: DType::F32,
//! #     shape: vec![Dim(-1)],
//! #     kind,
//! #     tensor: 0,
//! #     zero_init: false,
//! # };
//! # let mut g = GraphBuf::new();
//! # g.sym_dims = vec![SymDimBuf { name: "n".into(), bound: -1 }];
//! # g.values = vec![value("x", ValueKind::Input), value("y", ValueKind::Output)];
//! # g.subgraphs = vec![SubgraphBuf {
//! #     inputs: vec![0],
//! #     outputs: vec![1],
//! #     ops: vec![OpBuf {
//! #         opcode: Opcode::ADD,
//! #         inputs: vec![0, 0],
//! #         outputs: vec![1],
//! #         attrs: vec![],
//! #     }],
//! # }];
//! # let section = g.encode()?;
//! # let mut w = Writer::new();
//! # w.add_section(SectionKind::GRAPH, true, &section)?;
//! # let bytes = w.to_vec()?;
//!
//! let program = Program::load(&File::parse(&bytes)?)?;
//! let mut session = program.session()?;
//! let x: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|v| v.to_le_bytes()).collect();
//! let out = session.run(&[("x", TensorRef::new(DType::F32, &[2], &x)?)])?;
//! let y = out.get("y").ok_or("no output y")?;
//! assert_eq!(y.shape, [2]);
//! assert_eq!(y.data, [2.0f32, 4.0].map(f32::to_le_bytes).concat());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The first run with given sizes of the symbolic dimensions compiles the
//! graph for them: shapes are worked out and checked, composites are
//! replaced by the steps of their bodies, and every value is given a place
//! in memory, which values that are not needed at the same time share. The
//! program keeps the result, so later runs with those sizes only compute,
//! and allocate nothing.
//!
//! Results are those of the canonical bodies of spec/stdlib.md on the
//! [kernels](crate::kernels), bit for bit, and the same on every platform.

mod fuse;
mod plan;
mod share;
mod stdlib;

use crate::error::{bail, Result};
use crate::graph::{Graph, Value, ValueKind};
use crate::kernels::{attention, composite, conv, eval, matrix, renew, transformer, unrenew};
use crate::simd::Level;
use crate::tensor::{tensor_size, Dims, TensorMut, TensorRef};
use crate::{DType, File};
use plan::{Place, Plan, Step, Work, T};
pub use share::Workers;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Instant;

/// The default bound on the iterations of each `while` op of a run, so that
/// a hostile or broken graph cannot hang the caller.
pub const DEFAULT_MAX_ITERATIONS: usize = 1 << 24;

/// The default bound on the bytes of a session's variables, and of its
/// working memory.
pub const DEFAULT_MAX_BYTES: usize = 4 << 30;

/// How many bindings of its symbolic dimensions a program stays compiled
/// for; beyond, the oldest is dropped.
const MAX_PLANS: usize = 32;

/// The standard-library composites the interpreter runs, such as
/// `"softmax.v1"`, in alphabetical order.
pub fn supported() -> &'static [&'static str] {
    stdlib::SUPPORTED
}

/// A weight or constant.
#[derive(Debug)]
struct Fixed<'a> {
    value: usize,
    dtype: DType,
    shape: Dims,
    data: &'a [u8],
}

/// A variable and its initial value; `None` is all zeros.
#[derive(Debug)]
struct Variable<'a> {
    value: usize,
    dtype: DType,
    shape: Dims,
    bytes: usize,
    initial: Option<&'a [u8]>,
}

/// A graph ready to run, with its weights and constants resolved to the
/// file's bytes. It can be shared by sessions on many threads.
#[derive(Debug)]
pub struct Program<'a> {
    graph: Graph<'a>,
    fixed: Vec<Fixed<'a>>,
    /// In order of value index.
    vars: Vec<Variable<'a>>,
    /// The model's own composites, by name and version, as subgraphs.
    composites: HashMap<(&'a str, u32), u32>,
    max_iterations: usize,
    max_bytes: usize,
    /// Whether fast paths are on, and the vectors they use.
    fast: bool,
    level: Level,
    plans: Mutex<Vec<Arc<Plan>>>,
}

impl<'a> Program<'a> {
    /// Loads a file's graph.
    pub fn load(f: &File<'a>) -> Result<Program<'a>> {
        let graph = f.graph()?;
        let mut fixed = Vec::new();
        let mut vars = Vec::new();
        for (id, v) in graph.values().enumerate() {
            if !v.kind.is_stored() {
                continue;
            }
            let (shape, data) = if v.zero_init {
                (zero_shape(&v)?, None)
            } else {
                let (shape, data) = stored(f, &v)?;
                (shape, Some(data))
            };
            match (v.kind, data) {
                (ValueKind::Variable, initial) => vars.push(Variable {
                    value: id,
                    dtype: v.dtype,
                    shape,
                    bytes: tensor_size(v.dtype, &shape)?,
                    initial,
                }),
                (_, Some(data)) => fixed.push(Fixed {
                    value: id,
                    dtype: v.dtype,
                    shape,
                    data,
                }),
                (_, None) => bail!(BadGraph, "value {:?} is not a variable", v.name),
            }
        }
        let mut composites = HashMap::new();
        for c in graph.composites() {
            if composites.insert((c.name, c.version), c.subgraph).is_some() {
                bail!(
                    BadGraph,
                    "composite {}.v{} is defined twice",
                    c.name,
                    c.version
                );
            }
        }
        Ok(Program {
            graph,
            fixed,
            vars,
            composites,
            max_iterations: DEFAULT_MAX_ITERATIONS,
            max_bytes: DEFAULT_MAX_BYTES,
            fast: false,
            level: Level::detect(),
            plans: Mutex::new(Vec::new()),
        })
    }

    /// Bounds the iterations of each `while` op of a run; by default
    /// [`DEFAULT_MAX_ITERATIONS`].
    pub fn max_iterations(mut self, n: usize) -> Self {
        self.max_iterations = n;
        self
    }

    /// Bounds the bytes of each session's variables, and those of its
    /// working memory; by default [`DEFAULT_MAX_BYTES`]. Taking more is an
    /// `over-budget` error, before anything is allocated. Weights and the
    /// inputs of a run are not counted.
    pub fn max_bytes(mut self, n: usize) -> Self {
        self.max_bytes = n;
        self
    }

    /// Whether composites may be computed by fast paths: directly in f32,
    /// with vector instructions where the CPU has them, to within the
    /// tolerances of the standard library (spec/stdlib.md section 1.3).
    /// `dequant_matmul_a8` then rounds its activations to 8 bits, as its
    /// tolerance allows. Off by default: every result is then exactly that
    /// of the composite's canonical body. Either way the results are the
    /// same bits on every CPU.
    pub fn fast_paths(mut self, on: bool) -> Self {
        self.fast = on;
        self.plans = Mutex::new(Vec::new());
        self
    }

    /// The graph.
    pub fn graph(&self) -> &Graph<'a> {
        &self.graph
    }

    /// Starts a session, with every variable at its initial value.
    pub fn session(&self) -> Result<Session<'_, 'a>> {
        let total = self
            .vars
            .iter()
            .fold(0usize, |n, v| n.saturating_add(v.bytes));
        if total > self.max_bytes {
            bail!(
                OverBudget,
                "the variables take {total} bytes, the limit is {}",
                self.max_bytes
            );
        }
        // Asks for all of it once, and gives it back. The zeros that come
        // after take up no memory until something is written over them: a
        // cache for a long text costs what the text so far needs.
        let mut all = Vec::<u8>::new();
        if all.try_reserve_exact(total).is_err() {
            bail!(OverBudget, "cannot allocate {total} bytes");
        }
        // Without this the compiler may see that it is not used.
        drop(std::hint::black_box(all));
        let vars = self.vars.iter().map(|v| match v.initial {
            Some(initial) => initial.to_vec(),
            None => vec![0; v.bytes],
        });
        let vars = vars.collect();
        Ok(Session {
            prog: self,
            workers: None,
            vars,
            sym: Vec::new(),
            order: Vec::new(),
            plan: None,
            bufs: Vec::new(),
            scratch: composite::Scratch::default(),
        })
    }

    /// The plan for a binding of the symbolic dimensions.
    fn plan(&self, sym: &[Option<usize>]) -> Result<Arc<Plan>> {
        // A thread that panicked holding the lock left the list whole.
        let lock = || self.plans.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(p) = lock().iter().find(|p| p.sym == sym) {
            return Ok(Arc::clone(p));
        }
        // Made without the lock, so other sessions go on meanwhile. Two may
        // make the same plan; either will do.
        let made = Arc::new(plan::build(self, sym)?);
        let mut plans = lock();
        if plans.len() >= MAX_PLANS {
            plans.remove(0);
        }
        plans.push(Arc::clone(&made));
        Ok(made)
    }
}

/// The shape of a variable that starts as zeros.
fn zero_shape(v: &Value<'_>) -> Result<Dims> {
    let mut shape = Dims::default();
    for d in v.shape.dims() {
        match usize::try_from(d.0) {
            Ok(n) => shape.push(n)?,
            Err(_) => bail!(BadGraph, "variable {:?} has a symbolic dimension", v.name),
        }
    }
    tensor_size(v.dtype, &shape)?;
    Ok(shape)
}

/// The shape and bytes of a value the file holds.
fn stored<'a>(f: &File<'a>, v: &Value<'a>) -> Result<(Dims, &'a [u8])> {
    let Some(t) = f.tensor_at(v.tensor as usize) else {
        bail!(BadGraph, "{:?}: tensor {} does not exist", v.name, v.tensor);
    };
    let mut shape = Dims::default();
    for &d in t.shape.dims() {
        shape.push(crate::bytes::to_usize(d)?)?;
    }
    let declared = v.shape.dims();
    let fits =
        |(d, &n): (crate::graph::Dim, &usize)| d.is_symbolic() || usize::try_from(d.0) == Ok(n);
    if t.dtype != v.dtype || declared.len() != shape.len() || !declared.zip(&*shape).all(fits) {
        bail!(
            BadGraph,
            "{:?} is declared {}{:?}, its tensor is {}{:?}",
            v.name,
            v.dtype.name(),
            v.shape,
            t.dtype.name(),
            &*shape
        );
    }
    let data = f.tensor_data(&t);
    TensorRef::new(t.dtype, &shape, data)?;
    Ok((shape, data))
}

/// Makes `v` exactly `n` bytes long, or fails if there is no memory.
fn grow(v: &mut Vec<u8>, n: usize) -> Result<()> {
    if v.try_reserve_exact(n.saturating_sub(v.len())).is_err() {
        bail!(OverBudget, "cannot allocate {n} bytes");
    }
    v.resize(n, 0);
    Ok(())
}

/// When to give up on a run. The default is never.
#[derive(Clone, Copy, Debug, Default)]
pub struct Until<'c> {
    /// Stop when this is set, by another thread for example.
    pub stop: Option<&'c AtomicBool>,
    /// Stop at this time.
    pub deadline: Option<Instant>,
}

impl Until<'_> {
    pub(crate) fn check(&self) -> Result<()> {
        if self.stop.is_some_and(|s| s.load(Ordering::Relaxed)) {
            bail!(Stopped, "the run was stopped");
        }
        if self.deadline.is_some_and(|d| Instant::now() >= d) {
            bail!(Stopped, "the run passed its deadline");
        }
        Ok(())
    }
}

/// The variables and working memory of one sequence of runs of a program.
#[derive(Debug)]
pub struct Session<'p, 'a> {
    prog: &'p Program<'a>,
    /// Threads to share the work with.
    workers: Option<&'p Workers<'p, 'a>>,
    /// The variables' values.
    vars: Vec<Vec<u8>>,
    /// The size bound to each symbolic dimension by the current run.
    sym: Vec<Option<usize>>,
    /// Which of the given inputs is each input of the graph.
    order: Vec<usize>,
    /// The plan `bufs` is laid out for.
    plan: Option<Arc<Plan>>,
    bufs: Vec<Vec<u8>>,
    scratch: composite::Scratch,
}

/// The results of a run, borrowed from the session until its next run.
#[derive(Clone, Copy, Debug)]
pub struct Outputs<'s> {
    graph: &'s Graph<'s>,
    plan: Option<&'s Plan>,
    bufs: &'s [Vec<u8>],
}

impl<'s> Outputs<'s> {
    /// Number of outputs.
    pub fn len(&self) -> usize {
        self.plan.map_or(0, |p| p.outputs.len())
    }

    /// Whether the graph has no outputs.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Output `i`, in the order the graph lists them.
    pub fn at(&self, i: usize) -> Option<TensorRef<'s>> {
        let plan = self.plan?;
        let t = plan.outputs.get(i)?;
        let s = plan.storages.get(t.st)?;
        let Place::Buf(b) = s.place else {
            return None;
        };
        Some(TensorRef {
            dtype: t.dtype,
            shape: &t.shape,
            data: self.bufs.get(b)?.get(..s.bytes)?,
        })
    }

    /// The outputs in order, with their names.
    pub fn iter(&self) -> impl Iterator<Item = (&'s str, TensorRef<'s>)> + 's {
        let (me, graph) = (*self, self.graph);
        let ids = graph.main().map(|m| m.outputs().iter());
        ids.into_iter()
            .flatten()
            .enumerate()
            .filter_map(move |(i, id)| Some((graph.value(id as usize)?.name, me.at(i)?)))
    }

    /// The output with the given name.
    pub fn get(&self, name: &str) -> Option<TensorRef<'s>> {
        self.iter().find(|(n, _)| *n == name).map(|(_, t)| t)
    }
}

impl<'p, 'a> Session<'p, 'a> {
    /// The current value of a variable.
    pub fn variable(&self, name: &str) -> Option<TensorRef<'_>> {
        let named = |v: &&Variable<'_>| {
            let value = self.prog.graph.value(v.value);
            value.is_some_and(|g| g.name == name)
        };
        let i = self.prog.vars.iter().position(|v| named(&v))?;
        let v = self.prog.vars.get(i)?;
        Some(TensorRef {
            dtype: v.dtype,
            shape: &v.shape,
            data: self.vars.get(i)?,
        })
    }

    /// Runs the main graph once on inputs given by name, in any order, and
    /// then updates the variables. If the run fails, no variable changes.
    pub fn run(&mut self, inputs: &[(&str, TensorRef<'_>)]) -> Result<Outputs<'_>> {
        self.run_until(inputs, &Until::default())
    }

    /// As [`Session::run`], giving up with a `stopped` error when `until`
    /// says so. It is looked at before each step and inside long ones.
    pub fn run_until(
        &mut self,
        inputs: &[(&str, TensorRef<'_>)],
        until: &Until<'_>,
    ) -> Result<Outputs<'_>> {
        until.check()?;
        self.bind(inputs)?;
        let plan = match self.plan.take() {
            Some(p) if p.sym == self.sym => p,
            _ => self.prepare()?,
        };
        let mut run = Run {
            prog: self.prog,
            plan: &plan,
            workers: self.workers,
            inputs,
            order: &self.order,
            vars: &mut self.vars,
            renewed: 0,
            bufs: &mut self.bufs,
            scratch: &mut self.scratch,
            until,
        };
        let done = run.steps(&plan.steps);
        if done.is_err() {
            run.undo();
        } else {
            // Each new value has a buffer of its own, of the variable's
            // size, so they are exchanged; nothing here can fail.
            for (var, t) in &plan.updates {
                let place = plan.storages.get(t.st).map(|s| s.place);
                if let (Some(Place::Buf(b)), Some(v)) = (place, self.vars.get_mut(*var)) {
                    if let Some(b) = self.bufs.get_mut(b) {
                        std::mem::swap(b, v);
                    }
                }
            }
        }
        self.plan = Some(plan);
        done?;
        Ok(Outputs {
            graph: &self.prog.graph,
            plan: self.plan.as_deref(),
            bufs: &self.bufs,
        })
    }

    /// Checks the inputs against their declared types, and binds the
    /// symbolic dimensions from the variables and inputs.
    fn bind(&mut self, inputs: &[(&str, TensorRef<'_>)]) -> Result<()> {
        let g = &self.prog.graph;
        self.sym.clear();
        self.sym.resize(g.sym_dims().len(), None);
        for v in &self.prog.vars {
            if let Some(value) = g.value(v.value) {
                bind_value(g, &mut self.sym, &value, v.dtype, &v.shape)?;
            }
        }
        self.order.clear();
        let Some(main) = g.main() else {
            bail!(BadGraph, "no main graph");
        };
        for (i, id) in main.inputs().iter().enumerate() {
            let Some(v) = g.value(id as usize) else {
                bail!(BadGraph, "value {id} does not exist");
            };
            // Most callers give them in the graph's order.
            let at = match inputs.get(i) {
                Some((name, _)) if *name == v.name => Some(i),
                _ => inputs.iter().position(|(name, _)| *name == v.name),
            };
            let Some((at, (_, t))) = at.and_then(|i| Some((i, inputs.get(i)?))) else {
                bail!(InvalidOp, "missing input {:?}", v.name);
            };
            t.check()?;
            bind_value(g, &mut self.sym, &v, t.dtype, t.shape)?;
            self.order.push(at);
        }
        if inputs.len() != self.order.len() {
            bail!(
                InvalidOp,
                "{} inputs given, the graph takes {}",
                inputs.len(),
                self.order.len()
            );
        }
        Ok(())
    }

    /// Gets the plan for the bound sizes and lays the buffers out for it.
    fn prepare(&mut self) -> Result<Arc<Plan>> {
        let plan = self.prog.plan(&self.sym)?;
        if plan.bytes > self.prog.max_bytes {
            bail!(
                OverBudget,
                "a run takes {} bytes of working memory, the limit is {}",
                plan.bytes,
                self.prog.max_bytes
            );
        }
        if self.bufs.len() < plan.bufs.len() {
            self.bufs.resize_with(plan.bufs.len(), Vec::new);
        }
        for (b, spec) in self.bufs.iter_mut().zip(&plan.bufs) {
            if spec.exact || b.len() < spec.len {
                grow(b, spec.len)?;
            }
        }
        Ok(plan)
    }
}

/// Checks a tensor's type against a value's, binding symbolic dimensions
/// the first time they are met.
fn bind_value(
    g: &Graph<'_>,
    sym: &mut [Option<usize>],
    v: &Value<'_>,
    dtype: DType,
    shape: &[usize],
) -> Result<()> {
    if dtype != v.dtype || shape.len() != v.shape.len() {
        bail!(
            InvalidOp,
            "{:?} is {}{shape:?}, declared {} of rank {}",
            v.name,
            dtype.name(),
            v.dtype.name(),
            v.shape.len()
        );
    }
    for (d, &n) in v.shape.dims().zip(shape) {
        let want = match d.sym_index() {
            None => d.0,
            Some(i) => {
                let Some((slot, s)) = sym.get_mut(i).zip(g.sym_dims().nth(i)) else {
                    bail!(BadGraph, "symbolic dimension {i} does not exist");
                };
                if s.bound >= 0 && n as u64 > s.bound as u64 {
                    bail!(
                        InvalidOp,
                        "{:?}: {} = {n} exceeds its bound {}",
                        v.name,
                        s.name,
                        s.bound
                    );
                }
                *slot.get_or_insert(n) as i64
            }
        };
        if n as i64 != want {
            bail!(
                InvalidOp,
                "{:?} is {}{shape:?}, where {n} should be {want}",
                v.name,
                dtype.name()
            );
        }
    }
    Ok(())
}

/// One run in progress.
struct Run<'r, 'a> {
    prog: &'r Program<'a>,
    plan: &'r Arc<Plan>,
    workers: Option<&'r Workers<'r, 'a>>,
    inputs: &'r [(&'r str, TensorRef<'r>)],
    order: &'r [usize],
    vars: &'r mut Vec<Vec<u8>>,
    /// How many variables have been changed in place.
    renewed: usize,
    bufs: &'r mut Vec<Vec<u8>>,
    scratch: &'r mut composite::Scratch,
    until: &'r Until<'r>,
}

/// The most inputs a step has: a convolution's two and those of what follows
/// it.
const MAX_INPUTS: usize = 10;

const EMPTY: TensorRef<'static> = TensorRef {
    dtype: DType::BOOL,
    shape: &[0],
    data: &[],
};

impl Run<'_, '_> {
    /// The buffer a computed tensor is in, and its size.
    fn buffer(&self, t: &T) -> (usize, usize) {
        match self.plan.storages.get(t.st) {
            Some(s) => match s.place {
                Place::Buf(b) => (b, s.bytes),
                _ => (usize::MAX, 0),
            },
            None => (usize::MAX, 0),
        }
    }

    /// A tensor's current bytes. A place that does not exist, which a plan
    /// never names, gives none, and the kernels reject that.
    fn tensor<'s>(&'s self, t: &'s T) -> TensorRef<'s> {
        let bytes = |s: &'s plan::Storage| match s.place {
            Place::Input(i) => Some(self.inputs.get(*self.order.get(i)?)?.1.data),
            _ => s.data(self.prog, self.plan, self.bufs, self.vars),
        };
        TensorRef {
            dtype: t.dtype,
            shape: &t.shape,
            data: self.plan.storages.get(t.st).and_then(bytes).unwrap_or(&[]),
        }
    }

    fn steps(&mut self, steps: &[Step]) -> Result<()> {
        for s in steps {
            self.until.check()?;
            match &s.work {
                Work::While(l) => self.repeat(l)?,
                Work::If(b) => {
                    let test = s.inputs.first().is_some_and(|t| self.test(t));
                    self.steps(if test { &b.then } else { &b.other })?;
                }
                Work::Renew { var, axis } => self.renew(s, *var, *axis),
                _ => self.compute(s)?,
            }
        }
        Ok(())
    }

    /// Changes a variable in place.
    fn renew(&mut self, s: &Step, var: usize, axis: usize) {
        let ([data, ind, upd], [undo]) = (s.inputs.as_slice(), s.outputs.as_slice()) else {
            return;
        };
        let (at, len) = self.buffer(undo);
        let take = |v: Option<&mut Vec<u8>>| v.map(std::mem::take).unwrap_or_default();
        let mut buf = take(self.bufs.get_mut(at));
        let mut value = take(self.vars.get_mut(var));
        renew(
            &mut TensorMut {
                dtype: data.dtype,
                shape: &data.shape,
                data: &mut value,
            },
            &self.tensor(ind),
            self.tensor(upd).data,
            axis,
            buf.get_mut(..len).unwrap_or(&mut []),
        );
        if let Some(v) = self.vars.get_mut(var) {
            *v = value;
        }
        if let Some(b) = self.bufs.get_mut(at) {
            *b = buf;
        }
        self.renewed += 1;
    }

    /// Gives the variables changed in place their old values back.
    fn undo(&mut self) {
        let plan = self.plan;
        for s in &plan.steps {
            if self.renewed == 0 {
                break;
            }
            let (Work::Renew { var, axis }, [data, ind, _], [undo]) =
                (&s.work, s.inputs.as_slice(), s.outputs.as_slice())
            else {
                continue;
            };
            self.renewed -= 1;
            let (at, len) = self.buffer(undo);
            let undo = self.bufs.get(at).and_then(|b| b.get(..len));
            if let (Some(undo), Some(value)) = (undo, self.vars.get_mut(*var)) {
                let mut data = TensorMut {
                    dtype: data.dtype,
                    shape: &data.shape,
                    data: value,
                };
                unrenew(&mut data, (ind.dtype, &ind.shape), *axis, undo);
            }
        }
    }

    fn test(&self, t: &T) -> bool {
        self.tensor(t).data.first().is_some_and(|b| *b != 0)
    }

    fn repeat(&mut self, l: &plan::Loop) -> Result<()> {
        for i in 0.. {
            self.until.check()?;
            self.steps(&l.cond)?;
            if !self.test(&l.test) {
                break;
            }
            if i >= self.prog.max_iterations {
                bail!(
                    OverBudget,
                    "a loop exceeded {} iterations",
                    self.prog.max_iterations
                );
            }
            self.steps(&l.body)?;
            for (old, new) in l.state.iter().zip(&l.next) {
                let ((a, _), (b, _)) = (self.buffer(old), self.buffer(new));
                if a.max(b) < self.bufs.len() {
                    self.bufs.swap(a, b);
                }
            }
        }
        Ok(())
    }

    /// Runs a step that computes. Its output's buffer is taken out of the
    /// list meanwhile, so that it can be written while others are read.
    fn compute(&mut self, s: &Step) -> Result<()> {
        if let Some(w) = self.workers {
            let cut = share::Cut::new(s, w.threads());
            if let Some(done) = cut.and_then(|c| w.share(&c, self)) {
                return done;
            }
        }
        let (Some(t), second) = (s.outputs.first(), s.outputs.get(1)) else {
            return Ok(());
        };
        let (at, len) = self.buffer(t);
        let mut buf = self
            .bufs
            .get_mut(at)
            .map(std::mem::take)
            .unwrap_or_default();
        let (at2, len2) = second.map_or((usize::MAX, 0), |t| self.buffer(t));
        let mut buf2 = self
            .bufs
            .get_mut(at2)
            .map(std::mem::take)
            .unwrap_or_default();
        let mut scratch = std::mem::take(self.scratch);
        let mut out = TensorMut {
            dtype: t.dtype,
            shape: &t.shape,
            data: buf.get_mut(..len).unwrap_or(&mut []),
        };
        let out2 = buf2.get_mut(..len2).unwrap_or(&mut []);
        let done = self.kernel(s, &mut out, second.is_some().then_some(out2), &mut scratch);
        *self.scratch = scratch;
        if let Some(b) = self.bufs.get_mut(at) {
            *b = buf;
        }
        if let Some(b) = self.bufs.get_mut(at2) {
            *b = buf2;
        }
        done
    }

    fn kernel(
        &self,
        s: &Step,
        out: &mut TensorMut<'_>,
        out2: Option<&mut [u8]>,
        scratch: &mut composite::Scratch,
    ) -> Result<()> {
        let mut inputs = [EMPTY; MAX_INPUTS];
        for (slot, t) in inputs.iter_mut().zip(&s.inputs) {
            *slot = self.tensor(t);
        }
        let [x, y, z, ..] = &inputs;
        let tick = &|| self.until.check();
        let level = self.prog.level;
        match &s.work {
            Work::Prim(op, attrs) => {
                // A primitive with more inputs than any has is rejected.
                if s.inputs.len() > MAX_INPUTS {
                    bail!(InvalidOp, "{op}: {} inputs", s.inputs.len());
                }
                let inputs = inputs.get(..s.inputs.len()).unwrap_or(&[]);
                eval(*op, attrs.iter().map(|a| a.attr()), inputs, out)
            }
            Work::Copy => {
                if x.data.len() != out.data.len() {
                    bail!(SizeMismatch, "copying {} bytes", x.data.len());
                }
                out.data.copy_from_slice(x.data);
                Ok(())
            }
            Work::Matmul { close: false } => composite::matmul(0, x, y, out, tick),
            Work::Matmul { close: true } => {
                let shape = out.shape;
                let m = matrix::Matmul {
                    a: *x,
                    b: *y,
                    shape,
                };
                m.run(0, level, &mut scratch.matrix, out.data, tick)
            }
            Work::Linear(l) => l.run([x, y], level, out, scratch, tick),
            Work::Attention(a) => {
                let mask = inputs.get(3).filter(|_| s.inputs.len() == 4);
                a.look(mask, &mut scratch.common.shown)?;
                let operands = attention::Operands {
                    q: x,
                    k: y,
                    v: z,
                    mask,
                    shown: &scratch.common.shown,
                };
                a.run(0, &operands, level, out, &mut scratch.attention, tick)
            }
            Work::Gated(gate) => {
                transformer::gated(*gate, x.data, y.data, level, out.data);
                Ok(())
            }
            Work::RmsNorm { n, epsilon } => {
                let scale = (s.inputs.len() == 2).then_some(y.data);
                transformer::rms_norm(x.data, *n, *epsilon, scale, level, out.data);
                Ok(())
            }
            Work::Rope(r) => {
                transformer::rope(r, x.data, [y.data, z.data], level, out.data);
                Ok(())
            }
            Work::DecodeRows => composite::decode_rows(x, y, out),
            Work::Conv(c) => composite::conv2d(c, 0, x, y, out, tick),
            Work::FastConv(c, then) => {
                let operands = conv::Operands::new(c, then.iter().copied(), &inputs);
                c.run(&operands, level, &mut scratch.conv, out.data, tick)
            }
            Work::Map(m) => {
                let (blocks, _) = m.blocks();
                m.run(0..blocks, &inputs, level, &mut scratch.registers, out.data)
            }
            Work::Cumsum {
                axis,
                exclusive,
                reverse,
            } => composite::cumsum(x, *axis, *exclusive, *reverse, out),
            Work::Sort {
                axis,
                k,
                descending,
            } => match out2 {
                Some(order) => {
                    composite::sort(x, *axis, *k, *descending, Some(out.data), order, scratch)
                }
                None => composite::sort(x, *axis, *k, *descending, None, out.data, scratch),
            },
            Work::Causal => {
                composite::causal(out);
                Ok(())
            }
            Work::DivideFreqs(freqs) => composite::divide_freqs(freqs, x, out),
            Work::While(_) | Work::If(_) | Work::Renew { .. } => Ok(()),
        }
    }
}
