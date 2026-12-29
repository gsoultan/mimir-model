//! Threads that share the work of long steps.
//!
//! A step is cut into units, of which the threads take some at a time,
//! fewer and fewer towards the end, so that a slow or busy core does not
//! hold the others up. The thread that runs the session takes some too, and
//! needs none of the others: if they are slow to wake, it does all of the
//! work. Each computes a few units into memory of its own and copies them to
//! the output, which only one does at a time, before it goes on. A unit has
//! the same bits whoever computes it, so results do not depend on the number
//! of threads.
//!
//! During a step the session's memory is lent to the threads under a
//! read-write lock: they read it, and only once all of them have let go
//! does the session take it back.

use super::plan::{Place, Plan, Step, Work, T};
use super::{Program, Session, MAX_INPUTS};
use crate::error::{bail, Code, Error, Result};
use crate::graph::Opcode;
use crate::kernels::attention::{self, Attention};
use crate::kernels::composite::{self, sized, Common, Conv, Linear, Tick};
use crate::kernels::conv::{self, Fast, With, MAX_THEN};
use crate::kernels::map::{self, Map};
use crate::kernels::matrix;
use crate::kernels::transformer::{self, Gate};
use crate::simd::Level;
use crate::tensor::{TensorMut, TensorRef};
use crate::DType;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, PoisonError, RwLock};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

/// The least work, in nanoseconds of one core or so, worth sharing.
const WORTH: usize = 20_000;

/// The least work to take at a time.
const LEAST: usize = 4_000;

/// How long to look out for the next step before sleeping. Between two long
/// steps of a run there are only short ones.
const LOOK_OUT: Duration = Duration::from_micros(50);

/// The kernels whose work can be cut.
#[derive(Clone, Debug)]
enum Kernel {
    Matmul,
    /// With the length of the rows.
    CloseMatmul(usize),
    Conv(Conv),
    FastConv(Fast, [Option<(Opcode, With)>; MAX_THEN]),
    Linear(Linear),
    Attention(Attention),
    Gated(Gate),
    Map(Arc<Map>),
    RmsNorm {
        n: usize,
        epsilon: f64,
    },
}

/// A step to share.
#[derive(Clone, Debug)]
pub(super) struct Cut {
    kernel: Kernel,
    /// What the output is made of: rows, planes, heads; for `Linear`, rows
    /// of the weight; for `FastConv`, its pieces.
    units: usize,
    /// The bytes of each, one after another; 0 if they are not. And those
    /// of the output.
    bytes: usize,
    size: usize,
    /// How many are computed at a time, and the fewest to take.
    each: usize,
    /// Of what is left, a thread takes one part in this many.
    share: usize,
    /// Those from a multiple of this on have work in common.
    together: usize,
    out: T,
    inputs: [Option<T>; MAX_INPUTS],
}

impl Cut {
    /// How to cut a step, if that is worth it.
    pub(super) fn new(s: &Step, threads: usize) -> Option<Cut> {
        let [out] = s.outputs.as_slice() else {
            return None;
        };
        if threads < 2 {
            return None;
        }
        let dim = |back: usize| out.rank().checked_sub(back).map_or(1, |i| out.dim(i));
        let product = |n: &[usize]| n.iter().fold(1usize, |a, n| a.saturating_mul(*n));
        let elems = product(&out.shape);
        let mut together = 1;
        // The units, units that belong together, and nanoseconds in all.
        let (kernel, units, step, work) = match &s.work {
            Work::Matmul { close } => {
                let k = s.inputs.first().map_or(0, |a| a.dim(a.rank().max(1) - 1));
                let (kernel, each) = match close {
                    true => (Kernel::CloseMatmul(k), 32),
                    false => (Kernel::Matmul, 4),
                };
                let work = elems.saturating_mul(k) / each;
                (kernel, elems / dim(1).max(1), 1, work)
            }
            Work::Conv(c) => {
                let w = s.inputs.get(1).map_or(0, |w| product(&w.shape));
                let work = elems.saturating_mul(w / dim(3).max(1)) / 4;
                (Kernel::Conv(*c), elems / (dim(1) * dim(2)).max(1), 1, work)
            }
            Work::FastConv(c, ops) => {
                if c.work() < WORTH {
                    return None;
                }
                let c = c.divided(threads);
                let mut then = [None; MAX_THEN];
                for (to, op) in then.iter_mut().zip(ops) {
                    *to = Some(*op);
                }
                together = c.together();
                (Kernel::FastConv(c, then), c.pieces(), 1, c.work())
            }
            Work::Linear(l) => {
                let each = match l.tolerance {
                    composite::Tolerance::Exact => 4,
                    _ => 16,
                };
                let work = elems.saturating_mul(l.k) / each;
                (Kernel::Linear(*l), l.n, composite::PIECE, work)
            }
            Work::Attention(a) => {
                let rows = elems / a.dv.max(1);
                let work = product(&[rows, a.keys, a.d.saturating_add(a.dv)]) / 32;
                (
                    Kernel::Attention(*a),
                    rows,
                    a.together().min(a.queries),
                    work,
                )
            }
            // Eight elements at a time.
            Work::Gated(g) => (Kernel::Gated(*g), elems.div_ceil(8), 1, elems),
            Work::Map(m) => {
                let (blocks, cost) = m.blocks();
                let work = blocks.saturating_mul(cost);
                (Kernel::Map(Arc::clone(m)), blocks, 1, work)
            }
            Work::RmsNorm { n, epsilon } => {
                let (n, epsilon) = (*n, *epsilon);
                let kernel = Kernel::RmsNorm { n, epsilon };
                (kernel, elems / n.max(1), 1, elems / 4)
            }
            _ => return None,
        };
        let steps = units.div_ceil(step);
        if work < WORTH || steps < 2 {
            return None;
        }
        let size = crate::tensor::tensor_size(out.dtype, &out.shape).ok()?;
        let bytes = match &kernel {
            Kernel::Linear(_) | Kernel::FastConv(..) => 0,
            Kernel::Gated(_) => 32,
            Kernel::Map(_) => 4 * map::BLOCK,
            _ => size / units,
        };
        let mut inputs = [None; MAX_INPUTS];
        for (to, t) in inputs.iter_mut().zip(&s.inputs) {
            *to = Some(*t);
        }
        // As many as take long enough to be worth taking, but so that there
        // are some for each thread.
        let each = LEAST.div_ceil((work / steps).max(1));
        Some(Cut {
            kernel,
            units,
            bytes,
            size,
            each: each.min(steps.div_ceil(threads)) * step,
            share: threads * 2,
            together,
            out: *out,
            inputs,
        })
    }

    /// The units to take when those before `first` are taken.
    fn some(&self, first: usize) -> Range<usize> {
        let left = self.units.saturating_sub(first);
        let n = (left / self.share)
            .next_multiple_of(self.each)
            .max(self.each)
            .min(left);
        let mut end = first + n;
        if n > self.together {
            // Up to where others begin.
            end -= end % self.together;
        }
        first..end
    }

    /// How many threads there is work for.
    fn threads(&self) -> usize {
        self.units.div_ceil(self.each)
    }

    /// Works out what all of the units need.
    fn prepare(&self, run: &super::Run<'_, '_>, level: Level, to: &mut Common) -> Result<()> {
        let [x, y, _, mask, ..] = self.inputs.each_ref();
        match (&self.kernel, x, y) {
            (Kernel::Linear(l), Some(x), Some(w)) => {
                l.prepare([&run.tensor(x), &run.tensor(w)], level, &mut to.acts)
            }
            (Kernel::Attention(a), ..) => {
                let mask = mask.as_ref().map(|m| run.tensor(m));
                a.look(mask.as_ref(), &mut to.shown)
            }
            _ => Ok(()),
        }
    }

    /// Grows a thread's memory to what computing any of the units needs.
    fn ready(&self, own: &mut Own) -> Result<()> {
        match &self.kernel {
            Kernel::FastConv(c, _) => c.ready(&mut own.conv)?,
            Kernel::Linear(l) => {
                let w = self.inputs.get(1).and_then(|w| *w);
                l.ready(
                    self.each,
                    w.map_or(DType::F32, |w| w.dtype),
                    &mut own.linear,
                )?;
            }
            Kernel::Attention(a) => a.ready(&mut own.attention)?,
            Kernel::Map(m) => m.ready(&mut own.registers)?,
            Kernel::CloseMatmul(k) => matrix::Matmul::ready(*k, &mut own.matrix)?,
            _ => {}
        }
        sized(&mut own.bytes, self.each * self.bytes)?;
        Ok(())
    }

    /// Computes some units and puts them into the output.
    fn compute(
        &self,
        units: Range<usize>,
        inputs: &[TensorRef<'_>; MAX_INPUTS],
        lent: &Lent,
        level: Level,
        own: &mut Own,
        tick: Tick<'_>,
    ) -> Result<()> {
        let [x, y, z, mask, ..] = inputs;
        let put = |f: &dyn Fn(&mut [u8])| {
            let mut out = lock(&lent.out);
            f(out.get_mut(..self.size).unwrap_or(&mut []));
        };
        if let Kernel::FastConv(c, then) = &self.kernel {
            let ops = then.iter().map_while(|t| *t);
            let operands = conv::Operands::new(c, ops, inputs);
            for i in units {
                tick()?;
                c.compute(i, &operands, level, &mut own.conv)?;
                put(&|out| c.put(i, &own.conv, out));
            }
            return Ok(());
        }
        for first in units.clone().step_by(self.each) {
            let count = self.each.min(units.end - first);
            if let Kernel::Linear(l) = &self.kernel {
                let rows = (first, count);
                let acts = &lent.common.acts;
                let from = l.part(rows, [x, y], acts, level, &mut own.linear, tick)?;
                put(&|out| l.put(rows, &from, level, out));
                continue;
            }
            // What these have of a tensor as long as the output; the last
            // eight elements of a gate may be fewer, and the last block.
            let from = first * self.bytes;
            let end = |d: &[u8]| (from + count * self.bytes).min(d.len());
            let some = |t: &TensorRef<'_>| (from.min(t.data.len()), end(t.data));
            let size = match &self.kernel {
                Kernel::Gated(_) => end(x.data).saturating_sub(from),
                Kernel::Map(_) => (count * self.bytes).min(self.size.saturating_sub(from)),
                _ => count * self.bytes,
            };
            let mut to = TensorMut {
                dtype: self.out.dtype,
                shape: &self.out.shape,
                data: sized(&mut own.bytes, size)?,
            };
            let second = self.inputs.get(1).is_some_and(|t| t.is_some());
            let fourth = self.inputs.get(3).is_some_and(|t| t.is_some());
            match &self.kernel {
                Kernel::Matmul => composite::matmul(first, x, y, &mut to, tick)?,
                Kernel::CloseMatmul(_) => {
                    let shape = &self.out.shape;
                    let m = matrix::Matmul {
                        a: *x,
                        b: *y,
                        shape,
                    };
                    m.run(first, level, &mut own.matrix, to.data, tick)?;
                }
                Kernel::Conv(c) => composite::conv2d(c, first, x, y, &mut to, tick)?,
                Kernel::Attention(a) => {
                    let operands = attention::Operands {
                        q: x,
                        k: y,
                        v: z,
                        mask: fourth.then_some(mask),
                        shown: &lent.common.shown,
                    };
                    a.run(first, &operands, level, &mut to, &mut own.attention, tick)?;
                }
                Kernel::Gated(g) => {
                    tick()?;
                    transformer::gated(*g, cut(x, some(x)), cut(y, some(y)), level, to.data);
                }
                Kernel::Map(m) => {
                    tick()?;
                    let blocks = first..first + count;
                    m.run(blocks, inputs, level, &mut own.registers, to.data)?;
                }
                Kernel::RmsNorm { n, epsilon } => {
                    tick()?;
                    let scale = second.then_some(y.data);
                    transformer::rms_norm(cut(x, some(x)), *n, *epsilon, scale, level, to.data);
                }
                Kernel::Linear(_) | Kernel::FastConv(..) => {}
            }
            put(&|out| {
                if let Some(out) = out.get_mut(from..from + size) {
                    out.copy_from_slice(to.data);
                }
            });
        }
        Ok(())
    }
}

fn cut<'t>(t: &TensorRef<'t>, (from, to): (usize, usize)) -> &'t [u8] {
    t.data.get(from..to).unwrap_or(&[])
}

/// Working memory of a thread.
#[derive(Debug, Default)]
struct Own {
    attention: attention::Own,
    bytes: Vec<u8>,
    linear: composite::Own,
    matrix: matrix::Own,
    registers: Vec<map::Register>,
    conv: conv::Own,
}

/// What the threads have during a step.
#[derive(Debug, Default)]
struct Lent {
    /// The step; none between steps.
    cut: Option<Cut>,
    plan: Option<Arc<Plan>>,
    bufs: Vec<Vec<u8>>,
    vars: Vec<Vec<u8>>,
    common: Common,
    /// Copies of the operands that are inputs of the run.
    given: [Vec<u8>; MAX_INPUTS],
    /// Where the output goes.
    out: Mutex<Vec<u8>>,
}

/// Locks, whether or not a thread has panicked holding it: what is behind
/// the locks of this module is whole at any time.
fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Lent {
    /// An operand's bytes.
    fn data<'l>(&'l self, prog: &'l Program<'_>, plan: &'l Plan, i: usize, t: &T) -> &'l [u8] {
        let Some(s) = plan.storages.get(t.st) else {
            return &[];
        };
        let own = match s.place {
            Place::Input(_) => self.given.get(i).map(|g| g.as_slice()),
            _ => s.data(prog, plan, &self.bufs, &self.vars),
        };
        own.and_then(|d| d.get(..s.bytes)).unwrap_or(&[])
    }
}

/// Threads that share the work of the sessions they make. See
/// [`Program::with_threads`].
#[derive(Debug)]
pub struct Workers<'p, 'a> {
    prog: &'p Program<'a>,
    /// Those started, besides the callers.
    threads: OnceLock<Vec<Thread>>,
    /// Held by the session whose step is being shared.
    busy: Mutex<()>,
    lent: RwLock<Lent>,
    /// Working memory for each thread, the caller's first.
    own: Vec<Mutex<Own>>,
    /// Counts the steps shared, to tell the threads of a new one.
    round: AtomicUsize,
    /// The next unit to take, and how many are finished.
    next: AtomicUsize,
    done: AtomicUsize,
    /// Tells the threads to drop the step, and why.
    halt: AtomicBool,
    error: Mutex<Option<Error>>,
    /// Tells them to end.
    quit: AtomicBool,
}

/// Ends the threads when `with_threads` returns, or unwinds.
struct Quit<'w>(&'w Workers<'w, 'w>);

impl Drop for Quit<'_> {
    fn drop(&mut self) {
        self.0.quit.store(true, SeqCst);
        for t in self.0.threads.get().into_iter().flatten() {
            t.unpark();
        }
    }
}

impl<'a> Program<'a> {
    /// Calls `f` with threads that share the work of the sessions it makes
    /// from them: `threads` in all, the caller's included, or one for each
    /// core if that is 0. They end when `f` returns. Results are the same
    /// bits whatever their number.
    ///
    /// Between steps the threads sleep, after looking out for more work for
    /// 50 microseconds. Several sessions may run at once: while one shares
    /// a step, the others compute theirs by themselves.
    ///
    /// ```
    /// # use mim::{interp::Program, File};
    /// # fn f(file: &File<'_>) -> mim::Result<()> {
    /// let program = Program::load(file)?;
    /// program.with_threads(4, |threads| {
    ///     let mut session = threads.session()?;
    ///     // session.run(..)
    /// #   Ok(())
    /// })
    /// # }
    /// ```
    pub fn with_threads<R>(&self, threads: usize, f: impl FnOnce(&Workers<'_, 'a>) -> R) -> R {
        let threads = match threads {
            0 => thread::available_parallelism().map_or(1, NonZeroUsize::get),
            n => n,
        };
        let threads = threads.min(MAX_THREADS);
        let pool = Workers {
            prog: self,
            threads: OnceLock::new(),
            busy: Mutex::new(()),
            lent: RwLock::default(),
            own: (0..threads).map(|_| Mutex::default()).collect(),
            round: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            halt: AtomicBool::new(false),
            error: Mutex::new(None),
            quit: AtomicBool::new(false),
        };
        let up = AtomicUsize::new(0);
        thread::scope(|scope| {
            let _quit = Quit(&pool);
            // If the system gives fewer threads, those have to do.
            let started: Vec<_> = (1..threads)
                .map_while(|i| {
                    let name = thread::Builder::new().name("mim".into());
                    let (up, pool) = (&up, &pool);
                    let t = name.spawn_scoped(scope, move || {
                        up.fetch_add(1, Release);
                        pool.work(i);
                    });
                    let t = t.ok()?;
                    Some(t.thread().clone())
                })
                .collect();
            // A thread allocates as it starts, and nothing may later.
            while up.load(Acquire) < started.len() {
                thread::yield_now();
            }
            let _ = pool.threads.set(started);
            f(&pool)
        })
    }
}

/// More threads than any machine has use for.
const MAX_THREADS: usize = 1024;

impl<'p, 'a> Workers<'p, 'a> {
    /// A session whose long steps these threads share.
    pub fn session(&self) -> Result<Session<'_, 'a>> {
        let mut s = self.prog.session()?;
        s.workers = Some(self);
        Ok(s)
    }

    /// The number of threads, the caller's included.
    pub fn threads(&self) -> usize {
        self.threads.get().map_or(0, Vec::len) + 1
    }

    /// What thread `i` does.
    fn work(&self, i: usize) {
        let mut seen = 0;
        loop {
            let mut since = None;
            let round = loop {
                if self.quit.load(Acquire) {
                    return;
                }
                let round = self.round.load(Acquire);
                if round != seen {
                    break round;
                }
                // An `unpark` since the last `park` makes this one return at
                // once, so none is missed.
                if since.get_or_insert_with(Instant::now).elapsed() > LOOK_OUT {
                    thread::park();
                } else {
                    for _ in 0..32 {
                        std::hint::spin_loop();
                    }
                }
            };
            seen = round;
            let lent = self.lent.read().unwrap_or_else(PoisonError::into_inner);
            // It may be over already.
            if let (Some(cut), Some(plan)) = (&lent.cut, &lent.plan) {
                self.take(i, cut, plan, &lent, &|| {
                    if self.halt.load(Relaxed) {
                        bail!(Stopped, "the run was stopped");
                    }
                    Ok(())
                });
            }
        }
    }

    /// Takes and computes units until none are left or one fails, as thread
    /// `who`.
    fn take(&self, who: usize, cut: &Cut, plan: &Plan, lent: &Lent, tick: Tick<'_>) {
        let Some(own) = self.own.get(who) else {
            return;
        };
        let own = &mut lock(own);
        let mut inputs = [super::EMPTY; MAX_INPUTS];
        for (i, (to, t)) in inputs.iter_mut().zip(&cut.inputs).enumerate() {
            if let Some(t) = t {
                *to = TensorRef {
                    dtype: t.dtype,
                    shape: &t.shape,
                    data: lent.data(self.prog, plan, i, t),
                };
            }
        }
        let mut first = self.next.load(Acquire);
        loop {
            let units = cut.some(first);
            if units.is_empty() {
                return;
            }
            let taken = self
                .next
                .compare_exchange_weak(first, units.end, AcqRel, Acquire);
            if let Err(now) = taken {
                first = now;
                continue;
            }
            let count = units.len();
            let level = self.prog.level;
            if let Err(e) = cut.compute(units, &inputs, lent, level, own, tick) {
                // The other threads report only that they were stopped.
                let mut error = lock(&self.error);
                if error.is_none() || e.code() != Code::Stopped {
                    *error = Some(e);
                }
                // What is left is of no use now.
                self.halt.store(true, Release);
                self.next.store(cut.units, Release);
                return;
            }
            self.done.fetch_add(count, AcqRel);
            first = self.next.load(Acquire);
        }
    }

    /// Shares a step of a run, if no other is being shared.
    pub(super) fn share(&self, cut: &Cut, run: &mut super::Run<'_, '_>) -> Option<Result<()>> {
        let _busy = self.busy.try_lock().ok()?;
        Some(self.shared(cut, run))
    }

    fn shared(&self, cut: &Cut, run: &mut super::Run<'_, '_>) -> Result<()> {
        let write = || self.lent.write().unwrap_or_else(PoisonError::into_inner);
        let mut common = std::mem::take(&mut run.scratch.common);
        let done = cut.prepare(run, self.prog.level, &mut common);
        run.scratch.common = common;
        done?;
        // Here rather than by each thread, whose turn to compute this may
        // come only in a later run, which allocates nothing.
        for own in &self.own {
            cut.ready(&mut lock(own))?;
        }
        let out = run.buffer(&cut.out);
        {
            let mut lent = write();
            for (i, t) in cut.inputs.iter().enumerate() {
                let place = t.and_then(|t| run.plan.storages.get(t.st)).map(|s| s.place);
                if let (Some(t), Some(Place::Input(_)), Some(g)) = (t, place, lent.given.get_mut(i))
                {
                    let data = run.tensor(t).data;
                    sized(g, data.len())?.copy_from_slice(data);
                }
            }
            lent.cut = Some(cut.clone());
            lent.plan = Some(Arc::clone(run.plan));
            lent.swap(run);
            lent.part(out);
            self.next.store(0, Release);
            self.done.store(0, Release);
            self.halt.store(false, Release);
        }
        self.round.fetch_add(1, AcqRel);
        let others = cut.threads().saturating_sub(1);
        for t in self.threads.get().into_iter().flatten().take(others) {
            t.unpark();
        }
        {
            let lent = self.lent.read().unwrap_or_else(PoisonError::into_inner);
            let until = run.until;
            self.take(0, cut, run.plan, &lent, &|| until.check());
        }
        // The last units are done soon after this thread's own. No longer
        // than that, and then `write` sleeps until they are.
        let since = Instant::now();
        while self.done.load(Acquire) < cut.units
            && !self.halt.load(Acquire)
            && since.elapsed() < LOOK_OUT
        {
            std::hint::spin_loop();
        }
        {
            let mut lent = write();
            lent.part(out);
            lent.swap(run);
            (lent.cut, lent.plan) = (None, None);
        }
        match lock(&self.error).take() {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }
}

impl Lent {
    /// Exchanges the run's memory with what is here.
    fn swap(&mut self, run: &mut super::Run<'_, '_>) {
        std::mem::swap(&mut self.bufs, run.bufs);
        std::mem::swap(&mut self.vars, run.vars);
        std::mem::swap(&mut self.common, &mut run.scratch.common);
    }

    /// Exchanges the buffer of the output with `out`: it is written while the
    /// others are read.
    fn part(&mut self, (at, _): (usize, usize)) {
        let out = self.out.get_mut().unwrap_or_else(PoisonError::into_inner);
        if let Some(b) = self.bufs.get_mut(at) {
            std::mem::swap(b, out);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::DType;

    #[test]
    fn every_unit_is_taken_once() {
        let t = T {
            st: 0,
            dtype: DType::F32,
            shape: Default::default(),
        };
        for units in [1, 2, 7, 16, 60, 1000, 4096] {
            for each in [1, 2, 3, 16, 50] {
                for (share, together) in [(4, 1), (4, 6), (16, 1), (16, 32), (16, 5000)] {
                    let cut = Cut {
                        kernel: Kernel::Matmul,
                        units,
                        bytes: 4,
                        size: 4 * units,
                        each,
                        share,
                        together,
                        out: t,
                        inputs: [None; MAX_INPUTS],
                    };
                    let what = format!("{units} by {each}, {share}, {together}");
                    let (mut first, mut turns) = (0, 0);
                    while first < units {
                        let some = cut.some(first);
                        assert_eq!(some.start, first, "{what}");
                        assert!(some.end > first && some.end <= units, "{what}: {some:?}");
                        (first, turns) = (some.end, turns + 1);
                    }
                    assert!(turns <= units.div_ceil(each).max(1) * 2, "{what}: {turns}");
                    assert!(cut.some(units).is_empty() && cut.some(units + 9).is_empty());
                }
            }
        }
    }
}
