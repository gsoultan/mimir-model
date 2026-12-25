//! Threads that share the work of long steps.
//!
//! A step is cut into parts, which the threads take in turn, so that a slow
//! or busy core does not hold the others up. The thread that runs the
//! session takes parts too, and needs none of the others: if they are slow
//! to wake, it does all of the work. Each part is computed into memory of
//! its own and gives the same bits whoever computes it, so results do not
//! depend on the number of threads.
//!
//! During a step the session's memory is lent to the threads under a
//! read-write lock: they read it, and only once all of them have let go
//! does the session take it back.

use super::plan::{Place, Plan, Step, Work, T};
use super::{Program, Session, MAX_INPUTS};
use crate::error::{bail, Code, Error, Result};
use crate::kernels::composite::{self, Activations, Conv, Linear, Tick};
use crate::kernels::transformer::{self, Attention, Gate};
use crate::simd::Level;
use crate::tensor::{TensorMut, TensorRef};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::sync::{Arc, Mutex, OnceLock, PoisonError, RwLock};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

/// Parts for each thread.
const PARTS: usize = 8;

/// The least work, in nanoseconds of one core or so, worth sharing.
const WORTH: usize = 20_000;

/// How long to look out for the next step before sleeping. Between two long
/// steps of a run there are only short ones.
const LOOK_OUT: Duration = Duration::from_micros(50);

/// The kernels whose work can be cut.
#[derive(Clone, Copy, Debug)]
enum Kernel {
    Matmul,
    Conv(Conv),
    Linear(Linear),
    Attention(Attention),
    Gated(Gate),
    RmsNorm { n: usize, epsilon: f64 },
}

/// A step to share.
#[derive(Clone, Copy, Debug)]
pub(super) struct Cut {
    kernel: Kernel,
    /// What the output is made of: rows, planes, heads; for `Linear`, rows
    /// of the weight.
    units: usize,
    /// The bytes of each, one after another; 0 if they are not.
    bytes: usize,
    /// Parts, and the units of each but the last.
    parts: usize,
    each: usize,
    out: T,
    inputs: [Option<T>; MAX_INPUTS],
}

impl Cut {
    /// How to cut a step into parts, if that is worth it.
    pub(super) fn new(s: &Step, threads: usize) -> Option<Cut> {
        let [out] = s.outputs.as_slice() else {
            return None;
        };
        let mut inputs = [None; MAX_INPUTS];
        for (to, t) in inputs.iter_mut().zip(&s.inputs) {
            *to = Some(*t);
        }
        let dim = |back: usize| out.rank().checked_sub(back).map_or(1, |i| out.dim(i));
        let product = |n: &[usize]| n.iter().fold(1usize, |a, n| a.saturating_mul(*n));
        let elems = product(&out.shape);
        // The units, units that belong together, and nanoseconds in all.
        let (kernel, units, step, work) = match &s.work {
            Work::Matmul => {
                let k = s.inputs.first().map_or(0, |a| a.dim(a.rank().max(1) - 1));
                let work = elems.saturating_mul(k) / 4;
                (Kernel::Matmul, elems / dim(1).max(1), 1, work)
            }
            Work::Conv(c) => {
                let w = s.inputs.get(1).map_or(0, |w| product(&w.shape));
                let work = elems.saturating_mul(w / dim(3).max(1)) / 4;
                (Kernel::Conv(*c), elems / (dim(1) * dim(2)).max(1), 1, work)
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
                let heads = elems / (a.queries * a.dv).max(1);
                let work = product(&[heads, a.queries, a.keys, a.d.saturating_add(a.dv)]) / 8;
                (Kernel::Attention(*a), heads, 1, work)
            }
            // Eight elements at a time.
            Work::Gated(g) => (Kernel::Gated(*g), elems.div_ceil(8), 1, elems),
            Work::RmsNorm { n, epsilon } => {
                let (n, epsilon) = (*n, *epsilon);
                let kernel = Kernel::RmsNorm { n, epsilon };
                (kernel, elems / n.max(1), 1, elems / 4)
            }
            _ => return None,
        };
        let each = units
            .div_ceil(threads.checked_mul(PARTS)?)
            .checked_next_multiple_of(step)?;
        let parts = units.div_ceil(each.max(1));
        if work < WORTH || parts < 2 {
            return None;
        }
        let bytes = match kernel {
            Kernel::Linear(_) => 0,
            Kernel::Gated(_) => 32,
            _ => crate::tensor::tensor_size(out.dtype, &out.shape).ok()? / units,
        };
        Some(Cut {
            kernel,
            units,
            bytes,
            parts,
            each,
            out: *out,
            inputs,
        })
    }

    /// The first unit of part `i`, and how many it has.
    fn part(&self, i: usize) -> (usize, usize) {
        let first = i * self.each;
        (first, self.each.min(self.units.saturating_sub(first)))
    }

    /// Computes part `i` into `to`.
    fn compute(
        &self,
        i: usize,
        inputs: &[TensorRef<'_>; MAX_INPUTS],
        acts: &Activations,
        level: Level,
        to: &mut Part,
        tick: Tick<'_>,
    ) -> Result<()> {
        let (first, count) = self.part(i);
        let [x, y, z, mask] = inputs;
        if let Kernel::Linear(l) = &self.kernel {
            l.part((first, count), [x, y], acts, level, &mut to.floats, tick)?;
            return Ok(());
        }
        // What this part has of a tensor as long as the output; the last
        // eight elements of a gate may be fewer.
        let from = first * self.bytes;
        let to_end = |d: &[u8]| (from + count * self.bytes).min(d.len());
        let some = |t: &TensorRef<'_>| (from.min(t.data.len()), to_end(t.data));
        let size = match self.kernel {
            Kernel::Gated(_) => to_end(x.data).saturating_sub(from),
            _ => count * self.bytes,
        };
        let mut out = TensorMut {
            dtype: self.out.dtype,
            shape: &self.out.shape,
            data: composite::sized(&mut to.bytes, size)?,
        };
        let second = self.inputs.get(1).is_some_and(|t| t.is_some());
        let fourth = self.inputs.get(3).is_some_and(|t| t.is_some());
        match &self.kernel {
            Kernel::Matmul => composite::matmul(first, x, y, &mut out, tick),
            Kernel::Conv(c) => composite::conv2d(c, first, x, y, &mut out, tick),
            Kernel::Attention(a) => {
                let (mask, floats) = (fourth.then_some(mask), &mut to.floats);
                transformer::attention((a, first), [x, y, z], mask, level, &mut out, floats, tick)
            }
            Kernel::Gated(g) => {
                transformer::gated(*g, cut(x, some(x)), cut(y, some(y)), level, out.data);
                Ok(())
            }
            Kernel::RmsNorm { n, epsilon } => {
                let scale = second.then_some(y.data);
                transformer::rms_norm(cut(x, some(x)), *n, *epsilon, scale, level, out.data);
                Ok(())
            }
            Kernel::Linear(_) => Ok(()),
        }
    }

    /// Puts what part `i` computed into the output.
    fn put(&self, i: usize, from: &Part, out: &mut [u8]) {
        let (first, count) = self.part(i);
        if let Kernel::Linear(l) = &self.kernel {
            l.put((first, count), &from.floats, out);
            return;
        }
        let from_byte = first * self.bytes;
        let end = (from_byte + count * self.bytes).min(out.len());
        if let Some(to) = out.get_mut(from_byte..end) {
            for (to, x) in to.iter_mut().zip(&from.bytes) {
                *to = *x;
            }
        }
    }
}

fn cut<'t>(t: &TensorRef<'t>, (from, to): (usize, usize)) -> &'t [u8] {
    t.data.get(from..to).unwrap_or(&[])
}

/// The result of a part and the memory it takes.
#[derive(Debug, Default)]
struct Part {
    floats: Vec<f32>,
    bytes: Vec<u8>,
    error: Option<Error>,
}

/// What the threads read during a step.
#[derive(Debug, Default)]
struct Lent {
    /// The step; none between steps.
    cut: Option<Cut>,
    plan: Option<Arc<Plan>>,
    bufs: Vec<Vec<u8>>,
    vars: Vec<Vec<u8>>,
    acts: Activations,
    /// Copies of the operands that are inputs of the run.
    given: [Vec<u8>; MAX_INPUTS],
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
    parts: Vec<Mutex<Part>>,
    /// Counts the steps shared, to tell the threads of a new one.
    round: AtomicUsize,
    /// The next part to take, and how many are finished.
    next: AtomicUsize,
    done: AtomicUsize,
    /// Tells the threads to drop the step.
    halt: AtomicBool,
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
            parts: (0..threads * PARTS).map(|_| Mutex::default()).collect(),
            round: AtomicUsize::new(0),
            next: AtomicUsize::new(0),
            done: AtomicUsize::new(0),
            halt: AtomicBool::new(false),
            quit: AtomicBool::new(false),
        };
        let up = AtomicUsize::new(0);
        thread::scope(|scope| {
            let _quit = Quit(&pool);
            // If the system gives fewer threads, those have to do.
            let started: Vec<_> = (1..threads)
                .map_while(|_| {
                    let name = thread::Builder::new().name("mim".into());
                    let t = name.spawn_scoped(scope, || {
                        up.fetch_add(1, Release);
                        pool.work();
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

    /// What each thread does.
    fn work(&self) {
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
                self.take(cut, plan, &lent, &|| {
                    if self.halt.load(Relaxed) {
                        bail!(Stopped, "the run was stopped");
                    }
                    Ok(())
                });
            }
        }
    }

    /// Computes parts until none are left or one fails.
    fn take(&self, cut: &Cut, plan: &Plan, lent: &Lent, tick: Tick<'_>) {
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
        loop {
            let i = self.next.fetch_add(1, AcqRel);
            let Some(part) = self.parts.get(i).filter(|_| i < cut.parts) else {
                return;
            };
            let mut part = part.lock().unwrap_or_else(PoisonError::into_inner);
            let level = self.prog.level;
            part.error = cut
                .compute(i, &inputs, &lent.acts, level, &mut part, tick)
                .err();
            if part.error.is_some() {
                // The others are of no use now.
                self.halt.store(true, Release);
                self.next.store(cut.parts, Release);
            }
            drop(part);
            self.done.fetch_add(1, AcqRel);
        }
    }

    /// Shares a step of a run, if no other is being shared.
    pub(super) fn share(&self, cut: &Cut, run: &mut super::Run<'_, '_>) -> Option<Result<()>> {
        let _busy = self.busy.try_lock().ok()?;
        Some(self.shared(cut, run))
    }

    fn shared(&self, cut: &Cut, run: &mut super::Run<'_, '_>) -> Result<()> {
        let write = || self.lent.write().unwrap_or_else(PoisonError::into_inner);
        if let Kernel::Linear(l) = &cut.kernel {
            let [x, w, ..] = &cut.inputs;
            if let (Some(x), Some(w)) = (x, w) {
                let mut acts = std::mem::take(&mut run.scratch.acts);
                let done = l.prepare([&run.tensor(x), &run.tensor(w)], self.prog.level, &mut acts);
                run.scratch.acts = acts;
                done?;
            }
        }
        let (at, len) = run.buffer(&cut.out);
        let mut out = match run.bufs.get_mut(at) {
            Some(b) => std::mem::take(b),
            None => Vec::new(),
        };
        {
            let mut lent = write();
            for (i, t) in cut.inputs.iter().enumerate() {
                let place = t.and_then(|t| run.plan.storages.get(t.st)).map(|s| s.place);
                if let (Some(t), Some(Place::Input(_)), Some(g)) = (t, place, lent.given.get_mut(i))
                {
                    let data = run.tensor(t).data;
                    composite::sized(g, data.len())?.copy_from_slice(data);
                }
            }
            lent.cut = Some(*cut);
            lent.plan = Some(Arc::clone(run.plan));
            lent.swap(run);
            self.next.store(0, Release);
            self.done.store(0, Release);
            self.halt.store(false, Release);
        }
        self.round.fetch_add(1, AcqRel);
        for t in self.threads.get().into_iter().flatten().take(cut.parts - 1) {
            t.unpark();
        }
        {
            let lent = self.lent.read().unwrap_or_else(PoisonError::into_inner);
            let until = run.until;
            self.take(cut, run.plan, &lent, &|| until.check());
        }
        // The last parts end soon after this thread's own. No longer than
        // that, and then `write` sleeps until they have.
        let since = Instant::now();
        while self.done.load(Acquire) < cut.parts
            && !self.halt.load(Acquire)
            && since.elapsed() < LOOK_OUT
        {
            std::hint::spin_loop();
        }
        {
            let mut lent = write();
            lent.swap(run);
            (lent.cut, lent.plan) = (None, None);
        }
        let mut done = Ok(());
        let halted = self.halt.load(Acquire);
        for (i, part) in self.parts.iter().enumerate().take(cut.parts) {
            let mut part = part.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(e) = part.error.take() {
                // The other threads report only that they were stopped.
                if done.is_ok() || e.code() != Code::Stopped {
                    done = Err(e);
                }
            } else if !halted {
                cut.put(i, &part, out.get_mut(..len).unwrap_or(&mut []));
            }
        }
        if let Some(b) = run.bufs.get_mut(at) {
            *b = out;
        }
        done
    }
}

impl Lent {
    /// Exchanges the run's memory with what is here.
    fn swap(&mut self, run: &mut super::Run<'_, '_>) {
        std::mem::swap(&mut self.bufs, run.bufs);
        std::mem::swap(&mut self.vars, run.vars);
        std::mem::swap(&mut self.acts, &mut run.scratch.acts);
    }
}
