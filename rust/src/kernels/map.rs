//! Elementwise primitives one after another on the same elements.
//!
//! A [`Map`] is what a run of elementwise steps computes, as instructions
//! on registers of 256 f32s. It works on 256 elements of the output at a
//! time, so that what the steps in between compute stays in the cache
//! nearest to a core and is never written out, and threads can share the
//! blocks.
//!
//! Every instruction gives the bits of the primitive's kernel in
//! `elementwise.rs`, but for `exp2`, which is within the 5 units in the last
//! place that spec/primitives.md allows. The loops are plain ones, for the
//! compiler to make vectors of; none of them fuses a product and a sum, so
//! the bits are the same whatever the vectors.

use super::walk::{broadcast_strides, Elem};
use crate::error::{bail, Result};
use crate::format::MAX_RANK;
use crate::graph::Opcode;
use crate::math;
use crate::simd::{Job, Level, Simd};
use crate::tensor::{Dims, TensorRef};
use crate::DType;
use std::ops::Range;

/// Elements of a register, and so of a block.
pub(crate) const BLOCK: usize = 256;

/// The most operations of a map.
pub(crate) const MOST: usize = 64;

#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub(crate) struct Register([f32; BLOCK]);

impl Default for Register {
    fn default() -> Self {
        Register([0.0; BLOCK])
    }
}

/// What an operation takes.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Arg {
    /// The result of an operation before it.
    Node(usize),
    Input(usize),
    Const(f32),
}

/// An operation. A truth value is 1 or 0.
#[derive(Clone, Debug)]
pub(crate) struct Node {
    pub(crate) op: Opcode,
    pub(crate) args: Vec<Arg>,
}

#[derive(Clone, Copy, Debug)]
enum Op {
    /// Loads a block of the input that `args[0]` names.
    Load,
    Prim(Opcode),
}

#[derive(Clone, Copy, Debug)]
struct Inst {
    op: Op,
    /// Registers. The first is none of the others.
    to: usize,
    args: [usize; 3],
}

/// Where the elements of an input are for those of the output in order: runs
/// of n, `step` apart.
#[derive(Clone, Debug)]
struct Access {
    n: usize,
    step: usize,
    /// The axes outside of a run, innermost first: size and stride.
    outer: Vec<(usize, usize)>,
}

/// See the module.
#[derive(Debug)]
pub(crate) struct Map {
    len: usize,
    insts: Vec<Inst>,
    inputs: Vec<Access>,
    /// Registers that hold one number throughout, from the first on.
    consts: Vec<f32>,
    registers: usize,
    /// Nanoseconds for a block, or so.
    cost: usize,
}

/// Whether an operation can be one of a map.
pub(crate) fn maps(op: Opcode) -> bool {
    matches!(
        op,
        Opcode::NEG
            | Opcode::TRUNC
            | Opcode::RECIP
            | Opcode::SQRT
            | Opcode::EXP2
            | Opcode::LOG2
            | Opcode::SIN
            | Opcode::ADD
            | Opcode::MUL
            | Opcode::MAX
            | Opcode::POW
            | Opcode::CMPLT
            | Opcode::CMPEQ
            | Opcode::WHERE
    )
}

fn cost(op: Opcode) -> usize {
    match op {
        Opcode::EXP2 => 120,
        Opcode::RECIP | Opcode::SQRT => 50,
        Opcode::LOG2 | Opcode::SIN => 2000,
        Opcode::POW => 8000,
        _ => 20,
    }
}

impl Access {
    /// Of an input of a shape that broadcasts to `to`.
    fn new(shape: &[usize], to: &[usize]) -> Result<Access> {
        let strides = broadcast_strides(shape)?;
        let mut axes: Vec<(usize, usize)> = Vec::with_capacity(MAX_RANK);
        for (&n, &stride) in to.iter().zip(strides.iter()).rev() {
            match axes.last_mut() {
                _ if n == 1 => {}
                Some((m, s)) if s.wrapping_mul(*m) == stride => *m *= n,
                _ => axes.push((n, stride)),
            }
        }
        let (n, step) = if axes.is_empty() {
            (1, 0)
        } else {
            axes.remove(0)
        };
        Ok(Access {
            n,
            step,
            outer: axes,
        })
    }

    /// Where the run of this number begins.
    #[inline(always)]
    fn run(&self, mut i: usize) -> usize {
        let mut at = 0;
        for (n, stride) in &self.outer {
            at += i % n * stride;
            i /= n;
        }
        at
    }

    /// Loads the elements from `at` on.
    #[inline(always)]
    fn load<const SIZE: usize>(&self, data: &[[u8; SIZE]], mut at: usize, mut to: &mut [f32]) {
        while !to.is_empty() {
            let (run, first) = (at / self.n, at % self.n);
            let n = to.len().min(self.n - first);
            let from = self.run(run) + first * self.step;
            let (now, rest) = to.split_at_mut(n);
            match self.step {
                0 => {
                    if let Some(x) = data.get(from) {
                        now.fill(number(x));
                    }
                }
                1 => {
                    let data = data.get(from..from + n).unwrap_or(&[]);
                    for (to, x) in now.iter_mut().zip(data) {
                        *to = number(x);
                    }
                }
                step => {
                    let data = data.get(from..).unwrap_or(&[]);
                    for (to, x) in now.iter_mut().zip(data.iter().step_by(step)) {
                        *to = number(x);
                    }
                }
            }
            (at, to) = (at + n, rest);
        }
    }
}

/// A little-endian f32, or a truth value.
#[inline(always)]
fn number<const SIZE: usize>(x: &[u8; SIZE]) -> f32 {
    match SIZE {
        1 => f32::from(u8::from(x.first() != Some(&0))),
        _ => f32::get(x),
    }
}

impl Map {
    /// The map that computes the last of the nodes, for each of which there
    /// is the shape of its result. For an input there is its shape and the
    /// one it broadcasts to; all of those have as many elements.
    pub(crate) fn new(nodes: &[Node], len: usize, inputs: &[(Dims, Dims)]) -> Result<Map> {
        let accesses = inputs.iter().map(|(from, to)| Access::new(from, to));
        let mut map = Map {
            len,
            insts: Vec::new(),
            inputs: accesses.collect::<Result<_>>()?,
            consts: Vec::new(),
            registers: 0,
            cost: 0,
        };
        for arg in nodes.iter().flat_map(|n| &n.args) {
            if let Arg::Const(x) = arg {
                map.constant(*x);
            }
        }
        map.registers = map.consts.len();
        // The last node that reads each value.
        let mut last_node = vec![0; nodes.len()];
        let mut last_input = vec![0; inputs.len()];
        for (i, node) in nodes.iter().enumerate() {
            for arg in &node.args {
                let last = match arg {
                    Arg::Node(n) => last_node.get_mut(*n),
                    Arg::Input(n) => last_input.get_mut(*n),
                    Arg::Const(_) => None,
                };
                if let Some(last) = last {
                    *last = i;
                }
            }
        }
        let mut free = Vec::new();
        let (mut of_node, mut of_input) = (Vec::new(), vec![None; inputs.len()]);
        for (i, node) in nodes.iter().enumerate() {
            let mut args = [0; 3];
            for (to, arg) in args.iter_mut().zip(&node.args) {
                *to = match arg {
                    Arg::Const(x) => map.constant(*x),
                    Arg::Node(n) => match of_node.get(*n) {
                        Some(r) => *r,
                        None => bail!(InvalidOp, "an operation before its operands"),
                    },
                    Arg::Input(n) => match of_input.get_mut(*n) {
                        Some(Some(r)) => *r,
                        Some(slot) => {
                            let r = map.register(&mut free);
                            *slot = Some(r);
                            map.insts.push(Inst {
                                op: Op::Load,
                                to: r,
                                args: [*n, 0, 0],
                            });
                            map.cost += 20;
                            r
                        }
                        None => bail!(InvalidOp, "an operand that is not there"),
                    },
                };
            }
            let to = map.register(&mut free);
            map.insts.push(Inst {
                op: Op::Prim(node.op),
                to,
                args,
            });
            map.cost += cost(node.op);
            of_node.push(to);
            // What nothing reads any more, once.
            for (k, arg) in node.args.iter().enumerate() {
                let (last, r) = match arg {
                    Arg::Node(n) => (last_node.get(*n), of_node.get(*n).copied()),
                    Arg::Input(n) => (last_input.get(*n), of_input.get(*n).copied().flatten()),
                    Arg::Const(_) => continue,
                };
                let again = args.iter().take(k).any(|a| Some(*a) == r);
                if let (Some(r), true, false) = (r, last == Some(&i), again) {
                    free.push(r);
                }
            }
        }
        Ok(map)
    }

    fn register(&mut self, free: &mut Vec<usize>) -> usize {
        free.pop().unwrap_or_else(|| {
            self.registers += 1;
            self.registers - 1
        })
    }

    /// The register of a constant.
    fn constant(&mut self, x: f32) -> usize {
        let same = |c: &f32| c.to_bits() == x.to_bits();
        self.consts.iter().position(same).unwrap_or_else(|| {
            self.consts.push(x);
            self.consts.len() - 1
        })
    }

    /// How many blocks there are, and nanoseconds for each, or so.
    pub(crate) fn blocks(&self) -> (usize, usize) {
        (self.len.div_ceil(BLOCK), self.cost)
    }

    /// Grows a thread's memory to what [`Map::run`] needs.
    pub(crate) fn ready(&self, own: &mut Vec<Register>) -> Result<()> {
        super::composite::sized(own, self.registers)?;
        Ok(())
    }

    /// Computes some of the blocks.
    pub(crate) fn run(
        &self,
        blocks: Range<usize>,
        inputs: &[TensorRef<'_>],
        level: Level,
        own: &mut Vec<Register>,
        out: &mut [u8],
    ) -> Result<()> {
        level.run(Blocks {
            map: self,
            first: blocks.start * BLOCK,
            inputs,
            registers: super::composite::sized(own, self.registers)?,
            out: out.as_chunks_mut().0,
        });
        Ok(())
    }
}

struct Blocks<'a> {
    map: &'a Map,
    first: usize,
    inputs: &'a [TensorRef<'a>],
    registers: &'a mut [Register],
    out: &'a mut [[u8; 4]],
}

impl Job for Blocks<'_> {
    type Out = ();

    #[inline(always)]
    fn run<S: Simd>(self, _: S) {
        let map = self.map;
        for (r, x) in self.registers.iter_mut().zip(&map.consts) {
            r.0.fill(*x);
        }
        let mut at = self.first;
        for out in self.out.chunks_mut(BLOCK) {
            let n = out.len();
            let mut last = 0;
            for inst in &map.insts {
                let (low, rest) = self.registers.split_at_mut(inst.to.min(map.registers));
                let Some((Register(to), high)) = rest.split_first_mut() else {
                    return;
                };
                last = inst.to;
                let to = to.get_mut(..n).unwrap_or(&mut []);
                match inst.op {
                    Op::Load => {
                        let [i, ..] = inst.args;
                        if let (Some(x), Some(a)) = (self.inputs.get(i), map.inputs.get(i)) {
                            match x.dtype {
                                DType::BOOL => a.load::<1>(x.data.as_chunks().0, at, to),
                                _ => a.load::<4>(x.data.as_chunks().0, at, to),
                            }
                        }
                    }
                    Op::Prim(op) => {
                        let mut args = [&[][..]; 3];
                        for (arg, r) in args.iter_mut().zip(inst.args) {
                            let r = match r.checked_sub(inst.to + 1) {
                                Some(r) => high.get(r),
                                None => low.get(r),
                            };
                            *arg = r.and_then(|r| r.0.get(..n)).unwrap_or(&[]);
                        }
                        compute(op, args, to);
                    }
                }
            }
            if let Some(r) = self.registers.get(last) {
                for (to, x) in out.iter_mut().zip(&r.0) {
                    *to = x.to_le_bytes();
                }
            }
            at += n;
        }
    }
}

#[inline(always)]
fn compute(op: Opcode, [a, b, c]: [&[f32]; 3], to: &mut [f32]) {
    // Not with closures, which would not be compiled for the instructions
    // of the caller.
    macro_rules! each {
        ($x:ident => $y:expr) => {
            for (to, $x) in to.iter_mut().zip(a) {
                let $x = *$x;
                *to = $y;
            }
        };
        ($x:ident, $y:ident => $z:expr) => {
            for ((to, $x), $y) in to.iter_mut().zip(a).zip(b) {
                let ($x, $y) = (*$x, *$y);
                *to = $z;
            }
        };
    }
    match op {
        Opcode::NEG => each!(x => f32::from_bits(x.to_bits() ^ 1 << 31)),
        Opcode::TRUNC => each!(x => x.trunc()),
        Opcode::RECIP => each!(x => 1.0 / x),
        Opcode::SQRT => each!(x => x.sqrt()),
        Opcode::EXP2 => each!(x => exp2(x)),
        Opcode::LOG2 => each!(x => math::log2(f64::from(x)) as f32),
        Opcode::SIN => each!(x => math::sin(f64::from(x)) as f32),
        Opcode::ADD => each!(x, y => x + y),
        Opcode::MUL => each!(x, y => x * y),
        Opcode::MAX => each!(x, y => max(x, y)),
        Opcode::POW => each!(x, y => math::pow(f64::from(x), f64::from(y)) as f32),
        Opcode::CMPLT => each!(x, y => if x < y { 1.0 } else { 0.0 }),
        Opcode::CMPEQ => each!(x, y => if x == y { 1.0 } else { 0.0 }),
        Opcode::WHERE => {
            for (((to, a), b), c) in to.iter_mut().zip(a).zip(b).zip(c) {
                *to = if *a != 0.0 { *b } else { *c };
            }
        }
        _ => {}
    }
}

/// The larger; NaN if either is, and +0 for zeros of two signs.
#[inline(always)]
fn max(x: f32, y: f32) -> f32 {
    let larger = if (x > y) | x.is_nan() { x } else { y };
    let same = f32::from_bits(x.to_bits() & y.to_bits());
    if x == y {
        same
    } else {
        larger
    }
}

/// `2^x` to within 2 units in the last place, and exact for whole numbers.
#[inline(always)]
fn exp2(x: f32) -> f32 {
    // Added and taken away, it rounds to a whole number, which is then in
    // the low bits of the sum.
    const MAGIC: f32 = 12_582_912.0;
    // Beyond these the result is 0 or infinite. NaN stays NaN.
    let x = if x < -151.0 { -151.0 } else { x };
    let x = if x > 129.0 { 129.0 } else { x };
    let sum = x + MAGIC;
    let r = x - (sum - MAGIC);
    let n = (sum.to_bits() as i32).wrapping_sub(MAGIC.to_bits() as i32);
    let mut y = 1.525_273_4e-5;
    for c in [
        1.540_353e-4,
        1.333_355_8e-3,
        9.618_129e-3,
        5.550_411e-2,
        0.240_226_5,
        std::f32::consts::LN_2,
        1.0,
    ] {
        y = y * r + c;
    }
    // In two steps, of which only the second rounds.
    let half = n >> 1;
    let power = |n: i32| f32::from_bits((n.wrapping_add(127) as u32) << 23);
    y * power(half) * power(n.wrapping_sub(half))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::kernels::eval;
    use crate::random::{bits, bytes, Rand};
    use crate::tensor::TensorMut;

    #[test]
    fn exp2_is_close() {
        let step = if cfg!(debug_assertions) { 40_009 } else { 401 };
        for b in (0..=u32::MAX).step_by(step) {
            let x = f32::from_bits(b);
            let (y, want) = (exp2(x), math::exp2(f64::from(x)));
            if x.is_nan() {
                assert!(y.is_nan());
                continue;
            }
            let near = want as f32;
            if near.is_infinite() {
                assert_eq!(y, near, "{x}");
                continue;
            }
            // A unit in the last place, of subnormals too.
            let unit = f64::from(f32::from_bits(near.to_bits() + 1)) - f64::from(near);
            let off = (f64::from(y) - want).abs() / unit.min(f64::from(f32::MAX));
            assert!(off <= 2.0, "2^{x} is {want:e}, not {y:e}: {off}");
        }
        for n in -149..128 {
            assert_eq!(exp2(n as f32), 2f64.powi(n) as f32);
        }
    }

    /// Random programs give the bits of the primitives one after another.
    #[test]
    fn maps_give_the_bits_of_their_primitives() {
        const UNARY: [Opcode; 6] = [
            Opcode::NEG,
            Opcode::TRUNC,
            Opcode::RECIP,
            Opcode::SQRT,
            Opcode::LOG2,
            Opcode::SIN,
        ];
        const BINARY: [Opcode; 6] = [
            Opcode::ADD,
            Opcode::MUL,
            Opcode::MAX,
            Opcode::CMPLT,
            Opcode::CMPEQ,
            Opcode::POW,
        ];
        let mut r = Rand(0x7E57_AB1E_0DD5_EED5);
        for case in 0..if cfg!(debug_assertions) { 60 } else { 1500 } {
            let shape: Vec<usize> = (0..r.upto(4)).map(|_| r.upto(12)).collect();
            let len: usize = shape.iter().product();
            // The second is a truth value for `where`.
            let inputs: Vec<(Vec<usize>, DType, Vec<u8>)> = (0..1 + r.upto(4))
                .map(|i| {
                    let small = shape.iter().map(|n| if r.once_in(3) { 1 } else { *n });
                    let small: Vec<usize> = small.collect();
                    let n = small.iter().product();
                    if i == 1 {
                        let data = (0..n).map(|_| r.upto(3) as u8 - 1).collect();
                        return (small, DType::BOOL, data);
                    }
                    let mut x = r.floats(n);
                    for x in &mut x {
                        *x *= [1.0, 100.0, 1e-39][r.upto(3) - 1];
                        if r.once_in(9) {
                            *x = [0.0, -0.0, f32::NAN, f32::INFINITY, -1.0][r.upto(5) - 1];
                        }
                    }
                    (small, DType::F32, bytes(&x))
                })
                .collect();
            let refs: Vec<TensorRef<'_>> = inputs
                .iter()
                .map(|(shape, dtype, data)| TensorRef {
                    dtype: *dtype,
                    shape,
                    data,
                })
                .collect();
            let (mut nodes, mut values): (Vec<Node>, Vec<(DType, Vec<u8>)>) = Default::default();
            let ones = vec![1; shape.len()];
            for i in 0..r.upto(12) {
                let last = i == 0 || r.once_in(2);
                let mut pick = |bools: bool| loop {
                    let arg = match r.upto(3) {
                        1 if !nodes.is_empty() => Arg::Node(match last {
                            true => nodes.len() - 1,
                            false => r.upto(nodes.len()) - 1,
                        }),
                        2 if !bools => Arg::Const(r.float() * 4.0),
                        _ => Arg::Input(if bools { 1 } else { r.upto(inputs.len()) - 1 }),
                    };
                    let dtype = match arg {
                        Arg::Node(n) => {
                            let (dtype, _): &(DType, _) = &values[n];
                            *dtype
                        }
                        Arg::Input(n) => inputs[n].1,
                        Arg::Const(_) => DType::F32,
                    };
                    if (dtype == DType::BOOL) == bools {
                        break arg;
                    }
                };
                let args = match i % 3 {
                    0 => vec![pick(false)],
                    1 => vec![pick(false), pick(false)],
                    _ => vec![pick(true), pick(false), pick(false)],
                };
                let op = match args.len() {
                    1 => UNARY[r.upto(6) - 1],
                    2 => BINARY[r.upto(6) - 1],
                    _ => Opcode::WHERE,
                };
                let mut consts = vec![];
                for a in &args {
                    if let Arg::Const(x) = a {
                        consts.push(x.to_le_bytes());
                    }
                }
                let mut consts = consts.iter();
                let operands: Vec<TensorRef<'_>> = args
                    .iter()
                    .map(|a| match a {
                        Arg::Node(n) => TensorRef {
                            dtype: values[*n].0,
                            shape: &shape,
                            data: &values[*n].1,
                        },
                        Arg::Input(n) => refs[*n],
                        Arg::Const(_) => TensorRef {
                            dtype: DType::F32,
                            shape: &ones,
                            data: consts.next().unwrap(),
                        },
                    })
                    .collect();
                // Of operands that all broadcast, the result is no smaller:
                // the test takes only the values of the whole shape.
                let whole = |axis: usize| {
                    let sizes = operands.iter().map(|t| t.shape[axis]);
                    sizes.max() == Some(shape[axis])
                };
                if !(0..shape.len()).all(whole) {
                    continue;
                }
                let dtype = match op {
                    Opcode::CMPLT | Opcode::CMPEQ => DType::BOOL,
                    _ => DType::F32,
                };
                let mut data = vec![0; len * dtype.block_bytes() as usize];
                let mut out = TensorMut {
                    dtype,
                    shape: &shape,
                    data: &mut data,
                };
                eval(op, std::iter::empty(), &operands, &mut out).unwrap();
                values.push((dtype, data));
                nodes.push(Node { op, args });
            }
            while nodes.len() > 1 && values.last().unwrap().0 == DType::BOOL {
                nodes.pop();
                values.pop();
            }
            if values.last().is_none_or(|v| v.0 == DType::BOOL) {
                continue;
            }
            let whole = Dims::new(&shape).unwrap();
            let shapes: Vec<_> = inputs
                .iter()
                .map(|(s, ..)| (Dims::new(s).unwrap(), whole))
                .collect();
            let map = Map::new(&nodes, len, &shapes).unwrap();
            let want = values.last().unwrap().1.as_chunks().0;
            let want: Vec<_> = want.iter().map(|x| bits(f32::from_le_bytes(*x))).collect();
            let first = r.upto(map.blocks().0) - 1;
            for level in Level::all() {
                let mut out = vec![0xAA; (len - first * BLOCK) * 4];
                let mut own = Vec::new();
                let blocks = first..map.blocks().0;
                map.run(blocks, &refs, level, &mut own, &mut out).unwrap();
                let out = out.as_chunks().0.iter();
                let out: Vec<_> = out.map(|x| bits(f32::from_le_bytes(*x))).collect();
                assert_eq!(
                    out,
                    want[first * BLOCK..],
                    "{case} {level:?} {shape:?} {nodes:?}"
                );
            }
        }
    }
}
