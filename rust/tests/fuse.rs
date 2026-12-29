//! Fast paths merge the steps of a graph, such as the many of a pooling, or
//! a convolution and what follows it. Whether they do depends on what else
//! reads the values in between; what comes out must not.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use common::graphs::{float, int, ints, Build};
use mim::graph::AttrBuf;
use mim::interp::Program;
use mim::{DType, File, Opcode, Tensor, ValueKind};

const F: DType = DType::F32;

struct Rand(u64);

impl Rand {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 >> 11
    }

    fn below(&mut self, n: i64) -> i64 {
        (self.next() % n as u64) as i64
    }

    /// True once in `n` times.
    fn once(&mut self, n: i64) -> bool {
        self.below(n) == 0
    }

    fn tensor(&mut self, shape: &[i64]) -> Tensor {
        let n: i64 = shape.iter().product();
        // Few values, so that some are equal, and both zeros.
        let odd = [-0.0, 0.0, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        let one = |r: &mut Rand| match r.below(400) {
            i @ 0..5 => odd[i as usize],
            _ => (r.below(1 << 12) - 2048) as f32 / 512.0,
        };
        Tensor {
            dtype: F,
            shape: shape.iter().map(|&n| n as usize).collect(),
            data: (0..n).flat_map(|_| one(self).to_le_bytes()).collect(),
        }
    }
}

type Shape = Vec<i64>;

/// A graph on images, and what it is given.
struct Net {
    b: Build,
    r: Rand,
    /// Values to go on from.
    vals: Vec<(u32, Shape)>,
    feeds: Vec<(String, Tensor)>,
}

impl Net {
    fn input(&mut self, shape: &[i64]) -> u32 {
        let name = format!("x{}", self.feeds.len());
        let id = self.b.input(0, &name, F, shape);
        self.feeds.push((name, self.r.tensor(shape)));
        id
    }

    fn op(&mut self, op: Opcode, x: &[u32], shape: &[i64], attrs: Vec<AttrBuf>) -> u32 {
        self.b.op(0, op, x, (F, shape), attrs)
    }

    fn some(&mut self) -> (u32, Shape) {
        let last = self.vals.len() as i64 - 1;
        // More often one of the last.
        let i = last - self.r.below(3.min(last + 1)) * self.r.below(2);
        self.vals[i as usize].clone()
    }

    fn shrink(&mut self, x: u32, shape: &mut Shape, ax: usize, from: i64, to: i64) -> u32 {
        let (mut begin, mut end) = (vec![0; shape.len()], shape.clone());
        (begin[ax], end[ax]) = (from, to);
        if self.r.once(2) {
            // To the end, whatever that is.
            for (i, e) in end.iter_mut().enumerate() {
                *e = if i == ax { *e } else { -1 };
            }
        }
        shape[ax] = to - from;
        let attrs = vec![ints("begin", &begin), ints("end", &end)];
        self.op(Opcode::SHRINK, &[x], shape, attrs)
    }

    fn reshape(&mut self, x: u32, shape: &[i64]) -> u32 {
        self.op(Opcode::RESHAPE, &[x], shape, vec![ints("shape", shape)])
    }

    /// `n` elements of an axis from `start` on, `step` apart, as importers
    /// write it.
    fn strided(&mut self, x: u32, shape: &mut Shape, ax: usize, [start, n, step]: [i64; 3]) -> u32 {
        let y = self.shrink(x, shape, ax, start, start + n * step);
        if step == 1 {
            return y;
        }
        let mut split = shape.clone();
        split[ax] = n;
        split.insert(ax + 1, step);
        let y = self.reshape(y, &split);
        let y = self.shrink(y, &mut split, ax + 1, 0, 1);
        shape[ax] = n;
        let shape = shape.clone();
        self.reshape(y, &shape)
    }

    /// Pooling as importers write it, most of the time.
    fn pool(&mut self) {
        let (x, shape) = self.some();
        let odd = self.r.once(3);
        // The kernel, stride, dilation, and padding before and after.
        let axis = |r: &mut Rand, n: i64| loop {
            let [k, s, d] = [1 + r.below(3), 1 + r.below(3), 1 + r.below(2)];
            let [lo, hi] = [r.below(3), r.below(3)];
            let room = n + lo + hi - (k - 1) * d - 1;
            if room >= 0 {
                return ([k, s, d], [lo, hi + s - 1], room / s + 1);
            }
        };
        let ([kh, sh, dh], v, ho) = axis(&mut self.r, shape[2]);
        let ([kw, sw, dw], u, wo) = axis(&mut self.r, shape[3]);
        let mut from = shape.clone();
        let mut y = x;
        if [v, u] != [[0; 2]; 2] {
            from[2] += v[0] + v[1];
            from[3] += u[0] + u[1];
            let value = [0.0, f64::NEG_INFINITY, 0.5][self.r.below(3) as usize];
            let pads = [0, 0, 0, 0, v[0], v[1], u[0], u[1]];
            let mut attrs = vec![ints("pads", &pads)];
            if value != 0.0 || self.r.once(2) {
                attrs.push(float("value", value));
            }
            y = self.op(Opcode::PAD, &[x], &from.clone(), attrs);
        }
        let op = [Opcode::MAX, Opcode::ADD][self.r.below(2) as usize];
        let mut taps: Vec<_> = (0..kh * kw).map(|i| [i / kw * dh, i % kw * dw]).collect();
        if odd && self.r.once(3) {
            // Not a window, or not in order.
            let (i, j) = (self.r.below(kh * kw), self.r.below(kh * kw));
            taps.swap(i as usize, j as usize);
            if self.r.once(2) {
                taps.truncate(1 + i as usize);
            }
        }
        let mut all = None;
        for [row, column] in taps {
            let mut shape = from.clone();
            let mut step = |s| if odd && self.r.once(10) { 1 } else { s };
            let (sh, sw) = (step(sh), step(sw));
            let t = self.strided(y, &mut shape, 2, [row, ho, sh]);
            let t = self.strided(t, &mut shape, 3, [column, wo, sw]);
            let op = match odd && self.r.once(10) {
                true => [Opcode::MUL, Opcode::MAX, Opcode::ADD][self.r.below(3) as usize],
                false => op,
            };
            let y = match all {
                None => t,
                Some(a) if odd && self.r.once(20) => self.op(op, &[t, a], &shape, vec![]),
                Some(a) => self.op(op, &[a, t], &shape, vec![]),
            };
            if odd && self.r.once(4) {
                // Something else reads part of it.
                let one = [y, t][self.r.below(2) as usize];
                self.vals.push((one, shape.clone()));
            }
            all = Some(y);
        }
        let shape = vec![shape[0], shape[1], ho, wo];
        let y = all.unwrap();
        self.vals.push((y, shape.clone()));
        if self.r.once(3) {
            let y = self.reshape(y, &shape);
            self.vals.push((y, shape));
        }
    }

    fn conv(&mut self) {
        let (x, shape) = self.some();
        let groups = [1, shape[1]][self.r.below(2) as usize];
        let filters = groups * (1 + self.r.below(9));
        let k = |r: &mut Rand, n: i64| 1 + r.below(n.min(3));
        let (kh, kw) = (k(&mut self.r, shape[2]), k(&mut self.r, shape[3]));
        let w = self.input(&[filters, shape[1] / groups, kh, kw]);
        let (sh, sw) = (1 + self.r.below(2), 1 + self.r.below(2));
        let pads = [0; 4].map(|_| self.r.below(2));
        let out = vec![
            shape[0],
            filters,
            (shape[2] + pads[0] + pads[1] - kh) / sh + 1,
            (shape[3] + pads[2] + pads[3] - kw) / sw + 1,
        ];
        let mut inputs = vec![x, w];
        if self.r.once(2) {
            inputs.push(self.input(&[filters]));
        }
        let attrs = vec![
            ints("strides", &[sh, sw]),
            ints("pads", &pads),
            int("groups", groups),
        ];
        let y = self.b.call(0, "conv2d.v1", &inputs, (F, &out), attrs);
        self.vals.push((y, out));
    }

    /// An elementwise operation, with a value or an input of some shape.
    fn elementwise(&mut self) {
        let (x, shape) = self.some();
        let op = [Opcode::ADD, Opcode::MUL, Opcode::MAX][self.r.below(3) as usize];
        let same: Vec<_> = self.vals.iter().filter(|v| v.1 == shape).collect();
        let other = match self.r.below(6) {
            0 => same[self.r.below(same.len() as i64) as usize].0,
            i => {
                let mut to = shape.clone();
                match i {
                    1 => to = vec![1; 4],
                    2 => to = vec![1, shape[1], 1, 1],
                    3 => to[..2].fill(1),
                    4 => to[self.r.below(4) as usize] = 1,
                    _ => {}
                }
                self.input(&to)
            }
        };
        let inputs = [[x, other], [other, x]][self.r.below(2) as usize];
        let y = self.op(op, &inputs, &shape, vec![]);
        self.vals.push((y, shape));
    }
}

/// A graph with some of these in it. No value is an output yet.
fn net(seed: u64, convolutions: bool) -> Net {
    let mut net = Net {
        b: Build::new(),
        r: Rand(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1),
        vals: vec![],
        feeds: vec![],
    };
    let shape = [1, 1, 3, 3].map(|n| n + net.r.below(5 * n - 3));
    let x = net.input(&shape);
    net.vals.push((x, shape.to_vec()));
    for _ in 0..2 + net.r.below(8) {
        match net.r.below(4) {
            0 => net.pool(),
            1 if convolutions => net.conv(),
            _ => net.elementwise(),
        }
    }
    net
}

/// The model of a graph, with the values that `kept` picks as outputs, named
/// by their number.
fn model(net: &Net, kept: impl Fn(usize) -> bool) -> Option<Vec<u8>> {
    let mut b = Build::new();
    b.g = net.b.g.clone();
    let made = |v: &mim::graph::ValueBuf| v.kind == ValueKind::Intermediate;
    let ids: Vec<usize> = (0..b.g.values.len())
        .filter(|i| made(&b.g.values[*i]))
        .collect();
    for i in ids.into_iter().filter(|i| kept(*i)) {
        b.output(0, &format!("y{i}"), i as u32);
    }
    (!b.g.subgraphs[0].outputs.is_empty()).then(|| b.bytes())
}

type Named = Vec<(String, Vec<u8>)>;

fn run(bytes: &[u8], feeds: &[(String, Tensor)], fast: bool, threads: usize) -> Named {
    let file = File::parse(bytes).unwrap();
    let program = Program::load(&file).unwrap().fast_paths(fast);
    let feeds: Vec<_> = feeds.iter().map(|(n, t)| (n.as_str(), t.view())).collect();
    program.with_threads(threads, |w| {
        let mut s = w.session().unwrap();
        s.run(&feeds).unwrap();
        // The second run finds what the first left in its buffers.
        let out = s.run(&feeds).unwrap();
        let bits = |t: &[u8]| {
            // Which of its many forms a NaN has is not defined.
            let one = |x: &[u8]| f32::from_le_bytes(x.try_into().unwrap());
            let one = |x: &[u8]| if one(x).is_nan() { f32::NAN } else { one(x) };
            t.chunks_exact(4)
                .flat_map(|x| one(x).to_le_bytes())
                .collect()
        };
        out.iter().map(|(n, t)| (n.into(), bits(t.data))).collect()
    })
}

const TIMES: u64 = if cfg!(debug_assertions) { 150 } else { 3000 };

/// The outputs do not depend on which other values are outputs too, and so
/// cannot be merged away.
#[test]
fn merging_changes_no_bit() {
    for seed in 0..TIMES {
        let net = net(seed, true);
        let all = run(&model(&net, |_| true).unwrap(), &net.feeds, true, 1);
        let last = net.vals.last().unwrap().0 as usize;
        for (part, threads) in [(0, 1), (0, 3), (5, 1), (2, 1)] {
            let kept =
                |i: usize| i == last || part > 0 && (i as u64 * 7 + seed).is_multiple_of(part);
            let Some(bytes) = model(&net, kept) else {
                continue;
            };
            for (name, y) in run(&bytes, &net.feeds, true, threads) {
                let (_, want) = all.iter().find(|(n, _)| *n == name).unwrap();
                assert!(y == *want, "graph {seed}, one in {part}: {name} differs");
            }
        }
    }
}

/// Without convolutions, the bits are those of the primitives.
#[test]
fn pooling_gives_the_bits_of_the_primitives() {
    for seed in 0..TIMES {
        let net = net(seed, false);
        let last = net.vals.last().unwrap().0 as usize;
        for part in [1, 3, 1000] {
            let kept = |i: usize| i == last || (i as u64 * 7 + seed).is_multiple_of(part);
            let Some(bytes) = model(&net, kept) else {
                continue;
            };
            let want = run(&bytes, &net.feeds, false, 1);
            for threads in [1, 2] {
                let got = run(&bytes, &net.feeds, true, threads);
                assert!(got == want, "graph {seed}, one in {part} kept");
            }
        }
    }
}

/// Elementwise steps on values of which some broadcast to others, the
/// largest too large for one thread: the bits are those of the primitives.
#[test]
fn elementwise_steps_give_the_bits_of_the_primitives() {
    const UNARY: [Opcode; 4] = [Opcode::NEG, Opcode::RECIP, Opcode::SQRT, Opcode::TRUNC];
    const BINARY: [Opcode; 3] = [Opcode::ADD, Opcode::MUL, Opcode::MAX];
    for seed in 0..TIMES {
        let mut net = Net {
            b: Build::new(),
            r: Rand(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1),
            vals: vec![],
            feeds: vec![],
        };
        let large = if net.r.once(20) { 20_000 } else { 40 };
        let whole = [
            1 + net.r.below(5),
            1 + net.r.below(5),
            1 + net.r.below(large),
        ];
        for i in 0..3 {
            let shape: Shape = whole
                .iter()
                .map(|n| if i > 0 && net.r.once(2) { 1 } else { *n })
                .collect();
            let x = net.input(&shape);
            net.vals.push((x, shape));
        }
        for _ in 0..3 + net.r.below(12) {
            let ((x, a), (y, b)) = (net.some(), net.some());
            let (out, shape) = if net.r.once(2) {
                let op = UNARY[net.r.below(4) as usize];
                (net.op(op, &[x], &a, vec![]), a)
            } else {
                let op = BINARY[net.r.below(3) as usize];
                let shape: Shape = a.iter().zip(&b).map(|(a, b)| *a.max(b)).collect();
                (net.op(op, &[x, y], &shape, vec![]), shape)
            };
            net.vals.push((out, shape));
        }
        let last = net.vals.last().unwrap().0 as usize;
        for part in [1000, 4] {
            let kept = |i: usize| i == last || (i as u64 * 7 + seed).is_multiple_of(part);
            let bytes = model(&net, kept).unwrap();
            let want = run(&bytes, &net.feeds, false, 1);
            for threads in [1, 3] {
                let got = run(&bytes, &net.feeds, true, threads);
                assert!(
                    got == want,
                    "graph {seed}, one in {part} kept, {threads} threads"
                );
            }
        }
    }
}
