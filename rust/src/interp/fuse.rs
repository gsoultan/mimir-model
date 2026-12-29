//! Merges steps of a plan, so that a value which only the next step reads is
//! worked on while it is in a core's own cache, rather than written out and
//! read back.
//!
//! Pooling comes out of an importer as primitives: a pad, for each element
//! of the window a chain of `shrink`s that takes it for every output, and a
//! `max` or `add` of each with those before. [`pools`] finds these and makes
//! one step of them. [`merge`] then adds the elementwise operations that
//! follow a convolution or pooling to its step. [`maps`] makes one step of
//! those that are left and compute one value between them, such as the body
//! of a sigmoid.

use super::plan::{visit, PlanAttr, Step, StorageId, Work, T};
use super::MAX_INPUTS;
use crate::graph::{Attr, AttrValue, Ints, Opcode};
use crate::kernels::conv::{follows, Fast, With, MAX_THEN};
use crate::kernels::map::{self, Arg, Map, Node};
use crate::kernels::{broadcast, num_inputs, scalar};
use crate::tensor::Dims;
use crate::DType;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::sync::Arc;

/// Merges what it can in a block of steps and the blocks inside it. `kept`
/// tells which values are read by more than the steps, and `known` the bytes
/// of those that are constants.
pub(super) fn fuse<'k>(
    steps: &mut Vec<Step>,
    kept: &dyn Fn(StorageId) -> bool,
    known: &dyn Fn(&T) -> Option<&'k [u8]>,
) {
    for s in steps.iter_mut() {
        match &mut s.work {
            Work::While(l) => {
                fuse(&mut l.cond, kept, known);
                fuse(&mut l.body, kept, known);
            }
            Work::If(b) => {
                fuse(&mut b.then, kept, known);
                fuse(&mut b.other, kept, known);
            }
            _ => {}
        }
    }
    pools(steps, kept);
    merge(steps, kept);
    maps(steps, kept, known);
}

/// How often the steps name each value: twice if it is read once.
fn named(steps: &[Step]) -> HashMap<StorageId, usize> {
    let mut n = HashMap::new();
    for s in steps {
        visit(s, &mut |st| *n.entry(st).or_default() += 1);
    }
    n
}

/// Elements of a value: a box of them, a stride apart along each axis.
#[derive(Clone, Copy)]
struct View {
    of: T,
    first: usize,
    shape: Dims,
    strides: Dims,
}

impl View {
    /// All of it, unless it has no elements: then its other sizes may be
    /// out of all bounds.
    fn all(of: T) -> Option<View> {
        Some(View {
            of,
            first: 0,
            shape: of.shape,
            strides: Dims::strides(&of.shape).ok()?,
        })
        .filter(|v| !v.shape.contains(&0))
    }

    /// The same elements in another shape, if they are then still a stride
    /// apart along each axis.
    fn reshaped(mut self, to: &[usize]) -> Option<View> {
        if *self.shape == *to {
            return Some(self);
        }
        let mut strides = Dims::new(to).ok()?;
        let mut left = to.iter().zip(strides.iter_mut()).rev().peekable();
        let mut axes = self.shape.iter().zip(self.strides.iter()).rev().peekable();
        while let Some((&n, &stride)) = axes.next() {
            // Axes that follow each other without a gap are one.
            let mut size = n;
            while let Some((&n, _)) = axes.next_if(|(n, s)| **n == 1 || **s == size * stride) {
                size *= n;
            }
            let mut have = 1usize;
            while let Some((&n, s)) = left.next_if(|(n, _)| have < size || **n == 1) {
                *s = have * stride;
                have = have.checked_mul(n).filter(|have| *have <= size)?;
            }
            if have != size {
                return None;
            }
        }
        if left.next().is_some() {
            return None;
        }
        (self.shape, self.strides) = (Dims::new(to).ok()?, strides);
        Some(self)
    }

    /// The part of it that a `shrink` takes.
    fn shrunk(mut self, begin: Ints<'_>, end: Ints<'_>, to: &[usize]) -> Option<View> {
        let rank = self.shape.len();
        if begin.len() != rank || end.len() != rank || to.len() != rank {
            return None;
        }
        let axes = self.shape.iter_mut().zip(self.strides.iter()).zip(to);
        for (((n, stride), to), (b, e)) in axes.zip(begin.iter().zip(end.iter())) {
            let b = usize::try_from(b).ok()?;
            let e = if e == -1 {
                *n
            } else {
                usize::try_from(e).ok()?
            };
            if e > *n || e.checked_sub(b) != Some(*to) {
                return None;
            }
            self.first += b * stride;
            *n = *to;
        }
        Some(self)
    }
}

/// Views of one value, combined one after another.
struct Tree {
    op: Opcode,
    views: Vec<View>,
}

/// A value with something around it.
struct Padded {
    x: T,
    shape: Dims,
    before: Dims,
    value: f32,
}

/// Makes a step of each pooling, and drops the steps that it was made of
/// if nothing else reads what they compute.
fn pools(steps: &mut Vec<Step>, kept: &dyn Fn(StorageId) -> bool) {
    let mut names = named(steps);
    let mut views: HashMap<StorageId, View> = HashMap::new();
    let mut trees: HashMap<StorageId, (usize, Tree)> = HashMap::new();
    let mut padded: HashMap<StorageId, Padded> = HashMap::new();
    let mut combined: HashSet<StorageId> = HashSet::new();
    for (i, s) in steps.iter().enumerate() {
        let (Work::Prim(op, attrs), [y]) = (&s.work, s.outputs.as_slice()) else {
            continue;
        };
        if y.dtype != DType::F32 {
            continue;
        }
        let view = |t: &T| match views.get(&t.st) {
            Some(v) => v.reshaped(&t.shape),
            None => View::all(*t),
        };
        match (*op, s.inputs.as_slice(), attrs.as_slice()) {
            (Opcode::SHRINK, [x], [begin, end]) => {
                if let (Some(begin), Some(end)) = (ints(begin, "begin"), ints(end, "end")) {
                    if let Some(v) = view(x).and_then(|v| v.shrunk(begin, end, &y.shape)) {
                        views.insert(y.st, v);
                    }
                }
            }
            (Opcode::PAD, [x], attrs) => {
                if let Some(p) = pad(x, attrs, &y.shape) {
                    padded.insert(y.st, p);
                }
            }
            (Opcode::ADD | Opcode::MAX, [a, b], []) if *a.shape == *y.shape => {
                // Only parts: a value that is read whole is no window of it.
                let part = |t: &T| views.get(&t.st).and_then(|_| view(t));
                let Some(b) = part(b).filter(|b| *b.shape == *y.shape) else {
                    continue;
                };
                let like = |a: &View| a.of.st == b.of.st && *a.strides == *b.strides;
                let once = names.get(&a.st) == Some(&2) && !kept(a.st);
                let more = |t: &Tree| once && t.op == *op && t.views.first().is_some_and(like);
                let before = match trees.get(&a.st).is_some_and(|(_, t)| more(t)) {
                    true => trees.remove(&a.st).map(|(_, t)| t.views),
                    false => part(a).filter(like).map(|a| vec![a]),
                };
                if let Some(mut views) = before {
                    views.push(b);
                    trees.insert(y.st, (i, Tree { op: *op, views }));
                    combined.insert(y.st);
                }
            }
            _ => {}
        }
    }
    let mut any = false;
    for (i, tree) in trees.into_values() {
        if let (Some((fast, x)), Some(s)) = (pool(&tree, &padded), steps.get_mut(i)) {
            visit(s, &mut |st| *names.entry(st).or_default() -= 1);
            s.work = Work::FastConv(Box::new(fast), Vec::new());
            s.inputs = vec![x];
            visit(s, &mut |st| *names.entry(st).or_default() += 1);
            any = true;
        }
    }
    if any {
        // From the last to the first, so that what only they read goes too.
        let mut all: Vec<Step> = std::mem::take(steps);
        while let Some(s) = all.pop() {
            let unread = |t: &T| names.get(&t.st) == Some(&1) && !kept(t.st);
            let part = |t: &T| {
                let st = &t.st;
                views.contains_key(st) || padded.contains_key(st) || combined.contains(st)
            };
            if s.outputs.iter().all(|t| part(t) && unread(t)) && !s.outputs.is_empty() {
                visit(&s, &mut |st| *names.entry(st).or_default() -= 1);
            } else {
                steps.push(s);
            }
        }
        steps.reverse();
    }
}

fn ints<'a>(a: &'a PlanAttr, key: &str) -> Option<Ints<'a>> {
    match a.attr() {
        Attr {
            key: k,
            value: AttrValue::Ints(v),
        } if k == key => Some(v),
        _ => None,
    }
}

/// What a `pad` does, if its attributes are valid.
fn pad(x: &T, attrs: &[PlanAttr], to: &[usize]) -> Option<Padded> {
    let (pads, value) = match attrs {
        [p] => (p, AttrValue::Int(0)),
        [p, v] if v.attr().key == "value" => (p, v.attr().value),
        _ => return None,
    };
    let pads = ints(pads, "pads")?;
    if x.dtype != DType::F32 || pads.len() != 2 * x.rank() || to.len() != x.rank() {
        return None;
    }
    let mut before = Dims::default();
    let mut pads = pads.iter();
    for (n, to) in x.shape.iter().zip(to) {
        let lo = usize::try_from(pads.next()?).ok()?;
        let hi = usize::try_from(pads.next()?).ok()?;
        if n.checked_add(lo)?.checked_add(hi)? != *to {
            return None;
        }
        before.push(lo).ok()?;
    }
    let (value, _) = scalar(Opcode::PAD, 1, DType::F32, value).ok()?;
    Some(Padded {
        x: *x,
        shape: Dims::new(to).ok()?,
        before,
        value: f32::from_le_bytes(*value.first_chunk()?),
    })
}

/// The pooling of views that are the elements of a window: row after row
/// of it, a dilation apart, for every output the same.
fn pool(tree: &Tree, padded: &HashMap<StorageId, Padded>) -> Option<(Fast, T)> {
    let one = tree.views.first()?;
    // The planes of the value, and of the output.
    let [outer @ .., h, w] = &*one.of.shape else {
        return None;
    };
    let ([planes @ .., ho, wo], [apart @ .., down, along]) = (&*one.shape, &*one.strides) else {
        return None;
    };
    let mut stride = h.checked_mul(*w).filter(|n| *n > 0)?;
    for (n, s) in planes.iter().zip(apart).rev() {
        if *n != 1 && *s != stride {
            return None;
        }
        stride = stride.checked_mul(*n)?;
    }
    let count = |n: &[usize]| n.iter().try_fold(1usize, |a, n| a.checked_mul(*n));
    if count(planes)? != count(outer)? {
        return None;
    }
    if *ho == 0 || *wo == 0 {
        return None;
    }
    // An axis with one output has no stride.
    let down = if *ho == 1 { *w } else { *down };
    let along = if *wo == 1 { 1 } else { *along };
    if down == 0 || along == 0 || down % w != 0 {
        return None;
    }
    let sh = down / w;
    // Where the window's elements are for the first output.
    let at = |v: &View| {
        let (row, column) = (v.first / w, v.first % w);
        let inside = row + (ho - 1) * sh < *h && column + (wo - 1) * along < *w;
        inside.then_some([row, column])
    };
    let [row, column] = at(one)?;
    let taps = tree.views.iter().map(at).collect::<Option<Vec<_>>>()?;
    let kw = taps.iter().take_while(|t| t.first() == Some(&row)).count();
    let kh = taps.len() / kw;
    let dw = match taps.get(1).filter(|_| kw > 1) {
        Some([_, c]) => c.checked_sub(column).filter(|d| *d > 0)?,
        None => 1,
    };
    let dh = match taps.get(kw) {
        Some([r, _]) => r.checked_sub(row).filter(|d| *d > 0)?,
        None => 1,
    };
    let grid = (0..kh * kw).map(|i| [row + i / kw * dh, column + i % kw * dw]);
    if !taps.iter().copied().eq(grid) {
        return None;
    }
    // Read the value before it was padded, if it was.
    let mut x = one.of;
    let (mut from, mut before, mut outside) = ([*h, *w], [0, 0], 0.0);
    if let Some(p) = padded.get(&x.st).filter(|p| *p.shape == *x.shape) {
        if let ([zeros @ .., top, left], [.., h, w]) = (&*p.before, &*p.x.shape) {
            if *zeros.iter().max().unwrap_or(&0) == 0 && count(&p.x.shape)? > 0 {
                (from, before, outside) = ([*h, *w], [*top, *left], p.value);
                x = p.x;
            }
        }
    }
    let before = [before[0].checked_sub(row)?, before[1].checked_sub(column)?];
    let (images, channels) = match planes {
        [images @ .., channels] => (count(images)?, *channels),
        [] => (1, 1),
    };
    let rows = [[from[0], *ho, kh], [sh, dh, before[0]]];
    let columns = [[from[1], *wo, kw], [along, dw, before[1]]];
    let fast = Fast::pool(tree.op, outside, [images, channels], [rows, columns])?;
    Some((fast, x))
}

/// Adds elementwise steps to the convolution or pooling whose result they
/// work on.
fn merge(steps: &mut Vec<Step>, kept: &dyn Fn(StorageId) -> bool) {
    let names = named(steps);
    // The step that computes a value.
    let mut made: HashMap<StorageId, usize> = HashMap::new();
    let mut old: Vec<Option<Step>> = steps.drain(..).map(Some).collect();
    for i in 0..old.len() {
        let Some(mut s) = old.get_mut(i).and_then(Option::take) else {
            continue;
        };
        let once = |t: &T| names.get(&t.st) == Some(&2) && !kept(t.st);
        if let Some((op, with, value, other)) =
            elementwise(&s, |t| once(t).then(|| made.get(&t.st).copied()).flatten())
        {
            let base = old.get_mut(value).and_then(Option::take);
            if let Some(mut base) = base {
                if let Work::FastConv(_, then) = &mut base.work {
                    then.push((op, with));
                    base.inputs.push(other);
                    base.outputs = s.outputs;
                    s = base;
                }
            }
        }
        if let (Work::FastConv(_, then), [y]) = (&s.work, s.outputs.as_slice()) {
            if then.len() < MAX_THEN && s.inputs.len() < MAX_INPUTS {
                made.insert(y.st, i);
            }
        }
        if let Some(slot) = old.get_mut(i) {
            *slot = Some(s);
        }
    }
    steps.extend(old.into_iter().flatten());
}

/// The operation of an elementwise step that can follow the step `made`
/// names for one of its operands: how it takes the other operand, that
/// step, and the other operand.
fn elementwise(s: &Step, made: impl Fn(&T) -> Option<usize>) -> Option<(Opcode, With, usize, T)> {
    let (Work::Prim(op, attrs), [a, b], [y]) = (&s.work, s.inputs.as_slice(), s.outputs.as_slice())
    else {
        return None;
    };
    // One with attributes is an error, which running it finds.
    if !follows(*op)
        || !attrs.is_empty()
        || a.dtype != DType::F32
        || b.dtype != DType::F32
        || a.st == b.st
    {
        return None;
    }
    let value = |x: &T, other: &T| {
        let &[_, channels, rows, columns] = &*x.shape else {
            return None;
        };
        if *x.shape != *y.shape {
            return None;
        }
        let with = match &*other.shape {
            [1, 1, 1, 1] => With::One,
            [1, c, 1, 1] if *c == channels => With::Channel,
            [1, 1, r, c] if [*r, *c] == [rows, columns] => With::Plane,
            shape if *shape == *y.shape => With::Each,
            _ => return None,
        };
        Some((*op, with, made(x)?, *other))
    };
    // The one computed last, if either will do.
    [value(a, b), value(b, a)]
        .into_iter()
        .flatten()
        .max_by_key(|(_, _, at, _)| *at)
}

/// Whether a step can be part of a [`Map`]. It then has the shape of its
/// output; its operands broadcast to it.
fn mappable(s: &Step) -> bool {
    let (Work::Prim(op, attrs), [y]) = (&s.work, s.outputs.as_slice()) else {
        return false;
    };
    // One with attributes is an error, which running it finds.
    if !map::maps(*op) || !attrs.is_empty() || y.shape.contains(&0) {
        return false;
    }
    let (inputs, to) = match (op, s.inputs.as_slice()) {
        (&Opcode::WHERE, [c, rest @ ..]) if c.dtype == DType::BOOL => (rest, DType::F32),
        (&Opcode::WHERE, _) => return false,
        (&Opcode::CMPLT | &Opcode::CMPEQ, inputs) => (inputs, DType::BOOL),
        (_, inputs) => (inputs, DType::F32),
    };
    // Whatever the kernel would reject is left to it.
    let mut shapes = [&[][..]; 3];
    for (to, x) in shapes.iter_mut().zip(&s.inputs) {
        *to = &x.shape;
    }
    let n = s.inputs.len();
    y.dtype == to
        && inputs.iter().all(|x| x.dtype == DType::F32)
        && num_inputs(*op) == Some(n)
        && shapes
            .get(..n)
            .and_then(|s| broadcast(*op, s).ok())
            .is_some_and(|shape| *shape == *y.shape)
}

/// Makes one step of elementwise ones that compute one value: from the last
/// to the first, each takes in those whose result only it and those that it
/// already has read, element by element.
fn maps<'k>(
    steps: &mut Vec<Step>,
    kept: &dyn Fn(StorageId) -> bool,
    known: &dyn Fn(&T) -> Option<&'k [u8]>,
) {
    let names = named(steps);
    // The step that computes a value.
    let mut made: HashMap<StorageId, usize> = HashMap::new();
    for (i, s) in steps.iter().enumerate().filter(|(_, s)| mappable(s)) {
        made.extend(s.outputs.iter().map(|y| (y.st, i)));
    }
    let mut taken = vec![false; steps.len()];
    for root in (0..steps.len()).rev() {
        let Some(y) = steps.get(root).filter(|s| mappable(s)).and_then(one) else {
            continue;
        };
        if y.dtype != DType::F32 || taken.get(root) != Some(&false) {
            continue;
        }
        let Some(len) = y.shape.iter().try_fold(1usize, |n, d| n.checked_mul(*d)) else {
            continue;
        };
        // The steps of the map, and how often they read each value whole.
        let mut all = BTreeSet::from([root]);
        let mut reads: HashMap<StorageId, usize> = HashMap::new();
        let mut others: HashSet<(StorageId, Dims, Dims)> = HashSet::new();
        // Those that may be taken in, of which the last is looked at first:
        // whatever reads its result comes after it.
        let mut next = BTreeSet::new();
        let mut look = Some(root);
        while let Some(i) = look {
            let Some(s) = steps.get(i) else {
                break;
            };
            let Some(to) = one(s) else {
                break;
            };
            let whole = reads.get(&to.st).copied().unwrap_or(0);
            let ours = i == root || names.get(&to.st) == Some(&(whole + 1)) && !kept(to.st);
            let mut more = others.clone();
            more.retain(|(st, ..)| i == root || *st != to.st);
            for x in s.inputs.iter().filter(|x| single(x, known).is_none()) {
                more.insert((x.st, x.shape, to.shape));
            }
            // How many operands there will be is only known at the end:
            // those that others compute may still be taken in.
            if ours && more.len() <= MAX_INPUTS && all.len() < map::MOST {
                all.insert(i);
                others = more;
                for x in &s.inputs {
                    if *x.shape == *to.shape {
                        *reads.entry(x.st).or_default() += 1;
                        next.extend(made.get(&x.st).filter(|m| **m < i));
                    }
                }
            }
            look = next.pop_last();
        }
        let Some((map, inputs)) = map_of(steps, &all, len, known) else {
            continue;
        };
        for i in &all {
            if let Some(t) = taken.get_mut(*i) {
                *t = *i != root;
            }
        }
        if let Some(s) = steps.get_mut(root) {
            (s.work, s.inputs) = (Work::Map(Arc::new(map)), inputs);
        }
    }
    let mut taken = taken.into_iter();
    steps.retain(|_| taken.next() != Some(true));
}

/// The only output of a step.
fn one(s: &Step) -> Option<T> {
    match s.outputs.as_slice() {
        [y] => Some(*y),
        _ => None,
    }
}

/// The number that a constant is.
fn single<'k>(x: &T, known: &dyn Fn(&T) -> Option<&'k [u8]>) -> Option<f32> {
    let bytes = known(x).filter(|_| x.dtype == DType::F32)?;
    Some(f32::from_le_bytes(bytes.try_into().ok()?))
}

/// The map of some steps, and its inputs.
fn map_of<'k>(
    steps: &[Step],
    all: &BTreeSet<usize>,
    len: usize,
    known: &dyn Fn(&T) -> Option<&'k [u8]>,
) -> Option<(Map, Vec<T>)> {
    let mut nodes: Vec<Node> = Vec::new();
    let mut of: HashMap<StorageId, usize> = HashMap::new();
    let (mut inputs, mut shapes): (Vec<T>, Vec<(Dims, Dims)>) = Default::default();
    for s in all.iter().filter_map(|i| steps.get(*i)) {
        let (Work::Prim(op, _), Some(y)) = (&s.work, one(s)) else {
            return None;
        };
        let mut args = Vec::new();
        for x in &s.inputs {
            if let Some(n) = of.get(&x.st) {
                args.push(Arg::Node(*n));
            } else if let Some(x) = single(x, known) {
                args.push(Arg::Const(x));
            } else {
                let mut have = inputs.iter().zip(&shapes);
                let same = have.position(|(t, (from, to))| {
                    t.st == x.st && **from == *x.shape && **to == *y.shape
                });
                args.push(Arg::Input(same.unwrap_or(inputs.len())));
                if same.is_none() {
                    inputs.push(*x);
                    shapes.push((x.shape, y.shape));
                }
            }
        }
        of.insert(y.st, nodes.len());
        nodes.push(Node { op: *op, args });
    }
    Some((Map::new(&nodes, len, &shapes).ok()?, inputs))
}
