//! Merges the pairs of a word, the lowest rank first and of equal ranks the
//! leftmost.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// A span of the word. An absorbed one has `end` 0.
#[derive(Clone, Copy, Debug)]
pub(super) struct Part {
    pub(super) start: u32,
    pub(super) end: u32,
    /// What the span is to the vocabulary.
    pub(super) sym: u32,
}

/// Rank of a pair that does not merge.
const NEVER: u32 = u32::MAX;

/// A pair that can merge into `out`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Pair {
    rank: u32,
    left: u32,
    right: u32,
    /// Where its spans meet and end, to notice one an earlier merge changed.
    mid: u32,
    end: u32,
    out: u32,
}

/// Working memory, kept from word to word.
#[derive(Debug, Default)]
pub(super) struct Merger {
    pub(super) parts: Vec<Part>,
    /// Of short words: the rank and result of each part with the next.
    next: Vec<(u32, u32)>,
    /// Of long words: the parts before and after each, and the queue.
    links: Vec<(u32, u32)>,
    queue: BinaryHeap<Reverse<Pair>>,
}

/// The most parts a scan for the lowest rank is used for; it is faster than
/// a queue on a short word, but its time grows with the square of the
/// length.
const SHORT: usize = 48;

const NONE: u32 = u32::MAX;

impl Merger {
    /// Merges `parts` as far as `join`, which gives the rank and result of
    /// two adjacent spans, allows.
    #[inline]
    pub(super) fn run(&mut self, join: impl Fn(Part, Part) -> Option<(u32, u32)>) {
        if self.parts.len() <= SHORT {
            self.short(join);
        } else {
            self.long(join);
        }
    }

    #[inline]
    fn short(&mut self, join: impl Fn(Part, Part) -> Option<(u32, u32)>) {
        let parts = &mut self.parts;
        let rank = |l: Option<&Part>, r: Option<&Part>| match (l, r) {
            (Some(l), Some(r)) => join(*l, *r).unwrap_or((NEVER, 0)),
            _ => (NEVER, 0),
        };
        self.next.clear();
        for i in 1..parts.len() {
            self.next.push(rank(parts.get(i - 1), parts.get(i)));
        }
        loop {
            let (mut at, mut low) = (0, NEVER);
            for (i, (rank, _)) in self.next.iter().enumerate() {
                if *rank < low {
                    (at, low) = (i, *rank);
                }
            }
            if low == NEVER || at + 1 >= parts.len() {
                break;
            }
            let (_, out) = self.next.remove(at);
            let right = parts.remove(at + 1);
            if let Some(l) = parts.get_mut(at) {
                l.end = right.end;
                l.sym = out;
            }
            if let Some(n) = self.next.get_mut(at) {
                *n = rank(parts.get(at), parts.get(at + 1));
            }
            if let Some(before) = at.checked_sub(1) {
                if let Some(n) = self.next.get_mut(before) {
                    *n = rank(parts.get(before), parts.get(at));
                }
            }
        }
    }

    fn long(&mut self, join: impl Fn(Part, Part) -> Option<(u32, u32)>) {
        let Merger {
            parts,
            links,
            queue,
            ..
        } = self;
        let n = parts.len() as u32;
        links.clear();
        links.extend((0..n).map(|i| (i.wrapping_sub(1), if i + 1 < n { i + 1 } else { NONE })));
        queue.clear();
        let push = |parts: &[Part], queue: &mut BinaryHeap<_>, left: u32, right: u32| {
            let (Some(l), Some(r)) = (parts.get(left as usize), parts.get(right as usize)) else {
                return; // one of them is NONE
            };
            if let Some((rank, out)) = join(*l, *r) {
                queue.push(Reverse(Pair {
                    rank,
                    left,
                    right,
                    mid: l.end,
                    end: r.end,
                    out,
                }));
            }
        };
        for i in 1..n {
            push(parts, queue, i - 1, i);
        }
        while let Some(Reverse(p)) = queue.pop() {
            let (li, ri) = (p.left as usize, p.right as usize);
            let end = |i| parts.get(i).map(|p: &Part| p.end);
            if end(li) != Some(p.mid) || end(ri) != Some(p.end) {
                continue; // changed by an earlier merge
            }
            if let Some(l) = parts.get_mut(li) {
                l.end = p.end;
                l.sym = p.out;
            }
            if let Some(r) = parts.get_mut(ri) {
                r.end = 0;
            }
            let after = links.get(ri).map_or(NONE, |l| l.1);
            if let Some(l) = links.get_mut(li) {
                l.1 = after;
            }
            if let Some(a) = links.get_mut(after as usize) {
                a.0 = p.left;
            }
            let before = links.get(li).map_or(NONE, |l| l.0);
            push(parts, queue, before, p.left);
            push(parts, queue, p.left, after);
        }
        parts.retain(|p| p.end != 0);
    }
}
