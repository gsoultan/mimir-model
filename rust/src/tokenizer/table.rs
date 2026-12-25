//! Hash tables from strings and pairs to numbers, sized once.

use std::hash::{BuildHasher, RandomState};

/// Hashes with a seed of this process's own, so that a file cannot be made
/// to collide.
#[derive(Clone, Copy, Debug)]
pub(super) struct Seed(u64, u64);

impl Seed {
    pub(super) fn new() -> Seed {
        let s = RandomState::new();
        Seed(s.hash_one(0u8), s.hash_one(1u8) | 1)
    }

    #[inline]
    fn fold(self, a: u64, b: u64) -> u64 {
        let m = u128::from(a ^ self.0) * u128::from(b ^ self.1);
        m as u64 ^ (m >> 64) as u64
    }

    #[inline]
    pub(super) fn pair(self, l: u32, r: u32) -> u64 {
        self.fold(u64::from(l) << 32 | u64::from(r), 0x9E37_79B9_7F4A_7C15)
    }

    #[inline]
    pub(super) fn bytes(self, b: &[u8]) -> u64 {
        let word = |c: &[u8]| c.try_into().map_or(0, u64::from_le_bytes);
        let mut h = b.len() as u64;
        let mut chunks = b.chunks_exact(8);
        for c in &mut chunks {
            h = self.fold(h, word(c)).rotate_left(23);
        }
        let mut last = 0u64;
        for x in chunks.remainder() {
            last = last << 8 | u64::from(*x);
        }
        let h = self.fold(h, last);
        self.fold(h, 0x9E37_79B9_7F4A_7C15)
    }
}

/// A set of numbers found by the hash of what they stand for. A slot is
/// the number plus one, 0 when free, under 32 bits of the hash.
#[derive(Debug, Default)]
pub(super) struct Table {
    slots: Vec<u64>,
}

impl Table {
    /// A table for up to `n` entries.
    pub(super) fn new(n: usize) -> Table {
        Table {
            slots: vec![0; (n.max(1) * 2).next_power_of_two()],
        }
    }

    #[inline]
    fn probe(&self, hash: u64) -> impl Iterator<Item = usize> {
        let mask = self.slots.len().wrapping_sub(1);
        (0..self.slots.len()).map(move |i| (hash as usize).wrapping_add(i) & mask)
    }

    /// The entry with this hash that `is` says is the one.
    #[inline]
    pub(super) fn find(&self, hash: u64, is: impl Fn(u32) -> bool) -> Option<u32> {
        for i in self.probe(hash) {
            let slot = *self.slots.get(i)?;
            if slot == 0 {
                return None;
            }
            let id = (slot as u32).wrapping_sub(1);
            if slot >> 32 == hash >> 32 && is(id) {
                return Some(id);
            }
        }
        None
    }

    /// Adds an entry that is not there. `id` is below `u32::MAX`.
    pub(super) fn insert(&mut self, hash: u64, id: u32) {
        for i in self.probe(hash) {
            if let Some(slot @ 0) = self.slots.get_mut(i) {
                *slot = hash >> 32 << 32 | u64::from(id + 1);
                return;
            }
        }
    }
}

/// What a pair of symbols merges into, and when.
#[derive(Clone, Copy, Debug)]
pub(super) struct Merge {
    left: u32,
    right: u32,
    pub(super) rank: u32,
    pub(super) out: u32,
}

const FREE: Merge = Merge {
    left: u32::MAX,
    right: u32::MAX,
    rank: 0,
    out: 0,
};

/// The merges by their pairs.
#[derive(Debug)]
pub(super) struct Merges {
    slots: Vec<Merge>,
}

impl Merges {
    /// Room for up to `n` merges.
    pub(super) fn new(n: usize) -> Merges {
        Merges {
            slots: vec![FREE; (n.max(1) * 2).next_power_of_two()],
        }
    }

    /// The slot with the pair, or the free one where it would go.
    #[inline]
    fn slot(&self, seed: Seed, left: u32, right: u32) -> usize {
        let mask = self.slots.len().wrapping_sub(1);
        let mut i = seed.pair(left, right) as usize & mask;
        // At least half the slots are free, so this ends.
        while let Some(m) = self.slots.get(i) {
            if m.left == left && m.right == right || m.left == u32::MAX {
                break;
            }
            i = (i + 1) & mask;
        }
        i
    }

    #[inline]
    pub(super) fn get(&self, seed: Seed, left: u32, right: u32) -> Option<Merge> {
        let m = *self.slots.get(self.slot(seed, left, right))?;
        (m.left != u32::MAX).then_some(m)
    }

    /// Adds a merge, unless its pair has one, which ranks before it.
    pub(super) fn insert(&mut self, seed: Seed, left: u32, right: u32, rank: u32, out: u32) {
        let i = self.slot(seed, left, right);
        if let Some(m) = self.slots.get_mut(i) {
            if m.left == u32::MAX {
                *m = Merge {
                    left,
                    right,
                    rank,
                    out,
                };
            }
        }
    }
}
