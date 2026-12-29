//! Random numbers for tests, the same ones each time.

pub(crate) struct Rand(pub(crate) u64);

impl Rand {
    pub(crate) fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0 >> 11
    }

    /// A number from 1 to `n`.
    pub(crate) fn upto(&mut self, n: usize) -> usize {
        1 + (self.next() % n as u64) as usize
    }

    /// True once in `n` times.
    pub(crate) fn once_in(&mut self, n: usize) -> bool {
        self.upto(n) == n
    }

    pub(crate) fn float(&mut self) -> f32 {
        (self.next() >> 20) as f32 / (1u64 << 32) as f32 - 0.5
    }

    /// Numbers from -0.5 to 0.5.
    pub(crate) fn floats(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.float()).collect()
    }

    pub(crate) fn fill(&mut self, to: &mut [u8]) {
        to.iter_mut().for_each(|to| *to = self.next() as u8);
    }
}

/// Little-endian f32s.
pub(crate) fn bytes(x: &[f32]) -> Vec<u8> {
    x.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// The bits of a number. Any NaN is one NaN: which of its many forms comes
/// out of a sum is not defined.
pub(crate) fn bits(x: f32) -> u32 {
    if x.is_nan() {
        1 << 31 | 1
    } else {
        x.to_bits()
    }
}
