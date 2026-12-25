//! Vectors of eight f32s or i32s, or of 32 bytes, for the inner loops of
//! the fast paths: with the CPU's own vector instructions where it has
//! them, and in plain Rust otherwise.
//!
//! With `sha256_hw.rs` this is the only module of the crate that contains
//! `unsafe`. All of it is calls to instructions that the build target does
//! not promise, which is sound exactly when the CPU has them. A [`Simd`]
//! type is proof of that: only [`Level::detect`] makes one, after asking
//! the CPU. No function here takes a pointer or reads memory other than
//! through a reference to an array of the right size. The loops that use
//! these vectors are ordinary safe Rust.
//!
//! Each operation is defined exactly, rounding included, so every
//! implementation gives the same bits (the tests compare them), and a model
//! gives the same results on every CPU.

use crate::float::f16_to_f32;

/// Operations on vectors. The lanes of 32 bytes are taken in order, four to
/// each lane of eight.
pub(crate) trait Simd: Copy {
    /// 32 bytes.
    type B: Copy;
    /// 8 i32s.
    type I: Copy;
    /// 8 f32s.
    type F: Copy;

    fn bytes(self, x: &[u8; 32]) -> Self::B;
    /// The low 4 bits of each of 16 bytes, and then the high ones, less 8.
    fn nibbles(self, x: &[u8; 16]) -> Self::B;
    /// The low 4 bits of each byte.
    fn low(self, x: Self::B) -> Self::B;
    /// The high 4 bits of each byte.
    fn high(self, x: Self::B) -> Self::B;
    /// `lo | (bits << 4)` for the 2 bits from bit `N` of each byte of
    /// `bits`.
    fn six<const N: i32>(self, lo: Self::B, bits: Self::B) -> Self::B;
    /// The sums of 4 products of i8s; those of x are not -128.
    fn dot(self, w: Self::B, x: Self::B) -> Self::I;
    /// The sums of 4 products of a byte of at most 63 and an i8, times a
    /// factor: `by[0]` for the first 16 bytes and `by[1]` for the rest.
    fn dot_by(self, w: Self::B, x: Self::B, by: [i16; 2]) -> Self::I;
    fn ints(self) -> Self::I;
    fn add_i(self, a: Self::I, b: Self::I) -> Self::I;
    fn to_f(self, x: Self::I) -> Self::F;

    fn splat(self, x: f32) -> Self::F;
    fn load(self, x: &[f32; 8]) -> Self::F;
    /// 8 little-endian f16s.
    fn half(self, x: &[u8; 16]) -> Self::F;
    fn store(self, x: Self::F) -> [f32; 8];
    fn add(self, a: Self::F, b: Self::F) -> Self::F;
    fn mul(self, a: Self::F, b: Self::F) -> Self::F;
    fn sub(self, a: Self::F, b: Self::F) -> Self::F;
    fn div(self, a: Self::F, b: Self::F) -> Self::F;
    /// `a` if it is the larger, otherwise `b`: `b` if either is NaN.
    fn max(self, a: Self::F, b: Self::F) -> Self::F;
    /// As `max`, with the smaller.
    fn min(self, a: Self::F, b: Self::F) -> Self::F;
    /// `a` where the sign of `x` is positive and `b` where it is negative.
    fn by_sign(self, x: Self::F, a: Self::F, b: Self::F) -> Self::F;
    /// `2^x` for whole numbers from -126 to 127.
    fn pow2(self, x: Self::F) -> Self::F;
    /// 8 little-endian f32s.
    fn load_le(self, x: &[u8; 32]) -> Self::F;
    fn store_le(self, x: Self::F, to: &mut [u8; 32]);

    #[inline(always)]
    fn abs(self, x: Self::F) -> Self::F {
        self.by_sign(x, x, self.sub(self.splat(0.0), x))
    }

    /// `e^x * 2^K` for x from about -87 - 0.69 K to 88 - 0.69 K, and the
    /// value at the nearer end outside it; to within 4 units in the last
    /// place. For NaN, some number.
    #[inline(always)]
    fn exp<const K: i32>(self, x: Self::F) -> Self::F {
        const LN2: f32 = std::f32::consts::LN_2;
        // ln 2 in two parts; products of the first with n are exact.
        const HIGH: f32 = 355.0 / 512.0;
        const LOW: f32 = -2.121_944_4e-4;
        // Added and taken away, it rounds to a whole number.
        const MAGIC: f32 = 12_582_912.0;
        let k = K as f32;
        let x = self.max(x, self.splat((-125.9 - k) * LN2));
        let x = self.min(x, self.splat((127.4 - k) * LN2));
        let magic = self.splat(MAGIC);
        let n = self.mul_add(x, self.splat(std::f32::consts::LOG2_E), magic);
        let n = self.sub(n, magic);
        let r = self.sub(x, self.mul(n, self.splat(HIGH)));
        let r = self.sub(r, self.mul(n, self.splat(LOW)));
        let mut y = self.splat(1.0 / 5040.0);
        for c in [
            1.0 / 720.0,
            1.0 / 120.0,
            1.0 / 24.0,
            1.0 / 6.0,
            0.5,
            1.0,
            1.0,
        ] {
            y = self.mul_add(y, r, self.splat(c));
        }
        self.mul(y, self.pow2(self.add(n, self.splat(k))))
    }

    /// tanh to within a few units in the last place of 1.
    #[inline(always)]
    fn tanh(self, x: Self::F) -> Self::F {
        let one = self.splat(1.0);
        let t = self.exp::<0>(self.mul(self.abs(x), self.splat(-2.0)));
        let above = self.by_sign(x, self.sub(one, t), self.sub(t, one));
        self.div(above, self.add(one, t))
    }

    /// Asks for memory that will be read soon to be brought close.
    #[inline(always)]
    fn prefetch(self, _: &[u8]) {}

    /// `a * b + c`, rounded twice: never fused, as not every CPU can.
    #[inline(always)]
    fn mul_add(self, a: Self::F, b: Self::F, c: Self::F) -> Self::F {
        self.add(self.mul(a, b), c)
    }

    /// The sum of the lanes, those four apart first, then two, then one.
    #[inline(always)]
    fn sum(self, x: Self::F) -> f32 {
        let [a, b, c, d, e, f, g, h] = self.store(x);
        ((a + e) + (c + g)) + ((b + f) + (d + h))
    }
}

/// The vector instructions to use, which this CPU is known to have.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Level(Kind);

/// Private, so that no other module can claim a level.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Kind {
    Plain,
    #[cfg(target_arch = "x86_64")]
    Avx2,
}

/// Work that runs on whichever vectors the CPU has. `run` must be
/// `#[inline(always)]`, to be compiled for their instructions.
pub(crate) trait Job {
    type Out;
    fn run<S: Simd>(self, s: S) -> Self::Out;
}

impl Level {
    /// The best level this CPU has.
    pub(crate) fn detect() -> Level {
        #[cfg(target_arch = "x86_64")]
        {
            if std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("f16c")
            {
                return Level(Kind::Avx2);
            }
        }
        Level(Kind::Plain)
    }

    /// Every level this CPU has, to test each.
    #[cfg(test)]
    pub(crate) fn all() -> Vec<Level> {
        let mut all = vec![Level(Kind::Plain), Level::detect()];
        all.dedup();
        all
    }

    #[inline]
    pub(crate) fn run<J: Job>(self, job: J) -> J::Out {
        match self.0 {
            Kind::Plain => job.run(Plain),
            #[cfg(target_arch = "x86_64")]
            // SAFETY: this kind is made only by `detect`, which has found
            // the features `x86::run` is compiled for on this CPU.
            #[allow(unsafe_code)]
            Kind::Avx2 => unsafe { x86::run(job) },
        }
    }
}

/// Vectors as arrays.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Plain;

#[inline(always)]
fn zip<A: Copy, B: Copy, C: Copy + Default, const N: usize>(
    a: [A; N],
    b: [B; N],
    f: impl Fn(A, B) -> C,
) -> [C; N] {
    let mut c = [C::default(); N];
    for ((c, a), b) in c.iter_mut().zip(a).zip(b) {
        *c = f(a, b);
    }
    c
}

impl Simd for Plain {
    type B = [u8; 32];
    type I = [i32; 8];
    type F = [f32; 8];

    #[inline(always)]
    fn bytes(self, x: &[u8; 32]) -> [u8; 32] {
        *x
    }

    #[inline(always)]
    fn nibbles(self, x: &[u8; 16]) -> [u8; 32] {
        let mut y = [0; 32];
        let (lo, hi) = y.split_at_mut(16);
        for ((lo, hi), x) in lo.iter_mut().zip(hi).zip(x) {
            *lo = (x & 0xF).wrapping_sub(8);
            *hi = (x >> 4).wrapping_sub(8);
        }
        y
    }

    #[inline(always)]
    fn low(self, x: [u8; 32]) -> [u8; 32] {
        x.map(|x| x & 0xF)
    }

    #[inline(always)]
    fn high(self, x: [u8; 32]) -> [u8; 32] {
        x.map(|x| x >> 4)
    }

    #[inline(always)]
    fn six<const N: i32>(self, lo: [u8; 32], bits: [u8; 32]) -> [u8; 32] {
        zip(lo, bits, |lo, b| lo | ((b >> N) & 3) << 4)
    }

    #[inline(always)]
    fn dot(self, w: [u8; 32], x: [u8; 32]) -> [i32; 8] {
        let mut y = [0; 8];
        for ((y, w), x) in y.iter_mut().zip(w.chunks_exact(4)).zip(x.chunks_exact(4)) {
            for (w, x) in w.iter().zip(x) {
                *y += i32::from(*w as i8) * i32::from(*x as i8);
            }
        }
        y
    }

    #[inline(always)]
    fn dot_by(self, w: [u8; 32], x: [u8; 32], [a, b]: [i16; 2]) -> [i32; 8] {
        let y = self.dot(w, x);
        zip(y, [a, a, a, a, b, b, b, b], |y, by| y * i32::from(by))
    }

    #[inline(always)]
    fn ints(self) -> [i32; 8] {
        [0; 8]
    }

    #[inline(always)]
    fn add_i(self, a: [i32; 8], b: [i32; 8]) -> [i32; 8] {
        zip(a, b, |a, b| a.wrapping_add(b))
    }

    #[inline(always)]
    fn to_f(self, x: [i32; 8]) -> [f32; 8] {
        x.map(|x| x as f32)
    }

    #[inline(always)]
    fn splat(self, x: f32) -> [f32; 8] {
        [x; 8]
    }

    #[inline(always)]
    fn load(self, x: &[f32; 8]) -> [f32; 8] {
        *x
    }

    #[inline(always)]
    fn half(self, x: &[u8; 16]) -> [f32; 8] {
        let mut y = [0.0; 8];
        for (y, x) in y.iter_mut().zip(x.chunks_exact(2)) {
            if let Some(x) = x.first_chunk() {
                *y = f16_to_f32(u16::from_le_bytes(*x));
            }
        }
        y
    }

    #[inline(always)]
    fn store(self, x: [f32; 8]) -> [f32; 8] {
        x
    }

    #[inline(always)]
    fn add(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        zip(a, b, |a, b| a + b)
    }

    #[inline(always)]
    fn mul(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        zip(a, b, |a, b| a * b)
    }

    #[inline(always)]
    fn sub(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        zip(a, b, |a, b| a - b)
    }

    #[inline(always)]
    fn div(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        zip(a, b, |a, b| a / b)
    }

    #[inline(always)]
    fn max(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        zip(a, b, |a, b| if a > b { a } else { b })
    }

    #[inline(always)]
    fn min(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        zip(a, b, |a, b| if a < b { a } else { b })
    }

    #[inline(always)]
    fn by_sign(self, x: [f32; 8], a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        let ab = zip(a, b, |a, b| (a, b));
        zip(x, ab, |x, (a, b)| if x.is_sign_negative() { b } else { a })
    }

    #[inline(always)]
    fn pow2(self, x: [f32; 8]) -> [f32; 8] {
        x.map(|x| f32::from_bits((x as i32).wrapping_add(127).wrapping_shl(23) as u32))
    }

    #[inline(always)]
    fn load_le(self, x: &[u8; 32]) -> [f32; 8] {
        let mut y = [0.0; 8];
        for (y, x) in y.iter_mut().zip(x.chunks_exact(4)) {
            if let Some(x) = x.first_chunk() {
                *y = f32::from_le_bytes(*x);
            }
        }
        y
    }

    #[inline(always)]
    fn store_le(self, x: [f32; 8], to: &mut [u8; 32]) {
        for (y, x) in to.chunks_exact_mut(4).zip(x) {
            y.copy_from_slice(&x.to_le_bytes());
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86 {
    use super::{Job, Simd};
    use std::arch::x86_64::*;

    /// Vectors in AVX2 registers. Only [`run`] makes one.
    #[derive(Clone, Copy, Debug)]
    pub(super) struct Avx2(());

    /// # Safety
    /// The CPU must support AVX2 and F16C.
    #[target_feature(enable = "avx2,f16c")]
    pub(super) unsafe fn run<J: Job>(job: J) -> J::Out {
        job.run(Avx2(()))
    }

    /// Calls instructions of AVX, AVX2 or F16C.
    macro_rules! cpu {
        ($e:expr) => {
            // SAFETY: an `Avx2` exists only inside `run`, whose caller has
            // made sure of the CPU features. Loads and stores are given a
            // reference to an array of the size they access, and need no
            // alignment.
            unsafe { $e }
        };
    }

    impl Simd for Avx2 {
        type B = __m256i;
        type I = __m256i;
        type F = __m256;

        #[inline(always)]
        fn bytes(self, x: &[u8; 32]) -> __m256i {
            cpu!(_mm256_loadu_si256(x.as_ptr().cast()))
        }

        #[inline(always)]
        fn nibbles(self, x: &[u8; 16]) -> __m256i {
            cpu!({
                let x = _mm_loadu_si128(x.as_ptr().cast());
                let x =
                    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(x), _mm_srli_epi16::<4>(x));
                let x = _mm256_and_si256(x, _mm256_set1_epi8(0xF));
                _mm256_sub_epi8(x, _mm256_set1_epi8(8))
            })
        }

        #[inline(always)]
        fn low(self, x: __m256i) -> __m256i {
            cpu!(_mm256_and_si256(x, _mm256_set1_epi8(0xF)))
        }

        #[inline(always)]
        fn high(self, x: __m256i) -> __m256i {
            self.low(cpu!(_mm256_srli_epi16::<4>(x)))
        }

        #[inline(always)]
        fn six<const N: i32>(self, lo: __m256i, bits: __m256i) -> __m256i {
            cpu!({
                let two = _mm256_and_si256(_mm256_srli_epi16::<N>(bits), _mm256_set1_epi8(3));
                _mm256_or_si256(lo, _mm256_slli_epi16::<4>(two))
            })
        }

        #[inline(always)]
        fn dot(self, w: __m256i, x: __m256i) -> __m256i {
            // The instruction takes unsigned times signed, so w's signs move
            // to x. Two products of at most 128 * 127 fit an i16.
            cpu!({
                let pairs = _mm256_maddubs_epi16(_mm256_abs_epi8(w), _mm256_sign_epi8(x, w));
                _mm256_madd_epi16(pairs, _mm256_set1_epi16(1))
            })
        }

        #[inline(always)]
        fn dot_by(self, w: __m256i, x: __m256i, by: [i16; 2]) -> __m256i {
            cpu!({
                let by = _mm256_set_m128i(_mm_set1_epi16(by[1]), _mm_set1_epi16(by[0]));
                _mm256_madd_epi16(_mm256_maddubs_epi16(w, x), by)
            })
        }

        #[inline(always)]
        fn ints(self) -> __m256i {
            cpu!(_mm256_setzero_si256())
        }

        #[inline(always)]
        fn add_i(self, a: __m256i, b: __m256i) -> __m256i {
            cpu!(_mm256_add_epi32(a, b))
        }

        #[inline(always)]
        fn to_f(self, x: __m256i) -> __m256 {
            cpu!(_mm256_cvtepi32_ps(x))
        }

        #[inline(always)]
        fn splat(self, x: f32) -> __m256 {
            cpu!(_mm256_set1_ps(x))
        }

        #[inline(always)]
        fn load(self, x: &[f32; 8]) -> __m256 {
            cpu!(_mm256_loadu_ps(x.as_ptr()))
        }

        #[inline(always)]
        fn half(self, x: &[u8; 16]) -> __m256 {
            cpu!(_mm256_cvtph_ps(_mm_loadu_si128(x.as_ptr().cast())))
        }

        #[inline(always)]
        fn store(self, x: __m256) -> [f32; 8] {
            let mut y = [0.0; 8];
            cpu!(_mm256_storeu_ps(y.as_mut_ptr(), x));
            y
        }

        #[inline(always)]
        fn add(self, a: __m256, b: __m256) -> __m256 {
            cpu!(_mm256_add_ps(a, b))
        }

        #[inline(always)]
        fn mul(self, a: __m256, b: __m256) -> __m256 {
            cpu!(_mm256_mul_ps(a, b))
        }

        #[inline(always)]
        fn sub(self, a: __m256, b: __m256) -> __m256 {
            cpu!(_mm256_sub_ps(a, b))
        }

        #[inline(always)]
        fn div(self, a: __m256, b: __m256) -> __m256 {
            cpu!(_mm256_div_ps(a, b))
        }

        #[inline(always)]
        fn max(self, a: __m256, b: __m256) -> __m256 {
            cpu!(_mm256_max_ps(a, b))
        }

        #[inline(always)]
        fn min(self, a: __m256, b: __m256) -> __m256 {
            cpu!(_mm256_min_ps(a, b))
        }

        #[inline(always)]
        fn by_sign(self, x: __m256, a: __m256, b: __m256) -> __m256 {
            cpu!(_mm256_blendv_ps(a, b, x))
        }

        #[inline(always)]
        fn pow2(self, x: __m256) -> __m256 {
            cpu!({
                let n = _mm256_add_epi32(_mm256_cvttps_epi32(x), _mm256_set1_epi32(127));
                _mm256_castsi256_ps(_mm256_slli_epi32::<23>(n))
            })
        }

        #[inline(always)]
        fn load_le(self, x: &[u8; 32]) -> __m256 {
            cpu!(_mm256_loadu_ps(x.as_ptr().cast()))
        }

        #[inline(always)]
        fn store_le(self, x: __m256, to: &mut [u8; 32]) {
            cpu!(_mm256_storeu_ps(to.as_mut_ptr().cast(), x))
        }

        #[inline(always)]
        fn prefetch(self, x: &[u8]) {
            for line in x.chunks(64) {
                cpu!(_mm_prefetch::<_MM_HINT_T0>(line.as_ptr().cast()));
            }
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    /// Every operation, on some lanes, as bits. Any NaN is one NaN: which
    /// of its many forms comes out is not defined.
    struct Each<'a> {
        a: &'a [f32; 8],
        b: &'a [f32; 8],
        w: &'a [u8; 32],
        x: &'a [u8; 32],
    }

    impl Job for Each<'_> {
        type Out = Vec<[u32; 8]>;
        #[inline(always)]
        fn run<S: Simd>(self, s: S) -> Self::Out {
            let bits = |x: S::F| {
                s.store(x)
                    .map(|x| if x.is_nan() { 1 << 31 | 1 } else { x.to_bits() })
            };
            let ints = |x: S::I| s.store(s.to_f(x)).map(f32::to_bits);
            let (a, b) = (s.load(self.a), s.load(self.b));
            let (w, x) = (s.bytes(self.w), s.bytes(self.x));
            let (half, other) = (
                self.w.first_chunk::<16>().unwrap(),
                self.x.last_chunk::<16>().unwrap(),
            );
            // Whole numbers, as `pow2` takes.
            let whole = s.load(&self.a.map(|x| x.clamp(-126.0, 127.0).round()));
            let mut le = [0; 32];
            s.store_le(a, &mut le);
            let six = s.six::<2>(s.low(w), x);
            vec![
                bits(s.add(a, b)),
                bits(s.sub(a, b)),
                bits(s.mul(a, b)),
                bits(s.div(a, b)),
                bits(s.max(a, b)),
                bits(s.min(a, b)),
                bits(s.by_sign(a, b, whole)),
                bits(s.abs(a)),
                bits(s.mul_add(a, b, a)),
                bits(s.exp::<0>(a)),
                bits(s.exp::<-1>(b)),
                bits(s.tanh(a)),
                bits(s.pow2(whole)),
                bits(s.half(half)),
                bits(s.half(other)),
                bits(s.load_le(&le)),
                [s.sum(a); 8].map(|x| if x.is_nan() { 1 } else { x.to_bits() }),
                ints(s.dot(w, x)),
                ints(s.add_i(s.dot(w, x), s.dot(s.high(w), x))),
                ints(s.dot(s.nibbles(half), x)),
                ints(s.dot_by(six, x, [-32, 31])),
                ints(s.dot_by(s.low(x), x, [9, -7])),
            ]
        }
    }

    #[test]
    fn every_level_gives_the_same_bits() {
        let mut r = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            (r >> 32) as u32
        };
        let odd = [
            0.0,
            -0.0,
            1e-45,
            -1e-39,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            88.0,
            -87.5,
            -103.9,
            0.5,
        ];
        let levels = Level::all();
        for i in 0..20_000 {
            let mut lanes = || {
                [0; 8].map(|_: u32| match (next() % 4, next()) {
                    (0, v) => odd[v as usize % odd.len()],
                    (1, v) => f32::from_bits(v),
                    (_, v) => (v as i32 as f32) / (1 << 24) as f32,
                })
            };
            let (a, b) = (lanes(), lanes());
            let mut w = [0u8; 32].map(|_| next() as u8);
            let mut x = [0u8; 32].map(|_| (next() as u8).max(1));
            // Activations are never -128.
            x.iter_mut().filter(|x| **x == 128).for_each(|x| *x = 127);
            if i % 16 == 0 {
                w = [[0x80, 0xFF, 0x7F][i / 16 % 3]; 32];
                x = [[0x81, 0x7F][i / 16 % 2]; 32];
            }
            let done: Vec<_> = levels
                .iter()
                .map(|l| {
                    l.run(Each {
                        a: &a,
                        b: &b,
                        w: &w,
                        x: &x,
                    })
                })
                .collect();
            assert!(done.windows(2).all(|d| d[0] == d[1]), "{a:?} {b:?}");
        }
    }

    #[test]
    fn every_half_converts() {
        struct All;
        impl Job for All {
            type Out = Vec<u32>;
            #[inline(always)]
            fn run<S: Simd>(self, s: S) -> Vec<u32> {
                let bytes: Vec<u8> = (0..=u16::MAX).flat_map(u16::to_le_bytes).collect();
                let chunks = bytes.chunks_exact(16);
                chunks
                    .flat_map(|x| s.store(s.half(x.first_chunk().unwrap())))
                    .map(|x| if x.is_nan() { 1 } else { x.to_bits() })
                    .collect()
            }
        }
        let want: Vec<u32> = (0..=u16::MAX)
            .map(f16_to_f32)
            .map(|x| if x.is_nan() { 1 } else { x.to_bits() })
            .collect();
        for l in Level::all() {
            assert!(l.run(All) == want, "{l:?}");
        }
    }
}
