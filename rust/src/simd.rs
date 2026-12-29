//! Vectors of f32s, of i32s and of bytes, for the inner loops of the fast
//! paths: with the CPU's own vector instructions where it has them, and in
//! plain Rust otherwise.
//!
//! With `sha256_hw.rs` and `map.rs` this is the only module of the crate that
//! contains `unsafe`; `simd/arm.rs` is the part of it for Arm. Nearly all of
//! it is calls to instructions that the build target does not promise, which
//! is sound exactly when the CPU has them. The types of `x86` and `arm` that
//! are [`Simd`] are proof of that: only [`Level::run`] makes them, for a
//! level that [`Level::detect`] found by asking the CPU. The rest is in two
//! places. The functions called `turned` turn squares of numbers through
//! pointers, which their callers make of arrays of the right size. And `amx`
//! multiplies tiles, by assembly, as Rust has no stable functions for that
//! yet; the system has to allow it, so it is asked once. (Three of Arm's
//! instructions are written in assembly for the same reason; they only
//! compute with registers.) No function that other modules can call takes a
//! pointer or reads memory other than through a reference to an array of the
//! right size. The loops that use these vectors are ordinary safe Rust.
//!
//! Each operation is defined exactly, rounding included, so every
//! implementation gives the same bits (the tests compare them), and a model
//! gives the same results on every CPU.

use crate::float::{bf16_to_f32, f16_to_f32};

/// 16 rows of 16 elements of 4 bytes.
pub(crate) type Square = [[[u8; 4]; 16]; 16];

/// 256 activations of each of 16 rows, as i8s: 4 of each row, then the next
/// 4 of each, and so on.
///
/// Like the other arrays that tiles are loaded from, it begins on a page of
/// memory. A load may have to wait for a store before it if the two are as
/// far apart as a multiple of 4096, which this keeps from happening by
/// chance.
#[derive(Clone, Debug, Default)]
#[repr(C, align(4096))]
pub(crate) struct Group(pub(crate) [[[[[u8; 32]; 2]; 4]; 4]; 4]);

/// 256 weights of a row, and what to multiply each 16 by.
pub(crate) type Scaled<'a> = (&'a [[[u8; 4]; 4]; 16], &'a [i16; 16]);

/// What goes with a [`Group`].
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub(crate) struct Margin {
    /// Sums of the activations of each row, in pairs: for each 32 of them
    /// if there are 4 pairs, and for each 16 if there are 8.
    pub(crate) sums: [[[i16; 2]; 16]; 8],
    /// The scale of each row.
    pub(crate) d: [f32; 16],
}

/// A row of a panel (see `kernels/dense.rs`): 64 columns of it.
#[derive(Clone, Copy, Debug)]
#[repr(C, align(64))]
pub(crate) struct Row(pub(crate) [f32; 64]);

/// Products of 16 rows of weights and as many of activations.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub(crate) struct Tile(pub(crate) [[f32; 16]; 16]);

/// The factors of 16 rows of weights.
#[derive(Clone, Debug)]
#[repr(C, align(64))]
pub(crate) struct Factors {
    /// The scale of each row, and what the scale of its minimums is.
    pub(crate) d: [[f32; 16]; 2],
    /// The minimum of each 32 weights of each row.
    pub(crate) mins: [[[i16; 2]; 4]; 16],
}

/// 256 weights of each of 16 rows, times their scales: the low bytes of all
/// of them, and then the high ones, which have the sign. Either has 64 of
/// each row, then the next 64 of each, and so on.
#[derive(Clone, Debug)]
#[repr(C, align(4096))]
pub(crate) struct Planes([[[[u8; 64]; 16]; 4]; 2]);

impl Default for Planes {
    fn default() -> Self {
        Planes([[[[0; 64]; 16]; 4]; 2])
    }
}

/// The sums of the products of [`Planes`] and a [`Group`]: of the low bytes
/// and of the high ones, for each row of weights with each of activations.
#[derive(Clone, Debug, Default)]
#[repr(C, align(2048))]
pub(crate) struct Sums([[[i32; 16]; 16]; 2]);

/// Arithmetic on vectors `V` of f32s, the same for each lane.
pub(crate) trait Floats<V: Copy>: Copy {
    fn splat(self, x: f32) -> V;
    fn add(self, a: V, b: V) -> V;
    fn mul(self, a: V, b: V) -> V;
    fn sub(self, a: V, b: V) -> V;
    fn div(self, a: V, b: V) -> V;
    /// `a` if it is the larger, otherwise `b`: `b` if either is NaN.
    fn max(self, a: V, b: V) -> V;
    /// As `max`, with the smaller.
    fn min(self, a: V, b: V) -> V;
    /// `a` where the sign of `x` is positive and `b` where it is negative.
    fn by_sign(self, x: V, a: V, b: V) -> V;
    /// `2^x` for whole numbers from -126 to 127.
    fn pow2(self, x: V) -> V;
    /// `y` with the low 9 bits of `n` added to its exponent: `y 2^k`, if both
    /// are normal numbers and `n` is `12_582_912 + k`, k being whole.
    fn raise(self, y: V, n: V) -> V;
    /// `a * b + c`, rounded once.
    fn fuse(self, a: V, b: V, c: V) -> V;

    /// `a * b + c`, rounded twice: never fused.
    #[inline(always)]
    fn mul_add(self, a: V, b: V, c: V) -> V {
        self.add(self.mul(a, b), c)
    }

    #[inline(always)]
    fn abs(self, x: V) -> V {
        self.by_sign(x, x, self.sub(self.splat(0.0), x))
    }

    /// `e^x * 2^K` for x from about -87 - 0.69 K to 88 - 0.69 K, and the
    /// value at the nearer end outside it; to within 4 units in the last
    /// place. NaN for NaN.
    #[inline(always)]
    fn exp<const K: i32>(self, x: V) -> V {
        const LN2: f32 = std::f32::consts::LN_2;
        // ln 2 in two parts; products of the first with n are exact.
        const HIGH: f32 = 355.0 / 512.0;
        const LOW: f32 = -2.121_944_4e-4;
        // Added and taken away, it rounds to a whole number.
        const MAGIC: f32 = 12_582_912.0;
        let k = K as f32;
        // The order matters: NaN stays NaN.
        let x = self.max(self.splat((-125.9 - k) * LN2), x);
        let x = self.min(self.splat((127.4 - k) * LN2), x);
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
    fn tanh(self, x: V) -> V {
        let one = self.splat(1.0);
        let t = self.exp::<0>(self.mul(self.abs(x), self.splat(-2.0)));
        let above = self.by_sign(x, self.sub(one, t), self.sub(t, one));
        self.div(above, self.add(one, t))
    }
}

/// Operations on vectors. The lanes of 32 bytes are taken in order, four to
/// each lane of eight.
pub(crate) trait Simd: Copy + Floats<<Self as Simd>::F> + Floats<<Self as Simd>::W> {
    /// 32 bytes.
    type B: Copy;
    /// 8 i32s.
    type I: Copy;
    /// 8 f32s.
    type F: Copy;
    /// 64 bytes.
    type BB: Copy;
    /// 16 i32s.
    type II: Copy;
    /// As many f32s as the widest registers have, [`Simd::WIDTH`]: for work
    /// that gives the same bits however many lanes share it.
    type W: Copy;
    /// 8 or 16.
    const WIDTH: usize;
    /// Whether products of bytes take negative weights too. If so, it saves
    /// taking weights for more than they are.
    const SIGNED: bool = false;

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
    /// Two vectors of bytes as one.
    fn join(self, low: Self::B, high: Self::B) -> Self::BB;
    fn pair(self, x: &[[u8; 32]; 2]) -> Self::BB;
    fn pair_of_ints(self) -> Self::II;
    /// Adds to `sums` what `dot_by` gives for each half, with a factor for
    /// each 16 bytes.
    fn add_dot_by(self, sums: Self::II, w: Self::BB, x: Self::BB, by: &[i16; 4]) -> Self::II;
    /// The same for those who only need the sum of all lanes: any lane may
    /// get any of the products. With x comes the sum of each 16 of its bytes.
    /// If `SMALL`, the first two factors are the same, and the last two.
    #[inline(always)]
    fn add_all_by<const SMALL: bool>(
        self,
        sums: Self::II,
        w: Self::BB,
        (x, _): (Self::BB, &[i16; 4]),
        by: &[i16; 4],
    ) -> Self::II {
        self.add_dot_by(sums, w, x, by)
    }
    fn halves(self, x: Self::II) -> [Self::I; 2];
    /// The sums of two products each.
    fn madd(self, a: &[i16; 16], b: &[i16; 16]) -> Self::I;
    /// Each byte twice.
    fn twice(self, x: [u8; 8]) -> [i16; 16];
    /// A little-endian f16, in each lane.
    fn splat_half(self, x: [u8; 2]) -> Self::F;
    fn add_i(self, a: Self::I, b: Self::I) -> Self::I;
    fn to_f(self, x: Self::I) -> Self::F;

    fn load(self, x: &[f32; 8]) -> Self::F;
    fn store(self, x: Self::F) -> [f32; 8];
    /// 8 little-endian f32s.
    fn load_le(self, x: &[u8; 32]) -> Self::F;
    fn store_le(self, x: Self::F, to: &mut [u8; 32]);

    /// The first `WIDTH` of x, if there are as many.
    fn wide(self, x: &[f32]) -> Option<Self::W>;
    /// The same for little-endian f32s.
    fn wide_le(self, x: &[[u8; 4]]) -> Option<Self::W>;
    /// And for f16s.
    fn wide_half(self, x: &[[u8; 2]]) -> Option<Self::W>;
    /// And for bf16s.
    fn wide_brain(self, x: &[[u8; 2]]) -> Option<Self::W>;
    /// Writes to the first `WIDTH` of `to`, if there are as many.
    fn put(self, x: Self::W, to: &mut [f32]);
    /// The same as little-endian f32s.
    fn put_le(self, x: Self::W, to: &mut [[u8; 4]]);
    /// Lanes 0, 2, 4 and so on of a and then of b.
    fn evens(self, a: Self::W, b: Self::W) -> Self::W;

    /// The low 4 bits of each of 32 bytes, and then the high ones.
    fn split(self, x: &[u8; 32]) -> Self::BB;
    /// 64 values of 6 bits: the low 4 of each byte of `low`, or the high 4
    /// if `HIGH`, and 2 of a byte of `high` above them. The first 32 values
    /// take bits 0 and 1 of those bytes and the others bits 2 and 3; if
    /// `HIGH`, bits 4 and 5, and 6 and 7.
    fn sixes<const HIGH: bool>(self, low: &[[u8; 32]; 2], high: &[u8; 32]) -> Self::BB;
    fn put_pair(self, x: Self::BB, to: &mut [[u8; 32]; 2]);
    /// `by` less for each byte.
    fn less(self, x: Self::BB, by: u8) -> Self::BB;
    /// Adds the products of R rows of 16 weights with 16 rows of 16
    /// activations, times a factor for each row of weights, to its sums, of
    /// which there is one for each row of activations.
    ///
    /// The weights are from 0 to 63, or to 15 if `SMALL`, or any i8s of at
    /// most 32 if they are `SIGNED`. The activations are i8s. `x` has 4 of
    /// each of their rows, and then the next 4.
    fn add_products<const R: usize, const SMALL: bool>(
        self,
        sums: &mut [Self::II; R],
        w: [&[[u8; 4]; 4]; R],
        by: [i16; R],
        x: &[[[u8; 32]; 2]; 4],
    );
    /// What [`Simd::add_products`] adds to 0 for all of a [`Group`] and R
    /// rows of 256 weights, with a factor for each 16 of them. If `SMALL`,
    /// the factors of each 32 are the same.
    #[inline(always)]
    fn block_products<const R: usize, const SMALL: bool>(
        self,
        w: [Scaled<'_>; R],
        x: &Group,
    ) -> [Self::II; R] {
        let mut sums = [self.pair_of_ints(); R];
        let (mut now, mut by) = ([&[[0; 4]; 4]; R], [0; R]);
        for (i, x) in x.0.as_flattened().iter().enumerate() {
            for ((now, by), (w, factors)) in now.iter_mut().zip(&mut by).zip(w) {
                if let (Some(w), Some(factor)) = (w.get(i), factors.get(i)) {
                    (*now, *by) = (w, *factor);
                }
            }
            self.add_products::<R, SMALL>(&mut sums, now, by, x);
        }
        sums
    }
    fn ints(self, x: Self::II) -> [i32; 16];
    /// Two little-endian f16s.
    fn two_halves(self, x: [u8; 4]) -> [f32; 2];
    /// Adds the sum of the products of each pair with `by`.
    fn add_pairs(self, sums: Self::II, x: &[[i16; 2]; 16], by: [i16; 2]) -> Self::II;
    /// Adds `(n * d[0] - m * d[1]) * by` to each y: n and m are converted,
    /// n is multiplied, and then each step is rounded once.
    fn settle(self, n: Self::II, m: Self::II, d: [f32; 2], by: &[f32; 16], y: &mut [f32; 16]);
    /// Does the same for one y, whose n and m are the sums of the lanes and
    /// whose d are f16s.
    fn settle_one(self, n: Self::I, m: Self::I, d: [u8; 4], by: f32, y: f32) -> f32;
    /// Rows to columns, for elements of 4 bytes.
    fn turn(self, x: &Square) -> Square;

    /// Instructions that multiply [`Planes`] and [`Group`]s, if the CPU has
    /// them besides the vectors.
    #[inline(always)]
    fn tiles(self) -> Option<Tiles> {
        None
    }

    /// Asks for memory that will be read soon to be brought close.
    #[inline(always)]
    fn prefetch(self, _: &[u8]) {}

    /// The same for memory that will be read a little later: it need not
    /// come as close.
    #[inline(always)]
    fn prefetch_near(self, _: &[u8]) {}

    /// Runs `job` in a function of its own, so that those who need the same
    /// share its code.
    fn call<J: Job>(self, job: J) -> J::Out;

    /// The first 8 of 16 lanes, plus the other 8; 0 if there are fewer.
    fn fold(self, x: &[Self::W]) -> Self::F;

    /// The sum of the lanes, those four apart first, then two, then one.
    #[inline(always)]
    fn sum(self, x: Self::F) -> f32 {
        let [a, b, c, d, e, f, g, h] = self.store(x);
        ((a + e) + (c + g)) + ((b + f) + (d + h))
    }

    /// [`Simd::sum`] of each.
    fn sums(self, x: [Self::F; 4]) -> [f32; 4];

    /// Rows to columns, in place.
    fn turn_tile(self, x: &mut Tile);

    /// Sets 16 columns of a panel to the rows of x: those from `16 * at` on.
    fn columns(self, x: &[[f32; 16]; 16], to: &mut [Row; 16], at: usize);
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
    #[cfg(target_arch = "x86_64")]
    Avx512,
    /// The same, and tiles.
    #[cfg(target_arch = "x86_64")]
    Amx(Tiles),
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    Neon,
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
                && std::arch::is_x86_feature_detected!("fma")
            {
                if std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512vnni")
                {
                    return Level(Kind::Avx512);
                }
                return Level(Kind::Avx2);
            }
        }
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if std::arch::is_aarch64_feature_detected!("neon")
            && std::arch::is_aarch64_feature_detected!("dotprod")
        {
            return Level(Kind::Neon);
        }
        Level(Kind::Plain)
    }

    /// This level, with tiles if the CPU has them. The first call asks the
    /// system to let this process use them, which is why `detect` does not.
    pub(crate) fn with_tiles(self) -> Level {
        #[cfg(target_arch = "x86_64")]
        if self.0 == Kind::Avx512 {
            if let Some(tiles) = Tiles::get() {
                return Level(Kind::Amx(tiles));
            }
        }
        self
    }

    /// Every level this CPU has, to test each.
    #[cfg(test)]
    pub(crate) fn all() -> Vec<Level> {
        let mut all = vec![Level(Kind::Plain)];
        let best = Level::detect();
        #[cfg(target_arch = "x86_64")]
        if best.0 == Kind::Avx512 {
            // Such a CPU has what the lower level needs too.
            all.push(Level(Kind::Avx2));
        }
        if best.0 != Kind::Plain {
            all.push(best);
        }
        if best.with_tiles() != best {
            all.push(best.with_tiles());
        }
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
            #[cfg(target_arch = "x86_64")]
            // SAFETY: as above, for `x86::run_512`.
            #[allow(unsafe_code)]
            Kind::Avx512 => unsafe { x86::run_512(job, None) },
            #[cfg(target_arch = "x86_64")]
            // SAFETY: `with_tiles` makes this kind of the one above.
            #[allow(unsafe_code)]
            Kind::Amx(tiles) => unsafe { x86::run_512(job, Some(tiles)) },
            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            // SAFETY: this kind is made only by `detect`, which has found
            // the features `arm::run` is compiled for on this CPU.
            #[allow(unsafe_code)]
            Kind::Neon => unsafe { arm::run(job) },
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

impl Floats<[f32; 8]> for Plain {
    #[inline(always)]
    fn splat(self, x: f32) -> [f32; 8] {
        [x; 8]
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
    fn raise(self, y: [f32; 8], n: [f32; 8]) -> [f32; 8] {
        zip(y, n, |y, n| {
            f32::from_bits(y.to_bits().wrapping_add(n.to_bits() << 23))
        })
    }

    #[inline(always)]
    fn fuse(self, a: [f32; 8], b: [f32; 8], c: [f32; 8]) -> [f32; 8] {
        let ab = zip(a, b, |a, b| (a, b));
        zip(ab, c, |(a, b), c| fused(a, b, c))
    }
}

impl Simd for Plain {
    type B = [u8; 32];
    type I = [i32; 8];
    type F = [f32; 8];
    type BB = [[u8; 32]; 2];
    type II = [[i32; 8]; 2];
    type W = [f32; 8];
    const WIDTH: usize = 8;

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
    fn join(self, low: [u8; 32], high: [u8; 32]) -> [[u8; 32]; 2] {
        [low, high]
    }

    #[inline(always)]
    fn pair(self, x: &[[u8; 32]; 2]) -> [[u8; 32]; 2] {
        *x
    }

    #[inline(always)]
    fn pair_of_ints(self) -> [[i32; 8]; 2] {
        [[0; 8]; 2]
    }

    #[inline(always)]
    fn add_dot_by(
        self,
        [s0, s1]: [[i32; 8]; 2],
        [w0, w1]: [[u8; 32]; 2],
        [x0, x1]: [[u8; 32]; 2],
        &[a, b, c, d]: &[i16; 4],
    ) -> [[i32; 8]; 2] {
        [
            self.add_i(s0, self.dot_by(w0, x0, [a, b])),
            self.add_i(s1, self.dot_by(w1, x1, [c, d])),
        ]
    }

    /// Compilers turn the sum of 16 products into one instruction where the
    /// CPU has it, as Arm's do, but only if either number may be negative as
    /// far as they can tell. So the weights are taken for 32 less.
    #[inline(always)]
    fn add_all_by<const SMALL: bool>(
        self,
        mut sums: [[i32; 8]; 2],
        w: [[u8; 32]; 2],
        (x, sums_x): ([[u8; 32]; 2], &[i16; 4]),
        by: &[i16; 4],
    ) -> [[i32; 8]; 2] {
        let w = w.as_flattened().as_chunks::<16>().0;
        let x = x.as_flattened().as_chunks::<16>().0;
        let to = sums.as_flattened_mut().iter_mut();
        for ((((to, w), x), sum), by) in to.zip(w).zip(x).zip(sums_x).zip(by) {
            let mut n = 32 * i32::from(*sum);
            for (w, x) in w.iter().zip(x) {
                n += i32::from(w.wrapping_sub(32) as i8) * i32::from(*x as i8);
            }
            *to += n * i32::from(*by);
        }
        sums
    }

    #[inline(always)]
    fn halves(self, x: [[i32; 8]; 2]) -> [[i32; 8]; 2] {
        x
    }

    #[inline(always)]
    fn madd(self, a: &[i16; 16], b: &[i16; 16]) -> [i32; 8] {
        let mut y = [0; 8];
        for ((y, a), b) in y.iter_mut().zip(a.chunks_exact(2)).zip(b.chunks_exact(2)) {
            for (a, b) in a.iter().zip(b) {
                *y += i32::from(*a) * i32::from(*b);
            }
        }
        y
    }

    #[inline(always)]
    fn twice(self, x: [u8; 8]) -> [i16; 16] {
        let mut y = [0; 16];
        for (y, x) in y.chunks_exact_mut(2).zip(x) {
            y.fill(i16::from(x));
        }
        y
    }

    #[inline(always)]
    fn splat_half(self, x: [u8; 2]) -> [f32; 8] {
        [f16_to_f32(u16::from_le_bytes(x)); 8]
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
    fn load(self, x: &[f32; 8]) -> [f32; 8] {
        *x
    }

    #[inline(always)]
    fn store(self, x: [f32; 8]) -> [f32; 8] {
        x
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

    #[inline(always)]
    fn wide(self, x: &[f32]) -> Option<[f32; 8]> {
        x.first_chunk().copied()
    }

    #[inline(always)]
    fn wide_le(self, x: &[[u8; 4]]) -> Option<[f32; 8]> {
        x.first_chunk().map(|x| x.map(f32::from_le_bytes))
    }

    #[inline(always)]
    fn wide_half(self, x: &[[u8; 2]]) -> Option<[f32; 8]> {
        let x = x.first_chunk::<8>()?;
        Some(x.map(|x| f16_to_f32(u16::from_le_bytes(x))))
    }

    #[inline(always)]
    fn wide_brain(self, x: &[[u8; 2]]) -> Option<[f32; 8]> {
        let x = x.first_chunk::<8>()?;
        Some(x.map(|x| bf16_to_f32(u16::from_le_bytes(x))))
    }

    #[inline(always)]
    fn put(self, x: [f32; 8], to: &mut [f32]) {
        if let Some(to) = to.first_chunk_mut() {
            *to = x;
        }
    }

    #[inline(always)]
    fn put_le(self, x: [f32; 8], to: &mut [[u8; 4]]) {
        if let Some(to) = to.first_chunk_mut() {
            *to = x.map(f32::to_le_bytes);
        }
    }

    #[inline(always)]
    fn evens(self, a: [f32; 8], b: [f32; 8]) -> [f32; 8] {
        let mut y = [0.0; 8];
        for (y, x) in y.iter_mut().zip(a.iter().chain(&b).step_by(2)) {
            *y = *x;
        }
        y
    }

    #[inline(always)]
    fn split(self, x: &[u8; 32]) -> [[u8; 32]; 2] {
        [self.low(*x), self.high(*x)]
    }

    #[inline(always)]
    fn sixes<const HIGH: bool>(self, [a, b]: &[[u8; 32]; 2], high: &[u8; 32]) -> [[u8; 32]; 2] {
        if HIGH {
            [
                self.six::<4>(self.high(*a), *high),
                self.six::<6>(self.high(*b), *high),
            ]
        } else {
            [
                self.six::<0>(self.low(*a), *high),
                self.six::<2>(self.low(*b), *high),
            ]
        }
    }

    #[inline(always)]
    fn put_pair(self, x: [[u8; 32]; 2], to: &mut [[u8; 32]; 2]) {
        *to = x;
    }

    #[inline(always)]
    fn less(self, x: [[u8; 32]; 2], by: u8) -> [[u8; 32]; 2] {
        x.map(|x| x.map(|x| x.wrapping_sub(by)))
    }

    #[inline(always)]
    fn add_products<const R: usize, const SMALL: bool>(
        self,
        sums: &mut [[[i32; 8]; 2]; R],
        w: [&[[u8; 4]; 4]; R],
        by: [i16; R],
        x: &[[[u8; 32]; 2]; 4],
    ) {
        for ((sums, w), by) in sums.iter_mut().zip(w).zip(by) {
            let mut n = [[0; 8]; 2];
            for (w, x) in w.iter().zip(x) {
                let w = u32::from_le_bytes(*w);
                let mut all = [0; 32];
                for a in all.chunks_exact_mut(4) {
                    a.copy_from_slice(&w.to_le_bytes());
                }
                for (n, x) in n.iter_mut().zip(x) {
                    *n = self.add_i(*n, self.dot(all, *x));
                }
            }
            for (sums, n) in sums.iter_mut().zip(n) {
                *sums = self.add_i(*sums, n.map(|n| n * i32::from(by)));
            }
        }
    }

    #[inline(always)]
    fn ints(self, x: [[i32; 8]; 2]) -> [i32; 16] {
        let mut y = [0; 16];
        for (y, x) in y.iter_mut().zip(x.as_flattened()) {
            *y = *x;
        }
        y
    }

    #[inline(always)]
    fn two_halves(self, [a, b, c, d]: [u8; 4]) -> [f32; 2] {
        [[a, b], [c, d]].map(|x| f16_to_f32(u16::from_le_bytes(x)))
    }

    #[inline(always)]
    fn add_pairs(self, mut sums: [[i32; 8]; 2], x: &[[i16; 2]; 16], by: [i16; 2]) -> [[i32; 8]; 2] {
        for (s, x) in sums.as_flattened_mut().iter_mut().zip(x) {
            for (x, by) in x.iter().zip(by) {
                *s += i32::from(*x) * i32::from(by);
            }
        }
        sums
    }

    #[inline(always)]
    fn settle(
        self,
        n: [[i32; 8]; 2],
        m: [[i32; 8]; 2],
        [d, less]: [f32; 2],
        by: &[f32; 16],
        y: &mut [f32; 16],
    ) {
        let nm = n.as_flattened().iter().zip(m.as_flattened());
        for (((n, m), by), y) in nm.zip(by).zip(y) {
            *y = fused(fused(-less, *m as f32, *n as f32 * d), *by, *y);
        }
    }

    #[inline(always)]
    fn settle_one(self, n: [i32; 8], m: [i32; 8], [a, b, c, d]: [u8; 4], by: f32, y: f32) -> f32 {
        let half = |x| f16_to_f32(u16::from_le_bytes(x));
        let (n, m): (i32, i32) = (n.iter().sum(), m.iter().sum());
        let t = fused(-half([c, d]), m as f32, n as f32 * half([a, b]));
        fused(t, by, y)
    }

    #[inline(always)]
    fn turn(self, x: &Square) -> Square {
        let mut y = [[[0; 4]; 16]; 16];
        for (i, x) in x.iter().enumerate() {
            for (y, x) in y.iter_mut().zip(x) {
                if let Some(y) = y.get_mut(i) {
                    *y = *x;
                }
            }
        }
        y
    }

    #[inline(never)]
    fn call<J: Job>(self, job: J) -> J::Out {
        job.run(self)
    }

    #[inline(always)]
    fn fold(self, x: &[[f32; 8]]) -> [f32; 8] {
        match x {
            [a, b, ..] => self.add(*a, *b),
            _ => [0.0; 8],
        }
    }

    #[inline(always)]
    fn sums(self, [a, b, c, d]: [[f32; 8]; 4]) -> [f32; 4] {
        [self.sum(a), self.sum(b), self.sum(c), self.sum(d)]
    }

    #[inline(always)]
    fn turn_tile(self, x: &mut Tile) {
        let from = x.0;
        for (i, from) in from.iter().enumerate() {
            for (to, x) in x.0.iter_mut().zip(from) {
                if let Some(to) = to.get_mut(i) {
                    *to = *x;
                }
            }
        }
    }

    #[inline(always)]
    fn columns(self, x: &[[f32; 16]; 16], to: &mut [Row; 16], at: usize) {
        for (i, x) in x.iter().enumerate() {
            for (to, x) in to.iter_mut().zip(x) {
                if let Some(to) = to.0.get_mut(at % 4 * 16 + i) {
                    *to = *x;
                }
            }
        }
    }
}

/// `a * b + c`, rounded once. The build target may have an instruction for
/// it. If not, this gives the same bits without one, and without the C
/// library's, which on some systems is known to round twice.
#[inline(always)]
fn fused(a: f32, b: f32, c: f32) -> f32 {
    if cfg!(any(target_feature = "fma", target_arch = "aarch64")) {
        return a.mul_add(b, c);
    }
    // The product of two f32s is exact in f64.
    let (p, c) = (f64::from(a) * f64::from(b), f64::from(c));
    let s = p + c;
    // What the sum leaves out (Knuth's two-sum); NaN if it is not finite.
    let t = s - p;
    let e = (p - (s - t)) + (c - t);
    // An inexact sum takes whichever of its two neighbours has an odd last
    // bit. Rounded again to 24 bits that is what rounding once gives, as no
    // tie can appear on the way.
    let sign = |x: f64| i64::from(x > 0.0) - i64::from(x < 0.0);
    let bits = s.to_bits();
    let step = sign(e) * sign(s) * i64::from(bits & 1 == 0);
    f64::from_bits(bits.wrapping_add_signed(step)) as f32
}

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[allow(unsafe_code)]
mod arm;

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_code)]
mod x86 {
    use super::{Floats, Job, Row, Simd, Square, Tile, Tiles};
    use std::arch::x86_64::*;

    /// Vectors in AVX2 registers. Only [`run`] makes one.
    #[derive(Clone, Copy, Debug)]
    pub(super) struct Avx2(());

    /// # Safety
    /// The CPU must support AVX2, F16C and FMA.
    #[target_feature(enable = "avx2,f16c,fma")]
    pub(super) unsafe fn run<J: Job>(job: J) -> J::Out {
        job.run(Avx2(()))
    }

    /// Calls instructions of AVX, AVX2, F16C or FMA.
    macro_rules! cpu {
        ($e:expr) => {
            // SAFETY: an `Avx2` exists only inside `run`, whose caller has
            // made sure of the CPU features. Loads and stores are given a
            // reference to an array of the size they access, and need no
            // alignment.
            unsafe { $e }
        };
    }

    impl Floats<__m256> for Avx2 {
        #[inline(always)]
        fn splat(self, x: f32) -> __m256 {
            cpu!(_mm256_set1_ps(x))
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
        fn raise(self, y: __m256, n: __m256) -> __m256 {
            cpu!({
                let n = _mm256_slli_epi32::<23>(_mm256_castps_si256(n));
                _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(y), n))
            })
        }

        #[inline(always)]
        fn fuse(self, a: __m256, b: __m256, c: __m256) -> __m256 {
            cpu!(_mm256_fmadd_ps(a, b, c))
        }
    }

    impl Simd for Avx2 {
        type B = __m256i;
        type I = __m256i;
        type F = __m256;
        type BB = [__m256i; 2];
        type II = [__m256i; 2];
        type W = __m256;
        const WIDTH: usize = 8;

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
        fn join(self, low: __m256i, high: __m256i) -> [__m256i; 2] {
            [low, high]
        }

        #[inline(always)]
        fn pair(self, [a, b]: &[[u8; 32]; 2]) -> [__m256i; 2] {
            [self.bytes(a), self.bytes(b)]
        }

        #[inline(always)]
        fn pair_of_ints(self) -> [__m256i; 2] {
            [cpu!(_mm256_setzero_si256()); 2]
        }

        #[inline(always)]
        fn add_dot_by(
            self,
            [s0, s1]: [__m256i; 2],
            [w0, w1]: [__m256i; 2],
            [x0, x1]: [__m256i; 2],
            &[a, b, c, d]: &[i16; 4],
        ) -> [__m256i; 2] {
            [
                self.add_i(s0, self.dot_by(w0, x0, [a, b])),
                self.add_i(s1, self.dot_by(w1, x1, [c, d])),
            ]
        }

        #[inline(always)]
        fn halves(self, x: [__m256i; 2]) -> [__m256i; 2] {
            x
        }

        #[inline(always)]
        fn madd(self, a: &[i16; 16], b: &[i16; 16]) -> __m256i {
            cpu!(_mm256_madd_epi16(
                _mm256_loadu_si256(a.as_ptr().cast()),
                _mm256_loadu_si256(b.as_ptr().cast()),
            ))
        }

        #[inline(always)]
        fn twice(self, x: [u8; 8]) -> [i16; 16] {
            let mut y = [0; 16];
            cpu!({
                let x = _mm_cvtsi64_si128(i64::from_le_bytes(x));
                let x = _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(x, x));
                _mm256_storeu_si256(y.as_mut_ptr().cast(), x);
            });
            y
        }

        #[inline(always)]
        fn splat_half(self, x: [u8; 2]) -> __m256 {
            cpu!({
                let x = _mm_cvtsi32_si128(i32::from(u16::from_le_bytes(x)));
                _mm256_broadcastss_ps(_mm_cvtph_ps(x))
            })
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
        fn load(self, x: &[f32; 8]) -> __m256 {
            cpu!(_mm256_loadu_ps(x.as_ptr()))
        }

        #[inline(always)]
        fn store(self, x: __m256) -> [f32; 8] {
            let mut y = [0.0; 8];
            cpu!(_mm256_storeu_ps(y.as_mut_ptr(), x));
            y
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

        #[inline(always)]
        fn prefetch_near(self, x: &[u8]) {
            for line in x.chunks(64) {
                cpu!(_mm_prefetch::<_MM_HINT_T1>(line.as_ptr().cast()));
            }
        }

        #[inline(always)]
        fn wide(self, x: &[f32]) -> Option<__m256> {
            Some(self.load(x.first_chunk()?))
        }

        #[inline(always)]
        fn wide_le(self, x: &[[u8; 4]]) -> Option<__m256> {
            Some(self.load_le(x.first_chunk::<8>()?.as_flattened().first_chunk()?))
        }

        #[inline(always)]
        fn evens(self, a: __m256, b: __m256) -> __m256 {
            cpu!({
                // 0 2 of a and of b in each half, and then the pairs in order.
                let y = _mm256_castps_pd(_mm256_shuffle_ps::<0b10_00_10_00>(a, b));
                _mm256_castpd_ps(_mm256_permute4x64_pd::<0b11_01_10_00>(y))
            })
        }

        #[inline(always)]
        fn wide_half(self, x: &[[u8; 2]]) -> Option<__m256> {
            let x = x.first_chunk::<8>()?;
            Some(cpu!(_mm256_cvtph_ps(_mm_loadu_si128(x.as_ptr().cast()))))
        }

        #[inline(always)]
        fn wide_brain(self, x: &[[u8; 2]]) -> Option<__m256> {
            let x = x.first_chunk::<8>()?;
            Some(cpu!({
                let x = _mm256_cvtepu16_epi32(_mm_loadu_si128(x.as_ptr().cast()));
                _mm256_castsi256_ps(_mm256_slli_epi32::<16>(x))
            }))
        }

        #[inline(always)]
        fn put(self, x: __m256, to: &mut [f32]) {
            if let Some(to) = to.first_chunk_mut::<8>() {
                cpu!(_mm256_storeu_ps(to.as_mut_ptr(), x));
            }
        }

        #[inline(always)]
        fn put_le(self, x: __m256, to: &mut [[u8; 4]]) {
            if let Some(to) = to.first_chunk_mut::<8>() {
                cpu!(_mm256_storeu_ps(to.as_mut_ptr().cast(), x));
            }
        }

        #[inline(always)]
        fn split(self, x: &[u8; 32]) -> [__m256i; 2] {
            let x = self.bytes(x);
            [self.low(x), self.high(x)]
        }

        #[inline(always)]
        fn sixes<const HIGH: bool>(self, [a, b]: &[[u8; 32]; 2], high: &[u8; 32]) -> [__m256i; 2] {
            let (a, b, high) = (self.bytes(a), self.bytes(b), self.bytes(high));
            if HIGH {
                [
                    self.six::<4>(self.high(a), high),
                    self.six::<6>(self.high(b), high),
                ]
            } else {
                [
                    self.six::<0>(self.low(a), high),
                    self.six::<2>(self.low(b), high),
                ]
            }
        }

        #[inline(always)]
        fn put_pair(self, x: [__m256i; 2], to: &mut [[u8; 32]; 2]) {
            for (x, to) in x.into_iter().zip(to) {
                cpu!(_mm256_storeu_si256(to.as_mut_ptr().cast(), x));
            }
        }

        #[inline(always)]
        fn less(self, [a, b]: [__m256i; 2], by: u8) -> [__m256i; 2] {
            cpu!({
                let by = _mm256_set1_epi8(by as i8);
                [_mm256_sub_epi8(a, by), _mm256_sub_epi8(b, by)]
            })
        }

        #[inline(always)]
        fn add_products<const R: usize, const SMALL: bool>(
            self,
            sums: &mut [[__m256i; 2]; R],
            w: [&[[u8; 4]; 4]; R],
            by: [i16; R],
            [x0, x1, x2, x3]: &[[[u8; 32]; 2]; 4],
        ) {
            for ((sums, w), by) in sums.iter_mut().zip(w).zip(by) {
                let [w0, w1, w2, w3] = w.map(|w| cpu!(_mm256_set1_epi32(i32::from_le_bytes(w))));
                let by = cpu!(_mm256_set1_epi16(by));
                let x = x0.iter().zip(x1).zip(x2.iter().zip(x3));
                for (sum, ((x0, x1), (x2, x3))) in sums.iter_mut().zip(x) {
                    let two = |w0, x0, w1, x1| {
                        // At most 4 * 63 * 127, below 2^15.
                        cpu!(_mm256_add_epi16(
                            _mm256_maddubs_epi16(w0, self.bytes(x0)),
                            _mm256_maddubs_epi16(w1, self.bytes(x1)),
                        ))
                    };
                    let (a, b) = (two(w0, x0, w1, x1), two(w2, x2, w3, x3));
                    let n = if SMALL {
                        // At most 8 * 15 * 127.
                        cpu!(_mm256_madd_epi16(_mm256_add_epi16(a, b), by))
                    } else {
                        cpu!(_mm256_add_epi32(
                            _mm256_madd_epi16(a, by),
                            _mm256_madd_epi16(b, by),
                        ))
                    };
                    *sum = self.add_i(*sum, n);
                }
            }
        }

        #[inline(always)]
        fn ints(self, [a, b]: [__m256i; 2]) -> [i32; 16] {
            let mut y = [0; 16];
            let (low, high) = y.split_at_mut(8);
            for (y, x) in [(low, a), (high, b)] {
                cpu!(_mm256_storeu_si256(y.as_mut_ptr().cast(), x));
            }
            y
        }

        #[inline(always)]
        fn two_halves(self, x: [u8; 4]) -> [f32; 2] {
            let mut y = [0.0; 4];
            cpu!({
                let x = _mm_cvtsi32_si128(i32::from_le_bytes(x));
                _mm_storeu_ps(y.as_mut_ptr(), _mm_cvtph_ps(x));
            });
            [y[0], y[1]]
        }

        #[inline(always)]
        fn add_pairs(
            self,
            [a, b]: [__m256i; 2],
            x: &[[i16; 2]; 16],
            [by0, by1]: [i16; 2],
        ) -> [__m256i; 2] {
            let [x0, x1] = halves_of(x);
            cpu!({
                let by = _mm256_set1_epi32(i32::from(by0) & 0xFFFF | i32::from(by1) << 16);
                let x0 = _mm256_loadu_si256(x0.as_ptr().cast());
                let x1 = _mm256_loadu_si256(x1.as_ptr().cast());
                [
                    _mm256_add_epi32(a, _mm256_madd_epi16(x0, by)),
                    _mm256_add_epi32(b, _mm256_madd_epi16(x1, by)),
                ]
            })
        }

        #[inline(always)]
        fn settle(
            self,
            n: [__m256i; 2],
            m: [__m256i; 2],
            [d, less]: [f32; 2],
            by: &[f32; 16],
            y: &mut [f32; 16],
        ) {
            let (d, less) = (self.splat(d), self.splat(less));
            let nm = n.into_iter().zip(m);
            let by = by.chunks_exact(8).filter_map(|by| by.first_chunk());
            for (((n, m), by), y) in nm.zip(by).zip(y.chunks_exact_mut(8)) {
                let Some(y) = y.first_chunk_mut::<8>() else {
                    continue;
                };
                let (n, m) = (self.to_f(n), self.to_f(m));
                let t = cpu!(_mm256_fnmadd_ps(less, m, self.mul(n, d)));
                let to = self.fuse(t, self.load(by), self.load(y));
                cpu!(_mm256_storeu_ps(y.as_mut_ptr(), to));
            }
        }

        #[inline(always)]
        fn settle_one(self, n: __m256i, m: __m256i, d: [u8; 4], by: f32, y: f32) -> f32 {
            cpu!({
                let t = _mm256_hadd_epi32(n, m);
                let t = _mm_add_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256::<1>(t));
                // n, m and the same again.
                let t = _mm_cvtepi32_ps(_mm_hadd_epi32(t, t));
                let d = _mm_cvtph_ps(_mm_cvtsi32_si128(i32::from_le_bytes(d)));
                let n = _mm_mul_ss(t, d);
                let t = _mm_fnmadd_ss(_mm_movehdup_ps(d), _mm_movehdup_ps(t), n);
                _mm_cvtss_f32(_mm_fmadd_ss(t, _mm_set_ss(by), _mm_set_ss(y)))
            })
        }

        #[inline(always)]
        fn turn(self, x: &Square) -> Square {
            let mut y = [[[0; 4]; 16]; 16];
            // SAFETY: x and y are 16 rows of 64 bytes, one after another, and
            // `cpu` says why the rest is sound.
            unsafe { turned(x.as_ptr().cast(), y.as_mut_ptr().cast(), 64) };
            y
        }

        #[inline(always)]
        fn call<J: Job>(self, job: J) -> J::Out {
            cpu!(apart(job))
        }

        #[inline(always)]
        fn fold(self, x: &[__m256]) -> __m256 {
            match x {
                [a, b, ..] => self.add(*a, *b),
                _ => self.splat(0.0),
            }
        }

        #[inline(always)]
        fn sums(self, [a, b, c, d]: [__m256; 4]) -> [f32; 4] {
            let mut y = [0.0; 4];
            cpu!({
                // The halves of each: lanes 0 to 3 are of a or c, and 4 to 7 of
                // b or d.
                let ab = _mm256_add_ps(
                    _mm256_permute2f128_ps::<0x20>(a, b),
                    _mm256_permute2f128_ps::<0x31>(a, b),
                );
                let cd = _mm256_add_ps(
                    _mm256_permute2f128_ps::<0x20>(c, d),
                    _mm256_permute2f128_ps::<0x31>(c, d),
                );
                // Two sums of a, two of c, two of b and two of d.
                let all = _mm256_add_ps(
                    _mm256_shuffle_ps::<0b01_00_01_00>(ab, cd),
                    _mm256_shuffle_ps::<0b11_10_11_10>(ab, cd),
                );
                let (ac, bd) = (_mm256_castps256_ps128(all), _mm256_extractf128_ps::<1>(all));
                let acbd = _mm_hadd_ps(ac, bd);
                let abcd = _mm_shuffle_ps::<0b11_01_10_00>(acbd, acbd);
                _mm_storeu_ps(y.as_mut_ptr(), abcd);
            });
            y
        }

        #[inline(always)]
        fn turn_tile(self, x: &mut Tile) {
            let from = x.0;
            // SAFETY: as in `turn`.
            unsafe { turned(from.as_ptr().cast(), x.0.as_mut_ptr().cast(), 64) }
        }

        #[inline(always)]
        fn columns(self, x: &[[f32; 16]; 16], to: &mut [Row; 16], at: usize) {
            const { assert!(size_of::<Row>() == 256) };
            // SAFETY: as in `turn`; `to` has 16 rows of 256 bytes, and of each,
            // 64 bytes from one of four places are written.
            unsafe {
                let to = to.as_mut_ptr().cast::<u8>().add(at % 4 * 64);
                turned(x.as_ptr().cast(), to, 256);
            }
        }
    }

    /// Runs a job as [`run`] does, but never as a part of its caller.
    ///
    /// # Safety
    /// As for [`run`].
    #[target_feature(enable = "avx2,f16c,fma")]
    #[inline(never)]
    unsafe fn apart<J: Job>(job: J) -> J::Out {
        job.run(Avx2(()))
    }

    /// Sets the columns of y to the rows of x, each being 16 by 16 elements of
    /// 4 bytes. The rows of y are `step` bytes apart.
    ///
    /// # Safety
    /// The CPU must support AVX2. x must have 1024 bytes to read, and y 64 to
    /// write at each of 16 multiples of `step`.
    #[inline(always)]
    unsafe fn turned(x: *const u8, y: *mut u8, step: usize) {
        // Four squares of 8 by 8, each in two halves of 4 columns.
        for (row, column) in [
            (0, 0),
            (0, 4),
            (0, 8),
            (0, 12),
            (8, 0),
            (8, 4),
            (8, 8),
            (8, 12),
        ] {
            // SAFETY: rows up to `row + 7` and columns up to `column + 3` of x
            // are read, and of y, columns and rows are written.
            unsafe {
                let x = x.cast::<__m128i>().add(row * 4 + column / 4);
                let two = |i: usize| {
                    let low = _mm256_castsi128_si256(_mm_loadu_si128(x.add(4 * i)));
                    _mm256_inserti128_si256::<1>(low, _mm_loadu_si128(x.add(4 * i + 16)))
                };
                let (a, b, c, d) = (two(0), two(1), two(2), two(3));
                let (ab, cd) = (_mm256_unpacklo_epi32(a, b), _mm256_unpacklo_epi32(c, d));
                let (ab2, cd2) = (_mm256_unpackhi_epi32(a, b), _mm256_unpackhi_epi32(c, d));
                let y = y.add(column * step + row * 4);
                _mm256_storeu_si256(y.cast(), _mm256_unpacklo_epi64(ab, cd));
                _mm256_storeu_si256(y.add(step).cast(), _mm256_unpackhi_epi64(ab, cd));
                _mm256_storeu_si256(y.add(2 * step).cast(), _mm256_unpacklo_epi64(ab2, cd2));
                _mm256_storeu_si256(y.add(3 * step).cast(), _mm256_unpackhi_epi64(ab2, cd2));
            }
        }
    }

    /// Both halves of an array.
    #[inline(always)]
    fn halves_of(x: &[[i16; 2]; 16]) -> [&[[i16; 2]]; 2] {
        let (a, b) = x.split_at(8);
        [a, b]
    }

    /// As [`Avx2`], with registers of 64 bytes for pairs. Only [`run_512`]
    /// makes one.
    #[derive(Clone, Copy, Debug)]
    pub(super) struct Avx512(Avx2, Option<Tiles>);

    /// # Safety
    /// The CPU must support AVX2, F16C, FMA, and AVX-512 F, BW and VNNI.
    #[target_feature(enable = "avx2,f16c,fma,avx512f,avx512bw,avx512vnni")]
    pub(super) unsafe fn run_512<J: Job>(job: J, tiles: Option<Tiles>) -> J::Out {
        job.run(Avx512(Avx2(()), tiles))
    }

    /// Calls instructions of AVX-512 F, BW or VNNI.
    macro_rules! cpu_512 {
        ($e:expr) => {
            // SAFETY: as for `cpu`, with `Avx512` and `run_512`.
            unsafe { $e }
        };
    }

    impl Floats<__m256> for Avx512 {
        #[inline(always)]
        fn splat(self, x: f32) -> __m256 {
            self.0.splat(x)
        }

        #[inline(always)]
        fn add(self, a: __m256, b: __m256) -> __m256 {
            self.0.add(a, b)
        }

        #[inline(always)]
        fn mul(self, a: __m256, b: __m256) -> __m256 {
            self.0.mul(a, b)
        }

        #[inline(always)]
        fn sub(self, a: __m256, b: __m256) -> __m256 {
            self.0.sub(a, b)
        }

        #[inline(always)]
        fn div(self, a: __m256, b: __m256) -> __m256 {
            self.0.div(a, b)
        }

        #[inline(always)]
        fn max(self, a: __m256, b: __m256) -> __m256 {
            self.0.max(a, b)
        }

        #[inline(always)]
        fn min(self, a: __m256, b: __m256) -> __m256 {
            self.0.min(a, b)
        }

        #[inline(always)]
        fn by_sign(self, x: __m256, a: __m256, b: __m256) -> __m256 {
            self.0.by_sign(x, a, b)
        }

        #[inline(always)]
        fn pow2(self, x: __m256) -> __m256 {
            self.0.pow2(x)
        }

        #[inline(always)]
        fn raise(self, y: __m256, n: __m256) -> __m256 {
            self.0.raise(y, n)
        }

        #[inline(always)]
        fn fuse(self, a: __m256, b: __m256, c: __m256) -> __m256 {
            self.0.fuse(a, b, c)
        }
    }

    impl Floats<__m512> for Avx512 {
        #[inline(always)]
        fn splat(self, x: f32) -> __m512 {
            cpu_512!(_mm512_set1_ps(x))
        }

        #[inline(always)]
        fn add(self, a: __m512, b: __m512) -> __m512 {
            cpu_512!(_mm512_add_ps(a, b))
        }

        #[inline(always)]
        fn mul(self, a: __m512, b: __m512) -> __m512 {
            cpu_512!(_mm512_mul_ps(a, b))
        }

        #[inline(always)]
        fn sub(self, a: __m512, b: __m512) -> __m512 {
            cpu_512!(_mm512_sub_ps(a, b))
        }

        #[inline(always)]
        fn div(self, a: __m512, b: __m512) -> __m512 {
            cpu_512!(_mm512_div_ps(a, b))
        }

        #[inline(always)]
        fn max(self, a: __m512, b: __m512) -> __m512 {
            cpu_512!(_mm512_max_ps(a, b))
        }

        #[inline(always)]
        fn min(self, a: __m512, b: __m512) -> __m512 {
            cpu_512!(_mm512_min_ps(a, b))
        }

        #[inline(always)]
        fn by_sign(self, x: __m512, a: __m512, b: __m512) -> __m512 {
            cpu_512!({
                let zero = _mm512_setzero_si512();
                let negative = _mm512_cmplt_epi32_mask(_mm512_castps_si512(x), zero);
                _mm512_mask_blend_ps(negative, a, b)
            })
        }

        #[inline(always)]
        fn pow2(self, x: __m512) -> __m512 {
            cpu_512!({
                let n = _mm512_add_epi32(_mm512_cvttps_epi32(x), _mm512_set1_epi32(127));
                _mm512_castsi512_ps(_mm512_slli_epi32::<23>(n))
            })
        }

        #[inline(always)]
        fn raise(self, y: __m512, n: __m512) -> __m512 {
            cpu_512!({
                let n = _mm512_slli_epi32::<23>(_mm512_castps_si512(n));
                _mm512_castsi512_ps(_mm512_add_epi32(_mm512_castps_si512(y), n))
            })
        }

        #[inline(always)]
        fn fuse(self, a: __m512, b: __m512, c: __m512) -> __m512 {
            cpu_512!(_mm512_fmadd_ps(a, b, c))
        }
    }

    impl Simd for Avx512 {
        type B = __m256i;
        type I = __m256i;
        type F = __m256;
        type BB = __m512i;
        type II = __m512i;
        type W = __m512;
        const WIDTH: usize = 16;

        #[inline(always)]
        fn tiles(self) -> Option<Tiles> {
            self.1
        }

        #[inline(always)]
        fn join(self, low: __m256i, high: __m256i) -> __m512i {
            cpu_512!(_mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high))
        }

        #[inline(always)]
        fn pair(self, x: &[[u8; 32]; 2]) -> __m512i {
            cpu_512!(_mm512_loadu_si512(x.as_ptr().cast()))
        }

        #[inline(always)]
        fn pair_of_ints(self) -> __m512i {
            cpu_512!(_mm512_setzero_si512())
        }

        #[inline(always)]
        fn add_dot_by(self, sums: __m512i, w: __m512i, x: __m512i, by: &[i16; 4]) -> __m512i {
            cpu_512!({
                // All four factors in each 16 bytes, of which each then
                // takes its own.
                let by = _mm512_set1_epi64(by.as_ptr().cast::<i64>().read_unaligned());
                let own = _mm512_set_epi32(
                    0x0706_0706,
                    0x0706_0706,
                    0x0706_0706,
                    0x0706_0706,
                    0x0504_0504,
                    0x0504_0504,
                    0x0504_0504,
                    0x0504_0504,
                    0x0302_0302,
                    0x0302_0302,
                    0x0302_0302,
                    0x0302_0302,
                    0x0100_0100,
                    0x0100_0100,
                    0x0100_0100,
                    0x0100_0100,
                );
                let by = _mm512_shuffle_epi8(by, own);
                _mm512_dpwssd_epi32(sums, _mm512_maddubs_epi16(w, x), by)
            })
        }

        #[inline(always)]
        fn halves(self, x: __m512i) -> [__m256i; 2] {
            cpu_512!([_mm512_castsi512_si256(x), _mm512_extracti64x4_epi64::<1>(x)])
        }

        #[inline(always)]
        fn madd(self, a: &[i16; 16], b: &[i16; 16]) -> __m256i {
            self.0.madd(a, b)
        }

        #[inline(always)]
        fn twice(self, x: [u8; 8]) -> [i16; 16] {
            self.0.twice(x)
        }

        #[inline(always)]
        fn splat_half(self, x: [u8; 2]) -> __m256 {
            self.0.splat_half(x)
        }

        #[inline(always)]
        fn bytes(self, x: &[u8; 32]) -> __m256i {
            self.0.bytes(x)
        }

        #[inline(always)]
        fn nibbles(self, x: &[u8; 16]) -> __m256i {
            self.0.nibbles(x)
        }

        #[inline(always)]
        fn low(self, x: __m256i) -> __m256i {
            self.0.low(x)
        }

        #[inline(always)]
        fn high(self, x: __m256i) -> __m256i {
            self.0.high(x)
        }

        #[inline(always)]
        fn six<const N: i32>(self, lo: __m256i, bits: __m256i) -> __m256i {
            self.0.six::<N>(lo, bits)
        }

        #[inline(always)]
        fn dot(self, w: __m256i, x: __m256i) -> __m256i {
            self.0.dot(w, x)
        }

        #[inline(always)]
        fn dot_by(self, w: __m256i, x: __m256i, by: [i16; 2]) -> __m256i {
            self.0.dot_by(w, x, by)
        }

        #[inline(always)]
        fn add_i(self, a: __m256i, b: __m256i) -> __m256i {
            self.0.add_i(a, b)
        }

        #[inline(always)]
        fn to_f(self, x: __m256i) -> __m256 {
            self.0.to_f(x)
        }

        #[inline(always)]
        fn load(self, x: &[f32; 8]) -> __m256 {
            self.0.load(x)
        }

        #[inline(always)]
        fn store(self, x: __m256) -> [f32; 8] {
            self.0.store(x)
        }

        #[inline(always)]
        fn load_le(self, x: &[u8; 32]) -> __m256 {
            self.0.load_le(x)
        }

        #[inline(always)]
        fn store_le(self, x: __m256, to: &mut [u8; 32]) {
            self.0.store_le(x, to)
        }

        #[inline(always)]
        fn prefetch(self, x: &[u8]) {
            self.0.prefetch(x)
        }

        #[inline(always)]
        fn prefetch_near(self, x: &[u8]) {
            self.0.prefetch_near(x)
        }

        #[inline(always)]
        fn wide(self, x: &[f32]) -> Option<__m512> {
            let x = x.first_chunk::<16>()?;
            Some(cpu_512!(_mm512_loadu_ps(x.as_ptr())))
        }

        #[inline(always)]
        fn wide_le(self, x: &[[u8; 4]]) -> Option<__m512> {
            let x = x.first_chunk::<16>()?;
            Some(cpu_512!(_mm512_loadu_ps(x.as_ptr().cast())))
        }

        #[inline(always)]
        fn evens(self, a: __m512, b: __m512) -> __m512 {
            cpu_512!({
                let even =
                    _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
                _mm512_permutex2var_ps(a, even, b)
            })
        }

        #[inline(always)]
        fn wide_half(self, x: &[[u8; 2]]) -> Option<__m512> {
            let x = x.first_chunk::<16>()?;
            Some(cpu_512!(_mm512_cvtph_ps(_mm256_loadu_si256(
                x.as_ptr().cast()
            ))))
        }

        #[inline(always)]
        fn wide_brain(self, x: &[[u8; 2]]) -> Option<__m512> {
            let x = x.first_chunk::<16>()?;
            Some(cpu_512!({
                let x = _mm512_cvtepu16_epi32(_mm256_loadu_si256(x.as_ptr().cast()));
                _mm512_castsi512_ps(_mm512_slli_epi32::<16>(x))
            }))
        }

        #[inline(always)]
        fn put(self, x: __m512, to: &mut [f32]) {
            if let Some(to) = to.first_chunk_mut::<16>() {
                cpu_512!(_mm512_storeu_ps(to.as_mut_ptr(), x));
            }
        }

        #[inline(always)]
        fn put_le(self, x: __m512, to: &mut [[u8; 4]]) {
            if let Some(to) = to.first_chunk_mut::<16>() {
                cpu_512!(_mm512_storeu_ps(to.as_mut_ptr().cast(), x));
            }
        }

        #[inline(always)]
        fn split(self, x: &[u8; 32]) -> __m512i {
            cpu_512!({
                let x = _mm512_broadcast_i64x4(_mm256_loadu_si256(x.as_ptr().cast()));
                let x = _mm512_mask_srli_epi16::<4>(x, 0xFFFF_0000, x);
                _mm512_and_si512(x, _mm512_set1_epi8(0xF))
            })
        }

        #[inline(always)]
        fn sixes<const HIGH: bool>(self, low: &[[u8; 32]; 2], high: &[u8; 32]) -> __m512i {
            cpu_512!({
                let low = _mm512_loadu_si512(low.as_ptr().cast());
                let high = _mm512_broadcast_i64x4(_mm256_loadu_si256(high.as_ptr().cast()));
                // To bits 4 and 5.
                let (low, high) = if HIGH {
                    let to = _mm512_set_epi64(62, 62, 62, 62, 0, 0, 0, 0);
                    (_mm512_srli_epi16::<4>(low), _mm512_rolv_epi64(high, to))
                } else {
                    let to = _mm512_set_epi64(2, 2, 2, 2, 4, 4, 4, 4);
                    (low, _mm512_rolv_epi64(high, to))
                };
                // Bits of `low` where the mask has ones.
                let x = _mm512_ternarylogic_epi32::<0xCA>(_mm512_set1_epi8(0xF), low, high);
                _mm512_and_si512(x, _mm512_set1_epi8(0x3F))
            })
        }

        #[inline(always)]
        fn put_pair(self, x: __m512i, to: &mut [[u8; 32]; 2]) {
            cpu_512!(_mm512_storeu_si512(to.as_mut_ptr().cast(), x))
        }

        #[inline(always)]
        fn less(self, x: __m512i, by: u8) -> __m512i {
            cpu_512!(_mm512_sub_epi8(x, _mm512_set1_epi8(by as i8)))
        }

        #[inline(always)]
        fn add_products<const R: usize, const SMALL: bool>(
            self,
            sums: &mut [__m512i; R],
            w: [&[[u8; 4]; 4]; R],
            by: [i16; R],
            x: &[[[u8; 32]; 2]; 4],
        ) {
            let [x0, x1, x2, x3] = x.each_ref().map(|x| self.pair(x));
            let rows =
                |w: &[[u8; 4]; 4]| w.map(|w| cpu_512!(_mm512_set1_epi32(i32::from_le_bytes(w))));
            if SMALL {
                // Four sums in turn, so that the CPU need not wait for one.
                let mut n = [self.pair_of_ints(); R];
                for (i, x) in [x0, x1, x2, x3].into_iter().enumerate() {
                    for (n, w) in n.iter_mut().zip(w) {
                        let Some(w) = w.get(i) else { continue };
                        *n = cpu_512!(_mm512_dpbusd_epi32(
                            *n,
                            _mm512_set1_epi32(i32::from_le_bytes(*w)),
                            x
                        ));
                    }
                }
                for ((sum, n), by) in sums.iter_mut().zip(n).zip(by) {
                    // Each is at most 16 * 15 * 127, so its low half is all
                    // of it.
                    let by = cpu_512!(_mm512_set1_epi32(i32::from(by) & 0xFFFF));
                    *sum = cpu_512!(_mm512_dpwssd_epi32(*sum, n, by));
                }
            } else {
                for ((sum, w), by) in sums.iter_mut().zip(w).zip(by) {
                    let [w0, w1, w2, w3] = rows(w);
                    *sum = cpu_512!({
                        let by = _mm512_set1_epi16(by);
                        // At most 4 * 63 * 127, below 2^15.
                        let a = _mm512_add_epi16(
                            _mm512_maddubs_epi16(w0, x0),
                            _mm512_maddubs_epi16(w1, x1),
                        );
                        let b = _mm512_add_epi16(
                            _mm512_maddubs_epi16(w2, x2),
                            _mm512_maddubs_epi16(w3, x3),
                        );
                        _mm512_dpwssd_epi32(_mm512_dpwssd_epi32(*sum, a, by), b, by)
                    });
                }
            }
        }

        #[inline(always)]
        fn ints(self, x: __m512i) -> [i32; 16] {
            let mut y = [0; 16];
            cpu_512!(_mm512_storeu_si512(y.as_mut_ptr().cast(), x));
            y
        }

        #[inline(always)]
        fn two_halves(self, x: [u8; 4]) -> [f32; 2] {
            self.0.two_halves(x)
        }

        #[inline(always)]
        fn add_pairs(self, sums: __m512i, x: &[[i16; 2]; 16], [by0, by1]: [i16; 2]) -> __m512i {
            cpu_512!({
                let by = _mm512_set1_epi32(i32::from(by0) & 0xFFFF | i32::from(by1) << 16);
                _mm512_dpwssd_epi32(sums, _mm512_loadu_si512(x.as_ptr().cast()), by)
            })
        }

        #[inline(always)]
        fn settle(
            self,
            n: __m512i,
            m: __m512i,
            [d, less]: [f32; 2],
            by: &[f32; 16],
            y: &mut [f32; 16],
        ) {
            cpu_512!({
                let (n, m) = (_mm512_cvtepi32_ps(n), _mm512_cvtepi32_ps(m));
                let n = _mm512_mul_ps(n, _mm512_set1_ps(d));
                let t = _mm512_fnmadd_ps(_mm512_set1_ps(less), m, n);
                let y_ = _mm512_loadu_ps(y.as_ptr());
                let to = _mm512_fmadd_ps(t, _mm512_loadu_ps(by.as_ptr()), y_);
                _mm512_storeu_ps(y.as_mut_ptr(), to);
            })
        }

        #[inline(always)]
        fn settle_one(self, n: __m256i, m: __m256i, d: [u8; 4], by: f32, y: f32) -> f32 {
            self.0.settle_one(n, m, d, by, y)
        }

        #[inline(always)]
        fn turn(self, x: &Square) -> Square {
            self.0.turn(x)
        }

        #[inline(always)]
        fn call<J: Job>(self, job: J) -> J::Out {
            cpu_512!(apart_512(job, self.1))
        }

        #[inline(always)]
        fn fold(self, x: &[__m512]) -> __m256 {
            match x {
                [x, ..] => cpu_512!(_mm256_add_ps(
                    _mm512_castps512_ps256(*x),
                    _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(*x))),
                )),
                _ => self.0.splat(0.0),
            }
        }

        #[inline(always)]
        fn sums(self, x: [__m256; 4]) -> [f32; 4] {
            self.0.sums(x)
        }

        #[inline(always)]
        fn turn_tile(self, x: &mut Tile) {
            self.0.turn_tile(x)
        }

        #[inline(always)]
        fn columns(self, x: &[[f32; 16]; 16], to: &mut [Row; 16], at: usize) {
            self.0.columns(x, to, at)
        }
    }

    /// Runs a job as [`run_512`] does, but never as a part of its caller.
    ///
    /// # Safety
    /// As for [`run_512`].
    #[target_feature(enable = "avx2,f16c,fma,avx512f,avx512bw,avx512vnni")]
    #[inline(never)]
    unsafe fn apart_512<J: Job>(job: J, tiles: Option<Tiles>) -> J::Out {
        job.run(Avx512(Avx2(()), tiles))
    }
}

#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
pub(crate) use amx::{Ready, Tiles};

/// Never made where there are none.
#[cfg(not(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
)))]
pub(crate) use no_tiles::{Ready, Tiles};

/// What [`Tiles`] are to do with the sums of the call before.
#[allow(dead_code)] // nothing reads them where there are none
pub(crate) struct Last<'a> {
    pub(crate) sums: &'a Sums,
    pub(crate) by: &'a Factors,
    pub(crate) x: &'a Margin,
    pub(crate) y: &'a mut Tile,
}

/// Intel's AMX: instructions that multiply "tiles", each of 16 rows of 64
/// bytes in a register of 1 KiB.
#[cfg(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
))]
#[allow(unsafe_code)]
mod amx {
    use super::{Group, Last, Planes, Sums};
    use std::arch::asm;
    use std::arch::x86_64::*;
    use std::cell::Cell;
    use std::ffi::c_long;
    use std::marker::PhantomData;
    use std::sync::OnceLock;

    /// Proof that the CPU has tiles, and AVX2 and AVX-512 F, BW and VNNI, and
    /// that the system lets this process use them. Only [`Tiles::get`]
    /// makes one.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct Tiles(());

    extern "C" {
        fn syscall(number: c_long, ...) -> c_long;
    }

    /// Whether they are there, and allowed.
    fn ask() -> bool {
        // The features std has no stable name for: leaf 7 tells of tiles
        // and of products of bytes, and leaf 29 how large tiles are.
        const TILE: u32 = 1 << 24;
        const INT8: u32 = 1 << 25;
        // SAFETY: any x86-64 CPU has this instruction, and it changes
        // nothing. Newer versions of Rust know that.
        #[allow(unused_unsafe)]
        let id = |leaf, sub| unsafe {
            if __cpuid_count(0, 0).eax < leaf {
                return [0; 4];
            }
            let r = __cpuid_count(leaf, sub);
            [r.eax, r.ebx, r.ecx, r.edx]
        };
        let [.., features] = id(7, 0);
        let sizes = id(29, 1);
        let known = [
            1024 << 16 | 8192, // bytes of a tile, and of all
            8 << 16 | 64,      // tiles, and bytes of a row
            16,                // rows
        ];
        if features & (TILE | INT8) != TILE | INT8 || !sizes.starts_with(&known) {
            return false;
        }
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vnni")
            && std::arch::is_x86_feature_detected!("xsave"))
        {
            return false;
        }
        // Whether the system keeps the state of tiles when it switches
        // between threads.
        const STATE: u64 = 1 << 17 | 1 << 18;
        // SAFETY: the CPU has XSAVE, and the system has turned it on, or std
        // would not report AVX-512.
        if unsafe { _xgetbv(0) } & STATE != STATE {
            return false;
        }
        // Linux gives a process the 8 KiB for each thread only if it asks:
        // arch_prctl(ARCH_REQ_XCOMP_PERM, XFEATURE_XTILEDATA). It says no if
        // a thread has a signal stack too small to hold them.
        // SAFETY: this call takes two numbers and touches no memory.
        unsafe { syscall(158, 0x1023 as c_long, 18 as c_long) == 0 }
    }

    /// What `ldtilecfg` reads.
    #[repr(C, align(64))]
    struct Shape {
        palette: u8,
        start: u8,
        zero: [u8; 14],
        row_bytes: [u16; 16],
        rows: [u8; 16],
    }

    /// All eight tiles in their full size.
    static SHAPE: Shape = Shape {
        palette: 1,
        start: 0,
        zero: [0; 14],
        row_bytes: [64, 64, 64, 64, 64, 64, 64, 64, 0, 0, 0, 0, 0, 0, 0, 0],
        rows: [16, 16, 16, 16, 16, 16, 16, 16, 0, 0, 0, 0, 0, 0, 0, 0],
    };

    thread_local! {
        /// Whether the thread has a [`Ready`].
        static READY: Cell<bool> = const { Cell::new(false) };
    }

    /// The tiles of this thread, set up until this is dropped.
    #[derive(Debug)]
    pub(crate) struct Ready(PhantomData<*const ()>); // of this thread only

    impl Tiles {
        /// Asks the first time it is called.
        pub(crate) fn get() -> Option<Tiles> {
            static THERE: OnceLock<bool> = OnceLock::new();
            THERE.get_or_init(ask).then_some(Tiles(()))
        }

        /// Sets up the tiles of this thread, unless they are.
        pub(crate) fn ready(self) -> Option<Ready> {
            if READY.replace(true) {
                return None;
            }
            // SAFETY: self is proof that the instruction is there and
            // allowed. It reads the 64 bytes of SHAPE, which are a valid
            // configuration. Tile registers are not used otherwise.
            unsafe {
                asm!(
                    "ldtilecfg [{}]",
                    in(reg) &SHAPE,
                    options(nostack, readonly, preserves_flags),
                );
            }
            Some(Ready(PhantomData))
        }
    }

    impl Drop for Ready {
        fn drop(&mut self) {
            // SAFETY: as above. It clears the tiles, which nothing uses
            // between the calls of `multiply`.
            unsafe { asm!("tilerelease", options(nostack, nomem, preserves_flags)) }
            READY.set(false);
        }
    }

    /// Settles row `$j` of the call before in two registers: n is the sum of
    /// the low bytes and 256 times that of the high ones, and m that of the
    /// products of the minimums with the sums in zmm20 to zmm23; then as
    /// `Simd::settle`, with the scales of the activations in zmm24.
    macro_rules! row {
        ($j:literal, $n:literal, $m:literal) => {
            concat!(
                "vpslld ", $n, ", zmmword ptr [{sums} + 1024 + 64*", $j, "], 8\n",
                "vpaddd ", $n, ", ", $n, ", zmmword ptr [{sums} + 64*", $j, "]\n",
                "vpxord ", $m, ", ", $m, ", ", $m, "\n",
                "vpdpwssd ", $m, ", zmm20, dword ptr [{by} + 128 + 16*", $j, "]{{1to16}}\n",
                "vcvtdq2ps ", $n, ", ", $n, "\n",
                "vpdpwssd ", $m, ", zmm21, dword ptr [{by} + 132 + 16*", $j, "]{{1to16}}\n",
                "vmulps ", $n, ", ", $n, ", dword ptr [{by} + 4*", $j, "]{{1to16}}\n",
                "vpdpwssd ", $m, ", zmm22, dword ptr [{by} + 136 + 16*", $j, "]{{1to16}}\n",
                "vpdpwssd ", $m, ", zmm23, dword ptr [{by} + 140 + 16*", $j, "]{{1to16}}\n",
                "vcvtdq2ps ", $m, ", ", $m, "\n",
                "vfnmadd231ps ", $n, ", ", $m, ", dword ptr [{by} + 64 + 4*", $j, "]{{1to16}}\n",
                "vfmadd213ps ", $n, ", zmm24, zmmword ptr [{y} + 64*", $j, "]\n",
                "vmovups zmmword ptr [{y} + 64*", $j, "], ", $n, "\n",
            )
        };
    }

    /// Four rows.
    macro_rules! rows {
        ($a:literal, $b:literal, $c:literal, $d:literal) => {
            concat!(
                row!($a, "zmm16", "zmm17"),
                row!($b, "zmm18", "zmm19"),
                row!($c, "zmm25", "zmm26"),
                row!($d, "zmm27", "zmm28"),
            )
        };
    }

    /// What `row` needs of the activations.
    macro_rules! margin {
        () => {
            concat!(
                "vmovaps zmm20, zmmword ptr [{x}]\n",
                "vmovaps zmm21, zmmword ptr [{x} + 64]\n",
                "vmovaps zmm22, zmmword ptr [{x} + 128]\n",
                "vmovaps zmm23, zmmword ptr [{x} + 192]\n",
                "vmovaps zmm24, zmmword ptr [{x} + 512]\n",
            )
        };
    }

    /// Adds the products of 64 weights of each row, from byte `$at` on: of
    /// their low bytes to tmm0, and of their high bytes to tmm1.
    macro_rules! products {
        ($at:literal) => {
            concat!(
                "tileloadd tmm2, [{q} + {row} + ",
                $at,
                "]\n",
                "tileloadd tmm3, [{w} + {row} + ",
                $at,
                "]\n",
                "tdpbusd tmm0, tmm3, tmm2\n",
                "tileloadd tmm4, [{w} + {row} + 4096 + ",
                $at,
                "]\n",
                "tdpbssd tmm1, tmm4, tmm2\n",
            )
        };
    }

    impl Ready {
        /// Sets `to` to the sums of the products of w and x, and settles
        /// those of the call before.
        ///
        /// Both at once, since the CPU does the one while it waits for the
        /// other: tiles are not multiplied by the units that work on
        /// vectors.
        #[inline(always)]
        pub(crate) fn multiply(&self, w: &Planes, x: &Group, to: &mut Sums, last: Last<'_>) {
            // SAFETY: a `Ready` is proof that the CPU has these
            // instructions, and that this thread's tiles are set up, all in
            // their full size of 16 rows of 64 bytes. Each load of a tile
            // reads 1 KiB from w, from byte 0, 1024, ... 7168 on, or from x,
            // from byte 0 to 3072 on, and each store writes 1 KiB of `to`,
            // from byte 0 and 1024 on, which is all of them. `rows` reads
            // `last.sums` (2 KiB), `last.by` (128 bytes and 16 for each
            // row) and `last.x`, and reads and writes `last.y` (1 KiB), and
            // the vectors loaded with `vmovaps` are aligned as their types
            // are. All registers written are named.
            unsafe {
                asm!(
                    margin!(),
                    "tilezero tmm0",
                    "tilezero tmm1",
                    products!(0),
                    rows!(0, 1, 2, 3),
                    products!(1024),
                    rows!(4, 5, 6, 7),
                    products!(2048),
                    rows!(8, 9, 10, 11),
                    products!(3072),
                    rows!(12, 13, 14, 15),
                    "tilestored [{to} + {row}], tmm0",
                    "tilestored [{to} + {row} + 1024], tmm1",
                    q = in(reg) x,
                    w = in(reg) w,
                    to = in(reg) to,
                    row = in(reg) 64usize,
                    sums = in(reg) last.sums,
                    by = in(reg) last.by,
                    x = in(reg) last.x,
                    y = in(reg) last.y,
                    out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
                    out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
                    out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
                    out("zmm28") _,
                    out("tmm0") _, out("tmm1") _, out("tmm2") _, out("tmm3") _, out("tmm4") _,
                    options(nostack, preserves_flags),
                );
            }
        }

        /// Settles the sums of the last call.
        #[inline(always)]
        pub(crate) fn settle(&self, last: Last<'_>) {
            // SAFETY: as for the same instructions in `multiply`.
            unsafe {
                asm!(
                    margin!(),
                    rows!(0, 1, 2, 3),
                    rows!(4, 5, 6, 7),
                    rows!(8, 9, 10, 11),
                    rows!(12, 13, 14, 15),
                    sums = in(reg) last.sums,
                    by = in(reg) last.by,
                    x = in(reg) last.x,
                    y = in(reg) last.y,
                    out("zmm16") _, out("zmm17") _, out("zmm18") _, out("zmm19") _,
                    out("zmm20") _, out("zmm21") _, out("zmm22") _, out("zmm23") _,
                    out("zmm24") _, out("zmm25") _, out("zmm26") _, out("zmm27") _,
                    out("zmm28") _,
                    options(nostack, preserves_flags),
                );
            }
        }
    }

    /// The low bytes of the products of each number up to 63 with each up to
    /// 15, and then the high ones.
    #[repr(C, align(64))]
    struct Table([[[u8; 16]; 2]; 64]);

    static TIMES: Table = Table({
        let mut t = [[[0; 16]; 2]; 64];
        let mut by = 0;
        #[allow(clippy::indexing_slicing)] // at compile time
        while by < 64 {
            let mut q = 0;
            while q < 16 {
                let [low, high] = ((by * q) as u16).to_le_bytes();
                (t[by][0][q], t[by][1][q]) = (low, high);
                q += 1;
            }
            by += 1;
        }
        t
    });

    /// For each 64 values, where the factors of each 16 are among 16: each
    /// comes in the low bytes of 8 i16s.
    #[repr(C, align(64))]
    struct Places([[u8; 64]; 4]);

    static PLACES: Places = Places({
        let mut all = [[0x80; 64]; 4]; // which gives a zero
        let mut i = 0;
        #[allow(clippy::indexing_slicing)] // at compile time
        while i < 256 {
            if i % 2 == 0 {
                all[i / 64][i % 64] = (i / 16) as u8;
            }
            i += 1;
        }
        all
    });

    impl Planes {
        /// Sets row `row` of all. Of each byte of w, the low half is a
        /// value and the high half the one 32 further on. Each 32 values
        /// have a factor of at most 63.
        #[inline(always)]
        pub(crate) fn set_4(&mut self, _: &Ready, row: usize, w: &[[u8; 32]; 4], by: [u8; 8]) {
            let row = row % 16;
            let Planes([low, high]) = self;
            for (i, w) in w.iter().enumerate() {
                for half in 0..2 {
                    let by = by.get(2 * i + half).map_or(0, |by| usize::from(by % 64));
                    let (Some([t0, t1]), Some(low), Some(high)) = (
                        TIMES.0.get(by),
                        low.get_mut(i).and_then(|l| l.get_mut(row)),
                        high.get_mut(i).and_then(|h| h.get_mut(row)),
                    ) else {
                        continue;
                    };
                    // SAFETY: a `Ready` is proof of AVX2. The loads read
                    // arrays of the size of the vectors, and the stores
                    // write either half of an array of 64 bytes.
                    unsafe {
                        let w = _mm256_loadu_si256(w.as_ptr().cast());
                        let w = if half == 0 {
                            w
                        } else {
                            _mm256_srli_epi16::<4>(w)
                        };
                        let w = _mm256_and_si256(w, _mm256_set1_epi8(0xF));
                        for (t, to) in [(t0, low), (t1, high)] {
                            let t = _mm256_broadcastsi128_si256(_mm_loadu_si128(t.as_ptr().cast()));
                            let to = to.as_mut_ptr().add(32 * half);
                            _mm256_storeu_si256(to.cast(), _mm256_shuffle_epi8(t, w));
                        }
                    }
                }
            }
        }

        /// Sets row `row` of quarter `i`. The values are at most 63, and 32
        /// more than they stand for. Each 16 have a factor, one of the 4
        /// from `by[4 * i]` on.
        #[inline(always)]
        pub(crate) fn set_6(
            &mut self,
            _: &Ready,
            (row, i): (usize, usize),
            q: &[[u8; 32]; 2],
            by: &[u8; 16],
        ) {
            let row = row % 16;
            let Planes([low, high]) = self;
            let (Some(places), Some(low), Some(high)) = (
                PLACES.0.get(i),
                low.get_mut(i).and_then(|l| l.get_mut(row)),
                high.get_mut(i).and_then(|h| h.get_mut(row)),
            ) else {
                return;
            };
            // SAFETY: a `Ready` is proof of AVX-512 F and BW. The loads and
            // stores are of arrays of the size of the vectors.
            unsafe {
                let q = _mm512_loadu_si512(q.as_ptr().cast());
                let by = _mm512_broadcast_i32x4(_mm_loadu_si128(by.as_ptr().cast()));
                let by = _mm512_shuffle_epi8(by, _mm512_loadu_si512(places.as_ptr().cast()));
                // The products of every other byte, and of those between.
                let less = _mm512_maddubs_epi16(_mm512_set1_epi8(32), by);
                let even = _mm512_sub_epi16(_mm512_maddubs_epi16(q, by), less);
                let odd = _mm512_maddubs_epi16(q, _mm512_slli_epi16::<8>(by));
                let odd = _mm512_sub_epi16(odd, less);
                // One's bits where the mask has ones, the other's elsewhere.
                let mask = _mm512_set1_epi16(0xFF);
                let of = _mm512_ternarylogic_epi32::<0xCA>(mask, even, _mm512_slli_epi16::<8>(odd));
                _mm512_storeu_si512(low.as_mut_ptr().cast(), of);
                let of = _mm512_ternarylogic_epi32::<0xCA>(mask, _mm512_srli_epi16::<8>(even), odd);
                _mm512_storeu_si512(high.as_mut_ptr().cast(), of);
            }
        }
    }
}

#[cfg(not(all(
    target_arch = "x86_64",
    target_os = "linux",
    target_pointer_width = "64"
)))]
mod no_tiles {
    use super::{Group, Last, Planes, Sums};

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) enum Tiles {}
    pub(crate) type Ready = Tiles;

    impl Tiles {
        #[cfg(target_arch = "x86_64")]
        pub(crate) fn get() -> Option<Tiles> {
            None
        }

        pub(crate) fn ready(self) -> Option<Ready> {
            match self {}
        }

        pub(crate) fn multiply(&self, _: &Planes, _: &Group, _: &mut Sums, _: Last<'_>) {
            match *self {}
        }

        pub(crate) fn settle(&self, _: Last<'_>) {
            match *self {}
        }
    }

    impl Planes {
        pub(crate) fn set_4(&mut self, no: &Ready, _: usize, _: &[[u8; 32]; 4], _: [u8; 8]) {
            match *no {}
        }

        pub(crate) fn set_6(
            &mut self,
            no: &Ready,
            _: (usize, usize),
            _: &[[u8; 32]; 2],
            _: &[u8; 16],
        ) {
            match *no {}
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::random::{bits, Rand};

    /// Every operation on eight lanes or 32 bytes, as bits.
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
            let bits = |x: S::F| s.store(x).map(bits);
            let ints = |x: S::I| s.store(s.to_f(x)).map(f32::to_bits);
            let (a, b) = (s.load(self.a), s.load(self.b));
            let (w, x) = (s.bytes(self.w), s.bytes(self.x));
            let half = self.w.first_chunk::<16>().unwrap();
            // Whole numbers, as `pow2` takes.
            let whole = s.load(&self.a.map(|x| x.clamp(-126.0, 127.0).round()));
            let mut le = [0; 32];
            s.store_le(a, &mut le);
            let six = s.six::<2>(s.low(w), x);
            let (w2, x2) = (s.join(six, s.low(w)), s.pair(&[*self.x, *self.x]));
            let sums = s.add_dot_by(s.pair_of_ints(), w2, x2, &[-32, 31, 127, -128]);
            let shorts = &mut [0; 16];
            for (y, x) in shorts.iter_mut().zip(self.w.chunks(2)) {
                *y = i16::from_le_bytes([x[0], x[1]]);
            }
            let by = [1, 2, -3, 4];
            let sum = |x: &[u8]| x.iter().map(|x| i16::from(*x as i8)).sum();
            let [low, high] = [sum(&self.x[..16]), sum(&self.x[16..])];
            let all = s.add_all_by::<false>(sums, w2, (x2, &[low, high, low, high]), &by);
            let sums = s.add_dot_by(sums, w2, x2, &by);
            let total = |x: S::II| s.ints(x).iter().sum::<i32>();
            assert_eq!(total(all), total(sums));
            let (none, by) = (s.pair_of_ints(), [5, 5, -6, -6]);
            let all = s.add_all_by::<true>(none, w2, (x2, &[low, high, low, high]), &by);
            assert_eq!(total(all), total(s.add_dot_by(none, w2, x2, &by)));
            let [low, high] = s.halves(sums);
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
                bits(s.load_le(&le)),
                [s.sum(a); 8].map(|x| if x.is_nan() { 1 } else { x.to_bits() }),
                ints(s.dot(w, x)),
                ints(s.add_i(s.dot(w, x), s.dot(s.high(w), x))),
                ints(s.dot(s.nibbles(half), x)),
                ints(s.dot_by(six, x, [-32, 31])),
                ints(s.dot_by(s.low(x), x, [9, -7])),
                ints(low),
                ints(high),
                ints(s.madd(shorts, &s.twice(*self.x.last_chunk().unwrap()))),
                bits(s.splat_half(*self.w.first_chunk().unwrap())),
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

    /// What is done with the widest vectors, for 32 elements of each, and
    /// what it should give.
    struct Wides<'a>([&'a [f32; 32]; 3]);

    impl Job for Wides<'_> {
        type Out = [Vec<f32>; 3];
        #[inline(always)]
        fn run<S: Simd>(self, s: S) -> Self::Out {
            let Wides([a, b, c]) = self;
            let le = a.map(f32::to_le_bytes);
            let n = S::WIDTH;
            let (mut fused, mut spread, mut evens) = (vec![0.0; 32], vec![0.0; 32], vec![0.0; 16]);
            for i in (0..32).step_by(n) {
                let x = s.wide_le(&le[i..]).unwrap();
                let (y, z) = (s.wide(&b[i..]).unwrap(), s.wide(&c[i..]).unwrap());
                s.put(s.fuse(x, y, z), &mut fused[i..]);
                s.put(s.fuse(s.splat(a[7]), y, z), &mut spread[i..]);
            }
            for (i, to) in evens.chunks_mut(n).enumerate() {
                let [x, y] = [0, n].map(|j| s.wide(&a[2 * n * i + j..]).unwrap());
                s.put(s.evens(x, y), to);
            }
            // Only whole vectors are read and written.
            assert!(s.wide(&a[33 - n..]).is_none() && s.wide_le(&le[33 - n..]).is_none());
            let mut short = [1.0; 16];
            s.put(s.splat(2.0), &mut short[17 - n..]);
            assert_eq!(short, [1.0; 16]);
            [fused, spread, evens]
        }
    }

    #[test]
    fn wide_vectors_fuse_with_one_rounding() {
        let mut r = 0x1234_5678_9ABC_DEF1u64;
        let mut next = || {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            r >> 16
        };
        let odd = [
            0.0,
            -0.0,
            1e-45,
            -1e-45,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::MIN,
            f32::INFINITY,
            f32::NAN,
            1.0,
            -1.0,
            1.0 + f32::EPSILON,
            16_777_215.0,
            0.5,
        ];
        for _ in 0..if cfg!(debug_assertions) {
            4_000
        } else {
            100_000
        } {
            let mut some = |scale: i32| {
                [0; 32].map(|_: u32| match (next() % 8, next()) {
                    (0, v) => odd[v as usize % odd.len()],
                    (1, v) => f32::from_bits(v as u32),
                    // Of about the same size, so that a sum cancels or
                    // comes near the middle of two others.
                    (2 | 3, v) => (v % 4096) as f32 * 2f32.powi(scale),
                    (_, v) => f32::from_bits(((v as u32) >> 9) | 0x3F80_0000) - 1.5,
                })
            };
            let (a, b, c) = (some(-12), some(0), some(-24));
            let near = |x: &[f32]| x.iter().map(|x| bits(*x)).collect::<Vec<_>>();
            let fused = |a: &dyn Fn(usize) -> f32, f: fn(f32, f32, f32) -> f32| {
                near(&(0..32).map(|i| f(a(i), b[i], c[i])).collect::<Vec<_>>())
            };
            let want = [
                fused(&|i| a[i], f32::mul_add),
                fused(&|_| a[7], f32::mul_add),
                near(&a.into_iter().step_by(2).collect::<Vec<_>>()),
            ];
            assert_eq!(fused(&|i| a[i], super::fused), want[0], "{a:?} {b:?} {c:?}");
            for level in Level::all() {
                let got = level.run(Wides([&a, &b, &c])).map(|x| near(&x));
                assert_eq!(got, want, "{level:?}: {a:?} {b:?} {c:?}");
            }
        }
    }

    #[test]
    fn every_half_converts() {
        struct All<'a>(&'a [[u8; 2]]);
        impl Job for All<'_> {
            type Out = [Vec<u32>; 2];
            #[inline(always)]
            fn run<S: Simd>(self, s: S) -> Self::Out {
                let mut y = [0.0; 16];
                let mut all = [vec![], vec![]];
                let [half, brain] = &mut all;
                for x in self.0.chunks_exact(S::WIDTH) {
                    s.put(s.wide_half(x).unwrap(), &mut y);
                    half.extend(y[..S::WIDTH].iter().map(|y| bits(*y)));
                    s.put(s.wide_brain(x).unwrap(), &mut y);
                    brain.extend(y[..S::WIDTH].iter().map(|y| bits(*y)));
                }
                // Only as many as there are.
                let short = &self.0[..S::WIDTH - 1];
                assert!(s.wide_half(short).is_none() && s.wide_brain(short).is_none());
                all
            }
        }
        let all: Vec<_> = (0..=u16::MAX).map(u16::to_le_bytes).collect();
        let half: Vec<_> = (0..=u16::MAX).map(|x| bits(f16_to_f32(x))).collect();
        let brain = (0..=u16::MAX).map(|x| bits(bf16_to_f32(x))).collect();
        let want = [half, brain];
        for level in Level::all() {
            assert!(level.run(All(&all)) == want, "{level:?}");
        }
    }

    /// Whatever is done with vectors of f32s, on 16 elements.
    #[inline(always)]
    fn arithmetic<V: Copy, S: Floats<V>>(s: S, a: V, b: V, whole: V) -> [V; 15] {
        [
            s.add(a, b),
            s.sub(a, b),
            s.mul(a, b),
            s.div(a, b),
            s.max(a, b),
            s.min(a, b),
            s.by_sign(a, b, whole),
            s.abs(a),
            s.mul_add(a, b, a),
            s.fuse(a, b, whole),
            s.exp::<0>(a),
            s.exp::<-1>(b),
            s.tanh(a),
            s.pow2(whole),
            s.raise(b, s.add(whole, s.splat(12_582_912.0))),
        ]
    }

    struct Arithmetic<'a> {
        a: &'a [f32; 16],
        b: &'a [f32; 16],
        whole: &'a [f32; 16],
        wide: bool,
    }

    impl Job for Arithmetic<'_> {
        type Out = Vec<[u32; 16]>;
        #[inline(always)]
        fn run<S: Simd>(self, s: S) -> Self::Out {
            let mut all = vec![[0; 16]; 15];
            if self.wide {
                for i in (0..16).step_by(S::WIDTH) {
                    let load = |x: &[f32]| s.wide(&x[i..]).unwrap();
                    let (a, b, whole) = (load(self.a), load(self.b), load(self.whole));
                    let mut y = [0.0; 16];
                    for (all, x) in all.iter_mut().zip(arithmetic(s, a, b, whole)) {
                        s.put(x, &mut y);
                        for (all, y) in all[i..].iter_mut().zip(&y[..S::WIDTH]) {
                            *all = bits(*y);
                        }
                    }
                }
                return all;
            }
            for i in [0, 8] {
                let load = |x: &[f32]| s.load(x[i..].first_chunk().unwrap());
                let (a, b, whole) = (load(self.a), load(self.b), load(self.whole));
                for (all, x) in all.iter_mut().zip(arithmetic(s, a, b, whole)) {
                    all[i..i + 8].copy_from_slice(&s.store(x).map(bits));
                }
            }
            all
        }
    }

    #[test]
    fn wide_vectors_compute_as_others_do() {
        let mut r = Rand(0x0BAD_CAFE_1234_5678);
        let odd = [
            0.0,
            -0.0,
            1e-45,
            f32::MIN_POSITIVE,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            88.0,
            -103.9,
        ];
        for _ in 0..10_000 {
            let mut some = || {
                [0; 16].map(|_: u32| match r.upto(4) {
                    1 => odd[r.upto(odd.len()) - 1],
                    2 => f32::from_bits(r.next() as u32),
                    _ => r.float() * 200.0,
                })
            };
            let (a, b) = (some(), some());
            let whole = some().map(|x| x.clamp(-126.0, 127.0).round());
            let whole = whole.map(|x| if x.is_nan() { 0.0 } else { x });
            let of = |level: Level, wide| {
                level.run(Arithmetic {
                    a: &a,
                    b: &b,
                    whole: &whole,
                    wide,
                })
            };
            let want = of(Level(Kind::Plain), false);
            for level in Level::all() {
                for wide in [false, true] {
                    assert_eq!(of(level, wide), want, "{level:?} {wide}: {a:?} {b:?}");
                }
            }
        }
    }

    /// Here in plain Rust, whose bits those of the others are.
    #[test]
    fn nan_stays_nan() {
        let nan = [f32::NAN; 8];
        let all = [Plain.exp::<0>(nan), Plain.exp::<-1>(nan), Plain.tanh(nan)];
        assert!(all.as_flattened().iter().all(|x| x.is_nan()), "{all:?}");
    }

    /// Sums over lanes, and rows turned to columns.
    struct Lanes<'a>(&'a [[f32; 16]; 16]);

    impl Job for Lanes<'_> {
        type Out = ([f32; 8], [f32; 4], [Tile; 2], Vec<Row>, Vec<[u8; 4]>);
        #[inline(always)]
        fn run<S: Simd>(self, s: S) -> Self::Out {
            let rows = self.0;
            let wide = rows[0].chunks_exact(S::WIDTH);
            let wide: Vec<_> = wide.map(|x| s.wide(x).unwrap()).collect();
            let eight = |i: usize| s.load(rows[i].first_chunk().unwrap());
            let sums = s.sums([eight(1), eight(2), eight(3), eight(4)]);
            for (i, sum) in sums.iter().enumerate() {
                assert_eq!(bits(s.sum(eight(1 + i))), bits(*sum));
            }
            let turned = s.turn(&rows.map(|row| row.map(f32::to_le_bytes)));
            let turned = Tile(turned.map(|row| row.map(f32::from_le_bytes)));
            let mut tile = Tile(*rows);
            s.turn_tile(&mut tile);
            let mut panel = [Row([-1.0; 64]); 16];
            for at in [2, 0] {
                s.columns(rows, &mut panel, at);
            }
            let mut le = vec![[0; 4]; 17];
            for (i, x) in wide.iter().enumerate() {
                s.put_le(*x, &mut le[i * S::WIDTH..]);
            }
            // Only whole vectors are written.
            s.put_le(wide[0], &mut le[18 - S::WIDTH..]);
            assert!(s.store(s.fold(&[])) == [0.0; 8]);
            let folded = s.store(s.fold(&wide));
            (folded, sums, [turned, tile], panel.to_vec(), le)
        }
    }

    #[test]
    fn lanes_are_added_and_turned() {
        let mut r = Rand(0x1357_9BDF_0246_8ACE);
        for _ in 0..1000 {
            let x: [[f32; 16]; 16] = [[0; 16]; 16].map(|x| x.map(|_: u32| r.float()));
            for level in Level::all() {
                let (folded, sums, turned, panel, le) = level.run(Lanes(&x));
                for i in 0..8 {
                    assert_eq!(folded[i], x[0][i] + x[0][i + 8], "{level:?}");
                }
                for (sum, x) in sums.iter().zip(&x[1..]) {
                    let fours: Vec<_> = (0..4).map(|i| x[i] + x[i + 4]).collect();
                    let want = (fours[0] + fours[2]) + (fours[1] + fours[3]);
                    assert_eq!(*sum, want, "{level:?}");
                }
                for (i, row) in x.iter().enumerate() {
                    for (j, x) in row.iter().enumerate() {
                        assert!(turned.iter().all(|t| t.0[j][i] == *x), "{level:?}");
                        let row = panel[j].0;
                        assert!([row[i], row[32 + i]] == [*x; 2], "{level:?}");
                        assert!([row[16 + i], row[48 + i]] == [-1.0; 2], "{level:?}");
                    }
                }
                let want = x[0].iter().map(|x| x.to_le_bytes()).chain([[0; 4]]);
                assert!(le.into_iter().eq(want), "{level:?}");
            }
        }
    }

    /// Weights of 4 and of 6 bits.
    struct Unpack<'a> {
        x: &'a [u8; 32],
        low: &'a [[u8; 32]; 2],
    }

    impl Job for Unpack<'_> {
        type Out = [[[u8; 32]; 2]; 4];
        #[inline(always)]
        fn run<S: Simd>(self, s: S) -> Self::Out {
            let mut all = [[[0; 32]; 2]; 4];
            s.put_pair(s.split(self.x), &mut all[0]);
            s.put_pair(s.sixes::<false>(self.low, self.x), &mut all[1]);
            s.put_pair(s.sixes::<true>(self.low, self.x), &mut all[2]);
            s.put_pair(s.less(s.pair(self.low), 32), &mut all[3]);
            all
        }
    }

    #[test]
    fn weights_unpack() {
        let mut r = Rand(0x7777_1234_5678_9999);
        for _ in 0..2000 {
            let (mut x, mut low) = ([0; 32], [[0; 32]; 2]);
            r.fill(&mut x);
            r.fill(low.as_flattened_mut());
            let half = |x: u8, high: bool| if high { x >> 4 } else { x & 15 };
            for level in Level::all() {
                let all = level.run(Unpack { x: &x, low: &low });
                for i in 0..64 {
                    let (half_of, j) = (i / 32, i % 32);
                    let less = low[half_of][j].wrapping_sub(32);
                    let mut want = [half(x[j], half_of == 1), 0, 0, less];
                    for (high, want) in [false, true].into_iter().zip(&mut want[1..]) {
                        let two = x[j] >> (2 * half_of + 4 * usize::from(high)) & 3;
                        *want = half(low[half_of][j], high) | two << 4;
                    }
                    assert_eq!(all.map(|x| x[half_of][j]), want, "{level:?} {i}");
                }
            }
        }
    }

    /// Products of integers, and what becomes of their sums.
    struct Products<'a> {
        w: &'a [[[u8; 4]; 4]; 4],
        by: [i16; 4],
        x: &'a [[[u8; 32]; 2]; 4],
        pairs: &'a [[[i16; 2]; 16]; 2],
        times: [i16; 2],
        /// Two f16s.
        d: [u8; 4],
        dx: &'a [f32; 16],
        y: &'a [f32; 16],
    }

    #[derive(Debug, PartialEq)]
    struct Computed {
        /// The sums of the products with weights below 16, and of these and
        /// those with weights below 64.
        sums: [[[i32; 16]; 4]; 2],
        pairs: [i32; 16],
        settled: [u32; 16],
        one: u32,
        d: [u32; 2],
    }

    impl Job for Products<'_> {
        type Out = Computed;
        #[inline(always)]
        fn run<S: Simd>(self, s: S) -> Computed {
            let mut n = [s.pair_of_ints(); 4];
            let small = self.w.map(|w| w.map(|w| w.map(|w| w & 15)));
            s.add_products::<4, true>(&mut n, small.each_ref(), self.by, self.x);
            let first = n.map(|n| s.ints(n));
            s.add_products::<4, false>(&mut n, self.w.each_ref(), self.by, self.x);
            let [a, b] = self.pairs;
            let pairs = s.add_pairs(s.add_pairs(n[0], a, self.times), b, [7, -9]);
            let (n, m) = (s.add_pairs(s.pair_of_ints(), a, [256, 1]), n[1]);
            let d = s.two_halves(self.d);
            let mut settled = *self.y;
            s.settle(n, m, d, self.dx, &mut settled);
            let ([n, _], [_, m]) = (s.halves(n), s.halves(m));
            Computed {
                sums: [first, [s.ints(pairs); 4]],
                pairs: s.ints(pairs),
                settled: settled.map(bits),
                one: bits(s.settle_one(n, m, self.d, self.dx[3], self.y[5])),
                d: d.map(bits),
            }
        }
    }

    #[test]
    fn products_of_integers() {
        let mut r = Rand(0xACE0_FBAC_E000_1111);
        for case in 0..3000 {
            let (mut w, mut x) = ([[[0; 4]; 4]; 4], [[[0; 32]; 2]; 4]);
            r.fill(w.as_flattened_mut().as_flattened_mut());
            r.fill(x.as_flattened_mut().as_flattened_mut());
            // As large as they come, in some cases.
            let all = |x: &mut [u8], to: u8| x.fill(to);
            match case % 8 {
                0 => all(x.as_flattened_mut().as_flattened_mut(), 127),
                1 => all(x.as_flattened_mut().as_flattened_mut(), 129),
                _ => {}
            }
            if case % 16 < 2 {
                all(w.as_flattened_mut().as_flattened_mut(), 63);
            }
            let w = w.map(|w| w.map(|w| w.map(|w| w & 63)));
            // Activations are never -128.
            let x = x.map(|x| x.map(|x| x.map(|x| if x == 128 { 127 } else { x })));
            let mut short = || r.next() as i16;
            let pairs = [[[0; 2]; 16]; 2].map(|p| p.map(|p: [u32; 2]| p.map(|_| short() / 2)));
            let by = [short(); 4].map(|_: i16| short() % 128);
            let times = [short() / 2, short() / 2];
            let half = |r: &mut Rand| match r.upto(20) {
                1 => 0x7C00,
                2 => 0x7E00,
                3 => 0,
                _ => crate::f32_to_f16(r.float()),
            };
            let (d, less) = (half(&mut r), half(&mut r));
            let [d0, d1] = [d, less].map(f16_to_f32);
            let mut floats = || [0; 16].map(|_: u32| r.float());
            let (dx, y) = (floats(), floats());

            let sum = |j: usize, row: usize, mask: u8| -> i32 {
                let one = |i: usize| {
                    let w = i32::from(w[j][i / 4][i % 4] & mask);
                    w * i32::from(x[i / 4][row / 8][row % 8 * 4 + i % 4] as i8)
                };
                (0..16).map(one).sum::<i32>() * i32::from(by[j])
            };
            let pair = |i: usize, row: usize, by: [i16; 2]| -> i32 {
                let [a, b] = pairs[i][row].map(i32::from);
                a * i32::from(by[0]) + b * i32::from(by[1])
            };
            let settle = |n: i32, m: i32, dx: f32, y: f32| {
                let t = fused(-d1, m as f32, n as f32 * d0);
                bits(fused(t, dx, y))
            };
            let rows: [usize; 16] = std::array::from_fn(|i| i);
            let both = |j, row| sum(j, row, 15) + sum(j, row, 63);
            let want_pairs = rows.map(|i| both(0, i) + pair(0, i, times) + pair(1, i, [7, -9]));
            let n = rows.map(|i| pair(0, i, [256, 1]));
            let m = rows.map(|i| both(1, i));
            let want = Computed {
                sums: [
                    [0, 1, 2, 3].map(|j| rows.map(|row| sum(j, row, 15))),
                    [want_pairs; 4],
                ],
                pairs: want_pairs,
                settled: rows.map(|i| settle(n[i], m[i], dx[i], y[i])),
                one: settle(n[..8].iter().sum(), m[8..].iter().sum(), dx[3], y[5]),
                d: [d0, d1].map(bits),
            };
            for level in Level::all() {
                let got = level.run(Products {
                    w: &w,
                    by,
                    x: &x,
                    pairs: &pairs,
                    times,
                    d: [d, less].map(u16::to_le_bytes).concat().try_into().unwrap(),
                    dx: &dx,
                    y: &y,
                });
                assert_eq!(got, want, "{level:?}, case {case}");
            }
        }
    }

    /// Products of a whole block. In `small`, weights are at most 15 and
    /// each two factors are the same.
    struct Blocks<'a> {
        w: [Scaled<'a>; 3],
        small: [Scaled<'a>; 3],
        x: &'a Group,
    }

    impl Job for Blocks<'_> {
        type Out = [[[i32; 16]; 3]; 2];
        #[inline(always)]
        fn run<S: Simd>(self, s: S) -> Self::Out {
            let w = s.block_products::<3, false>(self.w, self.x);
            let small = s.block_products::<3, true>(self.small, self.x);
            [w, small].map(|n| n.map(|n| s.ints(n)))
        }
    }

    #[test]
    fn blocks_multiply() {
        let mut r = Rand(0x4242_0101_BABA_7E7E);
        for case in 0..400 {
            let mut group = Group::default();
            let x = group.0.as_flattened_mut().as_flattened_mut();
            let x = x.as_flattened_mut().as_flattened_mut();
            r.fill(x);
            for x in x {
                // Never -128; in some cases as large as they come.
                *x = match (*x, case % 8) {
                    (_, 0) => 127,
                    (_, 1) | (128, _) => 129,
                    (x, _) => x,
                };
            }
            let mut w = [([[[0; 4]; 4]; 16], [0; 16]); 3];
            for (w, by) in &mut w {
                r.fill(w.as_flattened_mut().as_flattened_mut());
                *by = by.map(|_: i16| (r.next() % 256) as i16 - 128);
                if case % 16 < 2 {
                    w.as_flattened_mut().as_flattened_mut().fill(63);
                    by.fill(-128);
                }
                *w = w.map(|w| w.map(|w| w.map(|w| w & 63)));
            }
            let mut small = w;
            for (w, by) in &mut small {
                *w = w.map(|w| w.map(|w| w.map(|w| w & 15)));
                *by = std::array::from_fn(|i| by[i / 2 * 2] & 63);
            }
            for level in Level::all() {
                // They may be less than they are, and then have a sign.
                let negative = level.run(Signed) && case % 2 == 0;
                let mut w = w;
                if negative {
                    for (w, _) in &mut w {
                        *w = w.map(|w| w.map(|w| w.map(|w| w.wrapping_sub(32))));
                    }
                }
                let got = level.run(Blocks {
                    w: w.each_ref().map(|(w, by)| (w, by)),
                    small: small.each_ref().map(|(w, by)| (w, by)),
                    x: &group,
                });
                let want = [w, small].map(|w| {
                    w.map(|(w, by)| {
                        std::array::from_fn(|row| {
                            let one = |i: usize| {
                                let x = group.0[i / 64][i / 16 % 4][i / 4 % 4];
                                let x = i32::from(x[row / 8][row % 8 * 4 + i % 4] as i8);
                                let w = i32::from(w[i / 16][i / 4 % 4][i % 4] as i8);
                                w * x * i32::from(by[i / 16])
                            };
                            (0..256).map(one).sum()
                        })
                    })
                });
                assert_eq!(got, want, "{level:?}, case {case}");
            }
        }
    }

    /// Whether products take negative weights.
    struct Signed;

    impl Job for Signed {
        type Out = bool;
        #[inline(always)]
        fn run<S: Simd>(self, _: S) -> bool {
            S::SIGNED
        }
    }

    /// 256 weights of 4 bits, and a factor for each 32.
    type Fours = ([[u8; 32]; 4], [u8; 8]);

    /// 256 weights of 6 bits, 32 more than they stand for, and a factor for
    /// each 16.
    type Sixes = ([[[u8; 32]; 2]; 4], [u8; 16]);

    /// What tiles are given: 16 rows of weights of each kind.
    struct OnTiles<'a> {
        fours: &'a [Fours],
        sixes: &'a [Sixes],
        x: &'a Group,
        margin: &'a Margin,
        factors: &'a Factors,
        y: &'a Tile,
    }

    /// The products of a row of weights with each of activations.
    type Whole = [[i64; 16]; 16];

    impl Job for OnTiles<'_> {
        type Out = Option<[(Whole, Tile); 2]>;
        #[inline(always)]
        fn run<S: Simd>(self, s: S) -> Self::Out {
            let tiles = s.tiles()?;
            let ready = tiles.ready()?;
            // A thread has only one set.
            assert!(tiles.ready().is_none());
            let mut planes = [Planes::default(), Planes::default()];
            for (row, (w, by)) in self.fours.iter().enumerate() {
                planes[0].set_4(&ready, row, w, *by);
            }
            for (row, (w, by)) in self.sixes.iter().enumerate() {
                for (i, w) in w.iter().enumerate() {
                    planes[1].set_6(&ready, (row, i), w, by);
                }
            }
            let mut sums = [Sums::default(), Sums::default(), Sums::default()];
            let mut y = [self.y.clone(), self.y.clone(), self.y.clone()];
            let [first, second, third] = &mut sums;
            let [y0, y1, y2] = &mut y;
            let last = |sums, y| Last {
                sums,
                by: self.factors,
                x: self.margin,
                y,
            };
            ready.multiply(&planes[0], self.x, second, last(&*first, y0));
            // Settles the sums of the call before.
            ready.multiply(&planes[1], self.x, third, last(&*second, y1));
            ready.settle(last(&*third, y2));
            let whole = |Sums([low, high]): &Sums| -> Whole {
                let of = |j: usize, i: usize| i64::from(low[j][i]) + 256 * i64::from(high[j][i]);
                std::array::from_fn(|j| std::array::from_fn(|i| of(j, i)))
            };
            let [_, y1, y2] = y;
            Some([(whole(second), y1), (whole(third), y2)])
        }
    }

    #[test]
    fn tiles_multiply_and_settle() {
        let mut r = Rand(0x5151_2727_9393_ABAB);
        let mut done = 0;
        for case in 0..300 {
            let mut fours = [([[0; 32]; 4], [0; 8]); 16];
            let mut sixes = [([[[0; 32]; 2]; 4], [0; 16]); 16];
            let mut x = Group::default();
            r.fill(
                x.0.as_flattened_mut()
                    .as_flattened_mut()
                    .as_flattened_mut()
                    .as_flattened_mut(),
            );
            for x in
                x.0.as_flattened_mut()
                    .as_flattened_mut()
                    .as_flattened_mut()
                    .as_flattened_mut()
            {
                // Never -128; in some cases as large as they come.
                *x = match (*x, case % 8) {
                    (_, 0) => 127,
                    (_, 1) | (128, _) => 129,
                    (x, _) => x,
                };
            }
            for ((w, by), (w6, by6)) in fours.iter_mut().zip(&mut sixes) {
                r.fill(w.as_flattened_mut());
                r.fill(by);
                r.fill(w6.as_flattened_mut().as_flattened_mut());
                r.fill(by6);
                if case % 16 < 2 {
                    (*w, *by) = ([[255; 32]; 4], [63; 8]);
                    by6.fill(128);
                    w6.as_flattened_mut()
                        .as_flattened_mut()
                        .fill(if case < 8 { 0 } else { 63 });
                }
                by.iter_mut().for_each(|by| *by &= 63);
                w6.as_flattened_mut()
                    .as_flattened_mut()
                    .iter_mut()
                    .for_each(|w| *w &= 63);
            }
            let (mut margin, mut factors) = (Margin::default(), Factors::default());
            for sum in margin.sums.as_flattened_mut().as_flattened_mut() {
                *sum = (r.next() % 8129) as i16 - 4064;
            }
            for min in factors.mins.as_flattened_mut().as_flattened_mut() {
                *min = (r.next() % 64) as i16;
            }
            let odd = [0.0, f32::INFINITY, f32::NAN];
            for d in factors.d.as_flattened_mut().iter_mut().chain(&mut margin.d) {
                *d = if r.upto(40) > 1 {
                    r.float()
                } else {
                    odd[r.upto(3) - 1]
                };
            }
            let mut y = Tile::default();
            y.0.as_flattened_mut()
                .iter_mut()
                .for_each(|y| *y = r.float() * 1e4);

            // Activation i of a row, and weight i of a row.
            let act = |row: usize, i: usize| {
                let [quarter, four, place] = [i / 64, i / 4 % 16, i % 4];
                let four = x.0[quarter][four / 4][four % 4];
                i64::from(four[row / 8][row % 8 * 4 + place] as i8)
            };
            let four = |row: usize, i: usize| {
                let (w, by) = &fours[row];
                let w = w[i / 64][i % 32];
                let w = if i % 64 < 32 { w & 15 } else { w >> 4 };
                i64::from(w) * i64::from(by[i / 32])
            };
            let six = |row: usize, i: usize| {
                let (w, by) = &sixes[row];
                let w = i64::from(w[i / 64][i / 32 % 2][i % 32]) - 32;
                w * i64::from(by[i / 16] as i8)
            };
            let sum = |w: &dyn Fn(usize, usize) -> i64| -> Whole {
                let one = |j: usize, row: usize| (0..256).map(|i| w(j, i) * act(row, i)).sum();
                std::array::from_fn(|j| std::array::from_fn(|i| one(j, i)))
            };
            let wants = [sum(&four), sum(&six)];
            for level in Level::all() {
                let got = level.run(OnTiles {
                    fours: &fours,
                    sixes: &sixes,
                    x: &x,
                    margin: &margin,
                    factors: &factors,
                    y: &y,
                });
                let Some(got) = got else { continue };
                done += 1;
                for ((n, settled), want) in got.iter().zip(&wants) {
                    assert_eq!(n, want, "case {case}");
                    for (j, i) in (0..256).map(|i| (i / 16, i % 16)) {
                        let pairs = margin.sums[..4].iter().zip(factors.mins[j]);
                        let two = |(x, by): (&[[i16; 2]; 16], [i16; 2])| {
                            let [a, b] = x[i].map(i32::from);
                            a * i32::from(by[0]) + b * i32::from(by[1])
                        };
                        let m: i32 = pairs.map(two).sum();
                        let [d, less] = [factors.d[0][j], factors.d[1][j]];
                        let t = fused(-less, m as f32, want[j][i] as i32 as f32 * d);
                        let want = fused(t, margin.d[i], y.0[j][i]);
                        assert_eq!(bits(settled.0[j][i]), bits(want), "case {case}: {j} {i}");
                    }
                }
            }
        }
        let there = Level::all().iter().any(|level| level.run(HasTiles));
        assert_eq!(done > 0, there);
    }

    struct HasTiles;

    impl Job for HasTiles {
        type Out = bool;
        #[inline(always)]
        fn run<S: Simd>(self, s: S) -> bool {
            s.tiles().is_some()
        }
    }
}
