//! Vectors in Arm's NEON registers.

use super::{Floats, Group, Job, Row, Scaled, Simd, Square, Tile};
use std::arch::aarch64::*;
use std::arch::asm;

/// Vectors in pairs of NEON registers. Only [`run`] makes one.
#[derive(Clone, Copy, Debug)]
pub(super) struct Neon(());

/// # Safety
/// The CPU must support NEON and its products of bytes (FEAT_DotProd).
#[target_feature(enable = "neon,dotprod")]
pub(super) unsafe fn run<J: Job>(job: J) -> J::Out {
    job.run(Neon(()))
}

/// Runs a job as [`run`] does, but never as a part of its caller.
///
/// # Safety
/// As for [`run`].
#[target_feature(enable = "neon,dotprod")]
#[inline(never)]
unsafe fn apart<J: Job>(job: J) -> J::Out {
    job.run(Neon(()))
}

/// Calls NEON instructions.
macro_rules! cpu {
    ($e:expr) => {
        // SAFETY: a `Neon` exists only inside `run`, whose caller has made
        // sure of the CPU features. Loads and stores are given a reference to
        // an array of the size they access, and need no alignment. The
        // assembly uses the registers it names, and nothing else.
        unsafe { $e }
    };
}

/// Calls `$f` with the first halves and with the second halves.
macro_rules! both {
    ($f:path, $($x:expr),+) => {
        cpu!([$f($($x[0]),+), $f($($x[1]),+)])
    };
}

type F = [float32x4_t; 2];
type I = [int32x4_t; 2];
type B = [uint8x16_t; 2];
type BB = [uint8x16_t; 4];
type II = [int32x4_t; 4];

impl Floats<F> for Neon {
    #[inline(always)]
    fn splat(self, x: f32) -> F {
        [cpu!(vdupq_n_f32(x)); 2]
    }

    #[inline(always)]
    fn add(self, a: F, b: F) -> F {
        both!(vaddq_f32, a, b)
    }

    #[inline(always)]
    fn mul(self, a: F, b: F) -> F {
        both!(vmulq_f32, a, b)
    }

    #[inline(always)]
    fn sub(self, a: F, b: F) -> F {
        both!(vsubq_f32, a, b)
    }

    #[inline(always)]
    fn div(self, a: F, b: F) -> F {
        both!(vdivq_f32, a, b)
    }

    // The instructions for the larger and the smaller of two give NaN if
    // either is, whichever it is.
    #[inline(always)]
    fn max(self, a: F, b: F) -> F {
        let larger = both!(vcgtq_f32, a, b);
        both!(vbslq_f32, larger, a, b)
    }

    #[inline(always)]
    fn min(self, a: F, b: F) -> F {
        let smaller = both!(vcltq_f32, a, b);
        both!(vbslq_f32, smaller, a, b)
    }

    #[inline(always)]
    fn by_sign(self, x: F, a: F, b: F) -> F {
        let x = both!(vreinterpretq_s32_f32, x);
        let negative = both!(vcltzq_s32, x);
        both!(vbslq_f32, negative, b, a)
    }

    #[inline(always)]
    fn pow2(self, x: F) -> F {
        let (n, bias) = (both!(vcvtq_s32_f32, x), cpu!(vdupq_n_s32(127)));
        let n = both!(vaddq_s32, n, [bias; 2]);
        let n = both!(vshlq_n_s32::<23>, n);
        both!(vreinterpretq_f32_s32, n)
    }

    #[inline(always)]
    fn raise(self, y: F, n: F) -> F {
        let (y, n) = (
            both!(vreinterpretq_s32_f32, y),
            both!(vreinterpretq_s32_f32, n),
        );
        let n = both!(vshlq_n_s32::<23>, n);
        let y = both!(vaddq_s32, y, n);
        both!(vreinterpretq_f32_s32, y)
    }

    #[inline(always)]
    fn fuse(self, a: F, b: F, c: F) -> F {
        both!(vfmaq_f32, c, a, b)
    }
}

impl Neon {
    /// Adds to each lane the sum of 4 products of i8s.
    #[inline(always)]
    fn dots(self, mut sums: int32x4_t, w: uint8x16_t, x: uint8x16_t) -> int32x4_t {
        cpu!(asm!(
            "sdot {sums:v}.4s, {w:v}.16b, {x:v}.16b",
            sums = inout(vreg) sums,
            w = in(vreg) w,
            x = in(vreg) x,
            options(pure, nomem, nostack, preserves_flags),
        ));
        sums
    }

    /// The same with four bytes of w for all lanes: those from `4 * AT` on.
    #[inline(always)]
    fn dots_with<const AT: usize>(
        self,
        mut sums: int32x4_t,
        x: uint8x16_t,
        w: uint8x16_t,
    ) -> int32x4_t {
        cpu!(asm!(
            "sdot {sums:v}.4s, {x:v}.16b, {w:v}.4b[{at}]",
            sums = inout(vreg) sums,
            x = in(vreg) x,
            w = in(vreg) w,
            at = const AT,
            options(pure, nomem, nostack, preserves_flags),
        ));
        sums
    }

    /// Adds the products of 16 weights of each of R rows, those from `16 * i`
    /// on, with as many activations of the first eight rows of a group, or
    /// of the others.
    #[inline(always)]
    fn add_eight<const R: usize>(
        self,
        n: &mut [[int32x4_t; 2]; R],
        w: [Scaled<'_>; R],
        x: &Group,
        (i, half): (usize, usize),
    ) {
        let Some([x0, x1, x2, x3]) = x.0.as_flattened().get(i) else {
            return;
        };
        let mut now = [cpu!(vdupq_n_u8(0)); R];
        for (now, (w, _)) in now.iter_mut().zip(w) {
            if let Some(w) = w.get(i).and_then(|w| w.as_flattened().first_chunk()) {
                *now = self.sixteen(w);
            }
        }
        let of = |x: &[[u8; 32]; 2]| {
            x.get(half)
                .map_or([cpu!(vdupq_n_u8(0)); 2], |x| self.bytes(x))
        };
        let x = of(x0);
        for (n, w) in n.iter_mut().zip(now) {
            *n = [
                self.dots_with::<0>(n[0], x[0], w),
                self.dots_with::<0>(n[1], x[1], w),
            ];
        }
        let x = of(x1);
        for (n, w) in n.iter_mut().zip(now) {
            *n = [
                self.dots_with::<1>(n[0], x[0], w),
                self.dots_with::<1>(n[1], x[1], w),
            ];
        }
        let x = of(x2);
        for (n, w) in n.iter_mut().zip(now) {
            *n = [
                self.dots_with::<2>(n[0], x[0], w),
                self.dots_with::<2>(n[1], x[1], w),
            ];
        }
        let x = of(x3);
        for (n, w) in n.iter_mut().zip(now) {
            *n = [
                self.dots_with::<3>(n[0], x[0], w),
                self.dots_with::<3>(n[1], x[1], w),
            ];
        }
    }

    /// The first four f16s as f32s, and the others.
    #[inline(always)]
    fn whole(self, x: uint16x8_t) -> F {
        let (low, high);
        cpu!(asm!(
            "fcvtl {low:v}.4s, {x:v}.4h",
            "fcvtl2 {high:v}.4s, {x:v}.8h",
            low = out(vreg) low,
            high = lateout(vreg) high,
            x = in(vreg) x,
            options(pure, nomem, nostack, preserves_flags),
        ));
        [low, high]
    }

    #[inline(always)]
    fn sixteen(self, x: &[u8; 16]) -> uint8x16_t {
        cpu!(vld1q_u8(x.as_ptr()))
    }

    /// `(bits >> N & 3) << 4` for each byte.
    #[inline(always)]
    fn above<const N: i32>(self, bits: uint8x16_t) -> uint8x16_t {
        cpu!({
            let bits = match N {
                0 => vshlq_n_u8::<4>(bits),
                2 => vshlq_n_u8::<2>(bits),
                4 => bits,
                _ => vshrq_n_u8::<2>(bits),
            };
            vandq_u8(bits, vdupq_n_u8(0x30))
        })
    }

    /// The sums of the lanes: those two apart, and then both.
    #[inline(always)]
    fn total(self, x: F) -> float32x2_t {
        cpu!({
            let x = vaddq_f32(x[0], x[1]);
            vadd_f32(vget_low_f32(x), vget_high_f32(x))
        })
    }
}

impl Simd for Neon {
    type B = B;
    type I = I;
    type F = F;
    type BB = BB;
    type II = II;
    type W = F;
    const WIDTH: usize = 8;
    const SIGNED: bool = true;

    #[inline(always)]
    fn bytes(self, x: &[u8; 32]) -> B {
        cpu!([vld1q_u8(x.as_ptr()), vld1q_u8(x.as_ptr().add(16))])
    }

    #[inline(always)]
    fn nibbles(self, x: &[u8; 16]) -> B {
        cpu!({
            let x = vld1q_u8(x.as_ptr());
            let eight = vdupq_n_u8(8);
            [
                vsubq_u8(vandq_u8(x, vdupq_n_u8(0xF)), eight),
                vsubq_u8(vshrq_n_u8::<4>(x), eight),
            ]
        })
    }

    #[inline(always)]
    fn low(self, x: B) -> B {
        let mask = cpu!(vdupq_n_u8(0xF));
        both!(vandq_u8, x, [mask; 2])
    }

    #[inline(always)]
    fn high(self, x: B) -> B {
        both!(vshrq_n_u8::<4>, x)
    }

    #[inline(always)]
    fn six<const N: i32>(self, lo: B, [a, b]: B) -> B {
        let two = [self.above::<N>(a), self.above::<N>(b)];
        both!(vorrq_u8, lo, two)
    }

    #[inline(always)]
    fn dot(self, w: B, x: B) -> I {
        let none = cpu!(vdupq_n_s32(0));
        [self.dots(none, w[0], x[0]), self.dots(none, w[1], x[1])]
    }

    #[inline(always)]
    fn dot_by(self, w: B, x: B, by: [i16; 2]) -> I {
        let (n, by) = (self.dot(w, x), by.map(i32::from));
        both!(vmulq_n_s32, n, by)
    }

    #[inline(always)]
    fn join(self, [a, b]: B, [c, d]: B) -> BB {
        [a, b, c, d]
    }

    #[inline(always)]
    fn pair(self, [a, b]: &[[u8; 32]; 2]) -> BB {
        self.join(self.bytes(a), self.bytes(b))
    }

    #[inline(always)]
    fn pair_of_ints(self) -> II {
        [cpu!(vdupq_n_s32(0)); 4]
    }

    #[inline(always)]
    fn add_dot_by(self, [a, b, c, d]: II, w: BB, x: BB, by: &[i16; 4]) -> II {
        let none = cpu!(vdupq_n_s32(0));
        let by = cpu!(vmovl_s16(vld1_s16(by.as_ptr())));
        let n0 = self.dots(none, w[0], x[0]);
        let n1 = self.dots(none, w[1], x[1]);
        let n2 = self.dots(none, w[2], x[2]);
        let n3 = self.dots(none, w[3], x[3]);
        cpu!([
            vmlaq_laneq_s32::<0>(a, n0, by),
            vmlaq_laneq_s32::<1>(b, n1, by),
            vmlaq_laneq_s32::<2>(c, n2, by),
            vmlaq_laneq_s32::<3>(d, n3, by),
        ])
    }

    #[inline(always)]
    fn add_all_by<const SMALL: bool>(
        self,
        sums: II,
        w: BB,
        (x, _): (BB, &[i16; 4]),
        by: &[i16; 4],
    ) -> II {
        if !SMALL {
            return self.add_dot_by(sums, w, x, by);
        }
        let none = cpu!(vdupq_n_s32(0));
        let n0 = self.dots(self.dots(none, w[0], x[0]), w[1], x[1]);
        let n1 = self.dots(self.dots(none, w[2], x[2]), w[3], x[3]);
        let [a, b, c, d] = sums;
        cpu!({
            let by = vld1_s16(by.as_ptr());
            let by = vmovl_s16(by);
            [
                vmlaq_laneq_s32::<0>(a, n0, by),
                vmlaq_laneq_s32::<2>(b, n1, by),
                c,
                d,
            ]
        })
    }

    #[inline(always)]
    fn halves(self, [a, b, c, d]: II) -> [I; 2] {
        [[a, b], [c, d]]
    }

    #[inline(always)]
    fn madd(self, a: &[i16; 16], b: &[i16; 16]) -> I {
        cpu!({
            let two = |at: usize| (vld1q_s16(a.as_ptr().add(at)), vld1q_s16(b.as_ptr().add(at)));
            let sums = |(a, b)| {
                let low = vmull_s16(vget_low_s16(a), vget_low_s16(b));
                vpaddq_s32(low, vmull_high_s16(a, b))
            };
            [sums(two(0)), sums(two(8))]
        })
    }

    #[inline(always)]
    fn twice(self, x: [u8; 8]) -> [i16; 16] {
        let mut y = [0i16; 16];
        cpu!({
            let x = vcreate_u8(u64::from_le_bytes(x));
            let x = vzip1q_u8(vcombine_u8(x, x), vcombine_u8(x, x));
            vst1q_u16(y.as_mut_ptr().cast(), vmovl_u8(vget_low_u8(x)));
            vst1q_u16(y.as_mut_ptr().add(8).cast(), vmovl_high_u8(x));
        });
        y
    }

    #[inline(always)]
    fn splat_half(self, x: [u8; 2]) -> F {
        self.whole(cpu!(vdupq_n_u16(u16::from_le_bytes(x))))
    }

    #[inline(always)]
    fn add_i(self, a: I, b: I) -> I {
        both!(vaddq_s32, a, b)
    }

    #[inline(always)]
    fn to_f(self, x: I) -> F {
        both!(vcvtq_f32_s32, x)
    }

    #[inline(always)]
    fn load(self, x: &[f32; 8]) -> F {
        cpu!([vld1q_f32(x.as_ptr()), vld1q_f32(x.as_ptr().add(4))])
    }

    #[inline(always)]
    fn store(self, x: F) -> [f32; 8] {
        let mut y = [0.0; 8];
        self.put(x, &mut y);
        y
    }

    #[inline(always)]
    fn load_le(self, x: &[u8; 32]) -> F {
        let x = self.bytes(x);
        both!(vreinterpretq_f32_u8, x)
    }

    #[inline(always)]
    fn store_le(self, x: F, to: &mut [u8; 32]) {
        cpu!({
            vst1q_u8(to.as_mut_ptr(), vreinterpretq_u8_f32(x[0]));
            vst1q_u8(to.as_mut_ptr().add(16), vreinterpretq_u8_f32(x[1]));
        })
    }

    #[inline(always)]
    fn wide(self, x: &[f32]) -> Option<F> {
        Some(self.load(x.first_chunk()?))
    }

    #[inline(always)]
    fn wide_le(self, x: &[[u8; 4]]) -> Option<F> {
        Some(self.load_le(x.first_chunk::<8>()?.as_flattened().first_chunk()?))
    }

    #[inline(always)]
    fn wide_half(self, x: &[[u8; 2]]) -> Option<F> {
        let x = self.sixteen(x.first_chunk::<8>()?.as_flattened().first_chunk()?);
        Some(self.whole(cpu!(vreinterpretq_u16_u8(x))))
    }

    #[inline(always)]
    fn wide_brain(self, x: &[[u8; 2]]) -> Option<F> {
        let x = self.sixteen(x.first_chunk::<8>()?.as_flattened().first_chunk()?);
        Some(cpu!({
            let x = vreinterpretq_u16_u8(x);
            [
                vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(x))),
                vreinterpretq_f32_u32(vshll_high_n_u16::<16>(x)),
            ]
        }))
    }

    #[inline(always)]
    fn put(self, x: F, to: &mut [f32]) {
        if let Some(to) = to.first_chunk_mut::<8>() {
            cpu!({
                vst1q_f32(to.as_mut_ptr(), x[0]);
                vst1q_f32(to.as_mut_ptr().add(4), x[1]);
            });
        }
    }

    #[inline(always)]
    fn put_le(self, x: F, to: &mut [[u8; 4]]) {
        if let Some(to) = to.first_chunk_mut::<8>() {
            if let Some(to) = to.as_flattened_mut().first_chunk_mut() {
                self.store_le(x, to);
            }
        }
    }

    #[inline(always)]
    fn evens(self, a: F, b: F) -> F {
        cpu!([vuzp1q_f32(a[0], a[1]), vuzp1q_f32(b[0], b[1])])
    }

    #[inline(always)]
    fn split(self, x: &[u8; 32]) -> BB {
        let x = self.bytes(x);
        self.join(self.low(x), self.high(x))
    }

    #[inline(always)]
    fn sixes<const HIGH: bool>(self, [a, b]: &[[u8; 32]; 2], high: &[u8; 32]) -> BB {
        let (a, b, high) = (self.bytes(a), self.bytes(b), self.bytes(high));
        if HIGH {
            self.join(
                self.six::<4>(self.high(a), high),
                self.six::<6>(self.high(b), high),
            )
        } else {
            self.join(
                self.six::<0>(self.low(a), high),
                self.six::<2>(self.low(b), high),
            )
        }
    }

    #[inline(always)]
    fn put_pair(self, x: BB, to: &mut [[u8; 32]; 2]) {
        let to = to.as_flattened_mut().as_chunks_mut::<16>().0;
        for (to, x) in to.iter_mut().zip(x) {
            cpu!(vst1q_u8(to.as_mut_ptr(), x));
        }
    }

    #[inline(always)]
    fn less(self, [a, b, c, d]: BB, by: u8) -> BB {
        cpu!({
            let by = vdupq_n_u8(by);
            [
                vsubq_u8(a, by),
                vsubq_u8(b, by),
                vsubq_u8(c, by),
                vsubq_u8(d, by),
            ]
        })
    }

    #[inline(always)]
    fn add_products<const R: usize, const SMALL: bool>(
        self,
        sums: &mut [II; R],
        w: [&[[u8; 4]; 4]; R],
        by: [i16; R],
        x: &[[[u8; 32]; 2]; 4],
    ) {
        let [x0, x1, x2, x3] = x.each_ref();
        for ((sums, w), by) in sums.iter_mut().zip(w).zip(by) {
            let Some(w) = w.as_flattened().first_chunk() else {
                continue;
            };
            let w = self.sixteen(w);
            let mut n = self.pair_of_ints();
            for (n, x) in n.iter_mut().zip(self.pair(x0)) {
                *n = self.dots_with::<0>(*n, x, w);
            }
            for (n, x) in n.iter_mut().zip(self.pair(x1)) {
                *n = self.dots_with::<1>(*n, x, w);
            }
            for (n, x) in n.iter_mut().zip(self.pair(x2)) {
                *n = self.dots_with::<2>(*n, x, w);
            }
            for (n, x) in n.iter_mut().zip(self.pair(x3)) {
                *n = self.dots_with::<3>(*n, x, w);
            }
            for (sum, n) in sums.iter_mut().zip(n) {
                *sum = cpu!(vmlaq_n_s32(*sum, n, i32::from(by)));
            }
        }
    }

    #[inline(always)]
    fn block_products<const R: usize, const SMALL: bool>(
        self,
        w: [Scaled<'_>; R],
        x: &Group,
    ) -> [II; R] {
        let mut sums = [self.pair_of_ints(); R];
        // Eight rows of activations at a time, so that all the sums, those of
        // the products that have a factor in common too, stay in registers.
        for half in 0..2 {
            let mut all = [[cpu!(vdupq_n_s32(0)); 2]; R];
            for i in (0..16).step_by(if SMALL { 2 } else { 1 }) {
                let mut n = [[cpu!(vdupq_n_s32(0)); 2]; R];
                self.add_eight(&mut n, w, x, (i, half));
                if SMALL {
                    self.add_eight(&mut n, w, x, (i + 1, half));
                }
                for ((all, n), (_, by)) in all.iter_mut().zip(n).zip(w) {
                    let by = i32::from(by.get(i).copied().unwrap_or(0));
                    for (all, n) in all.iter_mut().zip(n) {
                        *all = cpu!(vmlaq_n_s32(*all, n, by));
                    }
                }
            }
            for (sums, all) in sums.iter_mut().zip(all) {
                for (sum, all) in sums.iter_mut().skip(2 * half).zip(all) {
                    *sum = all;
                }
            }
        }
        sums
    }

    #[inline(always)]
    fn ints(self, x: II) -> [i32; 16] {
        let mut y = [0; 16];
        for (y, x) in y.as_chunks_mut::<4>().0.iter_mut().zip(x) {
            cpu!(vst1q_s32(y.as_mut_ptr(), x));
        }
        y
    }

    #[inline(always)]
    fn two_halves(self, x: [u8; 4]) -> [f32; 2] {
        let x = cpu!(vreinterpretq_u16_u32(vdupq_n_u32(u32::from_le_bytes(x))));
        let [x, _] = self.whole(x);
        cpu!([vgetq_lane_f32::<0>(x), vgetq_lane_f32::<1>(x)])
    }

    #[inline(always)]
    fn add_pairs(self, mut sums: II, x: &[[i16; 2]; 16], by: [i16; 2]) -> II {
        for (sum, x) in sums.iter_mut().zip(x.as_chunks::<4>().0) {
            cpu!({
                let x = vld1q_s16(x.as_flattened().as_ptr());
                let (a, b) = (vuzp1q_s16(x, x), vuzp2q_s16(x, x));
                *sum = vmlal_n_s16(*sum, vget_low_s16(a), by[0]);
                *sum = vmlal_n_s16(*sum, vget_low_s16(b), by[1]);
            });
        }
        sums
    }

    #[inline(always)]
    fn settle(self, n: II, m: II, [d, less]: [f32; 2], by: &[f32; 16], y: &mut [f32; 16]) {
        let nm = n.into_iter().zip(m);
        let by = by.as_chunks::<4>().0;
        for (((n, m), by), y) in nm.zip(by).zip(y.as_chunks_mut::<4>().0) {
            cpu!({
                let (n, m) = (vcvtq_f32_s32(n), vcvtq_f32_s32(m));
                let t = vfmsq_n_f32(vmulq_n_f32(n, d), m, less);
                let to = vfmaq_f32(vld1q_f32(y.as_ptr()), t, vld1q_f32(by.as_ptr()));
                vst1q_f32(y.as_mut_ptr(), to);
            });
        }
    }

    #[inline(always)]
    fn settle_one(self, n: I, m: I, d: [u8; 4], by: f32, y: f32) -> f32 {
        let [d, less] = self.two_halves(d);
        cpu!({
            let (n, m) = (vaddq_s32(n[0], n[1]), vaddq_s32(m[0], m[1]));
            // n, m and the same again.
            let nm = vpaddq_s32(vpaddq_s32(n, m), n);
            let nm = vcvt_f32_s32(vget_low_s32(nm));
            let (n, m) = (vget_lane_f32::<0>(nm), vget_lane_f32::<1>(nm));
            (-less).mul_add(m, n * d).mul_add(by, y)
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
    fn fold(self, x: &[F]) -> F {
        match x {
            [a, b, ..] => self.add(*a, *b),
            _ => self.splat(0.0),
        }
    }

    #[inline(always)]
    fn sum(self, x: F) -> f32 {
        let x = self.total(x);
        cpu!(vpadds_f32(x))
    }

    #[inline(always)]
    fn sums(self, [a, b, c, d]: [F; 4]) -> [f32; 4] {
        let (a, b, c, d) = (self.total(a), self.total(b), self.total(c), self.total(d));
        let mut y = [0.0; 4];
        cpu!({
            let (ab, cd) = (vcombine_f32(a, b), vcombine_f32(c, d));
            vst1q_f32(y.as_mut_ptr(), vpaddq_f32(ab, cd));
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

/// Sets the columns of y to the rows of x, each being 16 by 16 elements of
/// 4 bytes. The rows of y are `step` bytes apart.
///
/// # Safety
/// The CPU must support NEON. x must have 1024 bytes to read, and y 64 to
/// write at each of 16 multiples of `step`.
#[inline(always)]
unsafe fn turned(x: *const u8, y: *mut u8, step: usize) {
    for (row, column) in (0..16).map(|i| (i / 4 * 4, i % 4 * 4)) {
        // SAFETY: rows up to `row + 3` and columns up to `column + 3` of x are
        // read, and of y, columns and rows are written.
        unsafe {
            let x = x.add(row * 64 + column * 4);
            let one = |i: usize| vreinterpretq_u32_u8(vld1q_u8(x.add(64 * i)));
            let (a, b, c, d) = (one(0), one(1), one(2), one(3));
            let (ac, bd) = (vzip1q_u32(a, c), vzip1q_u32(b, d));
            let (ac2, bd2) = (vzip2q_u32(a, c), vzip2q_u32(b, d));
            let y = y.add(column * step + row * 4);
            let put = |i: usize, x| vst1q_u8(y.add(i * step), vreinterpretq_u8_u32(x));
            put(0, vzip1q_u32(ac, bd));
            put(1, vzip2q_u32(ac, bd));
            put(2, vzip1q_u32(ac2, bd2));
            put(3, vzip2q_u32(ac2, bd2));
        }
    }
}
