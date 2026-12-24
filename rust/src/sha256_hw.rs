//! SHA-256 on the CPU's own SHA instructions (x86 SHA-NI, Arm SHA2).
//!
//! With `simd.rs` and `map.rs` this is the only module in the crate that
//! contains `unsafe`. The
//! instructions exist only on some CPUs, so each routine is compiled with
//! its target feature and may be called only after a runtime check: that
//! call is the one thing here the compiler cannot verify. Every load and
//! store goes through a reference to a fixed-size array, never through
//! pointer arithmetic, so no access can fall outside its buffer.
//!
//! The results are checked against the FIPS 180-4 vectors and, block for
//! block, against the portable implementation (`sha256.rs` tests).
#![allow(unsafe_code)]

use crate::sha256::K;

/// Hashes whole 64-byte blocks into `h` with hardware instructions.
/// Returns `false`, having done nothing, when the CPU has none.
#[inline]
pub(crate) fn compress(h: &mut [u32; 8], blocks: &[u8]) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("sha")
            && std::arch::is_x86_feature_detected!("sse2")
            && std::arch::is_x86_feature_detected!("ssse3")
            && std::arch::is_x86_feature_detected!("sse4.1")
        {
            // SAFETY: the four features `x86::compress` is compiled with
            // were just detected on this CPU.
            unsafe { x86::compress(h, blocks) };
            return true;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("sha2") {
            // SAFETY: the `sha2` feature `arm::compress` is compiled with
            // was just detected on this CPU (NEON is part of aarch64).
            unsafe { arm::compress(h, blocks) };
            return true;
        }
    }
    let _ = (h, blocks, &K);
    false
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use super::K;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn load(a: &[u8; 16]) -> __m128i {
        // SAFETY: `a` is 16 readable bytes; the load is unaligned.
        unsafe { _mm_loadu_si128(a.as_ptr().cast()) }
    }

    #[inline(always)]
    unsafe fn load_words(a: &[u32; 4]) -> __m128i {
        // SAFETY: `a` is 16 readable bytes; the load is unaligned.
        unsafe { _mm_loadu_si128(a.as_ptr().cast()) }
    }

    #[inline(always)]
    unsafe fn store_words(a: &mut [u32; 4], v: __m128i) {
        // SAFETY: `a` is 16 writable bytes; the store is unaligned.
        unsafe { _mm_storeu_si128(a.as_mut_ptr().cast(), v) }
    }

    /// # Safety
    /// The CPU must support SHA, SSE2, SSSE3 and SSE4.1.
    // Every index into `w` is masked to 0..4.
    #[allow(clippy::indexing_slicing)]
    #[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
    pub(super) unsafe fn compress(h: &mut [u32; 8], blocks: &[u8]) {
        // SAFETY: the caller guarantees the target features, which is all
        // the intrinsics need; the helpers only touch the arrays they get.
        unsafe {
            let (lo, hi) = h.split_at_mut(4);
            let (Some(lo), Some(hi)) = (lo.first_chunk_mut::<4>(), hi.first_chunk_mut::<4>())
            else {
                return;
            };
            let flip = _mm_set_epi64x(0x0C0D_0E0F_0809_0A0B, 0x0405_0607_0001_0203);
            let cdab = _mm_shuffle_epi32(load_words(lo), 0xB1);
            let efgh = _mm_shuffle_epi32(load_words(hi), 0x1B);
            let mut abef = _mm_alignr_epi8(cdab, efgh, 8);
            let mut cdgh = _mm_blend_epi16(efgh, cdab, 0xF0);

            for block in blocks.chunks_exact(64) {
                let (abef0, cdgh0) = (abef, cdgh);
                let mut w = [_mm_setzero_si128(); 4];
                for (slot, bytes) in w.iter_mut().zip(block.chunks_exact(16)) {
                    if let Some(b) = bytes.first_chunk::<16>() {
                        *slot = _mm_shuffle_epi8(load(b), flip);
                    }
                }
                for (i, k) in K.chunks_exact(4).enumerate() {
                    let Some(k) = k.first_chunk::<4>() else {
                        continue;
                    };
                    if i >= 4 {
                        // The next four schedule words, from the last sixteen.
                        let (w0, w1, w2, w3) =
                            (w[i & 3], w[(i + 1) & 3], w[(i + 2) & 3], w[(i + 3) & 3]);
                        let t =
                            _mm_add_epi32(_mm_sha256msg1_epu32(w0, w1), _mm_alignr_epi8(w3, w2, 4));
                        w[i & 3] = _mm_sha256msg2_epu32(t, w3);
                    }
                    let t = _mm_add_epi32(w[i & 3], load_words(k));
                    cdgh = _mm_sha256rnds2_epu32(cdgh, abef, t);
                    abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(t, 0x0E));
                }
                abef = _mm_add_epi32(abef, abef0);
                cdgh = _mm_add_epi32(cdgh, cdgh0);
            }

            let feba = _mm_shuffle_epi32(abef, 0x1B);
            let dchg = _mm_shuffle_epi32(cdgh, 0xB1);
            store_words(lo, _mm_blend_epi16(feba, dchg, 0xF0));
            store_words(hi, _mm_alignr_epi8(dchg, feba, 8));
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod arm {
    use super::K;
    use std::arch::aarch64::*;

    /// # Safety
    /// The CPU must support the `sha2` feature.
    // Every index into `w` is masked to 0..4.
    #[allow(clippy::indexing_slicing)]
    #[target_feature(enable = "sha2")]
    pub(super) unsafe fn compress(h: &mut [u32; 8], blocks: &[u8]) {
        // SAFETY: the caller guarantees the target feature, which is all
        // the intrinsics need; every pointer comes from a reference to an
        // array of exactly the size the load or store touches.
        unsafe {
            let (lo, hi) = h.split_at_mut(4);
            let (Some(lo), Some(hi)) = (lo.first_chunk_mut::<4>(), hi.first_chunk_mut::<4>())
            else {
                return;
            };
            let mut abcd = vld1q_u32(lo.as_ptr());
            let mut efgh = vld1q_u32(hi.as_ptr());

            for block in blocks.chunks_exact(64) {
                let (abcd0, efgh0) = (abcd, efgh);
                let mut w = [vdupq_n_u32(0); 4];
                for (slot, bytes) in w.iter_mut().zip(block.chunks_exact(16)) {
                    if let Some(b) = bytes.first_chunk::<16>() {
                        *slot = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(b.as_ptr())));
                    }
                }
                for (i, k) in K.chunks_exact(4).enumerate() {
                    let Some(k) = k.first_chunk::<4>() else {
                        continue;
                    };
                    if i >= 4 {
                        let (w0, w1, w2, w3) =
                            (w[i & 3], w[(i + 1) & 3], w[(i + 2) & 3], w[(i + 3) & 3]);
                        w[i & 3] = vsha256su1q_u32(vsha256su0q_u32(w0, w1), w2, w3);
                    }
                    let t = vaddq_u32(w[i & 3], vld1q_u32(k.as_ptr()));
                    let prev = abcd;
                    abcd = vsha256hq_u32(prev, efgh, t);
                    efgh = vsha256h2q_u32(efgh, prev, t);
                }
                abcd = vaddq_u32(abcd, abcd0);
                efgh = vaddq_u32(efgh, efgh0);
            }

            vst1q_u32(lo.as_mut_ptr(), abcd);
            vst1q_u32(hi.as_mut_ptr(), efgh);
        }
    }
}
