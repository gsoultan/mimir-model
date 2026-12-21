//! Times the dequantizers on 2^22 elements per dtype, on one thread and on
//! all of them. Std only:
//!
//!     cargo bench --bench quant
//!
//! The Go side is `go test -bench DequantizeAll -run xxx -cpu 1,4 .` in
//! the repository root, on the same input bytes.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use mim::{dequantize, dequantize_par, DType};
use std::hint::black_box;
use std::time::Instant;

fn best_ms(mut f: impl FnMut()) -> f64 {
    f();
    let mut best = f64::INFINITY;
    for _ in 0..15 {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
    }
    best
}

fn main() {
    const N: usize = 1 << 22;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
    println!(
        "{:<12} {:>10} {:>10}   ({threads} threads)",
        "dtype", "1 thread", "parallel"
    );
    for dt in [
        DType::F16,
        DType::BF16,
        DType::Q8_0,
        DType::Q4_0,
        DType::Q4_K,
        DType::Q6_K,
        DType::MXFP4,
        DType::AFFINE4_G64,
    ] {
        // The same bytes as the Go benchmark: xorshift64 seeded with the
        // dtype id, 4096 blocks, repeated.
        let mut x = u64::from(dt.0).wrapping_add(0x9E37_79B9_7F4A_7C15);
        let unit: Vec<u8> = (0..4096 * dt.block_bytes())
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                x as u8
            })
            .collect();
        let len = N / dt.block_elems() as usize * dt.block_bytes() as usize;
        let src: Vec<u8> = unit.iter().copied().cycle().take(len).collect();
        let mut dst = vec![0f32; N];
        let one = best_ms(|| dequantize(dt, black_box(&src), black_box(&mut dst)).unwrap());
        let par =
            best_ms(|| dequantize_par(dt, black_box(&src), black_box(&mut dst), threads).unwrap());
        let gbs = |ms: f64| (4 * N) as f64 / ms / 1e6;
        println!(
            "{:<12} {one:>7.3} ms {par:>7.3} ms   {:.1} / {:.1} GB/s of f32 out",
            dt.name(),
            gbs(one),
            gbs(par)
        );
    }
}
