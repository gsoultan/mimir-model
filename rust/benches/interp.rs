//! Times whole models, on one thread, on the inputs recorded with them. The
//! Go side is `go test -bench Models -run xxx ./interp`.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use mim::interp::Program;
use mim::{DType, File, Tensor};
use std::hint::black_box;
use std::time::Instant;

fn main() {
    for name in [
        "tiny-cnn",
        "tiny-gpt",
        "tiny-llama",
        "tiny-llama-kv",
        "audio",
    ] {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/pytorch/");
        let bytes = mim::read(format!("{root}{name}.mim")).unwrap();
        let file = File::parse(&bytes).unwrap();
        let load = Instant::now();
        let program = Program::load(&file).unwrap();
        let g = program.graph();
        // As benchInput in Go.
        let inputs: Vec<(&str, Tensor)> = g
            .main()
            .unwrap()
            .inputs()
            .iter()
            .map(|id| {
                let v = g.value(id as usize).unwrap();
                let dims = v.shape.dims();
                let shape: Vec<usize> = dims
                    .map(|d| if d.is_symbolic() { 4 } else { d.0 as usize })
                    .collect();
                let mut t = Tensor::zeros(v.dtype, &shape).unwrap();
                if v.dtype == DType::F32 {
                    for (i, b) in t.data.chunks_mut(4).enumerate() {
                        b.copy_from_slice(&((i % 13) as f32 / 13.0 - 0.5).to_le_bytes());
                    }
                }
                (v.name, t)
            })
            .collect();
        let feeds: Vec<_> = inputs.iter().map(|(n, t)| (*n, t.view())).collect();
        let mut session = program.session().unwrap();
        session.run(&feeds).unwrap();
        let first = load.elapsed().as_nanos() as f64;
        let mut best = f64::INFINITY;
        for _ in 0..5 {
            let (t, mut n) = (Instant::now(), 0u32);
            while t.elapsed().as_millis() < 200 {
                black_box(session.run(black_box(&feeds)).unwrap());
                n += 1;
            }
            best = best.min(t.elapsed().as_nanos() as f64 / f64::from(n));
        }
        println!("{name:<16} {best:>12.0} ns/run, {first:>12.0} ns to load and run once");
    }
}
