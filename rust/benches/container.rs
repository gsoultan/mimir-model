//! Times the container reader on a file from the compatibility corpus, or
//! on the file named by the first argument. Std only:
//!
//!     cargo bench --bench container [-- path/to/model.mim]
//!
//! The Go side of the comparison is `go test -bench Container -run xxx .`
//! in the repository root (container_bench_test.go).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use mim::{File, GraphScratch, Scratch};
use std::hint::black_box;
use std::time::Instant;

fn time(name: &str, mut f: impl FnMut()) {
    // Calibrate to about 0.3 s, then take the best of 5 runs.
    let mut iters = 1u64;
    loop {
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        if t.elapsed().as_millis() >= 100 || iters >= 1 << 30 {
            break;
        }
        iters *= 2;
    }
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        best = best.min(t.elapsed().as_nanos() as f64 / iters as f64);
    }
    println!("{name:<28} {best:>12.1} ns/op");
}

fn main() {
    let path = std::env::args()
        .skip(1)
        .find(|a| !a.starts_with('-'))
        .unwrap_or_else(|| {
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../testdata/compat/0.2-0.1/tiny-llama.mim"
            )
            .into()
        });
    let bytes = mim::read(&path).unwrap();
    let f = File::parse(&bytes).unwrap();
    let names: Vec<&str> = f.tensors().map(|t| t.name).collect();
    println!("{path}: {} bytes, {} tensors", bytes.len(), names.len());

    let mut scratch = Scratch::new();
    time("parse", || {
        black_box(File::parse_with(black_box(&bytes), &mut scratch).unwrap());
    });
    time("tensor lookup (all)", || {
        for n in &names {
            black_box(f.tensor(black_box(n)).unwrap());
        }
    });
    time("tensor data (all)", || {
        for t in f.tensors() {
            black_box(f.tensor_data(&t).len());
        }
    });
    time("metadata parse", || {
        black_box(f.metadata().unwrap().len());
    });
    let m = f.metadata().unwrap();
    time("metadata get", || {
        black_box(m.get(black_box("general.name")));
    });
    if f.section(mim::SectionKind::GRAPH).is_some() {
        let mut gs = GraphScratch::new();
        time("graph (validate)", || {
            black_box(f.graph_with(&mut gs).unwrap().num_values());
        });
    }
    time("verify hashes", || f.verify_hashes().unwrap());
}
