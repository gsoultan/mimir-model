//! Times reading a training section and a LoRA adapter, both for the 288
//! tensors of a 32-layer model. The Go side is `go test -bench State -run
//! xxx .` in the repository root (container_bench_test.go).
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use mim::training::{HyperBuf, ParamBuf};
use mim::{DType, File, SectionKind, TrainingBuf, TrainingScratch, Writer};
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

fn file(names: &[String], suffixes: &[&str], kind: SectionKind, section: &[u8]) -> Vec<u8> {
    let names: Vec<String> = names
        .iter()
        .flat_map(|n| suffixes.iter().map(move |s| format!("{n}{s}")))
        .collect();
    let mut w = Writer::new();
    for n in &names {
        w.add_tensor(n, DType::F32, &[1, 1], &[0; 4]).unwrap();
    }
    w.add_section(kind, false, section).unwrap();
    w.to_vec().unwrap()
}

fn main() {
    let parts = "attn_k attn_norm attn_output attn_q attn_v ffn_down ffn_gate ffn_norm ffn_up";
    let names: Vec<String> = (0..32)
        .flat_map(|i| parts.split(' ').map(move |n| format!("blk.{i}.{n}.weight")))
        .collect();

    let state = TrainingBuf {
        optimizer: "adamw".into(),
        counters: vec![("step".into(), 1)],
        hypers: vec![HyperBuf {
            name: "lr".into(),
            group: 0,
            value: 1e-4,
        }],
        params: names
            .iter()
            .map(|n| ParamBuf {
                tensor: n.clone(),
                group: 0,
                states: ["m", "v"].map(|s| (s.into(), format!("{n}@{s}"))).into(),
            })
            .collect(),
        extras: vec![],
    };
    let section = state.encode().unwrap();
    let b = file(&names, &["", "@m", "@v"], SectionKind::TRAINING, &section);
    let f = File::parse(&b).unwrap();
    let mut scratch = TrainingScratch::new();
    time("training", || {
        black_box(f.training_with(&mut scratch).unwrap());
    });

    let md = mim::lora_metadata(8.0, None).encode().unwrap();
    let b = file(&names, &[".lora_a", ".lora_b"], SectionKind::METADATA, &md);
    let f = File::parse(&b).unwrap();
    time("lora", || {
        black_box(f.lora().unwrap());
    });
}
