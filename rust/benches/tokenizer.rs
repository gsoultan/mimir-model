//! Times encoding the prose of spec/container.md and decoding it again. The
//! Go side is `go test -bench Tokenize -run xxx ./tokenizer`.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use mim::tokenizer::{Encoder, Tokenizer};
use mim::File;
use std::hint::black_box;
use std::time::Instant;

fn time(name: &str, bytes: usize, mut f: impl FnMut()) {
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let (t, mut n) = (Instant::now(), 0u32);
        while t.elapsed().as_millis() < 200 {
            f();
            n += 1;
        }
        best = best.min(t.elapsed().as_nanos() as f64 / f64::from(n));
    }
    let speed = bytes as f64 * 1000.0 / best;
    println!("{name:<24} {best:>10.0} ns {speed:>8.0} MB/s");
}

fn main() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/..");
    let text = std::fs::read_to_string(format!("{root}/spec/container.md")).unwrap();
    for name in ["llama", "qwen2"] {
        let bytes = mim::read(format!("{root}/testdata/tokenizer/{name}.mim")).unwrap();
        let file = File::parse(&bytes).unwrap();
        let md = file.metadata().unwrap();
        let tok = Tokenizer::new(&md).unwrap();
        let (mut e, mut ids, mut back) = (Encoder::new(), vec![], vec![]);
        time(&format!("{name}/encode"), text.len(), || {
            ids.clear();
            tok.encode(black_box(&text), true, &mut e, &mut ids)
                .unwrap();
        });
        time(&format!("{name}/encode, no memory"), text.len(), || {
            ids.clear();
            let mut e = Encoder::new();
            tok.encode(black_box(&text), true, &mut e, &mut ids)
                .unwrap();
        });
        time(&format!("{name}/decode"), text.len(), || {
            back.clear();
            tok.decode(black_box(&ids), &mut back);
        });
        assert_eq!(back, text.as_bytes());
        time(&format!("{name}/load"), bytes.len(), || {
            black_box(Tokenizer::new(&md).unwrap());
        });
    }
}
