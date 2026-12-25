//! Times converting files to `.mim` in memory, section hashes included, and
//! back. The Go side is `go test -bench 'Import|Export' -run xxx ./importer
//! ./export`.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use mim::import::{
    build_llama, from_hugging_face, parse, parse_onnx, HfFiles, LlamaOptions, Source,
};
use std::hint::black_box;
use std::time::Instant;

fn time(name: &str, mut f: impl FnMut()) {
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let (t, mut n) = (Instant::now(), 0u32);
        while t.elapsed().as_millis() < 200 {
            f();
            n += 1;
        }
        best = best.min(t.elapsed().as_nanos() as f64 / f64::from(n));
    }
    println!("{name:<24} {best:>10.0} ns");
}

/// Times describing a source, and then converting it too.
fn both(name: &str, source: impl Fn() -> Source<'static>) {
    time(&format!("{name}/describe"), || {
        black_box(source());
    });
    time(&format!("{name}/convert"), || {
        black_box(source().to_vec(true).unwrap());
    });
}

fn main() {
    let read = |name: &str| -> &'static [u8] {
        let path = format!("{}/../testdata/{name}", env!("CARGO_MANIFEST_DIR"));
        std::fs::read(path).unwrap().leak()
    };
    let llama = read("llama/tiny-q4km.gguf");
    both("llama", || {
        let mut s = parse(black_box(llama)).unwrap();
        build_llama(&mut s, &LlamaOptions::default()).unwrap();
        s
    });
    let whisper = read("import/hf-whisper/model.safetensors");
    let files = HfFiles {
        config: Some(read("import/hf-whisper/config.json")),
        generation_config: Some(read("import/hf-whisper/generation_config.json")),
        tokenizer: Some(read("import/hf-whisper/tokenizer.json")),
        ..HfFiles::default()
    };
    both("whisper", || {
        let mut s = parse(black_box(whisper)).unwrap();
        from_hugging_face(&mut s, &files).unwrap();
        s
    });
    let cnn = read("onnx/tiny-cnn.onnx");
    both("cnn", || parse_onnx(black_box(cnn)).unwrap());

    let model = parse(llama).unwrap().to_vec(true).unwrap();
    let model = mim::File::parse(&model).unwrap();
    time("llama/to gguf", || {
        let mut out = Vec::new();
        mim::export::gguf(black_box(&model), &mut out).unwrap();
        black_box(out);
    });
    let model = mim::File::parse(read("onnx/tiny-cnn.mim")).unwrap();
    time("cnn/to onnx", || {
        let mut out = Vec::new();
        mim::export::onnx(black_box(&model), &mut out).unwrap();
        black_box(out);
    });
}
