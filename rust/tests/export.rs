//! Checks the exporters against the Go ones, which wrote the digests in
//! `testdata/export/digests.txt`. ONNX Runtime ran those files, and gave the
//! results of the reference kernels.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use common::graphs::{named, Build};
use common::{base64, hex, Json};
use mim::export::{gguf, onnx, write_file, Format};
use mim::import::{build_llama, parse, LlamaOptions};
use mim::{Code, DType, File, Opcode, Sha256, Tensor, Writer};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/");

fn digest(done: mim::Result<u64>, b: &[u8]) -> String {
    match done {
        Ok(n) => {
            assert_eq!(n, b.len() as u64);
            format!("{n} {}", hex(&Sha256::digest(b)))
        }
        Err(e) => {
            assert!(b.is_empty(), "{e}, after writing {} bytes", b.len());
            "error".into()
        }
    }
}

fn digests(f: &File<'_>) -> String {
    let (mut a, mut b) = (vec![], vec![]);
    let (a, b) = (
        digest(gguf(f, &mut a), &a.clone()),
        digest(onnx(f, &mut b), &b.clone()),
    );
    format!("gguf {a}, onnx {b}")
}

fn cases() -> Vec<(String, Vec<u8>)> {
    let cases = std::fs::read_to_string(format!("{ROOT}export/cases.json")).unwrap();
    let one = |c: &Json| (c.get("name").str().into(), base64(c.get("file").str()));
    Json::parse(&cases).arr().iter().map(one).collect()
}

#[test]
fn writes_what_go_writes() {
    let mut files: std::collections::HashMap<String, Vec<u8>> = cases().into_iter().collect();
    let want = std::fs::read_to_string(format!("{ROOT}export/digests.txt")).unwrap();
    assert!(want.lines().count() > 100);
    let mut differ = vec![];
    for line in want.lines() {
        let (name, want) = line.rsplit_once(": gguf ").unwrap();
        let bytes = files.remove(name).unwrap_or_else(|| {
            let (path, graph) = match name.strip_suffix(" with a graph") {
                Some(path) => (path, true),
                None => (name, false),
            };
            let b = std::fs::read(format!("{ROOT}{path}")).unwrap();
            if !path.ends_with(".gguf") {
                return b;
            }
            let mut source = parse(&b).unwrap();
            if graph {
                let options = LlamaOptions {
                    context: 32,
                    slots: 2,
                    ..Default::default()
                };
                build_llama(&mut source, &options).unwrap();
            }
            source.to_vec(true).unwrap()
        });
        let got = digests(&File::parse(&bytes).unwrap());
        if got != format!("gguf {want}") {
            differ.push(format!("{name}\n  got  {got}\n  want gguf {want}"));
        }
    }
    assert!(files.is_empty(), "not in digests.txt: {:?}", files.keys());
    assert!(differ.is_empty(), "{}", differ.join("\n"));
}

/// A GGUF file that is imported and exported again keeps its tensors and
/// metadata, byte for byte where the order was the same. So it does if a
/// graph was built in between, which can then be built again.
#[test]
fn gguf_comes_back() {
    for arch in ["llama", "qwen2", "qwen3", "gemma2", "gemma3", "phi3"] {
        let b = std::fs::read(format!("{ROOT}{arch}/tiny-q4km.gguf")).unwrap();
        let first = parse(&b).unwrap();
        for graph in [false, true] {
            let mut source = parse(&b).unwrap();
            if graph {
                build_llama(&mut source, &LlamaOptions::default()).unwrap();
            }
            let mim = source.to_vec(true).unwrap();
            let mut again = vec![];
            gguf(&File::parse(&mim).unwrap(), &mut again).unwrap();
            let mut second = parse(&again).unwrap();
            assert_eq!(first.metadata, second.metadata, "{arch}");
            // The graph of a Phi 3 model takes its fused weights apart.
            if !(graph && arch == "phi3") {
                assert_eq!(first.tensors.len(), second.tensors.len(), "{arch}");
                for t in &first.tensors {
                    assert!(second.tensors.contains(t), "{arch}: {}", t.name);
                }
            }
            build_llama(&mut second, &LlamaOptions::default()).unwrap();
        }
    }
}

#[test]
fn refusals() {
    let refused = |b: &[u8], format: Format, want: &str| {
        let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("refused");
        let _ = std::fs::remove_file(&path);
        let e = write_file(&File::parse(b).unwrap(), format, &path).unwrap_err();
        assert_eq!(e.code(), Code::NoForm, "{e}");
        assert!(e.to_string().contains(want), "{e}");
        assert!(!path.exists());
    };
    let mut w = Writer::new();
    w.add_tensor("mask", DType::BOOL, &[4], &[0; 4]).unwrap();
    let plain = w.to_vec().unwrap();
    refused(&plain, Format::Gguf, "\"mask\" is bool");
    refused(&plain, Format::Onnx, "no graph");
    let name = "n".repeat(64);
    let mut w = Writer::new();
    w.add_tensor(&name, DType::I8, &[4], &[0; 4]).unwrap();
    refused(&w.to_vec().unwrap(), Format::Gguf, "longer than 63");

    // Each level calls the next twice, 2^30 ops in all.
    let far = cases().into_iter().find(|(n, _)| n == "nested far");
    refused(&far.unwrap().1, Format::Onnx, "more than 1048576 ops");

    let mut b = Build::new();
    let x = b.input(0, "x", DType::F32, &[1, 2, 3, 4]);
    let y = b.temp(DType::F32, &[1, 2, 3, 4]);
    b.push(0, Opcode::CALL, &[x], &[y], named("rope.v1", vec![]));
    b.output(0, "y", y);
    refused(&b.try_bytes().unwrap(), Format::Onnx, "op 0 (call rope.v1)");
}

/// Exporting a damaged file is an error or gives some file, but never
/// panics or takes long.
#[test]
fn damaged_files_do_no_harm() {
    let (times, other) = common::fuzz();
    let mut r = 0x9e37_79b9_7f4a_7c15u64 ^ other;
    let mut next = |n: usize| {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        ((r >> 20) % n as u64) as usize
    };
    let (mut parsed, mut written) = (0, 0);
    let mut all = cases();
    all.retain(|(name, _)| !name.starts_with("nested "));
    let cnn = std::fs::read(format!("{ROOT}onnx/tiny-cnn.mim")).unwrap();
    all.push(("cnn".into(), cnn));
    for (_, bytes) in &all {
        // Not the hashes, which parsing does not check, nor the weights.
        let f = File::parse(bytes).unwrap();
        let ranges: Vec<_> = f
            .sections()
            .iter()
            .filter(|s| s.kind != mim::SectionKind::WEIGHTS && s.length > 0)
            .map(|s| (s.offset as usize, s.length as usize))
            .collect();
        for _ in 0..200 * times {
            let mut b = bytes.clone();
            for _ in 0..1 + next(3) {
                let (at, len) = ranges[next(ranges.len())];
                let i = at + next(len);
                match next(3) {
                    0 => b[i] = next(256) as u8,
                    1 => b[i] ^= 1 << next(8),
                    _ => b[i] = b[at + next(len)],
                }
            }
            let Ok(f) = File::parse(&b) else { continue };
            parsed += 1;
            written += usize::from(gguf(&f, std::io::sink()).is_ok());
            written += usize::from(onnx(&f, std::io::sink()).is_ok());
        }
    }
    assert!(parsed > 5000 && written > 5000, "{parsed} {written}");
}

/// A weight of any size is decoded in pieces, to the same values.
#[test]
fn decodes_large_weights() {
    let shape = [70, 256];
    let mut t = Tensor::zeros(DType::Q8_0, &shape).unwrap();
    let values: Vec<f32> = (0..70 * 256).map(|i| (i as f32).sin()).collect();
    mim::quantize(DType::Q8_0, &values, &mut t.data).unwrap();
    let mut want = vec![0f32; values.len()];
    mim::dequantize(DType::Q8_0, &t.data, &mut want).unwrap();
    let mut b = Build::new();
    let w = b.stored("w", mim::ValueKind::Weight, t);
    let y = b.temp(DType::F32, &[70, 256]);
    b.push(0, Opcode::DEQUANTIZE, &[w], &[y], vec![]);
    b.output(0, "y", y);
    let bytes = b.try_bytes().unwrap();
    let mut out = vec![];
    onnx(&File::parse(&bytes).unwrap(), &mut out).unwrap();
    let want = common::f32_bytes(&want);
    assert!(out.windows(64).any(|w| w == &want[..64]));
    let at = out.windows(64).position(|w| w == &want[..64]).unwrap();
    assert_eq!(out[at..at + want.len()], want[..]);
}
