//! The compatibility corpus (spec/versioning.md §4): files written at each
//! released version, and what a reader must see in them. Also checks that
//! this crate's writer writes the same bytes.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use common::{hex, Json};
use mim::{File, Metadata, Sha256, ValueRef, Writer, FORMAT_MINOR};
use std::path::PathBuf;

fn corpus() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../testdata/compat")
}

fn cases() -> Vec<(PathBuf, Json)> {
    let mut out = Vec::new();
    let mut dirs: Vec<_> = std::fs::read_dir(corpus())
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    dirs.sort();
    for dir in dirs {
        let mut files: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .map(|e| e.unwrap().path())
            .collect();
        files.sort();
        for p in files {
            if p.to_str().unwrap().ends_with(".expected.json") {
                let j = Json::parse(&std::fs::read_to_string(&p).unwrap());
                assert_eq!(j.get("format").str(), "mim-compat");
                out.push((dir.join(j.get("file").str()), j));
            }
        }
    }
    assert!(out.len() >= 7, "corpus not found");
    out
}

fn f64_hex(v: f64) -> String {
    hex(&v.to_bits().to_le_bytes())
}

fn check_value(key: &str, v: ValueRef<'_>, want: &Json) {
    assert_eq!(v.meta_type().name(), want.get("type").str(), "{key}");
    let w = want.get("value");
    match v {
        ValueRef::Int(x) => assert_eq!(x, w.i64(), "{key}"),
        ValueRef::Uint(x) => assert_eq!(x, w.u64(), "{key}"),
        ValueRef::Float(x) => assert_eq!(f64_hex(x), w.str(), "{key}"),
        ValueRef::Bool(x) => assert_eq!(x, w.bool(), "{key}"),
        ValueRef::String(x) => assert_eq!(x, w.str(), "{key}"),
        ValueRef::Bytes(x) => assert_eq!(hex(x), w.str(), "{key}"),
        ValueRef::Ints(x) => {
            assert_eq!(x.len(), w.arr().len(), "{key}");
            assert!(x.ints().eq(w.arr().iter().map(Json::i64)), "{key}");
        }
        ValueRef::Floats(x) => {
            assert_eq!(x.len(), w.arr().len(), "{key}");
            assert!(
                x.floats()
                    .map(f64_hex)
                    .eq(w.arr().iter().map(|j| j.str().to_owned())),
                "{key}"
            );
        }
        ValueRef::Strings(x) => {
            assert_eq!(x.len(), w.arr().len(), "{key}");
            assert!(x.iter().eq(w.arr().iter().map(Json::str)), "{key}");
        }
    }
}

#[test]
fn reader_sees_what_every_released_version_wrote() {
    for (path, want) in cases() {
        let bytes = mim::read(&path).unwrap();
        let f = File::parse(&bytes).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
        f.verify_hashes().unwrap();
        let name = path.display();

        let c = want.get("container");
        let p = f.preamble();
        assert_eq!(u64::from(p.major), c.get("major").u64(), "{name}");
        assert_eq!(u64::from(p.minor), c.get("minor").u64(), "{name}");
        assert_eq!(
            u64::from(p.data_alignment),
            c.get("data_alignment").u64(),
            "{name}"
        );

        let secs = want.get("sections").arr();
        assert_eq!(f.sections().len(), secs.len(), "{name}");
        for (s, w) in f.sections().iter().zip(secs) {
            assert_eq!(u64::from(s.kind.0), w.get("kind").u64(), "{name}");
            assert_eq!(s.required(), w.get("required").bool(), "{name}");
            assert_eq!(
                u64::from(s.hash_alg.0),
                w.get("hash_algorithm").u64(),
                "{name}"
            );
            assert_eq!(s.length, w.get("length").u64(), "{name}");
        }

        let tensors = want.get("tensors").arr();
        assert_eq!(f.num_tensors(), tensors.len(), "{name}");
        for (t, w) in f.tensors().zip(tensors) {
            assert_eq!(t.name, w.get("name").str(), "{name}");
            assert_eq!(t.dtype.name(), w.get("dtype").str(), "{name} {}", t.name);
            assert_eq!(mim::DType::parse(w.get("dtype").str()), Some(t.dtype));
            let dims: Vec<u64> = w.get("shape").arr().iter().map(Json::u64).collect();
            assert_eq!(t.shape.dims(), &dims[..], "{name} {}", t.name);
            assert_eq!(t.offset, w.get("offset").u64(), "{name} {}", t.name);
            assert_eq!(
                hex(&Sha256::digest(f.tensor_data(&t))),
                w.get("sha256").str(),
                "{name} {}",
                t.name
            );
            assert_eq!(f.tensor(t.name), Some(t));
        }

        let meta = f.metadata().unwrap();
        let entries = want.get("metadata").arr();
        assert_eq!(meta.len(), entries.len(), "{name}");
        for ((k, v), w) in meta.iter().zip(entries) {
            assert_eq!(k, w.get("key").str(), "{name}");
            check_value(k, v, w);
            assert_eq!(
                meta.get(k).map(|x| format!("{x:?}")),
                Some(format!("{v:?}")),
                "{name} {k}"
            );
        }
        assert!(meta.get("no.such.key").is_none());
    }
}

/// The graphs of every released version give the outputs recorded with them,
/// with the canonical bodies and on the fast paths.
#[test]
fn graphs_run_as_recorded() {
    let mut ran = 0;
    for (path, want) in cases() {
        ran += common::compat::check_runs(&mim::read(&path).unwrap(), &want);
    }
    assert!(ran >= 10, "only {ran} runs");
}

/// `cargo run --example compatgen` writes the corpus of the next release. As
/// long as the format is that of the last one, it writes the same files.
#[test]
fn the_generator_writes_the_last_released_corpus() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("compatgen");
    let _ = std::fs::remove_dir_all(&dir);
    common::compat::write(&dir).unwrap();
    assert!(
        common::compat::write(&dir).is_err(),
        "a corpus is not rewritten"
    );
    let released = corpus().join("0.2-0.1");
    for s in common::compat::samples() {
        let read = |dir: &PathBuf| {
            let model = mim::read(dir.join(format!("{}.mim", s.name))).unwrap();
            let text = dir.join(format!("{}.expected.json", s.name));
            (model, std::fs::read_to_string(text).unwrap())
        };
        let ((model, text), (want_model, want_text)) = (read(&dir), read(&released));
        // The importer has since come to put the ops of its graphs in another
        // order. The Go one had too, and wrote the same bytes as this one.
        if s.name != "tiny-llama" {
            assert!(model == want_model, "{}.mim differs", s.name);
        }
        // What is only close to the recorded output has other digits, and the
        // notes name what made it.
        let exact = |t: &str| -> Vec<String> {
            let close = "\"check\": \"close\"";
            let lines: Vec<&str> = t.lines().collect();
            let of_close = |i: usize| lines[i].contains("\"data\"") && lines[i + 1].contains(close);
            (0..lines.len())
                .filter(|&i| !of_close(i) && !lines[i].contains("\"notes\""))
                .map(|i| lines[i].to_string())
                .collect()
        };
        assert_eq!(exact(&text), exact(&want_text), "{}", s.name);
    }
}

/// Rebuilding a file from its parts gives the same bytes: the writer keeps
/// the layout, padding, ordering and hashes of the releases.
#[test]
fn writer_reproduces_the_releases_byte_for_byte() {
    let mut checked = 0;
    for (path, _) in cases() {
        let bytes = mim::read(&path).unwrap();
        let f = File::parse(&bytes).unwrap();
        if f.preamble().minor != FORMAT_MINOR {
            continue; // an older writer; only the version field would differ
        }
        let mut tensors: Vec<_> = f.tensors().collect();
        tensors.sort_by_key(|t| (t.offset, t.length));
        let mut w = Writer::new();
        w.data_alignment(f.preamble().data_alignment);
        w.hash(
            f.sections()
                .iter()
                .any(|s| s.hash_alg == mim::HashAlg::SHA256),
        );
        for t in &tensors {
            w.add_tensor(t.name, t.dtype, t.shape.dims(), f.tensor_data(t))
                .unwrap();
        }
        let mut others: Vec<_> = f
            .sections()
            .iter()
            .filter(|s| s.kind != mim::SectionKind::WEIGHTS)
            .collect();
        others.sort_by_key(|s| s.offset);
        for s in &others {
            w.add_section(s.kind, s.required(), f.section_bytes(s))
                .unwrap();
        }
        let out = w.to_vec().unwrap();
        let at = out.iter().zip(&bytes).position(|(a, b)| a != b);
        assert!(
            out == bytes,
            "{}: rewritten file differs at {at:?} ({} vs {})",
            path.display(),
            out.len(),
            bytes.len()
        );
        checked += 1;
    }
    assert!(checked >= 4);
}

/// Decoding a metadata section and encoding it again gives the same bytes.
#[test]
fn metadata_reencodes_to_the_same_bytes() {
    for (path, _) in cases() {
        let bytes = mim::read(&path).unwrap();
        let f = File::parse(&bytes).unwrap();
        let Some(s) = f.section(mim::SectionKind::METADATA) else {
            continue;
        };
        let owned: Metadata = f.metadata().unwrap().to_owned();
        let mut again = owned.encode().unwrap();
        let orig = f.section_bytes(&s);
        again[..4].copy_from_slice(&orig[..4]); // legacy files carry the old magic
        assert!(again == orig, "{}: metadata differs", path.display());
    }
}
