//! Runs `mim-import`, `mim-export` and `mim-bench` on files of `testdata`. That what they
//! write is right is checked in `import.rs` and `export.rs`, on the library.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use mim::export::{gguf, onnx};
use mim::import::{build_llama, parse, parse_onnx, LlamaOptions};
use mim::File;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/");

/// An empty folder of the test's own.
fn folder(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn import(dir: &Path, args: &[&str]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_mim-import"));
    c.current_dir(dir).args(args).output().unwrap()
}

fn text(o: &Output) -> (String, String) {
    let text = |b: &[u8]| String::from_utf8(b.to_vec()).unwrap();
    (text(&o.stdout), text(&o.stderr))
}

#[test]
fn converts_files() {
    let dir = folder("converts_files");
    let copy = |from: &str, to: &str| {
        std::fs::copy(format!("{ROOT}{from}"), dir.join(to)).unwrap();
        std::fs::read(dir.join(to)).unwrap()
    };
    let read = |name: &str| std::fs::read(dir.join(name)).unwrap();

    let gguf = copy("import/tiny.gguf", "tiny.gguf");
    let out = import(&dir, &["tiny.gguf"]);
    assert!(out.status.success(), "{out:?}");
    assert!(text(&out).0.starts_with("wrote tiny.mim: "), "{out:?}");
    assert_eq!(
        read("tiny.mim"),
        parse(&gguf).unwrap().to_vec(true).unwrap()
    );

    // Values after = or a space, one dash or two.
    let out = import(&dir, &["--nohash=true", "-bench", "--o=a.mim", "tiny.gguf"]);
    let (stdout, _) = text(&out);
    assert!(out.status.success(), "{out:?}");
    assert_eq!(stdout.lines().count(), 4, "{stdout}");
    assert!(stdout.contains("open+read"), "{stdout}");
    assert_eq!(read("a.mim"), parse(&gguf).unwrap().to_vec(false).unwrap());

    let model = copy("llama/tiny-q4km.gguf", "llama.gguf");
    for (args, o) in [
        (
            &["-graph", "llama.gguf"][..],
            LlamaOptions {
                a8: true,
                f16_cache: true,
                ..LlamaOptions::default()
            },
        ),
        (
            &[
                "-graph",
                "-ctx",
                "40",
                "-a8=false",
                "-kv",
                "f32",
                "-slots=3",
                "llama.gguf",
            ],
            LlamaOptions {
                context: 40,
                slots: 3,
                ..LlamaOptions::default()
            },
        ),
    ] {
        let out = import(&dir, args);
        assert!(out.status.success(), "{out:?}");
        assert!(text(&out).0.contains(", llama graph: "), "{out:?}");
        let mut s = parse(&model).unwrap();
        build_llama(&mut s, &o).unwrap();
        assert_eq!(read("llama.mim"), s.to_vec(true).unwrap());
    }

    let onnx = copy("onnx/tiny-cnn.onnx", "cnn.ONNX");
    let out = import(&dir, &["-o", "cnn.mim", "cnn.ONNX"]);
    assert!(out.status.success(), "{out:?}");
    assert_eq!(
        read("cnn.mim"),
        parse_onnx(&onnx).unwrap().to_vec(true).unwrap()
    );
}

#[test]
fn describes_checkpoints_and_merges_shards() {
    let dir = folder("describes_checkpoints");
    for entry in std::fs::read_dir(format!("{ROOT}import/hf-whisper")).unwrap() {
        let path = entry.unwrap().path();
        if path.is_file() {
            std::fs::copy(&path, dir.join(path.file_name().unwrap())).unwrap();
        }
    }
    let out = import(&dir, &["model.safetensors"]);
    assert!(out.status.success(), "{out:?}");
    assert!(
        text(&out)
            .0
            .contains("whisper model described by its config.json"),
        "{out:?}"
    );
    let b = std::fs::read(dir.join("model.mim")).unwrap();
    assert!(File::parse(&b).unwrap().metadata().is_ok());

    let dir = folder("merges_shards");
    for name in ["one", "two"] {
        let header = format!(r#"{{"{name}":{{"dtype":"U8","shape":[1],"data_offsets":[0,1]}}}}"#);
        let mut b = (header.len() as u64).to_le_bytes().to_vec();
        b.extend(header.bytes());
        b.push(7);
        std::fs::write(dir.join(format!("{name}.safetensors")), b).unwrap();
    }
    let out = import(
        &dir,
        &["-o", "all.mim", "one.safetensors", "two.safetensors"],
    );
    assert!(out.status.success(), "{out:?}");
    let b = std::fs::read(dir.join("all.mim")).unwrap();
    assert_eq!(File::parse(&b).unwrap().num_tensors(), 2);
}

#[test]
fn refuses_what_it_cannot_do() {
    let dir = folder("refuses");
    for name in [
        "import/tiny.gguf",
        "import/tiny.safetensors",
        "onnx/tiny-cnn.onnx",
    ] {
        let to = name.split('/').next_back().unwrap();
        std::fs::copy(format!("{ROOT}{name}"), dir.join(to)).unwrap();
    }
    std::fs::write(dir.join("bad.gguf"), b"GGUF").unwrap();
    for (args, code, want) in [
        (&[][..], 2, "usage"),
        (&["-what", "tiny.gguf"], 2, "unknown flag -what"),
        (&["-ctx", "-1", "tiny.gguf"], 2, "-ctx -1"),
        (&["-ctx"], 2, "needs a value"),
        (&["-kv", "f64", "tiny.gguf"], 2, "want f16 or f32"),
        (&["-a8=maybe", "tiny.gguf"], 2, "want true or false"),
        (&["none.gguf"], 1, "none.gguf"),
        (&["bad.gguf"], 1, "bad.gguf"),
        (&["-graph", "tiny.safetensors"], 1, "-graph needs"),
        (&["-bench", "tiny-cnn.onnx"], 1, "-bench does not"),
        (&["tiny-cnn.onnx", "tiny-cnn.onnx"], 1, ""),
        (&["tiny.gguf", "tiny.gguf"], 1, "more than one source"),
        (&["tiny.gguf", "tiny.safetensors"], 1, "cannot merge"),
    ] {
        let out = import(&dir, args);
        assert_eq!(out.status.code(), Some(code), "{args:?}: {out:?}");
        assert!(text(&out).1.contains(want), "{args:?}: {out:?}");
    }
    assert!(!dir.join("tiny.mim").exists());
    assert!(!dir.join("bad.mim").exists());
}

#[test]
fn exports_files() {
    let dir = folder("exports_files");
    let cnn = format!("{ROOT}onnx/tiny-cnn.mim");
    let export = |args: &[&str]| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_mim-export"));
        c.current_dir(&dir).args(args).output().unwrap()
    };
    let bytes = std::fs::read(&cnn).unwrap();
    let file = File::parse(&bytes).unwrap();
    let (mut a, mut b) = (vec![], vec![]);
    gguf(&file, &mut a).unwrap();
    onnx(&file, &mut b).unwrap();
    for (args, name, want) in [
        (&["-o", "cnn.ONNX", &cnn][..], "cnn.ONNX", &b),
        (&["--o=cnn.gguf", &cnn], "cnn.gguf", &a),
        (&["-format=gguf", "-o", "cnn.bin", &cnn], "cnn.bin", &a),
    ] {
        let out = export(args);
        assert!(out.status.success(), "{out:?}");
        assert!(
            text(&out).1.starts_with(&format!("wrote {name} (")),
            "{out:?}"
        );
        assert_eq!(&std::fs::read(dir.join(name)).unwrap(), want);
    }
    let signed = format!("{ROOT}signed.mim");
    let mut bad = bytes.clone();
    *bad.last_mut().unwrap() ^= 1;
    std::fs::write(dir.join("bad.mim"), bad).unwrap();
    for (args, code, want) in [
        (&[][..], 2, "usage"),
        (&["-o", "x.gguf"], 2, "usage"),
        (&["-o", "x.gguf", "a", "b"], 2, "usage"),
        (&["-o", "x.txt", &cnn], 2, "unknown format \"txt\""),
        (&["-what", &cnn], 2, "unknown flag -what"),
        (&["-o"], 2, "needs a value"),
        (&["-o", "x.gguf", "none.mim"], 1, "none.mim"),
        (&["-o", "x.gguf", "bad.mim"], 1, "hash-mismatch"),
        (&["-o", "x.onnx", &signed], 1, "has variables"),
        (
            &["-o", "signed.gguf", &signed],
            0,
            match cfg!(feature = "sign") {
                true => "wrote signed.gguf",
                false => "cannot check",
            },
        ),
    ] {
        let out = export(args);
        assert_eq!(out.status.code(), Some(code), "{args:?}: {out:?}");
        assert!(text(&out).1.contains(want), "{args:?}: {out:?}");
    }
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 5);
}

/// An input that is mapped gives the same file as one that is read.
#[test]
fn converts_mapped_files() {
    let dir = folder("converts_mapped_files");
    for (from, name) in [
        ("llama/tiny-q4km.gguf", "llama.gguf"),
        ("import/tiny.safetensors", "tiny.safetensors"),
        ("onnx/tiny-cnn.onnx", "cnn.onnx"),
    ] {
        std::fs::copy(format!("{ROOT}{from}"), dir.join(name)).unwrap();
        for (out, more) in [("read.mim", "-mmap=false"), ("mapped.mim", "-mmap")] {
            let out = import(&dir, &[more, "-o", out, name]);
            assert!(out.status.success(), "{out:?}");
        }
        let read = |name: &str| std::fs::read(dir.join(name)).unwrap();
        assert!(read("read.mim") == read("mapped.mim"), "{name}");
    }
}

#[test]
fn bench_measures_every_format() {
    let bench = |args: &[&str]| {
        let mut c = Command::new(env!("CARGO_BIN_EXE_mim-bench"));
        c.current_dir(ROOT).args(args).output().unwrap()
    };
    let files = [
        ("import/tiny.gguf", "| gguf |"),
        ("import/tiny.safetensors", "| safetensors |"),
        ("compat/0.2-0.1/dtypes.mim", "| mim |"),
        ("onnx/tiny-cnn.mim", "| mim + graph |"),
    ];
    let names = files.map(|(name, _)| name);
    let out = bench(&[&["-runs", "2"], &names[..]].concat());
    let (table, _) = text(&out);
    assert!(out.status.success(), "{out:?}");
    assert!(table.starts_with("median of 2 runs, warm file"), "{table}");
    let rows: Vec<&str> = table.lines().skip(4).collect();
    assert_eq!(rows.len(), files.len(), "{table}");
    for (row, (name, format)) in rows.iter().zip(files) {
        let name = name.rsplit('/').next().unwrap();
        assert!(row.starts_with(&format!("| {name} {format}")), "{row}");
        assert_eq!(row.matches('|').count(), 9, "{row}");
        assert_eq!(row.contains("unknown"), !cfg!(target_os = "linux"), "{row}");
    }
    if cfg!(target_os = "linux") {
        let out = bench(&["--cold", "-runs=1", "onnx/tiny-cnn.mim"]);
        assert!(text(&out).0.contains("1 runs, cold file"), "{out:?}");
    }
    for (args, code, want) in [
        (&[][..], 2, "no file"),
        (&["-runs"], 2, "needs a value"),
        (&["-runs", "0", "a"], 2, "want a number of 1 or more"),
        (&["-what", "a"], 2, "unknown flag -what"),
        (&["none.mim"], 1, "mim-bench: none.mim: "),
        (&["onnx/cases.txt"], 1, "mim-bench: onnx/cases.txt: "),
        (&["-h"], 0, "usage"),
    ] {
        let out = bench(args);
        assert_eq!(out.status.code(), Some(code), "{args:?}: {out:?}");
        assert!(text(&out).1.contains(want), "{args:?}: {out:?}");
    }
}
