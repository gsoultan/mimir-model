//! Runs `mim-import` on the files of `testdata/import`. That the files it
//! writes are the Go tool's is checked in `import.rs`, on the library.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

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
