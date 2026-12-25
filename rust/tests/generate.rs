//! Writes text with the small language model of each architecture, from the
//! library and with `mim-run`, and requires the tokens of the float64 oracle.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use common::Json;
use mim::generate::{LanguageModel, Sampler};
use mim::import::{build_llama, parse, LlamaOptions, LLAMA_ARCHITECTURES};
use mim::interp::{Program, Until};
use mim::tokenizer::Encoder;
use mim::{Code, File};
use std::process::{Command, Output, Stdio};
use std::sync::atomic::AtomicBool;

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/");
const CONTEXT: usize = 64;

struct Model {
    bytes: Vec<u8>,
    prompt: String,
    ids: Vec<u32>,
    greedy: Vec<u32>,
}

fn model(arch: &str) -> Model {
    let want = std::fs::read_to_string(format!("{ROOT}{arch}/expected.json")).unwrap();
    let want = Json::parse(&want);
    let gguf = std::fs::read(format!("{ROOT}{arch}/{}", want.get("model").str())).unwrap();
    let mut s = parse(&gguf).unwrap();
    let o = LlamaOptions {
        context: CONTEXT as u64,
        ..LlamaOptions::default()
    };
    build_llama(&mut s, &o).unwrap();
    let ids = |key: &str| {
        let ids = want.get(key).arr().iter();
        ids.map(|i| i.u64() as u32).collect()
    };
    Model {
        bytes: s.to_vec(true).unwrap(),
        prompt: want.get("prompt").str().into(),
        ids: ids("prompt_ids"),
        greedy: ids("greedy"),
    }
}

#[test]
fn the_most_likely_tokens_are_the_oracles() {
    for arch in LLAMA_ARCHITECTURES {
        let m = model(arch);
        let file = File::parse(&m.bytes).unwrap();
        for fast in [false, true] {
            let program = Program::load(&file).unwrap().fast_paths(fast);
            let model = LanguageModel::with_program(&file, program).unwrap();
            assert_eq!(model.context(), CONTEXT);
            let mut ids = vec![];
            let tok = model.tokenizer();
            tok.encode(&m.prompt, true, &mut Encoder::new(), &mut ids)
                .unwrap();
            assert_eq!(ids, m.ids);
            for threads in [1, 3] {
                let made = model.program().with_threads(threads, |w| {
                    let mut g = model.generation(w.session().unwrap());
                    let mut s = Sampler::greedy();
                    let mut made = vec![s.pick(g.feed(&ids).unwrap())];
                    while made.len() < m.greedy.len() {
                        made.push(s.pick(g.feed(&made[made.len() - 1..]).unwrap()));
                    }
                    assert_eq!(g.position(), ids.len() + made.len() - 1);
                    made
                });
                assert_eq!(made, m.greedy, "{arch}, fast {fast}, {threads} threads");
            }
        }
    }
}

/// What cannot be fed is refused, and the text goes on as if it had not
/// been tried.
#[test]
fn a_refused_token_changes_nothing() {
    let m = model("llama");
    let file = File::parse(&m.bytes).unwrap();
    let model = LanguageModel::load(&file).unwrap();
    let mut g = model.generation(model.program().session().unwrap());
    let mut plain = model.generation(model.program().session().unwrap());
    let stop = AtomicBool::new(true);
    let stopped = Until {
        stop: Some(&stop),
        ..Until::default()
    };
    let ids: Vec<u32> = m.ids.iter().chain(&m.greedy).copied().collect();
    for id in ids.iter().cycle().take(CONTEXT) {
        for bad in [
            &[][..],
            &[u32::MAX],
            &[1 << 31],
            &[i32::MAX as u32],
            &[1, 100_000],
            &[1; CONTEXT + 1],
        ] {
            assert_eq!(g.feed(bad).unwrap_err().code(), Code::InvalidOp, "{bad:?}");
        }
        let e = g.feed_until(&[*id], &stopped).unwrap_err();
        assert_eq!(e.code(), Code::Stopped);
        assert_eq!(g.feed(&[*id]).unwrap(), plain.feed(&[*id]).unwrap());
    }
    assert_eq!(g.position(), CONTEXT);
    assert_eq!(g.feed(&[1]).unwrap_err().code(), Code::InvalidOp);

    // Graphs of other models are not language models.
    for name in ["pytorch/tiny-cnn.mim", "llama/tiny-q4km.gguf"] {
        let bytes = std::fs::read(format!("{ROOT}{name}")).unwrap();
        let bytes = match name.ends_with("gguf") {
            // Without a graph.
            true => parse(&bytes).unwrap().to_vec(true).unwrap(),
            false => bytes,
        };
        assert!(LanguageModel::load(&File::parse(&bytes).unwrap()).is_err());
    }
}

fn run(args: &[&str]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_mim-run"));
    c.args(args).output().unwrap()
}

#[test]
fn mim_run_writes_the_oracles_text() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    for arch in LLAMA_ARCHITECTURES {
        let m = model(arch);
        let path = dir.join(format!("run-{arch}.mim"));
        std::fs::write(&path, &m.bytes).unwrap();
        let path = path.to_str().unwrap();
        let file = File::parse(&m.bytes).unwrap();
        let model = LanguageModel::load(&file).unwrap();
        let mut want = m.prompt.clone().into_bytes();
        for id in &m.greedy {
            want.extend_from_slice(model.tokenizer().piece(*id));
        }
        want.push(b'\n');
        let n = m.greedy.len().to_string();
        for more in [
            &[][..],
            &["-ref"],
            &["--threads=1", "-ref=false", "-seed", "-5"],
        ] {
            let args = [&["-m", path, "-p", &m.prompt, "-n", &n], more].concat();
            let out = run(&args);
            assert!(out.status.success(), "{out:?}");
            assert_eq!(out.stdout, want, "{arch} {more:?}");
            let stats = String::from_utf8(out.stderr).unwrap();
            let read = format!("; prompt {} tokens in ", m.ids.len());
            let made = format!("; generated {n} tokens in ");
            assert!(stats.starts_with("load "), "{stats}");
            assert!(stats.contains(&read) && stats.contains(&made), "{stats}");
        }
    }
}

#[test]
fn mim_run_samples_and_says_what_is_wrong() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let m = model("llama");
    let path = dir.join("run-sampled.mim");
    std::fs::write(&path, &m.bytes).unwrap();
    let path = path.to_str().unwrap();
    let text = |seed: &str, n: &str| {
        let args = [
            "-m", path, "-p", &m.prompt, "-temp", "1.5", "-seed", seed, "-n", n,
        ];
        let out = run(&args);
        assert!(out.status.success(), "{out:?}");
        out
    };
    assert_eq!(text("1", "20").stdout, text("1", "20").stdout);
    assert_ne!(text("1", "20").stdout, text("2", "20").stdout);
    // It ends with the context if not before.
    let out = text("1", "100000");
    assert!(out.stdout.starts_with(m.prompt.as_bytes()));

    let long = "a ".repeat(200);
    let cnn = format!("{ROOT}pytorch/tiny-cnn.mim");
    for (args, code, want) in [
        (&[][..], 2, "usage"),
        (&["-m"], 2, "needs a value"),
        (&["-m", path, "more"], 2, "unexpected argument more"),
        (&["-m", path, "-what"], 2, "unknown flag -what"),
        (&["-m", path, "-n", "x"], 2, "whole number"),
        (&["-m", path, "-n", "-1"], 2, "whole number"),
        (&["-m", path, "-temp", "warm"], 2, "want a number"),
        (&["-m", path, "-ref=2"], 2, "true or false"),
        (&["-m", "none.mim", "-p", "a"], 1, "mim-run: mim: io"),
        (&["-m", path, "-p", &long], 1, "the context holds 64"),
        (&["-m", &cnn, "-p", "a"], 1, "mim-run: "),
        (&["-h"], 0, "usage"),
    ] {
        let out = run(args);
        assert_eq!(out.status.code(), Some(code), "{args:?}: {out:?}");
        let said = String::from_utf8(out.stderr).unwrap();
        assert!(said.contains(want), "{args:?}: {said}");
    }

    // A reader that leaves ends it quietly.
    let mut c = Command::new(env!("CARGO_BIN_EXE_mim-run"));
    c.args(["-m", path, "-p", &m.prompt, "-n", "50"]);
    let mut c = c
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(c.stdout.take());
    let out = c.wait_with_output().unwrap();
    assert!(out.status.success() && out.stderr.is_empty(), "{out:?}");
}
