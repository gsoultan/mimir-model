//! mim-inspect prints what the Go tool prints: cmd/mim-inspect/main_test.go
//! checks the same digests, in testdata/inspect.txt.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use mim::{File, Sha256};
use std::process::{Command, Output};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/");

fn inspect(args: &[&str]) -> Output {
    let mut c = Command::new(env!("CARGO_BIN_EXE_mim-inspect"));
    c.args(args).output().unwrap()
}

#[test]
fn output_is_that_of_the_go_tool() {
    let list = std::fs::read_to_string(format!("{ROOT}inspect.txt")).unwrap();
    assert!(list.lines().count() > 20);
    for line in list.lines() {
        let (name, want) = line.split_once(' ').unwrap();
        let path = format!("{ROOT}{name}");
        let bytes = mim::read(&path).unwrap();
        let f = File::parse(&bytes).unwrap();
        let signed = f.signature().is_ok();
        let mut args = vec![];
        if !signed {
            args.push("-verify");
        }
        if f.graph().is_ok() {
            args.push("--graph");
        }
        if f.metadata().is_ok() {
            args.push("-meta");
        }
        args.push(&path);
        let out = inspect(&args);
        assert!(out.status.success(), "{name}: {out:?}");
        let sum = Sha256::digest(&out.stdout);
        assert_eq!(common::hex(&sum[..8]), want, "{name} {args:?}");
        // Without the flag the weights are not read, and nothing else
        // changes.
        if !signed {
            let quick = inspect(&args[1..]);
            let all = String::from_utf8_lossy(&out.stdout).replace("hashes ok\n", "");
            assert_eq!(String::from_utf8_lossy(&quick.stdout), all, "{name}");
        }
        // An outline has everything but the weights.
        let outline = mim::read_outline(&path).unwrap();
        let (p, o) = (f.preamble(), File::parse(&outline).unwrap());
        let weights = p.data_offset as usize..(p.data_offset + p.data_length) as usize;
        assert!(o.weights().iter().all(|b| *b == 0));
        assert_eq!(outline[..weights.start], bytes[..weights.start]);
        assert_eq!(outline[weights.end..], bytes[weights.end..]);
    }
}

#[test]
fn failures_are_reported() {
    let signed = format!("{ROOT}signed.mim");
    let out = inspect(&["-verify", &signed]);
    if cfg!(feature = "sign") {
        assert!(out.status.success(), "{out:?}");
        assert!(String::from_utf8_lossy(&out.stdout).contains("\nsignature ok\n"));
    } else {
        // It cannot verify a signature, and must not pass over that.
        assert_eq!(out.status.code(), Some(1));
        assert!(String::from_utf8_lossy(&out.stderr).contains("cannot verify the signature"));
    }
    for (args, code) in [
        (&[][..], 2),
        (&["-nope", &signed], 2),
        (&["-meta", &signed, "-graph"], 2),
        (&["/no/such/file.mim"], 1),
        (&[concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")], 1),
    ] {
        let out = inspect(args);
        assert_eq!(out.status.code(), Some(code), "{args:?}");
        assert!(!out.stderr.is_empty());
    }
}
