//! Files mapped into memory are the files that are read.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use mim::interp::Program;
use mim::{Code, File};
use std::path::PathBuf;
use std::process::Command;

fn temp(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("mim-map-{}-{name}", std::process::id()))
}

#[test]
fn mapped_files_are_those_read() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/");
    let path = format!("{root}pytorch/tiny-gpt.mim");
    let mapped = mim::map(&path).unwrap();
    assert!(*mapped == *mim::read(&path).unwrap());
    let f = File::parse(&mapped).unwrap();
    f.verify_hashes().unwrap();
    Program::load(&f).unwrap();

    // Threads can share it.
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| File::parse(&mapped).unwrap().verify_hashes().unwrap());
        }
    });
}

#[test]
fn lengths_and_errors() {
    let path = temp("lengths");
    // Around the size of a page, and nothing at all.
    for n in [0, 1, 4095, 4096, 4097, 70_000, 300_000] {
        let bytes: Vec<u8> = (0..n).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &bytes).unwrap();
        let mapped = mim::map(&path).unwrap();
        mapped.prefetch();
        assert!(*mapped == *bytes, "{n} bytes");
    }
    std::fs::remove_file(&path).unwrap();
    assert_eq!(mim::map(&path).unwrap_err().code(), Code::Io);
    assert!(mim::map(std::env::temp_dir()).is_err());
}

/// Writing a model over one that is mapped leaves the mapped one as it was.
#[test]
#[cfg(unix)]
fn a_file_can_be_replaced_while_mapped() {
    use mim::{DType, Writer};
    let path = temp("replaced");
    let write = |byte: u8, n: usize| {
        let data = vec![byte; n];
        let mut w = Writer::new();
        w.add_tensor("t", DType::U8, &[n as u64], &data).unwrap();
        w.write_file(&path).unwrap();
    };
    write(1, 1 << 20);
    let old = mim::map(&path).unwrap();
    write(2, 10);
    let f = File::parse(&old).unwrap();
    f.verify_hashes().unwrap();
    assert!(f.tensor_data(&f.tensor("t").unwrap()) == vec![1; 1 << 20]);
    drop(old);
    let new = mim::map(&path).unwrap();
    assert_eq!(File::parse(&new).unwrap().tensor("t").unwrap().length, 10);
    std::fs::remove_file(&path).unwrap();
}

#[test]
fn mim_run_maps_its_model() {
    let model = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../testdata/compat/0.2-0.1/tiny-llama.mim"
    );
    let run = |more: &[&str]| {
        let run = Command::new(env!("CARGO_BIN_EXE_mim-run"))
            .args(["-m", model, "-p", "a", "-n", "8"])
            .args(more)
            .output()
            .unwrap();
        (run.status.code(), run.stdout)
    };
    let read = run(&[]);
    assert_eq!(read.0, Some(0));
    assert_eq!(run(&["-mmap"]), read);
    assert_eq!(run(&["-mmap=false"]), read);
    assert_eq!(run(&["-mmap=x"]).0, Some(2));
}
