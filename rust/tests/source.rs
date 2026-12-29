//! Reads files piece by piece through a source of the caller's, damaged ones
//! among them.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use mim::interp::Until;
use mim::remote::{Check, Options, Remote, Source};
use mim::{Code, File};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/");

fn model() -> Vec<u8> {
    mim::read(format!("{ROOT}onnx/tiny-cnn.mim")).unwrap()
}

/// A file in memory, with a size it claims.
struct Memory(Vec<u8>, u64);

impl Source for Memory {
    fn size(&self) -> u64 {
        self.1
    }

    fn read_at(&self, to: &mut [u8], at: u64, _: &Check<'_>) -> mim::Result<()> {
        let at = at as usize;
        to.copy_from_slice(self.0.get(at..at + to.len()).unwrap_or(&vec![0; to.len()]));
        Ok(())
    }
}

#[test]
fn damaged_files_do_no_harm() {
    let until = Until::default();
    let good = model();
    let read =
        |b: Vec<u8>, size, options| Remote::with_source(Box::new(Memory(b, size)), options, &until);
    let size = good.len() as u64;
    for claim in [0, 63, 64, 1 << 46, 1 << 62, u64::MAX] {
        assert!(read(good.clone(), claim, Options::default()).is_err());
    }
    let small = Options {
        max_bytes: size - 1,
        ..Options::default()
    };
    let e = read(good.clone(), size, small).unwrap_err();
    assert_eq!(e.code(), Code::OverBudget);
    // A file that parses is read in full, whatever its bytes are; another is
    // refused, though a file with two faults may be refused for the other.
    let (times, other) = common::fuzz();
    let mut r = 1u64 ^ other << 8;
    let mut next = |n: usize| {
        r = r
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (r >> 33) as usize % n
    };
    let head = File::parse(&good).unwrap().preamble().data_offset as usize;
    let mut kept = 0;
    for _ in 0..3000 * times {
        let mut b = good.clone();
        for _ in 0..1 + next(3) {
            let n = if next(2) == 0 { 200 } else { head };
            b[next(n)] = next(256) as u8;
        }
        let options = Options {
            concurrency: 1 + next(3),
            chunk: 1 + next(5000),
            gap: next(3000),
            ..Options::default()
        };
        let whole = File::parse(&b);
        match read(b.clone(), size, options) {
            Err(e) => assert!(whole.is_err(), "{e}"),
            Ok(mut r) => {
                kept += 1;
                let whole = whole.unwrap();
                for t in whole.tensors().filter(|t| t.name.len() % 2 == 0) {
                    assert_eq!(r.tensor(t.name, &until).unwrap(), whole.tensor_data(&t));
                }
                let _ = r.fetch_graph(&until);
                r.fetch_all(&until).unwrap();
                let f = r.file().unwrap();
                for (a, b) in f.tensors().zip(whole.tensors()) {
                    assert_eq!(f.tensor_data(&a), whole.tensor_data(&b));
                }
            }
        }
    }
    assert!(kept > 100, "{kept}");
}
