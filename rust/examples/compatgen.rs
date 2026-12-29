//! Writes the compatibility corpus of a release into a new directory
//! (spec/versioning.md §4):
//!
//! ```text
//! cargo run --release --example compatgen -- ../testdata/compat/0.3-0.1
//! ```
//!
//! It refuses a directory that exists: a released one never changes.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

#[path = "../tests/common/mod.rs"]
mod common;

use std::path::PathBuf;
use std::process::ExitCode;

fn main() -> ExitCode {
    let args: Vec<PathBuf> = std::env::args_os().skip(1).map(PathBuf::from).collect();
    let [dir] = &args[..] else {
        eprintln!("usage: compatgen new-directory");
        return ExitCode::from(2);
    };
    match common::compat::write(dir) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("compatgen: {}: {e}", dir.display());
            ExitCode::FAILURE
        }
    }
}
