//! Writes a model in another format, for llama.cpp, ONNX Runtime and the
//! tools built on them.
//!
//! GGUF ([`gguf`]) holds weights and metadata only. It suits language models
//! whose tensors and keys follow llama.cpp's names: files imported from
//! GGUF, and the Hugging Face language models [`crate::import`] converts.
//! Every block dtype is written byte for byte, so nothing is quantized
//! again.
//!
//! ONNX ([`onnx`]) holds a graph, written op for op: each primitive becomes
//! its ONNX operator, and each composite of the standard library the
//! operators that compute it. Graphs with state, such as a language model's
//! key-value cache, loops or conditionals are refused.
//!
//! What a format cannot hold is a `no-form` error, given before anything is
//! written.
//!
//! ```no_run
//! let bytes = mim::read("model.mim")?;
//! let file = mim::File::parse(&bytes)?;
//! mim::export::write_file(&file, mim::export::Format::Gguf, "model.gguf")?;
//! # Ok::<(), mim::Error>(())
//! ```

mod gguf;
mod onnx;

pub use gguf::gguf;
pub use onnx::onnx;

use crate::{File, Result};
use std::io::Write;
use std::path::Path;

/// A format to write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// llama.cpp's GGUF.
    Gguf,
    /// ONNX.
    Onnx,
}

impl Format {
    /// Its name, which is also the extension of its files.
    pub const fn name(self) -> &'static str {
        match self {
            Format::Gguf => "gguf",
            Format::Onnx => "onnx",
        }
    }

    /// The format of a name, in any case.
    pub fn parse(name: &str) -> Option<Format> {
        [Format::Gguf, Format::Onnx]
            .into_iter()
            .find(|f| name.eq_ignore_ascii_case(f.name()))
    }
}

/// Writes `file` in a format, and returns the number of bytes.
pub fn write(file: &File<'_>, format: Format, w: impl Write) -> Result<u64> {
    match format {
        Format::Gguf => gguf(file, w),
        Format::Onnx => onnx(file, w),
    }
}

/// Writes `file` to a path, where it appears when complete, and returns its
/// size.
pub fn write_file(file: &File<'_>, format: Format, path: impl AsRef<Path>) -> Result<u64> {
    crate::writer::create(path.as_ref(), |w| write(file, format, w))
}
