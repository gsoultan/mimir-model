//! # mim
//!
//! Reader and writer for [Mimir Model](https://github.com/gsoultan/mimir-model)
//! (`.mim`) files, written from the spec with no dependencies and no
//! `unsafe`. It is the Rust counterpart of the Go reference package and
//! reads and writes the same bytes.
//!
//! ```
//! use mim::{DType, File, Writer};
//!
//! let weights = [1.0f32, 2.0, 3.0].map(f32::to_le_bytes).concat();
//! let mut w = Writer::new();
//! w.add_tensor("bias", DType::F32, &[3], &weights)?;
//! let bytes = w.to_vec()?;
//!
//! let f = File::parse(&bytes)?;            // validates; copies nothing
//! let t = f.tensor("bias").ok_or("missing")?;
//! assert_eq!(f.tensor_data(&t), &weights[..]);
//! f.verify_hashes()?;
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! A file is untrusted input. [`File::parse`] checks every offset, length
//! and count before use and reports the first fault with one of the spec's
//! error [`Code`]s; no input makes this crate panic. After parsing, tensor
//! lookups, tensor data and metadata lookups borrow from the input and
//! allocate nothing.

#![forbid(unsafe_code)]

mod bytes;
mod dtype;
mod error;
mod file;
mod format;
pub mod metadata;
mod sha256;
mod writer;

pub use dtype::{byte_size, DType};
pub use error::{Code, Error, Result};
pub use file::{
    parse_preamble, parse_sections, read, File, Preamble, Scratch, Section, Sections, Shape,
    TensorInfo,
};
pub use format::*;
pub use metadata::{Metadata, MetadataView, Value, ValueRef};
pub use sha256::Sha256;
pub use writer::Writer;
