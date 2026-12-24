//! # mim
//!
//! Reader and writer for [Mimir Model](https://github.com/gsoultan/mimir-model)
//! (`.mim`) files, written from the spec with no dependencies. Three
//! features, off by default, add some: `sign`, for signatures, adds
//! `ed25519-dalek`; `remote`, for reading URLs, adds kinetio-http; and `tls`,
//! for `https` ones, adds `rustls` and `webpki-roots`. The only
//! `unsafe` is in three small modules: two call the CPU's SHA-256 and vector
//! instructions, and one maps files into memory, for [`map`]. It is the Rust counterpart of the
//! Go reference package and reads and writes the same bytes.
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

// `unsafe` is denied everywhere except `sha256_hw` and `simd`, which opt in
// to reach the CPU's SHA and vector instructions, and `map`, to map files.
// They say why each use is sound.
#![deny(unsafe_code)]

pub mod adapter;
#[cfg(any(feature = "sign", feature = "remote", test))]
mod base64;
mod bytes;
mod dtype;
mod error;
pub mod export;
mod file;
mod float;
mod format;
pub mod generate;
pub mod graph;
pub mod import;
pub mod interp;
mod json;
pub mod kernels;
#[cfg(feature = "sign")]
mod keys;
mod map;
mod math;
pub mod metadata;
mod quant;
pub mod remote;
mod sha256;
mod sha256_hw;
mod sign;
mod simd;
mod tensor;
pub mod tokenizer;
pub mod training;
mod writer;

pub use adapter::{is_adapter, lora_metadata, Lora, LoraLayer};
pub use dtype::{byte_size, DType};
pub use error::{Code, Error, Result};
pub use file::{
    parse_preamble, parse_sections, read, read_outline, File, Preamble, Scratch, Section, Sections,
    Shape, TensorInfo,
};
pub use float::{
    bf16_to_f32, e2m1_to_f32, e8m0_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, f8_e4m3_to_f32,
    f8_e5m2_to_f32,
};
pub use format::*;
pub use graph::{AttrValue, Graph, GraphBuf, GraphScratch, Opcode, ValueKind};
#[cfg(feature = "sign")]
pub use keys::{parse_public_keys, public_key_pem, SigningKey};
pub use map::{map, Mapped};
pub use metadata::{Metadata, MetadataView, Value, ValueRef};
pub use quant::{dequantize, dequantize_par, quantize, PARALLEL_DEQUANTIZE_MIN};
pub use sha256::Sha256;
pub use sign::{key_id, Signature};
pub use tensor::{tensor_size, Tensor, TensorMut, TensorRef};
pub use tokenizer::Tokenizer;
pub use training::{Training, TrainingBuf, TrainingScratch};
pub use writer::Writer;
