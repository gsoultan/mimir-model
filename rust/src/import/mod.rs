//! Converts other model formats into mim.
//!
//! Tensors are copied byte for byte: every GGUF block type that mim defines
//! has the same layout, and safetensors stores plain little-endian arrays,
//! so an import never rounds. Neither format carries a graph; for language
//! models [`build_llama`] writes one from the hyperparameters. An ONNX model
//! ([`parse_onnx`]) has its own.
//!
//! A source file is untrusted: every length, count and offset is checked
//! before use, and malformed input is a `bad-source` error.
//!
//! ```no_run
//! use mim::import::{build_llama, parse, LlamaOptions};
//!
//! let bytes = mim::read("tinyllama.gguf")?;
//! let mut source = parse(&bytes)?;
//! build_llama(&mut source, &LlamaOptions::default())?;
//! source.write_file("tinyllama.mim", true)?;
//! # Ok::<(), mim::Error>(())
//! ```

mod build;
mod gguf;
mod hf;
mod llama;
mod onnx;
mod protobuf;
mod safetensors;

pub use gguf::parse_gguf;
pub use hf::{from_hugging_face, HfFiles};
pub use llama::{build_llama, LlamaConfig, LlamaOptions, LLAMA_ARCHITECTURES};
pub use onnx::parse_onnx;
pub use safetensors::parse_safetensors;

use crate::error::{bail, Result};
use crate::metadata::{Metadata, Value};
use crate::{byte_size, DType, GraphBuf, SectionKind, Writer};
use std::borrow::Cow;
use std::collections::HashSet;
use std::path::Path;

/// A tensor of a source file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceTensor<'a> {
    /// Its name.
    pub name: String,
    /// Element type.
    pub dtype: DType,
    /// Row-major shape, the outermost dimension first.
    pub shape: Vec<u64>,
    /// Its bytes: the source's where it stores them as mim does.
    pub data: Cow<'a, [u8]>,
}

impl SourceTensor<'_> {
    /// Checks that the data has the length of the dtype and shape.
    fn check(&self) -> Result<()> {
        if self.shape.len() > crate::MAX_RANK {
            bail!(
                BadSource,
                "tensor {:?} has {} dimensions",
                self.name,
                self.shape.len()
            );
        }
        let n = byte_size(self.dtype, &self.shape)
            .map_err(|e| e.context(format_args!("tensor {:?}", self.name)))?;
        if n != self.data.len() as u64 {
            bail!(
                BadSource,
                "tensor {:?}: {}{:?} needs {n} bytes, has {}",
                self.name,
                self.dtype,
                self.shape,
                self.data.len()
            );
        }
        Ok(())
    }
}

/// The formats a [`Source`] can come from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// llama.cpp's GGUF.
    Gguf,
    /// Hugging Face's safetensors.
    Safetensors,
    /// ONNX.
    Onnx,
}

impl Format {
    /// Its name, which the converted file's metadata keeps.
    pub const fn name(self) -> &'static str {
        match self {
            Format::Gguf => "gguf",
            Format::Safetensors => "safetensors",
            Format::Onnx => "onnx",
        }
    }

    /// The format of a file by its first bytes: an ONNX model is a protocol
    /// buffer, which has nothing to tell it by.
    pub fn detect(b: &[u8]) -> Option<Format> {
        if b.starts_with(b"GGUF") {
            Some(Format::Gguf)
        } else if b.get(8) == Some(&b'{') {
            Some(Format::Safetensors)
        } else {
            None
        }
    }
}

/// A parsed source file, borrowing its bytes.
#[derive(Clone, Debug)]
pub struct Source<'a> {
    /// What it was.
    pub format: Format,
    /// Its tensors.
    pub tensors: Vec<SourceTensor<'a>>,
    /// Its metadata.
    pub metadata: Metadata,
    /// A graph, if the importer built one. The tensor index of its weight,
    /// const and variable values is into `tensors`.
    pub graph: Option<GraphBuf>,
}

/// Parses a GGUF or safetensors file.
pub fn parse(b: &[u8]) -> Result<Source<'_>> {
    match Format::detect(b) {
        Some(Format::Gguf) => parse_gguf(b),
        Some(Format::Safetensors) => parse_safetensors(b),
        _ => bail!(BadSource, "neither a GGUF nor a safetensors file"),
    }
}

/// Combines sources of one format, such as the shards of a checkpoint. No
/// two may have a tensor of the same name; of a metadata key, the last
/// value stays.
pub fn merge<'a>(sources: impl IntoIterator<Item = Source<'a>>) -> Result<Source<'a>> {
    let mut sources = sources.into_iter();
    let Some(mut all) = sources.next() else {
        bail!(BadSource, "no sources");
    };
    let mut names: HashSet<String> = HashSet::new();
    for s in sources {
        if s.graph.is_some() || all.graph.is_some() {
            bail!(BadSource, "a source with a graph cannot be merged");
        }
        if s.format != all.format {
            bail!(
                BadSource,
                "cannot merge {} and {} sources",
                all.format.name(),
                s.format.name()
            );
        }
        if names.is_empty() {
            names.extend(all.tensors.iter().map(|t| t.name.clone()));
        }
        for t in s.tensors {
            if !names.insert(t.name.clone()) {
                bail!(BadSource, "tensor {:?} is in more than one source", t.name);
            }
            all.tensors.push(t);
        }
        all.metadata.0.extend(s.metadata.0);
    }
    Ok(all)
}

impl Source<'_> {
    /// Converts to a `.mim` file in memory, with section hashes if `hash`.
    pub fn to_vec(&self, hash: bool) -> Result<Vec<u8>> {
        self.write(hash, |w| w.to_vec())
    }

    /// Converts to a file, which appears under its name when complete.
    pub fn write_file(&self, path: impl AsRef<Path>, hash: bool) -> Result<()> {
        self.write(hash, |w| w.write_file(path))
    }

    fn write<T>(&self, hash: bool, done: impl FnOnce(&mut Writer<'_>) -> Result<T>) -> Result<T> {
        // In order of name, so that the layout does not depend on the
        // source's order.
        let mut order: Vec<(usize, &SourceTensor<'_>)> = self.tensors.iter().enumerate().collect();
        order.sort_by(|a, b| a.1.name.cmp(&b.1.name));
        let mut graph = None;
        if let Some(g) = &self.graph {
            let mut place = vec![0; order.len()];
            for (at, (i, _)) in order.iter().enumerate() {
                if let Some(p) = place.get_mut(*i) {
                    *p = at as u32;
                }
            }
            let mut g = g.clone();
            for v in &mut g.values {
                if !v.kind.is_stored() || v.zero_init {
                    continue;
                }
                let Some(p) = place.get(v.tensor as usize) else {
                    bail!(
                        BadGraph,
                        "graph value {:?} refers to tensor {} of {}",
                        v.name,
                        v.tensor,
                        place.len()
                    );
                };
                v.tensor = *p;
            }
            graph = Some(g.encode()?);
        }
        let mut md = self.metadata.clone();
        md.insert(
            "import.source_format",
            Value::String(self.format.name().into()),
        );
        let md = md.encode()?;
        let mut w = Writer::new();
        w.hash(hash);
        for (_, t) in &order {
            w.add_tensor(&t.name, t.dtype, &t.shape, &t.data)?;
        }
        if let Some(g) = &graph {
            w.add_section(SectionKind::GRAPH, true, g)?;
        }
        w.add_section(SectionKind::METADATA, false, &md)?;
        done(&mut w)
    }
}
