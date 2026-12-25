use crate::error::{bail, Result};
use crate::metadata::{MetadataView, ValueRef};
use crate::{DType, File};
use std::io::Write;

/// The ggml type with the layout of a dtype.
fn ggml_type(dt: DType) -> Option<u32> {
    Some(match dt {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::Q4_0 => 2,
        DType::Q8_0 => 8,
        DType::Q4_K => 12,
        DType::Q6_K => 14,
        DType::I8 => 24,
        DType::I16 => 25,
        DType::I32 => 26,
        DType::I64 => 27,
        DType::F64 => 28,
        DType::BF16 => 30,
        DType::MXFP4 => 39,
        _ => return None,
    })
}

// GGUF value types.
const UINT8: u32 = 0;
const UINT32: u32 = 4;
const INT32: u32 = 5;
const FLOAT32: u32 = 6;
const BOOL: u32 = 7;
const STRING: u32 = 8;
const ARRAY: u32 = 9;
const UINT64: u32 = 10;
const INT64: u32 = 11;

const ALIGNMENT: u64 = 32;

/// The longest tensor name llama.cpp takes: `GGML_MAX_NAME` less the zero
/// that ends it.
const MAX_NAME: usize = 63;

/// Starts the names of the metadata and constants the importer adds for its
/// graph alone.
const GRAPH: &str = "mim.";

fn padding(n: u64) -> usize {
    (n.wrapping_neg() % ALIGNMENT) as usize
}

const ZEROS: [u8; ALIGNMENT as usize] = [0; ALIGNMENT as usize];

/// The part of a file before its tensors.
struct Header(Vec<u8>);

impl Header {
    fn put<const N: usize>(&mut self, b: [u8; N]) {
        self.0.extend_from_slice(&b);
    }

    fn u32(&mut self, v: u32) {
        self.put(v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.put(v.to_le_bytes());
    }

    fn str(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.0.extend_from_slice(s.as_bytes());
    }

    fn array(&mut self, of: u32, len: usize) {
        self.u32(ARRAY);
        self.u32(of);
        self.u64(len as u64);
    }

    /// A value, with the narrowest type llama.cpp reads for it.
    fn value(&mut self, v: ValueRef<'_>) {
        match v {
            ValueRef::Int(v) => match i32::try_from(v) {
                Ok(v) => {
                    self.u32(INT32);
                    self.put(v.to_le_bytes());
                }
                Err(_) => {
                    self.u32(INT64);
                    self.put(v.to_le_bytes());
                }
            },
            ValueRef::Uint(v) => match u32::try_from(v) {
                Ok(v) => {
                    self.u32(UINT32);
                    self.u32(v);
                }
                Err(_) => {
                    self.u32(UINT64);
                    self.u64(v);
                }
            },
            ValueRef::Float(v) => {
                self.u32(FLOAT32);
                self.put((v as f32).to_le_bytes());
            }
            ValueRef::Bool(v) => {
                self.u32(BOOL);
                self.0.push(v.into());
            }
            ValueRef::String(s) => {
                self.u32(STRING);
                self.str(s);
            }
            ValueRef::Bytes(b) => {
                self.array(UINT8, b.len());
                self.0.extend_from_slice(b);
            }
            ValueRef::Ints(v) => {
                let narrow = |v: i64| i32::try_from(v);
                if v.ints().all(|v| narrow(v).is_ok()) {
                    self.array(INT32, v.len());
                    for v in v.ints().flat_map(narrow) {
                        self.put(v.to_le_bytes());
                    }
                } else {
                    self.array(INT64, v.len());
                    for v in v.ints() {
                        self.put(v.to_le_bytes());
                    }
                }
            }
            ValueRef::Floats(v) => {
                self.array(FLOAT32, v.len());
                for v in v.floats() {
                    self.put((v as f32).to_le_bytes());
                }
            }
            ValueRef::Strings(v) => {
                self.array(STRING, v.len());
                for s in v.iter() {
                    self.str(s);
                }
            }
        }
    }

    fn metadata(&mut self, md: &MetadataView<'_>) {
        // What the importer added stays behind, and the alignment is ours.
        let kept = |k: &str| {
            !k.starts_with("import.") && !k.starts_with(GRAPH) && k != "general.alignment"
        };
        self.u64(md.iter().filter(|(k, _)| kept(k)).count() as u64);
        for (k, v) in md.iter().filter(|(k, _)| kept(k)) {
            self.str(k);
            self.value(v);
        }
    }
}

/// Writes the tensors and metadata of `file` as GGUF version 3, and returns
/// the number of bytes.
///
/// Integers that fit 32 bits are written as such, and floats as f32: that is
/// how llama.cpp reads its keys. The keys the importer added (`import.*`)
/// and `general.alignment` are left out, as is the graph, which GGUF has no
/// place for, and the keys and constants that serve only the graph
/// (`mim.*`): llama.cpp refuses a file with a tensor it does not know. A tensor of a dtype that ggml has no type for, such as u8 or
/// bool, is a `no-form` error.
pub fn gguf(file: &File<'_>, mut w: impl Write) -> Result<u64> {
    let mut h = Header(b"GGUF".to_vec());
    h.u32(3);
    let tensors = || file.tensors().filter(|t| !t.name.starts_with(GRAPH));
    h.u64(tensors().count() as u64);
    h.metadata(&file.metadata()?);
    let mut offset = 0;
    for t in tensors() {
        let Some(ggml) = ggml_type(t.dtype) else {
            bail!(
                NoForm,
                "gguf: tensor {:?} is {}, which GGUF has no type for",
                t.name,
                t.dtype.name()
            );
        };
        if t.name.len() > MAX_NAME {
            bail!(
                NoForm,
                "gguf: the tensor name {:?} is longer than {MAX_NAME} bytes",
                t.name
            );
        }
        h.str(t.name);
        // The innermost dimension comes first.
        let dims = t.shape.dims();
        h.u32(dims.len() as u32);
        for &d in dims.iter().rev() {
            h.u64(d);
        }
        h.u32(ggml);
        h.u64(offset);
        // No more than the file's size and its padding.
        offset += t.length + padding(t.length) as u64;
    }
    let pad = |n: u64| ZEROS.get(..padding(n)).unwrap_or(&[]);
    let start = h.0.len() as u64;
    w.write_all(&h.0)?;
    w.write_all(pad(start))?;
    for t in tensors() {
        w.write_all(file.tensor_data(&t))?;
        w.write_all(pad(t.length))?;
    }
    Ok(start + padding(start) as u64 + offset)
}
