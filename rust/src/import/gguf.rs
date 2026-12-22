use super::{Format, Source, SourceTensor};
use crate::bytes::arr;
use crate::error::{bail, Result};
use crate::metadata::{Metadata, Value};
use crate::{byte_size, DType};
use std::borrow::Cow;
use std::collections::HashSet;

/// The dtype of a ggml type. The block types have the same bytes in both
/// formats (spec/dtypes.md section 3).
fn dtype(ggml: u32) -> Option<DType> {
    Some(match ggml {
        0 => DType::F32,
        1 => DType::F16,
        2 => DType::Q4_0,
        // Q5_0 converts to Q8_0 without loss, see `q5_0_to_q8_0`.
        8 | Q5_0 => DType::Q8_0,
        12 => DType::Q4_K,
        14 => DType::Q6_K,
        24 => DType::I8,
        25 => DType::I16,
        26 => DType::I32,
        27 => DType::I64,
        28 => DType::F64,
        30 => DType::BF16,
        39 => DType::MXFP4,
        _ => return None,
    })
}

/// ggml's Q5_0, which mim does not define. llama.cpp's K-quant mixes fall
/// back to it for layers whose width is no multiple of 256.
const Q5_0: u32 = 6;

/// The names of ggml types mim has no dtype for.
const UNSUPPORTED: [(u32, &str); 18] = [
    (3, "Q4_1"),
    (7, "Q5_1"),
    (9, "Q8_1"),
    (10, "Q2_K"),
    (11, "Q3_K"),
    (13, "Q5_K"),
    (15, "Q8_K"),
    (16, "IQ2_XXS"),
    (17, "IQ2_XS"),
    (18, "IQ3_XXS"),
    (19, "IQ1_S"),
    (20, "IQ4_NL"),
    (21, "IQ3_S"),
    (22, "IQ2_S"),
    (23, "IQ4_XS"),
    (29, "IQ1_M"),
    (34, "TQ1_0"),
    (35, "TQ2_0"),
];

// GGUF value types.
const U8: u32 = 0;
const I8: u32 = 1;
const U16: u32 = 2;
const I16: u32 = 3;
const U32: u32 = 4;
const I32: u32 = 5;
const F32: u32 = 6;
const BOOL: u32 = 7;
const STRING: u32 = 8;
const ARRAY: u32 = 9;
const U64: u32 = 10;
const I64: u32 = 11;
const F64: u32 = 12;

/// The most tensors or metadata keys.
const MAX_COUNT: u64 = 1 << 24;
const MAX_STRING: u64 = 1 << 26;
/// Nested arrays are skipped, one call for each level.
const MAX_DEPTH: usize = 8;
/// The most memory for decoded metadata, which can take several times its
/// encoded size.
const MAX_METADATA: u64 = 64 << 20;

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
    /// Bytes of metadata decoded so far.
    memory: u64,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: u64) -> Result<&'a [u8]> {
        let rest = self.b.get(self.at..).unwrap_or(&[]);
        match usize::try_from(n).ok().and_then(|n| rest.get(..n)) {
            Some(p) => {
                self.at += p.len();
                Ok(p)
            }
            None => bail!(
                BadSource,
                "gguf: truncated at offset {}, where {n} bytes are needed",
                self.at
            ),
        }
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut a = [0; N];
        a.copy_from_slice(self.take(N as u64)?);
        Ok(a)
    }

    fn u32(&mut self) -> Result<u32> {
        self.array().map(u32::from_le_bytes)
    }

    fn u64(&mut self) -> Result<u64> {
        self.array().map(u64::from_le_bytes)
    }

    fn str(&mut self) -> Result<&'a str> {
        let n = self.u64()?;
        if n > MAX_STRING {
            bail!(BadSource, "gguf: a string of {n} bytes");
        }
        let at = self.at;
        match std::str::from_utf8(self.take(n)?) {
            Ok(s) => Ok(s),
            Err(_) => bail!(BadSource, "gguf: the string at offset {at} is not UTF-8"),
        }
    }

    fn charge(&mut self, n: u64) -> Result<()> {
        self.memory = self.memory.saturating_add(n);
        if self.memory > MAX_METADATA {
            bail!(
                BadSource,
                "gguf: metadata needs more than {MAX_METADATA} bytes of memory"
            );
        }
        Ok(())
    }

    /// Reads a value that is no array.
    fn scalar(&mut self, t: u32) -> Result<Value> {
        Ok(match t {
            U8 => Value::Uint(u8::from_le_bytes(self.array()?).into()),
            I8 => Value::Int(i8::from_le_bytes(self.array()?).into()),
            U16 => Value::Uint(u16::from_le_bytes(self.array()?).into()),
            I16 => Value::Int(i16::from_le_bytes(self.array()?).into()),
            U32 => Value::Uint(self.u32()?.into()),
            I32 => Value::Int(i32::from_le_bytes(self.array()?).into()),
            U64 => Value::Uint(self.u64()?),
            I64 => Value::Int(i64::from_le_bytes(self.array()?)),
            F32 => Value::Float(f32::from_le_bytes(self.array()?).into()),
            F64 => Value::Float(f64::from_le_bytes(self.array()?)),
            BOOL => match self.array()? {
                [b @ 0..=1] => Value::Bool(b == 1),
                [b] => bail!(BadSource, "gguf: a bool of value {b}"),
            },
            STRING => {
                let s = self.str()?;
                self.charge(s.len() as u64)?;
                Value::String(s.into())
            }
            _ => bail!(BadSource, "gguf: unknown value type {t}"),
        })
    }

    /// Reads a value. It is `None` when mim's metadata cannot hold it: an
    /// array of arrays, or of integers beyond the range of i64.
    fn value(&mut self, t: u32, depth: usize) -> Result<Option<Value>> {
        if t != ARRAY {
            return self.scalar(t).map(Some);
        }
        if depth >= MAX_DEPTH {
            bail!(
                BadSource,
                "gguf: arrays nested more than {MAX_DEPTH} deep at offset {}",
                self.at
            );
        }
        let element = self.u32()?;
        let n = self.u64()?;
        let size = match element {
            U8 | I8 | BOOL => 1,
            U16 | I16 => 2,
            U32 | I32 | F32 => 4,
            // A string or an array has at least its length.
            U64 | I64 | F64 | STRING | ARRAY => 8,
            _ => bail!(BadSource, "gguf: unknown array element type {element}"),
        };
        // So a count that the rest of the file has no room for is false,
        // and must not size anything.
        if n > (self.b.len() - self.at) as u64 / size {
            bail!(
                BadSource,
                "gguf: the array of {n} elements at offset {} exceeds the file",
                self.at
            );
        }
        match element {
            ARRAY => {
                for _ in 0..n {
                    self.value(ARRAY, depth + 1)?;
                }
                Ok(None)
            }
            STRING => {
                self.charge(16 * n)?;
                let mut all = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    let s = self.str()?;
                    self.charge(s.len() as u64)?;
                    all.push(s.to_owned());
                }
                Ok(Some(Value::Strings(all)))
            }
            U8 => {
                self.charge(n)?;
                Ok(Some(Value::Bytes(self.take(n)?.to_vec())))
            }
            F32 => {
                self.charge(8 * n)?;
                let b = self.take(4 * n)?.chunks_exact(4);
                let all = b.map(|b| f32::from_le_bytes(arr(b, 0)).into());
                Ok(Some(Value::Floats(all.collect())))
            }
            I32 => {
                self.charge(8 * n)?;
                let b = self.take(4 * n)?.chunks_exact(4);
                let all = b.map(|b| i32::from_le_bytes(arr(b, 0)).into());
                Ok(Some(Value::Ints(all.collect())))
            }
            F64 => {
                self.charge(8 * n)?;
                let mut all = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    if let Value::Float(v) = self.scalar(element)? {
                        all.push(v);
                    }
                }
                Ok(Some(Value::Floats(all)))
            }
            _ => {
                self.charge(8 * n)?;
                let mut all = Vec::with_capacity(n as usize);
                let mut fit = true;
                for _ in 0..n {
                    all.push(match self.scalar(element)? {
                        Value::Int(v) => v,
                        Value::Uint(v) => {
                            fit &= i64::try_from(v).is_ok();
                            v as i64
                        }
                        Value::Bool(v) => v.into(),
                        _ => 0,
                    });
                }
                Ok(fit.then_some(Value::Ints(all)))
            }
        }
    }
}

/// Parses a GGUF file of version 2 or 3. GGUF lists the innermost dimension
/// first and mim the outermost, so shapes come out reversed.
pub fn parse_gguf(b: &[u8]) -> Result<Source<'_>> {
    let mut r = Reader {
        b,
        at: 0,
        memory: 0,
    };
    if r.take(4)? != b"GGUF" {
        bail!(BadSource, "gguf: bad magic");
    }
    let version = r.u32()?;
    match version {
        2 | 3 => (),
        v if v & 0xFFFF == 0 => bail!(BadSource, "gguf: big-endian files are not supported"),
        v => bail!(BadSource, "gguf: version {v} is not supported"),
    }
    let (tensors, keys) = (r.u64()?, r.u64()?);
    // A key takes at least 13 bytes and a tensor 24.
    let rest = (b.len() - r.at) as u64;
    if tensors > MAX_COUNT || keys > MAX_COUNT || keys > rest / 13 || tensors > rest / 24 {
        bail!(
            BadSource,
            "gguf: {tensors} tensors and {keys} keys do not fit in the file"
        );
    }
    let mut md = Metadata::new();
    let mut skipped = Vec::new();
    let mut alignment = 32u64;
    for _ in 0..keys {
        let key = r.str()?;
        let t = r.u32()?;
        let v = r.value(t, 0)?;
        if key.is_empty() || key.len() > crate::metadata::MAX_KEY_LEN {
            bail!(BadSource, "gguf: invalid metadata key {key:?}");
        }
        if md.0.contains_key(key) {
            bail!(BadSource, "gguf: duplicate metadata key {key:?}");
        }
        if key == "general.alignment" {
            match v {
                Some(Value::Uint(a)) if a.is_power_of_two() && a <= 1 << 20 => alignment = a,
                _ => bail!(BadSource, "gguf: invalid general.alignment"),
            }
        }
        match v {
            Some(v) => drop(md.insert(key, v)),
            None => skipped.push(key.to_owned()),
        }
    }
    if !skipped.is_empty() {
        md.insert("import.skipped_keys", Value::Strings(skipped));
    }
    md.insert("import.gguf_version", Value::Int(version.into()));

    struct Info<'a> {
        name: &'a str,
        dtype: DType,
        shape: Vec<u64>,
        offset: u64,
        size: u64,
        q5_0: bool,
    }
    let mut infos = Vec::with_capacity(tensors as usize);
    let mut names = HashSet::with_capacity(tensors as usize);
    for _ in 0..tensors {
        let name = r.str()?;
        let rank = r.u32()?;
        if rank > crate::MAX_RANK as u32 {
            bail!(BadSource, "gguf: tensor {name:?} has {rank} dimensions");
        }
        let mut shape = Vec::with_capacity(rank as usize);
        for _ in 0..rank {
            shape.push(r.u64()?);
        }
        shape.reverse();
        let ggml = r.u32()?;
        let offset = r.u64()?;
        if !names.insert(name) {
            bail!(BadSource, "gguf: duplicate tensor {name:?}");
        }
        let Some(dtype) = dtype(ggml) else {
            match UNSUPPORTED.iter().find(|(t, _)| *t == ggml) {
                Some((_, t)) => bail!(
                    BadSource,
                    "gguf: tensor {name:?} has type {t}, which mim does not define"
                ),
                None => bail!(
                    BadSource,
                    "gguf: tensor {name:?} has the unknown type {ggml}"
                ),
            }
        };
        let q5_0 = ggml == Q5_0;
        let mut size = byte_size(dtype, &shape)
            .map_err(|e| e.context(format_args!("gguf: tensor {name:?}")))?;
        if q5_0 {
            size = size / Q8_0_BLOCK as u64 * Q5_0_BLOCK as u64;
        }
        if offset % alignment != 0 {
            bail!(
                BadSource,
                "gguf: tensor {name:?} at offset {offset} is not aligned to {alignment}"
            );
        }
        infos.push(Info {
            name,
            dtype,
            shape,
            offset,
            size,
            q5_0,
        });
    }
    let start = (r.at as u64).next_multiple_of(alignment);
    let data = usize::try_from(start).ok().and_then(|s| b.get(s..));
    let Some(data) = data else {
        bail!(
            BadSource,
            "gguf: the tensor data starts past the end of the file"
        );
    };
    let mut all = Vec::with_capacity(infos.len());
    for i in infos {
        let Some(raw) = crate::bytes::sub(data, i.offset, i.size) else {
            bail!(
                BadSource,
                "gguf: the {} bytes at {} of tensor {:?} are outside the file",
                i.size,
                i.offset,
                i.name
            );
        };
        let t = SourceTensor {
            name: i.name.into(),
            dtype: i.dtype,
            shape: i.shape,
            data: match i.q5_0 {
                true => Cow::Owned(q5_0_to_q8_0(raw)),
                false => Cow::Borrowed(raw),
            },
        };
        t.check()?;
        all.push(t);
    }
    Ok(Source {
        format: Format::Gguf,
        tensors: all,
        metadata: md,
        graph: None,
    })
}

/// Bytes of a block of 32 values: an f16 scale, then 32 high bits and 16
/// bytes of low nibbles, or 32 bytes.
const Q5_0_BLOCK: usize = 22;
const Q8_0_BLOCK: usize = 34;

/// Rewrites Q5_0 blocks as Q8_0 blocks of the same values: value j is
/// d·(x_j − 16), with x_j of five bits, in both.
fn q5_0_to_q8_0(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len() / Q5_0_BLOCK * Q8_0_BLOCK);
    for block in b.chunks_exact(Q5_0_BLOCK) {
        let (scale, rest) = block.split_at(2);
        let (high, low) = rest.split_at(4);
        let high = high.try_into().map_or(0, u32::from_le_bytes);
        out.extend_from_slice(scale);
        let value = |nibble: u8, j: usize| {
            let x = nibble | ((high >> j & 1) as u8) << 4;
            x.wrapping_sub(16)
        };
        out.extend(low.iter().zip(0..).map(|(b, j)| value(b & 0x0F, j)));
        out.extend(low.iter().zip(16..).map(|(b, j)| value(b >> 4, j)));
    }
    out
}
