use super::{Format, Source, SourceTensor};
use crate::error::{bail, Result};
use crate::json::Json;
use crate::metadata::{Metadata, Value};
use crate::DType;
use std::borrow::Cow;

/// The limit of the reference implementation.
const MAX_HEADER: u64 = 100 << 20;

fn dtype(name: &str) -> Option<DType> {
    Some(match name {
        "F64" => DType::F64,
        "F32" => DType::F32,
        "F16" => DType::F16,
        "BF16" => DType::BF16,
        "I64" => DType::I64,
        "I32" => DType::I32,
        "I16" => DType::I16,
        "I8" => DType::I8,
        "U64" => DType::U64,
        "U32" => DType::U32,
        "U16" => DType::U16,
        "U8" => DType::U8,
        "BOOL" => DType::BOOL,
        "F8_E4M3" => DType::F8_E4M3,
        "F8_E5M2" => DType::F8_E5M2,
        _ => return None,
    })
}

/// Parses a safetensors file. The strings of its `__metadata__` get the
/// prefix `safetensors.`.
pub fn parse_safetensors(b: &[u8]) -> Result<Source<'_>> {
    let Some((n, rest)) = b.split_first_chunk() else {
        bail!(BadSource, "safetensors: truncated header");
    };
    let n = u64::from_le_bytes(*n);
    let split = usize::try_from(n)
        .ok()
        .filter(|_| n <= MAX_HEADER)
        .and_then(|n| rest.split_at_checked(n));
    let Some((head, data)) = split else {
        bail!(BadSource, "safetensors: a header of {n} bytes");
    };
    let head = Json::parse(head).map_err(|e| e.context(format_args!("safetensors: header")))?;
    let Json::Object(entries) = head else {
        bail!(BadSource, "safetensors: the header is not an object");
    };
    let mut metadata = Metadata::new();
    let mut tensors = Vec::with_capacity(entries.len());
    let mut spans = Vec::with_capacity(entries.len());
    for (name, e) in &entries {
        if name == "__metadata__" {
            let Json::Object(strings) = e else {
                bail!(BadSource, "safetensors: __metadata__ is not an object");
            };
            for (k, v) in strings {
                match v {
                    Json::String(v) if !k.is_empty() => metadata.insert(
                        format!("safetensors.{k}"),
                        Value::String(v.clone().into_owned()),
                    ),
                    _ => bail!(
                        BadSource,
                        "safetensors: __metadata__ {k:?} is not a string with a name"
                    ),
                };
            }
            continue;
        }
        let numbers = |key| -> Option<Vec<u64>> {
            let all = e.get(key)?.as_array()?;
            all.iter().map(Json::as_u64).collect()
        };
        let Some(dtype) = e.get("dtype").and_then(Json::as_str).and_then(dtype) else {
            bail!(
                BadSource,
                "safetensors: tensor {name:?} has no dtype that is supported"
            );
        };
        let Some(shape) = numbers("shape") else {
            bail!(BadSource, "safetensors: tensor {name:?} has no shape");
        };
        let range = match numbers("data_offsets").as_deref() {
            Some([from, to]) if from <= to => {
                crate::bytes::sub(data, *from, to - from).map(|raw| (*from, *to, raw))
            }
            _ => None,
        };
        let Some((from, to, raw)) = range else {
            bail!(
                BadSource,
                "safetensors: tensor {name:?} has invalid data_offsets"
            );
        };
        let t = SourceTensor {
            name: name.clone().into_owned(),
            dtype,
            shape,
            data: Cow::Borrowed(raw),
        };
        t.check()?;
        tensors.push(t);
        spans.push((from, to));
    }
    // Holes cost space; an overlap is a mistake or a trick.
    spans.sort_unstable();
    for pair in spans.windows(2) {
        if let [(_, end), (next, _)] = pair {
            if next < end {
                bail!(BadSource, "safetensors: two tensors overlap at {next}");
            }
        }
    }
    Ok(Source {
        format: Format::Safetensors,
        tensors,
        metadata,
        graph: None,
    })
}
