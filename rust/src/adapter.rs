//! Adapter files (spec/adapters.md): a file that holds no model of its own
//! but a low-rank change (LoRA) to some weights of another one.

use crate::error::{bail, Result};
use crate::{DType, File, Metadata, MetadataView, SectionKind, TensorInfo, Value, ValueRef};

/// Metadata key that is `adapter` in an adapter file.
pub const KEY_GENERAL_TYPE: &str = "general.type";
/// Metadata key of the adapter's kind; `lora` is the only one defined.
pub const KEY_ADAPTER_TYPE: &str = "adapter.type";
/// Metadata key of the scale every pair shares.
pub const KEY_LORA_ALPHA: &str = "adapter.lora.alpha";
/// Metadata key of the base model file's SHA-256.
pub const KEY_ADAPTER_BASE: &str = "adapter.base.sha256";
/// Suffix of a pair's A tensor.
pub const LORA_SUFFIX_A: &str = ".lora_a";
/// Suffix of a pair's B tensor.
pub const LORA_SUFFIX_B: &str = ".lora_b";

/// Whether the metadata says the file is an adapter, which holds no model
/// of its own.
pub fn is_adapter(md: &MetadataView<'_>) -> bool {
    md.get_str(KEY_GENERAL_TYPE) == Some("adapter")
}

/// The metadata of an adapter file of scale `alpha`, trained on the base
/// model whose file has the lowercase hex SHA-256 `base`, if known. Add
/// whatever else the file should say, such as `general.name`.
pub fn lora_metadata(alpha: f64, base: Option<&str>) -> Metadata {
    let mut md = Metadata::new();
    md.insert(KEY_GENERAL_TYPE, Value::String("adapter".into()));
    md.insert(KEY_ADAPTER_TYPE, Value::String("lora".into()));
    md.insert(KEY_LORA_ALPHA, Value::Float(alpha));
    if let Some(base) = base {
        md.insert(KEY_ADAPTER_BASE, Value::String(base.into()));
    }
    md
}

/// The pair of one target weight W, `[out, in]`: A, `[rank, in]`, and B,
/// `[out, rank]`, change it to W + alpha/rank · B·A.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LoraLayer<'a> {
    /// The base model's weight, such as `blk.0.attn_q.weight`.
    pub target: &'a str,
    /// The A tensor.
    pub a: TensorInfo<'a>,
    /// The B tensor.
    pub b: TensorInfo<'a>,
    /// The pair's rank; never 0.
    pub rank: usize,
    /// The target's input size.
    pub input: usize,
    /// The target's output size.
    pub output: usize,
}

/// A validated LoRA adapter, read in place.
#[derive(Clone, Copy, Debug)]
pub struct Lora<'a> {
    file: File<'a>,
    alpha: f64,
    base: Option<&'a str>,
}

impl<'a> Lora<'a> {
    /// The scale of every pair: positive and finite.
    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    /// The lowercase hex SHA-256 of the base model's file, if the adapter
    /// names it.
    pub fn base(&self) -> Option<&'a str> {
        self.base
    }

    /// What a layer's B·A is multiplied by: alpha/rank.
    pub fn scale(&self, layer: &LoraLayer<'_>) -> f64 {
        self.alpha / layer.rank as f64
    }

    /// Number of adapted weights; at least 1.
    pub fn num_layers(&self) -> usize {
        self.file.num_tensors() / 2
    }

    /// The adapted weights, in the order of their A tensors' names.
    pub fn layers(&self) -> impl Iterator<Item = LoraLayer<'a>> + '_ {
        // Every pair was checked when the adapter was read.
        self.file
            .tensors()
            .enumerate()
            .filter_map(|(i, t)| layer(&self.file, i, t).ok().flatten())
    }

    /// Checks that `base` is a model the adapter applies to: that each
    /// target is a matrix of the pair's shape, and that `base` is the file
    /// the adapter names, if it names one. `sha256` is the lowercase hex
    /// SHA-256 of `base`, or `None` to skip that check.
    pub fn check_base(&self, base: &File<'_>, sha256: Option<&str>) -> Result<()> {
        if let (Some(want), Some(got)) = (self.base, sha256) {
            if want != got {
                bail!(BadAdapter, "trained on the file {want}, not {got}");
            }
        }
        for l in self.layers() {
            let Some(w) = base.tensor(l.target) else {
                bail!(BadAdapter, "the base model has no {}", l.target);
            };
            if w.shape.dims() != [l.output as u64, l.input as u64] {
                bail!(
                    BadAdapter,
                    "{} is {:?} in the base model; the pair makes it [{}, {}]",
                    l.target,
                    w.shape.dims(),
                    l.output,
                    l.input
                );
            }
        }
        Ok(())
    }
}

/// The dimensions of a pair's tensor: a float matrix of usable size.
fn matrix(t: &TensorInfo<'_>) -> Result<(usize, usize)> {
    if !matches!(t.dtype, DType::F32 | DType::F16 | DType::BF16) {
        bail!(
            BadAdapter,
            "{} is {}, want f32, f16 or bf16",
            t.name,
            t.dtype.name()
        );
    }
    const MAX: u64 = i32::MAX as u64;
    match t.shape.dims() {
        &[r @ 1..=MAX, c @ 1..=MAX] => Ok((r as usize, c as usize)),
        dims => bail!(BadAdapter, "{} of shape {dims:?}, want a matrix", t.name),
    }
}

/// Reads tensor `i` of an adapter: the pair of an A tensor, or `None` for a
/// B tensor that has its A.
fn layer<'a>(f: &File<'a>, i: usize, t: TensorInfo<'a>) -> Result<Option<LoraLayer<'a>>> {
    let suffix = |s| t.name.strip_suffix(s).filter(|x: &&str| !x.is_empty());
    // Looks up the other half of the pair without building its name: the
    // two names differ only in the last byte.
    let other = |last: u8, hint: usize| {
        let (_, stem) = t.name.as_bytes().split_last()?;
        f.tensor_at(f.tensor_index_near(stem, &[last], hint)?)
    };
    if suffix(LORA_SUFFIX_B).is_some() {
        if other(b'a', i.wrapping_sub(1)).is_none() {
            bail!(BadAdapter, "{} has no {LORA_SUFFIX_A}", t.name);
        }
        return Ok(None);
    }
    let Some(target) = suffix(LORA_SUFFIX_A) else {
        bail!(BadAdapter, "tensor {:?} is not one of a pair", t.name);
    };
    let Some(b) = other(b'b', i + 1) else {
        bail!(BadAdapter, "{} has no {LORA_SUFFIX_B}", t.name);
    };
    let (rank, input) = matrix(&t)?;
    let (output, rank_b) = matrix(&b)?;
    if rank != rank_b {
        bail!(
            BadAdapter,
            "{} is {:?} and {} {:?}: the ranks differ",
            t.name,
            t.shape.dims(),
            b.name,
            b.shape.dims()
        );
    }
    Ok(Some(LoraLayer {
        target,
        a: t,
        b,
        rank,
        input,
        output,
    }))
}

fn is_hex_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|c| matches!(c, b'0'..=b'9' | b'a'..=b'f'))
}

impl<'a> File<'a> {
    /// Reads the file as a LoRA adapter and checks it against the rules of
    /// spec/adapters.md, with `bad-adapter`. It does not check it against a
    /// base model; see [`Lora::check_base`].
    pub fn lora(&self) -> Result<Lora<'a>> {
        let md = self.metadata()?;
        for (key, want) in [(KEY_GENERAL_TYPE, "adapter"), (KEY_ADAPTER_TYPE, "lora")] {
            if md.get_str(key) != Some(want) {
                bail!(BadAdapter, "{key} is {:?}, want {want:?}", md.get(key));
            }
        }
        let alpha = match md.get(KEY_LORA_ALPHA) {
            Some(ValueRef::Float(v)) => v,
            Some(ValueRef::Int(v)) => v as f64,
            Some(ValueRef::Uint(v)) => v as f64,
            v => bail!(BadAdapter, "{KEY_LORA_ALPHA} is {v:?}, want a number"),
        };
        if !(alpha > 0.0 && alpha.is_finite()) {
            bail!(
                BadAdapter,
                "{KEY_LORA_ALPHA} is {alpha}, want a positive number"
            );
        }
        let base = match md.get(KEY_ADAPTER_BASE) {
            None => None,
            Some(ValueRef::String(s)) if is_hex_sha256(s) => Some(s),
            v => bail!(
                BadAdapter,
                "{KEY_ADAPTER_BASE} is {v:?}, want 64 lowercase hex digits"
            ),
        };
        if self.section(SectionKind::GRAPH).is_some() {
            bail!(BadAdapter, "an adapter has no graph");
        }
        for (i, t) in self.tensors().enumerate() {
            layer(self, i, t)?;
        }
        if self.num_tensors() == 0 {
            bail!(BadAdapter, "no pairs");
        }
        Ok(Lora {
            file: *self,
            alpha,
            base,
        })
    }
}
