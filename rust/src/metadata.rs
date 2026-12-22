//! The metadata section (spec/metadata.md): typed key-value pairs.
//!
//! [`MetadataView`] validates a section once and then answers lookups by
//! binary search, borrowing from the section and allocating nothing.
//! [`Metadata`] is the owned form, used to build a section.

use std::collections::BTreeMap;

use crate::bytes::{put_u32, put_u64, sub, to_usize, u32_at, u64_at};
use crate::error::{bail, Result};

const MAGIC: [u8; 4] = *b"MIMM";
const LEGACY_MAGIC: [u8; 4] = *b"MMFM";
const HEADER: u64 = 16;
const ENTRY: u64 = 32;
/// Longest key, in bytes.
pub const MAX_KEY_LEN: usize = 1024;
/// Most entries in one section.
pub const MAX_COUNT: u32 = 1 << 24;

/// Well-known keys.
pub mod keys {
    /// Human-readable model name.
    pub const NAME: &str = "general.name";
    /// Architecture family, informational.
    pub const ARCHITECTURE: &str = "general.architecture";
    /// SPDX licence identifier.
    pub const LICENSE: &str = "general.license";
    /// How the weights were quantized.
    pub const QUANT_RECIPE: &str = "general.quantization_recipe";
    /// Position in a split set.
    pub const SPLIT_INDEX: &str = "split.index";
    /// Size of a split set.
    pub const SPLIT_COUNT: &str = "split.count";
    /// Tokenizer family.
    pub const TOKENIZER_MODEL: &str = "tokenizer.model";
    /// Vocabulary.
    pub const TOKENIZER_TOKENS: &str = "tokenizer.tokens";
    /// BPE merges.
    pub const TOKENIZER_MERGES: &str = "tokenizer.merges";
    /// Unigram scores.
    pub const TOKENIZER_SCORES: &str = "tokenizer.scores";
    /// Chat template; data, never executed.
    pub const CHAT_TEMPLATE: &str = "tokenizer.chat_template";
}

/// The encoded type of a value.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum MetaType {
    /// i64
    Int = 1,
    /// u64
    Uint = 2,
    /// f64
    Float = 3,
    /// bool
    Bool = 4,
    /// UTF-8 string
    String = 5,
    /// bytes
    Bytes = 6,
    /// i64 array
    Ints = 7,
    /// f64 array
    Floats = 8,
    /// string array
    Strings = 9,
}

impl MetaType {
    fn from_u8(t: u8) -> Option<MetaType> {
        Some(match t {
            1 => MetaType::Int,
            2 => MetaType::Uint,
            3 => MetaType::Float,
            4 => MetaType::Bool,
            5 => MetaType::String,
            6 => MetaType::Bytes,
            7 => MetaType::Ints,
            8 => MetaType::Floats,
            9 => MetaType::Strings,
            _ => return None,
        })
    }

    /// The spec name, such as `"strings"`.
    pub fn name(self) -> &'static str {
        match self {
            MetaType::Int => "int",
            MetaType::Uint => "uint",
            MetaType::Float => "float",
            MetaType::Bool => "bool",
            MetaType::String => "string",
            MetaType::Bytes => "bytes",
            MetaType::Ints => "ints",
            MetaType::Floats => "floats",
            MetaType::Strings => "strings",
        }
    }
}

/// An array of little-endian 8-byte elements borrowed from a section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Words<'a>(&'a [u8]);

impl<'a> Words<'a> {
    /// Number of elements.
    pub fn len(&self) -> usize {
        self.0.len() / 8
    }

    /// Whether the array is empty.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    fn word(&self, i: usize) -> Option<u64> {
        let s = self
            .0
            .get(i.checked_mul(8)?..i.checked_mul(8)?.checked_add(8)?)?;
        Some(u64_at(s, 0))
    }

    /// Element `i` as an i64.
    pub fn int(&self, i: usize) -> Option<i64> {
        self.word(i).map(|w| w as i64)
    }

    /// Element `i` as an f64.
    pub fn float(&self, i: usize) -> Option<f64> {
        self.word(i).map(f64::from_bits)
    }

    /// The elements as i64.
    pub fn ints(&self) -> impl Iterator<Item = i64> + 'a {
        self.0.chunks_exact(8).map(|c| u64_at(c, 0) as i64)
    }

    /// The elements as f64.
    pub fn floats(&self) -> impl Iterator<Item = f64> + 'a {
        self.0.chunks_exact(8).map(|c| f64::from_bits(u64_at(c, 0)))
    }
}

/// An array of strings borrowed from a section, already validated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Strs<'a> {
    table: &'a [u8],
    pool: &'a [u8],
}

impl<'a> Strs<'a> {
    /// Number of strings.
    pub fn len(&self) -> usize {
        self.table.len() / 8
    }

    /// Whether the array is empty.
    pub fn is_empty(&self) -> bool {
        self.table.is_empty()
    }

    /// String `i`.
    pub fn get(&self, i: usize) -> Option<&'a str> {
        let e = self
            .table
            .get(i.checked_mul(8)?..i.checked_mul(8)?.checked_add(8)?)?;
        let s = sub(self.pool, u64::from(u32_at(e, 0)), u64::from(u32_at(e, 4)))?;
        std::str::from_utf8(s).ok()
    }

    /// The strings in order.
    pub fn iter(&self) -> impl Iterator<Item = &'a str> + 'a {
        let this = *self;
        (0..this.len()).filter_map(move |i| this.get(i))
    }
}

/// A value borrowed from a section.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ValueRef<'a> {
    /// Signed integer.
    Int(i64),
    /// Unsigned integer.
    Uint(u64),
    /// Float.
    Float(f64),
    /// Boolean.
    Bool(bool),
    /// String.
    String(&'a str),
    /// Bytes.
    Bytes(&'a [u8]),
    /// Array of i64.
    Ints(Words<'a>),
    /// Array of f64.
    Floats(Words<'a>),
    /// Array of strings.
    Strings(Strs<'a>),
}

impl ValueRef<'_> {
    /// The value's type.
    pub fn meta_type(&self) -> MetaType {
        match self {
            ValueRef::Int(_) => MetaType::Int,
            ValueRef::Uint(_) => MetaType::Uint,
            ValueRef::Float(_) => MetaType::Float,
            ValueRef::Bool(_) => MetaType::Bool,
            ValueRef::String(_) => MetaType::String,
            ValueRef::Bytes(_) => MetaType::Bytes,
            ValueRef::Ints(_) => MetaType::Ints,
            ValueRef::Floats(_) => MetaType::Floats,
            ValueRef::Strings(_) => MetaType::Strings,
        }
    }

    /// An owned copy.
    pub fn to_owned(&self) -> Value {
        match *self {
            ValueRef::Int(v) => Value::Int(v),
            ValueRef::Uint(v) => Value::Uint(v),
            ValueRef::Float(v) => Value::Float(v),
            ValueRef::Bool(v) => Value::Bool(v),
            ValueRef::String(v) => Value::String(v.to_owned()),
            ValueRef::Bytes(v) => Value::Bytes(v.to_vec()),
            ValueRef::Ints(v) => Value::Ints(v.ints().collect()),
            ValueRef::Floats(v) => Value::Floats(v.floats().collect()),
            ValueRef::Strings(v) => Value::Strings(v.iter().map(str::to_owned).collect()),
        }
    }
}

/// A validated metadata section. Lookups borrow from it and allocate nothing.
#[derive(Clone, Copy, Debug)]
pub struct MetadataView<'a> {
    entries: &'a [u8],
    pool: &'a [u8],
    count: usize,
}

impl<'a> MetadataView<'a> {
    /// An empty view, for a file without a metadata section.
    pub const EMPTY: MetadataView<'static> = MetadataView {
        entries: &[],
        pool: &[],
        count: 0,
    };

    /// Parses and validates a whole section, without allocating.
    pub fn parse(b: &'a [u8]) -> Result<MetadataView<'a>> {
        let magic = crate::bytes::arr::<4>(b, 0);
        if (b.len() as u64) < HEADER || (magic != MAGIC && magic != LEGACY_MAGIC) {
            bail!(BadMetadata, "missing header");
        }
        let n = u32_at(b, 4);
        let pool_len = u64_at(b, 8);
        let entries_len = u64::from(n) * ENTRY;
        if n > MAX_COUNT
            || HEADER
                .checked_add(entries_len)
                .and_then(|v| v.checked_add(pool_len))
                != Some(b.len() as u64)
        {
            bail!(
                BadMetadata,
                "section length does not match {n} entries and {pool_len} pool bytes"
            );
        }
        let v = MetadataView {
            entries: sub(b, HEADER, entries_len).unwrap_or(&[]),
            pool: sub(b, HEADER + entries_len, pool_len).unwrap_or(&[]),
            count: to_usize(u64::from(n))?,
        };
        let mut prev: &str = "";
        for i in 0..v.count {
            let key = v.key_at(i)?;
            if key.is_empty() || key.len() > MAX_KEY_LEN || (i > 0 && key <= prev) {
                bail!(BadMetadata, "key {key:?} out of order or invalid");
            }
            prev = key;
            v.value_at(i)?;
        }
        Ok(v)
    }

    fn entry(&self, i: usize) -> &'a [u8] {
        let off = i.saturating_mul(ENTRY as usize);
        self.entries
            .get(off..off.saturating_add(ENTRY as usize))
            .unwrap_or(&[])
    }

    fn str(&self, off: u64, n: u64) -> Result<&'a str> {
        let Some(s) = sub(self.pool, off, n) else {
            bail!(BadMetadata, "string outside pool");
        };
        match std::str::from_utf8(s) {
            Ok(s) => Ok(s),
            Err(_) => bail!(BadMetadata, "invalid UTF-8"),
        }
    }

    fn key_at(&self, i: usize) -> Result<&'a str> {
        let e = self.entry(i);
        self.str(u64::from(u32_at(e, 0)), u64::from(u32_at(e, 4)))
    }

    fn value_at(&self, i: usize) -> Result<ValueRef<'a>> {
        let e = self.entry(i);
        let key = || self.key_at(i).unwrap_or("");
        let t = e.get(8).copied().unwrap_or(0);
        if e.get(9..12).is_some_and(|r| r != [0, 0, 0]) || u64_at(e, 24) != 0 {
            bail!(ReservedNonZero, "metadata entry {i}");
        }
        let count = u64::from(u32_at(e, 12));
        let payload = u64_at(e, 16);
        let Some(t) = MetaType::from_u8(t) else {
            bail!(BadMetadata, "key {:?}: type {t}", key());
        };
        let scalar = matches!(
            t,
            MetaType::Int | MetaType::Uint | MetaType::Float | MetaType::Bool
        );
        if scalar && count != 0 {
            bail!(BadMetadata, "key {:?}: scalar with count", key());
        }
        Ok(match t {
            MetaType::Int => ValueRef::Int(payload as i64),
            MetaType::Uint => ValueRef::Uint(payload),
            MetaType::Float => ValueRef::Float(f64::from_bits(payload)),
            MetaType::Bool => match payload {
                0 => ValueRef::Bool(false),
                1 => ValueRef::Bool(true),
                v => bail!(BadMetadata, "key {:?}: bool value {v}", key()),
            },
            MetaType::String => ValueRef::String(self.str(payload, count)?),
            MetaType::Bytes => match sub(self.pool, payload, count) {
                Some(s) => ValueRef::Bytes(s),
                None => bail!(BadMetadata, "key {:?}: bytes outside pool", key()),
            },
            MetaType::Ints | MetaType::Floats => {
                let Some(s) =
                    sub(self.pool, payload, count * 8).filter(|_| payload.is_multiple_of(8))
                else {
                    bail!(
                        BadMetadata,
                        "key {:?}: array outside pool or misaligned",
                        key()
                    );
                };
                if t == MetaType::Ints {
                    ValueRef::Ints(Words(s))
                } else {
                    ValueRef::Floats(Words(s))
                }
            }
            MetaType::Strings => {
                let Some(table) = sub(self.pool, payload, count * 8) else {
                    bail!(BadMetadata, "key {:?}: string table outside pool", key());
                };
                for pair in table.chunks_exact(8) {
                    self.str(u64::from(u32_at(pair, 0)), u64::from(u32_at(pair, 4)))?;
                }
                ValueRef::Strings(Strs {
                    table,
                    pool: self.pool,
                })
            }
        })
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.count
    }

    /// Whether there are no entries.
    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    /// The value of `key`, found by binary search.
    pub fn get(&self, key: &str) -> Option<ValueRef<'a>> {
        let (mut lo, mut hi) = (0usize, self.count);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            match self.key_at(mid).ok()?.cmp(key) {
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
                std::cmp::Ordering::Equal => return self.value_at(mid).ok(),
            }
        }
        None
    }

    /// A string value, if `key` holds one.
    pub fn get_str(&self, key: &str) -> Option<&'a str> {
        match self.get(key)? {
            ValueRef::String(s) => Some(s),
            _ => None,
        }
    }

    /// The entries in key order.
    pub fn iter(&self) -> impl Iterator<Item = (&'a str, ValueRef<'a>)> + '_ {
        (0..self.count).filter_map(|i| Some((self.key_at(i).ok()?, self.value_at(i).ok()?)))
    }

    /// An owned copy of every entry.
    pub fn to_owned(&self) -> Metadata {
        Metadata(
            self.iter()
                .map(|(k, v)| (k.to_owned(), v.to_owned()))
                .collect(),
        )
    }
}

/// An owned value.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    /// Signed integer.
    Int(i64),
    /// Unsigned integer.
    Uint(u64),
    /// Float.
    Float(f64),
    /// Boolean.
    Bool(bool),
    /// String.
    String(String),
    /// Bytes.
    Bytes(Vec<u8>),
    /// Array of i64.
    Ints(Vec<i64>),
    /// Array of f64.
    Floats(Vec<f64>),
    /// Array of strings.
    Strings(Vec<String>),
}

/// Owned metadata, kept sorted by key.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Metadata(pub BTreeMap<String, Value>);

impl Metadata {
    /// Empty metadata.
    pub fn new() -> Self {
        Metadata::default()
    }

    /// Sets a key.
    pub fn insert(&mut self, key: impl Into<String>, value: Value) -> &mut Self {
        self.0.insert(key.into(), value);
        self
    }

    /// Encodes the section.
    pub fn encode(&self) -> Result<Vec<u8>> {
        if self.0.len() > MAX_COUNT as usize {
            bail!(BadMetadata, "{} entries", self.0.len());
        }
        let mut pool: Vec<u8> = Vec::new();
        let mut entries: Vec<u8> = vec![0; self.0.len() * ENTRY as usize];
        fn off32(pool: &[u8]) -> Result<u32> {
            match u32::try_from(pool.len()) {
                Ok(v) => Ok(v),
                Err(_) => bail!(BadMetadata, "pool exceeds 4 GiB"),
            }
        }
        fn len32(n: usize) -> Result<u32> {
            match u32::try_from(n) {
                Ok(v) => Ok(v),
                Err(_) => bail!(BadMetadata, "value longer than 4 GiB"),
            }
        }
        fn align8(pool: &mut Vec<u8>) {
            pool.resize(pool.len().next_multiple_of(8), 0);
        }
        for (i, (k, v)) in self.0.iter().enumerate() {
            if k.is_empty() || k.len() > MAX_KEY_LEN {
                bail!(BadMetadata, "key {k:?}");
            }
            let e = i * ENTRY as usize;
            put_u32(&mut entries, e, off32(&pool)?);
            put_u32(&mut entries, e + 4, len32(k.len())?);
            pool.extend_from_slice(k.as_bytes());
            let (t, count, payload): (MetaType, u32, u64) = match v {
                Value::Int(x) => (MetaType::Int, 0, *x as u64),
                Value::Uint(x) => (MetaType::Uint, 0, *x),
                Value::Float(x) => (MetaType::Float, 0, x.to_bits()),
                Value::Bool(x) => (MetaType::Bool, 0, u64::from(*x)),
                Value::String(s) => {
                    let o = off32(&pool)?;
                    pool.extend_from_slice(s.as_bytes());
                    (MetaType::String, len32(s.len())?, u64::from(o))
                }
                Value::Bytes(s) => {
                    let o = off32(&pool)?;
                    pool.extend_from_slice(s);
                    (MetaType::Bytes, len32(s.len())?, u64::from(o))
                }
                Value::Ints(xs) => {
                    align8(&mut pool);
                    let o = off32(&pool)?;
                    xs.iter()
                        .for_each(|x| pool.extend_from_slice(&x.to_le_bytes()));
                    (MetaType::Ints, len32(xs.len())?, u64::from(o))
                }
                Value::Floats(xs) => {
                    align8(&mut pool);
                    let o = off32(&pool)?;
                    xs.iter()
                        .for_each(|x| pool.extend_from_slice(&x.to_bits().to_le_bytes()));
                    (MetaType::Floats, len32(xs.len())?, u64::from(o))
                }
                Value::Strings(xs) => {
                    let o = off32(&pool)?;
                    let table_len = xs.len() * 8;
                    let mut at = pool.len() + table_len;
                    for s in xs {
                        pool.extend_from_slice(&len32(at)?.to_le_bytes());
                        pool.extend_from_slice(&len32(s.len())?.to_le_bytes());
                        at += s.len();
                    }
                    xs.iter().for_each(|s| pool.extend_from_slice(s.as_bytes()));
                    (MetaType::Strings, len32(xs.len())?, u64::from(o))
                }
            };
            off32(&pool)?;
            if let Some(b) = entries.get_mut(e + 8) {
                *b = t as u8;
            }
            put_u32(&mut entries, e + 12, count);
            put_u64(&mut entries, e + 16, payload);
        }
        let mut out = Vec::with_capacity(HEADER as usize + entries.len() + pool.len());
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&len32(self.0.len())?.to_le_bytes());
        out.extend_from_slice(&(pool.len() as u64).to_le_bytes());
        out.extend_from_slice(&entries);
        out.extend_from_slice(&pool);
        Ok(out)
    }
}

impl<'a> crate::File<'a> {
    /// The file's metadata, validated, or an empty view when the file has
    /// no metadata section.
    pub fn metadata(&self) -> Result<MetadataView<'a>> {
        match self.section(crate::SectionKind::METADATA) {
            Some(s) => MetadataView::parse(self.section_bytes(&s)),
            None => Ok(MetadataView {
                entries: &[],
                pool: &[],
                count: 0,
            }),
        }
    }
}
