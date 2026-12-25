//! Layout constants. Every number here is normative; see spec/container.md.

use std::fmt;

/// The first four bytes of every mim file.
pub const MAGIC: [u8; 4] = *b"MIM\0";
/// The magic of files written before the format was renamed from mmf.
/// Readers accept it; writers never write it.
pub const LEGACY_MAGIC: [u8; 4] = *b"MMF\0";
/// Written as a little-endian u32 at offset 8.
pub const BYTE_ORDER_MARK: u32 = 0x0A0B_0C0D;

/// Container major version this crate reads and writes.
pub const FORMAT_MAJOR: u16 = 0;
/// Container minor version the writer writes (unsigned files).
pub const FORMAT_MINOR: u16 = 2;
/// Container minor version the writer writes for signed files.
pub const FORMAT_MINOR_SIGNED: u16 = 3;

/// Size of the preamble.
pub const PREAMBLE_SIZE: u64 = 64;
/// Size of the index header.
pub const INDEX_HEADER_SIZE: u64 = 16;
/// Size of one section entry.
pub const SECTION_ENTRY_SIZE: u64 = 64;
/// Size of one tensor entry.
pub const TENSOR_ENTRY_SIZE: u64 = 96;

/// Largest index a reader accepts.
pub const MAX_INDEX_LENGTH: u64 = 256 << 20;
/// Largest tensor rank.
pub const MAX_RANK: usize = 8;
/// Longest tensor name, in bytes.
pub const MAX_NAME_LENGTH: usize = 4096;

/// Data alignment the writer uses unless told otherwise.
pub const DEFAULT_DATA_ALIGNMENT: u32 = 16 << 10;
/// Smallest allowed data alignment.
pub const MIN_DATA_ALIGNMENT: u32 = 4 << 10;
/// Largest allowed data alignment.
pub const MAX_DATA_ALIGNMENT: u32 = 16 << 20;

/// Alignment of tensors shorter than [`LARGE_TENSOR_THRESHOLD`].
pub const TENSOR_ALIGNMENT: u64 = 64;
/// Alignment of tensors of [`LARGE_TENSOR_THRESHOLD`] bytes or more.
pub const LARGE_TENSOR_ALIGNMENT: u64 = 4 << 10;
/// Tensors at least this long take [`LARGE_TENSOR_ALIGNMENT`].
pub const LARGE_TENSOR_THRESHOLD: u64 = 1 << 20;

/// Alignment of every section other than the weights.
pub const SECTION_ALIGNMENT: u64 = 8;

/// Section flag: a reader that does not know the kind must reject the file.
pub const FLAG_REQUIRED: u32 = 1;

/// What a section holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SectionKind(pub u32);

impl SectionKind {
    /// Tensor data.
    pub const WEIGHTS: SectionKind = SectionKind(1);
    /// Key-value metadata (spec/metadata.md).
    pub const METADATA: SectionKind = SectionKind(2);
    /// The model graph (spec/graph.md).
    pub const GRAPH: SectionKind = SectionKind(3);
    /// Reserved; layout not yet specified.
    pub const REPACK_CACHE: SectionKind = SectionKind(4);
    /// Optimizer state and progress (spec/training.md).
    pub const TRAINING: SectionKind = SectionKind(5);
    /// An Ed25519 signature (spec/signing.md).
    pub const SIGNATURE: SectionKind = SectionKind(6);

    /// Whether the spec defines or reserves this kind.
    pub const fn is_known(self) -> bool {
        self.0 >= 1 && self.0 <= 6
    }

    /// The spec name of the kind, or `"unknown"`.
    pub const fn name(self) -> &'static str {
        match self.0 {
            1 => "weights",
            2 => "metadata",
            3 => "graph",
            4 => "repack-cache",
            5 => "training",
            6 => "signature",
            _ => "unknown",
        }
    }
}

impl fmt::Display for SectionKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Per-section hash algorithm.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HashAlg(pub u8);

impl HashAlg {
    /// No hash; the hash bytes are zero.
    pub const NONE: HashAlg = HashAlg(0);
    /// SHA-256 of the section's bytes.
    pub const SHA256: HashAlg = HashAlg(1);
}

/// The alignment a tensor of `length` bytes must start on.
pub(crate) const fn tensor_alignment(length: u64) -> u64 {
    if length >= LARGE_TENSOR_THRESHOLD {
        LARGE_TENSOR_ALIGNMENT
    } else {
        TENSOR_ALIGNMENT
    }
}

/// Rounds `n` up to a multiple of the power of two `a`, or `None` on overflow.
pub(crate) const fn align_up(n: u64, a: u64) -> Option<u64> {
    match n.checked_add(a - 1) {
        Some(v) => Some(v & !(a - 1)),
        None => None,
    }
}

/// Whether `[off, off+n)` lies within `size` bytes, without overflow.
pub(crate) const fn in_bounds(off: u64, n: u64, size: u64) -> bool {
    off <= size && n <= size - off
}
