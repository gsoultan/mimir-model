//! Error codes shared with every other mim reader (spec/container.md §9).

use std::fmt;

/// A stable, machine-readable error code. The string form of each code is
/// part of the spec, so two readers in different languages can be checked
/// against the same hostile corpus.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum Code {
    /// The file, or its index, is shorter than it claims or needs to be.
    Truncated,
    /// The first four bytes are neither `MIM\0` nor `MMF\0`.
    BadMagic,
    /// The file was written big-endian.
    BigEndian,
    /// The byte order mark is not recognised.
    BadByteOrderMark,
    /// The container major version is not 0.
    UnsupportedVersion,
    /// A reserved field is not zero.
    ReservedNonZero,
    /// The data alignment is not a power of two in 4 KiB..16 MiB.
    BadAlignment,
    /// A length field disagrees with the data.
    BadLength,
    /// The index exceeds 256 MiB.
    IndexTooLarge,
    /// A range lies outside the region that holds it.
    OutOfBounds,
    /// Two regions or two tensors overlap.
    Overlap,
    /// An offset is not a multiple of its required alignment.
    Misaligned,
    /// The weights section is not packed canonically.
    NonCanonical,
    /// A tensor's length disagrees with its dtype and shape.
    SizeMismatch,
    /// A size computation overflows 64 bits.
    Overflow,
    /// The dtype id is not defined.
    BadDType,
    /// The shape is not valid for the dtype.
    BadShape,
    /// A tensor name is empty, too long or not UTF-8.
    BadName,
    /// Tensor entries are not sorted by name.
    Unsorted,
    /// A name or a known section kind appears twice.
    Duplicate,
    /// A section of unknown kind carries the required flag.
    UnknownRequired,
    /// A required section is missing.
    MissingSection,
    /// A section's SHA-256 does not match.
    HashMismatch,
    /// The hash algorithm is not 0 or 1.
    BadHashAlg,
    /// The metadata section is malformed.
    BadMetadata,
    /// The graph section is malformed.
    BadGraph,
    /// The training section is malformed.
    BadTraining,
    /// An adapter file is malformed.
    BadAdapter,
    /// A tensor or section looked up by name does not exist.
    NotFound,
    /// A runtime knows a dtype but cannot operate on it.
    UnsupportedDType,
    /// A signature check of a file that has no signature section.
    Unsigned,
    /// A malformed or non-matching signature.
    BadSignature,
    /// A valid signature by a key the caller does not trust.
    UntrustedSignature,
    /// An operation breaks a type, shape or attribute rule of
    /// spec/primitives.md. Not a file error: the caller asked for it.
    InvalidOp,
    /// A session or run would take more memory than it is allowed.
    OverBudget,
    /// The caller stopped a run, or its deadline passed.
    Stopped,
    /// An importer cannot convert its source: it is malformed, or holds
    /// something that is not supported. Not an error of a mim file.
    BadSource,
    /// The format to export to cannot hold the model. Not an error of a mim
    /// file.
    NoForm,
    /// An I/O error outside the format (reading or writing a file).
    Io,
}

impl Code {
    /// The spec's string for this code, such as `"bad-magic"`.
    pub const fn as_str(self) -> &'static str {
        match self {
            Code::Truncated => "truncated",
            Code::BadMagic => "bad-magic",
            Code::BigEndian => "big-endian",
            Code::BadByteOrderMark => "bad-byte-order-mark",
            Code::UnsupportedVersion => "unsupported-version",
            Code::ReservedNonZero => "reserved-non-zero",
            Code::BadAlignment => "bad-alignment",
            Code::BadLength => "bad-length",
            Code::IndexTooLarge => "index-too-large",
            Code::OutOfBounds => "out-of-bounds",
            Code::Overlap => "overlap",
            Code::Misaligned => "misaligned",
            Code::NonCanonical => "non-canonical-layout",
            Code::SizeMismatch => "size-mismatch",
            Code::Overflow => "overflow",
            Code::BadDType => "bad-dtype",
            Code::BadShape => "bad-shape",
            Code::BadName => "bad-name",
            Code::Unsorted => "unsorted",
            Code::Duplicate => "duplicate",
            Code::UnknownRequired => "unknown-required-section",
            Code::MissingSection => "missing-section",
            Code::HashMismatch => "hash-mismatch",
            Code::BadHashAlg => "bad-hash-algorithm",
            Code::BadMetadata => "bad-metadata",
            Code::BadGraph => "bad-graph",
            Code::BadTraining => "bad-training",
            Code::BadAdapter => "bad-adapter",
            Code::NotFound => "not-found",
            Code::UnsupportedDType => "unsupported-dtype",
            Code::Unsigned => "unsigned",
            Code::BadSignature => "bad-signature",
            Code::UntrustedSignature => "untrusted-signature",
            Code::InvalidOp => "invalid-op",
            Code::OverBudget => "over-budget",
            Code::Stopped => "stopped",
            Code::BadSource => "bad-source",
            Code::NoForm => "no-form",
            Code::Io => "io",
        }
    }
}

impl fmt::Display for Code {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// The error every fallible function in this crate returns: a [`Code`] and
/// a human-readable detail.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    code: Code,
    detail: String,
}

impl Error {
    /// Makes an error with the given code and detail.
    pub fn new(code: Code, detail: impl Into<String>) -> Self {
        Error {
            code,
            detail: detail.into(),
        }
    }

    /// The error's code.
    pub fn code(&self) -> Code {
        self.code
    }

    /// The same error, saying where it happened.
    pub(crate) fn context(self, at: fmt::Arguments<'_>) -> Error {
        Error {
            code: self.code,
            detail: format!("{at}: {}", self.detail),
        }
    }

    /// The human-readable detail, possibly empty.
    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.detail.is_empty() {
            write!(f, "mim: {}", self.code)
        } else {
            write!(f, "mim: {}: {}", self.code, self.detail)
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Self {
        Error::new(Code::Io, e.to_string())
    }
}

/// Shorthand for `Result<T, mim::Error>`.
pub type Result<T> = std::result::Result<T, Error>;

/// Builds an `Err` with a formatted detail.
macro_rules! bail {
    ($code:ident, $($arg:tt)*) => {
        return Err($crate::error::Error::new($crate::error::Code::$code, format!($($arg)*)))
    };
}
pub(crate) use bail;
