//! Element types (spec/dtypes.md).

use std::fmt;

use crate::error::{bail, Result};

/// An element type. Ids are fixed by spec/dtypes.md and never reused; an
/// undefined id is representable so a reader can report it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DType(pub u32);

struct Info {
    name: &'static str,
    block_elems: u64,
    block_bytes: u64,
    float: bool,
}

const fn info(name: &'static str, block_elems: u64, block_bytes: u64, float: bool) -> Option<Info> {
    Some(Info {
        name,
        block_elems,
        block_bytes,
        float,
    })
}

impl DType {
    /// IEEE 754 binary32.
    pub const F32: DType = DType(1);
    /// IEEE 754 binary16.
    pub const F16: DType = DType(2);
    /// bfloat16.
    pub const BF16: DType = DType(3);
    /// IEEE 754 binary64.
    pub const F64: DType = DType(4);
    /// Signed 8-bit integer.
    pub const I8: DType = DType(5);
    /// Unsigned 8-bit integer.
    pub const U8: DType = DType(6);
    /// Signed 16-bit integer.
    pub const I16: DType = DType(7);
    /// Unsigned 16-bit integer.
    pub const U16: DType = DType(8);
    /// Signed 32-bit integer.
    pub const I32: DType = DType(9);
    /// Unsigned 32-bit integer.
    pub const U32: DType = DType(10);
    /// Signed 64-bit integer.
    pub const I64: DType = DType(11);
    /// Unsigned 64-bit integer.
    pub const U64: DType = DType(12);
    /// One byte, 0 or 1.
    pub const BOOL: DType = DType(13);
    /// OCP FP8 E4M3 (e4m3fn).
    pub const F8_E4M3: DType = DType(14);
    /// OCP FP8 E5M2.
    pub const F8_E5M2: DType = DType(15);
    /// ggml `block_q8_0`: 32 elements in 34 bytes.
    pub const Q8_0: DType = DType(64);
    /// ggml `block_q4_0`: 32 elements in 18 bytes.
    pub const Q4_0: DType = DType(65);
    /// ggml `block_q4_K`: 256 elements in 144 bytes.
    pub const Q4_K: DType = DType(66);
    /// ggml `block_q6_K`: 256 elements in 210 bytes.
    pub const Q6_K: DType = DType(67);
    /// OCP MX FP4: 32 elements in 17 bytes.
    pub const MXFP4: DType = DType(68);
    /// Affine 4-bit, groups of 64: 64 elements in 36 bytes.
    pub const AFFINE4_G64: DType = DType(69);

    /// Every defined dtype, in id order.
    pub const ALL: [DType; 21] = [
        DType::F32,
        DType::F16,
        DType::BF16,
        DType::F64,
        DType::I8,
        DType::U8,
        DType::I16,
        DType::U16,
        DType::I32,
        DType::U32,
        DType::I64,
        DType::U64,
        DType::BOOL,
        DType::F8_E4M3,
        DType::F8_E5M2,
        DType::Q8_0,
        DType::Q4_0,
        DType::Q4_K,
        DType::Q6_K,
        DType::MXFP4,
        DType::AFFINE4_G64,
    ];

    const fn info(self) -> Option<Info> {
        match self.0 {
            1 => info("f32", 1, 4, true),
            2 => info("f16", 1, 2, true),
            3 => info("bf16", 1, 2, true),
            4 => info("f64", 1, 8, true),
            5 => info("i8", 1, 1, false),
            6 => info("u8", 1, 1, false),
            7 => info("i16", 1, 2, false),
            8 => info("u16", 1, 2, false),
            9 => info("i32", 1, 4, false),
            10 => info("u32", 1, 4, false),
            11 => info("i64", 1, 8, false),
            12 => info("u64", 1, 8, false),
            13 => info("bool", 1, 1, false),
            14 => info("f8_e4m3", 1, 1, true),
            15 => info("f8_e5m2", 1, 1, true),
            64 => info("q8_0", 32, 34, true),
            65 => info("q4_0", 32, 18, true),
            66 => info("q4_k", 256, 144, true),
            67 => info("q6_k", 256, 210, true),
            68 => info("mxfp4", 32, 17, true),
            69 => info("affine4_g64", 64, 36, true),
            _ => None,
        }
    }

    /// Whether this version of the spec defines the id.
    pub const fn is_valid(self) -> bool {
        self.info().is_some()
    }

    /// The spec name, such as `"q4_k"`, or `"invalid"`.
    pub const fn name(self) -> &'static str {
        match self.info() {
            Some(i) => i.name,
            None => "invalid",
        }
    }

    /// Whether the dtype is block-quantized.
    pub const fn is_block(self) -> bool {
        self.block_elems() > 1
    }

    /// Whether values of this dtype are floating point (block types included).
    pub const fn is_float(self) -> bool {
        match self.info() {
            Some(i) => i.float,
            None => false,
        }
    }

    /// Elements per block; 1 for plain dtypes, 0 for an undefined id.
    pub const fn block_elems(self) -> u64 {
        match self.info() {
            Some(i) => i.block_elems,
            None => 0,
        }
    }

    /// Bytes per block (the element size for plain dtypes); 0 for an undefined id.
    pub const fn block_bytes(self) -> u64 {
        match self.info() {
            Some(i) => i.block_bytes,
            None => 0,
        }
    }

    /// The dtype with the given spec name.
    pub fn parse(name: &str) -> Option<DType> {
        DType::ALL.into_iter().find(|d| d.name() == name)
    }
}

impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// The byte size of a tensor of `dtype` and `shape`, with every
/// multiplication checked for overflow. A block dtype needs rank at least 1
/// and a last dimension that is a multiple of its block size.
#[inline]
pub fn byte_size(dtype: DType, shape: &[u64]) -> Result<u64> {
    let Some(info) = dtype.info() else {
        bail!(BadDType, "unknown dtype {}", dtype.0);
    };
    let mut n: u64 = 1;
    for &s in shape {
        let Some(m) = n.checked_mul(s) else {
            bail!(Overflow, "element count overflows u64");
        };
        n = m;
    }
    if info.block_elems > 1 {
        let Some(&last) = shape.last() else {
            bail!(BadShape, "{} tensor must have rank >= 1", info.name);
        };
        // Block sizes are powers of two, so a mask and a shift stand in for
        // two divisions on the path every tensor row takes.
        if last & (info.block_elems - 1) != 0 {
            bail!(
                BadShape,
                "{}: last dimension {last} is not a multiple of {}",
                info.name,
                info.block_elems
            );
        }
    }
    match (n >> info.block_elems.trailing_zeros()).checked_mul(info.block_bytes) {
        Some(v) => Ok(v),
        None => bail!(Overflow, "byte size overflows u64"),
    }
}
