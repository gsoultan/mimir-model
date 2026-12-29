//! Dense tensors as the kernels see them: a dtype, a shape and packed
//! little-endian element bytes in row-major order, laid out as in a file.

use crate::error::{bail, Result};
use crate::format::MAX_RANK;
use crate::DType;

/// The bytes a tensor of dtype `dt` and shape `shape` occupies.
pub fn tensor_size(dt: DType, shape: &[usize]) -> Result<usize> {
    let mut dims = [0u64; MAX_RANK];
    let Some(d) = dims.get_mut(..shape.len()) else {
        bail!(BadShape, "rank {}", shape.len());
    };
    for (d, &s) in d.iter_mut().zip(shape) {
        *d = s as u64;
    }
    crate::bytes::to_usize(crate::byte_size(dt, d)?)
}

fn check(dt: DType, shape: &[usize], len: usize) -> Result<()> {
    let want = tensor_size(dt, shape)?;
    if want != len {
        bail!(
            SizeMismatch,
            "{}{shape:?} needs {want} bytes, has {len}",
            dt.name()
        );
    }
    Ok(())
}

/// A borrowed tensor.
#[derive(Clone, Copy, Debug)]
pub struct TensorRef<'a> {
    /// Element type.
    pub dtype: DType,
    /// Shape; empty for a scalar.
    pub shape: &'a [usize],
    /// The element bytes.
    pub data: &'a [u8],
}

impl<'a> TensorRef<'a> {
    /// A tensor over `data`, whose length must match.
    pub fn new(dtype: DType, shape: &'a [usize], data: &'a [u8]) -> Result<Self> {
        let t = TensorRef { dtype, shape, data };
        t.check()?;
        Ok(t)
    }

    /// Checks that the data's length matches the dtype and shape.
    pub fn check(&self) -> Result<()> {
        check(self.dtype, self.shape, self.data.len())
    }
}

/// A borrowed tensor to write a result into. Its dtype and shape are the
/// declared type of the result.
#[derive(Debug)]
pub struct TensorMut<'a> {
    /// Element type.
    pub dtype: DType,
    /// Shape; empty for a scalar.
    pub shape: &'a [usize],
    /// The element bytes.
    pub data: &'a mut [u8],
}

impl<'a> TensorMut<'a> {
    /// A tensor over `data`, whose length must match.
    pub fn new(dtype: DType, shape: &'a [usize], data: &'a mut [u8]) -> Result<Self> {
        let t = TensorMut { dtype, shape, data };
        t.check()?;
        Ok(t)
    }

    /// Checks that the data's length matches the dtype and shape.
    pub fn check(&self) -> Result<()> {
        check(self.dtype, self.shape, self.data.len())
    }
}

/// An owned tensor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    /// Element type.
    pub dtype: DType,
    /// Shape; empty for a scalar.
    pub shape: Vec<usize>,
    /// The element bytes.
    pub data: Vec<u8>,
}

impl Tensor {
    /// A tensor of zero bytes.
    pub fn zeros(dtype: DType, shape: &[usize]) -> Result<Tensor> {
        let mut data = Vec::new();
        let n = tensor_size(dtype, shape)?;
        // A shape can ask for more memory than there is; that is an error,
        // not an abort.
        if data.try_reserve_exact(n).is_err() {
            bail!(Overflow, "cannot allocate {n} bytes");
        }
        data.resize(n, 0);
        Ok(Tensor {
            dtype,
            shape: shape.to_vec(),
            data,
        })
    }

    /// A borrowed view.
    pub fn view(&self) -> TensorRef<'_> {
        TensorRef {
            dtype: self.dtype,
            shape: &self.shape,
            data: &self.data,
        }
    }

    /// A borrowed view to write into.
    pub fn view_mut(&mut self) -> TensorMut<'_> {
        TensorMut {
            dtype: self.dtype,
            shape: &self.shape,
            data: &mut self.data,
        }
    }
}

/// A short list of sizes held inline: a shape, or strides.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) struct Dims {
    d: [usize; MAX_RANK],
    rank: usize,
}

impl Dims {
    pub(crate) fn new(shape: &[usize]) -> Result<Dims> {
        let mut d = Dims::default();
        for &s in shape {
            d.push(s)?;
        }
        Ok(d)
    }

    pub(crate) fn push(&mut self, v: usize) -> Result<()> {
        match self.d.get_mut(self.rank) {
            Some(slot) => *slot = v,
            None => bail!(BadShape, "rank exceeds {MAX_RANK}"),
        }
        self.rank += 1;
        Ok(())
    }

    /// Row-major element strides of a shape. A shape with a 0 may wrap;
    /// it has no elements to address.
    pub(crate) fn strides(shape: &[usize]) -> Result<Dims> {
        let mut st = Dims::new(shape)?;
        let mut acc = 1usize;
        for (s, &n) in st.iter_mut().zip(shape).rev() {
            *s = acc;
            acc = acc.wrapping_mul(n);
        }
        Ok(st)
    }
}

impl std::ops::Deref for Dims {
    type Target = [usize];
    fn deref(&self) -> &[usize] {
        self.d.get(..self.rank).unwrap_or(&[])
    }
}

impl std::ops::DerefMut for Dims {
    fn deref_mut(&mut self) -> &mut [usize] {
        self.d.get_mut(..self.rank).unwrap_or(&mut [])
    }
}
