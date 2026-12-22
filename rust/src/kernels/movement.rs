//! Kernels that move elements without changing them, and `dequantize`.

use super::walk::{broadcast_strides, run, run_mut, Elem, Walk};
use crate::error::Result;
use crate::tensor::{Dims, TensorMut, TensorRef};
use crate::{f32_to_bf16, DType};

/// Copies a box between two strided tensors with elements of `size` bytes.
fn copy(w: &Walk<2>, size: usize, src: &[u8], dst: &mut [u8]) {
    match size {
        1 => copy_as::<u8>(w, src, dst),
        2 => copy_as::<u16>(w, src, dst),
        4 => copy_as::<u32>(w, src, dst),
        _ => copy_as::<u64>(w, src, dst),
    }
}

fn copy_as<T: Elem>(w: &Walk<2>, src: &[u8], dst: &mut [u8]) {
    let (n, size) = (w.n, T::SIZE);
    if w.step[0] > 1 && w.step[1] == 1 {
        let mut rest = *w;
        if let Some((rows, [_, row])) = rest.take_contiguous() {
            for [s, d] in rest.runs() {
                transpose::<T>(src, (s, w.step[0]), dst, (d, row), (rows, n));
            }
            return;
        }
    }
    for [s, d] in w.runs() {
        match w.step {
            [1, 1] => {
                let (s, d) = (run(src, size, s, n), run_mut(dst, size, d, n));
                if s.len() == d.len() {
                    d.copy_from_slice(s);
                }
            }
            [0, 1] => {
                let v = T::get(run(src, size, s, 1));
                for d in run_mut(dst, size, d, n).chunks_exact_mut(size) {
                    v.put(d);
                }
            }
            [step, 1] => {
                let from = src.get(s * size..).unwrap_or(&[]);
                let to = run_mut(dst, size, d, n).chunks_exact_mut(size);
                for (d, s) in to.zip(from.chunks(step * size)) {
                    T::get(s).put(d);
                }
            }
            [a, b] => {
                for i in 0..n {
                    T::get(run(src, size, s + i * a, 1)).put(run_mut(dst, size, d + i * b, 1));
                }
            }
        }
    }
}

/// Elements on a side of the tiles [`transpose`] copies.
const TILE: usize = 8;

/// Writes `rows` rows of `n` elements, whose sources are columns. It goes
/// tile by tile, so that a cache line is used whole while it is in reach.
/// `src` and `dst` are at an offset and have a stride between rows.
fn transpose<T: Elem>(
    from: &[u8],
    (src, src_row): (usize, usize),
    to: &mut [u8],
    (dst, dst_row): (usize, usize),
    (rows, n): (usize, usize),
) {
    let size = T::SIZE;
    let zero = T::get(&[]);
    for r in (0..rows).step_by(TILE) {
        let h = TILE.min(rows - r);
        for c in (0..n).step_by(TILE) {
            let w = TILE.min(n - c);
            let mut tile = [[zero; TILE]; TILE];
            for (i, line) in tile.iter_mut().enumerate().take(w) {
                let s = run(from, size, src + (c + i) * src_row + r, h);
                for (t, s) in line.iter_mut().zip(s.chunks_exact(size)) {
                    *t = T::get(s);
                }
            }
            for i in 0..h {
                let d = run_mut(to, size, dst + (r + i) * dst_row + c, w);
                for (d, line) in d.chunks_exact_mut(size).zip(&tile) {
                    if let Some(v) = line.get(i) {
                        v.put(d);
                    }
                }
            }
        }
    }
}

pub(super) fn elem_size(dt: DType) -> usize {
    dt.block_bytes() as usize
}

pub(super) fn expand(x: &TensorRef<'_>, out: &mut TensorMut<'_>) -> Result<()> {
    let (from, to) = (broadcast_strides(x.shape)?, Dims::strides(out.shape)?);
    let w = Walk::new(out.shape, [&from, &to]);
    copy(&w, elem_size(x.dtype), x.data, out.data);
    Ok(())
}

pub(super) fn permute(x: &TensorRef<'_>, perm: &[usize], out: &mut TensorMut<'_>) -> Result<()> {
    let (st, to) = (Dims::strides(x.shape)?, Dims::strides(out.shape)?);
    let mut from = Dims::default();
    for &p in perm {
        from.push(st.get(p).copied().unwrap_or(0))?;
    }
    let w = Walk::new(out.shape, [&from, &to]);
    copy(&w, elem_size(x.dtype), x.data, out.data);
    Ok(())
}

/// Element offset of `idx` under `strides`.
fn offset(idx: &[usize], strides: &[usize]) -> usize {
    idx.iter()
        .zip(strides)
        .map(|(i, s)| i.wrapping_mul(*s))
        .fold(0, usize::wrapping_add)
}

/// Fills with `value` and copies x to the box that starts at `before`.
pub(super) fn pad(
    x: &TensorRef<'_>,
    before: &[usize],
    value: &[u8],
    out: &mut TensorMut<'_>,
) -> Result<()> {
    fill(value, out.data);
    let (from, to) = (Dims::strides(x.shape)?, Dims::strides(out.shape)?);
    let size = elem_size(x.dtype);
    let at = offset(before, &to).wrapping_mul(size);
    let w = Walk::new(x.shape, [&from, &to]);
    copy(&w, size, x.data, out.data.get_mut(at..).unwrap_or(&mut []));
    Ok(())
}

/// Copies the box of x that starts at `begin` and has the output's shape.
pub(super) fn shrink(x: &TensorRef<'_>, begin: &[usize], out: &mut TensorMut<'_>) -> Result<()> {
    let (from, to) = (Dims::strides(x.shape)?, Dims::strides(out.shape)?);
    let size = elem_size(x.dtype);
    let at = offset(begin, &from).wrapping_mul(size);
    let w = Walk::new(out.shape, [&from, &to]);
    copy(&w, size, x.data.get(at..).unwrap_or(&[]), out.data);
    Ok(())
}

/// Fills a tensor with one element.
pub(super) fn fill(value: &[u8], out: &mut [u8]) {
    match value {
        [first, rest @ ..] if rest.iter().all(|b| b == first) => out.fill(*first),
        _ => {
            for d in out.chunks_exact_mut(value.len().max(1)) {
                d.copy_from_slice(value);
            }
        }
    }
}

/// The slices along one axis that `gather` and `scatter` address: `outer`
/// repetitions of `count` slices of `bytes` bytes.
struct Slices {
    count: usize,
    bytes: usize,
}

impl Slices {
    fn new(dtype: DType, shape: &[usize], axis: usize) -> Slices {
        let inner: usize = shape
            .iter()
            .skip(axis + 1)
            .fold(1, |a, &n| a.wrapping_mul(n));
        Slices {
            count: shape.get(axis).copied().unwrap_or(0),
            bytes: inner.wrapping_mul(elem_size(dtype)),
        }
    }
}

/// The indices of an i32 or i64 tensor; `None` for a negative one.
pub(super) fn indices<'a>(t: &TensorRef<'a>) -> impl Iterator<Item = Option<usize>> + 'a {
    let size = elem_size(t.dtype);
    t.data.chunks_exact(size).map(move |b| {
        let v = if size == 4 {
            i64::from(i32::get(b))
        } else {
            i64::get(b)
        };
        usize::try_from(v).ok()
    })
}

/// Selects slices; those of an out-of-range index are zero, their value
/// being unspecified.
pub(super) fn gather(data: &TensorRef<'_>, ind: &TensorRef<'_>, axis: usize, out: &mut [u8]) {
    let s = Slices::new(data.dtype, data.shape, axis);
    if out.is_empty() {
        return;
    }
    let block = s.count.wrapping_mul(s.bytes);
    let mut dst = out.chunks_exact_mut(s.bytes);
    // An empty axis has no slices to read, but the output may not be empty.
    let outer = dst.len() / (ind.data.len() / elem_size(ind.dtype)).max(1);
    for a in 0..outer {
        let src = data.data.get(a * block..(a + 1) * block).unwrap_or(&[]);
        for (i, d) in indices(ind).zip(&mut dst) {
            let from = i
                .filter(|i| *i < s.count)
                .and_then(|i| src.get(i * s.bytes..(i + 1) * s.bytes));
            match from {
                Some(from) => d.copy_from_slice(from),
                None => d.fill(0),
            }
        }
    }
}

/// Replaces slices of `out`, which holds the data already. The last of
/// several updates to one slice wins; one out of range is skipped.
pub(super) fn scatter(
    dtype: DType,
    shape: &[usize],
    ind: &TensorRef<'_>,
    upd: &[u8],
    axis: usize,
    out: &mut [u8],
) {
    let s = Slices::new(dtype, shape, axis);
    if upd.is_empty() || out.is_empty() {
        return;
    }
    let mut src = upd.chunks_exact(s.bytes);
    for block in out.chunks_exact_mut(s.count.wrapping_mul(s.bytes).max(1)) {
        for (i, u) in indices(ind).zip(&mut src) {
            let to = i
                .filter(|i| *i < s.count)
                .and_then(|i| block.get_mut(i * s.bytes..(i + 1) * s.bytes));
            if let Some(to) = to {
                to.copy_from_slice(u);
            }
        }
    }
}

/// Elements decoded at a time: a multiple of every block size.
const DEQUANTIZE_CHUNK: usize = 1024;

pub(super) fn dequantize(x: &TensorRef<'_>, to: DType, out: &mut [u8]) -> Result<()> {
    let dt = x.dtype;
    let bytes = DEQUANTIZE_CHUNK / dt.block_elems() as usize * elem_size(dt);
    let mut buf = [0f32; DEQUANTIZE_CHUNK];
    let size = elem_size(to);
    for (s, d) in x
        .data
        .chunks(bytes)
        .zip(out.chunks_mut(DEQUANTIZE_CHUNK * size))
    {
        let n = d.len() / size;
        let vals = buf.get_mut(..n).unwrap_or(&mut []);
        crate::dequantize(dt, s, vals)?;
        let d = d.chunks_exact_mut(size).zip(vals.iter());
        if to == DType::BF16 {
            d.for_each(|(d, v)| f32_to_bf16(*v).put(d));
        } else {
            d.for_each(|(d, v)| v.put(d));
        }
    }
    Ok(())
}
