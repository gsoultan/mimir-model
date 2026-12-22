//! Convolution and pooling. The standard library has no pooling, so it is
//! written in primitives, as the body of `conv2d.v1` is.

use super::model::Node;
use super::{float, int, ints, known, set, string, Converter};
use crate::error::{bail, Result};
use crate::{Opcode, ValueKind};

/// The most positions of a kernel, of an output, and of all the windows
/// that are counted for an average.
const MAX_WINDOW: i64 = 1 << 12;
const MAX_OUTPUT: i64 = 1 << 24;
const MAX_VISITS: i64 = 1 << 28;

/// How a window moves along an axis.
#[derive(Clone, Copy, Default)]
struct Slide {
    size: i64,
    kernel: i64,
    stride: i64,
    dilation: i64,
    before: i64,
    after: i64,
    out: i64,
}

impl Slide {
    /// Input positions from the first of the kernel to the last.
    fn extent(&self) -> i64 {
        self.dilation * (self.kernel - 1) + 1
    }

    /// Positions of the window at `o` that are not padding.
    fn inside(&self, o: i64) -> i64 {
        let from = o * self.stride - self.before;
        ((from + self.kernel).min(self.size) - from.max(0)).max(0)
    }
}

/// Reads how a node slides over an input of `size`, with a kernel of the
/// given sizes or, if that is `None`, of the attribute's.
fn slides(n: &Node<'_>, size: [i64; 2], kernel: Option<[i64; 2]>) -> Result<[Slide; 2]> {
    let two = |key: &str, default: Option<[i64; 2]>| match (n.ints(key), default) {
        (Some(&[h, w]), _) => Ok([h, w]),
        (None, Some(v)) => Ok(v),
        (v, _) => bail!(BadSource, "{key} is {v:?}"),
    };
    let shape = two("kernel_shape", kernel)?;
    if kernel.is_some_and(|k| k != shape) {
        bail!(BadSource, "kernel_shape is {shape:?}, unlike the weight");
    }
    let [h, w] = size;
    let mut all = [h, w].map(|size| Slide {
        size,
        ..Slide::default()
    });
    let (strides, dilations) = (
        two("strides", Some([1, 1]))?,
        two("dilations", Some([1, 1]))?,
    );
    let pads = match n.ints("pads") {
        Some(&[top, left, bottom, right]) => [[top, bottom], [left, right]],
        None => [[0; 2]; 2],
        Some(p) => bail!(BadSource, "pads is {p:?}"),
    };
    let auto = n.attr("auto_pad", &b"NOTSET"[..], |a| a.str);
    let each = shape.into_iter().zip(strides).zip(dilations).zip(pads);
    for (s, (((kernel, stride), dilation), [before, after])) in all.iter_mut().zip(each) {
        let range = 1..=1 << 20;
        if ![kernel, stride, dilation].iter().all(|v| range.contains(v))
            || ![before, after].iter().all(|v| (0..=1 << 20).contains(v))
        {
            bail!(
                BadSource,
                "a kernel of {kernel}, stride {stride}, dilation {dilation} and pads {before}, {after}"
            );
        }
        (s.kernel, s.stride, s.dilation) = (kernel, stride, dilation);
        (s.before, s.after) = match auto {
            b"NOTSET" => (before, after),
            b"VALID" => (0, 0),
            b"SAME_UPPER" | b"SAME_LOWER" => {
                let steps = (s.size + stride - 1) / stride - 1;
                let pad = (steps * stride + s.extent() - s.size).max(0);
                match auto {
                    b"SAME_UPPER" => (pad / 2, pad - pad / 2),
                    _ => (pad - pad / 2, pad / 2),
                }
            }
            _ => bail!(BadSource, "an unknown auto_pad"),
        };
        let room = s.size + s.before + s.after - s.extent();
        if room < 0 {
            bail!(BadSource, "the kernel is larger than the padded input");
        }
        s.out = room / stride + 1;
    }
    Ok(all)
}

impl<'a> Converter<'_, 'a> {
    pub(super) fn conv(&mut self, n: &Node<'a>, out: &str) -> Result<u32> {
        n.only(&[
            "auto_pad",
            "dilations",
            "group",
            "kernel_shape",
            "pads",
            "strides",
        ])?;
        let (x, w) = (self.input(n, 0)?, self.input(n, 1)?);
        let (sx, sw) = (self.b.shape(x), self.b.shape(w));
        let (&[batch, channels, h, wide], &[filters, each, kh, kw]) = (&*sx, &*sw) else {
            bail!(
                BadSource,
                "an input of {sx:?} and a weight of {sw:?}: only 2-D convolutions are supported"
            );
        };
        known(&sw, "a weight")?;
        known(&[channels, h, wide], "an input")?;
        let groups = n.int("group", 1);
        if groups <= 0
            || channels % groups != 0
            || filters % groups != 0
            || each != channels / groups
        {
            bail!(
                BadSource,
                "{groups} groups for {channels} channels and a weight of {sw:?}"
            );
        }
        let [v, u] = slides(n, [h, wide], Some([kh, kw]))?;
        let mut inputs = vec![x, w];
        if n.input(2).is_some() {
            let bias = self.input(n, 2)?;
            if *self.b.shape(bias) != [filters] {
                bail!(BadSource, "the bias is not one value for each filter");
            }
            inputs.push(bias);
        }
        Ok(self.call(
            "conv2d",
            &inputs,
            out,
            &[batch, filters, v.out, u.out],
            [
                ints("strides", &[v.stride, u.stride]),
                ints("dilations", &[v.dilation, u.dilation]),
                ints("pads", &[v.before, v.after, u.before, u.after]),
                int("groups", groups),
            ],
        ))
    }

    fn shrink(&mut self, x: u32, ax: usize, from: i64, to: i64) -> u32 {
        let mut shape = self.b.shape(x);
        let (mut begin, mut end) = (vec![0; shape.len()], vec![-1; shape.len()]);
        set(&mut begin, ax, from);
        set(&mut end, ax, to);
        set(&mut shape, ax, to - from);
        let attrs = [ints("begin", &begin), ints("end", &end)];
        self.op(Opcode::SHRINK, &[x], "", &shape, attrs)
    }

    /// The `n` elements of an axis from `start` on, `step` apart. The axis
    /// must reach to start + n·step.
    fn take_strided(&mut self, x: u32, ax: usize, start: i64, n: i64, step: i64) -> u32 {
        let y = self.shrink(x, ax, start, start + n * step);
        if step == 1 {
            return y;
        }
        let mut shape = self.b.shape(y);
        set(&mut shape, ax, n);
        let mut split = shape.clone();
        split.insert((ax + 1).min(shape.len()), step);
        let y = self.reshape(y, "", &split);
        let y = self.shrink(y, ax + 1, 0, 1);
        self.reshape(y, "", &shape)
    }

    /// Pads the input, with stride-1 more at the end of each axis so that
    /// every strided view fits, and combines one view for each position of
    /// the kernel.
    pub(super) fn pool(&mut self, n: &Node<'a>, out: &str) -> Result<u32> {
        let max = n.op == "MaxPool";
        n.only(&[
            "auto_pad",
            "ceil_mode",
            "kernel_shape",
            "pads",
            "strides",
            if max {
                "dilations"
            } else {
                "count_include_pad"
            },
            if max { "storage_order" } else { "pads" },
        ])?;
        if n.int("storage_order", 0) != 0 {
            bail!(BadSource, "storage_order is not supported");
        }
        let x = self.input(n, 0)?;
        let shape = self.b.shape(x);
        let &[batch, channels, h, w] = &*shape else {
            bail!(BadSource, "only 2-D pooling is supported, not {shape:?}");
        };
        known(&[h, w], "an input")?;
        let [v, u] = slides(n, [h, w], None)?;
        if v.kernel * u.kernel > MAX_WINDOW.min(self.windows) {
            bail!(
                BadSource,
                "a pooling kernel of {}x{} is too large",
                v.kernel,
                u.kernel
            );
        }
        self.windows -= v.kernel * u.kernel;
        if v.out > MAX_OUTPUT || u.out > MAX_OUTPUT || v.out * u.out > MAX_OUTPUT {
            bail!(
                BadSource,
                "a pooling output of {}x{} is too large",
                v.out,
                u.out
            );
        }
        if n.int("ceil_mode", 0) != 0 {
            let whole = |s: &Slide| (s.size + s.before + s.after - s.extent()) % s.stride == 0;
            if !whole(&v) || !whole(&u) {
                bail!(
                    BadSource,
                    "ceil_mode with a partial window is not supported"
                );
            }
        }
        let (after_v, after_u) = (v.after + v.stride - 1, u.after + u.stride - 1);
        let mut padded = x;
        if [v.before, after_v, u.before, after_u] != [0; 4] {
            let (h, w) = (h + v.before + after_v, w + u.before + after_u);
            let pads = [0, 0, 0, 0, v.before, after_v, u.before, after_u];
            let value = if max { f64::NEG_INFINITY } else { 0.0 };
            padded = self.op(
                Opcode::PAD,
                &[x],
                &format!("{out}.padded"),
                &[batch, channels, h, w],
                [ints("pads", &pads), float("value", value)],
            );
        }
        let shape = [batch, channels, v.out, u.out];
        let combine = if max { Opcode::MAX } else { Opcode::ADD };
        let mut all = None;
        for i in 0..v.kernel {
            for j in 0..u.kernel {
                let y = self.take_strided(padded, 2, i * v.dilation, v.out, v.stride);
                let y = self.take_strided(y, 3, j * u.dilation, u.out, u.stride);
                all = Some(match all {
                    None => y,
                    Some(all) => self.op(combine, &[all, y], "", &shape, []),
                });
            }
        }
        let Some(all) = all else {
            bail!(BadSource, "an empty kernel");
        };
        if max {
            return Ok(self.reshape(all, out, &shape));
        }
        // The average is over the window, or over its elements that are not
        // padding.
        let area = v.kernel * u.kernel;
        let pads = v.before + v.after + u.before + u.after;
        let by = if n.int("count_include_pad", 0) != 0 || pads == 0 {
            self.scalar(1.0 / area as f64, 4)
        } else {
            if v.out * u.out * area > MAX_VISITS {
                bail!(BadSource, "the pooling windows are too many to count");
            }
            let mut inverse = Vec::with_capacity((v.out * u.out) as usize);
            for y in 0..v.out {
                for x in 0..u.out {
                    match v.inside(y) * u.inside(x) {
                        0 => bail!(BadSource, "a pooling window is all padding"),
                        count => inverse.push(1.0 / count as f64),
                    }
                }
            }
            let name = format!("{}.inv_count", n.base());
            self.computed(&name, ValueKind::Const, &[1, 1, v.out, u.out], &inverse)?
        };
        Ok(self.op(Opcode::MUL, &[all, by], out, &shape, []))
    }

    pub(super) fn global_pool(&mut self, n: &Node<'a>, out: &str) -> Result<u32> {
        n.only(&[])?;
        let x = self.input(n, 0)?;
        let shape = self.b.shape(x);
        let ([batch, channels, spatial @ ..], true) = (&*shape, shape.len() > 2) else {
            bail!(BadSource, "an input of {shape:?} has nothing to pool");
        };
        let count: f64 = known(spatial, "pooling")?
            .iter()
            .map(|d| *d as f64)
            .product();
        let mut reduced = vec![*batch, *channels];
        reduced.resize(shape.len(), 1);
        let axes: Vec<i64> = (2..shape.len() as i64).collect();
        let max = n.op == "GlobalMaxPool";
        let (mode, name) = match max {
            true => ("max", out.to_owned()),
            false => ("add", format!("{out}.sum")),
        };
        let attrs = [string("mode", mode), ints("axes", &axes)];
        let y = self.op(Opcode::REDUCE, &[x], &name, &reduced, attrs);
        if max {
            return Ok(y);
        }
        let by = self.scalar(1.0 / count, reduced.len());
        Ok(self.op(Opcode::MUL, &[y, by], out, &reduced, []))
    }
}
