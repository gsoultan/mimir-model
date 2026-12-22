//! Times one primitive over 1024x1024 elements, on one thread. The Go side
//! is `go test -bench Primitives -run xxx ./interp`.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use mim::graph::{Attr, AttrValue, Ints, Opcode};
use mim::kernels::{eval, num_inputs};
use mim::{DType, Tensor};
use std::hint::black_box;
use std::time::Instant;

fn time(name: &str, mut f: impl FnMut()) {
    // Calibrate to about 0.3 s, then take the best of 5 runs.
    let mut iters = 1u64;
    loop {
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        if t.elapsed().as_millis() >= 100 || iters >= 1 << 30 {
            break;
        }
        iters *= 2;
    }
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let t = Instant::now();
        for _ in 0..iters {
            f();
        }
        best = best.min(t.elapsed().as_nanos() as f64 / iters as f64);
    }
    println!("{name:<28} {best:>12.1} ns/op");
}

const N: usize = 1024;

fn operand(dt: DType, i: usize) -> Tensor {
    let mut f = Tensor::zeros(DType::F64, &[N, N]).unwrap();
    let scale = if dt == DType::I32 { 1.0 } else { 0.125 };
    for (k, b) in f.data.chunks_mut(8).enumerate() {
        let v = ((k * 7 + i) % 1000 + 1) as f64 * scale;
        b.copy_from_slice(&v.to_le_bytes());
    }
    let mut t = Tensor::zeros(dt, &[N, N]).unwrap();
    eval(Opcode::CAST, [to(dt)], &[f.view()], &mut t.view_mut()).unwrap();
    t
}

fn to(dt: DType) -> Attr<'static> {
    Attr {
        key: "to",
        value: AttrValue::DType(dt),
    }
}

fn main() {
    let (zero, one, swap) = (
        0i64.to_le_bytes(),
        1i64.to_le_bytes(),
        (1i128).to_le_bytes(), // [1, 0]
    );
    let ints = |key, b| Attr {
        key,
        value: AttrValue::Ints(Ints::from_le_bytes(b)),
    };
    let mode = Attr {
        key: "mode",
        value: AttrValue::String("add"),
    };
    use DType as D;
    use Opcode as O;
    let all = [N, N];
    #[allow(clippy::type_complexity)]
    let cases: &[(&str, O, D, D, [usize; 2], &[Attr])] = &[
        ("add/f32", O::ADD, D::F32, D::F32, all, &[]),
        ("mul/bf16", O::MUL, D::BF16, D::BF16, all, &[]),
        ("add/i32", O::ADD, D::I32, D::I32, all, &[]),
        ("cmplt/f32", O::CMPLT, D::F32, D::BOOL, all, &[]),
        ("sqrt/f32", O::SQRT, D::F32, D::F32, all, &[]),
        ("exp2/f32", O::EXP2, D::F32, D::F32, all, &[]),
        ("sin/f32", O::SIN, D::F32, D::F32, all, &[]),
        (
            "cast/f32/bf16",
            O::CAST,
            D::F32,
            D::BF16,
            all,
            &[to(D::BF16)],
        ),
        ("cast/i32/f32", O::CAST, D::I32, D::F32, all, &[to(D::F32)]),
        (
            "permute/f32",
            O::PERMUTE,
            D::F32,
            D::F32,
            all,
            &[ints("perm", &swap)],
        ),
        (
            "reduce/rows/f32",
            O::REDUCE,
            D::F32,
            D::F32,
            [N, 1],
            &[mode, ints("axes", &one)],
        ),
        (
            "reduce/cols/f32",
            O::REDUCE,
            D::F32,
            D::F32,
            [1, N],
            &[mode, ints("axes", &zero)],
        ),
    ];
    for &(name, op, dt, out, shape, attrs) in cases {
        let operands: Vec<Tensor> = (0..num_inputs(op).unwrap())
            .map(|i| operand(dt, i))
            .collect();
        let views: Vec<_> = operands.iter().map(|t| t.view()).collect();
        let mut y = Tensor::zeros(out, &shape).unwrap();
        time(name, || {
            eval(
                op,
                attrs.iter().copied(),
                black_box(&views),
                &mut y.view_mut(),
            )
            .unwrap();
            black_box(&y);
        });
    }
}
