//! The interpreter: models exported from PyTorch and ONNX against what those
//! compute, state and control flow, and graphs made to break it. The bits of
//! each composite are checked in composites.rs.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use common::graphs::{at, float, int, ints, named, string, sub, Build};
use common::{base64, Json};
use mim::graph::{AttrBuf, AttrValueBuf, CompositeBuf, Dim, Update};
use mim::interp::{supported, Program, Until};
use mim::kernels::eval_new;
use mim::{Code, DType, File, Opcode, SectionKind, Tensor, TensorRef, ValueKind, Writer};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

const F: DType = DType::F32;
const I: DType = DType::I64;

fn f32t(shape: &[usize], v: &[f32]) -> Tensor {
    let data = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let (dtype, shape) = (F, shape.to_vec());
    Tensor { dtype, shape, data }
}
fn i64t(shape: &[usize], v: &[i64]) -> Tensor {
    let data = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    let (dtype, shape) = (I, shape.to_vec());
    Tensor { dtype, shape, data }
}
fn boolt(v: bool) -> Tensor {
    Tensor {
        dtype: DType::BOOL,
        shape: vec![],
        data: vec![v.into()],
    }
}
fn f32s(t: TensorRef<'_>) -> Vec<f32> {
    assert_eq!(t.dtype, F);
    let four = |b: &[u8]| f32::from_le_bytes(b.try_into().unwrap());
    t.data.chunks(4).map(four).collect()
}
fn i64s(t: TensorRef<'_>) -> Vec<i64> {
    assert_eq!(t.dtype, I);
    let eight = |b: &[u8]| i64::from_le_bytes(b.try_into().unwrap());
    t.data.chunks(8).map(eight).collect()
}
fn owned(t: TensorRef<'_>) -> Tensor {
    Tensor {
        dtype: t.dtype,
        shape: t.shape.to_vec(),
        data: t.data.to_vec(),
    }
}

/// Runs a graph once.
fn once(b: &Build, feeds: &[(&str, &Tensor)]) -> mim::Result<Vec<Tensor>> {
    let bytes = b.try_bytes()?;
    let file = File::parse(&bytes)?;
    let program = Program::load(&file)?;
    let mut s = program.session()?;
    let feeds: Vec<_> = feeds.iter().map(|(n, t)| (*n, t.view())).collect();
    let out = s.run(&feeds)?;
    Ok(out.iter().map(|(_, t)| owned(t)).collect())
}

/// Calls one composite.
fn call(
    key: &str,
    attrs: Vec<AttrBuf>,
    inputs: &[&Tensor],
    outs: &[(DType, &[i64])],
) -> mim::Result<Vec<Tensor>> {
    let mut b = Build::new();
    let names: Vec<String> = (0..inputs.len()).map(|i| format!("in{i}")).collect();
    let ids: Vec<u32> = inputs
        .iter()
        .zip(&names)
        .map(|(t, n)| {
            let shape: Vec<i64> = t.shape.iter().map(|&d| d as i64).collect();
            b.input(0, n, t.dtype, &shape)
        })
        .collect();
    let out: Vec<u32> = outs.iter().map(|(d, s)| b.temp(*d, s)).collect();
    b.push(0, Opcode::CALL, &ids, &out, named(key, attrs));
    for (i, id) in out.iter().enumerate() {
        b.output(0, &format!("out{i}"), *id);
    }
    let feeds: Vec<_> = names
        .iter()
        .map(String::as_str)
        .zip(inputs.iter().copied())
        .collect();
    once(&b, &feeds)
}

/// Runs a model's recorded runs in one session, and compares the outputs
/// with the recorded ones, relative to the largest of each.
fn recorded(dir: &str, model: &str, runs: &Json, tolerance: f64) {
    let dir = format!("{}/../testdata/{dir}/", env!("CARGO_MANIFEST_DIR"));
    let bytes = mim::read(dir + model).unwrap();
    let file = File::parse(&bytes).unwrap();
    file.verify_hashes().unwrap();
    let program = Program::load(&file).unwrap();
    let mut s = program.session().unwrap();
    let tensors = |j: &Json| -> Vec<(String, Tensor)> {
        let Json::Obj(all) = j else { panic!() };
        let one = |(name, t): &(String, Json)| {
            let dtype = match t.get("dtype") {
                Json::Str(d) => DType::parse(d).unwrap(),
                _ => F,
            };
            let shape = t.get("shape").arr().iter().map(|d| d.u64() as usize);
            let t = Tensor {
                dtype,
                shape: shape.collect(),
                data: base64(t.get("data").str()),
            };
            t.view().check().unwrap();
            (name.clone(), t)
        };
        all.iter().map(one).collect()
    };
    assert!(!runs.arr().is_empty());
    for (i, run) in runs.arr().iter().enumerate() {
        let inputs = tensors(run.get("inputs"));
        let feeds: Vec<_> = inputs.iter().map(|(n, t)| (n.as_str(), t.view())).collect();
        let out = s.run(&feeds).unwrap();
        let want = tensors(run.get("outputs"));
        assert_eq!(out.len(), want.len());
        for (name, w) in &want {
            let got = out.get(name).unwrap();
            assert_eq!((got.dtype, got.shape), (w.dtype, &w.shape[..]));
            let (g, w) = (f32s(got), f32s(w.view()));
            let scale = w.iter().fold(1e-30, |m, v| f64::from(v.abs()).max(m));
            let diff = g
                .iter()
                .zip(&w)
                .map(|(g, w)| (f64::from(*g) - f64::from(*w)).abs())
                .fold(0.0, |m: f64, d| if d <= m { m } else { d });
            assert!(
                diff <= tolerance * scale,
                "{model} run {i}: {name} differs by {diff}, largest {scale}"
            );
        }
    }
}

fn expected(dir: &str) -> (Json, f64) {
    let path = format!(
        "{}/../testdata/{dir}/expected.json",
        env!("CARGO_MANIFEST_DIR")
    );
    let j = Json::parse(&std::fs::read_to_string(path).unwrap());
    let Json::Num(t) = j.get("tolerance") else {
        panic!()
    };
    let t = t.parse().unwrap();
    (j, t)
}

#[test]
fn pytorch_exports_match_pytorch() {
    let (j, tolerance) = expected("pytorch");
    assert_eq!(j.get("models").arr().len(), 5);
    for m in j.get("models").arr() {
        recorded("pytorch", m.get("mim").str(), m.get("runs"), tolerance);
    }
}

#[test]
fn onnx_import_matches_onnx_runtime() {
    let (j, tolerance) = expected("onnx");
    recorded("onnx", j.get("mim").str(), j.get("runs"), tolerance);
}

/// A cache of four rows, one written each run, and the sum of the result.
fn cache(zero_init: bool) -> Build {
    let mut b = Build::new();
    let cache = if zero_init {
        b.zeros("cache", F, &[1, 4, 2])
    } else {
        b.stored(
            "cache",
            ValueKind::Variable,
            f32t(&[1, 4, 2], &[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 100.0]),
        )
    };
    let pos = b.input(0, "pos", I, &[1]);
    let row = b.input(0, "row", F, &[1, 1, 2]);
    let new = b.op(
        0,
        Opcode::SCATTER,
        &[cache, pos, row],
        (F, &[1, 4, 2]),
        vec![int("axis", 1)],
    );
    let sum = b.op(
        0,
        Opcode::REDUCE,
        &[new],
        (F, &[1, 1, 1]),
        vec![string("mode", "add"), ints("axes", &[1, 2])],
    );
    b.output(0, "sum", sum);
    b.g.updates.push(Update {
        variable: cache,
        value: new,
    });
    b
}

#[test]
fn variables_carry_over_and_a_failed_run_changes_none() {
    for zero_init in [true, false] {
        let start = if zero_init { 0.0 } else { 100.0 };
        let bytes = cache(zero_init).bytes();
        let file = File::parse(&bytes).unwrap();
        let program = Program::load(&file).unwrap();
        let mut s = program.session().unwrap();
        for step in 0..3 {
            let v = step as f32 + 1.0;
            let (pos, row) = (i64t(&[1], &[step]), f32t(&[1, 1, 2], &[v, 10.0 * v]));
            let feeds = [("row", row.view()), ("pos", pos.view())];
            let out = s.run(&feeds).unwrap();
            let want = start + 11.0 * ((step + 1) * (step + 2) / 2) as f32;
            assert_eq!(f32s(out.get("sum").unwrap()), [want]);
            assert!(out.get("cache").is_none() && out.at(1).is_none());
        }
        let want = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 0.0, start];
        assert_eq!(f32s(s.variable("cache").unwrap()), want);
        let row = f32t(&[1, 1, 2], &[7.0, 7.0]);
        let wide = f32t(&[1, 2, 2], &[0.0; 4]);
        let pos = i64t(&[1], &[3]);
        let e = s.run(&[("pos", pos.view()), ("row", wide.view())]);
        assert_eq!(e.err().unwrap().code(), Code::InvalidOp);
        assert_eq!(f32s(s.variable("cache").unwrap()), want);
        // An index beyond the cache writes nothing.
        let pos = i64t(&[1], &[4]);
        s.run(&[("pos", pos.view()), ("row", row.view())]).unwrap();
        assert_eq!(f32s(s.variable("cache").unwrap()), want);
        // It still runs after them, and other sessions start afresh.
        let pos = i64t(&[1], &[3]);
        let out = s.run(&[("pos", pos.view()), ("row", row.view())]).unwrap();
        assert_eq!(f32s(out.at(0).unwrap()), [66.0 + 14.0]);
        let other = program.session().unwrap();
        assert_eq!(f32s(other.variable("cache").unwrap())[..7], [0.0; 7]);
        assert!(other.variable("pos").is_none());
    }
}

/// Two caches written at given rows, before a loop that may fail; with
/// `late`, their old values are read after that.
fn caches(late: bool) -> Build {
    let mut b = loops();
    let ops = b.g.subgraphs[0].ops.len();
    let pos = b.input(0, "pos", I, &[3]);
    let row = b.input(0, "rows", F, &[2, 3]);
    for name in ["c0", "c1"] {
        let start: Vec<f32> = (0..2000).map(|i| i as f32).collect();
        let c = b.stored(name, ValueKind::Variable, f32t(&[2, 1000], &start));
        let shape: (DType, &[i64]) = (F, &[2, 1000]);
        let new = b.op(0, Opcode::SCATTER, &[c, pos, row], shape, {
            vec![int("axis", 1)]
        });
        b.g.updates.push(Update {
            variable: c,
            value: new,
        });
        for (v, read) in [(new, true), (c, late)] {
            if read {
                let sum = vec![string("mode", "add"), ints("axes", &[0, 1])];
                let sum = b.op(0, Opcode::REDUCE, &[v], (F, &[1, 1]), sum);
                b.output(0, &format!("sum{v}"), sum);
            }
        }
    }
    b.g.subgraphs[0].ops.rotate_left(ops);
    b
}

#[test]
fn caches_change_in_place_and_back_when_a_run_fails() {
    for late in [false, true] {
        let bytes = caches(late).bytes();
        let file = File::parse(&bytes).unwrap();
        // Room for the caches, and none for copies of them.
        let bytes = if late { 1 << 20 } else { 16_000 };
        let load = || Program::load(&file).unwrap().max_iterations(5);
        let program = load().max_bytes(bytes);
        let mut s = program.session().unwrap();
        let mut want: Vec<f32> = (0..2000).map(|i| i as f32).collect();
        let no = boolt(false);
        // Rows repeat, and some are outside.
        for (run, pos) in [[1, 2, 3], [7, 7, 7], [999, 1000, -1], [2, 999, 2]]
            .iter()
            .enumerate()
        {
            let pos = i64t(&[3], pos);
            for n in [6, 5] {
                let v: Vec<f32> = (0..6).map(|i| (run * 100 + i) as f32).collect();
                let (row, n) = (f32t(&[2, 3], &v), i64t(&[], &[n]));
                let feeds = [
                    ("n", n.view()),
                    ("negate", no.view()),
                    ("pos", pos.view()),
                    ("rows", row.view()),
                ];
                let old: f32 = want.iter().sum();
                match s.run(&feeds) {
                    Err(e) => assert_eq!(e.code(), Code::OverBudget),
                    Ok(out) => {
                        for (i, p) in i64s(pos.view()).iter().enumerate() {
                            if (0..1000).contains(p) {
                                want[*p as usize] = v[i];
                                want[1000 + *p as usize] = v[3 + i];
                            }
                        }
                        let new = want.iter().sum();
                        let sums = if late { vec![new, old] } else { vec![new] };
                        let got: Vec<f32> = (1..out.len())
                            .map(|i| f32s(out.at(i).unwrap())[0])
                            .collect();
                        assert_eq!(got, sums.repeat(2));
                    }
                }
                for c in ["c0", "c1"] {
                    assert_eq!(f32s(s.variable(c).unwrap()), want, "run {run}");
                }
            }
        }
        if late {
            let program = load().max_bytes(16_000);
            let e = program.session().and_then(|mut s| {
                let (n, pos, row) = (
                    i64t(&[], &[1]),
                    i64t(&[3], &[0; 3]),
                    f32t(&[2, 3], &[0.0; 6]),
                );
                let feeds = [
                    ("n", n.view()),
                    ("negate", no.view()),
                    ("pos", pos.view()),
                    ("rows", row.view()),
                ];
                s.run(&feeds).map(|_| ())
            });
            assert_eq!(e.unwrap_err().code(), Code::OverBudget);
        }
    }
}

/// Two variables that take each other's value, and one that takes an input.
#[test]
fn updates_read_the_values_from_before_the_run() {
    let mut b = Build::new();
    let x = b.input(0, "x", F, &[2]);
    let v = [1.0, 2.0, 3.0].map(|v| f32t(&[2], &[v, v]));
    let [a, c, d] = v.map(|t| b.stored(&format!("v{}", t.data[2]), ValueKind::Variable, t));
    for (i, id) in [a, c, d].iter().enumerate() {
        b.g.values[*id as usize].name = format!("v{i}");
    }
    let sum = b.op(0, Opcode::ADD, &[a, x], (F, &[2]), vec![]);
    b.output(0, "sum", sum);
    b.g.updates = [(a, c), (c, a), (d, x)]
        .map(|(variable, value)| Update { variable, value })
        .to_vec();
    let bytes = b.bytes();
    let file = File::parse(&bytes).unwrap();
    let program = Program::load(&file).unwrap();
    let mut s = program.session().unwrap();
    for run in 0..4 {
        let x = f32t(&[2], &[10.0 + run as f32; 2]);
        let a = [1.0, 2.0][run % 2];
        let out = s.run(&[("x", x.view())]).unwrap();
        assert_eq!(f32s(out.at(0).unwrap()), [a + 10.0 + run as f32; 2]);
        let now = ["v0", "v1", "v2"].map(|n| f32s(s.variable(n).unwrap())[0]);
        assert_eq!(now, [3.0 - a, a, 10.0 + run as f32]);
    }
}

/// Sums 0..n-1 in a while loop, then picks the sum or its negation with an
/// if.
fn loops() -> Build {
    let mut b = Build::new();
    let [cond, body, then, other] = [(); 4].map(|()| b.subgraph());
    let n = b.input(0, "n", I, &[]);
    let neg = b.input(0, "negate", DType::BOOL, &[]);
    let s: (DType, &[i64]) = (I, &[]);
    let zero = b.op(0, Opcode::CONST, &[], s, vec![int("value", 0)]);
    let (i1, acc) = (b.temp(I, &[]), b.temp(I, &[]));
    b.push(
        0,
        Opcode::WHILE,
        &[zero, zero],
        &[i1, acc],
        vec![sub("cond", cond), sub("body", body)],
    );
    let picked = b.op(
        0,
        Opcode::IF,
        &[neg, acc],
        s,
        vec![sub("then", then), sub("else", other)],
    );
    b.output(0, "result", picked);
    let (i, _) = (b.input(cond, "", I, &[]), b.input(cond, "", I, &[]));
    let more = b.op(cond, Opcode::CMPLT, &[i, n], (DType::BOOL, &[]), vec![]);
    b.output(cond, "", more);
    let (i, acc) = (b.input(body, "", I, &[]), b.input(body, "", I, &[]));
    let one = b.op(body, Opcode::CONST, &[], s, vec![int("value", 1)]);
    let next = b.op(body, Opcode::ADD, &[i, one], s, vec![]);
    let sum = b.op(body, Opcode::ADD, &[acc, i], s, vec![]);
    b.output(body, "", next);
    b.output(body, "", sum);
    let x = b.input(then, "", I, &[]);
    let y = b.op(then, Opcode::NEG, &[x], s, vec![]);
    b.output(then, "", y);
    let x = b.input(other, "", I, &[]);
    b.output(other, "", x); // passed through
    b
}

#[test]
fn while_and_if() {
    let bytes = loops().bytes();
    let file = File::parse(&bytes).unwrap();
    let program = Program::load(&file).unwrap();
    let mut s = program.session().unwrap();
    for (n, negate, want) in [
        (10, false, 45),
        (10, true, -45),
        (0, false, 0),
        (1, true, 0),
        (1000, false, 499_500),
    ] {
        let (n, negate) = (i64t(&[], &[n]), boolt(negate));
        let feeds = [("n", n.view()), ("negate", negate.view())];
        assert_eq!(i64s(s.run(&feeds).unwrap().at(0).unwrap()), [want]);
    }

    let program = Program::load(&file).unwrap().max_iterations(5);
    let mut s = program.session().unwrap();
    let no = boolt(false);
    for (n, ok) in [(5, true), (6, false)] {
        let n = i64t(&[], &[n]);
        let r = s.run(&[("n", n.view()), ("negate", no.view())]);
        assert_eq!(r.err().map(|e| e.code()), (!ok).then_some(Code::OverBudget));
    }
}

#[test]
fn a_run_stops_when_told_to() {
    let bytes = loops().bytes();
    let file = File::parse(&bytes).unwrap();
    let program = Program::load(&file).unwrap().max_iterations(usize::MAX);
    let mut s = program.session().unwrap();
    let (n, no) = (i64t(&[], &[i64::MAX]), boolt(false));
    let feeds = [("n", n.view()), ("negate", no.view())];
    let start = Instant::now();
    let until = Until {
        deadline: Some(start + Duration::from_millis(20)),
        ..Until::default()
    };
    let e = s.run_until(&feeds, &until).err().unwrap();
    assert_eq!(e.code(), Code::Stopped);
    let stop = AtomicBool::new(false);
    std::thread::scope(|t| {
        t.spawn(|| {
            std::thread::sleep(Duration::from_millis(20));
            stop.store(true, Ordering::Relaxed);
        });
        let until = Until {
            stop: Some(&stop),
            ..Until::default()
        };
        let e = s.run_until(&feeds, &until).err().unwrap();
        assert_eq!(e.code(), Code::Stopped);
        assert_eq!(
            s.run_until(&feeds, &until).err().unwrap().code(),
            Code::Stopped
        );
    });
    assert!(start.elapsed() < Duration::from_secs(5));
    // A long single step stops too: a product of 3000x3000 matrices.
    let mut b = Build::new();
    let x = b.input(0, "x", F, &[3000, 3000]);
    let y = b.call(0, "matmul.v1", &[x, x], (F, &[3000, 3000]), vec![]);
    b.output(0, "y", y);
    let bytes = b.bytes();
    let file = File::parse(&bytes).unwrap();
    let program = Program::load(&file).unwrap();
    let mut s = program.session().unwrap();
    let x = Tensor::zeros(F, &[3000, 3000]).unwrap();
    let start = Instant::now();
    let until = Until {
        deadline: Some(start + Duration::from_millis(20)),
        ..Until::default()
    };
    let e = s.run_until(&[("x", x.view())], &until).err().unwrap();
    assert_eq!(e.code(), Code::Stopped);
    assert!(start.elapsed() < Duration::from_secs(2));
}

/// A loop whose state changes places, reads a value from outside and calls
/// a loop inside: (a, b) becomes (b, a + b + k) `n` times, k a sum of ones.
#[test]
fn loop_state_that_changes_places() {
    let mut b = Build::new();
    let [cond, body, cond2, body2] = [(); 4].map(|()| b.subgraph());
    let sh: (DType, &[i64]) = (I, &[2]);
    let n = b.input(0, "n", I, &[2]);
    let a = b.input(0, "a", I, &[2]);
    let zero = b.op(0, Opcode::CONST, &[], sh, vec![int("value", 0)]);
    let one = b.op(0, Opcode::CONST, &[], sh, vec![int("value", 1)]);
    let outs = [(); 4].map(|()| b.temp(I, &[2]));
    b.push(
        0,
        Opcode::WHILE,
        &[zero, a, a, a],
        &outs,
        vec![sub("cond", cond), sub("body", body)],
    );
    for (i, id) in outs.iter().enumerate() {
        b.output(0, &format!("o{i}"), *id);
    }
    let below = |b: &mut Build, sg: usize, i: u32, n: u32| {
        let lt = b.op(sg, Opcode::CMPLT, &[i, n], (DType::BOOL, &[2]), vec![]);
        let first = b.op(
            sg,
            Opcode::SHRINK,
            &[lt],
            (DType::BOOL, &[1]),
            vec![ints("begin", &[0]), ints("end", &[1])],
        );
        b.op(
            sg,
            Opcode::RESHAPE,
            &[first],
            (DType::BOOL, &[]),
            vec![ints("shape", &[])],
        )
    };
    let st = [(); 4].map(|()| b.input(cond, "", I, &[2]));
    let more = below(&mut b, cond, st[0], n);
    b.output(cond, "", more);
    let [i, x, y, keep] = [(); 4].map(|()| b.input(body, "", I, &[2]));
    let next = b.op(body, Opcode::ADD, &[i, one], sh, vec![]);
    // Inner: count up to 3 by ones.
    let (c, _k) = (b.temp(I, &[2]), ());
    b.push(
        body,
        Opcode::WHILE,
        &[zero],
        &[c],
        vec![sub("cond", cond2), sub("body", body2)],
    );
    let sum = b.op(body, Opcode::ADD, &[x, y], sh, vec![]);
    let sum = b.op(body, Opcode::ADD, &[sum, c], sh, vec![]);
    for id in [next, y, sum, keep] {
        b.output(body, "", id);
    }
    let c = b.input(cond2, "", I, &[2]);
    let three = b.op(cond2, Opcode::CONST, &[], sh, vec![int("value", 3)]);
    let more = below(&mut b, cond2, c, three);
    b.output(cond2, "", more);
    let c = b.input(body2, "", I, &[2]);
    let next = b.op(body2, Opcode::ADD, &[c, one], sh, vec![]);
    b.output(body2, "", next);

    let bytes = b.bytes();
    let file = File::parse(&bytes).unwrap();
    let program = Program::load(&file).unwrap();
    let mut s = program.session().unwrap();
    let start = i64t(&[2], &[1, 5]);
    for n in [0i64, 1, 2, 7, 8, 0] {
        let lim = i64t(&[2], &[n, 0]);
        let out = s.run(&[("n", lim.view()), ("a", start.view())]).unwrap();
        let mut want = [[1i64, 5], [1, 5]];
        for _ in 0..n {
            let sum = [0, 1].map(|i| want[0][i] + want[1][i] + 3);
            want = [want[1], sum];
        }
        let got: Vec<_> = out.iter().map(|(_, t)| i64s(t)).collect();
        let want = [[n, n], want[0], want[1], [1, 5]];
        assert_eq!(got, want, "n = {n}");
    }
}

#[test]
fn a_models_own_composite() {
    let mut b = Build::new();
    let body = b.subgraph();
    let x = b.input(0, "x", F, &[3]);
    let y = b.call(0, "acme/double.v2", &[x], (F, &[3]), vec![]);
    let y = b.call(0, "acme/double.v2", &[y], (F, &[3]), vec![]);
    b.output(0, "y", y);
    let cx = b.input(body, "", F, &[3]);
    let cy = b.op(body, Opcode::ADD, &[cx, cx], (F, &[3]), vec![]);
    b.output(body, "", cy);
    b.g.composites.push(CompositeBuf {
        name: "acme/double".into(),
        version: 2,
        subgraph: body as u32,
    });
    let out = once(&b, &[("x", &f32t(&[3], &[1.0, -2.0, 3.5]))]).unwrap();
    assert_eq!(f32s(out[0].view()), [4.0, -8.0, 14.0]);
}

#[test]
fn symbolic_sizes_are_bound_and_checked() {
    let mut b = Build::new();
    let n = b.sym("batch", 16);
    let x = b.input(0, "x", F, &[n, 3]);
    let z = b.input(0, "z", F, &[n]);
    let w = b.stored(
        "w",
        ValueKind::Weight,
        f32t(&[2, 3], &[0.5, -1.0, 2.0, 1.5, 0.25, -0.75]),
    );
    let h = b.call(0, "linear.v1", &[x, w], (F, &[n, 2]), vec![]);
    b.output(0, "h", h);
    let z = b.op(0, Opcode::NEG, &[z], (F, &[n]), vec![]);
    b.output(0, "z2", z);
    let bytes = b.bytes();
    let file = File::parse(&bytes).unwrap();
    let program = Program::load(&file).unwrap();
    // Threads share the program and make its plans at once.
    std::thread::scope(|t| {
        for _ in 0..4 {
            t.spawn(|| {
                let mut s = program.session().unwrap();
                for n in (0..=16usize).chain([3, 16, 1]) {
                    let x = f32t(&[n, 3], &[[1.0f32, 2.0, 3.0]; 16].concat()[..3 * n]);
                    let z = f32t(&[n], &vec![2.0; n]);
                    let out = s.run(&[("x", x.view()), ("z", z.view())]).unwrap();
                    assert_eq!(out.get("h").unwrap().shape, [n, 2]);
                    let want = [4.5f32, -0.25].repeat(n);
                    assert_eq!(f32s(out.get("h").unwrap()), want);
                    assert_eq!(f32s(out.get("z2").unwrap()), vec![-2.0; n]);
                }
            });
        }
    });
    let mut s = program.session().unwrap();
    let t = |n: usize| f32t(&[n, 3], &vec![0.0; 3 * n]);
    let v = |n: usize| f32t(&[n], &vec![0.0; n]);
    let mut refused = |why: &str, feeds: &[(&str, &Tensor)]| {
        let feeds: Vec<_> = feeds.iter().map(|(n, t)| (*n, t.view())).collect();
        let e = s.run(&feeds).expect_err(why);
        assert_eq!(e.code(), Code::InvalidOp, "{why}: {e}");
    };
    refused("above the bound", &[("x", &t(17)), ("z", &v(17))]);
    refused("sizes that differ", &[("x", &t(2)), ("z", &v(3))]);
    refused("missing input", &[("x", &t(2))]);
    refused("extra input", &[("x", &t(2)), ("z", &v(2)), ("q", &v(2))]);
    refused("given twice", &[("x", &t(2)), ("z", &v(2)), ("x", &t(2))]);
    refused("wrong rank", &[("x", &v(2)), ("z", &v(2))]);
    refused("wrong dtype", &[("x", &t(2)), ("z", &i64t(&[2], &[0, 0]))]);
}

#[test]
fn unknown_operations_are_refused() {
    let x = f32t(&[2], &[1.0, 2.0]);
    let one = |key: &str, attrs| call(key, attrs, &[&x], &[(F, &[2])]);
    assert!(one("silu.v1", vec![]).is_ok());
    for (key, attrs) in [
        ("softplus.v1", vec![]),
        ("silu.v2", vec![]),
        ("silu.v1", vec![int("axis", 0)]),
        ("softmax.v1", vec![int("axis", 1)]),
        ("softmax.v1", vec![string("axis", "0")]),
        ("top_k.v1", vec![]),
        ("top_k.v1", vec![int("k", 3)]),
        ("rope.v1", vec![float("freq_scale", 0.5)]),
    ] {
        let e = one(key, attrs).unwrap_err();
        assert!(
            matches!(e.code(), Code::InvalidOp | Code::BadGraph),
            "{key}: {e}"
        );
        assert!(
            e.to_string().contains(key.split('.').next().unwrap()),
            "{e}"
        );
    }
}

#[test]
fn memory_is_bounded_before_it_is_taken() {
    let over = |b: &Build, max: usize, feeds: &[(&str, &Tensor)]| -> Option<Code> {
        let bytes = b.bytes();
        let file = File::parse(&bytes).unwrap();
        let program = Program::load(&file).unwrap().max_bytes(max);
        let mut s = match program.session() {
            Ok(s) => s,
            Err(e) => return Some(e.code()),
        };
        let feeds: Vec<_> = feeds.iter().map(|(n, t)| (*n, t.view())).collect();
        let e = s.run(&feeds).err().map(|e| e.code());
        e
    };
    let default = mim::interp::DEFAULT_MAX_BYTES;
    let variable = |n: i64| {
        let mut b = Build::new();
        let v = b.zeros("v", F, &[n]);
        let y = b.op(0, Opcode::EXPAND, &[v], (F, &[n]), vec![]);
        b.output(0, "y", y);
        b
    };
    assert_eq!(
        over(&variable(1 << 31), default, &[]),
        Some(Code::OverBudget)
    );
    assert_eq!(over(&variable(256), 1023, &[]), Some(Code::OverBudget));
    assert_eq!(over(&variable(256), 1024, &[]), None);

    let mut b = Build::new();
    let x = b.input(0, "x", F, &[1]);
    let y = b.op(0, Opcode::EXPAND, &[x], (F, &[1 << 31]), vec![]);
    b.output(0, "y", y);
    let x = f32t(&[1], &[1.0]);
    assert_eq!(over(&b, default, &[("x", &x)]), Some(Code::OverBudget));

    // Two outputs of 1 KiB, and two values in turn that share memory.
    let mut b = Build::new();
    let x = b.input(0, "x", F, &[256]);
    let s: (DType, &[i64]) = (F, &[256]);
    let a = b.op(0, Opcode::ADD, &[x, x], s, vec![]);
    let mut c = a;
    for _ in 0..9 {
        c = b.op(0, Opcode::ADD, &[c, a], s, vec![]);
    }
    b.output(0, "a", a);
    b.output(0, "c", c);
    let x = f32t(&[256], &[1.0; 256]);
    assert_eq!(over(&b, 1 << 11, &[("x", &x)]), Some(Code::OverBudget));
    assert_eq!(over(&b, 3 << 10, &[("x", &x)]), None);

    let mut b = Build::new();
    b.zeros("v", F, &[1 << 30, 1 << 40]);
    let bytes = b.try_bytes().unwrap();
    let file = File::parse(&bytes).unwrap();
    assert!(Program::load(&file).is_err() || file.graph().is_err());
}

#[test]
fn rope_turns_pairs() {
    let x = f32t(&[1, 1, 1, 4], &[1.0, 2.0, 3.0, 4.0]);
    let pos = i64t(&[1, 1], &[3]);
    let factors = f32t(&[2], &[2.0, 4.0]);
    let turn = |a: f64, b: f64, w: f64, by: f64| {
        let (s, c) = w.sin_cos();
        [by * (a * c - b * s), by * (b * c + a * s)]
    };
    let out: (DType, &[i64]) = (F, &[1, 1, 1, 4]);
    let theta = float("theta", 100.0);
    let run =
        |key, attrs, inputs: &[&Tensor]| f32s(call(key, attrs, inputs, &[out]).unwrap()[0].view());
    let close = |got: Vec<f32>, want: [f64; 4]| {
        for (g, w) in got.iter().zip(want) {
            assert!((f64::from(*g) - w).abs() < 1e-5, "{got:?}, want {want:?}");
        }
    };
    let (p, q) = (turn(1.0, 3.0, 3.0, 1.0), turn(2.0, 4.0, 0.3, 1.0));
    close(
        run("rope.v1", vec![theta.clone()], &[&x, &pos]),
        [p[0], q[0], p[1], q[1]],
    );
    let (p, q) = (turn(1.0, 2.0, 3.0, 1.0), turn(3.0, 4.0, 0.3, 1.0));
    close(
        run(
            "rope.v1",
            vec![theta.clone(), int("interleaved", 1)],
            &[&x, &pos],
        ),
        [p[0], p[1], q[0], q[1]],
    );
    let (p, q) = (turn(1.0, 3.0, 0.75, 1.5), turn(2.0, 4.0, 0.0375, 1.5));
    let v2 = vec![theta, float("freq_scale", 0.5), float("attn_factor", 1.5)];
    close(
        run("rope.v2", v2.clone(), &[&x, &pos, &factors]),
        [p[0], q[0], p[1], q[1]],
    );
    let three = f32t(&[3], &[1.0; 3]);
    assert!(call("rope.v2", v2, &[&x, &pos, &three], &[out]).is_err());
}

/// The order top_k and argsort define: NaN above all, -0 equal to 0, ties by
/// position.
#[test]
fn sorting_order() {
    let nan = f32::NAN;
    let x = f32t(&[1, 7], &[1.0, nan, -0.0, 3.0, 0.0, f32::NEG_INFINITY, 3.0]);
    let top = |k: i64, largest| {
        let attrs = vec![int("k", k), int("largest", largest)];
        let out = call("top_k.v1", attrs, &[&x], &[(F, &[1, k]), (I, &[1, k])]).unwrap();
        (f32s(out[0].view()), i64s(out[1].view()))
    };
    let (v, i) = top(4, 1);
    assert!(v[0].is_nan() && v[1..] == [3.0, 3.0, 1.0]);
    assert_eq!(i, [1, 3, 6, 0]);
    assert_eq!(top(3, 0).1, [5, 2, 4]);
    let sorted = |x: &Tensor, attrs| {
        let shape: Vec<i64> = x.shape.iter().map(|&d| d as i64).collect();
        i64s(call("argsort.v1", attrs, &[x], &[(I, &shape)]).unwrap()[0].view())
    };
    let down = vec![int("descending", 1)];
    assert_eq!(sorted(&x, down), [1, 3, 6, 0, 2, 4, 5]);
    assert_eq!(sorted(&x, vec![]), [5, 2, 4, 0, 3, 6, 1]);
    let ints = |dtype, data: &[u8]| Tensor {
        dtype,
        shape: vec![3],
        data: data.to_vec(),
    };
    let u = [[255u8; 8], [0; 8], [255; 8]].concat();
    assert_eq!(sorted(&ints(DType::U64, &u), vec![]), [1, 0, 2]);
    assert_eq!(sorted(&ints(DType::I8, &[255, 5, 128]), vec![]), [2, 0, 1]);
    let x = f32t(&[3, 2], &[1.0, 6.0, 5.0, 2.0, 3.0, 4.0]);
    assert_eq!(sorted(&x, vec![int("axis", 0)]), [0, 1, 2, 2, 1, 0]);
}

/// The composites that `composites.rs` has no digests for, against f64 arithmetic
/// within the bounds of spec/stdlib.md.
#[test]
fn composites_only_here_keep_their_bounds() {
    let u = 2f64.powi(-24);
    let v: Vec<f32> = (0..64).map(|i| 0.37 * (i as f32 + 1.0).powf(1.7)).collect();
    let x = f32t(&[4, 16], &v);
    let out: (DType, &[i64]) = (F, &[4, 16]);
    let run = |key, attrs, out| f32s(call(key, attrs, &[&x], &[out]).unwrap()[0].view());
    let check = |got: Vec<f32>, want: &dyn Fn(usize) -> (f64, f64)| {
        for (i, g) in got.iter().enumerate() {
            let (w, bound) = want(i);
            assert!((f64::from(*g) - w).abs() <= bound, "[{i}] {g}, want {w}");
        }
    };
    let at = |i: usize| f64::from(v[i]);
    check(run("log.v1", vec![], out), &|i| {
        (at(i).ln(), 16.0 * u * at(i).ln().abs())
    });
    check(run("rsqrt.v1", vec![], out), &|i| {
        let w = 1.0 / at(i).sqrt();
        (w, 6.0 * u * w)
    });
    check(run("log_softmax.v1", vec![], out), &|i| {
        let row: Vec<f64> = (0..16).map(|j| at(i / 16 * 16 + j)).collect();
        let m = row.iter().fold(f64::MIN, |m, v| m.max(*v));
        let sum: f64 = row.iter().map(|v| (v - m).exp()).sum();
        let d = at(i) - m;
        (d - sum.ln(), 56.0 * u + 2.0 * u * d.abs())
    });
    for correction in [0, 1] {
        let attrs = vec![ints("axes", &[1]), int("correction", correction)];
        check(run("variance.v1", attrs, (F, &[4, 1])), &|i| {
            let row: Vec<f64> = (0..16).map(|j| at(i * 16 + j)).collect();
            let mean = row.iter().sum::<f64>() / 16.0;
            let sq: f64 = row.iter().map(|v| (v - mean).powi(2)).sum();
            let ms = row.iter().map(|v| v * v).sum::<f64>() / 16.0;
            (sq / (16 - correction) as f64, 64.0 * u * ms)
        });
    }
}

struct Rand(u64);

impl Rand {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() >> 20) as usize % n
    }
}

/// Random graphs of many ops give what running each op alone gives, so no
/// value is overwritten while it is needed.
#[test]
fn whole_graphs_match_their_ops_one_by_one() {
    let mut r = Rand(0x2545_F491_4F6C_DD1D);
    for round in 0..300 {
        let mut b = Build::new();
        // Values of the graph so far, as (id, tensor).
        let mut vals: Vec<(u32, Tensor)> = vec![];
        let mut feeds = vec![];
        for i in 0..1 + r.below(3) {
            let v: Vec<f32> = (0..12)
                .map(|_| r.below(4096) as f32 / 512.0 - 4.0)
                .collect();
            let t = f32t(&[3, 4], &v);
            let id = match r.below(3) {
                0 => b.stored(&format!("w{i}"), ValueKind::Weight, t.clone()),
                1 => b.stored(&format!("v{i}"), ValueKind::Variable, t.clone()),
                _ => {
                    feeds.push((format!("x{i}"), t.clone()));
                    b.input(0, &format!("x{i}"), F, &[3, 4])
                }
            };
            vals.push((id, t));
        }
        for _ in 0..1 + r.below(25) {
            let (xi, x) = vals[r.below(vals.len())].clone();
            let same: Vec<_> = vals.iter().filter(|v| v.1.shape == x.shape).collect();
            let (yi, y) = same[r.below(same.len())].clone();
            let shape: Vec<i64> = x.shape.iter().map(|&d| d as i64).collect();
            let turned = [shape[1], shape[0]];
            let perm = [1i64, 0];
            let (key, op, ids, ins, out, attrs) = match r.below(11) {
                0 => ("", Opcode::ADD, vec![xi, yi], vec![x, y], shape, vec![]),
                1 => ("", Opcode::MUL, vec![xi, yi], vec![x, y], shape, vec![]),
                2 => ("", Opcode::MAX, vec![xi, yi], vec![x, y], shape, vec![]),
                3 => ("", Opcode::NEG, vec![xi], vec![x], shape, vec![]),
                4 => {
                    let a = vec![ints("perm", &perm)];
                    ("", Opcode::PERMUTE, vec![xi], vec![x], turned.to_vec(), a)
                }
                5 | 6 => {
                    let a = vec![ints("shape", &turned)];
                    ("", Opcode::RESHAPE, vec![xi], vec![x], turned.to_vec(), a)
                }
                7 => ("silu.v1", Opcode::CALL, vec![xi], vec![x], shape, vec![]),
                8 => ("softmax.v1", Opcode::CALL, vec![xi], vec![x], shape, vec![]),
                9 => (
                    "rms_norm.v1",
                    Opcode::CALL,
                    vec![xi],
                    vec![x],
                    shape,
                    vec![],
                ),
                _ => {
                    // x times a transposed y, back to a value of its shape.
                    let Some((zi, z)) = vals
                        .iter()
                        .find(|v| v.1.shape[0] == x.shape[1] && v.1.shape[1] == x.shape[1])
                        .cloned()
                    else {
                        let n = shape[1];
                        let a = vec![];
                        let id = b.call(0, "matmul.v1", &[xi, xi], (F, &[n, n]), a);
                        // Only when x is square is that a product.
                        if shape[0] != n {
                            b.g.subgraphs[0].ops.pop();
                            b.g.values.pop();
                            continue;
                        }
                        let t = call("matmul.v1", vec![], &[&x, &x], &[(F, &[n, n])]);
                        vals.push((id, t.unwrap().remove(0)));
                        continue;
                    };
                    let ids = vec![xi, zi];
                    ("matmul.v1", Opcode::CALL, ids, vec![x, z], shape, vec![])
                }
            };
            let ins: Vec<&Tensor> = ins.iter().collect();
            let (id, t) = if key.is_empty() {
                let views: Vec<_> = ins.iter().map(|t| t.view()).collect();
                let l: Vec<u8> = match attrs.first().map(|a: &AttrBuf| &a.value) {
                    Some(AttrValueBuf::Ints(v)) => v.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    _ => vec![],
                };
                let a = attrs.first().map(|a| mim::graph::Attr {
                    key: &a.key,
                    value: mim::AttrValue::Ints(mim::graph::Ints::from_le_bytes(&l)),
                });
                let usize_out: Vec<usize> = out.iter().map(|&d| d as usize).collect();
                let t = eval_new(op, a, &views, F, &usize_out).unwrap();
                (b.op(0, op, &ids, (F, &out), attrs.clone()), t)
            } else {
                let t = call(key, attrs.clone(), &ins, &[(F, &out)])
                    .unwrap()
                    .remove(0);
                (b.call(0, key, &ids, (F, &out), attrs), t)
            };
            vals.push((id, t));
        }
        let mut want = vec![];
        for (id, t) in &vals {
            let made = b.g.values[*id as usize].kind == ValueKind::Intermediate;
            if made && r.below(4) == 0 {
                b.output(0, &format!("y{id}"), *id);
                want.push(t);
            }
        }
        let bytes = b.bytes();
        let file = File::parse(&bytes).unwrap();
        let program = Program::load(&file).unwrap();
        let mut s = program.session().unwrap();
        let feeds: Vec<_> = feeds.iter().map(|(n, t)| (n.as_str(), t.view())).collect();
        for _ in 0..2 {
            let out = s.run(&feeds).unwrap();
            assert_eq!(out.len(), want.len());
            for ((name, got), want) in out.iter().zip(&want) {
                assert_eq!(got.shape, want.shape);
                assert!(got.data == want.data, "round {round}: {name} differs");
            }
        }
    }
}

/// Every op without inputs, and with only one: an error, or a result, but no
/// panic.
#[test]
fn ops_without_inputs_do_no_harm() {
    let mut keys: Vec<Vec<AttrBuf>> = vec![vec![]];
    keys.extend(supported().iter().map(|key| named(key, vec![])));
    let mut refused = 0;
    for code in 1..=Opcode::CALL.0 {
        for attrs in &keys[usize::from(code == Opcode::CALL.0)..] {
            for shape in [&[][..], &[0], &[2, 3], &[1, 2, 4, 4]] {
                for given in [0, 1] {
                    let mut b = Build::new();
                    let x = b.input(0, "x", F, shape);
                    let inputs = &[x][..given];
                    let out = b.op(0, Opcode(code), inputs, (F, shape), attrs.clone());
                    b.output(0, "y", out);
                    let Ok(bytes) = b.try_bytes() else { continue };
                    let done = run_any(&bytes, false);
                    assert_eq!(run_any(&bytes, true).is_ok(), done.is_ok());
                    refused += usize::from(done.is_err());
                }
            }
            if code != Opcode::CALL.0 {
                break;
            }
        }
    }
    assert!(refused > 200, "{refused}");
}

/// Damages the graphs of real models, and runs what still loads: it may
/// fail, but not panic, hang or take memory beyond its budget.
#[test]
fn damaged_graphs_do_no_harm() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/");
    let models = [
        "pytorch/tiny-cnn.mim",
        "pytorch/tiny-llama-kv.mim",
        "pytorch/tiny-gpt.mim",
        "pytorch/audio.mim",
        "onnx/tiny-cnn.mim",
    ];
    let mut files: Vec<Vec<u8>> = models
        .iter()
        .map(|m| mim::read(format!("{root}{m}")).unwrap())
        .collect();
    files.push(loops().bytes());
    let (times, other) = common::fuzz();
    let mut r = Rand(0x9E37_79B9_7F4A_7C15 ^ other);
    let (mut ran, mut failed) = (0, HashMap::new());
    for bytes in &files {
        let file = File::parse(bytes).unwrap();
        let graph = file.graph().unwrap().to_buf();
        for _ in 0..400 * times {
            let mut g = graph.clone();
            for _ in 0..1 + r.below(3) {
                damage(&mut g, &mut r);
            }
            let Ok(section) = g.encode() else { continue };
            let mut w = Writer::new();
            let tensors: Vec<_> = file.tensors().collect();
            let dims: Vec<Vec<u64>> = tensors.iter().map(|t| t.shape.dims().to_vec()).collect();
            for (t, d) in tensors.iter().zip(&dims) {
                w.add_tensor(t.name, t.dtype, d, file.tensor_data(t))
                    .unwrap();
            }
            w.add_section(SectionKind::GRAPH, true, &section).unwrap();
            let damaged = w.to_vec().unwrap();
            // Fast paths take any graph that the canonical bodies do.
            let done = run_any(&damaged, false);
            let fast = run_any(&damaged, true);
            assert_eq!(fast.is_ok(), done.is_ok(), "{done:?} but {fast:?}");
            let e = match done {
                Ok(()) => {
                    ran += 1;
                    continue;
                }
                Err(e) => e,
            };
            *failed.entry(e.code()).or_insert(0) += 1;
        }
    }
    assert!(ran > 50, "only {ran} ran");
    assert!(failed.len() > 2, "{failed:?}");
}

fn run_any(bytes: &[u8], fast: bool) -> mim::Result<()> {
    let file = File::parse(bytes)?;
    let program = Program::load(&file)?
        .max_bytes(64 << 20)
        .max_iterations(100)
        .fast_paths(fast);
    let mut s = program.session()?;
    let g = program.graph();
    let mut feeds = vec![];
    for id in g.main().unwrap().inputs().iter() {
        let v = g.value(id as usize).unwrap();
        let shape: Vec<usize> = v
            .shape
            .dims()
            .map(|d| usize::try_from(d.0).unwrap_or(2).min(1 << 12))
            .collect();
        if mim::tensor_size(v.dtype, &shape)? > 1 << 24 {
            return Ok(());
        }
        feeds.push((v.name, Tensor::zeros(v.dtype, &shape)?));
    }
    let feeds: Vec<_> = feeds.iter().map(|(n, t)| (*n, t.view())).collect();
    let start = Instant::now();
    let until = Until {
        deadline: Some(start + Duration::from_millis(200)),
        ..Until::default()
    };
    let done = s.run_until(&feeds, &until).map(|_| ());
    assert!(start.elapsed() < Duration::from_secs(10), "it ran on");
    done
}

fn damage(g: &mut mim::GraphBuf, r: &mut Rand) {
    let sizes = [-2, -1, 0, 1, 2, 3, 5, 64, 1 << 31, i64::MAX, i64::MIN];
    let size = sizes[r.below(sizes.len())];
    let values = g.values.len();
    let sg = r.below(g.subgraphs.len());
    let sg = &mut g.subgraphs[sg];
    if r.below(3) == 0 || sg.ops.is_empty() {
        let v = &mut g.values[r.below(values)];
        match r.below(3) {
            0 if !v.shape.is_empty() => {
                let i = r.below(v.shape.len());
                v.shape[i] = Dim(size);
            }
            1 => v.shape.push(Dim(size)),
            _ => v.dtype = [DType::F16, I, DType::BOOL, DType::Q8_0, DType::F64][r.below(5)],
        }
        return;
    }
    let at_op = r.below(sg.ops.len());
    let op = &mut sg.ops[at_op];
    match r.below(6) {
        0 if !op.inputs.is_empty() => {
            let i = r.below(op.inputs.len());
            op.inputs[i] = r.below(values) as u32;
        }
        1 => drop(op.inputs.pop()),
        2 => op.inputs.push(r.below(values) as u32),
        3 => {
            let names = supported();
            let key = names[r.below(names.len())];
            op.opcode = Opcode::CALL;
            op.attrs.retain(|a| a.key != "name" && a.key != "version");
            op.attrs.extend(named(key, vec![]));
        }
        4 => op.opcode = Opcode(1 + r.below(34) as u16),
        _ => {
            if op.attrs.is_empty() {
                op.attrs.push(at("axis", AttrValueBuf::Int(size)));
                return;
            }
            let i = r.below(op.attrs.len());
            match &mut op.attrs[i].value {
                AttrValueBuf::Int(v) => *v = size,
                AttrValueBuf::Ints(v) if !v.is_empty() => {
                    let i = r.below(v.len());
                    v[i] = size;
                }
                AttrValueBuf::Float(v) => *v = f64::NAN,
                _ => drop(op.attrs.remove(i)),
            }
        }
    }
}
