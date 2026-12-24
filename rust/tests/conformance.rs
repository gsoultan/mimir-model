//! Runs the kernels against the conformance corpus (spec/conformance.md),
//! whose expected results come from an oracle that shares no code with
//! either the Go or the Rust kernels.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use common::graphs::Build;
use common::Json;
use mim::graph::{Attr, AttrBuf, AttrValue, AttrValueBuf, Ints, Opcode};
use mim::interp::Program;
use mim::kernels::{eval, num_inputs};
use mim::{DType, File, Tensor, TensorMut, TensorRef, ValueKind};
use std::path::PathBuf;

fn unhex(s: &str) -> Vec<u8> {
    let d = |c: u8| (c as char).to_digit(16).unwrap() as u8;
    s.as_bytes()
        .chunks(2)
        .map(|p| d(p[0]) << 4 | d(p[1]))
        .collect()
}

fn tensor(j: &Json) -> Tensor {
    let t = Tensor {
        dtype: DType::parse(j.get("dtype").str()).unwrap(),
        shape: j
            .get("shape")
            .arr()
            .iter()
            .map(|d| d.u64() as usize)
            .collect(),
        data: unhex(j.get("data").str()),
    };
    t.view().check().unwrap();
    t
}

fn is_float(dt: DType) -> bool {
    matches!(
        dt,
        DType::F64 | DType::F32 | DType::F16 | DType::BF16 | DType::F8_E4M3 | DType::F8_E5M2
    )
}

fn decode(dt: DType, b: &[u8]) -> f64 {
    let half = || u16::from_le_bytes(b.try_into().unwrap());
    match dt {
        DType::F64 => f64::from_le_bytes(b.try_into().unwrap()),
        DType::F32 => f32::from_le_bytes(b.try_into().unwrap()).into(),
        DType::F16 => mim::f16_to_f32(half()).into(),
        DType::BF16 => mim::bf16_to_f32(half()).into(),
        DType::F8_E4M3 => mim::f8_e4m3_to_f32(b[0]).into(),
        DType::F8_E5M2 => mim::f8_e5m2_to_f32(b[0]).into(),
        _ => panic!("{}", dt.name()),
    }
}

/// The spacing of a dtype's values at the magnitude of x.
fn ulp(dt: DType, x: f64) -> f64 {
    let (p, emin) = match dt {
        DType::F64 => (53, -1022),
        DType::F32 => (24, -126),
        DType::F16 => (11, -14),
        DType::BF16 => (8, -126),
        _ => panic!("{}", dt.name()),
    };
    let e = ((x.to_bits() >> 52 & 0x7FF) as i32 - 1023).max(emin);
    2f64.powi(e - (p - 1) + 60) * 2f64.powi(-60)
}

fn within(got: f64, want: f64, bound: f64, max_abs: f64) -> bool {
    if want.is_nan() {
        return got.is_nan();
    }
    if want.is_infinite() || !got.is_finite() {
        return got == want;
    }
    (max_abs == 0.0 || got.abs() <= max_abs) && (got - want).abs() <= bound
}

fn f64s(j: &Json) -> Vec<f64> {
    unhex(j.str())
        .chunks(8)
        .map(|b| f64::from_le_bytes(b.try_into().unwrap()))
        .collect()
}

/// The first element that does not conform.
fn verify(check: &Json, want: &Tensor, got: &Tensor, skip: &[u64]) -> Option<String> {
    let dt = want.dtype;
    let size = dt.block_bytes() as usize;
    let kind = check.get("kind").str();
    let (mut refs, mut bounds, mut max_abs) = (vec![], vec![], 0.0);
    if kind == "tol" {
        (refs, bounds) = (f64s(check.get("ref")), f64s(check.get("bound")));
        if let Json::Num(n) = check.get("max_abs") {
            max_abs = n.parse().unwrap();
        }
    }
    for (i, (g, w)) in got
        .data
        .chunks(size)
        .zip(want.data.chunks(size))
        .enumerate()
    {
        if skip.contains(&(i as u64)) {
            continue;
        }
        let ok = match kind {
            "bits" => g == w,
            "exact" => g == w || is_float(dt) && decode(dt, g).is_nan() && decode(dt, w).is_nan(),
            "ulp" => {
                let Json::Num(n) = check.get("ulp") else {
                    panic!()
                };
                let w = decode(dt, w);
                let u = if w.is_finite() { ulp(dt, w) } else { 0.0 };
                within(decode(dt, g), w, n.parse::<f64>().unwrap() * u, 0.0)
            }
            "tol" => within(decode(dt, g), refs[i], bounds[i], max_abs),
            k => panic!("check {k}"),
        };
        if !ok {
            return Some(format!("[{i}] {g:02x?}, want {w:02x?} ({kind})"));
        }
    }
    None
}

fn buf(a: &Attr<'_>) -> AttrBuf {
    let value = match a.value {
        AttrValue::Int(v) => AttrValueBuf::Int(v),
        AttrValue::Ints(v) => AttrValueBuf::Ints(v.iter().collect()),
        AttrValue::Float(v) => AttrValueBuf::Float(v),
        AttrValue::String(v) => AttrValueBuf::String(v.into()),
        AttrValue::DType(v) => AttrValueBuf::DType(v),
        _ => panic!("{a:?}"),
    };
    let key = a.key.into();
    AttrBuf { key, value }
}

/// Runs the operation as a graph, on inputs and then on constants, which
/// are worked out in advance. It must give the kernel's bits.
fn through_graphs(
    op: Opcode,
    attrs: &[AttrBuf],
    inputs: &[Tensor],
    want: &Tensor,
) -> Option<String> {
    for constant in [false, true] {
        let mut b = Build::new();
        let dims = |t: &Tensor| t.shape.iter().map(|&d| d as i64).collect::<Vec<_>>();
        let names: Vec<String> = (0..inputs.len()).map(|i| format!("in{i}")).collect();
        let ids: Vec<u32> = inputs
            .iter()
            .zip(&names)
            .map(|(t, name)| match constant {
                true => b.stored(name, ValueKind::Const, t.clone()),
                false => b.input(0, name, t.dtype, &dims(t)),
            })
            .collect();
        let y = b.op(0, op, &ids, (want.dtype, &dims(want)), attrs.to_vec());
        b.output(0, "y", y);
        let bytes = b.bytes();
        let feeds: Vec<_> = names
            .iter()
            .zip(inputs)
            .map(|(n, t)| (n.as_str(), t.view()))
            .collect();
        let run = || -> mim::Result<bool> {
            let program = Program::load(&File::parse(&bytes)?)?;
            let mut s = program.session()?;
            let out = s.run(if constant { &[] } else { &feeds })?;
            Ok(out.at(0).unwrap().data == want.data)
        };
        match run() {
            Ok(true) => (),
            Ok(false) => return Some(format!("a graph gives other bits (const {constant})")),
            Err(e) => return Some(format!("as a graph (const {constant}): {e}")),
        }
    }
    None
}

#[test]
fn every_primitive_passes_the_corpus() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../testdata/conformance/primitives");
    let (mut cases, mut failures) = (0, Vec::new());
    let mut seen = [false; 34];
    for e in std::fs::read_dir(dir).unwrap() {
        let file = Json::parse(&std::fs::read_to_string(e.unwrap().path()).unwrap());
        assert_eq!(file.get("format").str(), "mim-conformance");
        let op = Opcode(file.get("opcode").u64() as u16);
        assert_eq!(op.name(), file.get("op").str());
        seen[op.0 as usize] = true;
        for c in file.get("cases").arr() {
            cases += 1;
            let inputs: Vec<Tensor> = c.get("inputs").arr().iter().map(tensor).collect();
            let views: Vec<TensorRef<'_>> = inputs.iter().map(Tensor::view).collect();
            let want = tensor(c.get("output"));
            let mut lists = Vec::new();
            let attrs: &[(String, Json)] = match c.get("attrs") {
                Json::Obj(a) => a,
                _ => &[],
            };
            for (_, v) in attrs {
                let Json::Obj(v) = v else { panic!() };
                if let ("ints", l) = (v[0].0.as_str(), &v[0].1) {
                    let l: Vec<u8> = l.arr().iter().flat_map(|x| x.i64().to_le_bytes()).collect();
                    lists.push(l);
                }
            }
            let mut next = lists.iter();
            let attrs: Vec<Attr<'_>> = attrs
                .iter()
                .map(|(key, v)| {
                    let Json::Obj(v) = v else { panic!() };
                    let j = &v[0].1;
                    let value = match v[0].0.as_str() {
                        "int" => AttrValue::Int(j.i64()),
                        "ints" => AttrValue::Ints(Ints::from_le_bytes(next.next().unwrap())),
                        "float" => AttrValue::Float(f64s(j)[0]),
                        "string" => AttrValue::String(j.str()),
                        "dtype" => AttrValue::DType(DType::parse(j.str()).unwrap()),
                        t => panic!("{t}"),
                    };
                    Attr { key, value }
                })
                .collect();
            // What the buffer held before must not matter.
            let mut got = want.clone();
            got.data.fill(0xA5);
            let skip: Vec<u64> = match c.get("dont_care") {
                Json::Arr(a) => a.iter().map(Json::u64).collect(),
                _ => vec![],
            };
            let copy: Vec<AttrBuf> = attrs.iter().map(buf).collect();
            let err = match eval(op, attrs, &views, &mut got.view_mut()) {
                Ok(()) => verify(c.get("check"), &want, &got, &skip),
                Err(e) => Some(e.to_string()),
            };
            let err = err.or_else(|| through_graphs(op, &copy, &inputs, &got));
            if let Some(e) = err {
                failures.push(format!("{op} {}: {e}", c.get("name").str()));
            }
        }
    }
    assert!((1..=33).all(|op| seen[op]), "an opcode has no cases");
    assert!(cases > 1300, "only {cases} cases");
    assert!(
        failures.is_empty(),
        "{} of {cases} cases fail:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Checks that an operation is refused as invalid.
fn case(
    name: &str,
    op: Opcode,
    attrs: &[Attr<'_>],
    inputs: &[&Tensor],
    (dt, shape): (DType, &[usize]),
) {
    let inputs: Vec<_> = inputs.iter().map(|t| t.view()).collect();
    let e = mim::kernels::eval_new(op, attrs.iter().copied(), &inputs, dt, shape);
    assert_eq!(e.unwrap_err().code(), mim::Code::InvalidOp, "{name}");
}

/// The type, shape and attribute rules the corpus, which holds only valid
/// operations, does not reach.
#[test]
fn invalid_operations_are_rejected() {
    let t = |dt, shape: &[usize]| Tensor::zeros(dt, shape).unwrap();
    let x = &t(DType::F32, &[2, 3]);
    let i32s = &t(DType::I32, &[2, 3]);
    let q = &t(DType::Q8_0, &[32]);
    let f8 = &t(DType::F8_E4M3, &[2, 3]);
    let b33 = &t(DType::F32, &[3, 3]);
    let ints = |v: &[i64]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let l = |v: &[i64]| -> &'static [u8] { ints(v).leak() };
    let at = |key: &'static str, value| Attr { key, value };
    let il = |key, v: &[i64]| at(key, AttrValue::Ints(Ints::from_le_bytes(l(v))));
    let int = |key, v| at(key, AttrValue::Int(v));
    let to = |dt| at("to", AttrValue::DType(dt));
    let mode = |m| at("mode", AttrValue::String(m));
    let (f, sh) = (DType::F32, &[2usize, 3][..]);
    use Opcode as O;
    case("not a primitive", O::CALL, &[], &[], (f, &[]));
    case("input count", O::ADD, &[], &[x], (f, sh));
    case("mixed dtypes", O::ADD, &[], &[x, i32s], (f, sh));
    case("float op on ints", O::SQRT, &[], &[i32s], (DType::I32, sh));
    case("int op on floats", O::IDIV, &[], &[x, x], (f, sh));
    case("bad broadcast", O::ADD, &[], &[x, b33], (f, &[3, 3]));
    case("declared shape", O::NEG, &[], &[x], (f, &[3, 2]));
    case("declared dtype", O::CMPLT, &[], &[x, x], (f, sh));
    case(
        "block outside dequantize",
        O::RESHAPE,
        &[il("shape", &[32])],
        &[q],
        (DType::Q8_0, &[32]),
    );
    case(
        "storage float in add",
        O::ADD,
        &[],
        &[f8, f8],
        (DType::F8_E4M3, sh),
    );
    case("missing attribute", O::CAST, &[], &[x], (DType::I32, sh));
    case("unknown attribute", O::NEG, &[int("x", 0)], &[x], (f, sh));
    case(
        "duplicate attribute",
        O::CAST,
        &[to(DType::I32), to(DType::I32)],
        &[x],
        (DType::I32, sh),
    );
    case(
        "mistyped attribute",
        O::GATHER,
        &[at("axis", AttrValue::Float(0.0))],
        &[x, i32s],
        (f, &[2, 3, 3]),
    );
    case(
        "negative axis",
        O::GATHER,
        &[int("axis", -1)],
        &[x, i32s],
        (f, &[2, 2, 3]),
    );
    case(
        "reshape count",
        O::RESHAPE,
        &[il("shape", &[5])],
        &[x],
        (f, &[5]),
    );
    case(
        "bad perm",
        O::PERMUTE,
        &[il("perm", &[0, 0])],
        &[x],
        (f, &[2, 2]),
    );
    case(
        "negative perm",
        O::PERMUTE,
        &[il("perm", &[0, -1])],
        &[x],
        (f, sh),
    );
    case(
        "negative pad",
        O::PAD,
        &[il("pads", &[-1, 0, 0, 0])],
        &[x],
        (f, &[1, 3]),
    );
    case(
        "pad off shape",
        O::PAD,
        &[il("pads", &[1, 0, 0, 0])],
        &[x],
        (f, sh),
    );
    case(
        "huge pad",
        O::PAD,
        &[il("pads", &[1 << 40, 0, 0, 0])],
        &[x],
        (f, sh),
    );
    case(
        "overflowing pad",
        O::PAD,
        &[il("pads", &[i64::MAX, i64::MAX, 0, 0])],
        &[x],
        (f, sh),
    );
    case(
        "shrink past end",
        O::SHRINK,
        &[il("begin", &[0, 0]), il("end", &[3, 3])],
        &[x],
        (f, &[3, 3]),
    );
    case(
        "shrink backwards",
        O::SHRINK,
        &[il("begin", &[2, 0]), il("end", &[1, 3])],
        &[x],
        (f, &[0, 3]),
    );
    case(
        "reduce mode",
        O::REDUCE,
        &[mode("min"), il("axes", &[])],
        &[x],
        (f, sh),
    );
    case(
        "repeated axis",
        O::REDUCE,
        &[mode("add"), il("axes", &[1, 1])],
        &[x],
        (f, &[2, 1]),
    );
    case(
        "huge axis",
        O::REDUCE,
        &[mode("add"), il("axes", &[1 << 40])],
        &[x],
        (f, sh),
    );
    case(
        "float indices",
        O::GATHER,
        &[int("axis", 0)],
        &[x, x],
        (f, &[2, 3, 3]),
    );
    case(
        "scatter updates",
        O::SCATTER,
        &[int("axis", 0)],
        &[x, i32s, x],
        (f, sh),
    );
    case(
        "const range",
        O::CONST,
        &[int("value", 300)],
        &[],
        (DType::U8, &[1]),
    );
    case(
        "const non-integral",
        O::CONST,
        &[at("value", AttrValue::Float(1.5))],
        &[],
        (DType::I32, &[1]),
    );
    case(
        "const 2^63",
        O::CONST,
        &[at("value", AttrValue::Float(9223372036854775808.0))],
        &[],
        (DType::I64, &[1]),
    );
    case(
        "const bool",
        O::CONST,
        &[int("value", 2)],
        &[],
        (DType::BOOL, &[1]),
    );
    case(
        "bitcast width",
        O::BITCAST,
        &[to(DType::F64)],
        &[x],
        (DType::F64, sh),
    );
    case(
        "dequantize to f16",
        O::DEQUANTIZE,
        &[],
        &[q],
        (DType::F16, &[32]),
    );
    case("cond not bool", O::WHERE, &[], &[x, x, x], (f, sh));
    let short = TensorRef {
        dtype: f,
        shape: &[4],
        data: &[0; 8],
    };
    let e = mim::kernels::eval_new(O::NEG, [], &[short], f, &[4]).unwrap_err();
    assert_eq!(e.code(), mim::Code::SizeMismatch);
    assert_eq!(num_inputs(O::WHILE), None);
    // A tensor nobody could allocate is an error.
    let v = [int("value", 0)];
    assert!(mim::kernels::eval_new(O::CONST, v, &[], f, &[1 << 40, 1 << 12]).is_err());
}

/// Random operands of every op, dtype and shape, valid or not: an error or a
/// result, never a panic, and the same whatever the output held before.
#[test]
fn random_operations_never_panic() {
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x >> 8
    };
    let dtypes: Vec<DType> = (0..64).map(DType).filter(|d| d.is_valid()).collect();
    let mut ran = [0u32; 34];
    for _ in 0..150_000 {
        let op = Opcode(1 + (next() % 33) as u16);
        let rank = (next() % 5) as usize;
        let base: Vec<usize> = (0..rank).map(|_| (next() % 5) as usize).collect();
        let dt = dtypes[next() as usize % dtypes.len()];
        let mut inputs = Vec::new();
        for i in 0..num_inputs(op).unwrap() {
            let mut shape = base.clone();
            for d in &mut shape {
                if next() % 3 == 0 {
                    *d = 1;
                }
            }
            let mut dt = dt;
            match op {
                Opcode::GATHER | Opcode::SCATTER if i == 1 => {
                    dt = DType::I64;
                    shape.truncate(1);
                }
                Opcode::WHERE if i == 0 => dt = DType::BOOL,
                Opcode::DEQUANTIZE => shape.push(256),
                _ => {}
            }
            let Ok(mut t) = Tensor::zeros(dt, &shape) else {
                break;
            };
            let small = dt == DType::I64;
            for b in t.data.chunks_mut(8) {
                let v = if small {
                    next() % 6
                } else {
                    next() ^ next() << 32
                };
                let v = v.to_le_bytes();
                b.copy_from_slice(&v[..b.len()]);
            }
            inputs.push(t);
        }
        let list = |v: Vec<i64>| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
        let n = rank.max(1) as u64;
        let (mut l1, mut l2) = (vec![], vec![]);
        let mut shape = base.clone();
        let mut out = dt;
        let in0 = inputs.first().map_or(vec![], |t| t.shape.clone());
        let axis = (next() % n) as i64;
        match op {
            Opcode::PERMUTE => {
                let mut p: Vec<i64> = (0..rank as i64).collect();
                p.rotate_left(axis as usize % rank.max(1));
                shape = p.iter().map(|&i| in0[i as usize]).collect();
                l1 = p;
            }
            Opcode::PAD => {
                l1 = (0..2 * rank).map(|_| (next() % 3) as i64).collect();
                shape = (0..rank)
                    .map(|i| in0[i] + l1[2 * i] as usize + l1[2 * i + 1] as usize)
                    .collect();
            }
            Opcode::SHRINK => {
                l1 = in0
                    .iter()
                    .map(|&d| (next() % (d as u64 + 1)) as i64)
                    .collect();
                l2 = vec![-1; rank];
                shape = (0..rank).map(|i| in0[i] - l1[i] as usize).collect();
            }
            Opcode::REDUCE => {
                shape = in0;
                if rank > 0 {
                    l2 = vec![axis];
                    shape[axis as usize] = 1;
                }
            }
            Opcode::RESHAPE => {
                shape = vec![in0.iter().product()];
                l1 = vec![-1];
            }
            Opcode::GATHER | Opcode::SCATTER if rank > 0 && inputs.len() > 1 => {
                let a = axis as usize;
                let idx = inputs[1].shape.clone();
                let mut s = in0[..a].to_vec();
                s.extend(idx);
                s.extend(&in0[a + 1..]);
                if op == Opcode::GATHER {
                    shape = s;
                } else {
                    shape = in0;
                    inputs[2] = match Tensor::zeros(dt, &s) {
                        Ok(t) => t,
                        Err(_) => continue,
                    };
                }
            }
            Opcode::CMPLT | Opcode::CMPEQ => out = DType::BOOL,
            Opcode::DEQUANTIZE => {
                shape = in0;
                out = [DType::F32, DType::BF16][next() as usize % 2];
            }
            Opcode::CAST => out = dtypes[next() as usize % dtypes.len()],
            Opcode::CONST => {}
            _ if (Opcode::ADD..=Opcode::WHERE).contains(&op) => {
                for (i, d) in shape.iter_mut().enumerate() {
                    let dims = || inputs.iter().map(|t| t.shape[i]);
                    *d = dims().find(|&n| n != 1).unwrap_or(1);
                }
            }
            _ => shape = in0,
        }
        let (b1, b2) = (list(l1), list(l2));
        let (i1, i2) = (
            AttrValue::Ints(Ints::from_le_bytes(&b1)),
            AttrValue::Ints(Ints::from_le_bytes(&b2)),
        );
        let a = |key, value| Attr { key, value };
        let attrs = match op {
            Opcode::PERMUTE => vec![a("perm", i1)],
            Opcode::PAD => vec![a("pads", i1), a("value", AttrValue::Int(1))],
            Opcode::SHRINK => vec![a("begin", i1), a("end", i2)],
            Opcode::REDUCE => {
                let m = ["add", "mul", "max"][next() as usize % 3];
                vec![a("mode", AttrValue::String(m)), a("axes", i2)]
            }
            Opcode::RESHAPE => vec![a("shape", i1)],
            Opcode::GATHER | Opcode::SCATTER => vec![a("axis", AttrValue::Int(axis))],
            Opcode::CAST | Opcode::BITCAST => vec![a("to", AttrValue::DType(out))],
            Opcode::CONST => vec![a("value", AttrValue::Int((next() % 3) as i64))],
            _ => vec![],
        };
        let views: Vec<_> = inputs.iter().map(Tensor::view).collect();
        let Ok(mut y) = Tensor::zeros(out, &shape) else {
            continue;
        };
        let mut z = y.clone();
        z.data.fill(0xFF);
        let r = eval(op, attrs.iter().copied(), &views, &mut y.view_mut());
        let out = &mut TensorMut::new(z.dtype, &z.shape, &mut z.data).unwrap();
        assert_eq!(r.is_ok(), eval(op, attrs, &views, out).is_ok());
        if r.is_ok() {
            assert!(y == z, "{op}: the result depends on the buffer");
            ran[op.0 as usize] += 1;
        }
    }
    for (op, n) in ran.iter().enumerate().skip(1) {
        assert!(*n > 100, "{} ran {n} times", Opcode(op as u16));
    }
}

/// Permutations large enough for the tiled copy, against the definition.
#[test]
fn large_permutations_are_exact() {
    let perms = [[1, 0, 2], [0, 2, 1], [2, 1, 0], [2, 0, 1], [1, 2, 0]];
    for dt in [DType::U8, DType::I16, DType::F32, DType::I64] {
        for shape in [[9, 17, 3], [8, 1, 33], [2, 40, 16], [31, 7, 25]] {
            let n: usize = shape.iter().product();
            let mut x = Tensor::zeros(dt, &shape).unwrap();
            let w = x.data.len() / n;
            for (i, b) in x.data.iter_mut().enumerate() {
                *b = (i * 151 + i / 256) as u8;
            }
            for perm in perms {
                let bytes: Vec<u8> = perm
                    .iter()
                    .flat_map(|p| (*p as i64).to_le_bytes())
                    .collect();
                let attr = Attr {
                    key: "perm",
                    value: AttrValue::Ints(Ints::from_le_bytes(&bytes)),
                };
                let out = perm.map(|p| shape[p]);
                let mut y = Tensor::zeros(dt, &out).unwrap();
                eval(Opcode::PERMUTE, [attr], &[x.view()], &mut y.view_mut()).unwrap();
                for (i, got) in y.data.chunks(w).enumerate() {
                    let at = [i / (out[1] * out[2]), i / out[2] % out[1], i % out[2]];
                    let mut from = [0; 3];
                    for (p, a) in perm.iter().zip(at) {
                        from[*p] = a;
                    }
                    let j = (from[0] * shape[1] + from[1]) * shape[2] + from[2];
                    assert_eq!(got, &x.data[j * w..][..w], "{shape:?} {perm:?} {i}");
                }
            }
        }
    }
}
