//! The compatibility corpus (spec/versioning.md §4): the files a release
//! leaves in `testdata/compat`, and what a reader must see in each.
//!
//! `examples/compatgen.rs` writes the corpus of a new release with this, and
//! `tests/compat.rs` checks every released one.

use super::graphs::{at, int, ints, string, sub, Build};
use super::{f32_bytes, hex, Json};
use mim::graph::{AttrValueBuf, CompositeBuf, Update};
use mim::import::{build_llama, parse, LlamaOptions};
use mim::interp::Program;
use mim::training::{HyperBuf, ParamBuf, TrainingBuf};
use mim::{
    DType, File, Metadata, Opcode, SectionKind, Sha256, Tensor, Value, ValueKind, ValueRef, Writer,
};
use std::path::Path;

const TESTDATA: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/");

type Feeds = Vec<(String, Tensor)>;

/// One file of the corpus, and the runs of its graph.
pub struct Sample {
    pub name: &'static str,
    pub bytes: Vec<u8>,
    pub runs: Vec<Feeds>,
    /// How far an output may be from the recorded one, in parts of the
    /// largest; 0 for the same bits.
    pub tolerance: fn(output: &str) -> f64,
    pub notes: &'static str,
}

pub fn samples() -> Vec<Sample> {
    vec![dtypes(), graph(), llama(), training()]
}

/// Writes the corpus into `dir`, which must not exist: a released directory
/// never changes.
pub fn write(dir: &Path) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = dir.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::create_dir(dir)?;
    for s in samples() {
        let file = format!("{}.mim", s.name);
        std::fs::write(dir.join(&file), &s.bytes)?;
        let expected = describe(&file, &s)?;
        check_runs(&s.bytes, &expected);
        let text = pretty(&expected, 0) + "\n";
        std::fs::write(dir.join(format!("{}.expected.json", s.name)), text)?;
    }
    Ok(())
}

fn num(v: impl std::fmt::Display) -> Json {
    Json::Num(v.to_string())
}
fn text(s: &str) -> Json {
    Json::Str(s.into())
}
fn list<T>(items: impl IntoIterator<Item = T>, one: impl Fn(T) -> Json) -> Json {
    Json::Arr(items.into_iter().map(one).collect())
}
fn object<const N: usize>(fields: [(&str, Json); N]) -> Json {
    Json::Obj(fields.map(|(k, v)| (k.to_string(), v)).into())
}
fn f64_hex(v: f64) -> Json {
    Json::Str(hex(&v.to_le_bytes()))
}

fn pretty(j: &Json, depth: usize) -> String {
    let quoted = |s: &str| {
        let mut q = String::from("\"");
        for c in s.chars() {
            match c {
                '"' | '\\' => q.extend(['\\', c]),
                c if c < ' ' || "<>&".contains(c) => q += &format!("\\u{:04x}", c as u32),
                c => q.push(c),
            }
        }
        q + "\""
    };
    let lines = |open: char, items: Vec<String>, close: char| {
        if items.is_empty() {
            return format!("{open}{close}");
        }
        let pad = " ".repeat(depth);
        let items = items.join(&format!(",\n{pad} "));
        format!("{open}\n{pad} {items}\n{pad}{close}")
    };
    match j {
        Json::Null => "null".into(),
        Json::Bool(b) => b.to_string(),
        Json::Num(n) => n.clone(),
        Json::Str(s) => quoted(s),
        Json::Arr(a) => lines('[', a.iter().map(|v| pretty(v, depth + 1)).collect(), ']'),
        Json::Obj(o) => {
            let field = |(k, v): &(String, Json)| quoted(k) + ": " + &pretty(v, depth + 1);
            lines('{', o.iter().map(field).collect(), '}')
        }
    }
}

/// What a reader must see in a sample.
fn describe(file: &str, s: &Sample) -> mim::Result<Json> {
    let f = File::parse(&s.bytes)?;
    let p = f.preamble();
    let mut all = vec![
        ("format", text("mim-compat")),
        ("version", num(1)),
        ("file", text(file)),
        (
            "container",
            object([
                ("major", num(p.major)),
                ("minor", num(p.minor)),
                ("data_alignment", num(p.data_alignment)),
            ]),
        ),
    ];
    let section = |s: mim::Section| {
        object([
            ("kind", num(s.kind.0)),
            ("required", Json::Bool(s.required())),
            ("hash_algorithm", num(s.hash_alg.0)),
            ("length", num(s.length)),
        ])
    };
    all.push(("sections", list(f.sections().iter(), section)));
    let tensor = |t: mim::TensorInfo<'_>| {
        object([
            ("name", text(t.name)),
            ("dtype", text(t.dtype.name())),
            ("shape", list(t.shape.dims(), num)),
            ("offset", num(t.offset)),
            ("sha256", text(&hex(&Sha256::digest(f.tensor_data(&t))))),
        ])
    };
    all.push(("tensors", list(f.tensors(), tensor)));
    let entry = |(key, v): (&str, ValueRef<'_>)| {
        let value = match v {
            ValueRef::Int(x) => num(x),
            ValueRef::Uint(x) => num(x),
            ValueRef::Float(x) => f64_hex(x),
            ValueRef::Bool(x) => Json::Bool(x),
            ValueRef::String(x) => text(x),
            ValueRef::Bytes(x) => text(&hex(x)),
            ValueRef::Ints(x) => list(x.ints(), num),
            ValueRef::Floats(x) => list(x.floats(), f64_hex),
            ValueRef::Strings(x) => list(x.iter(), text),
        };
        let kind = text(v.meta_type().name());
        object([("key", text(key)), ("type", kind), ("value", value)])
    };
    all.push(("metadata", list(f.metadata()?.iter(), entry)));
    if !s.runs.is_empty() {
        let program = Program::load(&f)?;
        let mut session = program.session()?;
        let mut runs = vec![];
        for feeds in &s.runs {
            let tensor = |t: mim::TensorRef<'_>| {
                [
                    ("dtype", text(t.dtype.name())),
                    ("shape", list(t.shape, num)),
                    ("data", text(&hex(t.data))),
                ]
            };
            let by_name = |mut o: Vec<(String, Json)>| {
                o.sort_by(|a, b| a.0.cmp(&b.0));
                Json::Obj(o)
            };
            let views: Vec<_> = feeds.iter().map(|(n, t)| (n.as_str(), t.view())).collect();
            let out = session.run(&views)?;
            let outputs = out.iter().map(|(name, t)| {
                let [dtype, shape, data] = tensor(t);
                let mut fields = vec![dtype, shape, data];
                match (s.tolerance)(name) {
                    0.0 => fields.push(("check", text("bits"))),
                    tol => fields.extend([("check", text("close")), ("tol", num(tol))]),
                }
                let fields = fields.into_iter().map(|(k, v)| (k.to_string(), v));
                (name.to_string(), Json::Obj(fields.collect()))
            });
            let inputs = views
                .iter()
                .map(|(n, t)| (n.to_string(), object(tensor(*t))));
            runs.push(object([
                ("inputs", by_name(inputs.collect())),
                ("outputs", by_name(outputs.collect())),
            ]));
        }
        all.push(("runs", Json::Arr(runs)));
    }
    all.push(("notes", text(s.notes)));
    if f.section(SectionKind::GRAPH).is_some() {
        let g = f.graph()?;
        let names = |run: Option<mim::graph::Run<'_>>| {
            list(run.iter().flat_map(|r| r.iter()), |id| {
                text(g.value(id as usize).unwrap().name)
            })
        };
        let main = g.main();
        all.push((
            "graph",
            object([
                ("inputs", names(main.as_ref().map(|m| m.inputs()))),
                ("outputs", names(main.as_ref().map(|m| m.outputs()))),
            ]),
        ));
    }
    if let Some(t) = f.training()? {
        let named =
            |name: &str, tensor: &str| object([("name", text(name)), ("tensor", text(tensor))]);
        let states = |p: &mim::training::Param<'_>| list(p.states(), |s| named(s.slot, s.tensor));
        all.push((
            "training",
            object([
                ("optimizer", text(t.optimizer())),
                (
                    "counters",
                    list(t.counters(), |c| {
                        object([("name", text(c.name)), ("value", num(c.value))])
                    }),
                ),
                (
                    "hyperparameters",
                    list(t.hypers(), |h| {
                        object([
                            ("name", text(h.name)),
                            ("group", num(h.group)),
                            ("value", f64_hex(h.value)),
                        ])
                    }),
                ),
                (
                    "parameters",
                    list(t.params(), |p| {
                        object([
                            ("tensor", text(p.tensor)),
                            ("group", num(p.group)),
                            ("states", states(&p)),
                        ])
                    }),
                ),
                ("extras", list(t.extras(), |x| named(x.name, x.tensor))),
            ]),
        ));
    }
    let all = all.into_iter().map(|(k, v)| (k.to_string(), v));
    Ok(Json::Obj(all.collect()))
}

fn tensor(j: &Json) -> Tensor {
    let data = j.get("data").str().as_bytes();
    let digit = |c: u8| (c as char).to_digit(16).unwrap() as u8;
    Tensor {
        dtype: DType::parse(j.get("dtype").str()).unwrap(),
        shape: j
            .get("shape")
            .arr()
            .iter()
            .map(|d| d.u64() as usize)
            .collect(),
        data: data
            .chunks(2)
            .map(|c| digit(c[0]) << 4 | digit(c[1]))
            .collect(),
    }
}

/// Runs the graph of a file as `expected` has it, with the canonical bodies
/// and on the fast paths, and compares what comes out.
pub fn check_runs(bytes: &[u8], expected: &Json) -> usize {
    let runs = expected.get("runs").arr();
    if runs.is_empty() {
        return 0;
    }
    let file = File::parse(bytes).unwrap();
    for fast in [false, true] {
        let program = Program::load(&file).unwrap().fast_paths(fast);
        let mut session = program.session().unwrap();
        for (i, run) in runs.iter().enumerate() {
            let Json::Obj(inputs) = run.get("inputs") else {
                panic!("no inputs")
            };
            let inputs: Vec<_> = inputs.iter().map(|(n, j)| (n, tensor(j))).collect();
            let feeds: Vec<_> = inputs.iter().map(|(n, t)| (n.as_str(), t.view())).collect();
            let out = session.run(&feeds).unwrap();
            let Json::Obj(outputs) = run.get("outputs") else {
                panic!("no outputs")
            };
            assert_eq!(out.len(), outputs.len());
            for (name, j) in outputs {
                let (got, want) = (out.get(name).unwrap(), tensor(j));
                let at = format!("run {i}, fast {fast}: {name}");
                assert_eq!(
                    (got.dtype, got.shape),
                    (want.dtype, &want.shape[..]),
                    "{at}"
                );
                match j.get("check").str() {
                    "bits" => assert!(got.data == want.data, "{at} differs"),
                    "close" => {
                        let Json::Num(tol) = j.get("tol") else {
                            panic!("{at}: no tolerance")
                        };
                        let d = difference(got.data, &want.data);
                        assert!(d <= tol.parse().unwrap(), "{at} differs by {d}");
                    }
                    other => panic!("{at}: check {other:?}"),
                }
            }
        }
    }
    runs.len()
}

/// The largest difference of two lists of f32, in parts of the largest value
/// of the second.
fn difference(got: &[u8], want: &[u8]) -> f64 {
    let floats = |b: &[u8]| -> Vec<f64> {
        let four = |c: &[u8]| f64::from(f32::from_le_bytes(c.try_into().unwrap()));
        b.chunks(4).map(four).collect()
    };
    let (got, want) = (floats(got), floats(want));
    assert!(got.iter().all(|v| v.is_finite()));
    let largest = want.iter().fold(f64::MIN_POSITIVE, |m, v| m.max(v.abs()));
    let pairs = got.iter().zip(&want);
    pairs.fold(0.0, |m: f64, (g, w)| m.max((g - w).abs())) / largest
}

/// `n` bytes that look random and are always the same.
fn pattern(n: usize, seed: u32) -> Vec<u8> {
    let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        (x >> 24) as u8
    };
    (0..n).map(|_| next()).collect()
}

/// One tensor of every dtype, one large enough for the 4 KiB alignment, every
/// type of metadata, and a section that a reader must skip.
fn dtypes() -> Sample {
    let mut all = DType::ALL;
    // In reverse order of name, so that the data and the index differ in
    // theirs.
    all.sort_by_key(|d| std::cmp::Reverse(d.name()));
    let mut tensors = vec![];
    for (i, dt) in all.into_iter().enumerate() {
        let shape = match dt.is_block() {
            true => vec![2, dt.block_elems()],
            false => vec![2, 3],
        };
        let n = mim::byte_size(dt, &shape).unwrap() as usize;
        let mut data = pattern(n, i as u32 + 1);
        if dt == DType::BOOL {
            data.iter_mut().for_each(|b| *b &= 1);
        }
        tensors.push((format!("dtype.{}", dt.name()), dt, shape, data));
    }
    for (name, dt, shape) in [
        ("scalar.f32", DType::F32, &[][..]),
        ("empty.f32", DType::F32, &[0, 4]),
        ("rank8.u8", DType::U8, &[1, 2, 1, 2, 1, 2, 1, 2]),
        ("large.u8", DType::U8, &[1 << 20]),
        ("unicode.名前", DType::I32, &[2]),
    ] {
        let n = mim::byte_size(dt, shape).unwrap() as usize;
        tensors.push((name.into(), dt, shape.to_vec(), pattern(n, 99)));
    }
    let mut md = Metadata::new();
    md.insert("general.name", Value::String("compat dtypes".into()))
        .insert("test.int", Value::Int(i64::MIN))
        .insert("test.uint", Value::Uint(u64::MAX))
        .insert("test.float", Value::Float(-0.0))
        // The NaN of the first corpora.
        .insert(
            "test.float.nan",
            Value::Float(f64::from_bits(0x7FF8_0000_0000_0001)),
        )
        .insert("test.bool", Value::Bool(true))
        .insert("test.string", Value::String("héllo, 世界".into()))
        .insert("test.bytes", Value::Bytes(vec![0, 1, 0xFE, 0xFF]))
        .insert("test.ints", Value::Ints(vec![-1, 0, i64::MAX]))
        .insert(
            "test.floats",
            Value::Floats(vec![f64::INFINITY, 1.5, -2.25e-310]),
        )
        .insert(
            "test.strings",
            Value::Strings(vec!["".into(), "a".into(), "ü".into()]),
        )
        .insert("test.empty.ints", Value::Ints(vec![]));
    let md = md.encode().unwrap();
    let mut w = Writer::new();
    for (name, dt, shape, data) in &tensors {
        w.add_tensor(name, *dt, shape, data).unwrap();
    }
    w.add_section(SectionKind::METADATA, false, &md).unwrap();
    let unknown = b"an optional section of a kind this version does not define";
    w.add_section(SectionKind(77), false, unknown).unwrap();
    Sample {
        name: "dtypes",
        bytes: w.to_vec().unwrap(),
        runs: vec![],
        tolerance: |_| 0.0,
        notes: "One tensor of every dtype, a 1 MiB tensor (4 KiB alignment), every metadata \
                type, and an optional section of unknown kind 77 that a reader skips.",
    }
}

fn f32t(shape: &[usize], v: &[f32]) -> Tensor {
    Tensor {
        dtype: DType::F32,
        shape: shape.into(),
        data: f32_bytes(v),
    }
}
fn i64t(shape: &[usize], v: &[i64]) -> Tensor {
    Tensor {
        dtype: DType::I64,
        shape: shape.into(),
        data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}
fn i32t(shape: &[usize], v: &[i32]) -> Tensor {
    Tensor {
        dtype: DType::I32,
        shape: shape.into(),
        data: v.iter().flat_map(|x| x.to_le_bytes()).collect(),
    }
}

/// A small graph that touches the parts of the format: a symbolic dimension
/// with a bound, weights, a const, a stored variable and one of zeros with
/// their updates, `while`, `if`, a composite of the model's own, calls of
/// the standard library, `dequantize` of a block dtype, and casts to bf16
/// and i32. The inputs are small dyadic numbers, so that every output but the
/// softmax is exact in any order of summation.
fn graph() -> Sample {
    const F: DType = DType::F32;
    const I: DType = DType::I64;
    let mut b = Build::new();
    for _ in 1..6 {
        b.subgraph();
    }
    let n_rows = b.sym("batch", 8);
    let name = |b: &mut Build, id: u32, name: &str| {
        b.g.values[id as usize].name = name.into();
        id
    };

    let x = b.input(0, "x", F, &[n_rows, 4]);
    let n = b.input(0, "n", I, &[]);
    let pos = b.input(0, "pos", I, &[1]);
    let kt = b.input(0, "k_t", F, &[1, 1, 2]);
    let ids = b.input(0, "ids", DType::I32, &[3]);

    let w = [
        0.5, -1.0, 2.0, 1.5, 0.25, -0.75, 1.0, 0.0, -2.0, 0.5, 0.5, 3.0,
    ];
    let w = b.stored("w", ValueKind::Weight, f32t(&[3, 4], &w));
    let bias = b.stored("bias", ValueKind::Weight, f32t(&[3], &[0.125, -0.5, 1.0]));
    let mut q = vec![];
    for (scale, first) in [(0x3800u16, -16), (0x3C00, -13)] {
        // 0.5 and 1.0 in f16.
        q.extend(scale.to_le_bytes());
        q.extend((first..first + 32).map(|v: i8| v as u8));
    }
    let wq = Tensor {
        dtype: DType::Q8_0,
        shape: vec![2, 32],
        data: q,
    };
    let wq = b.stored("wq", ValueKind::Weight, wq);
    let table = Tensor {
        dtype: DType::F16,
        shape: vec![5, 4],
        // 1, 1.125, 1.25, ...
        data: (0..20u16)
            .flat_map(|i| (0x3C00 + i * 0x80).to_le_bytes())
            .collect(),
    };
    let table = b.stored("table", ValueKind::Weight, table);
    let scale = b.stored("scale", ValueKind::Const, f32t(&[1, 1], &[0.25]));
    let acc = f32t(&[1, 4], &[1.0, 2.0, 3.0, 4.0]);
    let acc = b.stored("acc", ValueKind::Variable, acc);
    let cache = b.zeros("cache", F, &[1, 4, 2]);

    let out = (F, &[n_rows, 3][..]);
    let h = b.call(0, "linear.v1", &[x, w, bias], out, vec![]);
    name(&mut b, h, "h");
    let relu = b.call(0, "compat/relu.v1", &[h], out, vec![]);
    name(&mut b, relu, "relu");
    let probs = b.call(0, "softmax.v1", &[relu], out, vec![int("axis", -1)]);
    let scaled = b.op(0, Opcode::MUL, &[h, scale], out, vec![]);
    let dequant = b.op(0, Opcode::DEQUANTIZE, &[wq], (F, &[2, 32]), vec![]);
    let to = |d| vec![at("to", AttrValueBuf::DType(d))];
    let h_bf16 = b.op(0, Opcode::CAST, &[h], (DType::BF16, out.1), to(DType::BF16));
    let h_i32 = b.op(
        0,
        Opcode::CAST,
        &[scaled],
        (DType::I32, out.1),
        to(DType::I32),
    );
    let emb = (DType::F16, &[3, 4][..]);
    let emb = b.call(0, "embedding.v1", &[table, ids], emb, vec![]);
    let over = vec![string("mode", "add"), ints("axes", &[0])];
    let colsum = b.op(0, Opcode::REDUCE, &[x], (F, &[1, 4]), over);
    name(&mut b, colsum, "colsum");
    let acc_new = b.op(0, Opcode::ADD, &[acc, colsum], (F, &[1, 4]), vec![]);
    let axis = vec![int("axis", 1)];
    let cache_new = b.op(0, Opcode::SCATTER, &[cache, pos, kt], (F, &[1, 4, 2]), axis);

    // squares = the sum of i*i for i in 0..n, in a loop.
    let whole = (I, &[][..]);
    let zero = b.op(0, Opcode::CONST, &[], whole, vec![int("value", 0)]);
    name(&mut b, zero, "zero");
    let (i_end, squares) = (b.temp(I, &[]), b.temp(I, &[]));
    name(&mut b, i_end, "i_end");
    let parts = vec![sub("cond", 1), sub("body", 2)];
    b.push(0, Opcode::WHILE, &[zero, zero], &[i_end, squares], parts);
    let ci = b.input(1, "ci", I, &[]);
    b.input(1, "cs", I, &[]);
    let more = b.op(1, Opcode::CMPLT, &[ci, n], (DType::BOOL, &[]), vec![]);
    name(&mut b, more, "more");
    b.output(1, "", more);
    let bi = b.input(2, "bi", I, &[]);
    let bs = b.input(2, "bs", I, &[]);
    let one = b.op(2, Opcode::CONST, &[], whole, vec![int("value", 1)]);
    name(&mut b, one, "one");
    let bi_next = b.op(2, Opcode::ADD, &[bi, one], whole, vec![]);
    name(&mut b, bi_next, "bi_next");
    b.output(2, "", bi_next);
    let bi_sq = b.op(2, Opcode::MUL, &[bi, bi], whole, vec![]);
    name(&mut b, bi_sq, "bi_sq");
    let bs_next = b.op(2, Opcode::ADD, &[bs, bi_sq], whole, vec![]);
    name(&mut b, bs_next, "bs_next");
    b.output(2, "", bs_next);

    // branch = -squares if n < 5, else squares + squares.
    let five = b.op(0, Opcode::CONST, &[], whole, vec![int("value", 5)]);
    name(&mut b, five, "five");
    let small = b.op(0, Opcode::CMPLT, &[n, five], (DType::BOOL, &[]), vec![]);
    name(&mut b, small, "small");
    let branch = b.temp(I, &[]);
    let parts = vec![sub("then", 3), sub("else", 4)];
    b.push(0, Opcode::IF, &[small, squares], &[branch], parts);
    let tx = b.input(3, "tx", I, &[]);
    let ty = b.op(3, Opcode::NEG, &[tx], whole, vec![]);
    name(&mut b, ty, "ty");
    b.output(3, "", ty);
    let ex = b.input(4, "ex", I, &[]);
    let ey = b.op(4, Opcode::ADD, &[ex, ex], whole, vec![]);
    name(&mut b, ey, "ey");
    b.output(4, "", ey);

    // compat/relu.v1 is max(x, 0).
    let rx = b.input(5, "rx", F, out.1);
    let value = vec![at("value", AttrValueBuf::Float(0.0))];
    let rz = b.op(5, Opcode::CONST, &[], (F, &[1, 1]), value);
    name(&mut b, rz, "rz");
    let ry = b.op(5, Opcode::MAX, &[rx, rz], out, vec![]);
    name(&mut b, ry, "ry");
    b.output(5, "", ry);
    b.g.composites.push(CompositeBuf {
        name: "compat/relu".into(),
        version: 1,
        subgraph: 5,
    });

    for (name, id) in [
        ("probs", probs),
        ("scaled", scaled),
        ("dequant", dequant),
        ("h_bf16", h_bf16),
        ("h_i32", h_i32),
        ("emb", emb),
        ("acc_new", acc_new),
        ("cache_new", cache_new),
        ("squares", squares),
        ("branch", branch),
    ] {
        b.output(0, name, id);
    }
    b.g.updates = [(acc, acc_new), (cache, cache_new)]
        .map(|(variable, value)| Update { variable, value })
        .into();

    let feeds = |batch: usize, n: i64, pos: i64, kt: [f32; 2], ids: [i32; 3]| -> Feeds {
        let x: Vec<f32> = (0..4 * batch)
            .map(|i| ((i * 7 % 11) as f32 - 5.0) * 0.25)
            .collect();
        vec![
            ("x".into(), f32t(&[batch, 4], &x)),
            ("n".into(), i64t(&[], &[n])),
            ("pos".into(), i64t(&[1], &[pos])),
            ("k_t".into(), f32t(&[1, 1, 2], &kt)),
            ("ids".into(), i32t(&[3], &ids)),
        ]
    };
    Sample {
        name: "graph",
        bytes: b
            .bytes_with(|w| {
                w.data_alignment(4096).hash(false);
            })
            .unwrap(),
        runs: vec![
            feeds(2, 4, 0, [1.0, -1.0], [0, 4, 2]),
            feeds(1, 0, 3, [2.5, 0.75], [1, 1, 3]),
            feeds(3, 7, 0, [-8.0, 16.0], [4, 0, 0]),
        ],
        tolerance: |output| if output == "probs" { 1e-6 } else { 0.0 },
        notes: "Data alignment 4096 and no section hashes. Three runs in one session: the \
                variables acc and cache carry over between runs.",
    }
}

/// The small Llama of `testdata/llama`, as `mim-import -graph -ctx 64
/// -a8=false -kv f32` writes it. The runs are the prompt and then one more
/// token, through the key-value cache.
fn llama() -> Sample {
    let want = std::fs::read_to_string(format!("{TESTDATA}llama/expected.json")).unwrap();
    let want = Json::parse(&want);
    let gguf = std::fs::read(format!("{TESTDATA}llama/{}", want.get("model").str())).unwrap();
    let mut s = parse(&gguf).unwrap();
    let o = LlamaOptions {
        context: 64,
        ..LlamaOptions::default()
    };
    build_llama(&mut s, &o).unwrap();
    let ids = |key: &str| -> Vec<i32> {
        let ids = want.get(key).arr().iter();
        ids.map(|i| i.u64() as i32).collect()
    };
    let feeds = |ids: &[i32], from: usize| -> Feeds {
        let positions: Vec<i64> = (from..from + ids.len()).map(|p| p as i64).collect();
        vec![
            ("tokens".into(), i32t(&[1, ids.len()], ids)),
            ("positions".into(), i64t(&[1, ids.len()], &positions)),
        ]
    };
    let prompt = ids("prompt_ids");
    Sample {
        name: "tiny-llama",
        bytes: s.to_vec(true).unwrap(),
        runs: vec![feeds(&prompt, 0), feeds(&ids("greedy")[..1], prompt.len())],
        tolerance: |_| 2e-5,
        notes: "The Q4_K_M Llama of testdata/llama with its graph and a 64-position key-value \
                cache. The first run is the prompt, the second one decode step at position 7. \
                Logits are those of the interpreter's canonical bodies; a runtime matches them \
                within 2e-5 of the largest logit.",
    }
}

/// A small linear layer in the middle of its training: its weights, AdamW's
/// moments of each, the state of the random generator, and the section that
/// ties them together (spec/training.md).
fn training() -> Sample {
    let floats = |n: usize, seed: usize| {
        let v: Vec<f32> = (0..n)
            .map(|i| (seed * 31 + i) as f32 / 64.0 - 1.0)
            .collect();
        f32_bytes(&v)
    };
    let tensors = [
        ("linear.weight", DType::F32, &[4, 3][..], floats(12, 1)),
        ("linear.bias", DType::F32, &[3], floats(3, 2)),
        ("linear.weight@m", DType::F32, &[4, 3], floats(12, 3)),
        ("linear.weight@v", DType::F32, &[4, 3], floats(12, 4)),
        ("linear.bias@m", DType::F32, &[3], floats(3, 5)),
        ("linear.bias@v", DType::F32, &[3], floats(3, 6)),
        ("train.rng", DType::U8, &[16], pattern(16, 7)),
    ];
    let hyper = |name: &str, group, value| HyperBuf {
        name: name.into(),
        group,
        value,
    };
    let param = |tensor: &str, group| ParamBuf {
        tensor: tensor.into(),
        group,
        states: ["m", "v"]
            .map(|slot| (slot.into(), format!("{tensor}@{slot}")))
            .into(),
    };
    let state = TrainingBuf {
        optimizer: "adamw".into(),
        counters: vec![("step".into(), 1200), ("epoch".into(), 3)],
        hypers: vec![
            hyper("lr", 0, 3e-4),
            hyper("beta1", 0, 0.9),
            hyper("beta2", 0, 0.999),
            hyper("eps", 0, 1e-8),
            hyper("weight_decay", 0, 0.1),
            hyper("weight_decay", 1, 0.0),
        ],
        params: vec![param("linear.weight", 0), param("linear.bias", 1)],
        extras: vec![("rng".into(), "train.rng".into())],
    };
    let state = state.encode().unwrap();
    let mut md = Metadata::new();
    let title = "compat training checkpoint".into();
    md.insert("general.name", Value::String(title));
    let md = md.encode().unwrap();
    let mut w = Writer::new();
    for (name, dt, shape, data) in &tensors {
        w.add_tensor(name, *dt, shape, data).unwrap();
    }
    w.add_section(SectionKind::TRAINING, false, &state).unwrap();
    w.add_section(SectionKind::METADATA, false, &md).unwrap();
    Sample {
        name: "training",
        bytes: w.to_vec().unwrap(),
        runs: vec![],
        tolerance: |_| 0.0,
        notes: "A linear layer mid-training with AdamW: two parameter groups, m and v per \
                parameter, and the random generator's state as an extra.",
    }
}
