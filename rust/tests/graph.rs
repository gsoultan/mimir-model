//! The graph section: round trips, the rules of spec/graph.md §4, the
//! compatibility corpus, and broken input.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use common::Json;
use mim::graph::*;
use mim::{Code, DType, File, SectionKind, Writer};
use std::path::PathBuf;

fn val(name: &str, dtype: DType, shape: &[i64], kind: ValueKind, tensor: u32) -> ValueBuf {
    ValueBuf {
        name: name.into(),
        dtype,
        shape: shape.iter().map(|&d| Dim(d)).collect(),
        kind,
        tensor,
        zero_init: false,
    }
}

fn op(opcode: Opcode, inputs: &[u32], outputs: &[u32], attrs: Vec<(&str, AttrValueBuf)>) -> OpBuf {
    OpBuf {
        opcode,
        inputs: inputs.to_vec(),
        outputs: outputs.to_vec(),
        attrs: attrs
            .into_iter()
            .map(|(k, value)| AttrBuf {
                key: k.into(),
                value,
            })
            .collect(),
    }
}

/// The graph of the Go tests' sampleGraph: a composite call, a while loop
/// and a cache-style variable update.
fn sample() -> GraphBuf {
    use AttrValueBuf as A;
    use ValueKind::*;
    let mut g = GraphBuf::new();
    g.sym_dims = vec![
        SymDimBuf {
            name: "batch".into(),
            bound: -1,
        },
        SymDimBuf {
            name: "seq".into(),
            bound: 8192,
        },
    ];
    g.values = vec![
        val("x", DType::F32, &[-1, -2, 16], Input, 0),
        val("w", DType::F32, &[1, 1, 16], Weight, 0),
        val("t", DType::F32, &[-1, -2, 16], Intermediate, 0),
        val("y", DType::F32, &[-1, -2, 16], Output, 0),
        val("n", DType::I64, &[], Input, 0),
        val("i0", DType::I64, &[], Intermediate, 0),
        val("i", DType::I64, &[], Output, 0),
        val("ci", DType::I64, &[], Intermediate, 0),
        val("lt", DType::BOOL, &[], Intermediate, 0),
        val("bi", DType::I64, &[], Intermediate, 0),
        val("one", DType::I64, &[], Intermediate, 0),
        val("bo", DType::I64, &[], Intermediate, 0),
        val("cache", DType::F16, &[4, 8192, 16], Variable, 1),
        val("pos", DType::I64, &[1], Input, 0),
        val("kt", DType::F16, &[4, 1, 16], Input, 0),
        val("cache2", DType::F16, &[4, 8192, 16], Intermediate, 0),
    ];
    g.subgraphs = vec![
        SubgraphBuf {
            inputs: vec![0, 4, 13, 14],
            outputs: vec![3, 6],
            ops: vec![
                op(Opcode::ADD, &[0, 1], &[2], vec![]),
                op(
                    Opcode::CALL,
                    &[2],
                    &[3],
                    vec![
                        ("name", A::String("softmax".into())),
                        ("version", A::Int(1)),
                        ("axis", A::Int(2)),
                    ],
                ),
                op(Opcode::CONST, &[], &[5], vec![("value", A::Float(0.0))]),
                op(
                    Opcode::WHILE,
                    &[5],
                    &[6],
                    vec![("cond", A::Subgraph(1)), ("body", A::Subgraph(2))],
                ),
                op(
                    Opcode::SCATTER,
                    &[12, 13, 14],
                    &[15],
                    vec![("axis", A::Int(1))],
                ),
            ],
        },
        SubgraphBuf {
            inputs: vec![7],
            outputs: vec![8],
            ops: vec![op(Opcode::CMPLT, &[7, 4], &[8], vec![])],
        },
        SubgraphBuf {
            inputs: vec![9],
            outputs: vec![11],
            ops: vec![
                op(Opcode::CONST, &[], &[10], vec![("value", A::Int(1))]),
                op(Opcode::ADD, &[9, 10], &[11], vec![]),
            ],
        },
    ];
    g.updates = vec![Update {
        variable: 12,
        value: 15,
    }];
    g
}

fn code(b: &[u8]) -> Option<Code> {
    Graph::parse(b).err().map(|e| e.code())
}

#[test]
fn round_trip() {
    let g = sample();
    let b = g.encode().unwrap();
    let got = Graph::parse(&b).unwrap();
    assert_eq!(got.to_buf(), g);
    assert_eq!(got.to_buf().encode().unwrap(), b);

    let main = got.main().unwrap();
    assert_eq!(main.num_ops(), 5);
    let ops: Vec<_> = main.ops().collect();
    assert_eq!(ops[3].opcode(), Opcode::WHILE);
    assert_eq!(ops[3].attr("body"), Some(AttrValue::Subgraph(2)));
    assert_eq!(ops[1].attr("name"), Some(AttrValue::String("softmax")));
    assert_eq!(ops[1].attr("nope"), None);
    assert_eq!(ops[0].inputs().get(1), Some(1));
    assert_eq!(ops[0].inputs().get(2), None);
    assert_eq!(ops[0].inputs().get(usize::MAX), None);
    let x = got.value(0).unwrap();
    assert_eq!(x.shape.dims().nth(1).unwrap().sym_index(), Some(1));
    assert_eq!(x.shape.get(3), None);
    assert_eq!(got.sym_dims().nth(1).unwrap().bound, 8192);
    assert!(got.value(16).is_none() && got.subgraph(3).is_none());
}

#[test]
fn every_attribute_type_round_trips() {
    use AttrValueBuf as A;
    let mut g = sample();
    g.subgraphs[0].ops[0].attrs = [
        A::Int(i64::MIN),
        A::Ints(vec![]),
        A::Ints(vec![-1, i64::MAX, 0]),
        A::Float(-0.0),
        A::String(String::new()),
        A::String("δ".into()),
        A::DType(DType::Q4_K),
    ]
    .into_iter()
    .enumerate()
    .map(|(i, value)| AttrBuf {
        key: format!("k{i}"),
        value,
    })
    .collect();
    // A model-local composite with its own body.
    g.values
        .push(val("p", DType::F32, &[], ValueKind::Intermediate, 0));
    g.values
        .push(val("q", DType::F32, &[], ValueKind::Intermediate, 0));
    g.subgraphs.push(SubgraphBuf {
        inputs: vec![16],
        outputs: vec![17],
        ops: vec![op(Opcode::NEG, &[16], &[17], vec![])],
    });
    g.composites.push(CompositeBuf {
        name: "mine".into(),
        version: 3,
        subgraph: 3,
    });
    let b = g.encode().unwrap();
    assert_eq!(Graph::parse(&b).unwrap().to_buf(), g);
}

fn file_with(g: &GraphBuf, cache: bool) -> Vec<u8> {
    let (w, c) = (vec![0u8; 64], vec![0u8; 4 * 8192 * 16 * 2]);
    let gb = g.encode().unwrap();
    let mut out = Writer::new();
    out.add_tensor("w", DType::F32, &[1, 1, 16], &w).unwrap();
    if cache {
        out.add_tensor("cache", DType::F16, &[4, 8192, 16], &c)
            .unwrap();
    }
    out.add_section(SectionKind::GRAPH, true, &gb).unwrap();
    out.to_vec().unwrap()
}

#[test]
fn graph_in_a_file_is_checked_against_its_tensors() {
    let mut g = sample();
    g.values[1].tensor = 1; // "w" sorts after "cache"
    g.values[12].tensor = 0;
    let check = |g: &GraphBuf| {
        let b = file_with(g, true);
        let r = File::parse(&b).unwrap().graph().err().map(|e| e.code());
        r
    };
    assert_eq!(check(&g), None);
    type Edit = fn(&mut GraphBuf);
    let edits: [Edit; 4] = [
        |g| g.values[1].shape[2] = Dim(17),
        |g| g.values[1].tensor = 2,
        |g| g.values[1].dtype = DType::I32,
        |g| {
            g.values[1].shape.pop();
        },
    ];
    for edit in edits {
        let mut bad = g.clone();
        edit(&mut bad);
        assert_eq!(check(&bad), Some(Code::BadGraph));
    }
    // A symbolic dimension matches any tensor size.
    g.values[1].shape[2] = Dim(-1);
    assert_eq!(check(&g), None);

    let plain = common::sample();
    let err = File::parse(&plain).unwrap().graph().unwrap_err();
    assert_eq!(err.code(), Code::MissingSection);
}

#[test]
fn zero_variable_needs_no_tensor() {
    let mut g = sample();
    g.values[12].zero_init = true;
    g.values[12].tensor = 0;
    let b = file_with(&g, false);
    let f = File::parse(&b).unwrap();
    let got = f.graph().unwrap();
    assert!(got.value(12).unwrap().zero_init && !got.value(1).unwrap().zero_init);

    // Flag bits other than bit 0 are reserved.
    let mut gb = g.encode().unwrap();
    let values = u64::from_le_bytes(gb[16 + 16 * 4..][..8].try_into().unwrap()) as usize;
    gb[values + 32 * 12 + 14] = 3;
    assert_eq!(code(&gb), Some(Code::BadGraph));
}

#[test]
fn invalid_graphs_are_rejected() {
    type Edit = fn(&mut GraphBuf);
    let cases: &[(&str, Code, Edit)] = &[
        ("use-before-def", Code::BadGraph, |g| {
            g.subgraphs[0].ops[0].inputs[0] = 2
        }),
        ("double-def", Code::BadGraph, |g| {
            g.subgraphs[0].ops[2].outputs[0] = 2
        }),
        ("output-not-kind", Code::BadGraph, |g| {
            g.subgraphs[0].outputs[0] = 2
        }),
        ("input-not-kind", Code::BadGraph, |g| {
            g.subgraphs[0].inputs[0] = 1
        }),
        ("subgraph-twice", Code::BadGraph, |g| {
            g.subgraphs[0].ops[3].attrs[0].value = AttrValueBuf::Subgraph(2)
        }),
        ("subgraph-main", Code::BadGraph, |g| {
            g.subgraphs[0].ops[3].attrs[0].value = AttrValueBuf::Subgraph(0)
        }),
        ("subgraph-range", Code::BadGraph, |g| {
            g.subgraphs[0].ops[3].attrs[0].value = AttrValueBuf::Subgraph(9)
        }),
        // The body may not see what the condition defined.
        ("sibling-scope", Code::BadGraph, |g| {
            g.subgraphs[2].ops[1].inputs[0] = 7
        }),
        // Nor may the main graph use a value of a nested subgraph.
        ("escaped-scope", Code::BadGraph, |g| {
            g.subgraphs[0].ops[4].inputs[1] = 11
        }),
        ("update-not-var", Code::BadGraph, |g| {
            g.updates[0].variable = 0
        }),
        ("update-twice", Code::BadGraph, |g| {
            g.updates.push(g.updates[0])
        }),
        ("update-shape", Code::BadGraph, |g| {
            g.values[15].shape[0] = Dim(5)
        }),
        ("weight-produced", Code::BadGraph, |g| {
            g.subgraphs[0].ops[0].outputs[0] = 1
        }),
        ("missing-def", Code::BadGraph, |g| {
            g.values
                .push(val("z", DType::F32, &[], ValueKind::Intermediate, 0))
        }),
        ("value-range", Code::BadGraph, |g| {
            g.subgraphs[0].ops[0].inputs[0] = 99
        }),
        ("bad-opcode", Code::BadGraph, |g| {
            g.subgraphs[0].ops[0].opcode = Opcode(99)
        }),
        ("bad-dtype", Code::BadDType, |g| {
            g.values[0].dtype = DType(1000)
        }),
        ("bad-symdim", Code::BadGraph, |g| {
            g.values[0].shape[0] = Dim(-9)
        }),
        ("min-symdim", Code::BadGraph, |g| {
            g.values[0].shape[0] = Dim(i64::MIN)
        }),
        ("bad-bound", Code::BadGraph, |g| g.sym_dims[0].bound = -2),
        ("no-main", Code::BadGraph, |g| g.subgraphs.clear()),
        ("future-primitives", Code::UnsupportedVersion, |g| {
            g.primitive_version = 2
        }),
        ("future-stdlib", Code::UnsupportedVersion, |g| {
            g.stdlib_version = 2
        }),
        ("zero-weight", Code::BadGraph, |g| {
            g.values[1].zero_init = true
        }),
        ("zero-ref", Code::BadGraph, |g| {
            g.values[12].zero_init = true
        }),
        ("zero-symbolic", Code::BadGraph, |g| {
            g.values[12].zero_init = true;
            g.values[12].tensor = 0;
            g.values[12].shape[1] = Dim(-2);
            g.values[15].shape[1] = Dim(-2);
        }),
        ("zero-block", Code::BadGraph, |g| {
            g.values[12].zero_init = true;
            g.values[12].tensor = 0;
            g.values[12].dtype = DType::Q8_0;
            g.values[15].dtype = DType::Q8_0;
        }),
    ];
    for (name, want, edit) in cases {
        let mut g = sample();
        edit(&mut g);
        let b = g.encode().unwrap();
        assert_eq!(code(&b), Some(*want), "{name}");
    }
    let mut g = sample();
    g.values[0].name = "n".repeat(4097);
    assert_eq!(g.encode().unwrap_err().code(), Code::BadName);
}

/// A chain of nested subgraphs, each called from the one before it.
fn nested(depth: u32) -> GraphBuf {
    let mut g = GraphBuf::new();
    g.values = vec![
        val("x", DType::F32, &[], ValueKind::Input, 0),
        val("y", DType::F32, &[], ValueKind::Output, 0),
    ];
    for d in 0..=depth {
        // Subgraph d defines value d + 1.
        if d > 0 {
            g.values
                .push(val("", DType::F32, &[], ValueKind::Intermediate, 0));
        }
        let attrs = if d < depth {
            vec![("then", AttrValueBuf::Subgraph(d + 1))]
        } else {
            vec![]
        };
        let sg = SubgraphBuf {
            inputs: if d == 0 { vec![0] } else { vec![] },
            outputs: vec![d + 1],
            ops: vec![op(Opcode::IF, &[0], &[d + 1], attrs)],
        };
        if d == 0 {
            g.subgraphs[0] = sg;
        } else {
            g.subgraphs.push(sg);
        }
    }
    g
}

/// Nesting is as deep as the file says, so validation must not use the
/// thread's stack for it, nor time quadratic in the depth.
#[test]
fn deep_nesting_is_safe() {
    let b = nested(200_000).encode().unwrap();
    std::thread::Builder::new()
        .stack_size(128 << 10)
        .spawn(move || {
            let start = std::time::Instant::now();
            assert_eq!(Graph::parse(&b).unwrap().num_subgraphs(), 200_001);
            assert!(start.elapsed().as_secs() < 20);
        })
        .unwrap()
        .join()
        .unwrap();
}

/// One op with very many subgraphs takes linear time to walk.
#[test]
fn wide_nesting_is_linear() {
    let n = 200_000u32;
    let mut g = GraphBuf::new();
    g.values = vec![val("x", DType::F32, &[], ValueKind::Input, 0)];
    let attrs = (1..=n).map(|i| ("s", AttrValueBuf::Subgraph(i))).collect();
    g.subgraphs[0].ops = vec![op(Opcode::IF, &[0], &[], attrs)];
    g.subgraphs.extend((0..n).map(|_| SubgraphBuf::default()));
    let b = g.encode().unwrap();
    let start = std::time::Instant::now();
    Graph::parse(&b).unwrap();
    assert!(start.elapsed().as_secs() < 20);
}

/// Ops may share one run of values or attributes; a small file must not
/// turn that into an unbounded amount of work.
#[test]
fn shared_rows_cannot_hang_the_reader() {
    let mut g = GraphBuf::new();
    g.values = vec![val("x", DType::F32, &[], ValueKind::Input, 0)];
    g.subgraphs[0].inputs = vec![0; 1 << 16];
    let mut first = op(Opcode::ADD, &[], &[], vec![]);
    first.attrs = vec![
        AttrBuf {
            key: String::new(),
            value: AttrValueBuf::Int(0),
        };
        1 << 16
    ];
    g.subgraphs[0].ops = vec![op(Opcode::ADD, &[], &[], vec![]); 1 << 16];
    g.subgraphs[0].ops[0] = first;
    let good = g.encode().unwrap();
    Graph::parse(&good).unwrap();
    let ops = u64::from_le_bytes(good[16 + 16 * 5..][..8].try_into().unwrap()) as usize;
    // The input run, then the attributes: (offset field, count field).
    for (off, count) in [(4, 8), (20, 24)] {
        let mut b = good.clone();
        for i in 0..1 << 16 {
            b[ops + 32 * i + off..][..4].copy_from_slice(&0u32.to_le_bytes());
            b[ops + 32 * i + count..][..4].copy_from_slice(&(1u32 << 16).to_le_bytes());
        }
        assert_eq!(code(&b), Some(Code::BadGraph));
    }
}

#[test]
fn broken_input_gives_an_error_never_a_panic() {
    let good = sample().encode().unwrap();
    let mut scratch = GraphScratch::new();
    for n in 0..good.len() {
        let _ = Graph::parse_with(&good[..n], &mut scratch);
    }
    let mut accepted = 0;
    let mut check = |b: &[u8]| {
        if let Ok(g) = Graph::parse_with(b, &mut scratch) {
            // Whatever is accepted can be walked, encoded and read again.
            let again = g.to_buf().encode().unwrap();
            Graph::parse(&again).unwrap();
            accepted += 1;
        }
    };
    for i in 0..good.len() {
        for v in [0, 1, 0x7f, 0x80, 0xff, good[i] ^ 1, good[i].wrapping_add(1)] {
            let mut b = good.clone();
            b[i] = v;
            check(&b);
        }
    }
    let mut x = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for _ in 0..40_000 {
        let mut b = good.clone();
        for _ in 0..1 + next() % 4 {
            let r = next();
            let i = (r >> 16) as usize % (b.len() / 4) * 4;
            let v = match r % 4 {
                0 => next() as u32,
                1 => (next() % 20) as u32,
                2 => u32::MAX,
                _ => 1 << (next() % 32),
            };
            b[i..i + 4].copy_from_slice(&v.to_le_bytes());
        }
        check(&b);
    }
    assert!(accepted > 0);
}

/// Graphs the Go writer wrote: the names it recorded, and the same bytes
/// when encoded again.
#[test]
fn compatibility_corpus() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../testdata/compat");
    let mut checked = 0;
    for dir in ["0.1-0.1", "0.2-0.1"] {
        for e in std::fs::read_dir(root.join(dir)).unwrap() {
            let p = e.unwrap().path();
            if !p.to_str().unwrap().ends_with(".expected.json") {
                continue;
            }
            let want = Json::parse(&std::fs::read_to_string(&p).unwrap());
            let path = p.with_file_name(want.get("file").str());
            let bytes = mim::read(&path).unwrap();
            let f = File::parse(&bytes).unwrap();
            let Some(s) = f.section(SectionKind::GRAPH) else {
                continue;
            };
            let g = f.graph().unwrap();
            let names = |run: Run<'_>| -> Vec<String> {
                run.iter()
                    .map(|id| g.value(id as usize).unwrap().name.to_owned())
                    .collect()
            };
            let strs = |k: &str| -> Vec<String> {
                let a = want.get("graph").get(k).arr();
                a.iter().map(|j| j.str().to_owned()).collect()
            };
            let main = g.main().unwrap();
            assert_eq!(names(main.inputs()), strs("inputs"), "{}", path.display());
            assert_eq!(names(main.outputs()), strs("outputs"), "{}", path.display());

            let orig = f.section_bytes(&s);
            let mut again = g.to_buf().encode().unwrap();
            again[..8].copy_from_slice(&orig[..8]); // legacy magic and minor
            assert!(again == orig, "{}: graph differs", path.display());
            checked += 1;
        }
    }
    assert!(checked >= 4, "only {checked} graphs");
}
