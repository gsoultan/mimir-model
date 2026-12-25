//! Checks the importers against the Go ones, which write the digests in
//! `testdata/import/digests.txt`, and the graphs they build against
//! llama.cpp.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use common::{base64, hex, Json};
use mim::import::{
    build_llama, from_hugging_face, parse, parse_onnx, HfFiles, LlamaOptions, Source, SourceTensor,
    LLAMA_ARCHITECTURES,
};
use mim::interp::Program;
use mim::{DType, File, Sha256, Tensor, Value};

fn testdata(path: &str) -> String {
    format!("{}/../testdata/{path}", env!("CARGO_MANIFEST_DIR"))
}

fn digest(s: mim::Result<Source<'_>>) -> String {
    match s.and_then(|s| s.to_vec(true)) {
        Ok(b) => hex(&Sha256::digest(&b)),
        Err(_) => "error".into(),
    }
}

fn next(r: &mut u64, n: usize) -> usize {
    *r ^= *r << 13;
    *r ^= *r >> 7;
    *r ^= *r << 17;
    ((*r >> 20) % n as u64) as usize
}

/// Changes 1 to 3 bytes of `b`, or cuts it short.
fn damage(r: &mut u64, b: &[u8]) -> Vec<u8> {
    let mut b = b.to_vec();
    if next(r, 16) == 0 {
        b.truncate(next(r, b.len()));
        return b;
    }
    for _ in 0..1 + next(r, 3) {
        let i = next(r, b.len());
        match next(r, 3) {
            0 => b[i] = next(r, 256) as u8,
            1 => b[i] ^= 1 << next(r, 8),
            _ => b[i] = b[next(r, b.len())],
        }
    }
    b
}

type Edit = fn(&mut Source<'_>, &dyn Fn(&str) -> String);

fn variants() -> Vec<(&'static str, LlamaOptions, Edit)> {
    let o = LlamaOptions::default();
    let short = LlamaOptions { context: 32, ..o };
    let none: Edit = |_, _| {};
    vec![
        ("default", o, none),
        ("context-9", LlamaOptions { context: 9, ..o }, none),
        (
            "context-70000",
            LlamaOptions {
                context: 70000,
                ..o
            },
            none,
        ),
        ("a8", LlamaOptions { a8: true, ..short }, none),
        (
            "f16",
            LlamaOptions {
                f16_cache: true,
                ..short
            },
            none,
        ),
        (
            "slots",
            LlamaOptions {
                a8: true,
                f16_cache: true,
                slots: 3,
                ..short
            },
            none,
        ),
        ("linear", short, |s, key| {
            s.metadata
                .insert(key("rope.scaling.type"), Value::String("linear".into()))
                .insert(key("rope.scaling.factor"), Value::Float(2.5))
                .insert(key("rope.scaling.attn_factor"), Value::Float(1.25));
        }),
        ("zero-f16", LlamaOptions { a8: true, ..short }, |s, _| {
            for t in &mut s.tensors {
                if !t.name.starts_with("rope_") {
                    let n = mim::byte_size(DType::F16, &t.shape).unwrap();
                    t.dtype = DType::F16;
                    t.data = vec![0; n as usize].into();
                }
            }
        }),
        ("tied-window", short, |s, key| {
            s.tensors.retain(|t| t.name != "output.weight");
            s.metadata
                .insert(key("attention.sliding_window"), Value::Int(5))
                .insert(key("attention.sliding_window_pattern"), Value::Uint(3))
                .insert(key("rope.freq_base_swa"), Value::Float(1234.5))
                .insert(key("final_logit_softcapping"), Value::Int(30));
        }),
        ("no-rope-scaling", o, |s, key| {
            s.metadata
                .insert(key("rope.scaling.type"), Value::String("none".into()))
                .insert(
                    key("rope.scaling.original_context_length"),
                    Value::Int(1 << 30),
                );
        }),
    ]
}

#[test]
fn converts_as_go_does() {
    let mut lines = String::new();
    for path in ["import/tiny.gguf", "import/tiny.safetensors"] {
        let b = std::fs::read(testdata(path)).unwrap();
        lines += &format!("{path} {}\n", digest(parse(&b)));
        let mut r = 0x9e37_79b9_7f4a_7c15;
        for i in 0..40 {
            let mut h = Sha256::new();
            for _ in 0..100 {
                h.update(digest(parse(&damage(&mut r, &b))).as_bytes());
            }
            lines += &format!("{path} damaged {i} {}\n", hex(&h.finish()));
        }
    }
    for arch in LLAMA_ARCHITECTURES {
        let b = std::fs::read(testdata(&format!("{arch}/tiny-q4km.gguf"))).unwrap();
        for (name, o, edit) in variants() {
            let mut s = parse(&b).unwrap();
            edit(&mut s, &|key| format!("{arch}.{key}"));
            let built = build_llama(&mut s, &o).map(|_| s);
            lines += &format!("{arch} {name} {}\n", digest(built));
        }
    }
    let want = std::fs::read_to_string(testdata("import/digests.txt")).unwrap();
    let differ: Vec<_> = lines
        .lines()
        .zip(want.lines())
        .filter(|(a, b)| a != b)
        .collect();
    assert!(differ.is_empty(), "{differ:#?}");
    assert_eq!(lines.lines().count(), want.lines().count());
}

/// A side file of a case: its own text, none if that is null, or that of
/// the case's directory.
fn side_file(case: &Json, key: &str, name: &str) -> Option<Vec<u8>> {
    match case.get("files").opt(key) {
        Some(Json::Str(s)) => Some(s.clone().into_bytes()),
        Some(_) => None,
        None => {
            let dir = case.opt("dir")?.str();
            std::fs::read(testdata(&format!("import/{dir}/{name}"))).ok()
        }
    }
}

/// The checkpoints of `testdata/import/huggingface.json`: their names,
/// weights and side files.
fn hugging_face(mut each: impl FnMut(&str, Source<'_>, [Option<Vec<u8>>; 7])) {
    let cases = std::fs::read_to_string(testdata("import/huggingface.json")).unwrap();
    for case in Json::parse(&cases).arr() {
        let weights = side_file(case, "weights", "model.safetensors");
        let weights = weights.unwrap_or_else(|| b"\x02\0\0\0\0\0\0\0{}".to_vec());
        let mut s = parse(&weights).unwrap();
        for t in case.opt("tensors").map_or(&[][..], |t| t.arr()) {
            let [name, dtype, shape] = t.arr() else {
                panic!("{t:?}")
            };
            let dtype = match dtype.str() {
                "F32" => DType::F32,
                "F16" => DType::F16,
                "BF16" => DType::BF16,
                other => panic!("{other}"),
            };
            let shape: Vec<u64> = shape.arr().iter().map(|d| d.u64()).collect();
            let n = mim::byte_size(dtype, &shape).unwrap();
            s.tensors.push(SourceTensor {
                name: name.str().into(),
                dtype,
                shape,
                data: (0..n).map(|i| ((i * 37 + 13) % 120) as u8).collect(),
            });
        }
        let files = [
            ("config", "config.json"),
            ("tokenizer", "tokenizer.json"),
            ("tokenizer_config", ""),
            ("generation_config", "generation_config.json"),
            ("preprocessor", "preprocessor_config.json"),
            ("sentence_transformers", ""),
            ("pooling", ""),
        ]
        .map(|(key, name)| side_file(case, key, name));
        each(case.get("name").str(), s, files);
    }
}

/// Describes a checkpoint and builds the graph of a language model.
fn convert(s: &mut Source<'_>, files: &[Option<Vec<u8>>; 7]) -> mim::Result<()> {
    let [config, tokenizer, tokenizer_config, generation_config, preprocessor, st, pooling] =
        files.each_ref().map(Option::as_deref);
    let files = HfFiles {
        config,
        tokenizer,
        tokenizer_config,
        generation_config,
        preprocessor,
        sentence_transformers: st,
        pooling,
    };
    let arch = from_hugging_face(s, &files)?;
    if LLAMA_ARCHITECTURES.contains(&arch) {
        let context = 32;
        let o = LlamaOptions::default();
        build_llama(s, &LlamaOptions { context, ..o })?;
    }
    Ok(())
}

#[test]
fn converts_hugging_face_as_go_does() {
    let mut lines = String::new();
    hugging_face(|name, mut s, files| {
        let done = convert(&mut s, &files);
        if let Err(e) = &done {
            println!("{name}: {e}");
        }
        lines += &format!("{name}: {}\n", digest(done.map(|()| s)));
    });
    let want = std::fs::read_to_string(testdata("import/huggingface.txt")).unwrap();
    assert_eq!(lines, want);
}

/// Damaged side files are errors at worst.
#[test]
fn damaged_side_files_do_not_panic() {
    let mut r = 0x9e37_79b9_7f4a_7c15;
    hugging_face(|_, s, files| {
        for i in 0..200 {
            let mut files = files.clone();
            if let Some(f) = &mut files[i % 7] {
                if !f.is_empty() {
                    *f = damage(&mut r, f);
                }
            }
            let _ = convert(&mut s.clone(), &files);
        }
    });
}

fn array(j: &Json) -> Tensor {
    let shape = j.get("shape").arr().iter().map(|d| d.u64() as usize);
    Tensor {
        dtype: DType::F32,
        shape: shape.collect(),
        data: base64(j.get("data").str()),
    }
}

fn f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// The models of `testdata/onnx/cases.json` convert as Go converts them,
/// damaged or not, and run as onnxruntime runs them. Those without an
/// output must be refused.
#[test]
fn converts_onnx_as_go_does() {
    let cases = std::fs::read_to_string(testdata("onnx/cases.json")).unwrap();
    let mut r = 0x9e37_79b9_7f4a_7c15;
    let mut lines = String::new();
    for case in Json::parse(&cases).arr() {
        let name = case.get("name").str();
        let model = base64(case.get("model").str());
        let s = parse_onnx(&model);
        match case.opt("output") {
            None => println!("{name}: {}", s.as_ref().expect_err(name)),
            Some(y) => {
                let bytes = s.as_ref().unwrap().to_vec(true).unwrap();
                let program = Program::load(&File::parse(&bytes).unwrap()).unwrap();
                let (x, want) = (array(case.get("input")), array(y));
                let mut session = program.session().unwrap();
                let out = session.run(&[("x", x.view())]).unwrap();
                let y = out.get("y").unwrap();
                assert_eq!(y.shape, want.shape, "{name}");
                for (a, b) in f32s(y.data).iter().zip(f32s(&want.data)) {
                    let d = (a - b).abs();
                    assert!(d <= 1e-5 * b.abs().max(1.0), "{name}: {a}, not {b}");
                }
            }
        }
        let mut h = Sha256::new();
        for _ in 0..100 {
            h.update(digest(parse_onnx(&damage(&mut r, &model))).as_bytes());
        }
        lines += &format!("{name}: {}, damaged {}\n", digest(s), hex(&h.finish()));
    }
    let want = std::fs::read_to_string(testdata("onnx/cases.txt")).unwrap();
    for (a, b) in lines.lines().zip(want.lines()) {
        assert_eq!(a, b);
    }
    assert_eq!(lines.lines().count(), want.lines().count());
}

#[test]
fn onnx_model_converts_to_the_file_go_writes() {
    let model = std::fs::read(testdata("onnx/tiny-cnn.onnx")).unwrap();
    let want = std::fs::read(testdata("onnx/tiny-cnn.mim")).unwrap();
    assert!(parse_onnx(&model).unwrap().to_vec(true).unwrap() == want);
    let mut r = 0x9e37_79b9_7f4a_7c15;
    for _ in 0..5000 {
        let _ = digest(parse_onnx(&damage(&mut r, &model)));
    }
}

/// The largest difference between two lists.
fn differ(got: &[f32], want: &[f32]) -> f64 {
    assert_eq!(got.len(), want.len());
    assert!(got.iter().all(|v| v.is_finite()));
    got.iter()
        .zip(want)
        .map(|(g, w)| (f64::from(*g) - f64::from(*w)).abs())
        .fold(0.0, f64::max)
}

/// Imports the small GGUF model of each architecture, runs its prompt and
/// then a greedy continuation token by token through the cache, and
/// compares every logit with the float64 oracle that llama.cpp was
/// compared with too.
#[test]
fn imported_language_models_match_the_oracle() {
    for arch in LLAMA_ARCHITECTURES {
        let want = std::fs::read_to_string(testdata(&format!("{arch}/expected.json"))).unwrap();
        let want = Json::parse(&want);
        let b = std::fs::read(testdata(&format!("{arch}/{}", want.get("model").str()))).unwrap();
        let Json::Num(llama_cpp) = want.get("llama_cpp_max_diff") else {
            panic!("{arch}: no llama_cpp_max_diff")
        };
        let llama_cpp: f64 = llama_cpp.parse().unwrap();
        let ids = |key: &str| -> Vec<i32> {
            let ids = want.get(key).arr().iter();
            ids.map(|i| i.u64() as i32).collect()
        };
        let (prompt, greedy) = (ids("prompt_ids"), ids("greedy"));
        let prompt_logits = f32s(&base64(want.get("prompt_logits").str()));
        let vocab = want.get("vocab").u64() as usize;
        // How much further than llama.cpp from the oracle 8-bit activations
        // may be, as for Go's.
        let slack = match arch {
            "qwen3" | "gemma3" => 1.2,
            "phi3" => 1.3,
            _ => 1.0,
        };
        let ways = [(false, false), (true, false), (true, true)];
        for ((a8, f16_cache), fast) in ways.iter().flat_map(|w| [(*w, false), (*w, true)]) {
            let o = LlamaOptions {
                context: 64,
                a8,
                f16_cache,
                ..LlamaOptions::default()
            };
            let mut s = parse(&b).unwrap();
            build_llama(&mut s, &o).unwrap();
            let bytes = s.to_vec(true).unwrap();
            let file = File::parse(&bytes).unwrap();
            let program = Program::load(&file).unwrap().fast_paths(fast);
            let mut session = program.session().unwrap();
            let mut pos = 0;
            let mut forward = |ids: &[i32]| -> Vec<f32> {
                let shape = vec![1, ids.len()];
                let tokens = Tensor {
                    dtype: DType::I32,
                    shape: shape.clone(),
                    data: ids.iter().flat_map(|i| i.to_le_bytes()).collect(),
                };
                let at = pos..pos + ids.len() as i64;
                pos = at.end;
                let positions = Tensor {
                    dtype: DType::I64,
                    shape,
                    data: at.flat_map(|i| i.to_le_bytes()).collect(),
                };
                let feeds = [("tokens", tokens.view()), ("positions", positions.view())];
                let out = session.run(&feeds).unwrap();
                let logits = out.at(0).unwrap();
                assert_eq!(logits.shape, [1, ids.len(), vocab]);
                f32s(logits.data)
            };
            let largest = |v: &[f32]| v.iter().fold(0.0, |m: f64, v| m.max(f64::from(v.abs())));
            // A cache in f16 rounds what it holds, as llama.cpp's does.
            let bound = |v: &[f32]| match (f16_cache, a8 && fast) {
                (false, false) => 2e-5 * largest(v),
                (true, false) => 1.1 * llama_cpp,
                (false, true) => slack * llama_cpp,
                (true, true) => 1.1 * slack * llama_cpp,
            };
            let all = forward(&prompt);
            let d = differ(&all, &prompt_logits);
            assert!(
                d <= bound(&prompt_logits),
                "{arch} {o:?} {fast}: prompt {d}"
            );
            let mut logits = all[all.len() - vocab..].to_vec();
            for (i, &id) in greedy.iter().enumerate() {
                let oracle = f32s(&base64(want.get("greedy_logits").arr()[i].str()));
                let d = differ(&logits, &oracle);
                assert!(d <= bound(&oracle), "{arch} {o:?} {fast}: step {i}: {d}");
                if !f16_cache && !(a8 && fast) {
                    let best = (0..vocab).max_by(|&a, &b| logits[a].total_cmp(&logits[b]));
                    assert_eq!(best, Some(id as usize), "{arch} {o:?}: step {i}");
                }
                logits = forward(&[id]);
            }
        }
    }
}
