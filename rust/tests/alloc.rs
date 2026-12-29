//! Counts heap allocations with a global allocator: after the first parse,
//! opening a file, looking tensors up, reading their bytes and reading
//! metadata allocate nothing. It counts the bytes in use too: loading and
//! running a model and letting go of it leaves none behind.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
#![allow(unsafe_code)]

mod common;

use mim::graph::{Attr, Ints};
use mim::import::{build_llama, parse_gguf, LlamaOptions};
use mim::{
    AttrValue, DType, File, GraphScratch, Opcode, Scratch, TrainingScratch, ValueRef, Writer,
};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);
static LIVE: AtomicU64 = AtomicU64::new(0);

// SAFETY: defers to the system allocator; the counter does not allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        LIVE.fetch_add(l.size() as u64, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        LIVE.fetch_sub(l.size() as u64, Relaxed);
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        LIVE.fetch_add(n as u64, Relaxed);
        LIVE.fetch_sub(l.size() as u64, Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn allocs(f: impl FnOnce()) -> u64 {
    let before = ALLOCS.load(Relaxed);
    f();
    ALLOCS.load(Relaxed) - before
}

// One test, so nothing else allocates while it counts.
#[test]
fn warm_paths_allocate_nothing() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../testdata/compat/0.2-0.1/tiny-llama.mim"
    );
    let bytes = mim::read(path).unwrap();
    let sample = common::sample();
    let mut scratch = Scratch::new();
    File::parse_with(&bytes, &mut scratch).unwrap(); // grows the scratch once

    let mut sum = 0u64;
    let n = allocs(|| {
        for data in [&bytes, &sample, &bytes] {
            let f = File::parse_with(data, &mut scratch).unwrap();
            for t in f.tensors() {
                let again = f.tensor(t.name).unwrap();
                sum += f.tensor_data(&again).len() as u64 + again.shape.elems();
            }
            sum += f
                .sections()
                .iter()
                .map(|s| f.section_bytes(&s).len() as u64)
                .sum::<u64>();
            let m = f.metadata().unwrap();
            for (k, v) in m.iter() {
                match m.get(k).unwrap() {
                    ValueRef::Strings(s) => sum += s.iter().map(|x| x.len() as u64).sum::<u64>(),
                    ValueRef::Floats(x) => sum += x.floats().count() as u64,
                    ValueRef::Ints(x) => sum += x.ints().count() as u64,
                    ValueRef::String(s) => sum += s.len() as u64,
                    _ => sum += v.meta_type() as u64,
                }
            }
            assert!(f.tensor("no.such.tensor").is_none());
            assert!(m.get("no.such.key").is_none());
        }
    });
    assert!(sum > 0);
    assert_eq!(n, 0, "warm paths allocated {n} times");

    // Graphs: validating one and walking all of it.
    let f = File::parse(&bytes).unwrap();
    let mut gs = GraphScratch::new();
    f.graph_with(&mut gs).unwrap();
    let mut seen = 0u64;
    let n = allocs(|| {
        let g = f.graph_with(&mut gs).unwrap();
        for sg in g.subgraphs() {
            for op in sg.ops() {
                for id in op.inputs().iter().chain(op.outputs().iter()) {
                    let v = g.value(id as usize).unwrap();
                    seen += v.name.len() as u64 + v.shape.len() as u64;
                }
                for a in op.attrs() {
                    seen += match a.value {
                        AttrValue::Ints(x) => x.iter().count() as u64,
                        AttrValue::String(s) => s.len() as u64,
                        _ => a.key.len() as u64,
                    };
                }
            }
        }
    });
    assert!(seen > 0);
    assert_eq!(n, 0, "graph paths allocated {n} times");

    // The training section, checked against the tensor table and walked.
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../testdata/compat/0.2-0.1/training.mim"
    );
    let training = mim::read(path).unwrap();
    let f = File::parse(&training).unwrap();
    let mut ts = TrainingScratch::new();
    f.training_with(&mut ts).unwrap();
    let mut seen = 0;
    let n = allocs(|| {
        let t = f.training_with(&mut ts).unwrap().unwrap();
        for p in t.params() {
            seen += p.states().map(|s| s.tensor.len()).sum::<usize>();
        }
        assert!(t.hyper("lr", 0).is_some() && t.counter("step").is_some());
    });
    assert!(seen > 0);
    assert_eq!(n, 0, "training paths allocated {n} times");

    // A LoRA adapter, checked and walked.
    let md = mim::lora_metadata(8.0, None).encode().unwrap();
    let mut w = Writer::new();
    w.add_tensor("w.lora_a", DType::F32, &[1, 2], &[0; 8])
        .unwrap();
    w.add_tensor("w.lora_b", DType::F32, &[3, 1], &[0; 12])
        .unwrap();
    w.add_section(mim::SectionKind::METADATA, false, &md)
        .unwrap();
    let adapter = w.to_vec().unwrap();
    let f = File::parse(&adapter).unwrap();
    let n = allocs(|| {
        let a = f.lora().unwrap();
        assert_eq!(a.layers().map(|l| l.output).sum::<usize>(), 3);
    });
    assert_eq!(n, 0, "adapter paths allocated {n} times");

    // Dequantizing on one thread.
    let src = vec![0u8; 8192];
    let mut dst = vec![0f32; 1024];
    let n = allocs(|| {
        for dt in [
            DType::F16,
            DType::BF16,
            DType::Q8_0,
            DType::Q4_0,
            DType::Q4_K,
            DType::Q6_K,
        ] {
            let len = mim::byte_size(dt, &[dst.len() as u64]).unwrap() as usize;
            mim::dequantize(dt, &src[..len], &mut dst).unwrap();
        }
    });
    assert_eq!(n, 0, "dequantize allocated {n} times");

    // Kernels, into tensors the caller holds.
    let x = mim::Tensor::zeros(DType::F32, &[64, 96]).unwrap();
    let mut half = mim::Tensor::zeros(DType::BF16, &[64, 96]).unwrap();
    let mut y = mim::Tensor::zeros(DType::F32, &[64, 96]).unwrap();
    let mut t = mim::Tensor::zeros(DType::F32, &[96, 64]).unwrap();
    let mut sums = mim::Tensor::zeros(DType::F32, &[1, 96]).unwrap();
    let (axes, perm) = (0i64.to_le_bytes(), 1i128.to_le_bytes());
    let ints = |key, b| Attr {
        key,
        value: AttrValue::Ints(Ints::from_le_bytes(b)),
    };
    let to = Attr {
        key: "to",
        value: AttrValue::DType(DType::BF16),
    };
    let mode = Attr {
        key: "mode",
        value: AttrValue::String("add"),
    };
    let n = allocs(|| {
        use mim::kernels::eval;
        let x = [x.view(), x.view()];
        for op in [Opcode::ADD, Opcode::MUL, Opcode::POW] {
            eval(op, [], &x, &mut y.view_mut()).unwrap();
        }
        for op in [Opcode::EXP2, Opcode::SIN, Opcode::SQRT] {
            eval(op, [], &x[..1], &mut y.view_mut()).unwrap();
        }
        eval(Opcode::CAST, [to], &x[..1], &mut half.view_mut()).unwrap();
        let attrs = [ints("perm", &perm)];
        eval(Opcode::PERMUTE, attrs, &x[..1], &mut t.view_mut()).unwrap();
        let attrs = [mode, ints("axes", &axes)];
        eval(Opcode::REDUCE, attrs, &x[..1], &mut sums.view_mut()).unwrap();
    });
    assert_eq!(n, 0, "kernels allocated {n} times");

    // Whole models: once a session has run at a size, running it again at
    // that size allocates nothing, whatever ops the graph has.
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/");
    let mut models: Vec<(String, Vec<u8>)> = [
        "tiny-cnn",
        "tiny-gpt",
        "tiny-llama",
        "tiny-llama-kv",
        "audio",
    ]
    .iter()
    .map(|n| {
        let bytes = mim::read(format!("{root}pytorch/{n}.mim")).unwrap();
        (n.to_string(), bytes)
    })
    .collect();
    // Quantized, with 8-bit activations and a cache in f16.
    let gguf = std::fs::read(format!("{root}llama/tiny-q4km.gguf")).unwrap();
    let mut s = parse_gguf(&gguf).unwrap();
    let o = LlamaOptions {
        context: 64,
        a8: true,
        f16_cache: true,
        ..Default::default()
    };
    build_llama(&mut s, &o).unwrap();
    models.push(("tiny-q4km".into(), s.to_vec(true).unwrap()));
    // Steps long enough to be shared by threads.
    let mut b = common::graphs::Build::new();
    let shape: (DType, &[i64]) = (DType::F32, &[200, 200]);
    let x = b.input(0, "x", shape.0, shape.1);
    let y = b.call(0, "matmul.v1", &[x, x], shape, vec![]);
    let y = b.call(0, "linear.v1", &[y, x], shape, vec![]);
    let y = b.call(0, "swiglu.v1", &[y, x], shape, vec![]);
    b.output(0, "y", y);
    models.push(("products".into(), b.bytes()));
    // A convolution with something after it, and pooling.
    let mut b = common::graphs::Build::new();
    let shape: (DType, &[i64]) = (DType::F32, &[1, 12, 40, 40]);
    let x = b.input(0, "x", shape.0, shape.1);
    let w = b.input(0, "w", shape.0, &[12, 12, 3, 3]);
    let pads = vec![common::graphs::ints("pads", &[1, 1, 1, 1])];
    let y = b.call(0, "conv2d.v1", &[x, w], shape, pads);
    let y = b.op(0, Opcode::ADD, &[y, x], shape, vec![]);
    let half: (DType, &[i64]) = (DType::F32, &[1, 12, 40, 39]);
    let [one, two] = [0, 1].map(|first| {
        let begin = common::graphs::ints("begin", &[0, 0, 0, first]);
        let end = common::graphs::ints("end", &[1, 12, 40, first + 39]);
        b.op(0, Opcode::SHRINK, &[y], half, vec![begin, end])
    });
    let y = b.op(0, Opcode::MAX, &[one, two], half, vec![]);
    b.output(0, "y", y);
    models.push(("pictures".into(), b.bytes()));
    let run_all = |(name, bytes): &(String, Vec<u8>), fast: bool| {
        let file = File::parse(bytes).unwrap();
        let program = mim::interp::Program::load(&file).unwrap().fast_paths(fast);
        let g = program.graph();
        let main = g.main().unwrap();
        let inputs: Vec<(&str, mim::Tensor)> = main
            .inputs()
            .iter()
            .map(|id| {
                let v = g.value(id as usize).unwrap();
                let shape: Vec<usize> = v
                    .shape
                    .dims()
                    .map(|d| if d.is_symbolic() { 4 } else { d.0 as usize })
                    .collect();
                (v.name, mim::Tensor::zeros(v.dtype, &shape).unwrap())
            })
            .collect();
        let feeds: Vec<_> = inputs.iter().map(|(n, t)| (*n, t.view())).collect();
        for threads in [1, 3] {
            program.with_threads(threads, |w| {
                let mut session = w.session().unwrap();
                session.run(&feeds).unwrap();
                let mut bytes = 0;
                let n = allocs(|| {
                    for _ in 0..3 {
                        let out = session.run(&feeds).unwrap();
                        bytes += out.iter().map(|(_, t)| t.data.len()).sum::<usize>();
                    }
                });
                assert!(bytes > 0);
                assert_eq!(
                    n, 0,
                    "running {name} (fast {fast}, {threads} threads) allocated {n} times"
                );
            });
        }
    };
    for (model, fast) in models.iter().flat_map(|m| [(m, false), (m, true)]) {
        // The first time may fill what the standard library keeps.
        run_all(model, fast);
        // A thread lets go of its name a moment after it is waited for.
        let live = || {
            let pause = || std::thread::sleep(std::time::Duration::from_millis(1));
            let looks = (0..20).map(|_| (pause(), LIVE.load(Relaxed)).1);
            looks.min().unwrap()
        };
        let before = live();
        for _ in 0..3 {
            run_all(model, fast);
        }
        assert_eq!(live(), before, "{} (fast {fast}) leaks", model.0);
    }

    // Writing text with a language model: a token at a time, picked and drawn.
    let (_, bytes) = models.iter().find(|m| m.0 == "tiny-q4km").unwrap();
    let file = File::parse(bytes).unwrap();
    let model = mim::generate::LanguageModel::load(&file).unwrap();
    model.program().with_threads(3, |w| {
        let mut g = model.generation(w.session().unwrap());
        g.feed(&[1, 362, 366]).unwrap();
        g.feed(&[267]).unwrap();
        let mut greedy = mim::generate::Sampler::greedy();
        let mut drawn = mim::generate::Sampler::new(0.8, 1);
        let mut id = 318;
        let n = allocs(|| {
            for _ in 0..20 {
                id = greedy.pick(g.feed(&[id]).unwrap());
                id = drawn.pick(g.feed(&[id]).unwrap());
            }
        });
        assert_eq!(n, 0, "generating allocated {n} times");
    });

    // Tokenizers, with an encoder and buffers that have grown once: words it
    // remembers, words it does not, and one too long to remember.
    let text = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/README.md")).unwrap();
    let word = "abc".repeat(1000);
    for name in ["llama", "qwen2", "spm-inner-marks", "bpe-llama-bpe"] {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/tokenizer/");
        let bytes = mim::read(format!("{root}{name}.mim")).unwrap();
        let file = File::parse(&bytes).unwrap();
        let tok = mim::Tokenizer::new(&file.metadata().unwrap()).unwrap();
        let mut encoder = mim::tokenizer::Encoder::new();
        let (mut ids, mut back) = (vec![], vec![]);
        let mut run = || {
            for s in [&text, &word] {
                ids.clear();
                tok.encode(s, true, &mut encoder, &mut ids).unwrap();
                back.clear();
                tok.decode(&ids, &mut back);
            }
        };
        run();
        assert_eq!(allocs(run), 0, "tokenizing with {name} allocated");
    }

    // A failed parse allocates only its error message.
    let mut bad = sample.clone();
    bad[0] = b'X';
    let n = allocs(|| assert!(File::parse_with(&bad, &mut scratch).is_err()));
    assert!(n <= 8, "a failed parse allocated {n} times");
}
