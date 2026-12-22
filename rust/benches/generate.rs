//! Times a language model of 50 million weights, too many for the caches of
//! a CPU: a Llama of 4 layers, 1024 wide, with random weights. The model is
//! written to a file whose name is printed, to time Go on the same with
//! `MIM_MODEL=file go test -bench Generate -run xxx ./interp`.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use mim::import::{build_llama, Format, LlamaOptions, Source, SourceTensor};
use mim::interp::{Program, Session};
use mim::{byte_size, quantize, DType, File, Metadata, Tensor, Value};
use std::time::Instant;

const WIDTH: u64 = 1024;
const HIDDEN: u64 = 2816;
const HEADS: u64 = 16;
const KV_HEADS: u64 = 4;
const LAYERS: u64 = 4;
const VOCAB: u64 = 8192;

fn main() {
    for name in ["q8_0", "q4_0", "q4_k", "q6_k"] {
        let path = format!("{}/generate-{name}.mim", env!("CARGO_TARGET_TMPDIR"));
        model(DType::parse(name).unwrap(), &path);
        println!("{path}");
        let bytes = mim::read(&path).unwrap();
        let file = File::parse(&bytes).unwrap();
        let program = Program::load(&file).unwrap().fast_paths(true);
        for threads in [1, 4] {
            program.with_threads(threads, |w| {
                let mut s = w.session().unwrap();
                run(&mut s, 32, 0);
                let mut prompt = f64::INFINITY;
                for i in 1..8 {
                    prompt = prompt.min(run(&mut s, 32, 32 * i));
                }
                let mut token = f64::INFINITY;
                run(&mut s, 1, 256);
                for i in 0..200 {
                    token = token.min(run(&mut s, 1, 257 + i));
                }
                println!(
                    "{name} on {threads}: {prompt:.1} ms for a prompt of 32, {token:.2} ms a token"
                );
            });
        }
    }
}

/// Runs `n` tokens from a position on, and returns the milliseconds taken.
fn run(s: &mut Session<'_, '_>, n: usize, at: usize) -> f64 {
    let ids = (0..n as i32).flat_map(|i| (i * 7 % 1000).to_le_bytes());
    let positions = (at as i64..).take(n).flat_map(i64::to_le_bytes);
    let ids = Tensor {
        dtype: DType::I32,
        shape: vec![1, n],
        data: ids.collect(),
    };
    let positions = Tensor {
        dtype: DType::I64,
        shape: vec![1, n],
        data: positions.collect(),
    };
    let start = Instant::now();
    s.run(&[("tokens", ids.view()), ("positions", positions.view())])
        .unwrap();
    start.elapsed().as_secs_f64() * 1e3
}

fn model(dtype: DType, path: &str) {
    let mut md = Metadata::new();
    md.insert("general.architecture", Value::String("llama".into()));
    for (key, v) in [
        ("context_length", 512),
        ("embedding_length", WIDTH),
        ("block_count", LAYERS),
        ("feed_forward_length", HIDDEN),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV_HEADS),
        ("rope.dimension_count", WIDTH / HEADS),
        ("vocab_size", VOCAB),
    ] {
        md.insert(format!("llama.{key}"), Value::Uint(v));
    }
    let epsilon = "llama.attention.layer_norm_rms_epsilon";
    md.insert(epsilon.to_string(), Value::Float(1e-5));
    let mut r = 1u64;
    let mut random = move || {
        r ^= r << 13;
        r ^= r >> 7;
        r ^= r << 17;
        r >> 40
    };
    let mut tensors = vec![];
    let mut add = |name: String, dtype: DType, shape: &[u64]| {
        let size = byte_size(dtype, shape).unwrap() as usize;
        let mut data = vec![0; size];
        if matches!(dtype, DType::Q4_K | DType::Q6_K) {
            // Bytes that make no scale infinite or NaN.
            data.fill_with(|| (random() % 48) as u8);
        } else {
            let n = shape.iter().product::<u64>();
            let v: Vec<f32> = (0..n)
                .map(|_| (random() as f32 / (1 << 23) as f32 - 1.0) * 0.05)
                .collect();
            match dtype {
                DType::F32 => data = v.iter().flat_map(|x| x.to_le_bytes()).collect(),
                _ => quantize(dtype, &v, &mut data).unwrap(),
            }
        }
        tensors.push(SourceTensor {
            name,
            dtype,
            shape: shape.to_vec(),
            data: data.into(),
        });
    };
    let kv = WIDTH / HEADS * KV_HEADS;
    add("token_embd.weight".into(), dtype, &[VOCAB, WIDTH]);
    add("output_norm.weight".into(), DType::F32, &[WIDTH]);
    add("output.weight".into(), dtype, &[VOCAB, WIDTH]);
    for i in 0..LAYERS {
        for norm in ["attn_norm", "ffn_norm"] {
            add(format!("blk.{i}.{norm}.weight"), DType::F32, &[WIDTH]);
        }
        for (name, shape) in [
            ("attn_q", [WIDTH, WIDTH]),
            ("attn_k", [kv, WIDTH]),
            ("attn_v", [kv, WIDTH]),
            ("attn_output", [WIDTH, WIDTH]),
            ("ffn_gate", [HIDDEN, WIDTH]),
            ("ffn_up", [HIDDEN, WIDTH]),
            ("ffn_down", [WIDTH, HIDDEN]),
        ] {
            add(format!("blk.{i}.{name}.weight"), dtype, &shape);
        }
    }
    let mut s = Source {
        format: Format::Gguf,
        tensors,
        metadata: md,
        graph: None,
    };
    let o = LlamaOptions {
        a8: true,
        f16_cache: true,
        ..Default::default()
    };
    build_llama(&mut s, &o).unwrap();
    s.write_file(path, true).unwrap();
}
