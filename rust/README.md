# mim for Rust

A Rust reader and writer for Mimir Model (`.mim`) files, written from the
[spec](../spec) with no dependencies but for three optional features. It is the
reference implementation, in the place of a Go package that this repository
held up to the tag v0.5.4: it reads and writes the same bytes, and is tested
against the same corpus in [`testdata`](../testdata).

It has the container (preamble, index, sections, tensors, hashes), the dtype
table and dequantizers, the metadata, graph and training sections, LoRA
adapters, the kernels of the 33 primitives, an interpreter with the standard
library and with fast paths on one or several cores, the tokenizers, text
generation, importers, exporters, signatures, reading from URLs, and
command-line tools for these.

```rust
use mim::{DType, File, Writer};

let bytes = mim::read("model.mim")?;
let f = File::parse(&bytes)?;                 // validates; copies nothing
let t = f.tensor("layers.0.attn.q.weight").ok_or("missing")?;
let data = f.tensor_data(&t);                 // a slice of `bytes`
let name = f.metadata()?.get_str("general.name");
let g = f.graph()?;                           // validated; read in place
let ops = g.main().map_or(0, |main| main.num_ops());
let mut row = vec![0f32; 4096];
mim::dequantize(DType::Q4_K, block_bytes, &mut row)?; // any dtype to f32
mim::kernels::eval(mim::Opcode::ADD, [], &[a, b], &mut sum)?; // one primitive
let program = mim::interp::Program::load(&f)?; // the graph, ready to run
let mut session = program.session()?;         // its variables, such as a KV cache
let logits = session.run(&[("tokens", tokens)])?.at(0); // allocates once per size
let tok = mim::Tokenizer::new(&f.metadata()?)?; // SentencePiece or byte-level BPE
tok.encode("Once upon a time", true, &mut encoder, &mut ids)?;
let step = f.training()?.and_then(|t| t.counter("step")); // to resume training
f.verify_hashes()?;                           // on request: reads every byte

let mut w = Writer::new();
w.add_tensor("w", DType::F32, &[2, 3], &data)?;
w.write_file("out.mim")?;                     // temporary file, fsync, rename
```

`cargo run --release --bin mim-inspect -- -graph -meta model.mim` prints what a
file holds. It does not read the weights unless
`-verify` asks for their hashes.

`cargo run --release --bin mim-import -- model.gguf` converts a GGUF,
safetensors or ONNX file; `mim::import` does it from code. `-graph` adds a runnable graph to a GGUF file
or a Hugging Face checkpoint of the Llama, Qwen 2 and 3, Gemma 2 and 3 and
Phi 3 families. It reads its inputs, which needs memory for the whole model;
with `-mmap` it has the system map them instead, and nobody may change them
meanwhile.

`cargo run --release --bin mim-export -- -o model.gguf model.mim` writes GGUF,
or ONNX with `-o model.onnx`; `mim::export` does it from code, to any
`io::Write`, without copying the weights. It checks the hashes of the input,
and its signature if it is built with the `sign` feature; if not, it says so.

`cargo run --release --bin mim-run -- -m tinyllama.mim -p "Once upon a time"`
writes text with a language model imported with `-graph`, and says on standard
error how fast it went. It uses all cores unless `-threads` says how many, and
writes the most likely text unless `-temp` is above 0. `mim::generate` does it
from code.

`cargo run --release --bin mim-bench -- model.gguf model.mim` measures how fast
files open and are read, and the memory that takes, each time in a new process.

## Files on servers

With the `remote` feature, off by default, `mim-inspect` and `mim-run` take
`http://` and `s3://bucket/key` URLs where they take a file, and with `tls`
`https://` ones too. `mim::remote` does it from code: it asks for byte
ranges, the index first and then only the tensors that are wanted, several at
a time and straight into memory.

```rust
use mim::{interp::Until, remote::Remote};

let until = Until::default();                 // or a deadline, or a stop flag
let mut r = Remote::open("http://models.local/llama.mim", &until)?;
let q = r.tensor("layers.0.attn.q.weight", &until)?; // fetches this one
r.fetch_graph(&until)?;                       // all that the graph uses
let program = mim::interp::Program::load(&r.file()?)?;
```

`remote` brings in [kinetio-http](https://github.com/gsoultan/kinetio-http),
which has no dependencies but [kinetio](https://github.com/gsoultan/kinetio).
Each request at a time is made by a thread with a kinetio runtime of its own,
so the calls here stay blocking ones. `tls` adds `rustls`, with `aws-lc-rs`,
and the root certificates of `webpki-roots`; building it needs a C compiler.
`SSL_CERT_FILE` names other roots. `HTTP_PROXY`, `HTTPS_PROXY` and `NO_PROXY`
are followed. S3 requests are signed with the usual `AWS_` variables, and
`AWS_ENDPOINT_URL` names another store that speaks the protocol. A
`remote::Source` of the caller's reads from anywhere else, and needs no feature.

`remote::download` keeps a whole file in a directory, as does `mim-run
-cache DIR`. The next start asks the server only whether the file is still the
same version, by its `ETag`, and reads the copy.

A file that changes while it is read, a server that does not answer range
requests, and one that sends something other than it was asked for are errors.
Failed requests are tried again a few times.

## Signatures

The `sign` feature, off by default, adds `File::verify_signature`,
`Writer::sign`, `SigningKey` and the `mim-sign` tool. It brings in `ed25519-dalek`: hand-written
cryptography is not worth the risk.

```sh
cargo run --release --features sign --bin mim-sign -- -keygen team
cargo run --release --features sign --bin mim-sign -- -key team.key model.mim
cargo run --release --features sign --bin mim-sign -- -verify -trust team.pub model.mim
```

Without the feature, `File::signed_message` and `Writer::sign_with` read and
write signed files with an Ed25519 of the caller's.

## Fast paths and threads

By default every result has the bits of the standard library's canonical
bodies. `fast_paths(true)` lets a program use the spec's tolerances to run
language models faster: weights are multiplied while still quantized, and
activations are quantized where the graph allows it. Weights in q4_k and q6_k
are multiplied 16 rows at a time by as many tokens, in the tiles of a CPU that
has them (Intel's AMX), and attention takes many queries at once. Convolutions
and pooling run in vector registers, together with the elementwise operations
that follow them. Other elementwise operations that compute one value between
them, such as the body of a sigmoid, are one step too. Where a multiply and an
add are fused, plain Rust computes the same bits on a CPU that has no
instruction for it. The results stay within the tolerances the graph declares,
and are the same bits on every CPU and for any number of threads. `with_threads` shares the large steps of a run among
the threads it starts, and stops them when it returns:

```rust
let program = Program::load(&f)?.fast_paths(true);
program.with_threads(4, |workers| {
    let mut session = workers.session()?;
    // session.run(…) as usual
    Ok::<_, mim::Error>(())
})?;
```

A key-value cache whose old value nothing reads any more changes in place
instead of being copied, and is put back as it was if the run fails.

## Rules the crate holds itself to

| rule | how it is checked |
| --- | --- |
| No panic, no crash | `unsafe` is denied everywhere except three modules: `src/map.rs`, which has the system map a file into memory, for `mim::map` alone, whose caller must see to it that nobody changes the file meanwhile; `src/sha256_hw.rs` for the CPU's SHA-256 instructions (x86 SHA-NI, Arm SHA2); and `src/simd.rs` for its vector instructions (x86 AVX2 with FMA, and AVX-512; Arm NEON with dot products, in `src/simd/arm.rs`) and its tiles (AMX, on Linux, which is asked once for leave to use them). The last two check at run time that the CPU has them, and what they offer the rest of the crate takes references to arrays of a fixed size, never pointers. Tiles are multiplied in assembly, and three of Arm's instructions are written in it, as Rust has no stable functions for them yet. `sha256_hw.rs` is tested against the FIPS vectors and the portable code, `simd.rs` to give the same bits as portable code for every operation. Clippy denies `unwrap`, `expect`, `panic!`, `unreachable!`, `todo!` and unchecked indexing in library code. Every offset, length and count in a file is checked before use, with overflow-safe arithmetic. `tests/container.rs` rejects the spec's hostile corpus with the spec's error codes and feeds the reader tens of thousands of mutated files; `tests/graph.rs` and `tests/training.rs` do the same to their sections; `tests/conformance.rs` runs 150,000 random operations on random tensors; `tests/interp.rs` damages the graphs of real models and runs them (2,400 of them, and with `MIM_FUZZ=300` 720,000); `tests/fuse.rs` runs 6,000 random networks of convolutions and pooling; `tests/tokenizer.rs` makes 3,000 vocabularies of nonsense; `tests/import.rs` imports 44,000 damaged models and checkpoints, `tests/export.rs` exports 25,600 damaged files, and `tests/source.rs` reads 3,000 damaged files piece by piece, and `tests/remote.rs` is lied to by servers; graphs are tested with subgraphs nested 200,000 deep on a 128 KiB stack. A job tries other damaged files every night, 300 to 30,000 times as many. |
| No leak | `tests/alloc.rs` counts the bytes in use too: loading eight models, running them on one and three threads and letting go of them leaves none behind. |
| Zero allocation | `tests/alloc.rs` counts allocations with a global allocator: with a reused `Scratch`, parsing a file, looking tensors up, reading tensor bytes and reading metadata allocate nothing; nor do validating and walking a graph or a training section with a reused scratch, reading a LoRA adapter, `dequantize`, a kernel writing to a tensor the caller holds, or running any of the PyTorch test models or an imported language model again at a size the session has run, exactly or on the fast paths, on one thread or three, writing text a token at a time, or encoding and decoding text with an `Encoder` and buffers that have grown once. |
| Same bytes as the releases | `tests/compat.rs` reads every file of the compatibility corpus and checks it against its `expected.json`, runs its graphs, and requires the recorded results; rebuilds each file with this crate's writer and requires the same bytes; and re-encodes each metadata section to the same bytes. `tests/graph.rs` and `tests/training.rs` do so for the graph and training sections. `tests/quant.rs` decodes the conformance corpus and the GGUF golden vectors bit for bit, and compares digests of every dequantizer's output with those of the Go package. `tests/conformance.rs` runs the kernels on the corpus's cases for every primitive, and `tests/digests.rs` compares digests of 460 kernel results with those of the Go package. `tests/composites.rs` runs 269 calls of the standard library and requires the bits that Go's canonical bodies give (`testdata/composites.txt`), and `tests/interp.rs` runs the models exported from PyTorch and ONNX within the recorded tolerances of what those compute, and 300 random graphs against their ops one by one. `tests/tokenizer.rs` checks the ids llama.cpp gives for the GGUF test models, and digests of 11,000 random texts under 11 vocabularies with those of the Go package; `tests/inspect.rs` does so for the output of `mim-inspect`. `tests/import.rs` converts 8,000 damaged GGUF and safetensors files, 60 language models, 48 Hugging Face checkpoints and 115 ONNX models, plain and damaged, to the bytes the Go importers wrote or refuses them as those did; runs the ONNX ones within 1e-5 of ONNX Runtime; and runs a language model of each family, prompt and continuation, within 2e-5 of the float64 oracle that llama.cpp was compared with, also with several sequences in one cache. `tests/generate.rs` writes text with each, from code and with `mim-run`, and gets the oracle's tokens. `tests/export.rs` exports 151 files as GGUF and as ONNX to the bytes the Go exporters wrote, whose ONNX models ran in ONNX Runtime within 1e-6 of the reference kernels. |
| No hang | No loop depends on a value from the file that has not been bounded first; rows a graph shares are budgeted, so checking one is linear in its size; the interpreter bounds the iterations of a loop and the memory of a session, and `run_until` stops a run, also inside a long step, at a deadline or when a flag is set; a worker thread waits only for the next step or the end of `with_threads`, and a session that finds the workers busy computes alone instead of waiting. Every wait for a server has a bound, also when it sends a byte at a time, and ends early at a deadline or when a flag is set; `tests/remote.rs` reads from servers that are silent, slow, endless or gone. |
| No data race | No shared mutable state. `File` is a `Copy` view of immutable bytes, so it is `Send` and `Sync`; `verify_hashes` and `dequantize_par` use scoped threads over disjoint slices. A `Program` is shared by threads, each with a `Session` of its own; the plans it keeps are behind a `Mutex`. The workers of `with_threads` borrow a step's memory under an `RwLock` and are written without `unsafe`, so the compiler rules races out; `tests/threads.rs` requires the same bits from 1 to 16 threads and runs several sessions on one pool at once. |

## Speed against the Go version

These compare the crate with the Go package at v0.5.4, whose benchmarks are at
that tag.

`cargo bench --bench container` and `go test -bench Container -run xxx .` time
the same operations on `testdata/compat/0.2-0.1/tiny-llama.mim` (22 tensors,
647 KiB). On a 4-core 2.1 GHz Xeon (x86-64, Linux):

| operation | Go | Rust | |
| --- | ---: | ---: | --- |
| parse and validate | 1480 ns, 3 allocs | 457 ns, 0 allocs | 3.2× faster |
| look up all 22 tensors by name | 3542 ns, 44 allocs | 473 ns, 0 allocs | 7.5× faster |
| read all 22 tensors' data | 2163 ns, 44 allocs | 300 ns, 0 allocs | 7.2× faster |
| metadata (validate; Go also decodes) | 24819 ns, 456 allocs | 3984 ns, 0 allocs | 6.2× faster |
| graph (validate; Go also decodes) | 26816 ns, 565 allocs | 7237 ns, 0 allocs | 3.7× faster |
| verify hashes (SHA-256 of the file) | 0.46 ms, 5 allocs | 0.38 ms, 0 allocs | 1.2× faster |

Both readers hash with the CPU's SHA instructions, so hash verification runs
at the speed of the hardware (about 1.7 GB/s here) in either language. On a
CPU without them this crate falls back to portable Rust, about 270 MB/s on
the same machine.

`mim::read` reads a large file on several threads: 1 GB that the system has
in memory in 146 ms, where one thread takes 368 ms.
`mim::map` opens a file of any size in about 0.01 ms: the system reads each
part when it is first used. `mim-run -mmap` does this, and has the system start
reading at once. A model of 785 MB gives its first token after 48 ms instead of
108 ms if the system has it in memory, and after 250 ms instead of 280 ms if it
is still on the disk. In return nobody may change the
file while it is open. Cutting it short crashes the process, except on Windows,
which prevents it.

`cargo bench --bench quant` and `go test -bench DequantizeAll -run xxx .`
decode 4,194,304 elements to f32, both on 4 threads, on the same machine:

| dtype | Go | Rust | |
| --- | ---: | ---: | --- |
| f16 | 2.06 ms | 0.94 ms | 2.2× faster |
| bf16 | 1.92 ms | 0.55 ms | 3.5× faster |
| q8_0 | 1.38 ms | 0.39 ms | 3.5× faster |
| q4_0 | 1.34 ms | 0.63 ms | 2.1× faster |
| q4_k | 2.01 ms | 0.41 ms | 4.9× faster |
| q6_k | 3.07 ms | 0.52 ms | 6.0× faster |
| mxfp4 | 1.79 ms | 0.74 ms | 2.4× faster |
| affine4_g64 | 1.45 ms | 0.40 ms | 3.7× faster |

These run at 18 to 43 GB/s of f32 written, near what memory takes on this
machine, so timings vary by tens of percent between runs.

`cargo bench --bench state` and `go test -bench State -run xxx .` read the
training state (AdamW, 288 parameters, 864 tensors) and a LoRA adapter (288
pairs) of a 32-layer model, checking every name against the tensor table:

| operation | Go | Rust | |
| --- | ---: | ---: | --- |
| training section | 347 µs, 3199 allocs | 42 µs, 0 allocs | 8.2× faster |
| LoRA adapter | 212 µs, 2324 allocs | 18 µs, 0 allocs | 12× faster |

`cargo bench --bench kernels` and `go test -bench Primitives -run xxx ./interp`
run one primitive over 1024×1024 elements. Go is its interpreter with the
fast paths on, running a graph of that one operation; most operations have no
fast path there and run on its reference kernels. Rust is `kernels::eval` on
one thread, writing to a buffer it is given:

| operation | Go | Rust | |
| --- | ---: | ---: | --- |
| add, f32 | 0.91 ms | 0.45 ms | 2.0× faster |
| mul, bf16 | 106 ms | 0.34 ms | 320× faster |
| add, i32 | 43 ms | 0.54 ms | 81× faster |
| less than, f32 | 52 ms | 0.40 ms | 130× faster |
| sqrt, f32 | 40 ms | 0.29 ms | 140× faster |
| exp2, f32 | 62 ms | 13 ms | 4.8× faster |
| sin, f32 | 55 ms | 7.4 ms | 7.5× faster |
| cast f32 to bf16 | 42 ms | 2.6 ms | 16× faster |
| cast i32 to f32 | 27 ms | 1.2 ms | 23× faster |
| transpose, f32 | 17 ms | 1.2 ms | 14× faster |
| sum of rows, f32 | 2.7 ms | 0.81 ms | 3.4× faster |
| sum of columns, f32 | 2.1 ms | 0.67 ms | 3.1× faster |

`cargo bench --bench interp` and `go test -bench Models -run xxx ./interp`
run the small models of `testdata/pytorch`. Go's canonical bodies and Rust's
exact paths give the same bits. The fast paths of both round differently,
within the spec's tolerances. Go's use AVX assembly and 4 threads; Rust here
is one thread:

| model | Go, canonical | Rust, exact | | Go, fast paths | Rust, fast paths | |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| tiny-cnn | 114 ms | 1.24 ms | 92× faster | 0.52 ms | 0.082 ms | 6.3× faster |
| tiny-gpt | 98 ms | 0.25 ms | 380× faster | 9.2 ms | 0.076 ms | 120× faster |
| tiny-llama | 15.9 ms | 0.073 ms | 220× faster | 0.074 ms | 0.031 ms | 2.4× faster |
| tiny-llama-kv | 19.3 ms | 0.083 ms | 230× faster | 0.112 ms | 0.040 ms | 2.8× faster |
| audio | 9.0 ms | 0.048 ms | 180× faster | 2.5 ms | 0.014 ms | 180× faster |

Go allocates 35 to 1,892 times a run on its fast paths, and Rust not at all.

`cargo bench --bench pictures` times convolutional networks: one in the shape
of ResNet-18 with random weights, at 224×224, which it writes to an ONNX file
for other programs to read, and the small CNN of `testdata/onnx`, at 16×16.
These are the same two files in ONNX Runtime 1.32, Go and Rust, one after the
other in a new order each time; medians, in milliseconds:

| model | threads | ONNX Runtime | Go | Rust | against ONNX Runtime | against Go |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| ResNet-18 | 1 | 29.1 | 50.5 | 42.6 | 1.5× slower | 1.2× faster |
| ResNet-18 | 4 | 9.3 | 15.9 | 13.4 | 1.4× slower | 1.2× faster |
| ResNet-18, first run | 4 | 11.1 | 100.2 | 19.6 | 1.8× slower | 5.1× faster |
| small CNN | 1 | 0.024 | 0.009 | 0.022 | 1.1× faster | 2.4× slower |
| small CNN, batch of 8 | 1 | 0.092 | 0.057 | 0.113 | 1.2× slower | 2.0× slower |

The largest output of the ResNet is 30, and Rust and ONNX Runtime differ by at
most 0.000015. ONNX Runtime is ahead on the ResNet, and Go is on the small
one, where most of Rust's time goes into convolutions and pooling of very
small images. Before the fast paths, the ResNet took this crate 5,100 ms on one core.

`mim-run` with a language model of TinyLlama's size and shape (1.1 billion
random weights in Q4_K_M, 637 MiB), against the Go `mim-run` and llama.cpp
(llama-cpp-python 0.3.38, built on the machine): medians of 5 runs, the
programs in turn, 64 tokens written with 4 threads and 32 with one. "Before"
is this crate without the products and the attention described above:

| | Go | llama.cpp | Rust, before | Rust |
| --- | ---: | ---: | ---: | ---: |
| 38-token prompt, 1 thread | 134 tokens/s | 169 tokens/s | 32 tokens/s | 165 tokens/s |
| 38-token prompt, 4 threads | 330 tokens/s | 158 tokens/s | 90 tokens/s | 346 tokens/s |
| 741-token prompt, 4 threads | 408 tokens/s | 238 tokens/s | 72 tokens/s | 485 tokens/s |
| writing after the short one, 1 thread | 13.4 tokens/s | 9.0 tokens/s | 11.5 tokens/s | 14.8 tokens/s |
| writing after the short one, 4 threads | 42.8 tokens/s | 28.9 tokens/s | 35.4 tokens/s | 44.7 tokens/s |
| writing after the long one, 4 threads | 40.9 tokens/s | 24.7 tokens/s | 33.5 tokens/s | 44.2 tokens/s |
| CPU time, long prompt and 64 tokens | 12.6 s | 24.4 s | 41.3 s | 10.4 s |
| most memory, short prompt | 647 MiB | 1312 MiB | 735 MiB | 657 MiB |
| most memory, long prompt | 990 MiB | 1360 MiB | 1624 MiB | 826 MiB |
| loading | 7 ms | 233 ms | 110 ms | 110 ms |

Go loads faster because it maps the file. Rust reads it, unless `-mmap` tells
it that nobody will change the file meanwhile. The memory of all four includes
the 637 MiB of the file. The machine is shared with others, and the same
program varies by 10 to 20% from run to run.

`cargo bench --bench generate` makes a Llama with a key-value cache
(4 layers of width 1024, 61 M weights), and times reading a prompt of 32
tokens and generating one, both on fast paths. `MIM_MODEL=<file> go test
-bench Generate -run xxx ./interp` times Go on the same files. The least of
many runs, in turn; the machine's timings vary by tens of percent:

| weights | threads | what | Go | Rust | |
| --- | ---: | --- | ---: | ---: | --- |
| q8_0 | 1 | prompt | 78.1 ms | 53.9 ms | 1.4× faster |
| q8_0 | 1 | token | 7.33 ms | 3.11 ms | 2.4× faster |
| q8_0 | 4 | prompt | 23.1 ms | 18.4 ms | 1.3× faster |
| q8_0 | 4 | token | 1.50 ms | 1.35 ms | 1.1× faster |
| q4_0 | 1 | prompt | 105 ms | 54.8 ms | 1.9× faster |
| q4_0 | 1 | token | 30.9 ms | 3.09 ms | 10.0× faster |
| q4_0 | 4 | prompt | 34.3 ms | 19.8 ms | 1.7× faster |
| q4_0 | 4 | token | 11.4 ms | 1.32 ms | 8.7× faster |
| q4_k | 1 | prompt | 10.6 ms | 9.2 ms | 1.2× faster |
| q4_k | 1 | token | 2.14 ms | 1.91 ms | 1.1× faster |
| q4_k | 4 | prompt | 5.07 ms | 4.70 ms | 1.1× faster |
| q4_k | 4 | token | 0.95 ms | 0.79 ms | 1.2× faster |
| q6_k | 1 | prompt | 14.2 ms | 8.9 ms | 1.6× faster |
| q6_k | 1 | token | 2.71 ms | 3.02 ms | 1.1× slower |
| q6_k | 4 | prompt | 5.59 ms | 4.90 ms | 1.1× faster |
| q6_k | 4 | token | 1.08 ms | 1.29 ms | 1.2× slower |

Rust allocates nothing here, and Go 21 to 984 times a run. Both multiply q4_k
and q6_k weights in the matrix unit (AMX) of this Xeon; Rust did not before,
and took 35 and 57 ms for these prompts on one thread. The other formats do
not use it yet. Go is ahead on single tokens in q6_k. Before the fast paths,
one token took this crate about 120 ms on one core.

The same model with weights that are plain floats. "Before" is this crate when
it multiplied one row of weights at a time, timed on the same machine on an
earlier day; Go and Rust ran in turn, and the least of three rounds counts:

| weights | threads | what | Go | Rust, before | Rust | against Go |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| f32 | 1 | prompt | 109 ms | 271 ms | 42.1 ms | 2.6× faster |
| f32 | 1 | token | 17.3 ms | 27.5 ms | 18.2 ms | 1.1× slower |
| f32 | 4 | prompt | 31.7 ms | 144 ms | 15.6 ms | 2.0× faster |
| f32 | 4 | token | 4.41 ms | 6.5 ms | 3.78 ms | 1.2× faster |
| bf16 | 1 | prompt | 147 ms | 209 ms | 37.3 ms | 3.9× faster |
| bf16 | 1 | token | 12.3 ms | 12.1 ms | 6.59 ms | 1.9× faster |
| bf16 | 4 | prompt | 46.3 ms | 90 ms | 14.4 ms | 3.2× faster |
| bf16 | 4 | token | 2.91 ms | 4.1 ms | 2.53 ms | 1.2× faster |
| f16 | 1 | prompt | 172 ms | 203 ms | 35.7 ms | 4.8× faster |
| f16 | 1 | token | 9.50 ms | 18.6 ms | 6.48 ms | 1.5× faster |
| f16 | 4 | prompt | 54.6 ms | 119 ms | 13.5 ms | 4.0× faster |
| f16 | 4 | token | 2.73 ms | 9.2 ms | 2.43 ms | 1.1× faster |

`cargo bench --bench tokenizer` and `go test -bench Tokenize -run xxx
./tokenizer` encode 21 KB of English prose with the small vocabularies of two
test models, and decode it again:

| operation | Go | Rust | |
| --- | ---: | ---: | --- |
| SentencePiece, encode | 2.90 ms, 39 allocs | 0.111 ms, 0 allocs | 26× faster |
| SentencePiece, decode | 2.16 ms, 33845 allocs | 0.084 ms, 0 allocs | 26× faster |
| byte-level BPE, encode | 0.448 ms, 8 allocs | 0.157 ms, 0 allocs | 2.9× faster |
| byte-level BPE, decode | 0.648 ms, 17689 allocs | 0.083 ms, 0 allocs | 7.8× faster |

Both remember the tokens of words they have seen, Go for byte-level BPE only.

`cargo bench --bench import` and `go test -bench Import -run xxx ./importer`
convert the small test models in memory, section hashes included; the last two
rows go the other way (`go test -bench Export -run xxx ./export`):

| model | Go | Rust | |
| --- | ---: | ---: | --- |
| Llama, GGUF with a graph (641 KB) | 1.65 ms, 1397 allocs | 0.59 ms | 2.8× faster |
| Whisper, Hugging Face (188 KB) | 0.80 ms, 2329 allocs | 0.23 ms | 3.4× faster |
| CNN, ONNX (8 KB) | 0.63 ms, 2596 allocs | 0.26 ms | 2.3× faster |
| Llama, to GGUF | 0.83 ms, 2092 allocs | 0.032 ms | 26× faster |
| CNN, to ONNX | 0.71 ms, 7970 allocs | 0.33 ms | 2.2× faster |

For the first two, hashing the output takes about half of Rust's time. Importing and
exporting are the one part of the crate that allocates as it goes: a conversion
runs once.
