# Mimir Model (.mim)

Mimir Model, mim for short, is an open file format for machine learning
models, and the model format of the [mimir](https://github.com/gsoultan/mimir)
framework and mimir-server. It aims to compete with ONNX and GGUF: smaller to
implement, faster to load, and able to hold any model, from a CNN to an LLM,
for inference and for training. Files end in `.mim`. The format was called
mmf before; readers still accept files written under that name.

> **Status: spec v0.2 draft, with a reference reader and writer in Rust.** The
> design rationale is in [docs/design-notes.md](docs/design-notes.md) and
> [docs/adr](docs/adr); the normative text is in [spec](spec).

The implementation is the crate `mim` in [rust](rust), with no dependencies
unless a feature asks for one. The Go module
`github.com/gsoultan/mimir-model`, which it replaced, ends with v0.5.4 and
can still be fetched at that and older versions
([ADR 0010](docs/adr/0010-rust-only.md)).

## In one paragraph

A model file is a binary container: a 64-byte preamble, a binary index, a
graph written in 33 primitive operations, typed metadata, and the weights in
a page-aligned, memory-mappable region. A standard library defines hundreds of
common operations (GELU, softmax, layer norm, attention) as compositions of
the primitives, each with a name and version so a runtime with a faster
kernel can use it. A runtime that implements the 33 primitives runs every
model. Block-quantized dtypes are specified byte for byte, and the file is
treated as untrusted input throughout.

## Layout of this repository

| path | contents |
| --- | --- |
| `spec/container.md` | the file container: preamble, index, sections, tensors, error codes |
| `spec/graph.md` | the graph section: flat tables, values, ops, subgraphs |
| `spec/primitives.md` | the 33 primitives, `call`, `while`, `if`, variables |
| `spec/stdlib.md` | the standard library of named composites |
| `spec/dtypes.md` | plain and block-quantized element types |
| `spec/metadata.md` | the typed key-value section |
| `spec/training.md` | the training section: optimizer state, hyperparameters and progress, for resuming training |
| `spec/adapters.md` | adapter files: LoRA pairs that fine-tune a base model without copying it |
| `spec/conformance.md` | the primitive conformance corpus and how results are checked |
| `spec/signing.md` | the signature section: Ed25519 signatures over a whole file |
| `spec/versioning.md`, `spec/security.md` | compatibility promise and threat model |
| `rust` | the crate `mim`: reader and writer, kernels of the primitives, interpreter, tokenizers, text generation, importers, exporters, signatures and files on servers; see [rust/README.md](rust/README.md) |
| `rust/src/bin/mim-inspect.rs` | prints a file's index, metadata and graph |
| `rust/src/bin/mim-sign.rs` | makes signing keys, signs files and checks their signatures |
| `rust/src/bin/mim-import.rs` | converts GGUF and safetensors files into mim, byte for byte, optionally with a Llama, Qwen 2 or 3, Gemma 2 or 3 or Phi 3 graph; Hugging Face checkpoints of those language models (renamed and laid out as llama.cpp's GGUF), of Whisper and CLIP, and of BERT, XLM-RoBERTa and Nomic BERT text encoders, with their configs and tokenizers; and ONNX CNNs with their graph |
| `rust/src/bin/mim-export.rs` | writes a mim file as GGUF (tensors and metadata, block types byte for byte) or ONNX (the graph and the weights it reads), for llama.cpp, Ollama and ONNX Runtime |
| `rust/src/bin/mim-run.rs` | generates text with a language model stored as mim |
| `rust/src/bin/mim-bench.rs` | measures file size, open and read time and memory for mim, GGUF and safetensors |
| `testdata/conformance` | the conformance corpus of the primitives, from a float64 oracle |
| `testdata/compat` | files written at each released version and what a reader must see in them (spec/versioning.md section 4) |
| `testdata/onnx` | a small ONNX CNN, its mim conversion and onnxruntime's outputs |
| `testdata/llama`, `qwen2`, `qwen3`, `gemma2`, `gemma3`, `phi3` | a tiny Q4_K_M model of each family and its expected logits |
| `testdata/pytorch` | a CNN, a 1-D convolutional network and GPT- and Llama-style decoders (one with a key-value cache) exported from PyTorch, with PyTorch's outputs |
| `docs/adr` | decision records |
| `docs/benchmarks.md` | how the former Go implementation compared with GGUF, safetensors and llama.cpp |

## Using the crate

```rust
let bytes = mim::read("model.mim")?;      // or mim::map, without reading it
let f = mim::File::parse(&bytes)?;        // validates; copies nothing
let t = f.tensor("layers.0.attn.q.weight").ok_or("missing")?;
let data = f.tensor_data(&t);             // a slice of `bytes`
let g = f.graph()?;                       // validated graph, read in place
```

Writing:

```rust
let mut w = mim::Writer::new();
w.add_tensor("w", mim::DType::F32, &[2, 3], &bytes)?;
w.add_section(mim::SectionKind::GRAPH, true, &graph)?;
w.write_file("model.mim")?;               // temp file, fsync, rename
```

Run `cargo test --release` in `rust` for the test suite, including a
hostile-file corpus, randomly damaged files of every kind, and the primitive
conformance corpus run against the reference kernels. The commands below are
run in `rust` too.

## Conformance

The corpus in `testdata/conformance/primitives` holds 1,330 cases covering
all 33 primitives. Expected results come from an independent oracle that
evaluates the spec's definitions exactly (rational arithmetic, or mpmath at
256 bits) and rounds once to the output dtype, so the spec rather than any
implementation is the source of truth. A runtime in any language can load the
JSON files and check itself; see [spec/conformance.md](spec/conformance.md).

## Importing GGUF and safetensors

```
cargo run --release --bin mim-import -- -bench model.gguf                 # writes model.mim
cargo run --release --bin mim-import -- -o model.mim shard-1.safetensors shard-2.safetensors
```

Tensors are copied without re-quantization: every GGUF block type mim
defines (Q4_0, Q8_0, Q4_K, Q6_K, MXFP4) has the same layout in both formats,
so a quantized tensor decodes to the same bits. GGUF types mim does not yet
define (Q5_K, the IQ types, and others) are rejected by name. Metadata keys
keep their names and types. Neither source format carries a usable graph, so
by default the output holds weights and metadata only. `-bench` reports the
size of each file and the time to open it and read every tensor byte;
`mim-bench` measures the same for any mix of mim, GGUF and safetensors
files. `-mmap` converts without holding the
input in memory.

### Whisper and CLIP from Hugging Face

```
cargo run --release --bin mim-import -- -o whisper-small.mim whisper-small/model.safetensors
cargo run --release --bin mim-import -- -o clip-b32.mim clip-vit-base-patch32/model.safetensors
```

A Hugging Face Transformers checkpoint of Whisper
(`WhisperForConditionalGeneration`, speech to text) or CLIP (`CLIPModel`,
images and text) is described by the side files in its folder:
`config.json`, `generation_config.json`, `preprocessor_config.json` and
`tokenizer.json`. The output gets `general.architecture` (`whisper` or
`clip`), the hyperparameters under that prefix and the tokenizer under
`tokenizer.ggml.*`, so mimir's `audio/whisper` and `vision/clip` packages
run it as it is. The weights keep their Hugging Face names and types.

## Importing ONNX

```
cargo run --release --bin mim-import -- model.onnx                        # writes model.mim, with its graph
```

A float32 ONNX model built from the operators of a convolutional network
converts with its graph, so the output runs as it is: Conv (with groups,
strides, dilations and any padding, including `auto_pad`),
BatchNormalization, Relu, Clip, Sigmoid, Tanh, MaxPool, AveragePool,
GlobalAveragePool, Add, Sub, Mul, Div, Gemm, MatMul, Flatten, Reshape,
Transpose, Concat, Softmax, Identity, Dropout and Constant, from opset 7 to
22. Convolutions become `conv2d.v1` and fully connected layers `linear.v1`;
inference-mode BatchNormalization is folded into a per-channel scale and
shift; pooling is written in primitives. Initializers are stored byte for
byte, and a dimension an input names, such as the batch size, stays
symbolic. Any other operator, data type or attribute is rejected by name.
The protobuf is decoded by the importer itself, which keeps the crate
free of dependencies.

The tests convert `testdata/onnx/tiny-cnn.onnx`, a small classifier that
uses every supported operator, and compare its outputs with onnxruntime's
on two batch sizes: they agree within 1e-5.

## Exporting to GGUF and ONNX

```
cargo run --release --bin mim-export -- -o model.gguf model.mim
cargo run --release --bin mim-export -- -o model.onnx model.mim
```

The format follows the output's extension (or `-format`). The input's
hashes, and its signature if it has one, are checked first.

GGUF (version 3) takes every tensor and metadata key, so a language model
imported from GGUF or from Hugging Face, whose names and keys follow
llama.cpp, loads in llama.cpp and Ollama again. Block types are copied byte
for byte, never re-quantized; integer keys are written as 32-bit where they
fit, floats as float32, as llama.cpp reads them. The graph has no place in
GGUF and is left out, as are the importer's own `import.*` keys. Tensors of
a type ggml lacks (bool, u8, f8, affine4_g64) are refused.

ONNX (opset 18) takes the graph. Each primitive becomes its operator, and
each standard-library composite the operator or short formula that
computes it: matmul, linear and conv2d become MatMul and Conv; softmax,
log_softmax and layer_norm their operators; the activations (sigmoid, tanh,
silu, the GELUs, swiglu, geglu, exp, log, cos, erf, rsqrt) theirs; rms_norm
its body. Block-quantized weights read through dequantize, embedding or
dequant_matmul are decoded to float32 initializers, as ONNX has no block
types. Model-local composites are inlined, and symbolic dimensions become
named dimensions, with shapes that depend on them computed at run time.
Graphs with variables, `while` or `if`, the bitcast and scatter primitives
and composites with no ONNX form (rope, attention, top_k) are refused by
name: export language models to GGUF instead.

The tests export `testdata/onnx/tiny-cnn.mim` and graphs that use every
mapped operation, to the bytes that ONNX Runtime was found to run within
1e-5 to 1e-4 of the reference kernels. A GGUF export of each GGUF fixture parses back
to the same tensors and metadata.

## Models from PyTorch

Save the weights as safetensors, or export the model with `torch.onnx`, and
convert that. The exporter `mim.pytorch`, which wrote mim files directly, was
in Python and is in this repository's history, at the tag v0.5.4. The files it
writes are read and run as before: `testdata/pytorch` has some, and the tests
require PyTorch's outputs of them.

## Running a language model

`-graph` makes a GGUF file of one of these architectures runnable:

| general.architecture | models | sets it apart |
| --- | --- | --- |
| llama | Llama 1 to 3, TinyLlama, Mistral, SmolLM and others in llama.cpp's llama layout | rotates adjacent pairs; Llama 3.1 and later divide frequencies by `rope_freqs` |
| qwen2 | Qwen 2 and 2.5 | biases on the query, key and value projections |
| qwen3 | Qwen 3 (dense) | RMSNorm on each query and key head, heads wider than embedding/heads |
| gemma2 | Gemma 2 | scaled embeddings, GELU-gated MLP, norms after attention and MLP, sliding windows on alternate layers, soft-capped scores and logits |
| gemma3 | Gemma 3 (text) | as Gemma 2 without soft caps, with query and key norms, five local layers to each global one and linear rope scaling on the global ones |
| phi3 | Phi 3, 3.5 and 4 | fused projections, LongRoPE factors and partial rotation |

The importer writes the forward pass as a mim graph from the
hyperparameters in the metadata, with the key-value cache as graph
variables (ADR 0003). Q5_0 blocks, which llama.cpp's K-quant mixes use for
layers whose width is no multiple of 256 (Gemma 3 1B's), become the Q8_0
blocks of the same values.

```
cargo run --release --bin mim-import -- -graph -ctx 2048 tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf
cargo run --release --bin mim-run -- -m tinyllama-1.1b-chat-v1.0.Q4_K_M.mim -p "Once upon a time" -n 64
```

`mim-run` tokenizes the prompt with the tokenizer stored in the metadata
(SentencePiece, or the byte-level BPE of Llama 3, Qwen 2 and 3 and Phi 4),
runs it through the graph in one step and then generates one token per
step. Greedy decoding is the default; `-temp` samples instead. The weights
stay quantized in the mapped file and are decoded row by row inside the
matrix products. By default the matrix products are `dequant_matmul_a8`,
which lets a runtime round the activations to 8 bits, as llama.cpp does, so
that it can multiply in integers: in blocks of 256 for K-quant weights
(`dequant_matmul_a8.v2`) and of 32 for the others (`v1`); `-a8=false`
writes `dequant_matmul.v1`,
computed to float32 accuracy. `-ctx` sets the cache length. The cache is
a variable that starts as zeros, so it takes no space in the file; a
session allocates it when it starts. The cache holds keys and values in
f16 (2 bytes per element, read by `attention.v2`); `-kv f32` keeps them in
float32 instead.

`-slots N` makes the cache hold N sequences of `-ctx` positions each, and
gives the graph a third input, `slots`, naming the sequence of each token.
A server such as mimir-server can then run the next token of several
requests, and the prompts of new ones, through the graph as one block, so
that the matrix products read each weight once for all of them.

The tests check the whole path on a tiny model of each architecture,
quantized to Q4_K_M by llama.cpp: token ids against llama.cpp's tokenizer, and
the logits of a prompt and an eight-token greedy continuation against an
independent float64 NumPy forward pass, which was itself checked against
llama.cpp.

## Running a graph

```rust
let program = mim::interp::Program::load(&f)?.fast_paths(true);
let mut session = program.session()?;     // its variables, such as a KV cache
let y = session.run(&[("x", x)])?.at(0);
```

The interpreter binds symbolic dimensions from the inputs, runs `while`, `if`
and model-local composites, and applies variable updates atomically after each
run. By default every result has the bits of the canonical bodies of the
standard library. With `fast_paths(true)` it uses the tolerances of the spec
to run the matrix products, attention and activations of a transformer in
kernels of their own, with AVX2, AVX-512, AMX or NEON where the CPU has them, while
the weights stay quantized. [rust/README.md](rust/README.md) says how fast that
is, and what the crate does to stay safe.

## Related projects

- [mimir](https://github.com/gsoultan/mimir): ML framework that reads and
  writes mim files.
- [mimir-server](https://github.com/gsoultan/mimir-server): model server that
  serves mim files and converts ONNX and GGUF into them.
