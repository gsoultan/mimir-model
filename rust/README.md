# mim for Rust

A Rust reader and writer for Mimir Model (`.mim`) files, written from the
[spec](../spec) with no dependencies. It reads and writes the
same bytes as the Go reference package in the repository root, and is tested
against the same corpus in [`testdata`](../testdata).

> **Status: step 2 of the port.** The container (preamble, index, sections,
> tensors, hashes), the dtype table, the metadata section, the dequantizers
> for every dtype and the graph section are done. The training section,
> adapters, the interpreter, tokenizers, importers and exporters follow, one
> pull request each. Signing and remote loading are not ported yet.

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
f.verify_hashes()?;                           // on request: reads every byte

let mut w = Writer::new();
w.add_tensor("w", DType::F32, &[2, 3], &data)?;
w.write_file("out.mim")?;                     // temporary file, fsync, rename
```

## Rules the crate holds itself to

| rule | how it is checked |
| --- | --- |
| No panic, no crash | `unsafe` is denied everywhere except one small module, `src/sha256_hw.rs`, which calls the CPU's SHA-256 instructions (x86 SHA-NI, Arm SHA2) after a runtime check and touches memory only through fixed-size array references; its output is tested against the FIPS vectors and against the portable code. Clippy denies `unwrap`, `expect`, `panic!`, `unreachable!`, `todo!` and unchecked indexing in library code. Every offset, length and count in a file is checked before use, with overflow-safe arithmetic. `tests/container.rs` rejects the spec's hostile corpus with the spec's error codes and feeds the reader tens of thousands of mutated files; `tests/graph.rs` does the same to graphs, and nests subgraphs 200,000 deep on a 128 KiB stack. |
| Zero allocation | `tests/alloc.rs` counts allocations with a global allocator: with a reused `Scratch`, parsing a file, looking tensors up, reading tensor bytes and reading metadata allocate nothing; nor do validating and walking a graph with a reused `GraphScratch`, or `dequantize`. |
| Same bytes as Go | `tests/compat.rs` reads every file of the compatibility corpus and checks it against its `expected.json`; rebuilds each file with this crate's writer and requires the result to be byte-identical to what the Go writer wrote; and re-encodes each metadata section to the same bytes. `tests/graph.rs` does so for each graph section. `tests/quant.rs` decodes the conformance corpus and the GGUF golden vectors bit for bit, and compares digests of every dequantizer's output with the ones `quant_digest_test.go` checks in Go. |
| No hang | No loop depends on a value from the file that has not been bounded first; rows a graph shares are budgeted, so checking one is linear in its size; there is no I/O wait in the crate beyond reading or writing a local file. |
| No data race | No shared mutable state. `File` is a `Copy` view of immutable bytes, so it is `Send` and `Sync`; `verify_hashes` and `dequantize_par` use scoped threads over disjoint slices. |

## Speed against the Go reader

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
