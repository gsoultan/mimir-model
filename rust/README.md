# mim for Rust

A Rust reader and writer for Mimir Model (`.mim`) files, written from the
[spec](../spec) with no dependencies. It reads and writes the
same bytes as the Go reference package in the repository root, and is tested
against the same corpus in [`testdata`](../testdata).

> **Status: step 1 of the port.** The container (preamble, index, sections,
> tensors, hashes), the plain and block dtype table, and the metadata section
> are done. The graph section, the block dequantizers, the training section,
> adapters, the interpreter, tokenizers, importers and exporters follow, one
> pull request each. Signing and remote loading are not ported yet.

```rust
use mim::{DType, File, Writer};

let bytes = mim::read("model.mim")?;
let f = File::parse(&bytes)?;                 // validates; copies nothing
let t = f.tensor("layers.0.attn.q.weight").ok_or("missing")?;
let data = f.tensor_data(&t);                 // a slice of `bytes`
let name = f.metadata()?.get_str("general.name");
f.verify_hashes()?;                           // on request: reads every byte

let mut w = Writer::new();
w.add_tensor("w", DType::F32, &[2, 3], &data)?;
w.write_file("out.mim")?;                     // temporary file, fsync, rename
```

## Rules the crate holds itself to

| rule | how it is checked |
| --- | --- |
| No panic, no crash | `unsafe` is denied everywhere except one small module, `src/sha256_hw.rs`, which calls the CPU's SHA-256 instructions (x86 SHA-NI, Arm SHA2) after a runtime check and touches memory only through fixed-size array references; its output is tested against the FIPS vectors and against the portable code. Clippy denies `unwrap`, `expect`, `panic!`, `unreachable!`, `todo!` and unchecked indexing in library code. Every offset, length and count in a file is checked before use, with overflow-safe arithmetic. `tests/container.rs` rejects the spec's hostile corpus with the spec's error codes and feeds the reader tens of thousands of mutated files. |
| Zero allocation | `tests/alloc.rs` counts allocations with a global allocator: with a reused `Scratch`, parsing a file, looking tensors up, reading tensor bytes and reading metadata allocate nothing. |
| Same bytes as Go | `tests/compat.rs` reads every file of the compatibility corpus and checks it against its `expected.json`; rebuilds each file with this crate's writer and requires the result to be byte-identical to what the Go writer wrote; and re-encodes each metadata section to the same bytes. |
| No hang | No loop depends on a value from the file that has not been bounded first; there is no I/O wait in the crate beyond reading or writing a local file. |
| No data race | No shared mutable state. `File` is a `Copy` view of immutable bytes, so it is `Send` and `Sync`; `verify_hashes` uses scoped threads over disjoint sections. |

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
| verify hashes (SHA-256 of the file) | 0.46 ms, 5 allocs | 0.38 ms, 0 allocs | 1.2× faster |

Both readers hash with the CPU's SHA instructions, so hash verification runs
at the speed of the hardware (about 1.7 GB/s here) in either language. On a
CPU without them this crate falls back to portable Rust, about 270 MB/s on
the same machine.
