# ADR 0010: One implementation, in Rust

Status: accepted. Date: 2026-12. Supersedes ADR 0008.

## Context

The reference implementation of the format began in Go, with a second
runtime in Python that showed the spec stands on its own, and an exporter
from PyTorch. The crate in `rust/` then came to do all that the Go package
and its tools do, and to write the same bytes. mimir-server and mimir's
successor are written in Rust and use the crate. Every change to the format
had to be made three times, and CI ran three toolchains.

## Decision

This repository holds one implementation, the Rust crate. The Go package,
its assembly, the Python runtime, the PyTorch exporter and the scripts that
made the test data are removed. They stay at the tag v0.5.4.

The test data stays, unchanged: the conformance corpus, whose results come
from an oracle that shares no code with any implementation; the
compatibility corpus; the outputs of PyTorch, ONNX Runtime and llama.cpp;
and the digests of what the Go package wrote and computed. The crate is
still held to all of them.

## Consequences

- Go modules that require `github.com/gsoultan/mimir-model` at v0.5.4 or
  before go on working, as Go fetches the tag. There will be no newer
  version of the module.
- A model comes in from GGUF, safetensors or ONNX. One in PyTorch is first
  saved as safetensors or exported with `torch.onnx`.
- The test data cannot be made anew from `main`. New data for a new
  primitive or model family needs a new oracle, or the scripts at v0.5.4.
- The spec is no longer checked by a second implementation in this
  repository. The corpora are what another one is checked with.
