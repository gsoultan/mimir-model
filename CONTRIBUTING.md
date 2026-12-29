# Contributing to mim

## Running the tests

In `rust`:

```
cargo fmt --check
cargo clippy --all-targets --all-features -- -D warnings
cargo test --release --all-features
MIM_FUZZ=20 cargo test --release --all-features do_no_harm
```

CI runs these on Linux, macOS and Windows, the tests also without
optimizations and without features, and `cargo doc`. The last line tries
damaged files for 20 times as long as usual, on other files for each number;
a job does that every night. A file that breaks something goes into
`testdata`, with a test that reads it, in the same commit as the fix.

The data in `testdata` was made by oracles that share no code with the crate,
and is not made anew: see [ADR 0010](docs/adr/0010-rust-only.md). If the
kernels disagree with the conformance corpus, fix whichever one disagrees with
the spec; never write what the kernels give into the corpus.

## Changing the spec

The documents under `spec/` are normative. The crate is the reference
implementation of the container and must agree with `spec/container.md`
constant for constant.

- Any normative change (a new field, a new check, a new dtype, a new
  primitive, a change of wording that alters what a reader accepts) needs an
  ADR under `docs/adr/`, numbered in sequence, with Context, Decision and
  Consequences sections. Editorial changes do not.
- A change to `format.rs`, `file.rs`, `dtype.rs` or `error.rs` and the
  matching change to `spec/container.md` or `spec/dtypes.md` go in the same
  commit. Add a case to `rust/tests/container.rs` for every new rejection.
- A proposal for a new primitive must pass the admission rule in
  `spec/primitives.md` section 8: it is admitted only if no composite over
  the existing primitives can express it. Speed is not a reason. Operations
  that are expressible go to `spec/stdlib.md` as named composites.
- A new block dtype needs the byte layout, the bit-exact decode procedure
  in the form used in `spec/dtypes.md`, and test vectors.
- Identifiers are never reused: dtype ids, opcodes, section kinds, hash
  algorithm numbers, flag bits, error codes and composite names with their
  version suffix. A withdrawn identifier stays reserved.
- A change that breaks a file in `testdata/compat` is a major version bump,
  not a fix. See `spec/versioning.md`.

## Commit style

- One logical change per commit. Spec and code for the same change go
  together.
- Subject line in the imperative, under 72 characters, no trailing period:
  `Add q5_0 block dtype`, `Reject sections that overlap the preamble`.
- Body explains why, not what; reference the ADR when there is one.
- No merge commits on pull request branches; rebase on main.

## Style

Spec prose uses RFC 2119 key words, plain sentences, tables for layouts and
byte-offset tables for binary structures. The code is formatted with
`cargo fmt` and passes clippy with the lints of `rust/Cargo.toml`.

## License

Contributions are accepted under the Apache License 2.0 (see `LICENSE`).
By submitting a change you agree that it is licensed under those terms.
