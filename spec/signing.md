# mim signatures v0.1

Status: draft. This document defines the signature section (section kind 6,
since container 0.3): an Ed25519 signature that tells a reader who produced
a file and that nothing in it changed since. The reference implementation
is `rust/src/sign.rs`; `mim-sign` makes keys, signs files and checks them.

The key words MUST, MUST NOT, REQUIRED, SHALL, SHALL NOT, SHOULD, SHOULD NOT,
RECOMMENDED, MAY and OPTIONAL are to be interpreted as described in RFC 2119.

## 1. Why

Section hashes (spec/container.md section 5.3) catch damage, but whoever can
replace a file can replace its hashes too (spec/security.md section 5).
Models reach a runtime from uploads, rented GPU machines and model hubs, so a
runtime needs to tell the file someone it trusts produced from one that was
swapped or edited on the way. A signature over the whole file does that.

## 2. The section

A signed file has exactly one section of kind 6. Its flags MUST be zero (not
required), so that a reader that predates signatures skips it and still
loads the file. A file MUST NOT have more than one (`duplicate`, as for every
known kind). The reference writer writes container minor 3 for a signed file
and minor 2 otherwise.

The section's bytes are a metadata section (spec/metadata.md) with these
keys:

| key | type | meaning |
|---|---|---|
| `signature.algorithm` | string | `"ed25519"`, the only algorithm defined |
| `signature.public_key` | bytes | the 32-byte Ed25519 public key that signed |
| `signature.value` | bytes | the 64-byte Ed25519 signature of the message of section 3 |
| `signature.signer` | string | who signed, as they named themselves; may be empty |
| `signature.time` | int | when it was signed, in seconds since 1970-01-01 UTC; absent when not recorded |

A section that is not a valid metadata section, names another algorithm, or
has a key or signature of the wrong length is `bad-signature`. Other keys
are ignored. The public key in the file says which key signed; it does not
make the key trusted. A reader decides which keys it trusts by its own
configuration, never by the file.

## 3. What is signed

The signature covers a manifest of the file rather than its bytes, so that
the signature section itself, the placement of sections and the stored hash
fields can change without breaking it, while every byte that changes what
the file holds does.

The manifest digest is the SHA-256 of, in order (integers little-endian):

1. the 17 bytes `mim-signature-v1\0`;
2. u32 the number of tensors, then for each tensor in tensor-table order
   (ascending name): u32 name length, the name, u32 dtype, u8 rank, u64
   each of the `rank` dimensions, u64 offset (relative to the weights
   section), u64 length;
3. u32 the number of sections other than signature sections, then for each,
   ordered by kind and, for equal kinds (only possible for unknown kinds),
   by the hash bytes: u32 kind, u32 flags, u64 length, and the 32-byte
   SHA-256 of the section's bytes `[offset, +length)`.

The SHA-256 of a section is computed from its bytes, never taken from the
section entry's hash field. The weights section is included like any other,
so its hash covers every tensor byte and the padding between tensors.

The signed message is the 17 bytes `mim-signature-v1\0`, the 32-byte
manifest digest, u32 the byte length of `signature.signer`, its bytes, and
u64 `signature.time` (0 when absent). The signer and the time are therefore
covered too.

Not covered, on purpose: the preamble's data alignment and offsets, the
section offsets, the order of section entries, the section hash algorithm
and hash fields, and padding between regions. None of these changes what a
reader loads: every byte a reader returns comes from a tensor or a section
that is covered.

## 4. Verifying

A reader that checks a signature:

1. Fails with `unsigned` when the file has no signature section.
2. Decodes the section as in section 2, or fails with `bad-signature`.
3. Computes the manifest digest of section 3. When a section's stored hash
   algorithm is SHA-256 and the stored hash differs from the computed one,
   it SHOULD fail with `hash-mismatch`, as hash verification would.
4. Verifies the Ed25519 signature of the message of section 3 with
   `signature.public_key`, or fails with `bad-signature`.
5. When it was given a set of trusted keys, fails with
   `untrusted-signature` unless `signature.public_key` is one of them.

Verifying reads every byte of the file, like hash verification, so it is
not part of opening a file. A runtime that requires signed models SHOULD
verify before the first run and refuse the file on any of these codes.

## 5. Signing

A writer signs by computing the manifest of the file it is about to write,
signing the message, and adding the signature section; adding it moves the
other sections and the weights but changes nothing the manifest covers. The
reference writer's `Writer.Sign` does this in `WriteTo`. `NewWriterFrom`
copies an existing file into a writer with every tensor at its offset, and
`SignFile` uses it to sign, or re-sign, a file on disk.

Keys are stored as PEM: the private key as a PKCS #8 `PRIVATE KEY` block,
the public key as a PKIX `PUBLIC KEY` block. A list of trusted keys MAY also
hold lines with the standard base64 of a raw 32-byte public key. A key is
shown as its key id: the first 8 bytes of the SHA-256 of the raw public key,
in hex.

## 6. Threats this does and does not address

- A file swapped or edited after signing fails with `bad-signature`.
- A file re-signed by another key fails with `untrusted-signature` for a
  reader that trusts only the original key.
- A signature section copied onto another file fails with `bad-signature`,
  because the manifest differs.
- A stolen private key signs anything; keep private keys out of the
  machines that run models, and remove a compromised key from every
  reader's trusted set.
- Signatures say who produced a file, not that the model is safe or good.
