//! Signatures (spec/signing.md): what is signed, and where it is stored.
//! Without the `sign` feature the Ed25519 operations are the caller's:
//! [`File::signed_message`] gives the message to check a signature of, and
//! [`crate::Writer::sign_with`] the one to sign.

use crate::error::{bail, Result};
use crate::file::Shape;
use crate::metadata::{MetadataView, Value, ValueRef};
use crate::{DType, File, HashAlg, Metadata, SectionKind, Sha256};

/// Starts every signed message, so that a signature of a mim file can never
/// be taken for one of anything else.
const DOMAIN: &[u8; 17] = b"mim-signature-v1\0";

/// A tensor as the signature covers it.
pub(crate) struct SignedTensor<'t> {
    pub name: &'t str,
    pub dtype: DType,
    pub shape: Shape,
    pub offset: u64,
    pub length: u64,
}

/// A section as the signature covers it.
pub(crate) struct SignedSection {
    pub kind: SectionKind,
    pub flags: u32,
    pub length: u64,
    pub hash: [u8; 32],
}

/// The message a signature is of: a digest of all the file holds, from the
/// tensors in the order of their names and every section but the
/// signature's, and who signed when.
pub(crate) fn message<'t>(
    tensors: impl ExactSizeIterator<Item = SignedTensor<'t>>,
    mut sections: Vec<SignedSection>,
    signer: &str,
    time: Option<i64>,
) -> Vec<u8> {
    let mut h = Sha256::new();
    h.update(DOMAIN);
    h.update(&(tensors.len() as u32).to_le_bytes());
    for t in tensors {
        h.update(&(t.name.len() as u32).to_le_bytes());
        h.update(t.name.as_bytes());
        h.update(&t.dtype.0.to_le_bytes());
        h.update(&[t.shape.rank() as u8]);
        for d in t.shape.dims() {
            h.update(&d.to_le_bytes());
        }
        h.update(&t.offset.to_le_bytes());
        h.update(&t.length.to_le_bytes());
    }
    sections.sort_unstable_by_key(|s| (s.kind.0, s.hash));
    h.update(&(sections.len() as u32).to_le_bytes());
    for s in &sections {
        h.update(&s.kind.0.to_le_bytes());
        h.update(&s.flags.to_le_bytes());
        h.update(&s.length.to_le_bytes());
        h.update(&s.hash);
    }
    let mut m = Vec::with_capacity(DOMAIN.len() + 32 + 4 + signer.len() + 8);
    m.extend_from_slice(DOMAIN);
    m.extend_from_slice(&h.finish());
    m.extend_from_slice(&(signer.len() as u32).to_le_bytes());
    m.extend_from_slice(signer.as_bytes());
    m.extend_from_slice(&time.unwrap_or(0).to_le_bytes());
    m
}

/// The bytes of a signature section.
pub(crate) fn encode(s: &Signature<'_>) -> Result<Vec<u8>> {
    let mut md = Metadata::new();
    md.insert("signature.algorithm", Value::String("ed25519".into()))
        .insert("signature.public_key", Value::Bytes(s.public_key.to_vec()))
        .insert("signature.value", Value::Bytes(s.value.to_vec()))
        .insert("signature.signer", Value::String(s.signer.into()));
    if let Some(t) = s.time {
        md.insert("signature.time", Value::Int(t));
    }
    md.encode()
}

/// A file's signature as it is stored: a claim, until it is verified.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Signature<'a> {
    /// The Ed25519 public key that signed.
    pub public_key: &'a [u8; 32],
    /// The Ed25519 signature.
    pub value: &'a [u8; 64],
    /// Who signed, as they named themselves; may be empty.
    pub signer: &'a str,
    /// When it was signed, in seconds since 1970, if recorded.
    pub time: Option<i64>,
}

impl Signature<'_> {
    /// A short, stable name of the key: the first 8 bytes of its SHA-256.
    pub fn key_id(&self) -> [u8; 8] {
        key_id(self.public_key)
    }
}

/// A short, stable name of a public key: the first 8 bytes of its SHA-256.
pub fn key_id(public_key: &[u8; 32]) -> [u8; 8] {
    let mut id = [0; 8];
    for (to, from) in id.iter_mut().zip(Sha256::digest(public_key)) {
        *to = from;
    }
    id
}

impl<'a> File<'a> {
    /// The message the file's signature must be of. The file is as it was
    /// signed if [`Signature::value`] is the Ed25519 signature of this
    /// message by [`Signature::public_key`]; whether that key is to be
    /// trusted is for the caller to know. This reads every byte of the file,
    /// and fails with `hash-mismatch` if a hash it stores is wrong.
    pub fn signed_message(&self) -> Result<Vec<u8>> {
        let sig = self.signature()?;
        let mut sections = Vec::new();
        for (s, hash) in self.sections().iter().zip(self.section_hashes()) {
            if s.kind == SectionKind::SIGNATURE {
                continue;
            }
            if s.hash_alg == HashAlg::SHA256 && s.hash != hash {
                bail!(HashMismatch, "{} section", s.kind);
            }
            sections.push(SignedSection {
                kind: s.kind,
                flags: s.flags,
                length: s.length,
                hash,
            });
        }
        let mut tensors = Vec::with_capacity(self.num_tensors());
        tensors.extend(self.tensors().map(|t| SignedTensor {
            name: t.name,
            dtype: t.dtype,
            shape: t.shape,
            offset: t.offset,
            length: t.length,
        }));
        Ok(message(tensors.into_iter(), sections, sig.signer, sig.time))
    }

    /// The file's signature, not verified. The error is `unsigned` when it
    /// has none and `bad-signature` when the section is malformed.
    pub fn signature(&self) -> Result<Signature<'a>> {
        let Some(s) = self.section(SectionKind::SIGNATURE) else {
            bail!(Unsigned, "the file has no signature");
        };
        let md = match MetadataView::parse(self.section_bytes(&s)) {
            Ok(md) => md,
            Err(e) => bail!(BadSignature, "signature section: {e}"),
        };
        let algorithm = md.get_str("signature.algorithm").unwrap_or("");
        if algorithm != "ed25519" {
            bail!(BadSignature, "algorithm {algorithm:?}, want \"ed25519\"");
        }
        let bytes = |key| match md.get(key) {
            Some(ValueRef::Bytes(b)) => b,
            _ => &[],
        };
        let key = bytes("signature.public_key");
        let Ok(public_key) = key.try_into() else {
            bail!(BadSignature, "public key is {} bytes, want 32", key.len());
        };
        let value = bytes("signature.value");
        let Ok(value) = value.try_into() else {
            bail!(BadSignature, "signature is {} bytes, want 64", value.len());
        };
        let signer = match md.get("signature.signer") {
            None => "",
            Some(ValueRef::String(s)) => s,
            _ => bail!(BadSignature, "signature.signer is not a string"),
        };
        let time = match md.get("signature.time") {
            None => None,
            Some(ValueRef::Int(t @ 1..)) => Some(t),
            _ => bail!(BadSignature, "signature.time is not a positive integer"),
        };
        Ok(Signature {
            public_key,
            value,
            signer,
            time,
        })
    }
}
