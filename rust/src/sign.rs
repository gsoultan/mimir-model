//! Reads the signature section (spec/signing.md). Checking a signature
//! against the file is not ported yet.

use crate::error::{bail, Result};
use crate::metadata::{MetadataView, ValueRef};
use crate::{File, SectionKind, Sha256};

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
        let mut id = [0; 8];
        for (to, from) in id.iter_mut().zip(Sha256::digest(self.public_key)) {
            *to = from;
        }
        id
    }
}

impl<'a> File<'a> {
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
