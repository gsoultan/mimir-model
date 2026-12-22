//! Ed25519 keys, and signing and checking files with them. The curve is
//! `ed25519-dalek`'s; this module is the `sign` feature.

use crate::error::{bail, Result};
use crate::{key_id, File, Signature, Writer};
use ed25519_dalek::{Signer, Verifier};
use std::fmt;

/// A private key to sign files with. Its bytes are wiped when it is dropped.
#[derive(Clone)]
pub struct SigningKey(ed25519_dalek::SigningKey);

/// Shows the name of the public key only.
impl fmt::Debug for SigningKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let id = u64::from_be_bytes(key_id(&self.public_key()));
        write!(f, "SigningKey({id:016x})")
    }
}

/// What comes before the 32 bytes of a key in DER: PKCS #8 and PKIX.
const PRIVATE: &[u8; 16] = b"\x30\x2e\x02\x01\x00\x30\x05\x06\x03\x2b\x65\x70\x04\x22\x04\x20";
const PUBLIC: &[u8; 12] = b"\x30\x2a\x30\x05\x06\x03\x2b\x65\x70\x03\x21\x00";

impl SigningKey {
    /// The key of 32 secret bytes, which must come from a source of
    /// randomness made for keys.
    pub fn from_seed(seed: &[u8; 32]) -> SigningKey {
        SigningKey(ed25519_dalek::SigningKey::from_bytes(seed))
    }

    /// A new key, from the randomness of the operating system. Only on Unix;
    /// elsewhere `openssl genpkey -algorithm ed25519` makes a key that
    /// [`SigningKey::from_pem`] reads.
    pub fn generate() -> Result<SigningKey> {
        #[cfg(unix)]
        {
            use std::io::Read;
            let mut seed = [0; 32];
            std::fs::File::open("/dev/urandom")?.read_exact(&mut seed)?;
            Ok(SigningKey::from_seed(&seed))
        }
        #[cfg(not(unix))]
        bail!(
            Io,
            "no source of randomness here; make a key with openssl genpkey -algorithm ed25519"
        )
    }

    /// Reads a PEM `PRIVATE KEY` block (PKCS #8), as `mim-sign -keygen` and
    /// OpenSSL write it.
    pub fn from_pem(text: &str) -> Result<SigningKey> {
        let mut found = None;
        read_pem(text, |item| match item {
            Item::Block("PRIVATE KEY", der) if found.is_none() => {
                let seed = der.strip_prefix(PRIVATE).map(<[u8; 32]>::try_from);
                let Some(Ok(seed)) = seed else {
                    bail!(BadSignature, "the private key is not an Ed25519 key");
                };
                found = Some(SigningKey::from_seed(&seed));
                Ok(())
            }
            Item::Block(kind, _) => bail!(BadSignature, "a second key or a PEM {kind} block"),
            Item::Line(_) => Ok(()),
        })?;
        match found {
            Some(key) => Ok(key),
            None => bail!(BadSignature, "not a PEM PRIVATE KEY block"),
        }
    }

    /// The key as a PEM `PRIVATE KEY` block. Keep it secret.
    pub fn to_pem(&self) -> String {
        pem("PRIVATE KEY", PRIVATE, self.0.as_bytes())
    }

    /// The public key, which others check signatures with.
    pub fn public_key(&self) -> [u8; 32] {
        self.0.verifying_key().to_bytes()
    }

    /// The Ed25519 signature of a message.
    pub fn sign(&self, message: &[u8]) -> [u8; 64] {
        self.0.sign(message).to_bytes()
    }
}

impl<'a> Writer<'a> {
    /// Signs the file when it is written, recording `signer` (who signs, may
    /// be empty) and the time now.
    pub fn sign(&mut self, key: &SigningKey, signer: &str) -> Result<&mut Self> {
        let now = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH);
        let now = now.ok().and_then(|t| i64::try_from(t.as_secs()).ok());
        let key = key.clone();
        self.sign_with(key.public_key(), signer, now.filter(|t| *t > 0), move |m| {
            Ok(key.sign(m))
        })
    }
}

impl<'a> File<'a> {
    /// Checks that the file is signed and holds just what was signed. If
    /// `trusted` is not empty, one of its keys must have signed. This reads
    /// every byte of the file. It fails with `unsigned`, `bad-signature`,
    /// `untrusted-signature`, or `hash-mismatch` if a hash the file stores is
    /// wrong.
    pub fn verify_signature(&self, trusted: &[[u8; 32]]) -> Result<Signature<'a>> {
        let sig = self.signature()?;
        let message = self.signed_message()?;
        let value = ed25519_dalek::Signature::from_bytes(sig.value);
        let good = ed25519_dalek::VerifyingKey::from_bytes(sig.public_key)
            .and_then(|key| key.verify(&message, &value));
        if good.is_err() {
            bail!(
                BadSignature,
                "the signature does not match the file: it was changed after signing"
            );
        }
        if !trusted.is_empty() && !trusted.contains(sig.public_key) {
            let id = u64::from_be_bytes(sig.key_id());
            bail!(
                UntrustedSignature,
                "signed by key {id:016x}, which is not trusted"
            );
        }
        Ok(sig)
    }
}

/// Reads the public keys in `text`: PEM `PUBLIC KEY` blocks (PKIX), or lines
/// of the base64 of the 32 bytes. Blank lines and those that start with `#`
/// are skipped.
pub fn parse_public_keys(text: &str) -> Result<Vec<[u8; 32]>> {
    let mut keys = Vec::new();
    read_pem(text, |item| {
        let raw = match item {
            Item::Block("PUBLIC KEY", der) => der.strip_prefix(PUBLIC).map(<[u8]>::to_vec),
            Item::Block(kind, _) => bail!(BadSignature, "a PEM {kind} block, want PUBLIC KEY"),
            Item::Line(line) => from_base64(line),
        };
        let Some(Ok(key)) = raw.map(<[u8; 32]>::try_from) else {
            bail!(
                BadSignature,
                "neither a PEM public key nor the base64 of a 32-byte Ed25519 key"
            );
        };
        keys.push(key);
        Ok(())
    })?;
    Ok(keys)
}

/// A public key as a PEM `PUBLIC KEY` block.
pub fn public_key_pem(key: &[u8; 32]) -> String {
    pem("PUBLIC KEY", PUBLIC, key)
}

enum Item<'t> {
    /// A block's type and bytes.
    Block(&'t str, &'t [u8]),
    /// A line outside of blocks that is no comment.
    Line(&'t str),
}

fn read_pem(text: &str, mut each: impl FnMut(Item<'_>) -> Result<()>) -> Result<()> {
    let mut lines = text.lines().map(str::trim);
    while let Some(line) = lines.next() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let kind = line.strip_prefix("-----BEGIN ");
        let Some(kind) = kind.and_then(|k| k.strip_suffix("-----")) else {
            each(Item::Line(line))?;
            continue;
        };
        let mut body = String::new();
        let whole = loop {
            match lines.next() {
                None => break false,
                Some(l) if l.starts_with("-----") => {
                    let end = l.strip_prefix("-----END ");
                    break end.and_then(|e| e.strip_suffix("-----")) == Some(kind);
                }
                Some(l) => body.push_str(l),
            }
        };
        match from_base64(&body).filter(|_| whole) {
            Some(der) => each(Item::Block(kind, &der))?,
            None => bail!(BadSignature, "a damaged PEM {kind} block"),
        }
    }
    Ok(())
}

fn pem(kind: &str, prefix: &[u8], key: &[u8; 32]) -> String {
    // Either key fits on one line of at most 64 characters.
    let body = to_base64(&[prefix, key].concat());
    format!("-----BEGIN {kind}-----\n{body}\n-----END {kind}-----\n")
}

const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

fn to_base64(bytes: &[u8]) -> String {
    let mut s = String::new();
    for three in bytes.chunks(3) {
        let bits = (0..3).fold(0, |b, i| {
            b << 8 | u32::from(three.get(i).copied().unwrap_or(0))
        });
        for i in 0..4 {
            let digit = DIGITS.get((bits >> (18 - 6 * i) & 63) as usize);
            s.push(match i <= three.len() {
                true => digit.map_or('=', |d| char::from(*d)),
                false => '=',
            });
        }
    }
    s
}

/// Standard base64, padded, with no other characters and no stray bits.
fn from_base64(text: &str) -> Option<Vec<u8>> {
    let mut bytes = Vec::new();
    for c in text.trim_end_matches('=').as_bytes().chunks(4) {
        let mut bits = 0u32;
        for d in c {
            bits = bits << 6 | DIGITS.iter().position(|x| x == d)? as u32;
        }
        bits <<= 6 * (4 - c.len());
        let b = bits.to_be_bytes();
        bytes.extend_from_slice(b.get(1..c.len())?);
    }
    // Writing it again catches what is left: padding and stray bits.
    (to_base64(&bytes) == text).then_some(bytes)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn base64_of_rfc_4648() {
        for (bytes, text) in [
            ("", ""),
            ("f", "Zg=="),
            ("fo", "Zm8="),
            ("foo", "Zm9v"),
            ("foob", "Zm9vYg=="),
            ("fooba", "Zm9vYmE="),
            ("foobar", "Zm9vYmFy"),
        ] {
            assert_eq!(to_base64(bytes.as_bytes()), text);
            assert_eq!(from_base64(text).unwrap(), bytes.as_bytes());
        }
        for bad in ["Zg", "Zg=", "Zh==", "Zg===", "=", "A", "Zm9v=", "Zm 9", "é"] {
            assert_eq!(from_base64(bad), None, "{bad}");
        }
    }

    #[test]
    fn debug_keeps_the_secret() {
        let shown = format!("{:?}", SigningKey::from_seed(&[0xab; 32]));
        assert_eq!(shown.len(), "SigningKey(0123456789abcdef)".len());
        assert!(!shown.contains("abab"), "{shown}");
    }
}
