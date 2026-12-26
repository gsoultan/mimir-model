//! Base64 (RFC 4648), as keys and HTTP credentials are written.

const DIGITS: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub(crate) fn to_base64(bytes: &[u8]) -> String {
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
#[cfg(any(feature = "sign", test))]
pub(crate) fn from_base64(text: &str) -> Option<Vec<u8>> {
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
}
