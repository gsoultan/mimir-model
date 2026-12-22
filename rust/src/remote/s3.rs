//! Objects of S3 and stores like it, with requests signed by AWS Signature
//! Version 4.

use super::http::{Http, HttpOptions, Signing};
use crate::error::{bail, Result};
use crate::interp::Until;
use crate::Sha256;
use std::fmt::{self, Write};
use std::time::{SystemTime, UNIX_EPOCH};

/// An S3 object and the credentials to read it with.
#[derive(Clone, Default)]
pub struct S3 {
    /// The bucket.
    pub bucket: String,
    /// The object's key.
    pub key: String,
    /// The bucket's region, such as `ap-southeast-3`, or `auto` for
    /// Cloudflare R2. If empty, it is `us-east-1`.
    pub region: String,
    /// The address of a store other than AWS, such as `http://minio:9000`,
    /// or empty.
    pub endpoint: String,
    /// The access key's id.
    pub access_key_id: String,
    /// The access key's secret.
    pub secret_access_key: String,
    /// The token of temporary credentials, or empty.
    pub session_token: String,
}

/// Leaves the secrets out.
impl fmt::Debug for S3 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("S3")
            .field("bucket", &self.bucket)
            .field("key", &self.key)
            .field("region", &self.region)
            .field("endpoint", &self.endpoint)
            .finish_non_exhaustive()
    }
}

/// The SHA-256 of nothing, which is what a GET sends.
const NOTHING: &str = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

impl S3 {
    /// An object with what the environment has: `AWS_REGION`,
    /// `AWS_ENDPOINT_URL`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` and
    /// `AWS_SESSION_TOKEN`.
    pub fn from_env(bucket: &str, key: &str) -> S3 {
        let env = |name| std::env::var(name).unwrap_or_default();
        S3 {
            bucket: bucket.into(),
            key: key.into(),
            region: env("AWS_REGION"),
            endpoint: env("AWS_ENDPOINT_URL"),
            access_key_id: env("AWS_ACCESS_KEY_ID"),
            secret_access_key: env("AWS_SECRET_ACCESS_KEY"),
            session_token: env("AWS_SESSION_TOKEN"),
        }
    }

    /// Opens the object: its bucket is in the host name at AWS, and in the
    /// path at another endpoint.
    pub fn open(mut self, options: HttpOptions, until: &Until<'_>) -> Result<Http> {
        if self.bucket.is_empty() || self.key.is_empty() {
            bail!(Io, "an S3 object needs a bucket and a key");
        }
        if self.access_key_id.is_empty() || self.secret_access_key.is_empty() {
            bail!(
                Io,
                "no S3 credentials: set AWS_ACCESS_KEY_ID and AWS_SECRET_ACCESS_KEY"
            );
        }
        if self.region.is_empty() {
            self.region = "us-east-1".into();
        }
        let (bucket, key) = (escape(&self.bucket), escape(&self.key));
        let url = match self.endpoint.trim_end_matches('/') {
            "" => format!("https://{bucket}.s3.{}.amazonaws.com/{key}", self.region),
            endpoint => format!("{endpoint}/{bucket}/{key}"),
        };
        let sign = move |request: &Signing<'_>| {
            let now = SystemTime::now().duration_since(UNIX_EPOCH);
            self.sign(request, now.map_or(0, |t| t.as_secs()))
        };
        Http::open_signed(&url, options, Some(Box::new(sign)), until)
    }

    /// The headers that sign a GET request at a time.
    fn sign(&self, r: &Signing<'_>, now: u64) -> Vec<(String, String)> {
        let date = timestamp(now);
        let day = date.get(..8).unwrap_or_default();
        let mut own = vec![
            ("x-amz-content-sha256", NOTHING.to_string()),
            ("x-amz-date", date.clone()),
        ];
        if !self.session_token.is_empty() {
            own.push(("x-amz-security-token", self.session_token.clone()));
        }
        let mut signed = vec![("host", r.host), ("range", r.range)];
        signed.extend(r.if_match.map(|tag| ("if-match", tag)));
        signed.extend(own.iter().map(|(k, v)| (*k, v.as_str())));
        signed.sort_unstable();
        let names: Vec<&str> = signed.iter().map(|h| h.0).collect();
        let names = names.join(";");
        let mut request = format!("GET\n{}\n{}\n", r.path, r.query);
        for (name, value) in signed {
            let _ = writeln!(request, "{name}:{}", value.trim());
        }
        let _ = write!(request, "\n{names}\n{NOTHING}");
        let scope = format!("{day}/{}/s3/aws4_request", self.region);
        let hash = hex(&Sha256::digest(request.as_bytes()));
        let message = format!("AWS4-HMAC-SHA256\n{date}\n{scope}\n{hash}");
        let mut key = hmac(format!("AWS4{}", self.secret_access_key).as_bytes(), day);
        for part in [&self.region, "s3", "aws4_request", &message] {
            key = hmac(&key, part);
        }
        let mut headers: Vec<_> = own.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        headers.push((
            "authorization".into(),
            format!(
                "AWS4-HMAC-SHA256 Credential={}/{scope}, SignedHeaders={names}, Signature={}",
                self.access_key_id,
                hex(&key)
            ),
        ));
        headers
    }
}

/// Splits `s3://bucket/key`.
pub fn parse_s3_url(url: &str) -> Result<(&str, &str)> {
    let parts = url.strip_prefix("s3://").and_then(|u| u.split_once('/'));
    match parts {
        Some((bucket, key)) if !bucket.is_empty() && !key.is_empty() => Ok((bucket, key)),
        _ => bail!(Io, "{url:?} is not an s3://bucket/key URL"),
    }
}

/// Escapes a path as Signature Version 4 wants it: all but letters, digits,
/// `-._~` and the slashes.
fn escape(path: &str) -> String {
    let mut s = String::new();
    for b in path.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'.' | b'_' | b'~' | b'/' => {
                s.push(char::from(b));
            }
            _ => {
                let _ = write!(s, "%{b:02X}");
            }
        }
    }
    s
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().fold(String::new(), |mut s, b| {
        let _ = write!(s, "{b:02x}");
        s
    })
}

/// HMAC-SHA-256 (RFC 2104).
fn hmac(key: &[u8], message: &str) -> [u8; 32] {
    let short;
    let key = match key.len() {
        ..=64 => key,
        _ => {
            short = Sha256::digest(key);
            &short
        }
    };
    let pad = |with: u8| {
        let mut block = [with; 64];
        for (b, k) in block.iter_mut().zip(key) {
            *b ^= k;
        }
        block
    };
    let hash = |pad: [u8; 64], message: &[u8]| {
        let mut h = Sha256::new();
        h.update(&pad);
        h.update(message);
        h.finish()
    };
    hash(pad(0x5c), &hash(pad(0x36), message.as_bytes()))
}

/// Seconds since 1970 as `20130524T000000Z`.
fn timestamp(t: u64) -> String {
    // The civil calendar of a day count, in years that start in March.
    let (days, secs) = (t / 86_400 + 719_468, t % 86_400);
    let (era, day) = (days / 146_097, days % 146_097);
    let year = (day - day / 1460 + day / 36_524 - day / 146_096) / 365;
    let day = day - (365 * year + year / 4 - year / 100);
    let month = (5 * day + 2) / 153;
    let day = day - (153 * month + 2) / 5 + 1;
    let month = if month < 10 { month + 3 } else { month - 9 };
    let year = year + era * 400 + u64::from(month <= 2);
    let (h, m, s) = (secs / 3600, secs / 60 % 60, secs % 60);
    format!("{year:04}{month:02}{day:02}T{h:02}{m:02}{s:02}Z")
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// The GET of AWS's documentation of Signature Version 4 for S3.
    #[test]
    fn signs_the_example_of_aws() {
        let s3 = S3 {
            region: "us-east-1".into(),
            access_key_id: "AKIAIOSFODNN7EXAMPLE".into(),
            secret_access_key: "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY".into(),
            ..S3::default()
        };
        let request = Signing {
            host: "examplebucket.s3.amazonaws.com",
            path: "/test.txt",
            query: "",
            range: "bytes=0-9",
            if_match: None,
        };
        let headers = s3.sign(&request, 1_369_353_600);
        assert_eq!(headers[1].1, "20130524T000000Z");
        assert_eq!(
            headers.last().unwrap().1,
            "AWS4-HMAC-SHA256 Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request, \
             SignedHeaders=host;range;x-amz-content-sha256;x-amz-date, \
             Signature=f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41"
        );
        assert!(!format!("{s3:?}").contains("wJalr"));
    }

    #[test]
    fn hmac_of_rfc_4231() {
        let got = hmac(b"Jefe", "what do ya want for nothing?");
        let want = "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843";
        assert_eq!(hex(&got), want);
        let got = hmac(
            &[0xaa; 131],
            "Test Using Larger Than Block-Size Key - Hash Key First",
        );
        let want = "60e431591ee0b67f0d8a26aacbf5b77f8e0bc6213728c5140546040f0ee37f54";
        assert_eq!(hex(&got), want);
    }

    #[test]
    fn paths_dates_and_urls() {
        assert_eq!(escape("team a/m+é:1.mim"), "team%20a/m%2B%C3%A9%3A1.mim");
        assert_eq!(timestamp(951_827_696), "20000229T123456Z");
        assert_eq!(parse_s3_url("s3://b/a/k").unwrap(), ("b", "a/k"));
        for bad in ["s3://b", "s3://b/", "s3:///k", "https://b/k"] {
            assert!(parse_s3_url(bad).is_err(), "{bad}");
        }
    }
}
