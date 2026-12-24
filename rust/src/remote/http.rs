//! Files over HTTP and HTTPS, read with range requests by kinetio-http, over
//! connections that are kept for the next.
//!
//! kinetio is asynchronous and keeps a connection on the thread that made it,
//! while a [`Source`] is read by the caller's threads, which come and go. So
//! each request is made by a [`Worker`], a thread with a runtime and
//! connections of its own, that waits for more when it is done.

use super::worker::{Failure, Fetched, Job, Outcome, Worker};
use super::{Check, Source};
use crate::base64::to_base64;
use crate::error::{bail, Error, Result};
use crate::interp::Until;
use crate::Code;
use kinetio_http_io::{ClientConfig, Proxies};
use std::fmt;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

/// How a file is asked for.
#[derive(Clone)]
pub struct HttpOptions {
    /// Sent with every request, such as `Authorization`. If the server sends
    /// the request on to another one, that does not get them.
    pub headers: Vec<(String, String)>,
    /// How long a server may take to answer, or stop in the middle of an
    /// answer, before the request is given up; a minute by default.
    pub stall: Duration,
    /// How many times a range that failed is asked for again, with longer
    /// and longer waits; 3 by default.
    pub retries: u32,
}

impl Default for HttpOptions {
    fn default() -> HttpOptions {
        HttpOptions {
            headers: Vec::new(),
            stall: Duration::from_secs(60),
            retries: 3,
        }
    }
}

/// Leaves out the headers' values, which can be secrets.
impl fmt::Debug for HttpOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names: Vec<_> = self.headers.iter().map(|h| &h.0).collect();
        f.debug_struct("HttpOptions")
            .field("headers", &names)
            .field("stall", &self.stall)
            .field("retries", &self.retries)
            .finish()
    }
}

/// What a signature of a request covers.
pub(super) struct Signing<'r> {
    pub host: &'r str,
    pub path: &'r str,
    pub query: &'r str,
    pub range: &'r str,
    pub if_match: Option<&'r str>,
}

pub(super) type Sign = dyn Fn(&Signing<'_>) -> Vec<(String, String)> + Send + Sync;

/// A file at an `http://` or `https://` URL. The server must answer range
/// requests, as web servers, CDNs, S3 and Hugging Face do. Requests go
/// through the proxy that `HTTPS_PROXY`, `HTTP_PROXY` and `NO_PROXY` name.
///
/// The file must stay the same while it is read: every answer has to give
/// the length, and the `ETag` if there is one, of the first.
pub struct Http {
    file: Arc<Target>,
    size: u64,
    /// Workers that wait for another request.
    idle: Mutex<Vec<Worker>>,
}

/// What is asked for, and how.
pub(super) struct Target {
    pub url: Url,
    pub options: HttpOptions,
    pub sign: Option<Box<Sign>>,
    pub proxies: Proxies,
    pub tls: Option<ClientConfig>,
    /// The length and the `ETag` in the first answer.
    pub first: OnceLock<(u64, Option<String>)>,
}

impl fmt::Debug for Http {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Http")
            .field("url", &self.file.url.to_string())
            .field("size", &self.size)
            .finish_non_exhaustive()
    }
}

/// How often a wait looks whether it is to go on.
pub(super) const TICK: Duration = Duration::from_millis(100);

impl Http {
    /// Opens the file at a URL, which asks for its first byte.
    pub fn open(url: &str, options: HttpOptions, until: &Until<'_>) -> Result<Http> {
        Http::open_signed(url, options, None, until)
    }

    pub(super) fn open_signed(
        url: &str,
        options: HttpOptions,
        sign: Option<Box<Sign>>,
        until: &Until<'_>,
    ) -> Result<Http> {
        for (name, value) in &options.headers {
            let token = |b: u8| b.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&b);
            if name.is_empty() || !name.bytes().all(token) || value.contains(['\r', '\n', '\0']) {
                bail!(Io, "{name:?} is not a header that can be sent");
            }
        }
        let proxies = Proxies::from_env()
            .map_err(|name| Error::new(Code::Io, format!("{name} is not an http:// URL")))?;
        let mut http = Http {
            file: Arc::new(Target {
                url: Url::parse(url)?,
                options,
                sign,
                proxies,
                tls: tls_config()?,
                first: OnceLock::new(),
            }),
            size: 0,
            idle: Mutex::default(),
        };
        http.ask(&mut [0], 0, &|| until.check())?;
        http.size = http.file.first.get().map_or(0, |f| f.0);
        Ok(http)
    }

    /// What tells this file from every other and from its own later
    /// versions, if the server says enough for that: a strong `ETag`.
    pub(super) fn identity(&self) -> Option<String> {
        let tag = self.file.first.get()?.1.as_deref()?;
        let url = &self.file.url;
        tag.starts_with('"')
            .then(|| format!("{url}\0{}\0{tag}", url.query))
    }

    /// Reads a range, asking again for what is missing when that may help.
    fn ask(&self, to: &mut [u8], at: u64, check: &Check<'_>) -> Result<()> {
        let mut done = 0;
        let mut tries = 0;
        loop {
            check()?;
            let left = to.get_mut(done..).unwrap_or_default();
            let failure = match self.get(left, at + done as u64, &mut done, check)? {
                Ok(()) => return Ok(()),
                Err(f) => f,
            };
            if !failure.again || tries >= self.file.options.retries {
                return Err(failure.error);
            }
            tries += 1;
            let wait = Duration::from_millis(100) * (1 << tries.min(8));
            let end = Instant::now() + wait;
            while let Some(left) = end.checked_duration_since(Instant::now()) {
                check()?;
                thread::sleep(left.min(TICK));
            }
        }
    }

    /// Has a worker make one request, and counts the bytes that came. An
    /// error is one of the check's.
    fn get(
        &self,
        to: &mut [u8],
        at: u64,
        done: &mut usize,
        check: &Check<'_>,
    ) -> Result<std::result::Result<(), Failure>> {
        let idle = || self.idle.lock().unwrap_or_else(PoisonError::into_inner);
        let kept = idle().pop();
        let worker = match kept {
            Some(worker) => worker,
            None => Worker::start()?,
        };
        let job = Job::new(Arc::clone(&self.file), at, to.len());
        let mut fetched = worker.give(job)?;
        let mut rest = to;
        let end = loop {
            // Leaving tells the worker to stop, and it is soon ready again.
            if let Err(stopped) = check() {
                drop(fetched);
                idle().push(worker);
                return Err(stopped);
            }
            match fetched.next(TICK) {
                Fetched::Nothing => {}
                Fetched::Bytes(bytes) => {
                    if let Some((piece, after)) = rest.split_at_mut_checked(bytes.len()) {
                        piece.copy_from_slice(&bytes);
                        *done += bytes.len();
                        rest = after;
                        fetched.give_back(bytes);
                    } else {
                        bail!(Io, "more bytes than were asked for");
                    }
                }
                Fetched::End(end) => break end,
            }
        };
        match end {
            Outcome::Gone => bail!(Io, "the thread that reads from the network is gone"),
            Outcome::Failed(f) => {
                idle().push(worker);
                Ok(Err(f))
            }
            Outcome::Whole => {
                idle().push(worker);
                Ok(Ok(()))
            }
        }
    }
}

impl Source for Http {
    fn size(&self) -> u64 {
        self.size
    }

    fn read_at(&self, to: &mut [u8], at: u64, check: &Check<'_>) -> Result<()> {
        if to.is_empty() {
            return Ok(());
        }
        let end = at.checked_add(to.len() as u64);
        if end.is_none_or(|end| end > self.size) {
            bail!(OutOfBounds, "the file ends at {}", self.size);
        }
        self.ask(to, at, check)
    }
}

/// `bytes first-last/total`.
pub(super) fn content_range(value: &str) -> Option<(u64, u64, u64)> {
    let (range, total) = value.strip_prefix("bytes ")?.split_once('/')?;
    let (first, last) = range.split_once('-')?;
    let number = |s: &str| {
        let digits = !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        digits.then(|| s.parse().ok()).flatten()
    };
    let (first, last, total) = (number(first)?, number(last)?, number(total)?);
    (first <= last && last < total).then_some((first, last, total))
}

/// The parts of a URL. It prints without its query and its credentials,
/// which can be secrets.
#[derive(Clone, PartialEq, Eq)]
pub(super) struct Url {
    pub tls: bool,
    pub host: String,
    pub port: u16,
    pub path: String,
    pub query: String,
    /// The value of an `Authorization` header, from `user:password@`.
    pub auth: Option<String>,
}

impl fmt::Display for Url {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let scheme = if self.tls { "https" } else { "http" };
        write!(f, "{scheme}://{}{}", self.authority(), self.path)
    }
}

impl Url {
    fn parse(url: &str) -> Result<Url> {
        let (tls, rest) = match (url.strip_prefix("https://"), url.strip_prefix("http://")) {
            (Some(rest), _) => (true, rest),
            (_, Some(rest)) => (false, rest),
            _ => bail!(Io, "not an http or https URL"),
        };
        let rest = rest.split('#').next().unwrap_or_default();
        let (authority, rest) = rest.split_at(rest.find(['/', '?']).unwrap_or(rest.len()));
        let (path, query) = rest.split_once('?').unwrap_or((rest, ""));
        let (auth, address) = match authority.rsplit_once('@') {
            Some((user, address)) => (Some(basic(user)), address),
            None => (None, authority),
        };
        let (host, port) = match address.strip_prefix('[').and_then(|a| a.split_once(']')) {
            Some((host, port)) => (host, port),
            None => address.split_at(address.find(':').unwrap_or(address.len())),
        };
        let default = if tls { 443 } else { 80 };
        let port = match port {
            "" | ":" => Some(default),
            _ => port.strip_prefix(':').and_then(|p| p.parse().ok()),
        };
        let fits = |b: u8| b.is_ascii_alphanumeric() || b"-._".contains(&b);
        let good = match address.starts_with('[') {
            true => host.parse::<std::net::Ipv6Addr>().is_ok(),
            false => !host.is_empty() && host.bytes().all(fits),
        };
        let (true, Some(port)) = (good, port) else {
            bail!(Io, "{address:?} is not a host and port");
        };
        Ok(Url {
            tls,
            host: host.to_ascii_lowercase(),
            port,
            path: match path {
                "" => "/".into(),
                _ => printable(path),
            },
            query: printable(query),
            auth,
        })
    }

    /// The URL a redirect names, seen from this one.
    pub fn join(&self, to: &str) -> Result<Url> {
        let scheme = if self.tls { "https:" } else { "http:" };
        let host = self.authority();
        if to.contains("://") && !to.starts_with(['/', '?', '.']) {
            return Url::parse(to);
        }
        if to.starts_with("//") {
            return Url::parse(&format!("{scheme}{to}"));
        }
        let folder = self.path.rfind('/').and_then(|i| self.path.get(..=i));
        let base = match to.chars().next() {
            Some('/') => "",
            Some('?') => &self.path,
            _ => folder.unwrap_or("/"),
        };
        let mut url = Url::parse(&format!("{scheme}//{host}{base}{to}"))?;
        url.auth.clone_from(&self.auth);
        Ok(url)
    }

    fn host_in_brackets(&self) -> String {
        match self.host.contains(':') {
            true => format!("[{}]", self.host),
            false => self.host.clone(),
        }
    }

    /// The host, and the port unless it is the usual one.
    pub fn authority(&self) -> String {
        let host = self.host_in_brackets();
        match (self.tls, self.port) {
            (true, 443) | (false, 80) => host,
            (_, port) => format!("{host}:{port}"),
        }
    }

    pub fn same_server(&self, other: &Url) -> bool {
        (self.tls, &self.host, self.port) == (other.tls, &other.host, other.port)
    }
}

/// Escapes what may not stand in a request.
fn printable(s: &str) -> String {
    s.bytes().fold(String::new(), |mut s, b| {
        match b.is_ascii_graphic() {
            true => s.push(char::from(b)),
            false => s += &format!("%{b:02X}"),
        }
        s
    })
}

/// The credentials `user:password`, which may be escaped, as a header.
fn basic(user: &str) -> String {
    let mut plain = Vec::new();
    let mut rest = user.as_bytes();
    while let Some((&b, after)) = rest.split_first() {
        let code = after.get(..2).filter(|_| b == b'%');
        let code = code.and_then(|c| std::str::from_utf8(c).ok());
        match code.and_then(|c| u8::from_str_radix(c, 16).ok()) {
            Some(b) => {
                plain.push(b);
                rest = after.get(2..).unwrap_or_default();
            }
            None => {
                plain.push(b);
                rest = after;
            }
        }
    }
    if !plain.contains(&b':') {
        plain.push(b':');
    }
    format!("Basic {}", to_base64(&plain))
}

/// TLS that trusts Mozilla's list of authorities, or those of the PEM file
/// that `SSL_CERT_FILE` names.
#[cfg(feature = "tls")]
fn tls_config() -> Result<Option<ClientConfig>> {
    let at = |path: &std::ffi::OsStr, e: &dyn fmt::Display| {
        let path = path.to_string_lossy();
        Error::new(Code::Io, format!("SSL_CERT_FILE {path}: {e}"))
    };
    if let Some(path) = std::env::var_os("SSL_CERT_FILE").filter(|p| !p.is_empty()) {
        let pem = std::fs::read_to_string(&path).map_err(|e| at(&path, &e))?;
        let config = ClientConfig::with_roots_pem(&pem).map_err(|e| at(&path, &e))?;
        return Ok(Some(config));
    }
    let mut roots = rustls::RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let config = rustls::ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .map_err(|e| Error::new(Code::Io, e.to_string()))?;
    let mut config = config.with_root_certificates(roots).with_no_client_auth();
    config.alpn_protocols = vec![b"http/1.1".to_vec()];
    Ok(Some(ClientConfig::from_rustls(config)))
}

#[cfg(not(feature = "tls"))]
fn tls_config() -> Result<Option<ClientConfig>> {
    Ok(None)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn urls_have_their_parts() {
        let u = Url::parse("https://us%40er:p%zz@Ex-ample.com:8443/a b/é?q=1&x#frag").unwrap();
        assert_eq!(
            (u.tls, u.host.as_str(), u.port),
            (true, "ex-ample.com", 8443)
        );
        assert_eq!(
            (u.path.as_str(), u.query.as_str()),
            ("/a%20b/%C3%A9", "q=1&x")
        );
        assert_eq!(u.auth.as_deref(), Some("Basic dXNAZXI6cCV6eg=="));
        // Nothing secret is printed.
        assert_eq!(u.to_string(), "https://ex-ample.com:8443/a%20b/%C3%A9");
        for (url, authority, path) in [
            ("http://h", "h", "/"),
            ("http://h:80?x", "h", "/"),
            ("https://h:443/", "h", "/"),
            ("http://[::1]:9/p", "[::1]:9", "/p"),
            ("http://1.2.3.4:443", "1.2.3.4:443", "/"),
        ] {
            let u = Url::parse(url).unwrap();
            assert_eq!((u.authority().as_str(), u.path.as_str()), (authority, path));
        }
        for bad in [
            "",
            "ftp://h",
            "http://",
            "http:///p",
            "http://h:x/",
            "http://h:99999/",
            "http://h\r\nX: y/",
            "http://a b/",
            "http://[::1/",
            "http://[h]/",
            "http://é/",
        ] {
            assert!(Url::parse(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn redirects_are_seen_from_the_url() {
        let u = Url::parse("https://a:b@h:1/x/y?q").unwrap();
        for (to, want) in [
            ("http://o/p", "http://o/p"),
            ("//o/p", "https://o/p"),
            ("/p?s=http://z", "https://h:1/p"),
            ("p", "https://h:1/x/p"),
            ("?r", "https://h:1/x/y"),
        ] {
            let next = u.join(to).unwrap();
            assert_eq!(next.to_string(), want, "{to}");
            assert_eq!(next.auth.is_some(), next.same_server(&u), "{to}");
        }
    }

    #[test]
    fn ranges_are_read_strictly() {
        assert_eq!(content_range("bytes 0-9/100"), Some((0, 9, 100)));
        for bad in [
            "",
            "bytes 5-3/10",
            "bytes 0-9/9",
            "bytes */10",
            "bytes 0-9/*",
            "bytes +0-9/10",
            "items 0-1/2",
            "bytes 0-1/99999999999999999999",
        ] {
            assert_eq!(content_range(bad), None, "{bad}");
        }
    }
}
