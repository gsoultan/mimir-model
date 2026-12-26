//! The threads that make the requests.

use super::http::{content_range, Signing, Target, Url, TICK};
use crate::error::{Error, Result};
use crate::Code;
use kinetio::time::timeout;
use kinetio::Runtime;
use kinetio_http_io::{ClientConn, ClientError};
use std::fmt;
use std::future::Future;
use std::io::ErrorKind;
use std::pin::pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender, SyncSender};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

/// How long making a connection may take, all told.
const CONNECT: Duration = Duration::from_secs(30);
/// How long to wait for the end of a body whose bytes have all come.
const LAST: Duration = Duration::from_secs(1);
const MAX_REDIRECTS: usize = 10;
/// The most bytes handed over at once.
const PIECE: usize = 1 << 20;
/// Connections a worker keeps: to a server, and to those it redirects to.
const KEEP: usize = 4;

/// A failure, and whether to ask again.
pub(super) struct Failure {
    pub again: bool,
    pub error: Error,
}

/// A failure of the network, which may pass.
fn network(url: &Url, what: impl fmt::Display) -> Failure {
    Failure {
        again: true,
        error: Error::new(Code::Io, format!("{url}: {what}")),
    }
}

/// What asking again does not change.
fn last(url: &Url, what: impl fmt::Display) -> Failure {
    Failure {
        again: false,
        error: Error::new(Code::Io, format!("{url}: {what}")),
    }
}

/// A range to read.
pub(super) struct Job {
    file: Arc<Target>,
    at: u64,
    len: usize,
    stop: Arc<AtomicBool>,
    pieces: SyncSender<Fetched>,
    /// Buffers of pieces that were copied, to be filled again.
    empty: Receiver<Vec<u8>>,
}

/// The caller's side of a job. The worker stops when it is dropped.
pub(super) struct Pieces {
    stop: Arc<AtomicBool>,
    pieces: Receiver<Fetched>,
    empty: Sender<Vec<u8>>,
}

pub(super) enum Fetched {
    Bytes(Vec<u8>),
    End(Outcome),
    /// Nothing came yet.
    Nothing,
}

pub(super) enum Outcome {
    Whole,
    Failed(Failure),
    /// The worker died, which it does not.
    Gone,
}

impl Job {
    pub fn new(file: Arc<Target>, at: u64, len: usize) -> (Job, Pieces) {
        let stop = Arc::new(AtomicBool::new(false));
        // One piece is copied while the next is read.
        let (pieces, received) = mpsc::sync_channel(1);
        let (back, empty) = mpsc::channel();
        let job = Job {
            file,
            at,
            len,
            stop: Arc::clone(&stop),
            pieces,
            empty,
        };
        let pieces = Pieces {
            stop,
            pieces: received,
            empty: back,
        };
        (job, pieces)
    }
}

impl Pieces {
    pub fn next(&mut self, wait: Duration) -> Fetched {
        match self.pieces.recv_timeout(wait) {
            Ok(fetched) => fetched,
            Err(RecvTimeoutError::Timeout) => Fetched::Nothing,
            Err(RecvTimeoutError::Disconnected) => Fetched::End(Outcome::Gone),
        }
    }

    pub fn give_back(&self, bytes: Vec<u8>) {
        // If it is not needed any more, it goes.
        let _ = self.empty.send(bytes);
    }
}

impl Drop for Pieces {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
    }
}

/// A thread with a runtime. It ends when this is dropped.
pub(super) struct Worker {
    jobs: Sender<Job>,
}

impl Worker {
    pub fn start() -> Result<Worker> {
        let (jobs, received) = mpsc::channel();
        let (ready, built) = mpsc::sync_channel(1);
        let run = move || {
            // It waits for one thing at a time, and sleeps meanwhile.
            let runtime = kinetio::Builder::new()
                .entries(16)
                .timer_capacity(16)
                .spin(Duration::ZERO)
                .build();
            match runtime {
                Ok(runtime) => {
                    let _ = ready.send(Ok(()));
                    work(&runtime, &received);
                }
                Err(e) => {
                    let _ = ready.send(Err(e));
                }
            }
        };
        thread::Builder::new()
            .name("mim-remote".into())
            .spawn(run)?;
        match built.recv() {
            Ok(built) => built?,
            Err(_) => return Err(Error::new(Code::Io, "the network thread did not start")),
        }
        Ok(Worker { jobs })
    }

    pub fn give(&self, (job, pieces): (Job, Pieces)) -> Result<Pieces> {
        match self.jobs.send(job) {
            Ok(()) => Ok(pieces),
            Err(_) => Err(Error::new(Code::Io, "the network thread is gone")),
        }
    }
}

fn work(runtime: &Runtime, jobs: &Receiver<Job>) {
    let mut kept = Kept(Vec::new());
    for job in jobs {
        let outcome = match runtime.block_on(job.get(&mut kept)) {
            Ok(()) => Outcome::Whole,
            Err(f) => Outcome::Failed(f),
        };
        let _ = job.pieces.send(Fetched::End(outcome));
    }
}

/// Where a connection goes: whether over TLS, the host and the port.
type Route = (bool, String, u16);

/// Connections that can take another request, the newest last.
struct Kept(Vec<(Route, ClientConn)>);

impl Kept {
    fn take(&mut self, url: &Url) -> Option<ClientConn> {
        let to = |r: &Route| (r.0, r.1.as_str(), r.2) == (url.tls, url.host.as_str(), url.port);
        let i = self.0.iter().position(|(route, _)| to(route))?;
        Some(self.0.remove(i).1)
    }

    fn put(&mut self, url: &Url, c: ClientConn) {
        if !c.is_reusable() {
            return;
        }
        if self.0.len() >= KEEP {
            self.0.remove(0);
        }
        self.0.push(((url.tls, url.host.clone(), url.port), c));
    }
}

/// The head of an answer, as far as it matters.
#[derive(Default)]
struct Head {
    status: u16,
    range: Option<String>,
    etag: Option<String>,
    location: Option<String>,
    length: Option<u64>,
}

/// Why a wait ended without its result.
enum Wait {
    Stopped,
    TooLong,
}

impl Job {
    /// Waits for something, but not after the caller has left, nor for
    /// longer than a limit.
    async fn wait<F: Future>(
        &self,
        limit: Duration,
        what: F,
    ) -> std::result::Result<F::Output, Wait> {
        let mut what = pin!(what);
        let end = Instant::now() + limit;
        loop {
            let left = end.saturating_duration_since(Instant::now());
            if let Ok(done) = timeout(left.min(TICK), what.as_mut()).await {
                return Ok(done);
            }
            if self.stop.load(Ordering::Relaxed) {
                return Err(Wait::Stopped);
            }
            if left.is_zero() {
                return Err(Wait::TooLong);
            }
        }
    }

    /// Makes the request, and the ones it is sent on to.
    async fn get(&self, kept: &mut Kept) -> std::result::Result<(), Failure> {
        let end = self.at + self.len as u64 - 1;
        let range = format!("bytes={}-{end}", self.at);
        let mut url = self.file.url.clone();
        for _ in 0..=MAX_REDIRECTS {
            let (mut c, head) = self.send(&url, &range, kept).await?;
            match head.status {
                206 => {}
                301 | 302 | 303 | 307 | 308 => {
                    let Some(next) = head.location else {
                        return Err(last(&url, "a redirect to nowhere"));
                    };
                    if self.file.sign.is_some() {
                        let what = "sends the request elsewhere: is the region right?";
                        return Err(last(&url, what));
                    }
                    let next = url.join(&next).map_err(|error| Failure {
                        again: false,
                        error,
                    })?;
                    if url.tls && !next.tls {
                        return Err(last(&url, "a redirect to a URL that is not https"));
                    }
                    if head.length.is_some_and(|n| n <= 4096) {
                        // Past its short body the connection can be used again.
                        let mut body = Vec::with_capacity(4096);
                        while let Ok(Ok(1..)) = self.wait(LAST, c.read_body(&mut body)).await {}
                    }
                    kept.put(&url, c);
                    url = next;
                    continue;
                }
                200 => return Err(last(&url, "the server does not answer range requests")),
                412 => return Err(last(&url, "the file changed while it was being read")),
                status @ (429 | 500..) => {
                    return Err(network(&url, format!("the server answered {status}")))
                }
                status => return Err(last(&url, format!("the server answered {status}"))),
            }
            let got = head.range.unwrap_or_default();
            let Some((first, until, total)) = content_range(&got) else {
                return Err(last(&url, format!("Content-Range {got:?}")));
            };
            if (first, until) != (self.at, end) {
                let at = self.at;
                let what = format!("the server sent bytes {first}-{until} for {at}-{end}");
                return Err(last(&url, what));
            }
            if head.length.is_some_and(|n| n != self.len as u64) {
                return Err(last(&url, "the length is not that of the range"));
            }
            let (size, etag) = self.file.first.get_or_init(|| (total, head.etag.clone()));
            let other = |a: &String| head.etag.as_ref().is_some_and(|b| a != b);
            if *size != total || etag.as_ref().is_some_and(other) {
                return Err(last(&url, "the file changed while it was being read"));
            }
            self.body(&url, &mut c).await?;
            kept.put(&url, c);
            return Ok(());
        }
        Err(last(&self.file.url, "too many redirects"))
    }

    /// Hands over the body, which must be as long as the range.
    async fn body(&self, url: &Url, c: &mut ClientConn) -> std::result::Result<(), Failure> {
        let stall = self.file.options.stall;
        let mut left = self.len;
        while left > 0 {
            let want = left.min(PIECE);
            let mut piece = self.empty.try_recv().unwrap_or_default();
            piece.clear();
            piece.reserve_exact(want);
            let mut short = None;
            while piece.len() < want && short.is_none() {
                match self.wait(stall, c.read_body(&mut piece)).await {
                    Ok(Ok(0)) => short = Some(last(url, "the answer is shorter than the range")),
                    Ok(Ok(_)) => {}
                    Ok(Err(e)) => short = Some(explain(url, e)),
                    Err(e) => return Err(gave_up(url, &e)),
                }
            }
            if piece.len() > left {
                return Err(last(url, "the answer is longer than the range"));
            }
            left -= piece.len();
            // What came before a failure need not be asked for again.
            if self.pieces.send(Fetched::Bytes(piece)).is_err() {
                return Err(gave_up(url, &Wait::Stopped));
            }
            if let Some(failure) = short {
                return Err(failure);
            }
        }
        if !c.is_reusable() {
            // The end of a chunked body is still to come. If it does not,
            // that costs the connection and nothing else.
            let mut more = Vec::new();
            if let Ok(Ok(1..)) = self.wait(LAST, c.read_body(&mut more)).await {
                return Err(last(url, "the answer is longer than the range"));
            }
        }
        Ok(())
    }

    /// Sends a request and reads the head of the answer, on a connection
    /// that is there or on a new one.
    async fn send(
        &self,
        url: &Url,
        range: &str,
        kept: &mut Kept,
    ) -> std::result::Result<(ClientConn, Head), Failure> {
        let stall = self.file.options.stall;
        let mut old = kept.take(url);
        loop {
            let reused = old.is_some();
            let mut c = match old.take() {
                Some(c) => c,
                None => self.connect(url).await?,
            };
            let mut request = self.request(url, range).into_bytes();
            let mut head = Head::default();
            let fields = |name: &str, value: &str| head.see(name, value);
            match self.wait(stall, c.start(&mut request, false, fields)).await {
                Ok(Ok(response)) => {
                    head.status = response.status.as_u16();
                    return Ok((c, head));
                }
                // The server had closed it, which says nothing of a new one.
                Ok(Err(e)) if e.stale && reused => {}
                Ok(Err(e)) => return Err(explain(url, e.error)),
                Err(e) => return Err(gave_up(url, &e)),
            }
        }
    }

    fn request(&self, url: &Url, range: &str) -> String {
        let file = &*self.file;
        let host = url.authority();
        // A proxy is told the whole URL, unless it only passes on bytes.
        let proxy = file.proxies.proxy_for(url.tls, &url.host, url.port);
        let proxy = proxy.filter(|_| !url.tls);
        let through = proxy.map_or(String::new(), |_| format!("http://{host}"));
        let mark = if url.query.is_empty() { "" } else { "?" };
        let mut r = format!(
            "GET {through}{}{mark}{} HTTP/1.1\r\nHost: {host}\r\nRange: {range}\r\n\
             Accept-Encoding: identity\r\nUser-Agent: mim\r\n",
            url.path, url.query
        );
        // A weak tag, W/"…", never matches (RFC 9110, section 13.1.1).
        let tag = file.first.get().and_then(|f| f.1.as_deref());
        let tag = tag.filter(|t| t.starts_with('"'));
        let mut add = |name: &str, value: &str| {
            r.push_str(name);
            r.push_str(": ");
            r.push_str(value);
            r.push_str("\r\n");
        };
        if let Some(tag) = tag {
            add("If-Match", tag);
        }
        if let Some(auth) = proxy.and_then(|p| p.authorization()) {
            add("Proxy-Authorization", auth);
        }
        if url.same_server(&file.url) {
            url.auth.iter().for_each(|auth| add("Authorization", auth));
            for (name, value) in &file.options.headers {
                add(name, value);
            }
        }
        if let Some(sign) = &file.sign {
            let signed = sign(&Signing {
                host: &host,
                path: &url.path,
                query: &url.query,
                range,
                if_match: tag,
            });
            signed.iter().for_each(|(name, value)| add(name, value));
        }
        r.push_str("\r\n");
        r
    }

    async fn connect(&self, url: &Url) -> std::result::Result<ClientConn, Failure> {
        let (host, port, tls) = (url.host.as_str(), url.port, self.file.tls.as_ref());
        let made = match self.file.proxies.proxy_for(url.tls, host, port) {
            _ if url.tls && tls.is_none() => {
                return Err(last(url, "https needs the tls feature"));
            }
            Some(proxy) if url.tls => {
                let tunnel = ClientConn::connect_via(proxy, host, port, tls, CONNECT);
                self.wait(CONNECT, tunnel).await
            }
            Some(proxy) => {
                let direct = ClientConn::connect(proxy.host(), proxy.port(), None, CONNECT);
                self.wait(CONNECT, direct).await
            }
            None => {
                let direct = ClientConn::connect(host, port, tls.filter(|_| url.tls), CONNECT);
                self.wait(CONNECT, direct).await
            }
        };
        match made {
            Ok(Ok(c)) => Ok(c),
            Ok(Err(e)) => Err(explain(url, e)),
            Err(e) => Err(gave_up(url, &e)),
        }
    }
}

impl Head {
    fn see(&mut self, name: &str, value: &str) {
        let field = match name.to_ascii_lowercase().as_str() {
            "content-range" => &mut self.range,
            "etag" => &mut self.etag,
            "location" => &mut self.location,
            "content-length" => {
                self.length = value.trim().parse().ok();
                return;
            }
            _ => return,
        };
        *field = Some(value.trim().to_string());
    }
}

/// Whether an error of a connection may pass.
fn explain(url: &Url, e: ClientError) -> Failure {
    match &e {
        // A certificate that is wrong stays wrong.
        ClientError::Tls(io) if io.kind() == ErrorKind::InvalidData => last(url, e),
        ClientError::Proxy(status) if status.as_u16() < 500 => last(url, e),
        ClientError::InvalidResponse => last(url, "the answer is not HTTP/1.1"),
        ClientError::InvalidRequest(_) => last(url, e),
        ClientError::TimedOut => network(url, "the server took too long"),
        _ => network(url, e),
    }
}

fn gave_up(url: &Url, e: &Wait) -> Failure {
    match e {
        // Nobody sees it: the caller has left.
        Wait::Stopped => last(url, "stopped"),
        Wait::TooLong => network(url, "the server took too long"),
    }
}
