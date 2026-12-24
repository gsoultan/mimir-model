//! Reading files over the network by byte range, instead of downloading
//! them whole.
//!
//! [`Remote::open`] reads the index and every section but the weights, so
//! that what a model is can be looked at before any weight is fetched. The
//! tensors are then fetched as they are asked for, in parallel ranges that go
//! straight into memory: [`Remote::fetch_graph`] takes those that the graph
//! uses, [`Remote::fetch`] the ones named.
//!
//! ```no_run
//! use mim::interp::{Program, Until};
//! use mim::remote::Remote;
//!
//! let mut r = Remote::open("https://example.com/model.mim", &Until::default())?;
//! println!("{} tensors", r.file()?.num_tensors());
//! r.fetch_graph(&Until::default())?;
//! let program = Program::load(&r.file()?)?;
//! # Ok::<(), mim::Error>(())
//! ```
//!
//! [`download`] keeps whole files in a directory
//! instead, so that the next start does not fetch them again.
//!
//! `http://` URLs, and `s3://bucket/key` ones at an `http://` endpoint, need
//! the `remote` feature, which reads them with kinetio-http. `https://` ones,
//! AWS's S3 among them, need the `tls` feature. A [`Source`] of the caller's
//! needs neither.

#[cfg(feature = "remote")]
mod download;
#[cfg(feature = "remote")]
mod http;
#[cfg(feature = "remote")]
mod s3;
#[cfg(feature = "remote")]
mod worker;

#[cfg(feature = "remote")]
pub use download::download;
#[cfg(feature = "remote")]
pub use http::{Http, HttpOptions};
#[cfg(feature = "remote")]
pub use s3::{parse_s3_url, S3};

use crate::bytes::to_usize;
use crate::error::{bail, Result};
use crate::file::{parse_preamble, parse_sections};
use crate::format::{SectionKind, PREAMBLE_SIZE};
use crate::interp::Until;
use crate::File;
use std::collections::BTreeSet;
use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};
use std::thread;

/// Called now and then while a source waits; an error ends the wait.
pub type Check<'c> = dyn Fn() -> Result<()> + Sync + 'c;

/// A file that is read by byte range, from several threads at once.
pub trait Source: Send + Sync {
    /// The file's length in bytes.
    fn size(&self) -> u64;

    /// Fills `to` with the bytes from offset `at`, or fails. It must not wait
    /// for long without calling `check`, and must not wait for ever.
    fn read_at(&self, to: &mut [u8], at: u64, check: &Check<'_>) -> Result<()>;
}

/// How weights are fetched.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// How many ranges are fetched at once; 8 by default.
    pub concurrency: usize,
    /// The most bytes one request asks for; 16 MiB by default.
    pub chunk: usize,
    /// Two tensors with at most this many bytes between them are fetched
    /// with one request; 1 MiB by default.
    pub gap: usize,
    /// Larger files are refused. There is no limit by default but memory:
    /// a file takes as much as it is long, though most systems give it out
    /// only as it is written to.
    pub max_bytes: u64,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            concurrency: 8,
            chunk: 16 << 20,
            gap: 1 << 20,
            max_bytes: u64::MAX,
        }
    }
}

/// A file opened over the network. All of it but the weights is there from
/// the start; a tensor's bytes are zeros until it is fetched.
pub struct Remote {
    source: Box<dyn Source>,
    options: Options,
    buf: Vec<u8>,
    /// Every tensor's bytes in the file, in their order there.
    tensors: Vec<Tensor>,
    /// Where each tensor, in the order of names, is in `tensors`.
    places: Vec<usize>,
    fetched: u64,
}

#[derive(Clone, Copy, Debug)]
struct Tensor {
    from: usize,
    to: usize,
    here: bool,
}

impl fmt::Debug for Remote {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Remote")
            .field("size", &self.buf.len())
            .field("fetched", &self.fetched)
            .finish_non_exhaustive()
    }
}

/// Whether `name` is a URL that [`Remote::open`] opens rather than a path.
pub fn is_url(name: &str) -> bool {
    ["https://", "http://", "s3://"]
        .iter()
        .any(|scheme| name.starts_with(scheme))
}

/// Puts the file at a URL into a directory. Without the `remote` feature
/// this is an error.
#[cfg(not(feature = "remote"))]
pub fn download(
    url: &str,
    dir: impl AsRef<std::path::Path>,
    until: &Until<'_>,
) -> Result<std::path::PathBuf> {
    let _ = dir;
    Remote::open(url, until).map(|_| std::path::PathBuf::new())
}

#[cfg(feature = "remote")]
fn open_url(url: &str, until: &Until<'_>) -> Result<Http> {
    if url.starts_with("s3://") {
        let (bucket, key) = parse_s3_url(url)?;
        return S3::from_env(bucket, key).open(HttpOptions::default(), until);
    }
    Http::open(url, HttpOptions::default(), until)
}

impl Remote {
    /// Opens an `http://` or `https://` URL, or an `s3://bucket/key` object
    /// with the credentials, region and endpoint (`AWS_ENDPOINT_URL`) of the
    /// environment. It gives up when `until` says so.
    ///
    /// Without the `remote` feature this is an error.
    #[cfg(not(feature = "remote"))]
    pub fn open(url: &str, until: &Until<'_>) -> Result<Remote> {
        let _ = (url, until);
        bail!(
            Io,
            "URLs need the remote feature, https ones the tls feature"
        );
    }

    /// Opens an `http://` or `https://` URL, or an `s3://bucket/key` object
    /// with the credentials, region and endpoint (`AWS_ENDPOINT_URL`) of the
    /// environment. It gives up when `until` says so.
    #[cfg(feature = "remote")]
    pub fn open(url: &str, until: &Until<'_>) -> Result<Remote> {
        let source = Box::new(open_url(url, until)?);
        Remote::with_source(source, Options::default(), until)
    }

    /// Opens the file of any source.
    pub fn with_source(
        source: Box<dyn Source>,
        options: Options,
        until: &Until<'_>,
    ) -> Result<Remote> {
        let size = source.size();
        if size > options.max_bytes {
            let limit = options.max_bytes;
            bail!(OverBudget, "the file is {size} bytes, the limit is {limit}");
        }
        let mut head = [0; PREAMBLE_SIZE as usize];
        if size < PREAMBLE_SIZE {
            bail!(Truncated, "the file is {size} bytes");
        }
        let check = || until.check();
        source.read_at(&mut head, 0, &check)?;
        let pre = parse_preamble(&head, size)?;
        let len = to_usize(size)?;
        // Ask first: making a zeroed vector aborts when there is no memory.
        if Vec::<u8>::new().try_reserve_exact(len).is_err() {
            bail!(OverBudget, "cannot allocate {size} bytes");
        }
        let mut r = Remote {
            source,
            options,
            buf: vec![0; len],
            tensors: Vec::new(),
            places: Vec::new(),
            fetched: 0,
        };
        if let Some(to) = r.buf.get_mut(..head.len()) {
            to.copy_from_slice(&head);
        }
        // The preamble was checked to keep this inside the file.
        let index = pre.index_offset as usize..(pre.index_offset + pre.index_length) as usize;
        r.read(vec![(index.start, index.end)], until)?;
        let mut spans = Vec::new();
        for s in parse_sections(r.buf.get(index).unwrap_or_default())? {
            if s.kind == SectionKind::WEIGHTS {
                continue;
            }
            match s.offset.checked_add(s.length) {
                Some(end) if end <= size => spans.push((s.offset as usize, end as usize)),
                _ => bail!(OutOfBounds, "{} section", s.kind),
            }
        }
        let spans = r.join(spans);
        r.read(spans, until)?;

        let f = File::parse(&r.buf)?;
        let base = f.preamble().data_offset;
        let mut tensors: Vec<(usize, Tensor)> = f
            .tensors()
            .map(|t| {
                let from = (base + t.offset) as usize;
                Tensor {
                    from,
                    to: from + t.length as usize,
                    here: t.length == 0,
                }
            })
            .enumerate()
            .collect();
        tensors.sort_unstable_by_key(|(_, t)| (t.from, t.to));
        r.places = vec![0; tensors.len()];
        for (place, (i, t)) in tensors.into_iter().enumerate() {
            if let Some(p) = r.places.get_mut(i) {
                *p = place;
            }
            r.tensors.push(t);
        }
        Ok(r)
    }

    /// The file, with zeros for what is not fetched yet. It was checked when
    /// it was opened, so the error does not happen.
    pub fn file(&self) -> Result<File<'_>> {
        File::parse(&self.buf)
    }

    /// The file's bytes, with zeros for what was not fetched.
    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    /// Fetches the named tensors that are not there yet.
    pub fn fetch(&mut self, names: &[&str], until: &Until<'_>) -> Result<()> {
        let f = self.file()?;
        let mut wanted = Vec::with_capacity(names.len());
        for name in names {
            match f.tensor_index(name) {
                Some(i) => wanted.push(i),
                None => bail!(NotFound, "tensor {name:?}"),
            }
        }
        self.fetch_tensors(wanted, until)
    }

    /// Fetches every tensor that is not there yet, after which
    /// [`File::verify_hashes`] can check the whole.
    pub fn fetch_all(&mut self, until: &Until<'_>) -> Result<()> {
        self.fetch_tensors((0..self.places.len()).collect(), until)
    }

    /// Fetches the tensors that the graph uses: its weights, its constants
    /// and the first values of its variables.
    pub fn fetch_graph(&mut self, until: &Until<'_>) -> Result<()> {
        let f = self.file()?;
        let g = f.graph()?;
        let stored = g.values().filter(|v| v.kind.is_stored() && !v.zero_init);
        let wanted = stored.map(|v| v.tensor as usize).collect();
        self.fetch_tensors(wanted, until)
    }

    /// A tensor's bytes, fetched first if need be.
    pub fn tensor(&mut self, name: &str, until: &Until<'_>) -> Result<&[u8]> {
        self.fetch(&[name], until)?;
        let f = self.file()?;
        match f.tensor(name) {
            Some(t) => Ok(f.tensor_data(&t)),
            None => bail!(NotFound, "tensor {name:?}"),
        }
    }

    /// Every byte of the file, also those that belong to nothing.
    #[cfg(feature = "remote")]
    fn into_whole(mut self, until: &Until<'_>) -> Result<Vec<u8>> {
        self.read(vec![(0, self.buf.len())], until)?;
        Ok(self.buf)
    }

    /// Whether every tensor was fetched.
    pub fn is_complete(&self) -> bool {
        self.tensors.iter().all(|t| t.here)
    }

    /// How many bytes were fetched so far.
    pub fn bytes_fetched(&self) -> u64 {
        self.fetched
    }

    fn fetch_tensors(&mut self, wanted: Vec<usize>, until: &Until<'_>) -> Result<()> {
        let places: BTreeSet<usize> = wanted
            .iter()
            .filter_map(|i| self.places.get(*i).copied())
            .filter(|p| self.tensors.get(*p).is_some_and(|t| !t.here))
            .collect();
        let spans = places.iter().filter_map(|p| self.tensors.get(*p));
        let spans = self.join(spans.map(|t| (t.from, t.to)).collect());
        self.read(spans, until)?;
        for p in places {
            if let Some(t) = self.tensors.get_mut(p) {
                t.here = true;
            }
        }
        Ok(())
    }

    /// Joins spans that nearly touch, but not across a tensor that is there
    /// already: what was read, and maybe checked, is never written again.
    fn join(&self, mut spans: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
        spans.sort_unstable();
        spans.retain(|(from, to)| from < to);
        let mut joined: Vec<(usize, usize)> = Vec::new();
        for (from, to) in spans {
            match joined.last_mut() {
                Some(last)
                    if from <= last.1
                        || from - last.1 <= self.options.gap && !self.any_here(last.1, from) =>
                {
                    last.1 = last.1.max(to);
                }
                _ => joined.push((from, to)),
            }
        }
        joined
    }

    /// Whether a tensor that was fetched has bytes in a range.
    fn any_here(&self, from: usize, to: usize) -> bool {
        let first = self.tensors.partition_point(|t| t.to <= from);
        let rest = self.tensors.get(first..).unwrap_or_default();
        let mut within = rest.iter().take_while(|t| t.from < to);
        within.any(|t| t.here && t.from < t.to)
    }

    /// Reads spans, which are in order and apart, into the buffer: in chunks,
    /// on as many threads as the options say.
    fn read(&mut self, spans: Vec<(usize, usize)>, until: &Until<'_>) -> Result<()> {
        let chunk = self.options.chunk.max(1);
        let mut chunks = Vec::new();
        let (mut rest, mut at) = (self.buf.as_mut_slice(), 0);
        for (from, to) in spans {
            let (Some(skip), Some(n)) = (from.checked_sub(at), to.checked_sub(from)) else {
                bail!(OutOfBounds, "bytes {from} to {to}");
            };
            let Some((span, after)) = rest
                .split_at_mut_checked(skip)
                .and_then(|(_, r)| r.split_at_mut_checked(n))
            else {
                bail!(OutOfBounds, "bytes {from} to {to}");
            };
            let starts = (from as u64..).step_by(chunk);
            chunks.extend(starts.zip(span.chunks_mut(chunk)));
            (rest, at) = (after, to);
        }
        until.check()?;
        let total: u64 = chunks.iter().map(|(_, c)| c.len() as u64).sum();
        let threads = self.options.concurrency.clamp(1, 256).min(chunks.len());
        // Taken from the end, so the first comes first.
        chunks.reverse();
        let chunks = Mutex::new(chunks);
        let failed = AtomicBool::new(false);
        let error = Mutex::new(None);
        let source = &*self.source;
        let check = || {
            if failed.load(Ordering::Relaxed) {
                bail!(Stopped, "another range failed");
            }
            until.check()
        };
        let work = || loop {
            if failed.load(Ordering::Relaxed) {
                return;
            }
            let next = chunks.lock().unwrap_or_else(PoisonError::into_inner).pop();
            let Some((at, to)) = next else {
                return;
            };
            if let Err(e) = source.read_at(to, at, &check) {
                let mut first = error.lock().unwrap_or_else(PoisonError::into_inner);
                if !failed.swap(true, Ordering::Relaxed) {
                    *first = Some(e);
                }
                return;
            }
        };
        thread::scope(|scope| {
            for _ in 1..threads {
                // With fewer threads it takes longer.
                if thread::Builder::new().spawn_scoped(scope, work).is_err() {
                    break;
                }
            }
            work();
        });
        match error.into_inner().unwrap_or_else(PoisonError::into_inner) {
            Some(e) => Err(e),
            None => {
                self.fetched += total;
                Ok(())
            }
        }
    }
}
