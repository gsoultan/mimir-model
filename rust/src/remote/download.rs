//! Keeping files that came over the network.

use super::{open_url, Options, Remote, Source};
use crate::error::Result;
use crate::interp::Until;
use crate::sha256::Sha256;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// Puts the whole file at a URL, one that [`Remote::open`] takes, into a
/// directory, and returns the path to read it from. If it is there already,
/// one small request to the server finds that out.
///
/// A copy is used again only while the server names the same version of the
/// file, with a strong `ETag`; a server that names none has the file sent
/// each time. Several processes can share a directory: a file appears in it
/// only when it is whole and on the disk. Nothing is ever removed from it
/// but the unfinished file of a download that failed.
///
/// Whoever can write to the directory can change the models in it.
pub fn download(url: &str, dir: impl AsRef<Path>, until: &Until<'_>) -> Result<PathBuf> {
    let dir = dir.as_ref();
    let source = open_url(url, until)?;
    let size = source.size();
    let identity = source.identity();
    let named = identity.as_deref().unwrap_or(url);
    let mut name = String::new();
    for b in Sha256::digest(named.as_bytes()) {
        name += &format!("{b:02x}");
    }
    let path = dir.join(format!("{name}.mim"));
    let kept = || fs::metadata(&path).is_ok_and(|m| m.is_file() && m.len() == size);
    if identity.is_some() && kept() {
        return Ok(path);
    }
    let remote = Remote::with_source(Box::new(source), Options::default(), until)?;
    let bytes = remote.into_whole(until)?;

    static COUNT: AtomicU64 = AtomicU64::new(0);
    let count = COUNT.fetch_add(1, Ordering::Relaxed);
    let part = dir.join(format!("{name}.{}-{count}.part", std::process::id()));
    fs::create_dir_all(dir)?;
    let written = write(&part, &bytes).and_then(|()| fs::rename(&part, &path));
    if let Err(e) = written {
        let _ = fs::remove_file(&part);
        // Windows does not replace a file that another process has open.
        if identity.is_none() || !kept() {
            return Err(e.into());
        }
    }
    Ok(path)
}

/// The data is on the disk before the file gets its name: otherwise a power
/// cut could leave a file of the right length and the wrong bytes.
fn write(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut f = fs::File::create_new(path)?;
    f.write_all(bytes)?;
    f.sync_all()
}
