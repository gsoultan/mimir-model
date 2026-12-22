//! The container writer (spec/container.md §10).

use std::io::{self, Write};
use std::path::Path;

use crate::bytes::{put, put_u16, put_u32, put_u64, to_usize};
use crate::dtype::{byte_size, DType};
use crate::error::{bail, Result};
use crate::file::Shape;
use crate::format::*;
use crate::sha256::Sha256;
use crate::sign::{self, Signature, SignedSection, SignedTensor};
use crate::File;

struct WTensor<'a> {
    name: &'a str,
    dtype: DType,
    shape: Shape,
    offset: u64,
    data: &'a [u8],
}

struct WSection<'a> {
    kind: SectionKind,
    flags: u32,
    data: &'a [u8],
}

/// Builds a mim file. Tensor and section bytes are borrowed, not copied, so
/// a writer can be fed slices of another file.
pub struct Writer<'a> {
    data_alignment: u32,
    hash: bool,
    tensors: Vec<WTensor<'a>>,
    sections: Vec<WSection<'a>>,
    sign: Option<Signing<'a>>,
}

type Sign<'a> = dyn Fn(&[u8]) -> Result<[u8; 64]> + 'a;

struct Signing<'a> {
    public_key: [u8; 32],
    signer: String,
    time: Option<i64>,
    sign: Box<Sign<'a>>,
}

impl Default for Writer<'_> {
    fn default() -> Self {
        Self::new()
    }
}

impl<'a> Writer<'a> {
    /// A writer with the default data alignment and hashing on.
    pub fn new() -> Self {
        Writer {
            data_alignment: DEFAULT_DATA_ALIGNMENT,
            hash: true,
            tensors: Vec::new(),
            sections: Vec::new(),
            sign: None,
        }
    }

    /// A writer of all that `f` holds but its signature, with every tensor
    /// at its offset. It writes the same file again, unsigned or signed anew
    /// with [`Writer::sign_with`].
    pub fn from_file(f: &File<'a>) -> Result<Self> {
        let mut w = Writer::new();
        w.data_alignment(f.preamble().data_alignment);
        // In the order of their data, packing puts each where it was.
        let mut tensors: Vec<_> = f.tensors().collect();
        tensors.sort_by_key(|t| (t.offset, t.length));
        for t in tensors {
            w.add_tensor(t.name, t.dtype, t.shape.dims(), f.tensor_data(&t))?;
        }
        for s in f.sections().iter() {
            if s.kind != SectionKind::WEIGHTS && s.kind != SectionKind::SIGNATURE {
                w.sections.push(WSection {
                    kind: s.kind,
                    flags: s.flags,
                    data: f.section_bytes(&s),
                });
            }
        }
        Ok(w)
    }

    /// Signs the file when it is written (spec/signing.md): `sign` is given
    /// the message, and returns its Ed25519 signature by the private key of
    /// `public_key`. The file records `signer`, which may be empty, and
    /// `time`, in seconds since 1970, if given.
    pub fn sign_with(
        &mut self,
        public_key: [u8; 32],
        signer: &str,
        time: Option<i64>,
        sign: impl Fn(&[u8]) -> Result<[u8; 64]> + 'a,
    ) -> Result<&mut Self> {
        if time.is_some_and(|t| t <= 0) {
            bail!(BadSignature, "the time of signing is not after 1970");
        }
        self.sign = Some(Signing {
            public_key,
            signer: signer.into(),
            time,
            sign: Box::new(sign),
        });
        Ok(self)
    }

    /// Sets the alignment of the weights section: a power of two from
    /// 4 KiB to 16 MiB, checked when the file is written.
    pub fn data_alignment(&mut self, alignment: u32) -> &mut Self {
        self.data_alignment = alignment;
        self
    }

    /// Turns SHA-256 section hashes on or off.
    pub fn hash(&mut self, on: bool) -> &mut Self {
        self.hash = on;
        self
    }

    /// Adds a tensor. Data is stored in the order tensors are added; the
    /// index is sorted by name.
    pub fn add_tensor(
        &mut self,
        name: &'a str,
        dtype: DType,
        shape: &[u64],
        data: &'a [u8],
    ) -> Result<()> {
        if name.is_empty() || name.len() > MAX_NAME_LENGTH {
            bail!(BadName, "{name:?}");
        }
        if shape.len() > MAX_RANK {
            bail!(BadShape, "tensor {name:?} rank {}", shape.len());
        }
        let size = byte_size(dtype, shape)?;
        if size != data.len() as u64 {
            bail!(
                SizeMismatch,
                "tensor {name:?} needs {size} bytes, got {}",
                data.len()
            );
        }
        self.tensors.push(WTensor {
            name,
            dtype,
            shape: Shape::new(shape)?,
            offset: 0,
            data,
        });
        Ok(())
    }

    /// Adds an encoded section (metadata, graph, or another kind).
    pub fn add_section(&mut self, kind: SectionKind, required: bool, data: &'a [u8]) -> Result<()> {
        if kind == SectionKind::WEIGHTS {
            bail!(Duplicate, "the weights section is written from tensors");
        }
        if kind == SectionKind::SIGNATURE {
            bail!(Duplicate, "the signature section is written by signing");
        }
        if self.sections.iter().any(|s| s.kind == kind) {
            bail!(Duplicate, "two {kind} sections");
        }
        self.sections.push(WSection {
            kind,
            flags: if required { FLAG_REQUIRED } else { 0 },
            data,
        });
        Ok(())
    }

    /// Writes the file to `out` and returns the number of bytes written.
    pub fn write_to<W: Write>(&mut self, out: W) -> Result<u64> {
        let align = u64::from(self.data_alignment);
        if !self.data_alignment.is_power_of_two()
            || !(MIN_DATA_ALIGNMENT..=MAX_DATA_ALIGNMENT).contains(&self.data_alignment)
        {
            bail!(BadAlignment, "data alignment {align}");
        }
        let overflow = || crate::Error::new(crate::Code::Overflow, "file size overflows u64");

        // Weights layout: canonical packing in insertion order.
        let mut end = 0u64;
        for t in &mut self.tensors {
            let n = t.data.len() as u64;
            t.offset = align_up(end, tensor_alignment(n)).ok_or_else(overflow)?;
            end = t.offset.checked_add(n).ok_or_else(overflow)?;
        }
        let data_len = end;

        // The index is sorted by name; the pool holds the names in that order.
        let mut order: Vec<usize> = (0..self.tensors.len()).collect();
        order.sort_unstable_by_key(|&i| self.tensors.get(i).map_or("", |t| t.name));
        if let Some(w) = order
            .windows(2)
            .find(|w| self.name(w, 0) == self.name(w, 1))
        {
            bail!(Duplicate, "tensor {:?}", self.name(w, 0));
        }
        let pool_len: u64 = self.tensors.iter().map(|t| t.name.len() as u64).sum();

        // Signing needs the hashes whether or not they are written.
        let mut sections: Vec<(SectionKind, u32, &[u8], [u8; 32])> = Vec::new();
        let mut weights_hash = [0; 32];
        let hashing = self.hash || self.sign.is_some();
        for s in &self.sections {
            let hash = match hashing {
                true => Sha256::digest(s.data),
                false => [0; 32],
            };
            sections.push((s.kind, s.flags, s.data, hash));
        }
        if hashing {
            let mut h = HashWriter(Sha256::new());
            self.write_weights(&mut Counter { w: &mut h, n: 0 }, 0)?;
            weights_hash = h.0.finish();
        }
        let signature;
        if let Some(by) = &self.sign {
            signature = self.signature(by, &order, &sections, data_len, weights_hash)?;
            let hash = Sha256::digest(&signature);
            sections.push((SectionKind::SIGNATURE, 0, &signature, hash));
        }

        let nsec = sections.len() as u64 + 1;
        let ntens = self.tensors.len() as u64;
        let index_len =
            INDEX_HEADER_SIZE + nsec * SECTION_ENTRY_SIZE + ntens * TENSOR_ENTRY_SIZE + pool_len;
        if index_len > MAX_INDEX_LENGTH || nsec > u64::from(u32::MAX) {
            bail!(IndexTooLarge, "index would be {index_len} bytes");
        }

        // Sections follow the index on 64-byte boundaries, then the weights.
        let mut pos = align_up(PREAMBLE_SIZE + index_len, 64).ok_or_else(overflow)?;
        let mut offs = Vec::with_capacity(sections.len());
        for (_, _, data, _) in &sections {
            offs.push(pos);
            pos = pos
                .checked_add(data.len() as u64)
                .and_then(|p| align_up(p, 64))
                .ok_or_else(overflow)?;
        }
        let data_off = align_up(pos, align).ok_or_else(overflow)?;
        let file_len = data_off.checked_add(data_len).ok_or_else(overflow)?;

        let mut head = vec![0u8; to_usize(PREAMBLE_SIZE + index_len)?];
        put(&mut head, 0, &MAGIC);
        put_u16(&mut head, 4, FORMAT_MAJOR);
        let minor = match self.sign {
            Some(_) => FORMAT_MINOR_SIGNED,
            None => FORMAT_MINOR,
        };
        put_u16(&mut head, 6, minor);
        put_u32(&mut head, 8, BYTE_ORDER_MARK);
        put_u32(&mut head, 12, self.data_alignment);
        put_u64(&mut head, 16, PREAMBLE_SIZE);
        put_u64(&mut head, 24, index_len);
        put_u64(&mut head, 32, data_off);
        put_u64(&mut head, 40, data_len);
        put_u64(&mut head, 48, file_len);

        let idx = PREAMBLE_SIZE as usize;
        put_u32(&mut head, idx, nsec as u32);
        put_u32(&mut head, idx + 4, ntens as u32);
        put_u64(&mut head, idx + 8, pool_len);

        let hash = self.hash;
        let mut put_section =
            |i: usize, kind: SectionKind, flags: u32, off: u64, n: u64, h: &[u8; 32]| {
                let e = idx + INDEX_HEADER_SIZE as usize + i * SECTION_ENTRY_SIZE as usize;
                put_u32(&mut head, e, kind.0);
                put_u32(&mut head, e + 4, flags);
                put_u64(&mut head, e + 8, off);
                put_u64(&mut head, e + 16, n);
                if hash {
                    put(&mut head, e + 24, &[HashAlg::SHA256.0]);
                    put(&mut head, e + 32, h);
                }
            };
        put_section(
            0,
            SectionKind::WEIGHTS,
            FLAG_REQUIRED,
            data_off,
            data_len,
            &weights_hash,
        );
        for (i, ((kind, flags, data, h), &off)) in sections.iter().zip(&offs).enumerate() {
            put_section(i + 1, *kind, *flags, off, data.len() as u64, h);
        }

        let rows = idx + (INDEX_HEADER_SIZE + nsec * SECTION_ENTRY_SIZE) as usize;
        let mut name_off = rows + self.tensors.len() * TENSOR_ENTRY_SIZE as usize;
        let pool_start = name_off;
        for (row, &i) in order.iter().enumerate() {
            let Some(t) = self.tensors.get(i) else {
                continue;
            };
            let r = rows + row * TENSOR_ENTRY_SIZE as usize;
            put_u32(&mut head, r, (name_off - pool_start) as u32);
            put_u32(&mut head, r + 4, t.name.len() as u32);
            put_u32(&mut head, r + 8, t.dtype.0);
            put(&mut head, r + 12, &[t.shape.rank() as u8]);
            for (d, &v) in t.shape.dims().iter().enumerate() {
                put_u64(&mut head, r + 16 + 8 * d, v);
            }
            put_u64(&mut head, r + 80, t.offset);
            put_u64(&mut head, r + 88, t.data.len() as u64);
            put(&mut head, name_off, t.name.as_bytes());
            name_off += t.name.len();
        }

        let mut cw = Counter { w: out, n: 0 };
        cw.write_all(&head)?;
        for ((_, _, data, _), &off) in sections.iter().zip(&offs) {
            cw.pad(off)?;
            cw.write_all(data)?;
        }
        cw.pad(data_off)?;
        self.write_weights(&mut cw, data_off)?;
        Ok(cw.n)
    }

    /// Signs what is about to be written, and encodes the section with it.
    fn signature(
        &self,
        by: &Signing<'_>,
        order: &[usize],
        sections: &[(SectionKind, u32, &[u8], [u8; 32])],
        data_len: u64,
        weights_hash: [u8; 32],
    ) -> Result<Vec<u8>> {
        let mut tensors = Vec::with_capacity(order.len());
        tensors.extend(order.iter().filter_map(|&i| {
            self.tensors.get(i).map(|t| SignedTensor {
                name: t.name,
                dtype: t.dtype,
                shape: t.shape,
                offset: t.offset,
                length: t.data.len() as u64,
            })
        }));
        let mut signed = vec![SignedSection {
            kind: SectionKind::WEIGHTS,
            flags: FLAG_REQUIRED,
            length: data_len,
            hash: weights_hash,
        }];
        signed.extend(
            sections
                .iter()
                .map(|&(kind, flags, data, hash)| SignedSection {
                    kind,
                    flags,
                    length: data.len() as u64,
                    hash,
                }),
        );
        let message = sign::message(tensors.into_iter(), signed, &by.signer, by.time);
        sign::encode(&Signature {
            public_key: &by.public_key,
            value: &(by.sign)(&message)?,
            signer: &by.signer,
            time: by.time,
        })
    }

    fn name(&self, pair: &[usize], k: usize) -> &'a str {
        pair.get(k)
            .and_then(|&i| self.tensors.get(i))
            .map_or("", |t| t.name)
    }

    fn write_weights<W: Write>(&self, cw: &mut Counter<W>, base: u64) -> Result<()> {
        for t in &self.tensors {
            cw.pad(base + t.offset)?;
            cw.write_all(t.data)?;
        }
        Ok(())
    }

    /// Encodes the file into memory.
    pub fn to_vec(&mut self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        self.write_to(&mut out)?;
        Ok(out)
    }

    /// Writes the file atomically: to a temporary file in the same
    /// directory, synced to disk, then renamed over `path`. A crash leaves
    /// the old file or the new one, never a partial one.
    pub fn write_file(&mut self, path: impl AsRef<Path>) -> Result<()> {
        create(path.as_ref(), |w| self.write_to(w)).map(|_| ())
    }
}

/// Makes a file with what `write` writes. It appears under its name when it
/// is complete; until then, and if anything fails, whatever has that name
/// stays.
pub(crate) fn create<T>(
    path: &Path,
    write: impl FnOnce(&mut io::BufWriter<&std::fs::File>) -> Result<T>,
) -> Result<T> {
    let dir = path
        .parent()
        .filter(|d| !d.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let stem = path.file_name().and_then(|n| n.to_str()).unwrap_or("out");
    // A name no other writer picks: this process, this moment, and a
    // retry counter in case it exists anyway.
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.subsec_nanos());
    let mut created = None;
    for attempt in 0..64u32 {
        let tmp = dir.join(format!(
            ".mim-{stem}-{}-{nanos}-{attempt}",
            std::process::id()
        ));
        match std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
        {
            Ok(f) => {
                created = Some((tmp, f));
                break;
            }
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {}
            Err(e) => return Err(e.into()),
        }
    }
    let Some((tmp, file)) = created else {
        bail!(Io, "could not create a temporary file in {}", dir.display());
    };
    let result = (|| {
        let mut bw = io::BufWriter::with_capacity(1 << 20, &file);
        let done = write(&mut bw)?;
        bw.flush()?;
        drop(bw);
        file.sync_all()?;
        Ok(done)
    })();
    drop(file);
    let result = result.and_then(|done| {
        std::fs::rename(&tmp, path)?;
        Ok(done)
    });
    if result.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    result
}

struct HashWriter(Sha256);

impl Write for HashWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.0.update(buf);
        Ok(buf.len())
    }
    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct Counter<W> {
    w: W,
    n: u64,
}

const ZEROS: [u8; 4096] = [0; 4096];

impl<W: Write> Counter<W> {
    fn write_all(&mut self, b: &[u8]) -> Result<()> {
        self.w.write_all(b)?;
        self.n += b.len() as u64;
        Ok(())
    }

    fn pad(&mut self, to: u64) -> Result<()> {
        while self.n < to {
            let n = (to - self.n).min(ZEROS.len() as u64) as usize;
            self.write_all(ZEROS.get(..n).unwrap_or(&[]))?;
        }
        Ok(())
    }
}
