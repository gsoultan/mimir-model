//! The container reader (spec/container.md).

use std::cmp::Ordering;

use crate::bytes::{sub, to_usize, u16_at, u32_at, u64_at};
use crate::dtype::{byte_size, DType};
use crate::error::{bail, Code, Error, Result};
use crate::format::*;
use crate::sha256::Sha256;
use std::sync::{Mutex, PoisonError};

/// The decoded 64-byte preamble.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Preamble {
    /// Container major version.
    pub major: u16,
    /// Container minor version.
    pub minor: u16,
    /// Alignment of the weights section.
    pub data_alignment: u32,
    /// Offset of the index.
    pub index_offset: u64,
    /// Length of the index.
    pub index_length: u64,
    /// Offset of the weights section.
    pub data_offset: u64,
    /// Length of the weights section.
    pub data_length: u64,
    /// Length of the whole file.
    pub file_length: u64,
}

/// One entry of the section table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Section {
    /// What the section holds.
    pub kind: SectionKind,
    /// Flags; only [`FLAG_REQUIRED`] is defined.
    pub flags: u32,
    /// Absolute offset in the file.
    pub offset: u64,
    /// Length in bytes.
    pub length: u64,
    /// Hash algorithm.
    pub hash_alg: HashAlg,
    /// The hash, or zeros.
    pub hash: [u8; 32],
}

impl Section {
    /// Whether the section carries the required flag.
    pub fn required(&self) -> bool {
        self.flags & FLAG_REQUIRED != 0
    }
}

/// A tensor's shape: up to [`MAX_RANK`] dimensions, held inline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Shape {
    dims: [u64; MAX_RANK],
    rank: u8,
}

impl Shape {
    /// A shape from its dimensions, or `bad-shape` if there are more than 8.
    pub fn new(dims: &[u64]) -> Result<Shape> {
        let mut s = Shape::default();
        let Some(d) = s.dims.get_mut(..dims.len()) else {
            bail!(BadShape, "rank {} exceeds {MAX_RANK}", dims.len());
        };
        d.copy_from_slice(dims);
        s.rank = dims.len() as u8;
        Ok(s)
    }

    /// The dimensions.
    pub fn dims(&self) -> &[u64] {
        self.dims.get(..usize::from(self.rank)).unwrap_or(&[])
    }

    /// The number of dimensions.
    pub fn rank(&self) -> usize {
        usize::from(self.rank)
    }

    /// The number of elements (1 for a scalar), saturating at `u64::MAX`.
    pub fn elems(&self) -> u64 {
        self.dims().iter().fold(1u64, |n, &d| n.saturating_mul(d))
    }
}

/// One tensor's description. `offset` is relative to the start of the
/// weights section.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorInfo<'a> {
    /// The tensor's name, borrowed from the file.
    pub name: &'a str,
    /// Element type.
    pub dtype: DType,
    /// Shape.
    pub shape: Shape,
    /// Offset of the data within the weights section.
    pub offset: u64,
    /// Length of the data in bytes.
    pub length: u64,
}

/// Sections of this size are worth a thread to hash them.
const OWN_THREAD: u64 = 4 << 20;

const ROW: usize = TENSOR_ENTRY_SIZE as usize;
/// One 96-byte tensor entry. Its length is in the type, so reads at
/// constant offsets compile to plain loads.
type Row = [u8; ROW];

/// A validated, read-only view of a mim file held in memory. Every accessor
/// returns slices of the input; nothing is copied, at parse time or later.
#[derive(Clone, Copy, Debug)]
pub struct File<'a> {
    data: &'a [u8],
    pre: Preamble,
    sections: &'a [u8],
    tensors: &'a [u8],
    pool: &'a [u8],
    tcount: usize,
}

/// The section table of a file, decoded on access.
#[derive(Clone, Copy, Debug)]
pub struct Sections<'a>(&'a [u8]);

impl<'a> Sections<'a> {
    /// Number of sections.
    pub fn len(&self) -> usize {
        self.0.len() / SECTION_ENTRY_SIZE as usize
    }

    /// Whether the table is empty.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Section `i` in table order.
    pub fn get(&self, i: usize) -> Option<Section> {
        let off = i.checked_mul(SECTION_ENTRY_SIZE as usize)?;
        self.0
            .get(off..off.checked_add(SECTION_ENTRY_SIZE as usize)?)
            .map(decode_section)
    }

    /// The sections in table order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = Section> + 'a {
        self.0
            .chunks_exact(SECTION_ENTRY_SIZE as usize)
            .map(decode_section)
    }
}

/// Working memory for [`File::parse_with`]. Reusing one across files makes
/// parsing allocate nothing once it has grown to the largest file seen.
#[derive(Debug, Default)]
pub struct Scratch {
    regions: Vec<(u64, u64, &'static str)>,
    spans: Vec<(u64, u64)>,
}

impl Scratch {
    /// Empty working memory.
    pub const fn new() -> Self {
        Scratch {
            regions: Vec::new(),
            spans: Vec::new(),
        }
    }
}

/// Decodes and checks the preamble at the start of `b`, for a file of
/// `size` bytes of which `b` may hold only the first 64. It makes the same
/// checks [`File::parse`] makes of the preamble, so a reader that does not
/// hold the whole file, such as one reading over the network, can find the
/// index before reading it.
pub fn parse_preamble(b: &[u8], size: u64) -> Result<Preamble> {
    if (b.len() as u64) < PREAMBLE_SIZE || size < PREAMBLE_SIZE {
        bail!(
            Truncated,
            "file is {size} bytes, preamble needs {PREAMBLE_SIZE}"
        );
    }
    let magic = crate::bytes::arr::<4>(b, 0);
    if magic != MAGIC && magic != LEGACY_MAGIC {
        bail!(BadMagic, "got {magic:?}");
    }
    let mut p = Preamble {
        major: u16_at(b, 4),
        minor: u16_at(b, 6),
        ..Preamble::default()
    };
    match u32_at(b, 8) {
        BYTE_ORDER_MARK => {}
        0x0D0C_0B0A => bail!(BigEndian, "big-endian files are not supported"),
        bom => bail!(BadByteOrderMark, "got {bom:#010x}"),
    }
    if p.major != FORMAT_MAJOR {
        bail!(
            UnsupportedVersion,
            "format {}.{}, reader supports {FORMAT_MAJOR}.x",
            p.major,
            p.minor
        );
    }
    p.data_alignment = u32_at(b, 12);
    p.index_offset = u64_at(b, 16);
    p.index_length = u64_at(b, 24);
    p.data_offset = u64_at(b, 32);
    p.data_length = u64_at(b, 40);
    p.file_length = u64_at(b, 48);
    if u64_at(b, 56) != 0 {
        bail!(ReservedNonZero, "preamble bytes 56..63");
    }
    let a = p.data_alignment;
    if !a.is_power_of_two() || !(MIN_DATA_ALIGNMENT..=MAX_DATA_ALIGNMENT).contains(&a) {
        bail!(BadAlignment, "data alignment {a}");
    }
    match p.file_length.cmp(&size) {
        Ordering::Greater => bail!(
            Truncated,
            "preamble says {} bytes, have {size}",
            p.file_length
        ),
        Ordering::Less => bail!(
            BadLength,
            "preamble says {} bytes, have {size}",
            p.file_length
        ),
        Ordering::Equal => {}
    }
    if p.index_length > MAX_INDEX_LENGTH {
        bail!(
            IndexTooLarge,
            "index is {} bytes, cap is {MAX_INDEX_LENGTH}",
            p.index_length
        );
    }
    if p.index_offset < PREAMBLE_SIZE || !p.index_offset.is_multiple_of(SECTION_ALIGNMENT) {
        bail!(Misaligned, "index offset {}", p.index_offset);
    }
    if !in_bounds(p.index_offset, p.index_length, p.file_length) {
        bail!(
            OutOfBounds,
            "index [{},+{}) outside file",
            p.index_offset,
            p.index_length
        );
    }
    if p.data_offset & (u64::from(a) - 1) != 0 {
        bail!(
            Misaligned,
            "data offset {} not a multiple of {a}",
            p.data_offset
        );
    }
    if !in_bounds(p.data_offset, p.data_length, p.file_length) {
        bail!(
            OutOfBounds,
            "weights [{},+{}) outside file",
            p.data_offset,
            p.data_length
        );
    }
    Ok(p)
}

/// The index header: counts and pool length, checked against the index's
/// own length.
struct IndexHeader {
    nsec: u64,
    ntens: u64,
    entries_end: u64,
}

fn index_header(idx: &[u8]) -> Result<IndexHeader> {
    if (idx.len() as u64) < INDEX_HEADER_SIZE {
        bail!(Truncated, "index header");
    }
    let nsec = u64::from(u32_at(idx, 0));
    let ntens = u64::from(u32_at(idx, 4));
    let pool = u64_at(idx, 8);
    // u32 counts and a pool capped at 256 MiB cannot overflow u64.
    let entries_end = INDEX_HEADER_SIZE + nsec * SECTION_ENTRY_SIZE + ntens * TENSOR_ENTRY_SIZE;
    if pool > MAX_INDEX_LENGTH || entries_end + pool != idx.len() as u64 {
        bail!(
            BadLength,
            "index length {} does not match {nsec} sections, {ntens} tensors, {pool} pool bytes",
            idx.len()
        );
    }
    Ok(IndexHeader {
        nsec,
        ntens,
        entries_end,
    })
}

fn decode_section(e: &[u8]) -> Section {
    Section {
        kind: SectionKind(u32_at(e, 0)),
        flags: u32_at(e, 4),
        offset: u64_at(e, 8),
        length: u64_at(e, 16),
        hash_alg: HashAlg(e.get(24).copied().unwrap_or(0)),
        hash: crate::bytes::arr::<32>(e, 32),
    }
}

/// Decodes the section table of an index (the bytes
/// `[index offset, +index length)` of a file), checking only that the
/// index's length agrees with its counts. It is for a reader that fetches
/// a file's sections before it holds the whole file.
pub fn parse_sections(idx: &[u8]) -> Result<Vec<Section>> {
    let h = index_header(idx)?;
    let mut out = Vec::with_capacity(to_usize(h.nsec)?);
    for i in 0..h.nsec {
        let e = sub(
            idx,
            INDEX_HEADER_SIZE + i * SECTION_ENTRY_SIZE,
            SECTION_ENTRY_SIZE,
        )
        .unwrap_or(&[]);
        out.push(decode_section(e));
    }
    Ok(out)
}

impl<'a> File<'a> {
    /// Validates `data` as a mim file and returns a view over it.
    pub fn parse(data: &'a [u8]) -> Result<File<'a>> {
        File::parse_with(data, &mut Scratch::new())
    }

    /// As [`File::parse`], with working memory the caller keeps, so that
    /// parsing file after file allocates nothing.
    pub fn parse_with(data: &'a [u8], scratch: &mut Scratch) -> Result<File<'a>> {
        let pre = parse_preamble(data, data.len() as u64)?;
        let idx = sub(data, pre.index_offset, pre.index_length).unwrap_or(&[]);
        let h = index_header(idx)?;
        let sec_end = INDEX_HEADER_SIZE + h.nsec * SECTION_ENTRY_SIZE;
        let f = File {
            data,
            pre,
            sections: sub(idx, INDEX_HEADER_SIZE, sec_end - INDEX_HEADER_SIZE).unwrap_or(&[]),
            tensors: sub(idx, sec_end, h.entries_end - sec_end).unwrap_or(&[]),
            pool: idx.get(to_usize(h.entries_end)?..).unwrap_or(&[]),
            tcount: to_usize(h.ntens)?,
        };
        f.check_sections(&mut scratch.regions)?;
        f.check_tensors(&mut scratch.spans)?;
        Ok(f)
    }

    fn check_sections(&self, regions: &mut Vec<(u64, u64, &'static str)>) -> Result<()> {
        let p = self.pre;
        // The preamble, the index and every section, to check none overlap.
        regions.clear();
        regions.reserve(self.sections().len() + 2);
        regions.push((0, PREAMBLE_SIZE, "preamble"));
        regions.push((p.index_offset, p.index_length, "index"));
        let mut seen = 0u32;
        for (i, e) in self
            .sections
            .chunks_exact(SECTION_ENTRY_SIZE as usize)
            .enumerate()
        {
            let s = decode_section(e);
            if e.get(25..32).is_some_and(|r| r.iter().any(|&c| c != 0)) {
                bail!(ReservedNonZero, "section {i} reserved bytes");
            }
            if s.flags & !FLAG_REQUIRED != 0 {
                bail!(ReservedNonZero, "section {i} flags {:#x}", s.flags);
            }
            match s.hash_alg {
                HashAlg::NONE => {
                    if s.hash != [0; 32] {
                        bail!(ReservedNonZero, "section {i} has a hash but no algorithm");
                    }
                }
                HashAlg::SHA256 => {}
                HashAlg(a) => bail!(BadHashAlg, "section {i} algorithm {a}"),
            }
            if !s.kind.is_known() {
                if s.required() {
                    bail!(UnknownRequired, "section kind {}", s.kind.0);
                }
            } else {
                let bit = 1u32 << s.kind.0;
                if seen & bit != 0 {
                    bail!(Duplicate, "two {} sections", s.kind);
                }
                seen |= bit;
            }
            if !in_bounds(s.offset, s.length, p.file_length) {
                bail!(OutOfBounds, "section {i} [{},+{})", s.offset, s.length);
            }
            if s.kind == SectionKind::WEIGHTS {
                if s.offset != p.data_offset || s.length != p.data_length {
                    bail!(BadLength, "weights section disagrees with preamble");
                }
            } else if !s.offset.is_multiple_of(SECTION_ALIGNMENT) {
                bail!(Misaligned, "section {i} offset {}", s.offset);
            }
            regions.push((s.offset, s.length, s.kind.name()));
        }
        if seen & (1 << SectionKind::WEIGHTS.0) == 0 {
            bail!(MissingSection, "no weights section");
        }
        regions.sort_unstable_by_key(|r| (r.0, r.1));
        for w in regions.windows(2) {
            if let [a, b] = w {
                // Both regions are in bounds of the file, so this cannot overflow.
                if b.0 < a.0 + a.1 {
                    bail!(Overlap, "{} overlaps {}", b.2, a.2);
                }
            }
        }
        Ok(())
    }

    fn row(&self, i: usize) -> Option<&'a Row> {
        let off = i.checked_mul(ROW)?;
        self.tensors.get(off..)?.first_chunk::<ROW>()
    }

    fn row_name(&self, r: &Row) -> Result<&'a [u8]> {
        let off = u32_at(r, 0) as usize;
        let n = u32_at(r, 4) as usize;
        match off.checked_add(n).and_then(|end| self.pool.get(off..end)) {
            Some(s) => Ok(s),
            None => bail!(OutOfBounds, "tensor name outside string pool"),
        }
    }

    fn check_tensors(&self, spans: &mut Vec<(u64, u64)>) -> Result<()> {
        let mut prev: &[u8] = &[];
        spans.clear();
        spans.reserve(self.tcount);
        for (i, r) in self.tensors.chunks_exact(ROW).enumerate() {
            let Some(r) = r.first_chunk::<ROW>() else {
                continue;
            };
            let name = self.row_name(r)?;
            if name.is_empty() || name.len() > MAX_NAME_LENGTH || std::str::from_utf8(name).is_err()
            {
                bail!(BadName, "tensor {i} name");
            }
            if i > 0 {
                match prev.cmp(name) {
                    Ordering::Less => {}
                    Ordering::Equal => {
                        bail!(Duplicate, "tensor {:?}", String::from_utf8_lossy(name))
                    }
                    Ordering::Greater => bail!(
                        Unsorted,
                        "tensor {:?} after {:?}",
                        String::from_utf8_lossy(name),
                        String::from_utf8_lossy(prev)
                    ),
                }
            }
            prev = name;
            let (_, _, off, size) = check_row(r, name)?;
            if off & (tensor_alignment(size) - 1) != 0 {
                bail!(
                    Misaligned,
                    "tensor {:?} offset {off}",
                    String::from_utf8_lossy(name)
                );
            }
            if !in_bounds(off, size, self.pre.data_length) {
                bail!(
                    OutOfBounds,
                    "tensor {:?} data",
                    String::from_utf8_lossy(name)
                );
            }
            spans.push((off, size));
        }
        // Canonical packing: in data order, each tensor starts at the first
        // aligned position after the previous one, and the weights section
        // ends at the last tensor. This rules out overlaps, holes and
        // polyglot files in one pass.
        if !spans.windows(2).all(|w| matches!(w, [a, b] if a <= b)) {
            spans.sort_unstable();
        }
        let mut end = 0u64;
        for &(off, n) in spans.iter() {
            let want = align_up(end, tensor_alignment(n)).unwrap_or(u64::MAX);
            if off != want {
                if off < end {
                    bail!(
                        Overlap,
                        "tensor at {off} overlaps previous tensor ending at {end}"
                    );
                }
                bail!(NonCanonical, "tensor at {off}, expected {want}");
            }
            end = off + n; // in bounds of the weights section
        }
        if end != self.pre.data_length {
            bail!(
                NonCanonical,
                "weights section is {} bytes, tensors end at {end}",
                self.pre.data_length
            );
        }
        Ok(())
    }

    /// The decoded preamble.
    pub fn preamble(&self) -> &Preamble {
        &self.pre
    }

    /// The section table, in table order.
    pub fn sections(&self) -> Sections<'a> {
        Sections(self.sections)
    }

    /// The section of the given kind, if present.
    pub fn section(&self, kind: SectionKind) -> Option<Section> {
        self.sections().iter().find(|s| s.kind == kind)
    }

    /// The bytes of a section of this file.
    pub fn section_bytes(&self, s: &Section) -> &'a [u8] {
        sub(self.data, s.offset, s.length).unwrap_or(&[])
    }

    /// The number of tensors.
    pub fn num_tensors(&self) -> usize {
        self.tcount
    }

    /// The `i`-th tensor in name order, or `None` past the end.
    #[inline]
    pub fn tensor_at(&self, i: usize) -> Option<TensorInfo<'a>> {
        let r = self.row(i)?;
        // The row passed every check at parse time; decode it as it is.
        let name = std::str::from_utf8(self.row_name(r).ok()?).ok()?;
        let rank = r[12].min(MAX_RANK as u8);
        let mut dims = [0u64; MAX_RANK];
        for (d, slot) in dims.iter_mut().enumerate() {
            *slot = u64_at(r, 16 + 8 * d);
        }
        Some(TensorInfo {
            name,
            dtype: DType(u32_at(r, 8)),
            shape: Shape { dims, rank },
            offset: u64_at(r, 80),
            length: u64_at(r, 88),
        })
    }

    /// Iterates over the tensors in name order.
    pub fn tensors(&self) -> impl Iterator<Item = TensorInfo<'a>> + '_ {
        (0..self.tcount).filter_map(|i| self.tensor_at(i))
    }

    /// The position in name order of the tensor called `name`, found by a
    /// binary search that allocates nothing.
    pub fn tensor_index(&self, name: &str) -> Option<usize> {
        self.tensor_index_by(|row| row.cmp(name.as_bytes()))
    }

    /// As [`tensor_index`](Self::tensor_index), with `cmp` comparing a name
    /// of the table with the one looked for.
    fn tensor_index_by(&self, cmp: impl Fn(&[u8]) -> Ordering) -> Option<usize> {
        let (mut lo, mut hi) = (0usize, self.tcount);
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let rn = self.row_name(self.row(mid)?).ok()?;
            match cmp(rn) {
                Ordering::Less => lo = mid + 1,
                Ordering::Greater => hi = mid,
                Ordering::Equal => return Some(mid),
            }
        }
        None
    }

    /// As [`tensor_index`](Self::tensor_index) for the name `stem` followed
    /// by `last`, trying row `hint` first: related tensors, such as a weight
    /// and its optimizer state, are usually next to each other.
    pub(crate) fn tensor_index_near(&self, stem: &[u8], last: &[u8], hint: usize) -> Option<usize> {
        let near = self.row(hint).and_then(|r| self.row_name(r).ok());
        if near.and_then(|n| n.strip_suffix(last)) == Some(stem) {
            return Some(hint);
        }
        self.tensor_index_by(|row| match row.get(..stem.len()) {
            Some(head) => head
                .cmp(stem)
                .then_with(|| row.get(stem.len()..).unwrap_or(&[]).cmp(last)),
            None => row.cmp(stem), // shorter than the stem, so never equal
        })
    }

    /// Looks a tensor up by name.
    pub fn tensor(&self, name: &str) -> Option<TensorInfo<'a>> {
        self.tensor_at(self.tensor_index(name)?)
    }

    /// The raw bytes of a tensor of this file.
    pub fn tensor_data(&self, t: &TensorInfo<'_>) -> &'a [u8] {
        self.pre
            .data_offset
            .checked_add(t.offset)
            .and_then(|base| sub(self.data, base, t.length))
            .unwrap_or(&[])
    }

    /// The whole weights section as one aligned byte range.
    pub fn weights(&self) -> &'a [u8] {
        sub(self.data, self.pre.data_offset, self.pre.data_length).unwrap_or(&[])
    }

    /// The underlying file bytes.
    pub fn bytes(&self) -> &'a [u8] {
        self.data
    }

    /// Checks every section that carries a hash. This reads every byte of
    /// those sections, so [`File::parse`] does not do it. Sections of 4 MiB
    /// or more are hashed side by side on their own threads; smaller ones
    /// are not worth a thread and are hashed on the caller's.
    pub fn verify_hashes(&self) -> Result<()> {
        let bad = |s: &Section| {
            s.hash_alg == HashAlg::SHA256 && Sha256::digest(self.section_bytes(s)) != s.hash
        };
        let large = || {
            self.sections()
                .iter()
                .filter(|s| s.hash_alg == HashAlg::SHA256 && s.length >= OWN_THREAD)
        };
        let mut failed: Option<Section> = None;
        if large().count() > 1 {
            failed = std::thread::scope(|scope| {
                // Collected first, so every thread is running before any is joined.
                let handles: Vec<_> = large().map(|s| (s, scope.spawn(move || bad(&s)))).collect();
                handles
                    .into_iter()
                    .filter_map(|(s, h)| h.join().unwrap_or(true).then_some(s))
                    .next()
            });
        }
        let inline = large().count() <= 1;
        for s in self.sections().iter() {
            if failed.is_some() {
                break;
            }
            if (inline || s.length < OWN_THREAD) && bad(&s) {
                failed = Some(s);
            }
        }
        match failed {
            Some(s) => bail!(HashMismatch, "{} section", s.kind),
            None => Ok(()),
        }
    }
}

impl File<'_> {
    /// The SHA-256 of every section, in table order, whatever hash the file
    /// stores. The weights are hashed beside the others on a thread.
    pub(crate) fn section_hashes(&self) -> Vec<[u8; 32]> {
        let hash = |s: &Section| Sha256::digest(self.section_bytes(s));
        std::thread::scope(|scope| {
            let weights = self.section(SectionKind::WEIGHTS);
            let large = weights.filter(|w| w.length >= OWN_THREAD);
            let hashing = large.and_then(|w| {
                let t = std::thread::Builder::new();
                t.spawn_scoped(scope, move || hash(&w)).ok()
            });
            let mut hashes: Vec<_> = self
                .sections()
                .iter()
                .map(
                    |s| match hashing.is_some() && s.kind == SectionKind::WEIGHTS {
                        true => [0; 32],
                        false => hash(&s),
                    },
                )
                .collect();
            if let Some(done) = hashing.and_then(|t| t.join().ok()) {
                let at = self.sections().iter();
                let at = at.zip(&mut hashes);
                at.filter(|(s, _)| s.kind == SectionKind::WEIGHTS)
                    .for_each(|(_, h)| *h = done);
            }
            hashes
        })
    }
}

/// Decodes and checks a tensor row's dtype, shape, data offset and length.
#[inline]
fn check_row(r: &Row, name: &[u8]) -> Result<(DType, Shape, u64, u64)> {
    let label = || String::from_utf8_lossy(name).into_owned();
    let dtype = DType(u32_at(r, 8));
    let off = u64_at(r, 80);
    let n = u64_at(r, 88);
    let rank = usize::from(r[12]);
    if r[13] != 0 || r[14] != 0 || r[15] != 0 {
        bail!(ReservedNonZero, "tensor {:?} reserved bytes", label());
    }
    if rank > MAX_RANK {
        bail!(BadShape, "tensor {:?} rank {rank}", label());
    }
    let mut dims = [0u64; MAX_RANK];
    for (d, slot) in dims.iter_mut().enumerate() {
        let v = u64_at(r, 16 + 8 * d);
        if d < rank {
            *slot = v;
        } else if v != 0 {
            bail!(ReservedNonZero, "tensor {:?} unused dims", label());
        }
    }
    let shape = Shape {
        dims,
        rank: rank as u8,
    };
    let size = byte_size(dtype, shape.dims())
        .map_err(|e| Error::new(e.code(), format!("tensor {}: {}", label(), e.detail())))?;
    if size != n {
        return Err(Error::new(
            Code::SizeMismatch,
            format!(
                "tensor {:?}: shape and dtype need {size} bytes, entry says {n}",
                label()
            ),
        ));
    }
    Ok((dtype, shape, off, n))
}

/// Reads all of a file but its weights, which are left as zeros. Parsed, the
/// result has everything else of the file, so what a model is can be found
/// out without waiting for its tensors, or having the memory for them: an
/// operating system that gives out zeroed memory as it is written to, as
/// most do, gives none for the weights.
///
/// The hash of the weights section does not match, of course.
pub fn read_outline(path: impl AsRef<std::path::Path>) -> Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path)?;
    let size = f.metadata()?.len();
    let mut head = Vec::new();
    f.by_ref().take(PREAMBLE_SIZE).read_to_end(&mut head)?;
    let pre = parse_preamble(&head, size)?;
    let len = crate::bytes::to_usize(size)?;
    // Ask first: making a zeroed vector aborts when there is no memory.
    if Vec::<u8>::new().try_reserve_exact(len).is_err() {
        bail!(OverBudget, "cannot allocate {size} bytes");
    }
    let mut all = vec![0; len];
    let weights = pre.data_offset..pre.data_offset.saturating_add(pre.data_length).min(size);
    for (from, to) in [(0, weights.start), (weights.end, size)] {
        let (from, to) = (from as usize, to as usize);
        if let Some(part) = all.get_mut(from..to) {
            f.seek(SeekFrom::Start(from as u64))?;
            f.read_exact(part)?;
        }
    }
    Ok(all)
}

/// Files shorter than two of these are read by one thread, and longer ones
/// in parts of this size.
const READ_PART: usize = 16 << 20;
/// More threads than this do not read faster: memory is what limits them.
const READ_THREADS: usize = 8;

/// Reads a whole file into memory, a large one on several threads. Parse the
/// result with [`File::parse`].
///
/// A file that is cut short while it is read is an error.
pub fn read(path: impl AsRef<std::path::Path>) -> Result<Vec<u8>> {
    let mut f = std::fs::File::open(path)?;
    let meta = f.metadata()?;
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(READ_THREADS));
    let size = crate::bytes::to_usize(meta.len())?;
    let mut all = Vec::new();
    if !meta.is_file() || size < 2 * READ_PART || threads < 2 || !cfg!(any(unix, windows)) {
        std::io::Read::read_to_end(&mut f, &mut all)?;
        return Ok(all);
    }
    // Ask first: making a zeroed vector aborts when there is no memory.
    if all.try_reserve_exact(size).is_err() {
        bail!(OverBudget, "cannot allocate {size} bytes");
    }
    drop(all);
    let mut all = vec![0; size];
    let parts = Mutex::new((0u64..).step_by(READ_PART).zip(all.chunks_mut(READ_PART)));
    let failed = Mutex::new(None);
    let work = || loop {
        let next = parts.lock().unwrap_or_else(PoisonError::into_inner).next();
        let Some((at, part)) = next else {
            return;
        };
        if let Err(e) = read_exact_at(&f, part, at) {
            *failed.lock().unwrap_or_else(PoisonError::into_inner) = Some(e);
            return;
        }
    };
    std::thread::scope(|scope| {
        for _ in 1..threads {
            // With fewer threads it takes longer.
            if std::thread::Builder::new()
                .spawn_scoped(scope, work)
                .is_err()
            {
                break;
            }
        }
        work();
    });
    match failed.into_inner().unwrap_or_else(PoisonError::into_inner) {
        Some(e) => Err(e.into()),
        None => Ok(all),
    }
}

/// Fills `to` with the bytes from offset `at`, whatever other threads read
/// from the same file.
fn read_exact_at(f: &std::fs::File, mut to: &mut [u8], mut at: u64) -> std::io::Result<()> {
    while !to.is_empty() {
        #[cfg(unix)]
        let read = std::os::unix::fs::FileExt::read_at(f, to, at);
        #[cfg(windows)]
        let read = std::os::windows::fs::FileExt::seek_read(f, to, at);
        #[cfg(not(any(unix, windows)))]
        let read: std::io::Result<usize> = {
            let _ = f;
            Err(std::io::ErrorKind::Unsupported.into())
        };
        match read {
            Ok(0) => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            Ok(n) => {
                to = to.get_mut(n..).unwrap_or_default();
                at += n as u64;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(e) => return Err(e),
        }
    }
    Ok(())
}
