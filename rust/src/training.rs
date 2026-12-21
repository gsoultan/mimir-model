//! The training section (spec/training.md): what a framework needs, besides
//! the weights, to resume training where it stopped.
//!
//! The optimizer state is held in tensors of the file's tensor table; the
//! section names them and ties each to the parameter it belongs to.
//! [`Training`] validates a section once and then reads it in place;
//! [`TrainingBuf`] is the owned form, used to build and encode one.

use std::collections::hash_map::RandomState;
use std::collections::HashMap;
use std::hash::BuildHasher;

use crate::bytes::{put, put_u16, put_u32, put_u64, sub, u16_at, u32_at, u64_at};
use crate::error::{bail, Result};
use crate::format::MAX_NAME_LENGTH;

const MAGIC: &[u8] = b"MIMT";
const MAJOR: u16 = 0;
const MINOR: u16 = 1;
const TABLES: usize = 7;
const HEADER: usize = 16 + 16 * TABLES;
/// Most rows in any table of a training section.
const MAX_ROWS: u64 = 1 << 28;

// Table order in the directory, and row sizes.
const T_POOL: usize = 0;
const T_STRINGS: usize = 1;
const T_COUNTERS: usize = 2;
const T_HYPER: usize = 3;
const T_PARAMS: usize = 4;
const T_STATES: usize = 5;
const T_EXTRAS: usize = 6;
const ROW_SIZE: [usize; TABLES] = [1, 8, 16, 16, 16, 8, 8];

/// A named progress counter, such as `step`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Counter<'a> {
    /// Its name.
    pub name: &'a str,
    /// Its value.
    pub value: u64,
}

/// A hyperparameter of one parameter group.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hyper<'a> {
    /// Its name, such as `lr`.
    pub name: &'a str,
    /// The parameter group it applies to.
    pub group: u32,
    /// Its value.
    pub value: f64,
}

/// One slot of a parameter's optimizer state, such as Adam's `m`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State<'a> {
    /// The slot's name.
    pub slot: &'a str,
    /// The tensor that holds it.
    pub tensor: &'a str,
}

/// A state tensor not tied to one parameter, such as `rng`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Extra<'a> {
    /// Its name.
    pub name: &'a str,
    /// The tensor that holds it.
    pub tensor: &'a str,
}

/// A trainable tensor, its parameter group and its optimizer state.
#[derive(Clone, Copy, Debug)]
pub struct Param<'a> {
    t: Training<'a>,
    /// The trainable tensor.
    pub tensor: &'a str,
    /// Its parameter group.
    pub group: u32,
    states: &'a [u8],
}

impl<'a> Param<'a> {
    /// The slots of its optimizer state.
    pub fn states(&self) -> impl ExactSizeIterator<Item = State<'a>> + 'a {
        let t = self.t;
        self.states.chunks_exact(8).map(move |e| State {
            slot: t.str(u32_at(e, 0)),
            tensor: t.str(u32_at(e, 4)),
        })
    }

    /// The tensor that holds the named slot.
    pub fn state(&self, slot: &str) -> Option<&'a str> {
        self.states().find(|s| s.slot == slot).map(|s| s.tensor)
    }
}

/// Working memory for [`Training::parse_with`]. Reusing one across files
/// makes validation allocate nothing once it has grown to the largest
/// section seen.
#[derive(Debug, Default)]
pub struct TrainingScratch {
    /// Keyed at random, so a file cannot choose names that collide.
    hasher: RandomState,
    /// Open-addressed table of string indices plus 1; 0 is free.
    table: Vec<u32>,
    /// Per string: the first string with the same bytes.
    canon: Vec<u32>,
    /// Per canonical string: the last set of names it was seen in.
    mark: Vec<u32>,
    /// Per canonical string: already names a tensor.
    named: Vec<bool>,
    /// The (name, group) pairs of the hyperparameters.
    pairs: Vec<u64>,
}

impl TrainingScratch {
    /// Empty working memory.
    pub fn new() -> Self {
        TrainingScratch::default()
    }

    /// Adds string `id` to the set numbered `set`; false if it was there.
    fn insert(&mut self, set: u32, id: u32) -> bool {
        let canon = self.canon.get(id as usize).copied().unwrap_or(0);
        match self.mark.get_mut(canon as usize) {
            Some(m) if *m != set => {
                *m = set;
                true
            }
            _ => false,
        }
    }

    /// Records that string `id` names a tensor; false if one already did.
    fn name_tensor(&mut self, id: u32) -> bool {
        let canon = self.canon.get(id as usize).copied().unwrap_or(0);
        match self.named.get_mut(canon as usize) {
            Some(n) if !*n => {
                *n = true;
                true
            }
            _ => false,
        }
    }
}

/// A validated training section, read in place.
#[derive(Clone, Copy, Debug)]
pub struct Training<'a> {
    t: [&'a [u8]; TABLES],
    optimizer: u32,
}

impl<'a> Training<'a> {
    /// Parses and validates a training section on its own. The tensors it
    /// names are checked against a file's tensor table by
    /// [`File::training`](crate::File::training).
    pub fn parse(b: &'a [u8]) -> Result<Training<'a>> {
        Training::parse_with(b, &mut TrainingScratch::new())
    }

    /// As [`Training::parse`], with working memory the caller keeps.
    pub fn parse_with(b: &'a [u8], s: &mut TrainingScratch) -> Result<Training<'a>> {
        if b.len() < HEADER || !b.starts_with(MAGIC) {
            bail!(BadTraining, "missing header");
        }
        if u16_at(b, 4) != MAJOR {
            bail!(BadTraining, "format major {}, want {MAJOR}", u16_at(b, 4));
        }
        if u32_at(b, 12) != 0 {
            bail!(BadTraining, "reserved header bytes are not zero");
        }
        let mut t: [&[u8]; TABLES] = [&[]; TABLES];
        for (i, (slot, &size)) in t.iter_mut().zip(&ROW_SIZE).enumerate() {
            let (off, n) = (u64_at(b, 16 + 16 * i), u64_at(b, 24 + 16 * i));
            // n is at most 2^28 here, so the product cannot overflow.
            let table = if n > MAX_ROWS || off % 8 != 0 {
                None
            } else {
                sub(b, off, n * size as u64)
            };
            match table {
                Some(x) => *slot = x,
                None => bail!(
                    BadTraining,
                    "table {i} (offset {off}, {n} rows) outside the section or misaligned"
                ),
            }
        }
        let g = Training {
            t,
            optimizer: u32_at(b, 8),
        };
        g.check_strings(s)?;
        g.check_rows(s)?;
        Ok(g)
    }

    /// Checks every string and finds the ones that repeat.
    fn check_strings(&self, s: &mut TrainingScratch) -> Result<()> {
        let n = self.count(T_STRINGS);
        // Strings may overlap in the pool, but not so much that a small
        // section asks for a quadratic amount of checking.
        let mut budget = (self.count(T_POOL) as u64).saturating_mul(8) + (1 << 20);
        s.canon.clear();
        s.table.clear();
        s.table.resize((n * 2).next_power_of_two(), 0);
        let mask = s.table.len() - 1;
        for i in 0..n as u32 {
            let text = self
                .str_bytes(i)
                .filter(|x| x.len() <= MAX_NAME_LENGTH)
                .and_then(|x| std::str::from_utf8(x).ok());
            let Some(text) = text else {
                bail!(
                    BadTraining,
                    "string {i} is outside the pool, too long or not UTF-8"
                );
            };
            match budget.checked_sub(text.len() as u64) {
                Some(left) => budget = left,
                None => bail!(BadTraining, "the strings share the pool too many times"),
            }
            // The table is at most half full, so a probe ends.
            let mut at = s.hasher.hash_one(text) as usize & mask;
            let canon = loop {
                match s.table.get_mut(at) {
                    Some(free @ 0) => {
                        *free = i + 1;
                        break i;
                    }
                    Some(&mut j) if self.str_bytes(j - 1) == Some(text.as_bytes()) => break j - 1,
                    Some(_) => at = (at + 1) & mask,
                    None => break i,
                }
            };
            s.canon.push(canon);
        }
        if n == 0 || self.str_bytes(0) != Some(&[]) {
            bail!(BadTraining, "string 0 is not the empty string");
        }
        s.mark.clear();
        s.mark.resize(n, 0);
        s.named.clear();
        s.named.resize(n, false);
        Ok(())
    }

    /// Checks that string `i` exists and is not empty.
    fn name(&self, i: u32, what: &str) -> Result<()> {
        match self.str_bytes(i) {
            Some([]) => bail!(BadTraining, "{what}: empty name"),
            Some(_) => Ok(()),
            None => bail!(
                BadTraining,
                "{what}: string {i} of {}",
                self.count(T_STRINGS)
            ),
        }
    }

    /// Checks a string that names a tensor: each tensor is named once, as a
    /// parameter, a state or an extra.
    fn tensor_name(&self, s: &mut TrainingScratch, i: u32, what: &str) -> Result<()> {
        self.name(i, what)?;
        if !s.name_tensor(i) {
            bail!(
                BadTraining,
                "{what}: tensor {:?} is named twice",
                self.str(i)
            );
        }
        Ok(())
    }

    fn check_rows(&self, s: &mut TrainingScratch) -> Result<()> {
        // Numbers for the sets of names that must be distinct. Parameters
        // number their slots from SLOTS on; there are at most 2^28.
        const COUNTERS: u32 = 1;
        const EXTRAS: u32 = 2;
        const SLOTS: u32 = 3;

        if self.str_bytes(self.optimizer).is_none() {
            bail!(
                BadTraining,
                "optimizer: string {} does not exist",
                self.optimizer
            );
        }
        for r in self.table(T_COUNTERS).chunks_exact(16) {
            let id = u32_at(r, 0);
            self.name(id, "counter")?;
            if u32_at(r, 4) != 0 {
                bail!(
                    BadTraining,
                    "counter {:?}: reserved bytes are not zero",
                    self.str(id)
                );
            }
            if !s.insert(COUNTERS, id) {
                bail!(BadTraining, "counter {:?} appears twice", self.str(id));
            }
        }

        s.pairs.clear();
        for r in self.table(T_HYPER).chunks_exact(16) {
            let id = u32_at(r, 0);
            self.name(id, "hyperparameter")?;
            let canon = s.canon.get(id as usize).copied().unwrap_or(0);
            s.pairs
                .push(u64::from(canon) << 32 | u64::from(u32_at(r, 4)));
        }
        s.pairs.sort_unstable();
        for w in s.pairs.windows(2) {
            if let [a, b] = w {
                if a == b {
                    bail!(
                        BadTraining,
                        "hyperparameter {:?} of group {} appears twice",
                        self.str((a >> 32) as u32),
                        *a as u32
                    );
                }
            }
        }

        let nstates = self.count(T_STATES) as u64;
        let mut next = 0u64;
        for (i, r) in self.table(T_PARAMS).chunks_exact(16).enumerate() {
            let id = u32_at(r, 0);
            self.tensor_name(s, id, "parameter")?;
            let (first, n) = (u64::from(u32_at(r, 8)), u64::from(u32_at(r, 12)));
            if first != next || n > nstates - next {
                bail!(
                    BadTraining,
                    "parameter {:?}: states {first} to {} do not follow the previous parameter's",
                    self.str(id),
                    first + n
                );
            }
            next += n;
            for e in self.states(first, n).chunks_exact(8) {
                let slot = u32_at(e, 0);
                self.name(slot, "state slot")?;
                if !s.insert(SLOTS + i as u32, slot) {
                    bail!(
                        BadTraining,
                        "parameter {:?}: slot {:?} appears twice",
                        self.str(id),
                        self.str(slot)
                    );
                }
                self.tensor_name(s, u32_at(e, 4), "state")?;
            }
        }
        if next != nstates {
            bail!(
                BadTraining,
                "{} states belong to no parameter",
                nstates - next
            );
        }

        for r in self.table(T_EXTRAS).chunks_exact(8) {
            let id = u32_at(r, 0);
            self.name(id, "extra")?;
            if !s.insert(EXTRAS, id) {
                bail!(BadTraining, "extra {:?} appears twice", self.str(id));
            }
            self.tensor_name(s, u32_at(r, 4), "extra")?;
        }
        Ok(())
    }

    fn table(&self, i: usize) -> &'a [u8] {
        self.t.get(i).copied().unwrap_or(&[])
    }

    fn count(&self, i: usize) -> usize {
        self.table(i).len() / ROW_SIZE.get(i).copied().unwrap_or(1)
    }

    fn states(&self, first: u64, n: u64) -> &'a [u8] {
        sub(self.table(T_STATES), first * 8, n * 8).unwrap_or(&[])
    }

    fn str_bytes(&self, i: u32) -> Option<&'a [u8]> {
        let e = sub(self.table(T_STRINGS), u64::from(i) * 8, 8)?;
        sub(
            self.table(T_POOL),
            u64::from(u32_at(e, 0)),
            u64::from(u32_at(e, 4)),
        )
    }

    /// String `i`; empty when out of range (validation has ruled that out).
    fn str(&self, i: u32) -> &'a str {
        self.str_bytes(i)
            .and_then(|s| std::str::from_utf8(s).ok())
            .unwrap_or("")
    }

    /// The optimizer's name, such as `adamw`; empty when unspecified.
    pub fn optimizer(&self) -> &'a str {
        self.str(self.optimizer)
    }

    /// The progress counters.
    pub fn counters(&self) -> impl ExactSizeIterator<Item = Counter<'a>> + 'a {
        let t = *self;
        t.table(T_COUNTERS).chunks_exact(16).map(move |r| Counter {
            name: t.str(u32_at(r, 0)),
            value: u64_at(r, 8),
        })
    }

    /// The named counter's value.
    pub fn counter(&self, name: &str) -> Option<u64> {
        self.counters().find(|c| c.name == name).map(|c| c.value)
    }

    /// The hyperparameters of every group.
    pub fn hypers(&self) -> impl ExactSizeIterator<Item = Hyper<'a>> + 'a {
        let t = *self;
        t.table(T_HYPER).chunks_exact(16).map(move |r| Hyper {
            name: t.str(u32_at(r, 0)),
            group: u32_at(r, 4),
            value: f64::from_bits(u64_at(r, 8)),
        })
    }

    /// The named hyperparameter of a group; `None` means the optimizer's
    /// default.
    pub fn hyper(&self, name: &str, group: u32) -> Option<f64> {
        self.hypers()
            .find(|h| h.group == group && h.name == name)
            .map(|h| h.value)
    }

    /// The trainable tensors with their optimizer state.
    pub fn params(&self) -> impl ExactSizeIterator<Item = Param<'a>> + 'a {
        let t = *self;
        t.table(T_PARAMS).chunks_exact(16).map(move |r| Param {
            t,
            tensor: t.str(u32_at(r, 0)),
            group: u32_at(r, 4),
            states: t.states(u64::from(u32_at(r, 8)), u64::from(u32_at(r, 12))),
        })
    }

    /// The state tensors not tied to one parameter.
    pub fn extras(&self) -> impl ExactSizeIterator<Item = Extra<'a>> + 'a {
        let t = *self;
        t.table(T_EXTRAS).chunks_exact(8).map(move |r| Extra {
            name: t.str(u32_at(r, 0)),
            tensor: t.str(u32_at(r, 4)),
        })
    }

    /// The tensor that holds the named extra.
    pub fn extra(&self, name: &str) -> Option<&'a str> {
        self.extras().find(|x| x.name == name).map(|x| x.tensor)
    }

    /// An owned copy.
    pub fn to_buf(&self) -> TrainingBuf {
        TrainingBuf {
            optimizer: self.optimizer().to_owned(),
            counters: self
                .counters()
                .map(|c| (c.name.to_owned(), c.value))
                .collect(),
            hypers: self
                .hypers()
                .map(|h| HyperBuf {
                    name: h.name.to_owned(),
                    group: h.group,
                    value: h.value,
                })
                .collect(),
            params: self
                .params()
                .map(|p| ParamBuf {
                    tensor: p.tensor.to_owned(),
                    group: p.group,
                    states: p
                        .states()
                        .map(|s| (s.slot.to_owned(), s.tensor.to_owned()))
                        .collect(),
                })
                .collect(),
            extras: self
                .extras()
                .map(|x| (x.name.to_owned(), x.tensor.to_owned()))
                .collect(),
        }
    }
}

impl<'a> crate::File<'a> {
    /// The file's training section, validated, with every tensor it names
    /// checked to be in the tensor table; `None` when the file has none.
    pub fn training(&self) -> Result<Option<Training<'a>>> {
        self.training_with(&mut TrainingScratch::new())
    }

    /// As [`training`](Self::training), with working memory the caller
    /// keeps.
    pub fn training_with(&self, scratch: &mut TrainingScratch) -> Result<Option<Training<'a>>> {
        let Some(s) = self.section(crate::SectionKind::TRAINING) else {
            return Ok(None);
        };
        let t = Training::parse_with(self.section_bytes(&s), scratch)?;
        let mut hint = 0;
        let mut check = |name: &str| {
            match self.tensor_index_near(name.as_bytes(), &[], hint) {
                Some(i) => hint = i + 1,
                None => bail!(BadTraining, "tensor {name:?} is not in the tensor table"),
            }
            Ok(())
        };
        for p in t.params() {
            check(p.tensor)?;
            for s in p.states() {
                check(s.tensor)?;
            }
        }
        for x in t.extras() {
            check(x.tensor)?;
        }
        Ok(Some(t))
    }
}

/// An owned hyperparameter.
#[derive(Clone, Debug, PartialEq)]
pub struct HyperBuf {
    /// Its name.
    pub name: String,
    /// The parameter group it applies to.
    pub group: u32,
    /// Its value.
    pub value: f64,
}

/// An owned trainable tensor with its optimizer state.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ParamBuf {
    /// The trainable tensor.
    pub tensor: String,
    /// Its parameter group.
    pub group: u32,
    /// (slot, tensor) pairs.
    pub states: Vec<(String, String)>,
}

/// An owned training section, for building and encoding one.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrainingBuf {
    /// The optimizer's name; empty when unspecified.
    pub optimizer: String,
    /// (name, value) pairs.
    pub counters: Vec<(String, u64)>,
    /// The hyperparameters of every group.
    pub hypers: Vec<HyperBuf>,
    /// The trainable tensors.
    pub params: Vec<ParamBuf>,
    /// (name, tensor) pairs.
    pub extras: Vec<(String, String)>,
}

/// The tables of a section being encoded.
#[derive(Default)]
struct Encoder<'t> {
    tabs: [Vec<u8>; TABLES],
    index: HashMap<&'t str, u32>,
}

impl<'t> Encoder<'t> {
    fn push(&mut self, table: usize, bytes: &[u8]) {
        if let Some(t) = self.tabs.get_mut(table) {
            t.extend_from_slice(bytes);
        }
    }

    fn rows(&self, table: usize) -> Result<u32> {
        let len = self.tabs.get(table).map_or(0, Vec::len) as u64;
        let n = len / ROW_SIZE.get(table).copied().unwrap_or(1) as u64;
        if n > MAX_ROWS {
            bail!(BadTraining, "table {table} has more than {MAX_ROWS} rows");
        }
        Ok(n as u32)
    }

    /// Interns a string, in order of first use as the Go encoder does.
    fn str(&mut self, s: &'t str) -> Result<u32> {
        if let Some(&i) = self.index.get(s) {
            return Ok(i);
        }
        if s.len() > MAX_NAME_LENGTH {
            bail!(BadTraining, "a name of {} bytes", s.len());
        }
        let (i, off) = (self.rows(T_STRINGS)?, self.rows(T_POOL)?);
        self.index.insert(s, i);
        self.push(T_STRINGS, &off.to_le_bytes());
        self.push(T_STRINGS, &(s.len() as u32).to_le_bytes());
        self.push(T_POOL, s.as_bytes());
        Ok(i)
    }
}

impl TrainingBuf {
    /// Validates the state and encodes it as a training section, byte for
    /// byte as the Go package does.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut e = Encoder::default();
        e.str("")?; // string 0 is the empty string
        let optimizer = e.str(&self.optimizer)?;
        for (name, value) in &self.counters {
            let mut r = [0u8; 16];
            put_u32(&mut r, 0, e.str(name)?);
            put_u64(&mut r, 8, *value);
            e.push(T_COUNTERS, &r);
        }
        for h in &self.hypers {
            let mut r = [0u8; 16];
            put_u32(&mut r, 0, e.str(&h.name)?);
            put_u32(&mut r, 4, h.group);
            put_u64(&mut r, 8, h.value.to_bits());
            e.push(T_HYPER, &r);
        }
        for p in &self.params {
            let mut r = [0u8; 16];
            put_u32(&mut r, 0, e.str(&p.tensor)?);
            put_u32(&mut r, 4, p.group);
            let first = e.rows(T_STATES)?;
            put_u32(&mut r, 8, first);
            for (slot, tensor) in &p.states {
                let mut r = [0u8; 8];
                put_u32(&mut r, 0, e.str(slot)?);
                put_u32(&mut r, 4, e.str(tensor)?);
                e.push(T_STATES, &r);
            }
            put_u32(&mut r, 12, e.rows(T_STATES)? - first);
            e.push(T_PARAMS, &r);
        }
        for (name, tensor) in &self.extras {
            let mut r = [0u8; 8];
            put_u32(&mut r, 0, e.str(name)?);
            put_u32(&mut r, 4, e.str(tensor)?);
            e.push(T_EXTRAS, &r);
        }

        let mut out = vec![0u8; HEADER];
        put(&mut out, 0, MAGIC);
        put_u16(&mut out, 4, MAJOR);
        put_u16(&mut out, 6, MINOR);
        put_u32(&mut out, 8, optimizer);
        for (i, t) in e.tabs.iter().enumerate() {
            out.resize(out.len().next_multiple_of(8), 0);
            let off = out.len() as u64;
            put_u64(&mut out, 16 + 16 * i, off);
            put_u64(&mut out, 24 + 16 * i, u64::from(e.rows(i)?));
            out.extend_from_slice(t);
        }
        // Parsing checks every rule of spec/training.md, so the state is
        // valid exactly when its encoding is.
        Training::parse(&out)?;
        Ok(out)
    }
}
