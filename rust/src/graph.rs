//! The graph section (spec/graph.md): flat tables that refer to each other
//! by index.
//!
//! [`Graph`] validates a section once, then reads rows in place: values,
//! ops, attributes and names all borrow from the section, and nothing is
//! decoded until it is asked for. [`GraphBuf`] is the owned form, used to
//! build and encode a graph.

use std::collections::HashMap;

use crate::bytes::{arr, sub, u16_at, u32_at, u64_at};
use crate::dtype::DType;
use crate::error::{bail, Result};
use crate::format::{FORMAT_MAJOR, MAX_NAME_LENGTH, MAX_RANK};

const MAGIC: [u8; 4] = *b"MIMG";
const LEGACY_MAGIC: [u8; 4] = *b"MMFG";
/// The graph encoding's own minor version.
const GRAPH_MINOR: u16 = 1;
const HEADER: usize = 16;
const TABLES: usize = 11;
const DIR_SIZE: usize = HEADER + TABLES * 16;
/// Most rows in any table of a graph section.
pub const MAX_GRAPH_ROWS: u64 = 1 << 28;
/// The primitive set version this crate reads and writes.
pub const CURRENT_PRIMITIVE: u32 = 1;
/// The standard library version this crate reads and writes.
pub const CURRENT_STDLIB: u32 = 1;

// Table order in the directory, and row sizes.
const T_POOL: usize = 0;
const T_STRINGS: usize = 1;
const T_SYMDIMS: usize = 2;
const T_DIMS: usize = 3;
const T_VALUES: usize = 4;
const T_OPS: usize = 5;
const T_RUNS: usize = 6;
const T_ATTRS: usize = 7;
const T_SUBGRAPHS: usize = 8;
const T_COMPOSITES: usize = 9;
const T_UPDATES: usize = 10;
const ROW_SIZE: [usize; TABLES] = [1, 8, 16, 8, 32, 32, 4, 24, 32, 16, 8];

/// An operation code. Values are fixed by spec/primitives.md and never
/// reused; an undefined code is representable so a reader can report it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Opcode(pub u16);

macro_rules! opcodes {
    ($($konst:ident = $value:literal, $name:literal;)*) => {
        #[allow(missing_docs)]
        impl Opcode {
            $(pub const $konst: Opcode = Opcode($value);)*

            /// Every defined opcode, in code order.
            pub const ALL: &'static [Opcode] = &[$(Opcode::$konst),*];

            /// The spec name, such as `"reduce"`, or `"invalid"`.
            pub const fn name(self) -> &'static str {
                match self.0 {
                    $($value => $name,)*
                    _ => "invalid",
                }
            }

            /// Whether this version of the spec defines the code.
            pub const fn is_valid(self) -> bool {
                matches!(self.0, $($value)|*)
            }
        }
    };
}

opcodes! {
    NEG = 1, "neg"; RECIP = 2, "recip"; SQRT = 3, "sqrt"; EXP2 = 4, "exp2"; LOG2 = 5, "log2";
    SIN = 6, "sin"; TRUNC = 7, "trunc"; CAST = 8, "cast"; BITCAST = 9, "bitcast"; ADD = 10, "add";
    MUL = 11, "mul"; MAX = 12, "max"; POW = 13, "pow"; IDIV = 14, "idiv"; IMOD = 15, "imod";
    SHL = 16, "shl"; SHR = 17, "shr"; AND = 18, "and"; OR = 19, "or"; XOR = 20, "xor";
    CMPLT = 21, "cmplt"; CMPEQ = 22, "cmpeq"; WHERE = 23, "where"; REDUCE = 24, "reduce";
    RESHAPE = 25, "reshape"; EXPAND = 26, "expand"; PERMUTE = 27, "permute"; PAD = 28, "pad";
    SHRINK = 29, "shrink"; GATHER = 30, "gather"; SCATTER = 31, "scatter"; CONST = 32, "const";
    DEQUANTIZE = 33, "dequantize"; CALL = 34, "call"; WHILE = 64, "while"; IF = 65, "if";
}

impl std::fmt::Display for Opcode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

/// Where a value's data comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ValueKind {
    /// Produced by an op.
    Intermediate = 0,
    /// Supplied by the caller.
    Input = 1,
    /// Produced by an op and returned to the caller.
    Output = 2,
    /// A trained tensor in the weights section.
    Weight = 3,
    /// Persistent state; a tensor holds the initial value.
    Variable = 4,
    /// A tensor in the weights section that is not a trained parameter.
    Const = 5,
}

impl ValueKind {
    fn from_u8(k: u8) -> Option<ValueKind> {
        Some(match k {
            0 => ValueKind::Intermediate,
            1 => ValueKind::Input,
            2 => ValueKind::Output,
            3 => ValueKind::Weight,
            4 => ValueKind::Variable,
            5 => ValueKind::Const,
            _ => return None,
        })
    }

    /// Whether the value is read from a tensor of the file.
    pub fn is_stored(self) -> bool {
        matches!(
            self,
            ValueKind::Weight | ValueKind::Variable | ValueKind::Const
        )
    }
}

/// One dimension of a shape: `>= 0` is a literal size, `< 0` refers to the
/// symbolic dimension with index `-1 - dim`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Dim(pub i64);

impl Dim {
    /// Whether the dimension is symbolic.
    pub const fn is_symbolic(self) -> bool {
        self.0 < 0
    }

    /// The symbolic dimension's index, if it is one.
    pub const fn sym_index(self) -> Option<usize> {
        if self.0 < 0 {
            Some((-1 - self.0) as usize)
        } else {
            None
        }
    }
}

/// A run of little-endian i64 borrowed from the dims table: a shape or an
/// `ints` attribute.
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Ints<'a>(&'a [u8]);

impl std::fmt::Debug for Ints<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.iter()).finish()
    }
}

impl<'a> Ints<'a> {
    /// A list over packed little-endian i64 values; trailing bytes that do
    /// not make up one are dropped.
    pub fn from_le_bytes(b: &'a [u8]) -> Ints<'a> {
        Ints(b.get(..b.len() - b.len() % 8).unwrap_or(&[]))
    }

    /// Number of entries.
    pub fn len(&self) -> usize {
        self.0.len() / 8
    }

    /// Whether the run is empty.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Entry `i`.
    pub fn get(&self, i: usize) -> Option<i64> {
        let off = i.checked_mul(8)?;
        self.0
            .get(off..)?
            .first_chunk::<8>()
            .map(|c| i64::from_le_bytes(*c))
    }

    /// The entries in order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = i64> + 'a {
        self.0
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes(arr(c, 0)))
    }

    /// The entries as shape dimensions.
    pub fn dims(&self) -> impl ExactSizeIterator<Item = Dim> + 'a {
        self.iter().map(Dim)
    }
}

/// A run of value indices borrowed from the runs table: the inputs or
/// outputs of an op or a subgraph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Run<'a>(&'a [u8]);

impl<'a> Run<'a> {
    /// Number of value indices.
    pub fn len(&self) -> usize {
        self.0.len() / 4
    }

    /// Whether the run is empty.
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Index `i`.
    pub fn get(&self, i: usize) -> Option<u32> {
        let off = i.checked_mul(4)?;
        self.0
            .get(off..)?
            .first_chunk::<4>()
            .map(|c| u32::from_le_bytes(*c))
    }

    /// The value indices in order.
    pub fn iter(&self) -> impl ExactSizeIterator<Item = u32> + 'a {
        self.0
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(arr(c, 0)))
    }
}

/// A symbolic dimension.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SymDim<'a> {
    /// Its name.
    pub name: &'a str,
    /// The largest size it can take, or -1 when unbounded.
    pub bound: i64,
}

/// One tensor of the graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Value<'a> {
    /// Its name; empty when anonymous.
    pub name: &'a str,
    /// Element type.
    pub dtype: DType,
    /// Shape; see [`Dim`].
    pub shape: Ints<'a>,
    /// Where its data comes from.
    pub kind: ValueKind,
    /// The tensor index, for a weight, variable or const.
    pub tensor: u32,
    /// A variable that starts as all zero bytes instead of a stored tensor.
    pub zero_init: bool,
}

/// An attribute's payload.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AttrValue<'a> {
    /// An integer.
    Int(i64),
    /// A list of integers.
    Ints(Ints<'a>),
    /// A float.
    Float(f64),
    /// A string.
    String(&'a str),
    /// A dtype.
    DType(DType),
    /// A subgraph index, never 0.
    Subgraph(u32),
}

/// One attribute of an op.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Attr<'a> {
    /// Its key.
    pub key: &'a str,
    /// Its value.
    pub value: AttrValue<'a>,
}

/// One node of the graph.
#[derive(Clone, Copy, Debug)]
pub struct Op<'a> {
    g: &'a Tables<'a>,
    row: &'a [u8],
}

impl<'a> Op<'a> {
    /// The operation.
    pub fn opcode(&self) -> Opcode {
        Opcode(u16_at(self.row, 0))
    }

    /// The values it reads.
    pub fn inputs(&self) -> Run<'a> {
        self.g.run(u32_at(self.row, 4), u32_at(self.row, 8))
    }

    /// The values it produces.
    pub fn outputs(&self) -> Run<'a> {
        self.g.run(u32_at(self.row, 12), u32_at(self.row, 16))
    }

    /// Number of attributes.
    pub fn num_attrs(&self) -> usize {
        u32_at(self.row, 24) as usize
    }

    /// The attributes in order.
    pub fn attrs(&self) -> impl ExactSizeIterator<Item = Attr<'a>> + 'a {
        let g = self.g;
        g.rows(T_ATTRS, u32_at(self.row, 20), u32_at(self.row, 24))
            .map(move |r| g.attr(r))
    }

    /// The attribute with the given key, if the op has one.
    pub fn attr(&self, key: &str) -> Option<AttrValue<'a>> {
        self.attrs().find(|a| a.key == key).map(|a| a.value)
    }
}

/// A contiguous range of ops with its own inputs and outputs. Subgraph 0
/// is the main graph; the ops are in execution order.
#[derive(Clone, Copy, Debug)]
pub struct Subgraph<'a> {
    g: &'a Tables<'a>,
    row: &'a [u8],
}

impl<'a> Subgraph<'a> {
    /// Number of ops.
    pub fn num_ops(&self) -> usize {
        u32_at(self.row, 4) as usize
    }

    /// The ops in execution order.
    pub fn ops(&self) -> impl ExactSizeIterator<Item = Op<'a>> + 'a {
        let g = self.g;
        g.rows(T_OPS, u32_at(self.row, 0), u32_at(self.row, 4))
            .map(move |row| Op { g, row })
    }

    /// The values supplied to the subgraph.
    pub fn inputs(&self) -> Run<'a> {
        self.g.run(u32_at(self.row, 8), u32_at(self.row, 12))
    }

    /// The values the subgraph returns.
    pub fn outputs(&self) -> Run<'a> {
        self.g.run(u32_at(self.row, 16), u32_at(self.row, 20))
    }
}

/// A model-local composite: a named, versioned body.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Composite<'a> {
    /// Its name.
    pub name: &'a str,
    /// Its version.
    pub version: u32,
    /// The subgraph that is its body.
    pub subgraph: u32,
}

/// Assigns a new value to a variable after a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Update {
    /// The variable (a value index).
    pub variable: u32,
    /// Its new value (a value index).
    pub value: u32,
}

/// The tables of a section, located and bounds-checked.
#[derive(Clone, Copy, Debug)]
struct Tables<'a> {
    t: [&'a [u8]; TABLES],
}

impl<'a> Tables<'a> {
    fn count(&self, table: usize) -> usize {
        match (self.t.get(table), ROW_SIZE.get(table)) {
            (Some(t), Some(&size)) => t.len() / size,
            _ => 0,
        }
    }

    fn table(&self, table: usize) -> &'a [u8] {
        self.t.get(table).copied().unwrap_or(&[])
    }

    fn row(&self, table: usize, i: usize) -> Option<&'a [u8]> {
        let size = *ROW_SIZE.get(table)?;
        let off = i.checked_mul(size)?;
        self.table(table).get(off..off.checked_add(size)?)
    }

    /// Rows `[first, first + n)` of a table; empty when out of range.
    fn rows(&self, table: usize, first: u32, n: u32) -> std::slice::ChunksExact<'a, u8> {
        let size = ROW_SIZE.get(table).copied().unwrap_or(1);
        let bytes = (first as usize)
            .checked_mul(size)
            .zip((n as usize).checked_mul(size))
            .and_then(|(off, len)| self.table(table).get(off..off.checked_add(len)?))
            .unwrap_or(&[]);
        bytes.chunks_exact(size)
    }

    fn range(&self, table: usize, first: u64, n: u64) -> Option<&'a [u8]> {
        let size = *ROW_SIZE.get(table)? as u64;
        sub(
            self.table(table),
            first.checked_mul(size)?,
            n.checked_mul(size)?,
        )
    }

    fn run(&self, first: u32, n: u32) -> Run<'a> {
        Run(self
            .range(T_RUNS, u64::from(first), u64::from(n))
            .unwrap_or(&[]))
    }

    fn ints(&self, first: u64, n: u64) -> Option<Ints<'a>> {
        self.range(T_DIMS, first, n).map(Ints)
    }

    fn str_bytes(&self, i: u32) -> Option<&'a [u8]> {
        let e = self.row(T_STRINGS, i as usize)?;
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

    fn value(&self, row: &'a [u8]) -> Value<'a> {
        let rank = u64::from(row.get(12).copied().unwrap_or(0));
        Value {
            name: self.str(u32_at(row, 0)),
            dtype: DType(u32_at(row, 4)),
            shape: self
                .ints(u64::from(u32_at(row, 8)), rank)
                .unwrap_or(Ints(&[])),
            kind: ValueKind::from_u8(row.get(13).copied().unwrap_or(0))
                .unwrap_or(ValueKind::Intermediate),
            tensor: u32_at(row, 16),
            zero_init: row.get(14).copied().unwrap_or(0) & VALUE_ZERO != 0,
        }
    }

    fn attr(&self, row: &'a [u8]) -> Attr<'a> {
        let payload = u64_at(row, 16);
        let value = match row.get(4).copied().unwrap_or(0) {
            ATTR_INTS => AttrValue::Ints(
                self.ints(payload, u64::from(u32_at(row, 8)))
                    .unwrap_or(Ints(&[])),
            ),
            ATTR_FLOAT => AttrValue::Float(f64::from_bits(payload)),
            ATTR_STRING => AttrValue::String(self.str(payload as u32)),
            ATTR_DTYPE => AttrValue::DType(DType(payload as u32)),
            ATTR_SUBGRAPH => AttrValue::Subgraph(payload as u32),
            _ => AttrValue::Int(payload as i64),
        };
        Attr {
            key: self.str(u32_at(row, 0)),
            value,
        }
    }
}

/// The subgraph an attribute row refers to, if it is of that type.
fn attr_subgraph(row: &[u8]) -> Option<u32> {
    (row.get(4) == Some(&ATTR_SUBGRAPH)).then(|| u64_at(row, 16) as u32)
}

const VALUE_ZERO: u8 = 1;
const ATTR_INT: u8 = 1;
const ATTR_INTS: u8 = 2;
const ATTR_FLOAT: u8 = 3;
const ATTR_STRING: u8 = 4;
const ATTR_DTYPE: u8 = 5;
const ATTR_SUBGRAPH: u8 = 6;

/// Working memory for [`Graph::parse_with`]. Reusing one across graphs
/// makes validation allocate nothing once it has grown to the largest
/// graph seen.
#[derive(Debug, Default)]
pub struct GraphScratch {
    /// Per op: already owned by a subgraph.
    owned: Vec<bool>,
    /// Per value: produced by an op output or a nested subgraph input.
    produced: Vec<bool>,
    /// Per value: defined at this point of the walk.
    defined: Vec<bool>,
    /// Per value: already the target of an update.
    updated: Vec<bool>,
    /// Per subgraph: times referenced, saturating at 2.
    refs: Vec<u8>,
    /// Values defined since each open subgraph began, to undefine on exit.
    log: Vec<u32>,
    /// The open subgraphs of the walk, innermost last.
    stack: Vec<Frame>,
}

impl GraphScratch {
    /// Empty working memory.
    pub fn new() -> Self {
        GraphScratch::default()
    }
}

#[derive(Debug, Clone, Copy)]
struct Frame {
    subgraph: u32,
    op: u32,
    attr: u32,
    log_mark: usize,
}

/// How many entries of a table of `rows` rows a graph may refer to in all.
/// Sharing rows is legal, but unbounded sharing would let a small section
/// ask for a quadratic amount of checking.
fn budget(rows: usize) -> u64 {
    (rows as u64).saturating_mul(8).saturating_add(1 << 20)
}

/// Takes `n` from a [`budget`].
fn spend(budget: &mut u64, n: u64, what: &str) -> Result<()> {
    match budget.checked_sub(n) {
        Some(left) => *budget = left,
        None => bail!(BadGraph, "the graph shares its {what} too many times"),
    }
    Ok(())
}

fn reset<T: Clone>(v: &mut Vec<T>, n: usize, fill: T) {
    v.clear();
    v.resize(n, fill);
}

/// A validated graph section. Every accessor reads the section in place.
#[derive(Clone, Copy, Debug)]
pub struct Graph<'a> {
    tabs: Tables<'a>,
    primitive: u32,
    stdlib: u32,
}

impl<'a> Graph<'a> {
    /// Parses and validates a graph section.
    pub fn parse(b: &'a [u8]) -> Result<Graph<'a>> {
        Graph::parse_with(b, &mut GraphScratch::new())
    }

    /// As [`Graph::parse`], with working memory the caller keeps.
    pub fn parse_with(b: &'a [u8], scratch: &mut GraphScratch) -> Result<Graph<'a>> {
        let magic = arr::<4>(b, 0);
        if b.len() < DIR_SIZE || (magic != MAGIC && magic != LEGACY_MAGIC) {
            bail!(BadGraph, "missing header");
        }
        if u16_at(b, 4) != FORMAT_MAJOR {
            bail!(UnsupportedVersion, "graph format {}", u16_at(b, 4));
        }
        let (primitive, stdlib) = (u32_at(b, 8), u32_at(b, 12));
        if primitive > CURRENT_PRIMITIVE || stdlib > CURRENT_STDLIB {
            bail!(
                UnsupportedVersion,
                "primitives v{primitive}, stdlib v{stdlib}"
            );
        }
        let mut t: [&[u8]; TABLES] = [&[]; TABLES];
        for (i, (slot, &size)) in t.iter_mut().zip(&ROW_SIZE).enumerate() {
            let off = u64_at(b, HEADER + 16 * i);
            let n = u64_at(b, HEADER + 16 * i + 8);
            // n is at most 2^28 here, so the product cannot overflow.
            let table = if n > MAX_GRAPH_ROWS || !off.is_multiple_of(8) {
                None
            } else {
                sub(b, off, n * size as u64)
            };
            match table {
                Some(s) => *slot = s,
                None => bail!(BadGraph, "table {i} out of bounds"),
            }
        }
        let g = Graph {
            tabs: Tables { t },
            primitive,
            stdlib,
        };
        g.check_rows(scratch)?;
        g.check_structure(scratch)?;
        Ok(g)
    }

    /// Checks every row on its own: indices in range, known codes, reserved
    /// bytes zero. In the order, and with the codes, of the Go decoder.
    fn check_rows(&self, scratch: &mut GraphScratch) -> Result<()> {
        let t = &self.tabs;
        let nstr = t.count(T_STRINGS) as u64;
        let nval = t.count(T_VALUES) as u64;
        let nsub = t.count(T_SUBGRAPHS) as u64;
        let nsym = t.count(T_SYMDIMS) as u64;
        if nstr == 0 {
            bail!(BadGraph, "string table is empty");
        }
        // Rows may share strings, runs, attributes and integer lists. What
        // is looked at in each is budgeted, so checking stays linear in the
        // size of the section.
        let mut str_budget = budget(t.count(T_POOL));
        let mut run_budget = budget(t.count(T_RUNS));
        let mut attr_budget = budget(t.count(T_ATTRS));
        let mut ints_budget = budget(t.count(T_DIMS));
        for i in 0..nstr as u32 {
            let Some(s) = t.str_bytes(i) else {
                bail!(BadGraph, "string {i} outside pool");
            };
            if s.len() > MAX_NAME_LENGTH {
                bail!(BadName, "string {i}");
            }
            spend(&mut str_budget, s.len() as u64, "string bytes")?;
            if std::str::from_utf8(s).is_err() {
                bail!(BadName, "string {i}");
            }
        }
        let str_ok = |i: u32, what: &str| -> Result<()> {
            if u64::from(i) >= nstr {
                bail!(BadGraph, "{what}: string {i} out of range");
            }
            Ok(())
        };
        // A run's entries must be value indices.
        let mut run_ok = |first: u32, n: u32, what: &str| -> Result<()> {
            let Some(run) = t.range(T_RUNS, u64::from(first), u64::from(n)) else {
                bail!(BadGraph, "{what}: run out of range");
            };
            spend(&mut run_budget, u64::from(n), "values")?;
            for id in Run(run).iter() {
                if u64::from(id) >= nval {
                    bail!(BadGraph, "{what}: value {id} out of range");
                }
            }
            Ok(())
        };

        for (i, e) in t.table(T_SYMDIMS).chunks_exact(16).enumerate() {
            str_ok(u32_at(e, 0), "symdim")?;
            if u32_at(e, 4) != 0 {
                bail!(ReservedNonZero, "symdim {i}");
            }
            let bound = u64_at(e, 8) as i64;
            if bound < -1 {
                bail!(BadGraph, "symdim {:?} bound {bound}", t.str(u32_at(e, 0)));
            }
        }
        for (i, e) in t.table(T_VALUES).chunks_exact(32).enumerate() {
            str_ok(u32_at(e, 0), "value")?;
            let rank = usize::from(e.get(12).copied().unwrap_or(0));
            let flags = e.get(14).copied().unwrap_or(0);
            let reserved = e.get(15).copied().unwrap_or(0);
            if rank > MAX_RANK
                || flags & !VALUE_ZERO != 0
                || reserved != 0
                || e.get(20..32).is_some_and(|r| r != [0; 12])
            {
                bail!(BadGraph, "value {i} header");
            }
            let dtype = DType(u32_at(e, 4));
            if !dtype.is_valid() {
                bail!(BadDType, "value {i} dtype {}", dtype.0);
            }
            let kind = e.get(13).copied().unwrap_or(0);
            if ValueKind::from_u8(kind).is_none() {
                bail!(BadGraph, "value {i} kind {kind}");
            }
            let Some(shape) = t.ints(u64::from(u32_at(e, 8)), rank as u64) else {
                bail!(BadGraph, "value: dims out of range");
            };
            for d in shape.iter() {
                // -1 - d cannot overflow: d is negative.
                if d < 0 && (-1 - d) as u64 >= nsym {
                    bail!(BadGraph, "value {i} symbolic dim out of range");
                }
            }
        }
        if nsub == 0 {
            bail!(BadGraph, "no main subgraph");
        }
        reset(&mut scratch.owned, t.count(T_OPS), false);
        for (si, e) in t.table(T_SUBGRAPHS).chunks_exact(32).enumerate() {
            let (begin, count) = (u32_at(e, 0), u32_at(e, 4));
            if t.range(T_OPS, u64::from(begin), u64::from(count)).is_none() || u64_at(e, 24) != 0 {
                bail!(BadGraph, "subgraph {si} op range");
            }
            run_ok(u32_at(e, 8), u32_at(e, 12), "subgraph inputs")?;
            run_ok(u32_at(e, 16), u32_at(e, 20), "subgraph outputs")?;
            for (k, oe) in t.rows(T_OPS, begin, count).enumerate() {
                let oi = begin as usize + k;
                match scratch.owned.get_mut(oi) {
                    Some(owned) if !*owned => *owned = true,
                    _ => bail!(BadGraph, "op {oi} in two subgraphs"),
                }
                if u16_at(oe, 2) != 0 || u32_at(oe, 28) != 0 {
                    bail!(ReservedNonZero, "op {oi}");
                }
                let opcode = Opcode(u16_at(oe, 0));
                if !opcode.is_valid() {
                    bail!(BadGraph, "op {oi} opcode {}", opcode.0);
                }
                run_ok(u32_at(oe, 4), u32_at(oe, 8), "op inputs")?;
                run_ok(u32_at(oe, 12), u32_at(oe, 16), "op outputs")?;
                let (aoff, an) = (u32_at(oe, 20), u32_at(oe, 24));
                if t.range(T_ATTRS, u64::from(aoff), u64::from(an)).is_none() {
                    bail!(BadGraph, "op {oi} attrs out of range");
                }
                spend(&mut attr_budget, u64::from(an), "attributes")?;
                for ae in t.rows(T_ATTRS, aoff, an) {
                    str_ok(u32_at(ae, 0), "attr")?;
                    let key = || t.str(u32_at(ae, 0));
                    if ae.get(5..8).is_some_and(|r| r != [0; 3]) || u32_at(ae, 12) != 0 {
                        bail!(ReservedNonZero, "attr {:?}", key());
                    }
                    let ty = ae.get(4).copied().unwrap_or(0);
                    let (count, payload) = (u64::from(u32_at(ae, 8)), u64_at(ae, 16));
                    if ty != ATTR_INTS && count != 0 {
                        bail!(BadGraph, "attr {:?}: count on a scalar", key());
                    }
                    match ty {
                        ATTR_INT | ATTR_FLOAT => {}
                        ATTR_INTS => {
                            if t.ints(payload, count).is_none() {
                                bail!(BadGraph, "attr {:?}: dims out of range", key());
                            }
                            spend(&mut ints_budget, count, "integers")?;
                        }
                        ATTR_STRING => {
                            if payload > u64::from(u32::MAX) {
                                bail!(BadGraph, "attr {:?} string", key());
                            }
                            str_ok(payload as u32, "attr")?;
                        }
                        ATTR_DTYPE => {
                            if payload > u64::from(u32::MAX) || !DType(payload as u32).is_valid() {
                                bail!(BadDType, "attr {:?}", key());
                            }
                        }
                        ATTR_SUBGRAPH => {
                            if payload >= nsub || payload == 0 {
                                bail!(BadGraph, "attr {:?} subgraph {payload}", key());
                            }
                        }
                        _ => bail!(BadGraph, "attr {:?} type {ty}", key()),
                    }
                }
            }
        }
        if let Some(i) = scratch.owned.iter().position(|o| !o) {
            bail!(BadGraph, "op {i} belongs to no subgraph");
        }
        for e in t.table(T_COMPOSITES).chunks_exact(16) {
            str_ok(u32_at(e, 0), "composite")?;
            let name = t.str(u32_at(e, 0));
            if u32_at(e, 12) != 0 {
                bail!(ReservedNonZero, "composite {name:?}");
            }
            let sg = u32_at(e, 8);
            if sg == 0 || u64::from(sg) >= nsub {
                bail!(BadGraph, "composite {name:?} subgraph {sg}");
            }
        }
        for (i, e) in t.table(T_UPDATES).chunks_exact(8).enumerate() {
            if u64::from(u32_at(e, 0)) >= nval || u64::from(u32_at(e, 4)) >= nval {
                bail!(BadGraph, "update {i} value out of range");
            }
        }
        Ok(())
    }

    /// The structural rules of spec/graph.md §4: one definition per value,
    /// definition before use, each subgraph referenced once, updates target
    /// variables. Every index was range-checked by `check_rows`.
    fn check_structure(&self, s: &mut GraphScratch) -> Result<()> {
        let nval = self.num_values();
        let nsub = self.num_subgraphs();
        let kind = |id: u32| {
            let row = self.tabs.row(T_VALUES, id as usize)?;
            ValueKind::from_u8(row.get(13).copied()?)
        };

        for (i, row) in self.tabs.table(T_VALUES).chunks_exact(32).enumerate() {
            if row.get(14).copied().unwrap_or(0) & VALUE_ZERO == 0 {
                continue;
            }
            let v = self.tabs.value(row);
            let literal = v.shape.iter().all(|d| d >= 0);
            if v.kind != ValueKind::Variable || v.tensor != 0 || v.dtype.is_block() || !literal {
                bail!(
                    BadGraph,
                    "value {i} ({:?}): only a variable with a literal shape and a plain dtype can start as zeros",
                    v.name
                );
            }
        }

        // Each subgraph is referenced exactly once: the main graph by
        // definition, the others by one composite or one attribute.
        reset(&mut s.refs, nsub, 0u8);
        let bump = |refs: &mut Vec<u8>, sg: u32| {
            if let Some(r) = refs.get_mut(sg as usize) {
                *r = r.saturating_add(1);
            }
        };
        bump(&mut s.refs, 0);
        for c in self.composites() {
            bump(&mut s.refs, c.subgraph);
        }

        // Each op-produced value has exactly one producer.
        reset(&mut s.produced, nval, false);
        for (si, sg) in self.subgraphs().enumerate() {
            if si != 0 {
                for id in sg.inputs().iter() {
                    match s.produced.get_mut(id as usize) {
                        Some(p) if !*p && kind(id) == Some(ValueKind::Intermediate) => *p = true,
                        _ => bail!(
                            BadGraph,
                            "subgraph {si} input {id} is defined twice or is not an intermediate value"
                        ),
                    }
                }
            }
            for (oi, op) in sg.ops().enumerate() {
                for id in op.outputs().iter() {
                    let by_op =
                        matches!(kind(id), Some(ValueKind::Intermediate | ValueKind::Output));
                    match s.produced.get_mut(id as usize) {
                        Some(p) if !*p && by_op => *p = true,
                        _ => bail!(
                            BadGraph,
                            "subgraph {si} op {oi} output {id} is defined twice or is not an op-produced value"
                        ),
                    }
                }
                let attrs = (u32_at(op.row, 20), u32_at(op.row, 24));
                for a in self.tabs.rows(T_ATTRS, attrs.0, attrs.1) {
                    if let Some(sub) = attr_subgraph(a) {
                        bump(&mut s.refs, sub);
                    }
                }
            }
        }
        if let Some((r, &n)) = s.refs.iter().enumerate().find(|(_, &n)| n != 1) {
            bail!(
                BadGraph,
                "subgraph {r} is referenced {} times",
                if n == 0 { "0" } else { "2 or more" }
            );
        }
        reset(&mut s.defined, nval, false);
        for (id, (&produced, defined)) in s.produced.iter().zip(&mut s.defined).enumerate() {
            let Some(kind) = kind(id as u32) else {
                continue;
            };
            let by_op = matches!(kind, ValueKind::Intermediate | ValueKind::Output);
            let name = || self.value(id).map_or("", |v| v.name);
            if by_op && !produced {
                bail!(BadGraph, "value {id} ({:?}) has no definition", name());
            }
            if !by_op && produced {
                bail!(
                    BadGraph,
                    "value {id} ({:?}) of kind {} is also produced by an op",
                    name(),
                    kind as u8
                );
            }
            // Inputs, weights, variables and consts are defined everywhere.
            *defined = !by_op;
        }

        // Definition before use, with subgraph scoping: what a subgraph
        // defines is visible to the subgraphs nested in it and gone when it
        // ends. Every subgraph is referenced once, so the walks below visit
        // each at most once.
        self.walk(0, s)?;
        for c in self.composites() {
            self.walk(c.subgraph, s)?;
        }

        if let Some(main) = self.subgraph(0) {
            if let Some(id) = main
                .inputs()
                .iter()
                .find(|&id| kind(id) != Some(ValueKind::Input))
            {
                bail!(BadGraph, "main input {id} is not of kind input");
            }
            if let Some(id) = main
                .outputs()
                .iter()
                .find(|&id| kind(id) != Some(ValueKind::Output))
            {
                bail!(BadGraph, "main output {id} is not of kind output");
            }
        }

        reset(&mut s.updated, nval, false);
        for u in self.updates() {
            let (Some(var), Some(new)) = (
                self.value(u.variable as usize),
                self.value(u.value as usize),
            ) else {
                bail!(BadGraph, "update value out of range");
            };
            match s.updated.get_mut(u.variable as usize) {
                Some(seen) if !*seen && var.kind == ValueKind::Variable => *seen = true,
                _ => bail!(
                    BadGraph,
                    "update target {} is not a variable or is updated twice",
                    u.variable
                ),
            }
            if var.dtype != new.dtype || var.shape != new.shape {
                bail!(BadGraph, "update of {:?} changes dtype or shape", var.name);
            }
        }
        Ok(())
    }

    /// Walks subgraph `root` and the subgraphs nested in it, checking that
    /// every use follows its definition. It keeps its own stack, so a deep
    /// nest cannot overflow the thread's, and undoes its definitions before
    /// it returns.
    fn walk(&self, root: u32, s: &mut GraphScratch) -> Result<()> {
        let t = &self.tabs;
        s.stack.clear();
        s.log.clear();
        let define = |defined: &mut [bool], log: &mut Vec<u32>, id: u32| {
            if let Some(d) = defined.get_mut(id as usize) {
                if !*d {
                    *d = true;
                    log.push(id);
                }
            }
        };
        let enter = |s: &mut GraphScratch, subgraph: u32| {
            s.stack.push(Frame {
                subgraph,
                op: 0,
                attr: 0,
                log_mark: s.log.len(),
            });
            if let Some(sg) = self.subgraph(subgraph as usize) {
                for id in sg.inputs().iter() {
                    define(&mut s.defined, &mut s.log, id);
                }
            }
        };
        enter(s, root);
        while let Some(frame) = s.stack.last().copied() {
            let Some(sg) = t.row(T_SUBGRAPHS, frame.subgraph as usize) else {
                break;
            };
            let si = frame.subgraph;
            let (first_op, nops) = (u32_at(sg, 0), u32_at(sg, 4));
            if frame.op >= nops {
                // The subgraph ends: its outputs must be defined, and what
                // it defined goes out of scope.
                for id in t.run(u32_at(sg, 16), u32_at(sg, 20)).iter() {
                    if s.defined.get(id as usize) != Some(&true) {
                        bail!(BadGraph, "subgraph {si} output {id} is never defined");
                    }
                }
                for id in s.log.drain(frame.log_mark..) {
                    if let Some(d) = s.defined.get_mut(id as usize) {
                        *d = false;
                    }
                }
                s.stack.pop();
                continue;
            }
            let Some(row) = t.row(T_OPS, first_op as usize + frame.op as usize) else {
                break;
            };
            let op = Op { g: t, row };
            if frame.attr == 0 {
                for id in op.inputs().iter() {
                    if s.defined.get(id as usize) != Some(&true) {
                        bail!(
                            BadGraph,
                            "subgraph {si} op {} uses value {id} before its definition",
                            frame.op
                        );
                    }
                }
            }
            // Resume after the attribute whose subgraph was just walked.
            // It starts from the row, since skipping one by one would be
            // quadratic in an op with many subgraphs.
            let mut nested = None;
            let mut next_attr = frame.attr;
            let first = u32_at(row, 20).saturating_add(frame.attr);
            let left = u32_at(row, 24).saturating_sub(frame.attr);
            for a in t.rows(T_ATTRS, first, left) {
                next_attr += 1;
                if let Some(sub) = attr_subgraph(a) {
                    nested = Some(sub);
                    break;
                }
            }
            match nested {
                Some(sub) => {
                    if let Some(top) = s.stack.last_mut() {
                        top.attr = next_attr;
                    }
                    enter(s, sub);
                }
                None => {
                    for id in op.outputs().iter() {
                        define(&mut s.defined, &mut s.log, id);
                    }
                    if let Some(top) = s.stack.last_mut() {
                        top.op += 1;
                        top.attr = 0;
                    }
                }
            }
        }
        Ok(())
    }

    /// The primitive set version the graph was written for.
    pub fn primitive_version(&self) -> u32 {
        self.primitive
    }

    /// The standard library version the graph was written for.
    pub fn stdlib_version(&self) -> u32 {
        self.stdlib
    }

    /// Number of symbolic dimensions.
    pub fn num_sym_dims(&self) -> usize {
        self.tabs.count(T_SYMDIMS)
    }

    /// The symbolic dimensions.
    pub fn sym_dims(&self) -> impl ExactSizeIterator<Item = SymDim<'a>> + 'a {
        let t = self.tabs;
        t.table(T_SYMDIMS).chunks_exact(16).map(move |e| SymDim {
            name: t.str(u32_at(e, 0)),
            bound: u64_at(e, 8) as i64,
        })
    }

    /// Number of values.
    pub fn num_values(&self) -> usize {
        self.tabs.count(T_VALUES)
    }

    /// Value `i`.
    pub fn value(&self, i: usize) -> Option<Value<'a>> {
        self.tabs.row(T_VALUES, i).map(|row| self.tabs.value(row))
    }

    /// The values in index order.
    pub fn values(&self) -> impl ExactSizeIterator<Item = Value<'a>> + 'a {
        let t = self.tabs;
        t.table(T_VALUES)
            .chunks_exact(32)
            .map(move |row| t.value(row))
    }

    /// Number of subgraphs; at least 1.
    pub fn num_subgraphs(&self) -> usize {
        self.tabs.count(T_SUBGRAPHS)
    }

    /// Subgraph `i`; 0 is the main graph.
    pub fn subgraph(&'a self, i: usize) -> Option<Subgraph<'a>> {
        self.tabs
            .row(T_SUBGRAPHS, i)
            .map(|row| Subgraph { g: &self.tabs, row })
    }

    /// The subgraphs in index order.
    pub fn subgraphs(&'a self) -> impl ExactSizeIterator<Item = Subgraph<'a>> + 'a {
        self.tabs
            .table(T_SUBGRAPHS)
            .chunks_exact(32)
            .map(move |row| Subgraph { g: &self.tabs, row })
    }

    /// The top-level subgraph.
    pub fn main(&'a self) -> Option<Subgraph<'a>> {
        self.subgraph(0)
    }

    /// The model-local composites.
    pub fn composites(&self) -> impl ExactSizeIterator<Item = Composite<'a>> + 'a {
        let t = self.tabs;
        t.table(T_COMPOSITES)
            .chunks_exact(16)
            .map(move |e| Composite {
                name: t.str(u32_at(e, 0)),
                version: u32_at(e, 4),
                subgraph: u32_at(e, 8),
            })
    }

    /// The variable updates.
    pub fn updates(&self) -> impl ExactSizeIterator<Item = Update> + 'a {
        self.tabs.table(T_UPDATES).chunks_exact(8).map(|e| Update {
            variable: u32_at(e, 0),
            value: u32_at(e, 4),
        })
    }

    /// An owned copy of the whole graph.
    pub fn to_buf(&'a self) -> GraphBuf {
        GraphBuf {
            primitive_version: self.primitive,
            stdlib_version: self.stdlib,
            sym_dims: self
                .sym_dims()
                .map(|d| SymDimBuf {
                    name: d.name.to_owned(),
                    bound: d.bound,
                })
                .collect(),
            values: self
                .values()
                .map(|v| ValueBuf {
                    name: v.name.to_owned(),
                    dtype: v.dtype,
                    shape: v.shape.dims().collect(),
                    kind: v.kind,
                    tensor: v.tensor,
                    zero_init: v.zero_init,
                })
                .collect(),
            subgraphs: self
                .subgraphs()
                .map(|sg| SubgraphBuf {
                    ops: sg
                        .ops()
                        .map(|op| OpBuf {
                            opcode: op.opcode(),
                            inputs: op.inputs().iter().collect(),
                            outputs: op.outputs().iter().collect(),
                            attrs: op
                                .attrs()
                                .map(|a| AttrBuf {
                                    key: a.key.to_owned(),
                                    value: match a.value {
                                        AttrValue::Int(v) => AttrValueBuf::Int(v),
                                        AttrValue::Ints(v) => {
                                            AttrValueBuf::Ints(v.iter().collect())
                                        }
                                        AttrValue::Float(v) => AttrValueBuf::Float(v),
                                        AttrValue::String(v) => AttrValueBuf::String(v.to_owned()),
                                        AttrValue::DType(v) => AttrValueBuf::DType(v),
                                        AttrValue::Subgraph(v) => AttrValueBuf::Subgraph(v),
                                    },
                                })
                                .collect(),
                        })
                        .collect(),
                    inputs: sg.inputs().iter().collect(),
                    outputs: sg.outputs().iter().collect(),
                })
                .collect(),
            composites: self
                .composites()
                .map(|c| CompositeBuf {
                    name: c.name.to_owned(),
                    version: c.version,
                    subgraph: c.subgraph,
                })
                .collect(),
            updates: self.updates().collect(),
        }
    }
}

impl<'a> crate::File<'a> {
    /// The file's graph, validated. It also checks that every weight,
    /// variable and const value refers to a tensor of the file with the
    /// declared dtype and a compatible shape.
    pub fn graph(&self) -> Result<Graph<'a>> {
        self.graph_with(&mut GraphScratch::new())
    }

    /// As [`graph`](Self::graph), with working memory the caller keeps.
    pub fn graph_with(&self, scratch: &mut GraphScratch) -> Result<Graph<'a>> {
        let Some(s) = self.section(crate::SectionKind::GRAPH) else {
            bail!(MissingSection, "no graph section");
        };
        let g = Graph::parse_with(self.section_bytes(&s), scratch)?;
        for (i, v) in g.values().enumerate() {
            if !v.kind.is_stored() || v.zero_init {
                continue;
            }
            let Some(t) = self.tensor_at(v.tensor as usize) else {
                bail!(
                    BadGraph,
                    "value {i} ({:?}) refers to tensor {} of {}",
                    v.name,
                    v.tensor,
                    self.num_tensors()
                );
            };
            if t.dtype != v.dtype || t.shape.rank() != v.shape.len() {
                bail!(
                    BadGraph,
                    "value {:?} does not match tensor {:?}",
                    v.name,
                    t.name
                );
            }
            for (k, (d, &size)) in v.shape.iter().zip(t.shape.dims()).enumerate() {
                if d >= 0 && d as u64 != size {
                    bail!(
                        BadGraph,
                        "value {:?} dim {k} does not match tensor {:?}",
                        v.name,
                        t.name
                    );
                }
            }
        }
        Ok(g)
    }
}

/// An owned symbolic dimension.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SymDimBuf {
    /// Its name.
    pub name: String,
    /// The largest size it can take, or -1 when unbounded.
    pub bound: i64,
}

/// An owned value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueBuf {
    /// Its name; empty when anonymous.
    pub name: String,
    /// Element type.
    pub dtype: DType,
    /// Shape.
    pub shape: Vec<Dim>,
    /// Where its data comes from.
    pub kind: ValueKind,
    /// The tensor index, for a weight, variable or const.
    pub tensor: u32,
    /// A variable that starts as all zero bytes.
    pub zero_init: bool,
}

/// An owned attribute payload.
#[derive(Clone, Debug, PartialEq)]
pub enum AttrValueBuf {
    /// An integer.
    Int(i64),
    /// A list of integers.
    Ints(Vec<i64>),
    /// A float.
    Float(f64),
    /// A string.
    String(String),
    /// A dtype.
    DType(DType),
    /// A subgraph index.
    Subgraph(u32),
}

/// An owned attribute.
#[derive(Clone, Debug, PartialEq)]
pub struct AttrBuf {
    /// Its key.
    pub key: String,
    /// Its value.
    pub value: AttrValueBuf,
}

/// An owned op.
#[derive(Clone, Debug, PartialEq)]
pub struct OpBuf {
    /// The operation.
    pub opcode: Opcode,
    /// The values it reads.
    pub inputs: Vec<u32>,
    /// The values it produces.
    pub outputs: Vec<u32>,
    /// Its attributes.
    pub attrs: Vec<AttrBuf>,
}

/// An owned subgraph.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct SubgraphBuf {
    /// The ops in execution order.
    pub ops: Vec<OpBuf>,
    /// The values supplied to the subgraph.
    pub inputs: Vec<u32>,
    /// The values the subgraph returns.
    pub outputs: Vec<u32>,
}

/// An owned composite.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompositeBuf {
    /// Its name.
    pub name: String,
    /// Its version.
    pub version: u32,
    /// The subgraph that is its body.
    pub subgraph: u32,
}

/// An owned graph, for building and encoding one.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GraphBuf {
    /// The primitive set version; [`CURRENT_PRIMITIVE`] for a new graph.
    pub primitive_version: u32,
    /// The standard library version; [`CURRENT_STDLIB`] for a new graph.
    pub stdlib_version: u32,
    /// The symbolic dimensions.
    pub sym_dims: Vec<SymDimBuf>,
    /// The values.
    pub values: Vec<ValueBuf>,
    /// The subgraphs; 0 is the main graph.
    pub subgraphs: Vec<SubgraphBuf>,
    /// The model-local composites.
    pub composites: Vec<CompositeBuf>,
    /// The variable updates.
    pub updates: Vec<Update>,
}

/// The tables of a graph being encoded.
#[derive(Default)]
struct Encoder<'g> {
    tabs: [Vec<u8>; TABLES],
    strings: HashMap<&'g str, u32>,
}

impl<'g> Encoder<'g> {
    fn rows(&self, table: usize) -> Result<u32> {
        let n =
            self.tabs.get(table).map_or(0, Vec::len) / ROW_SIZE.get(table).copied().unwrap_or(1);
        match u32::try_from(n) {
            Ok(n) if u64::from(n) <= MAX_GRAPH_ROWS => Ok(n),
            _ => bail!(
                BadGraph,
                "table {table} has more than {MAX_GRAPH_ROWS} rows"
            ),
        }
    }

    fn push(&mut self, table: usize, bytes: &[u8]) {
        if let Some(t) = self.tabs.get_mut(table) {
            t.extend_from_slice(bytes);
        }
    }

    /// Interns a string, in order of first use as the Go encoder does.
    fn str(&mut self, s: &'g str) -> Result<u32> {
        if let Some(&i) = self.strings.get(s) {
            return Ok(i);
        }
        if s.len() > MAX_NAME_LENGTH {
            bail!(BadName, "string of {} bytes", s.len());
        }
        let i = self.rows(T_STRINGS)?;
        let off = self.rows(T_POOL)?;
        self.strings.insert(s, i);
        self.push(T_STRINGS, &off.to_le_bytes());
        self.push(T_STRINGS, &(s.len() as u32).to_le_bytes());
        self.push(T_POOL, s.as_bytes());
        Ok(i)
    }

    fn dims(&mut self, d: impl Iterator<Item = i64>) -> Result<u32> {
        let off = self.rows(T_DIMS)?;
        for x in d {
            self.push(T_DIMS, &x.to_le_bytes());
        }
        Ok(off)
    }

    fn run(&mut self, ids: &[u32]) -> Result<u32> {
        let off = self.rows(T_RUNS)?;
        for x in ids {
            self.push(T_RUNS, &x.to_le_bytes());
        }
        Ok(off)
    }
}

fn len32(n: usize) -> Result<u32> {
    match u32::try_from(n) {
        Ok(n) => Ok(n),
        Err(_) => bail!(BadGraph, "{n} entries do not fit in a u32"),
    }
}

impl GraphBuf {
    /// An empty graph at the current versions, with an empty main subgraph.
    pub fn new() -> Self {
        GraphBuf {
            primitive_version: CURRENT_PRIMITIVE,
            stdlib_version: CURRENT_STDLIB,
            subgraphs: vec![SubgraphBuf::default()],
            ..GraphBuf::default()
        }
    }

    /// Encodes the section. It does not validate the graph's structure;
    /// [`Graph::parse`] of the result does.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut e = Encoder::default();
        e.str("")?; // string 0 is the empty string
        for s in &self.sym_dims {
            let name = e.str(&s.name)?;
            e.push(T_SYMDIMS, &name.to_le_bytes());
            e.push(T_SYMDIMS, &0u32.to_le_bytes());
            e.push(T_SYMDIMS, &s.bound.to_le_bytes());
        }
        for v in &self.values {
            if v.shape.len() > MAX_RANK {
                bail!(BadShape, "value {:?} rank {}", v.name, v.shape.len());
            }
            let mut row = [0u8; 32];
            let name = e.str(&v.name)?;
            let shape = e.dims(v.shape.iter().map(|d| d.0))?;
            crate::bytes::put_u32(&mut row, 0, name);
            crate::bytes::put_u32(&mut row, 4, v.dtype.0);
            crate::bytes::put_u32(&mut row, 8, shape);
            row[12] = v.shape.len() as u8;
            row[13] = v.kind as u8;
            row[14] = if v.zero_init { VALUE_ZERO } else { 0 };
            crate::bytes::put_u32(&mut row, 16, v.tensor);
            e.push(T_VALUES, &row);
        }
        for sg in &self.subgraphs {
            let op_begin = e.rows(T_OPS)?;
            for op in &sg.ops {
                let attr_off = e.rows(T_ATTRS)?;
                for a in &op.attrs {
                    let mut row = [0u8; 24];
                    let key = e.str(&a.key)?;
                    crate::bytes::put_u32(&mut row, 0, key);
                    let (ty, count, payload) = match &a.value {
                        AttrValueBuf::Int(v) => (ATTR_INT, 0, *v as u64),
                        AttrValueBuf::Ints(v) => (
                            ATTR_INTS,
                            len32(v.len())?,
                            u64::from(e.dims(v.iter().copied())?),
                        ),
                        AttrValueBuf::Float(v) => (ATTR_FLOAT, 0, v.to_bits()),
                        AttrValueBuf::String(v) => (ATTR_STRING, 0, u64::from(e.str(v)?)),
                        AttrValueBuf::DType(v) => (ATTR_DTYPE, 0, u64::from(v.0)),
                        AttrValueBuf::Subgraph(v) => (ATTR_SUBGRAPH, 0, u64::from(*v)),
                    };
                    row[4] = ty;
                    crate::bytes::put_u32(&mut row, 8, count);
                    crate::bytes::put_u64(&mut row, 16, payload);
                    e.push(T_ATTRS, &row);
                }
                let mut row = [0u8; 32];
                crate::bytes::put_u16(&mut row, 0, op.opcode.0);
                let inputs = e.run(&op.inputs)?;
                crate::bytes::put_u32(&mut row, 4, inputs);
                crate::bytes::put_u32(&mut row, 8, len32(op.inputs.len())?);
                let outputs = e.run(&op.outputs)?;
                crate::bytes::put_u32(&mut row, 12, outputs);
                crate::bytes::put_u32(&mut row, 16, len32(op.outputs.len())?);
                crate::bytes::put_u32(&mut row, 20, attr_off);
                crate::bytes::put_u32(&mut row, 24, len32(op.attrs.len())?);
                e.push(T_OPS, &row);
            }
            let mut row = [0u8; 32];
            crate::bytes::put_u32(&mut row, 0, op_begin);
            crate::bytes::put_u32(&mut row, 4, len32(sg.ops.len())?);
            let inputs = e.run(&sg.inputs)?;
            crate::bytes::put_u32(&mut row, 8, inputs);
            crate::bytes::put_u32(&mut row, 12, len32(sg.inputs.len())?);
            let outputs = e.run(&sg.outputs)?;
            crate::bytes::put_u32(&mut row, 16, outputs);
            crate::bytes::put_u32(&mut row, 20, len32(sg.outputs.len())?);
            e.push(T_SUBGRAPHS, &row);
        }
        for c in &self.composites {
            let name = e.str(&c.name)?;
            e.push(T_COMPOSITES, &name.to_le_bytes());
            e.push(T_COMPOSITES, &c.version.to_le_bytes());
            e.push(T_COMPOSITES, &c.subgraph.to_le_bytes());
            e.push(T_COMPOSITES, &0u32.to_le_bytes());
        }
        for u in &self.updates {
            e.push(T_UPDATES, &u.variable.to_le_bytes());
            e.push(T_UPDATES, &u.value.to_le_bytes());
        }

        let mut out = vec![0u8; DIR_SIZE];
        crate::bytes::put(&mut out, 0, &MAGIC);
        crate::bytes::put_u16(&mut out, 4, FORMAT_MAJOR);
        crate::bytes::put_u16(&mut out, 6, GRAPH_MINOR);
        crate::bytes::put_u32(&mut out, 8, self.primitive_version);
        crate::bytes::put_u32(&mut out, 12, self.stdlib_version);
        for (i, t) in e.tabs.iter().enumerate() {
            out.resize(out.len().next_multiple_of(8), 0);
            let rows = e.rows(i)?;
            let off = out.len() as u64;
            crate::bytes::put_u64(&mut out, HEADER + 16 * i, off);
            crate::bytes::put_u64(&mut out, HEADER + 16 * i + 8, u64::from(rows));
            out.extend_from_slice(t);
        }
        Ok(out)
    }
}
