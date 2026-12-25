//! Turns text into token ids and back, for models that carry their
//! tokenizer in the metadata section.
//!
//! Two kinds are supported, named by `tokenizer.ggml.model` as in GGUF:
//! `"llama"`, the SentencePiece tokenizer of Llama 1 and 2, Mistral, Gemma
//! and others, and `"gpt2"`, the byte-level BPE of Llama 3, Qwen 2 and
//! others. The ids are those of the Go package, which follows llama.cpp.
//!
//! ```
//! use mim::metadata::{Metadata, Value};
//! use mim::tokenizer::{Encoder, Tokenizer};
//!
//! let strings = |s: &str| Value::Strings(s.split(' ').map(String::from).collect());
//! let mut md = Metadata::new();
//! md.insert("tokenizer.ggml.model", Value::String("llama".into()));
//! md.insert("tokenizer.ggml.tokens", strings("<unk> <s> </s> ▁ a b ab ▁ab"));
//! md.insert("tokenizer.ggml.token_type", Value::Ints(vec![2, 3, 3, 1, 1, 1, 1, 1]));
//! let section = md.encode()?;
//!
//! let tok = Tokenizer::new(&mim::MetadataView::parse(&section)?)?;
//! let mut encoder = Encoder::new(); // keep it: it remembers words
//! let mut ids = Vec::new();
//! tok.encode("ab ab", true, &mut encoder, &mut ids)?;
//! assert_eq!(ids, [1, 7, 7]);
//! let mut text = Vec::new();
//! tok.decode(&ids, &mut text);
//! assert_eq!(text, b"ab ab");
//! # Ok::<(), mim::Error>(())
//! ```

mod merge;
mod split;
mod table;
mod unicode;

use crate::error::{bail, Result};
use crate::metadata::{MetadataView, ValueRef};
use merge::{Merger, Part};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use table::{Merges, Seed, Table};

/// The most tokens or merges a vocabulary may have.
const MAX_TOKENS: usize = 1 << 24;

/// SentencePiece's mark for a space, U+2581.
const MARK: &str = "\u{2581}";

// The values of tokenizer.ggml.token_type that decoding tells apart.
const NORMAL: i64 = 1;
const UNKNOWN: i64 = 2;
const USER_DEFINED: i64 = 4;
const BYTE: i64 = 6;

/// A symbol that has not been looked up, or is not a token.
const NO_TOKEN: u32 = u32::MAX;

/// A tokenizer made from a file's metadata. It borrows the vocabulary's
/// strings, and can be shared between threads, each with an [`Encoder`].
#[derive(Debug)]
pub struct Tokenizer<'a> {
    /// Tells an encoder whose words it remembers.
    id: u64,
    tokens: Vec<&'a str>,
    /// The text each token stands for: `pieces[ends[i-1]..ends[i]]`.
    pieces: Vec<u8>,
    ends: Vec<u32>,
    bos: u32,
    eos: u32,
    add_bos: bool,
    seed: Seed,
    /// Tokens by their strings; for BPE by the bytes these stand for.
    ids: Table,
    kind: Kind,
}

#[derive(Debug)]
enum Kind {
    Spm(Spm),
    Bpe(Box<Bpe>),
}

#[derive(Debug)]
struct Spm {
    /// When a token is formed: the higher its score the lower this.
    ranks: Vec<u32>,
    /// The token of each byte that no token covers.
    bytes: Box<[u32; 256]>,
    add_space: bool,
    max_len: usize,
    /// No token has a mark after another character, so that a word that
    /// starts with a mark never merges with what is before it.
    by_word: bool,
}

#[derive(Debug)]
struct Bpe {
    /// A symbol is a token, or a number from the count of tokens up for a
    /// string that is none.
    merges: Merges,
    bytes: [u32; 256],
    /// The most digits of a word.
    digits: usize,
    /// A word that is a token is not split.
    whole_words: bool,
}

/// Working memory for [`Tokenizer::encode`], which also remembers the
/// tokens of recent words, as most text repeats its words. Once it has
/// grown to the longest word, encoding allocates nothing but the ids.
#[derive(Debug, Default)]
pub struct Encoder {
    owner: u64,
    words: Vec<Word>,
    buf: Vec<u8>,
    merger: Merger,
}

/// A remembered word: 128 bytes, the first half of which is enough for most.
#[derive(Clone, Copy, Debug)]
#[repr(align(64))]
struct Word {
    /// 0 when free.
    len: u8,
    count: u8,
    text: [u8; 26],
    ids: [u32; 25],
}

/// How many words are remembered, in 512 KiB.
const WORDS: usize = 1 << 12;

const NO_WORD: Word = Word {
    len: 0,
    count: 0,
    text: [0; 26],
    ids: [0; 25],
};

impl Encoder {
    /// An empty encoder.
    pub fn new() -> Encoder {
        Encoder::default()
    }

    /// Prepares for a text of the tokenizer `id`.
    fn start(&mut self, id: u64) {
        if self.owner != id {
            self.owner = id;
            self.words.clear();
            self.words.resize(WORDS, NO_WORD);
        }
    }

    /// Appends the ids of a word from memory, or from `make`.
    #[inline]
    fn word(
        &mut self,
        seed: Seed,
        w: &str,
        out: &mut Vec<u32>,
        make: impl FnOnce(&mut Self, &mut Vec<u32>),
    ) {
        let w = w.as_bytes();
        if w.len() > NO_WORD.text.len() {
            return make(self, out);
        }
        // A word is in one of two places, the more recent first.
        let at = (seed.bytes(w) as usize % WORDS) & !1;
        for i in [at, at + 1] {
            if let Some(m) = self.words.get(i) {
                if usize::from(m.len) == w.len() && m.text.get(..w.len()) == Some(w) {
                    out.extend_from_slice(m.ids.get(..m.count.into()).unwrap_or(&[]));
                    return;
                }
            }
        }
        let from = out.len();
        make(self, out);
        let ids = out.get(from..).unwrap_or(&[]);
        let mut new = NO_WORD;
        if let (Some(keep), Some(text)) =
            (new.ids.get_mut(..ids.len()), new.text.get_mut(..w.len()))
        {
            keep.copy_from_slice(ids);
            text.copy_from_slice(w);
            (new.len, new.count) = (w.len() as u8, ids.len() as u8);
            if let Some([first, second]) = self.words.get_mut(at..at + 2) {
                *second = std::mem::replace(first, new);
            }
        }
    }
}

/// GPT-2's printable character for a byte.
const fn byte_char(b: u8) -> u32 {
    match b {
        b'!'..=b'~' | 0xA1..=0xAC | 0xAE.. => b as u32,
        0..=b' ' => 256 + b as u32,
        0x7F..=0xA0 => 256 + 33 + (b as u32 - 0x7F),
        0xAD => 256 + 67,
    }
}

/// The byte a character stands for.
fn char_byte(c: char) -> Option<u8> {
    let b = match c as u32 {
        c @ 0..=255 => c,
        c @ 256..=288 => c - 256,
        c @ 289..=322 => c - 289 + 0x7F,
        323 => 0xAD,
        _ => return None,
    } as u8;
    (byte_char(b) == c as u32).then_some(b)
}

/// The byte of a token `<0xXX>`.
fn hex_byte(s: &str) -> Option<u8> {
    let (digits, _) = s.strip_prefix("<0x")?.split_once('>')?;
    let hex = matches!(digits.len(), 1 | 2) && digits.bytes().all(|b| b.is_ascii_hexdigit());
    u8::from_str_radix(digits, 16).ok().filter(|_| hex)
}

/// The rank of a score: the higher the score the lower, never `u32::MAX`.
fn score_rank(score: f32) -> u32 {
    if score.is_nan() {
        return u32::MAX - 1;
    }
    let bits = (score + 0.0).to_bits(); // -0 as 0
    let rising = if bits >> 31 == 1 {
        !bits
    } else {
        bits | 1 << 31
    };
    !rising
}

impl<'a> Tokenizer<'a> {
    /// Makes the tokenizer a file's metadata describes. A `bad-metadata`
    /// error says what is missing, wrong or not supported.
    pub fn new(md: &MetadataView<'a>) -> Result<Tokenizer<'a>> {
        let bpe = match md.get_str("tokenizer.ggml.model") {
            Some("llama") => false,
            Some("gpt2") => true,
            m => bail!(
                BadMetadata,
                "tokenizer model {:?} is not supported",
                m.unwrap_or("")
            ),
        };
        let strings = |key: &str| match md.get(key) {
            Some(ValueRef::Strings(s)) if !s.is_empty() && s.len() <= MAX_TOKENS => Ok(s),
            _ => bail!(BadMetadata, "{key} is missing or invalid"),
        };
        let flag = |key, default| match md.get(key) {
            Some(ValueRef::Bool(v)) => v,
            _ => default,
        };
        let tokens: Vec<&str> = strings("tokenizer.ggml.tokens")?.iter().collect();
        let n = tokens.len();
        let id = |key: &str, default: u32| {
            let v = match md.get(key) {
                Some(ValueRef::Int(v)) => u32::try_from(v).ok(),
                Some(ValueRef::Uint(v)) => u32::try_from(v).ok(),
                _ => Some(default),
            };
            v.filter(|v| (*v as usize) < n)
        };
        let special = |key: &str, default| match id(key, default) {
            Some(v) => Ok(v),
            None => bail!(BadMetadata, "{key} is not one of the {n} tokens"),
        };
        let bos = special("tokenizer.ggml.bos_token_id", 1)?;
        let eos = special("tokenizer.ggml.eos_token_id", 2)?;
        let types = match md.get("tokenizer.ggml.token_type") {
            Some(ValueRef::Ints(t)) if t.len() == n => Some(t),
            Some(ValueRef::Ints(t)) => {
                bail!(BadMetadata, "{} token types for {n} tokens", t.len())
            }
            _ => None,
        };
        let kind_of = |i| types.map_or(NORMAL, |t| t.int(i).unwrap_or(0));

        let seed = Seed::new();
        let mut ids = Table::new(n);
        let (kind, add_bos, pieces);
        if bpe {
            let pre = md.get_str("tokenizer.ggml.pre").unwrap_or("");
            let (digits, whole_words, bos_default) = match pre {
                "llama3" | "llama-v3" | "llama-bpe" => (3, true, true),
                // Llama 3's expression, which Phi 4 and others name so,
                // without its rule for a word that is a token.
                "dbrx" | "smaug-bpe" => (3, false, true),
                "qwen2" => (1, false, false),
                _ => bail!(BadMetadata, "BPE pre-tokenizer {pre:?} is not supported"),
            };
            add_bos = flag("tokenizer.ggml.add_bos_token", bos_default);
            let mut raw = Vec::new();
            for (i, s) in tokens.iter().enumerate() {
                if unmap(s, &mut raw) {
                    let h = seed.bytes(&raw);
                    if find_mapped(&ids, &tokens, h, &raw).is_none() {
                        ids.insert(h, i as u32);
                    }
                }
            }
            let list = strings("tokenizer.ggml.merges")?;
            let (merges, bytes) = read_merges(&tokens, &ids, seed, list)?;
            kind = Kind::Bpe(Box::new(Bpe {
                merges,
                bytes,
                digits,
                whole_words,
            }));
            pieces = Pieces::new(&tokens, |i, s, out| match kind_of(i) {
                NORMAL => {
                    for c in s.chars() {
                        match char_byte(c) {
                            Some(b) => out.push(b),
                            None => out.extend(c.encode_utf8(&mut [0; 4]).as_bytes()),
                        }
                    }
                }
                USER_DEFINED => out.extend(s.as_bytes()),
                _ => (),
            })?;
        } else {
            add_bos = flag("tokenizer.ggml.add_bos_token", true);
            let ranks = match md.get("tokenizer.ggml.scores") {
                Some(ValueRef::Floats(s)) if s.len() == n => {
                    s.floats().map(|v| score_rank(v as f32)).collect()
                }
                Some(ValueRef::Floats(s)) => {
                    bail!(BadMetadata, "{} scores for {n} tokens", s.len())
                }
                _ => vec![score_rank(0.0); n],
            };
            let unknown = id("tokenizer.ggml.unknown_token_id", 0);
            let mut bytes = Box::new([unknown.unwrap_or(NO_TOKEN); 256]);
            let (mut max_len, mut by_word) = (0, true);
            for (i, s) in tokens.iter().enumerate() {
                let h = seed.bytes(s.as_bytes());
                if find(&ids, &tokens, h, s.as_bytes()).is_none() {
                    ids.insert(h, i as u32);
                }
                max_len = max_len.max(s.len());
                by_word &= !s.trim_start_matches(MARK).contains(MARK);
                if kind_of(i) == BYTE {
                    if let Some(slot) = hex_byte(s).and_then(|b| bytes.get_mut(usize::from(b))) {
                        *slot = i as u32;
                    }
                }
            }
            if bytes.contains(&NO_TOKEN) {
                bail!(
                    BadMetadata,
                    "the unknown token is not one of the {n} tokens"
                );
            }
            kind = Kind::Spm(Spm {
                ranks,
                bytes,
                add_space: flag("tokenizer.ggml.add_space_prefix", true),
                max_len,
                by_word,
            });
            pieces = Pieces::new(&tokens, |i, s, out| match kind_of(i) {
                NORMAL | USER_DEFINED => {
                    for (i, part) in s.split(MARK).enumerate() {
                        if i > 0 {
                            out.push(b' ');
                        }
                        out.extend(part.as_bytes());
                    }
                }
                UNKNOWN => out.extend("\u{2585}".as_bytes()), // as llama.cpp prints it
                BYTE => out.extend(hex_byte(s)),
                _ => (),
            })?;
        }
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Ok(Tokenizer {
            id: NEXT.fetch_add(1, Ordering::Relaxed),
            tokens,
            pieces: pieces.bytes,
            ends: pieces.ends,
            bos,
            eos,
            add_bos,
            seed,
            ids,
            kind,
        })
    }

    /// Number of tokens.
    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    /// The beginning-of-sequence token.
    pub fn bos(&self) -> u32 {
        self.bos
    }

    /// The end-of-sequence token.
    pub fn eos(&self) -> u32 {
        self.eos
    }

    /// A token as the vocabulary spells it.
    pub fn token(&self, id: u32) -> Option<&'a str> {
        self.tokens.get(id as usize).copied()
    }

    /// The bytes a token stands for in decoded text, which may be part of a
    /// character. Control tokens, and ids that are no token, have none.
    pub fn piece(&self, id: u32) -> &[u8] {
        let i = id as usize;
        let end = self.ends.get(i).map_or(0, |e| *e as usize);
        let start = match i.checked_sub(1) {
            Some(before) => self.ends.get(before).map_or(0, |e| *e as usize),
            None => 0,
        };
        self.pieces.get(start..end).unwrap_or(&[])
    }

    /// Appends the text of `ids` to `out`, without the space that encoding
    /// adds in front. It is bytes, since ids can end inside a character.
    pub fn decode(&self, ids: &[u32], out: &mut Vec<u8>) {
        let mut strip = matches!(&self.kind, Kind::Spm(s) if s.add_space);
        for id in ids {
            let mut piece = self.piece(*id);
            if strip && !piece.is_empty() {
                strip = false;
                piece = piece.strip_prefix(b" ").unwrap_or(piece);
            }
            out.extend_from_slice(piece);
        }
    }

    /// Appends the tokens of `text` to `out`, after the
    /// beginning-of-sequence token if `bos` is set and the model wants one.
    /// Special tokens written in the text are read as plain text. The only
    /// error is a text of 1 GiB or more.
    pub fn encode(
        &self,
        text: &str,
        bos: bool,
        encoder: &mut Encoder,
        out: &mut Vec<u32>,
    ) -> Result<()> {
        // Three times this, for the marks, is within 32 bits.
        if text.len() >= 1 << 30 {
            bail!(Overflow, "a text of {} bytes is too long", text.len());
        }
        if bos && self.add_bos {
            out.push(self.bos);
        }
        encoder.start(self.id);
        match &self.kind {
            Kind::Bpe(bpe) => {
                let mut pos = 0;
                while let Some(rest @ 1..) = text.len().checked_sub(pos) {
                    let end = split::word_end(text, pos, bpe.digits);
                    let word = text.get(pos..end).unwrap_or("");
                    encoder.word(self.seed, word, out, |e, out| self.bpe(bpe, word, e, out));
                    pos = end.max(pos + 1).min(pos + rest);
                }
            }
            Kind::Spm(spm) => {
                let mut rest = text;
                if spm.add_space && !text.is_empty() {
                    let (word, after) = rest.split_at(first_word(rest, spm));
                    encoder.buf.clear();
                    encoder.buf.extend(MARK.as_bytes());
                    self.spm(spm, word, encoder, out);
                    rest = after;
                }
                while !rest.is_empty() {
                    let (word, after) = rest.split_at(first_word(rest, spm));
                    encoder.word(self.seed, word, out, |e, out| {
                        e.buf.clear();
                        self.spm(spm, word, e, out);
                    });
                    rest = after;
                }
            }
        }
        Ok(())
    }

    /// Appends the tokens of a word of byte-level BPE.
    fn bpe(&self, bpe: &Bpe, word: &str, e: &mut Encoder, out: &mut Vec<u32>) {
        let word = word.as_bytes();
        if bpe.whole_words {
            let hash = self.seed.bytes(word);
            if let Some(id) = find_mapped(&self.ids, &self.tokens, hash, word) {
                out.push(id);
                return;
            }
        }
        let parts = &mut e.merger.parts;
        parts.clear();
        parts.extend(word.iter().zip(0..).map(|(b, start)| Part {
            start,
            end: start + 1,
            sym: bpe.bytes.get(usize::from(*b)).copied().unwrap_or(NO_TOKEN),
        }));
        e.merger.run(|l, r| {
            let m = bpe.merges.get(self.seed, l.sym, r.sym)?;
            Some((m.rank, m.out))
        });
        let n = self.tokens.len();
        for p in &e.merger.parts {
            if (p.sym as usize) < n {
                out.push(p.sym);
                continue;
            }
            // Not a token: llama.cpp looks up each byte of the mapped text
            // on its own and drops those it does not find, which leaves the
            // ASCII characters that stand for themselves.
            let span = word.get(p.start as usize..p.end as usize).unwrap_or(&[]);
            for b in span.iter().filter(|b| b.is_ascii_graphic()) {
                let id = bpe.bytes.get(usize::from(*b));
                out.extend(id.filter(|id| (**id as usize) < n));
            }
        }
    }

    /// Appends the tokens of `word` after what `e.buf` holds.
    fn spm(&self, spm: &Spm, word: &str, e: &mut Encoder, out: &mut Vec<u32>) {
        for (i, part) in word.split(' ').enumerate() {
            if i > 0 {
                e.buf.extend(MARK.as_bytes());
            }
            e.buf.extend(part.as_bytes());
        }
        let buf = &e.buf;
        let parts = &mut e.merger.parts;
        parts.clear();
        for (b, i) in buf.iter().zip(0..) {
            // A character starts at each byte that does not continue one.
            match parts.last_mut() {
                Some(p) if b & 0xC0 == 0x80 => p.end = i + 1,
                _ => parts.push(Part {
                    start: i,
                    end: i + 1,
                    sym: NO_TOKEN,
                }),
            }
        }
        let token = |start: u32, end: u32| {
            let s = buf.get(start as usize..end as usize)?;
            if s.len() > spm.max_len {
                return None;
            }
            find(&self.ids, &self.tokens, self.seed.bytes(s), s)
        };
        e.merger.run(|l, r| {
            let id = token(l.start, r.end)?;
            Some((*spm.ranks.get(id as usize)?, id))
        });
        for p in &e.merger.parts {
            let sym = match p.sym {
                NO_TOKEN => token(p.start, p.end),
                sym => Some(sym),
            };
            match sym {
                Some(id) => out.push(id),
                None => {
                    let span = buf.get(p.start as usize..p.end as usize).unwrap_or(&[]);
                    out.extend(span.iter().filter_map(|b| spm.bytes.get(usize::from(*b))));
                }
            }
        }
    }
}

/// The length of the first word of `text`, which is not empty: its leading
/// marks and spaces, and what follows up to the next.
#[inline]
fn first_word(text: &str, spm: &Spm) -> usize {
    if !spm.by_word {
        return text.len();
    }
    let b = text.as_bytes();
    let mark = MARK.as_bytes();
    let mut leading = true;
    let mut i = 0;
    while let Some(c) = b.get(i) {
        let len = match *c {
            b' ' => 1,
            0xE2 if b.get(i..i + mark.len()) == Some(mark) => mark.len(),
            _ => {
                leading = false;
                i += 1;
                continue;
            }
        };
        if !leading {
            break;
        }
        i += len;
    }
    i
}

/// The token spelled `s`.
#[inline]
fn find(ids: &Table, tokens: &[&str], hash: u64, s: &[u8]) -> Option<u32> {
    ids.find(hash, |i| {
        tokens.get(i as usize).map(|t| t.as_bytes()) == Some(s)
    })
}

/// The token whose characters stand for the bytes `raw`.
#[inline]
fn find_mapped(ids: &Table, tokens: &[&str], hash: u64, raw: &[u8]) -> Option<u32> {
    ids.find(hash, |i| {
        let t = tokens.get(i as usize).copied().unwrap_or("");
        let mut bytes = raw.iter();
        t.chars().all(|c| char_byte(c).as_ref() == bytes.next()) && bytes.next().is_none()
    })
}

/// Writes the bytes the characters of `s` stand for, if each has one.
fn unmap(s: &str, raw: &mut Vec<u8>) -> bool {
    raw.clear();
    s.chars().all(|c| {
        let b = char_byte(c);
        raw.extend(b);
        b.is_some()
    })
}

/// Reads the merges, "left right" in order of rank, and gives them with
/// the symbol of each byte.
fn read_merges(
    tokens: &[&str],
    ids: &Table,
    seed: Seed,
    list: crate::metadata::Strs<'_>,
) -> Result<(Merges, [u32; 256])> {
    let mut merges = Merges::new(list.len());
    // The strings that are no token are numbered from here. There are at
    // most 256, and three for each merge.
    let first = tokens.len() as u32;
    let mut others: HashMap<Vec<u8>, u32> = HashMap::new();
    let mut symbol = |raw: &[u8]| -> u32 {
        if let Some(id) = find_mapped(ids, tokens, seed.bytes(raw), raw) {
            return id;
        }
        if let Some(sym) = others.get(raw) {
            return *sym;
        }
        let sym = first + others.len() as u32;
        others.insert(raw.to_vec(), sym);
        sym
    };
    let mut bytes = [0; 256];
    for (b, sym) in (0..=255u8).zip(&mut bytes) {
        *sym = symbol(&[b]);
    }
    let (mut left, mut right) = (Vec::new(), Vec::new());
    for (m, rank) in list.iter().zip(0u32..) {
        // At the first space after the first byte, as in llama.cpp.
        let at = m.bytes().skip(1).position(|b| b == b' ');
        let Some((l, r)) = at.and_then(|i| Some((m.get(..i + 1)?, m.get(i + 2..)?))) else {
            bail!(BadMetadata, "merge {rank} {m:?} has no space");
        };
        // A side that is empty or has a character that stands for no byte
        // is never met.
        if !unmap(l, &mut left) || !unmap(r, &mut right) || right.is_empty() {
            continue;
        }
        let (l, r) = (symbol(&left), symbol(&right));
        left.append(&mut right);
        merges.insert(seed, l, r, rank, symbol(&left));
    }
    Ok((merges, bytes))
}

/// The text of every token, one after another.
struct Pieces {
    bytes: Vec<u8>,
    ends: Vec<u32>,
}

impl Pieces {
    fn new(tokens: &[&str], write: impl Fn(usize, &str, &mut Vec<u8>)) -> Result<Pieces> {
        let mut p = Pieces {
            bytes: Vec::new(),
            ends: Vec::with_capacity(tokens.len()),
        };
        for (i, s) in tokens.iter().enumerate() {
            write(i, s, &mut p.bytes);
            match u32::try_from(p.bytes.len()) {
                Ok(end) => p.ends.push(end),
                Err(_) => bail!(BadMetadata, "the tokens are longer than 4 GiB"),
            }
        }
        p.bytes.shrink_to_fit();
        Ok(p)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::indexing_slicing)]
mod tests {
    use super::*;

    /// The words as Go's TestSplit has them.
    #[test]
    fn splits_words() {
        for (text, digits, want) in [
            ("Hello world", 3, &["Hello", " world"][..]),
            (
                "I'm here, they'RE",
                3,
                &["I", "'m", " here", ",", " they", "'RE"],
            ),
            ("1234567 x", 3, &["123", "456", "7", " x"]),
            ("1234567 x", 1, &["1", "2", "3", "4", "5", "6", "7", " x"]),
            ("a  b", 3, &["a", " ", " b"]),
            ("a   ", 3, &["a", "   "]),
            ("x\n\n  y", 3, &["x", "\n\n", " ", " y"]),
            ("f(x) += 1;\n", 3, &["f", "(x", ")", " +=", " ", "1", ";\n"]),
            ("café 日本", 3, &["café", " 日本"]),
            (" 😀!", 3, &[" 😀!"]),
            ("a \u{A0}\u{3000}b'", 3, &["a", " \u{A0}", "\u{3000}b", "'"]),
        ] {
            let (mut got, mut pos) = (vec![], 0);
            while pos < text.len() {
                let end = split::word_end(text, pos, digits);
                assert!(end > pos);
                got.push(&text[pos..end]);
                pos = end;
            }
            assert_eq!(got, want, "{text:?}");
        }
    }

    /// The classes of all characters: tokenizer/unicode_test.go has the
    /// same digest of Go's.
    #[test]
    fn classes_are_those_of_unicode_15() {
        let all: Vec<u8> = (0..=0x10FFFF)
            .map(|c| char::from_u32(c).map_or(split::OTHER, split::class))
            .collect();
        let sum = crate::Sha256::digest(&all);
        let hex: String = sum.iter().map(|b| format!("{b:02x}")).collect();
        assert_eq!(
            hex,
            "e4cd6671ceba047f4d99fd3acc6a7c9d4395ffd373f11295628c80d136a38d16"
        );
    }

    #[test]
    fn bytes_have_their_characters() {
        let mut seen = std::collections::HashSet::new();
        for b in 0..=255 {
            let c = char::from_u32(byte_char(b)).unwrap();
            assert!(seen.insert(c));
            assert_eq!(char_byte(c), Some(b));
        }
        let all = (0..0x400).filter_map(char::from_u32);
        assert_eq!(all.filter(|c| char_byte(*c).is_some()).count(), 256);
        assert_eq!(char_byte('Ġ'), Some(b' '));
        for (s, want) in [
            ("<0x41>", Some(0x41)),
            ("<0xfF>", Some(0xFF)),
            ("<0x+1>", None),
            ("<0x>", None),
            ("<0x123>", None),
            ("A", None),
        ] {
            assert_eq!(hex_byte(s), want, "{s}");
        }
        let scores = [
            f32::INFINITY,
            2.0,
            1e-40,
            0.0,
            -1e-40,
            -3.0,
            f32::NEG_INFINITY,
        ];
        assert!(scores
            .windows(2)
            .all(|w| score_rank(w[0]) < score_rank(w[1])));
        assert_eq!(score_rank(0.0), score_rank(-0.0));
        assert!(score_rank(f32::NAN) < u32::MAX);
    }
}
