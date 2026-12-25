//! The tokenizers against llama.cpp's ids, recorded in the expected.json of
//! the GGUF test models, and against Go's on random texts:
//! tokenizer/digest_test.go makes the same texts.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use common::Json;
use mim::metadata::{Metadata, Value};
use mim::tokenizer::{Encoder, Tokenizer};
use mim::{Code, File, MetadataView, Sha256};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/");

struct Rand(u64);

impl Rand {
    fn next(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 20) % n as u64) as usize
    }
}

/// As strings.ToValidUTF8(s, "?") in Go: a run of invalid bytes is one "?".
fn valid(b: &[u8]) -> String {
    let mut s = String::new();
    let mut bad = false;
    for c in b.utf8_chunks() {
        if !c.valid().is_empty() {
            bad = false;
            s.push_str(c.valid());
        }
        if !c.invalid().is_empty() && !bad {
            bad = true;
            s.push('?');
        }
    }
    s
}

/// As digestBlocks in Go.
const BLOCKS: [(u32, u32); 16] = [
    (0x80, 0x378),
    (0x3a3, 0x530),
    (0x600, 0x70e),
    (0x898, 0x984),
    (0x1000, 0x10c6),
    (0x2000, 0x2065),
    (0x2100, 0x218c),
    (0x2460, 0x2b74),
    (0x3041, 0x3097),
    (0x3220, 0xa48d),
    (0xac00, 0xd7a4),
    (0xe000, 0xfa6e),
    (0xff01, 0xffbf),
    (0x10137, 0x1018f),
    (0x1d7ce, 0x1da8c),
    (0x1f300, 0x1f6d8),
];

/// As digestText in Go.
fn text(r: &mut Rand, tok: &Tokenizer<'_>, n: usize) -> String {
    let spaces = [
        " ", "  ", "\n", "\r\n", "\t", "\u{a0}", "\u{3000}", "\u{2581}", " \n ", "'s", "'LL", "'Ve",
    ];
    let mut s = String::new();
    for _ in 0..n {
        match r.next(8) {
            0 | 1 => s += &valid(tok.piece(r.next(tok.vocab_size()) as u32)),
            2 | 3 => s.push(b"abcd12's. A"[r.next(11)].into()),
            4 => s.push((b' ' + r.next(95) as u8).into()),
            5 => s += spaces[r.next(spaces.len())],
            _ => {
                let (from, to) = BLOCKS[r.next(BLOCKS.len())];
                s.push(char::from_u32(from + r.next((to - from) as usize) as u32).unwrap());
            }
        }
    }
    s
}

#[test]
fn ids_are_those_of_go() {
    let list = std::fs::read_to_string(format!("{ROOT}tokenizer/digests.txt")).unwrap();
    assert!(list.lines().count() >= 10);
    // One encoder for all, so that it must tell their words apart.
    let mut encoder = Encoder::new();
    for line in list.lines() {
        let (name, want) = line.split_once(' ').unwrap();
        let bytes = mim::read(format!("{ROOT}tokenizer/{name}.mim")).unwrap();
        let file = File::parse(&bytes).unwrap();
        let tok = Tokenizer::new(&file.metadata().unwrap()).unwrap();
        let mut h = Sha256::new();
        let mut r = Rand(0x2545_F491_4F6C_DD1D);
        let (mut ids, mut back) = (vec![], vec![]);
        for i in 0..1000 {
            let mut n = 1 + r.next(40);
            if i % 100 == 99 {
                n = 3000;
            }
            let mut s = text(&mut r, &tok, n);
            if i % 100 == 98 {
                s = s.split_whitespace().collect::<String>().repeat(20);
            }
            ids.clear();
            tok.encode(&s, i % 2 == 0, &mut encoder, &mut ids).unwrap();
            for id in &ids {
                assert!((*id as usize) < tok.vocab_size());
                h.update(&id.to_le_bytes());
            }
            h.update(&(ids.len() as u32).to_le_bytes());
            back.clear();
            tok.decode(&ids, &mut back);
            h.update(&back);
        }
        assert_eq!(common::hex(&h.finish()[..8]), want, "{name}");
    }
}

#[test]
fn ids_are_those_of_llama_cpp() {
    let (mut texts, mut encoder) = (0, Encoder::new());
    for name in ["llama", "phi3", "gemma2", "gemma3", "qwen2", "qwen3"] {
        let j = std::fs::read_to_string(format!("{ROOT}{name}/expected.json")).unwrap();
        let j = Json::parse(&j);
        let bytes = mim::read(format!("{ROOT}tokenizer/{name}.mim")).unwrap();
        let file = File::parse(&bytes).unwrap();
        let tok = Tokenizer::new(&file.metadata().unwrap()).unwrap();
        assert_eq!(tok.vocab_size() as u64, j.get("vocab").u64());
        for case in j.get("tokenize").arr() {
            let s = case.get("text").str();
            let mut ids = vec![];
            tok.encode(s, true, &mut encoder, &mut ids).unwrap();
            let want: Vec<u32> = case
                .get("ids")
                .arr()
                .iter()
                .map(|v| v.u64() as u32)
                .collect();
            assert_eq!(ids, want, "{name}: {s:?}");
            let mut back = vec![];
            tok.decode(&ids, &mut back);
            assert_eq!(back, s.as_bytes(), "{name}");
            texts += 1;
        }
    }
    assert!(texts > 20, "only {texts} texts");
}

fn strings(s: &str) -> Value {
    Value::Strings(s.split(' ').map(String::from).collect())
}

/// Metadata with a small vocabulary.
fn small(model: &str) -> Metadata {
    let mut md = Metadata::new();
    md.insert("tokenizer.ggml.model", Value::String(model.into()));
    md.insert("tokenizer.ggml.pre", Value::String("qwen2".into()));
    md.insert("tokenizer.ggml.tokens", strings("a b ab c"));
    md.insert(
        "tokenizer.ggml.merges",
        Value::Strings(vec!["a b".into(), "b c".into()]),
    );
    md
}

fn refused(md: &Metadata) -> bool {
    let bytes = md.encode().unwrap();
    let view = MetadataView::parse(&bytes).unwrap();
    match Tokenizer::new(&view) {
        Ok(_) => false,
        Err(e) => {
            assert_eq!(e.code(), Code::BadMetadata);
            true
        }
    }
}

#[test]
fn bad_vocabularies_are_refused() {
    for model in ["llama", "gpt2"] {
        assert!(!refused(&small(model)));
        for (key, value) in [
            ("model", Value::String("t5".into())),
            ("tokens", Value::Strings(vec![])),
            ("tokens", Value::Ints(vec![1])),
            ("token_type", Value::Ints(vec![1])),
            ("bos_token_id", Value::Int(4)),
            ("eos_token_id", Value::Int(-1)),
            ("eos_token_id", Value::Uint(1 << 32)),
        ] {
            let mut md = small(model);
            md.insert(format!("tokenizer.ggml.{key}"), value);
            assert!(refused(&md), "{model}: {key}");
        }
    }
    for (model, key, value) in [
        ("llama", "scores", Value::Floats(vec![0.0])),
        ("llama", "unknown_token_id", Value::Int(9)),
        ("gpt2", "pre", Value::String("gpt-4o".into())),
        ("gpt2", "merges", strings("ab")),
        ("gpt2", "merges", strings("")),
        ("gpt2", "merges", Value::Strings(vec![])),
    ] {
        let mut md = small(model);
        md.insert(format!("tokenizer.ggml.{key}"), value);
        assert!(refused(&md), "{model}: {key}");
    }
}

/// Random vocabularies, nonsense included: every id is a token, and nothing
/// panics.
#[test]
fn random_vocabularies_do_no_harm() {
    let mut r = Rand(0x9E37_79B9_7F4A_7C15);
    let bits = [
        "a", "b", "é", "Ġ", "\u{2581}", "<0x4", ">", "1", " ", "", "'", "日", "\u{100}",
    ];
    let mut made = 0;
    let mut encoder = Encoder::new();
    for round in 0..3000 {
        let mut string = |most: usize| -> String {
            (0..r.next(most + 1))
                .map(|_| bits[r.next(bits.len())])
                .collect()
        };
        let tokens: Vec<String> = (0..12).map(|_| string(3)).collect();
        let merges = (0..6).map(|_| format!("{} {}", string(2), string(2)));
        let merges = Value::Strings(merges.collect());
        let texts: Vec<String> = [3, 10, 200].map(&mut string).to_vec();
        let mut md = small(["llama", "gpt2"][round % 2]);
        let pre = ["qwen2", "llama3", "dbrx"][r.next(3)];
        md.insert("tokenizer.ggml.pre", Value::String(pre.into()));
        md.insert("tokenizer.ggml.tokens", Value::Strings(tokens));
        md.insert("tokenizer.ggml.merges", merges);
        let types = (0..12).map(|_| r.next(8) as i64).collect();
        md.insert("tokenizer.ggml.token_type", Value::Ints(types));
        let odd = [0.0, -0.0, 1.0, f64::NAN, f64::INFINITY, -1.5];
        let scores = (0..12).map(|_| odd[r.next(6)]).collect();
        md.insert("tokenizer.ggml.scores", Value::Floats(scores));
        let bytes = md.encode().unwrap();
        let Ok(tok) = Tokenizer::new(&MetadataView::parse(&bytes).unwrap()) else {
            continue;
        };
        made += 1;
        for s in &texts {
            let (mut once, mut twice) = (vec![], vec![]);
            tok.encode(s, true, &mut encoder, &mut once).unwrap();
            tok.encode(s, true, &mut encoder, &mut twice).unwrap();
            assert_eq!(once, twice, "a remembered word differs");
            assert!(once.iter().all(|id| (*id as usize) < tok.vocab_size()));
            tok.decode(&once, &mut vec![]);
        }
        let mut out = vec![];
        tok.decode(&[u32::MAX, 12, 1 << 30], &mut out);
        assert!(out.is_empty() && tok.token(12).is_none());
    }
    assert!(made > 1500, "only {made} were made");
}

/// One tokenizer, many threads.
#[test]
fn threads_share_a_tokenizer() {
    let bytes = mim::read(format!("{ROOT}tokenizer/llama.mim")).unwrap();
    let file = File::parse(&bytes).unwrap();
    let tok = Tokenizer::new(&file.metadata().unwrap()).unwrap();
    let run = || {
        let (mut r, mut e, mut ids) = (Rand(7), Encoder::new(), vec![]);
        for _ in 0..200 {
            let s = text(&mut r, &tok, 30);
            tok.encode(&s, false, &mut e, &mut ids).unwrap();
        }
        ids
    };
    let want = run();
    std::thread::scope(|s| {
        let all: Vec<_> = (0..4).map(|_| s.spawn(run)).collect();
        for t in all {
            assert_eq!(t.join().unwrap(), want);
        }
    });
}
