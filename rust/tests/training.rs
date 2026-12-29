//! The training section: round trips, the rules of spec/training.md, the
//! compatibility corpus and broken input.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use common::{hex, Json};
use mim::training::{HyperBuf, ParamBuf};
use mim::{Code, DType, File, SectionKind, Training, TrainingBuf, TrainingScratch, Writer};
use std::path::PathBuf;

fn pair(a: &str, b: &str) -> (String, String) {
    (a.into(), b.into())
}

/// The state of an optimizer.
fn sample() -> TrainingBuf {
    let hyper = |name: &str, group, value| HyperBuf {
        name: name.into(),
        group,
        value,
    };
    let param = |t: &str, group| ParamBuf {
        tensor: t.into(),
        group,
        states: vec![pair("m", &format!("{t}@m")), pair("v", &format!("{t}@v"))],
    };
    TrainingBuf {
        optimizer: "adamw".into(),
        counters: vec![("step".into(), 1200), ("epoch".into(), 3)],
        hypers: vec![
            hyper("lr", 0, 3e-4),
            hyper("beta1", 0, 0.9),
            hyper("beta2", 0, 0.999),
            hyper("eps", 0, 1e-8),
            hyper("weight_decay", 0, 0.1),
            hyper("weight_decay", 1, 0.0),
        ],
        params: vec![param("layer.1.w", 0), param("bias", 1)],
        extras: vec![pair("rng", "train.rng")],
    }
}

fn file_with(section: Option<&[u8]>) -> Vec<u8> {
    let zeros = [0u8; 32];
    let mut w = Writer::new();
    for (name, dt, shape, n) in [
        ("layer.1.w", DType::F32, &[2u64, 3][..], 24),
        ("layer.1.w@m", DType::F32, &[2, 3], 24),
        ("layer.1.w@v", DType::F32, &[2, 3], 24),
        ("bias", DType::F32, &[3], 12),
        ("bias@m", DType::F32, &[3], 12),
        ("bias@v", DType::F32, &[3], 12),
        ("train.rng", DType::U8, &[32], 32),
    ] {
        w.add_tensor(name, dt, shape, &zeros[..n]).unwrap();
    }
    if let Some(b) = section {
        w.add_section(SectionKind::TRAINING, false, b).unwrap();
    }
    w.to_vec().unwrap()
}

fn code(b: &[u8]) -> Option<Code> {
    Training::parse(b).err().map(|e| e.code())
}

#[test]
fn round_trip() {
    let want = sample();
    let section = want.encode().unwrap();
    let bytes = file_with(Some(&section));
    let t = File::parse(&bytes).unwrap().training().unwrap().unwrap();
    assert_eq!(t.to_buf(), want);
    assert_eq!(t.optimizer(), "adamw");
    assert_eq!(t.counter("step"), Some(1200));
    assert_eq!(t.counter("tokens"), None);
    assert_eq!(t.hyper("weight_decay", 1), Some(0.0));
    assert_eq!(t.hyper("lr", 1), None);
    assert_eq!(t.params().next().unwrap().state("v"), Some("layer.1.w@v"));
    assert_eq!(t.extra("rng"), Some("train.rng"));

    // A file without the section has no training state.
    let bytes = file_with(None);
    assert!(File::parse(&bytes).unwrap().training().unwrap().is_none());
    // Empty state is valid.
    let empty = TrainingBuf::default().encode().unwrap();
    assert_eq!(
        Training::parse(&empty).unwrap().to_buf(),
        TrainingBuf::default()
    );
}

#[test]
fn encode_refuses_invalid_state() {
    type Edit = fn(&mut TrainingBuf);
    let cases: &[(&str, Edit)] = &[
        ("empty counter", |t| t.counters[0].0.clear()),
        ("counter twice", |t| t.counters[1].0 = "step".into()),
        ("empty hyper", |t| t.hypers[0].name.clear()),
        ("hyper twice", |t| t.hypers[5].group = 0),
        ("empty parameter", |t| t.params[0].tensor.clear()),
        ("parameter twice", |t| {
            t.params[1].tensor = "layer.1.w".into()
        }),
        ("slot twice", |t| t.params[0].states[1].0 = "m".into()),
        ("empty slot", |t| t.params[0].states[1].0.clear()),
        ("state is parameter", |t| {
            t.params[0].states[0].1 = "bias".into()
        }),
        ("state shared", |t| {
            t.params[1].states[0].1 = "layer.1.w@m".into()
        }),
        ("extra twice", |t| t.extras.push(pair("rng", "x"))),
        ("extra is state", |t| t.extras[0].1 = "bias@v".into()),
        ("empty extra", |t| t.extras[0].0.clear()),
        ("long name", |t| t.optimizer = "x".repeat(4097)),
    ];
    for (name, edit) in cases {
        let mut t = sample();
        edit(&mut t);
        let e = t.encode().unwrap_err();
        assert_eq!(e.code(), Code::BadTraining, "{name}");
    }
}

fn table(b: &[u8], i: usize) -> usize {
    u64::from_le_bytes(b[16 + 16 * i..][..8].try_into().unwrap()) as usize
}

#[test]
fn damaged_sections_are_rejected() {
    let base = sample().encode().unwrap();
    let (strings, counters, params) = (table(&base, 1), table(&base, 2), table(&base, 4));
    let set = |at: usize, v: &[u8]| {
        let mut b = base.clone();
        b[at..at + v.len()].copy_from_slice(v);
        b
    };
    let cases = [
        ("short", base[..127].to_vec()),
        ("magic", set(3, b"X")),
        ("major", set(4, &[1, 0])),
        ("reserved", set(12, &[1])),
        (
            "misaligned",
            set(16 + 16 * 2, &(counters as u64 + 4).to_le_bytes()),
        ),
        ("outside", set(24 + 16 * 5, &(1u64 << 20).to_le_bytes())),
        (
            "too many rows",
            set(24 + 16, &((1u64 << 28) + 1).to_le_bytes()),
        ),
        ("no strings", set(24 + 16, &[0; 8])),
        ("string 0", set(strings + 4, &[1])),
        ("string outside", set(strings + 12, &[0xff; 4])),
        ("string index", set(8, &1000u32.to_le_bytes())),
        ("bad UTF-8", set(table(&base, 0), &[0xff])),
        ("state run gap", set(params + 16 + 8, &[3])),
        ("orphan state", set(params + 16 + 12, &[1])),
        ("states overflow", set(params + 16 + 12, &[0xff; 4])),
        ("counter reserved", set(counters + 4, &[1])),
    ];
    for (name, b) in &cases {
        assert_eq!(code(b), Some(Code::BadTraining), "{name}");
    }
    // A tensor the file lacks.
    let mut t = sample();
    t.extras[0].1 = "missing".into();
    let bytes = file_with(Some(&t.encode().unwrap()));
    let e = File::parse(&bytes).unwrap().training().unwrap_err();
    assert_eq!(e.code(), Code::BadTraining);
}

/// Names are compared by their bytes: a repeat is found when the two rows
/// refer to different strings of the table.
#[test]
fn repeated_strings_are_the_same_name() {
    let mut t = sample();
    t.counters[1].0 = "stop".into(); // the bytes of "step" but one
    let mut b = t.encode().unwrap();
    assert_eq!(code(&b), None);
    let at = b.windows(4).position(|w| w == b"stop").unwrap();
    b[at + 2] = b'e';
    assert_eq!(code(&b), Some(Code::BadTraining));
    // Strings that repeat but name different things are fine.
    let mut t = sample();
    t.counters[1].0 = "n".into(); // a string of its own
    let mut b = t.encode().unwrap();
    let at = b.windows(5).position(|w| w == b"stepn").unwrap() + 4;
    b[at] = b'v'; // now also a slot
    assert_eq!(code(&b), None);
}

#[test]
fn damaged_sections_do_no_harm() {
    let good = sample().encode().unwrap();
    let mut scratch = TrainingScratch::new();
    let mut accepted = 0;
    let mut check = |b: &[u8]| match Training::parse_with(b, &mut scratch) {
        Ok(t) => {
            let again = t.to_buf().encode().unwrap();
            assert_eq!(
                format!("{:?}", Training::parse(&again).unwrap().to_buf()),
                format!("{:?}", t.to_buf())
            );
            accepted += 1;
        }
        Err(e) => assert_eq!(e.code(), Code::BadTraining),
    };
    // An input that a fuzzer kept.
    check(include_bytes!(
        "../../testdata/training/found-by-fuzzing.bin"
    ));
    for n in 0..good.len() {
        check(&good[..n]);
        for v in [0, 1, 0x7f, 0x80, 0xff, good[n] ^ 1, good[n].wrapping_add(1)] {
            let mut b = good.clone();
            b[n] = v;
            check(&b);
        }
    }
    let (times, other) = common::fuzz();
    let mut x = 0x9e37_79b9_7f4a_7c15u64 ^ other;
    let mut next = || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x
    };
    for _ in 0..40_000 * times {
        let mut b = good.clone();
        for _ in 0..1 + next() % 4 {
            let r = next();
            let i = (r >> 16) as usize % (b.len() / 4) * 4;
            let v = match r % 3 {
                0 => next() as u32,
                1 => (next() % 20) as u32,
                _ => 1 << (next() % 32),
            };
            b[i..i + 4].copy_from_slice(&v.to_le_bytes());
        }
        check(&b);
    }
    assert!(accepted > 0);
}

/// Many strings over the same pool bytes must not take quadratic time.
#[test]
fn shared_strings_cannot_hang_the_reader() {
    let t = TrainingBuf {
        optimizer: "x".repeat(4096),
        counters: (0..100_000).map(|i| (format!("{i}"), i)).collect(),
        ..TrainingBuf::default()
    };
    let mut b = t.encode().unwrap();
    assert_eq!(code(&b), None);
    let strings = table(&b, 1);
    for i in 2..100_000 {
        b[strings + 8 * i..][..4].fill(0);
        b[strings + 8 * i + 4..][..4].copy_from_slice(&4096u32.to_le_bytes());
    }
    assert_eq!(code(&b), Some(Code::BadTraining));
}

#[test]
fn compatibility_corpus() {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../testdata/compat/0.2-0.1");
    let want = std::fs::read_to_string(dir.join("training.expected.json")).unwrap();
    let want = Json::parse(&want);
    let want = want.get("training");
    let bytes = mim::read(dir.join("training.mim")).unwrap();
    let f = File::parse(&bytes).unwrap();
    let t = f.training().unwrap().unwrap();

    assert_eq!(t.optimizer(), want.get("optimizer").str());
    let rows = want.get("counters").arr();
    assert_eq!(t.counters().len(), rows.len());
    for (c, w) in t.counters().zip(rows) {
        assert_eq!(
            (c.name, c.value),
            (w.get("name").str(), w.get("value").u64())
        );
    }
    let rows = want.get("hyperparameters").arr();
    assert_eq!(t.hypers().len(), rows.len());
    for (h, w) in t.hypers().zip(rows) {
        assert_eq!(h.name, w.get("name").str());
        assert_eq!(u64::from(h.group), w.get("group").u64());
        assert_eq!(hex(&h.value.to_le_bytes()), w.get("value").str());
    }
    let rows = want.get("parameters").arr();
    assert_eq!(t.params().len(), rows.len());
    for (p, w) in t.params().zip(rows) {
        assert_eq!(p.tensor, w.get("tensor").str());
        assert_eq!(u64::from(p.group), w.get("group").u64());
        let states = w.get("states").arr();
        assert_eq!(p.states().len(), states.len());
        for (s, w) in p.states().zip(states) {
            assert_eq!(
                (s.slot, s.tensor),
                (w.get("name").str(), w.get("tensor").str())
            );
        }
    }
    let rows = want.get("extras").arr();
    assert_eq!(t.extras().len(), rows.len());
    for (x, w) in t.extras().zip(rows) {
        assert_eq!(
            (x.name, x.tensor),
            (w.get("name").str(), w.get("tensor").str())
        );
    }

    // Encoding it again gives the same bytes.
    let s = f.section(SectionKind::TRAINING).unwrap();
    assert!(t.to_buf().encode().unwrap() == f.section_bytes(&s));
}
