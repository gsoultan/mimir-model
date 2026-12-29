//! The metadata section: round trips of every type and rejection of
//! malformed sections.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use mim::metadata::{keys, MAX_KEY_LEN};
use mim::{Code, Metadata, MetadataView, Value, ValueRef};

fn sample() -> Metadata {
    let mut m = Metadata::new();
    m.insert(keys::NAME, Value::String("tiny".into()));
    m.insert("a.int", Value::Int(i64::MIN));
    m.insert("a.uint", Value::Uint(u64::MAX));
    m.insert("a.float", Value::Float(-0.0));
    m.insert("a.bool", Value::Bool(true));
    m.insert("a.bytes", Value::Bytes(vec![0, 1, 254, 255]));
    m.insert("a.ints", Value::Ints(vec![1, -2, i64::MAX]));
    m.insert("a.floats", Value::Floats(vec![1.5, f64::INFINITY]));
    m.insert(
        "a.strings",
        Value::Strings(vec!["".into(), "a".into(), "ü".into()]),
    );
    m.insert("a.empty", Value::Strings(vec![]));
    m
}

#[test]
fn every_type_round_trips() {
    let m = sample();
    let b = m.encode().unwrap();
    let v = MetadataView::parse(&b).unwrap();
    assert_eq!(v.len(), 10);
    assert_eq!(v.to_owned(), m);
    assert_eq!(v.get_str(keys::NAME), Some("tiny"));
    assert_eq!(v.get_str("a.int"), None);
    assert_eq!(v.get("a.int"), Some(ValueRef::Int(i64::MIN)));
    match v.get("a.float") {
        Some(ValueRef::Float(x)) => assert!(x == 0.0 && x.is_sign_negative()),
        other => panic!("{other:?}"),
    }
    match v.get("a.ints") {
        Some(ValueRef::Ints(w)) => assert_eq!((w.len(), w.int(1), w.int(3)), (3, Some(-2), None)),
        other => panic!("{other:?}"),
    }
    match v.get("a.strings") {
        Some(ValueRef::Strings(s)) => {
            assert_eq!((s.len(), s.get(2), s.get(3)), (3, Some("ü"), None))
        }
        other => panic!("{other:?}"),
    }
    let keys: Vec<_> = v.iter().map(|(k, _)| k).collect();
    assert!(keys.windows(2).all(|w| w[0] < w[1]));
    assert!(MetadataView::EMPTY.is_empty() && MetadataView::EMPTY.get("x").is_none());
}

#[test]
fn encoder_refuses_bad_keys() {
    let mut m = Metadata::new();
    m.insert("", Value::Int(1));
    assert_eq!(m.encode().unwrap_err().code(), Code::BadMetadata);
    let mut m = Metadata::new();
    m.insert("k".repeat(MAX_KEY_LEN + 1), Value::Int(1));
    assert_eq!(m.encode().unwrap_err().code(), Code::BadMetadata);
    let mut m = Metadata::new();
    m.insert("k".repeat(MAX_KEY_LEN), Value::Int(1));
    MetadataView::parse(&m.encode().unwrap()).unwrap();
}

fn put32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}

#[test]
fn malformed_sections_are_rejected() {
    let mut m = Metadata::new();
    m.insert("a", Value::Bool(true));
    m.insert("b", Value::String("xy".into()));
    m.insert("c", Value::Ints(vec![7]));
    m.insert("d", Value::Strings(vec!["s".into()]));
    let base = m.encode().unwrap();
    let e = |i: usize| 16 + 32 * i;
    let bad = |f: &dyn Fn(&mut Vec<u8>)| {
        let mut b = base.clone();
        f(&mut b);
        MetadataView::parse(&b).map(|_| ()).unwrap_err().code()
    };
    assert_eq!(
        MetadataView::parse(&base[..10]).unwrap_err().code(),
        Code::BadMetadata
    );
    assert_eq!(bad(&|b| b[0] = b'X'), Code::BadMetadata);
    assert_eq!(bad(&|b| put32(b, 4, 5)), Code::BadMetadata); // count
    assert_eq!(bad(&|b| put32(b, 4, u32::MAX)), Code::BadMetadata);
    assert_eq!(bad(&|b| b.push(0)), Code::BadMetadata); // length
    assert_eq!(bad(&|b| put32(b, e(0) + 4, 0)), Code::BadMetadata); // empty key
    assert_eq!(bad(&|b| put32(b, e(0), 1 << 30)), Code::BadMetadata); // key outside pool
    assert_eq!(bad(&|b| b[e(0) + 8] = 10), Code::BadMetadata); // type
    assert_eq!(bad(&|b| b[e(0) + 8] = 0), Code::BadMetadata);
    assert_eq!(bad(&|b| b[e(0) + 9] = 1), Code::ReservedNonZero);
    assert_eq!(bad(&|b| b[e(0) + 24] = 1), Code::ReservedNonZero);
    assert_eq!(bad(&|b| b[e(0) + 16] = 2), Code::BadMetadata); // bool 2
    assert_eq!(bad(&|b| put32(b, e(0) + 12, 1)), Code::BadMetadata); // scalar with count
    assert_eq!(bad(&|b| put32(b, e(1) + 12, 1 << 20)), Code::BadMetadata); // string outside pool
    assert_eq!(bad(&|b| put32(b, e(2) + 16, 1)), Code::BadMetadata); // misaligned array
    assert_eq!(bad(&|b| put32(b, e(2) + 12, u32::MAX)), Code::BadMetadata); // array outside pool
    assert_eq!(bad(&|b| put32(b, e(3) + 12, u32::MAX)), Code::BadMetadata); // table outside pool
    assert_eq!(
        bad(&|b| {
            let (x, y) = (b[e(0)..e(1)].to_vec(), b[e(1)..e(2)].to_vec());
            b[e(0)..e(1)].copy_from_slice(&y);
            b[e(1)..e(2)].copy_from_slice(&x);
        }),
        Code::BadMetadata // unsorted keys
    );
    // Invalid UTF-8 in a string value.
    let pool = e(4);
    assert_eq!(bad(&|b| b[pool + 2] = 0xff), Code::BadMetadata);
    // Legacy magic is accepted.
    let mut legacy = base.clone();
    legacy[..4].copy_from_slice(b"MMFM");
    MetadataView::parse(&legacy).unwrap();
}

/// A damaged section is refused, or can be read to the end.
#[test]
fn damaged_sections_do_no_harm() {
    let good = sample().encode().unwrap();
    let mut accepted = 0;
    let mut check = |b: &[u8]| {
        if let Ok(v) = MetadataView::parse(b) {
            let owned = v.to_owned();
            let again = owned.encode().unwrap();
            let again = MetadataView::parse(&again).unwrap().to_owned();
            assert_eq!(format!("{again:?}"), format!("{owned:?}"));
            accepted += 1;
        }
    };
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
        x >> 8
    };
    for _ in 0..40_000 * times {
        let mut b = good.clone();
        for _ in 0..1 + next() % 4 {
            let i = next() as usize % (b.len() / 4) * 4;
            let v = match next() % 3 {
                0 => next() as u32,
                1 => (next() % 20) as u32,
                _ => 1 << (next() % 32),
            };
            b[i..i + 4].copy_from_slice(&v.to_le_bytes());
        }
        check(&b);
    }
    assert!(accepted > 1000, "{accepted}");
}
