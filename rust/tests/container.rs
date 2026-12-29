//! Round trips, the hostile corpus of spec/container.md §9.1, and mutation
//! fuzzing: no input may make the reader panic.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use common::{f32_bytes, sample};
use mim::{Code, DType, File, Writer, *};

const IDX: usize = PREAMBLE_SIZE as usize;
const SEC0: usize = IDX + INDEX_HEADER_SIZE as usize;

fn row(i: usize) -> usize {
    SEC0 + SECTION_ENTRY_SIZE as usize + i * TENSOR_ENTRY_SIZE as usize
}
fn p16(b: &mut [u8], o: usize, v: u16) {
    b[o..o + 2].copy_from_slice(&v.to_le_bytes());
}
fn p32(b: &mut [u8], o: usize, v: u32) {
    b[o..o + 4].copy_from_slice(&v.to_le_bytes());
}
fn p64(b: &mut [u8], o: usize, v: u64) {
    b[o..o + 8].copy_from_slice(&v.to_le_bytes());
}
fn g64(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

fn hostile_cases() -> Vec<(&'static str, Code, Vec<u8>)> {
    let base = sample();
    let m = |f: &dyn Fn(&mut Vec<u8>)| {
        let mut b = base.clone();
        f(&mut b);
        b
    };
    vec![
        ("truncated-preamble", Code::Truncated, base[..40].to_vec()),
        ("bad-magic", Code::BadMagic, m(&|b| b[0] = b'X')),
        (
            "big-endian",
            Code::BigEndian,
            m(&|b| b[8..12].copy_from_slice(&BYTE_ORDER_MARK.to_be_bytes())),
        ),
        (
            "major-version",
            Code::UnsupportedVersion,
            m(&|b| p16(b, 4, 1)),
        ),
        (
            "reserved-preamble",
            Code::ReservedNonZero,
            m(&|b| b[60] = 1),
        ),
        (
            "alignment-not-pow2",
            Code::BadAlignment,
            m(&|b| p32(b, 12, 5000)),
        ),
        (
            "truncated-file",
            Code::Truncated,
            base[..base.len() - 1].to_vec(),
        ),
        ("trailing-bytes", Code::BadLength, m(&|b| b.push(0))),
        (
            "index-too-large",
            Code::IndexTooLarge,
            m(&|b| p64(b, 24, MAX_INDEX_LENGTH + 1)),
        ),
        (
            "index-out-of-bounds",
            Code::OutOfBounds,
            m(&|b| {
                let v = (b.len() as u64 + 7) & !7;
                p64(b, 16, v)
            }),
        ),
        (
            "index-length-mismatch",
            Code::BadLength,
            m(&|b| p32(b, IDX + 4, 7)),
        ),
        (
            "weights-disagree",
            Code::BadLength,
            m(&|b| p64(b, SEC0 + 16, 0)),
        ),
        (
            "unknown-required-section",
            Code::UnknownRequired,
            m(&|b| p32(b, SEC0, 99)),
        ),
        ("bad-hash-alg", Code::BadHashAlg, m(&|b| b[SEC0 + 24] = 9)),
        (
            "section-flags",
            Code::ReservedNonZero,
            m(&|b| p32(b, SEC0 + 4, 3)),
        ),
        (
            "name-out-of-pool",
            Code::OutOfBounds,
            m(&|b| p32(b, row(0) + 4, 1 << 30)),
        ),
        (
            "unsorted-names",
            Code::Unsorted,
            m(&|b| {
                let n = TENSOR_ENTRY_SIZE as usize;
                let (r0, r1) = (row(0), row(1));
                let tmp = b[r0..r0 + n].to_vec();
                b.copy_within(r1..r1 + n, r0);
                b[r1..r1 + n].copy_from_slice(&tmp);
            }),
        ),
        ("bad-dtype", Code::BadDType, m(&|b| p32(b, row(0) + 8, 999))),
        ("rank-too-big", Code::BadShape, m(&|b| b[row(0) + 12] = 9)),
        (
            "size-mismatch",
            Code::SizeMismatch,
            m(&|b| p64(b, row(0) + 16, 5)),
        ),
        (
            "shape-overflow",
            Code::Overflow,
            m(&|b| {
                b[row(0) + 12] = 2;
                p64(b, row(0) + 16, 1 << 40);
                p64(b, row(0) + 24, 1 << 40);
            }),
        ),
        (
            "misaligned-tensor",
            Code::Misaligned,
            m(&|b| {
                let v = g64(b, row(0) + 80) + 4;
                p64(b, row(0) + 80, v)
            }),
        ),
        (
            "tensor-out-of-bounds",
            Code::OutOfBounds,
            m(&|b| p64(b, row(0) + 80, 1 << 40)),
        ),
        (
            "overlapping-tensors",
            Code::Overlap,
            m(&|b| {
                p64(b, row(0) + 80, 0);
                p64(b, row(1) + 80, 0);
            }),
        ),
        (
            "hole-in-weights",
            Code::NonCanonical,
            m(&|b| {
                let p = g64(b, 40) + 64;
                p64(b, 40, p);
                p64(b, SEC0 + 16, p);
                let n = g64(b, 48) + 64;
                p64(b, 48, n);
                b.extend_from_slice(&[0; 64]);
            }),
        ),
    ]
}

#[test]
fn hostile_files_are_rejected_with_the_spec_code() {
    for (name, code, data) in hostile_cases() {
        match File::parse(&data) {
            Ok(_) => panic!("{name}: accepted a hostile file"),
            Err(e) => assert_eq!(e.code(), code, "{name}: {e}"),
        }
    }
}

#[test]
fn round_trip() {
    let b = sample();
    let f = File::parse(&b).unwrap();
    f.verify_hashes().unwrap();
    assert_eq!(f.num_tensors(), 6);
    assert_eq!(f.preamble().minor, FORMAT_MINOR);
    assert_eq!(f.preamble().data_alignment, DEFAULT_DATA_ALIGNMENT);
    let names: Vec<_> = f.tensors().map(|t| t.name).collect();
    assert_eq!(names, ["bias", "big", "empty", "layer.1.w", "q", "scalar"]);

    let t = f.tensor("layer.1.w").unwrap();
    assert_eq!((t.dtype, t.shape.dims()), (DType::F32, &[2u64, 3][..]));
    assert_eq!(
        f.tensor_data(&t),
        &f32_bytes(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])[..]
    );
    let s = f.tensor("scalar").unwrap();
    assert_eq!(
        (s.shape.rank(), s.shape.elems(), f.tensor_data(&s)),
        (0, 1, &[1u8, 0, 0, 0][..])
    );
    let e = f.tensor("empty").unwrap();
    assert_eq!((e.length, e.shape.elems()), (0, 0));
    let big = f.tensor("big").unwrap();
    assert_eq!(big.offset % LARGE_TENSOR_ALIGNMENT, 0);
    assert_eq!(
        f.preamble().data_offset % u64::from(DEFAULT_DATA_ALIGNMENT),
        0
    );
    assert!(f.tensor("missing").is_none());
    assert!(f.tensor("").is_none());
    assert!(f.tensor_at(6).is_none());
    assert_eq!(f.weights().len() as u64, f.preamble().data_length);
    assert!(f.metadata().unwrap().is_empty());
}

#[test]
fn empty_file_round_trips() {
    let b = Writer::new().to_vec().unwrap();
    let f = File::parse(&b).unwrap();
    f.verify_hashes().unwrap();
    assert_eq!(
        (f.num_tensors(), f.sections().len(), f.weights().len()),
        (0, 1, 0)
    );
}

#[test]
fn legacy_magic_is_read() {
    let mut b = sample();
    assert_eq!(&b[..4], &MAGIC);
    b[..4].copy_from_slice(&LEGACY_MAGIC);
    File::parse(&b).unwrap().verify_hashes().unwrap();
}

#[test]
fn hash_mismatch_is_found_on_verification_only() {
    let mut b = sample();
    let last = b.len() - 1;
    b[last] ^= 1;
    let f = File::parse(&b).unwrap();
    assert_eq!(f.verify_hashes().unwrap_err().code(), Code::HashMismatch);
}

#[test]
fn hashing_off_writes_no_hashes() {
    let data = [0u8; 4];
    let mut w = Writer::new();
    w.hash(false).data_alignment(4096);
    w.add_tensor("x", DType::U8, &[4], &data).unwrap();
    let b = w.to_vec().unwrap();
    let f = File::parse(&b).unwrap();
    assert!(f
        .sections()
        .iter()
        .all(|s| s.hash_alg == HashAlg::NONE && s.hash == [0; 32]));
    assert_eq!(f.preamble().data_alignment, 4096);
    f.verify_hashes().unwrap();
}

#[test]
fn writer_refuses_bad_input() {
    let d = [0u8; 4];
    let mut w = Writer::new();
    assert_eq!(
        w.add_tensor("", DType::U8, &[4], &d).unwrap_err().code(),
        Code::BadName
    );
    assert_eq!(
        w.add_tensor("x", DType::U8, &[5], &d).unwrap_err().code(),
        Code::SizeMismatch
    );
    assert_eq!(
        w.add_tensor("x", DType(999), &[4], &d).unwrap_err().code(),
        Code::BadDType
    );
    assert_eq!(
        w.add_tensor("x", DType::U8, &[1; 9], &d)
            .unwrap_err()
            .code(),
        Code::BadShape
    );
    assert_eq!(
        w.add_tensor("x", DType::Q8_0, &[4], &d).unwrap_err().code(),
        Code::BadShape
    );
    assert_eq!(
        w.add_tensor("x", DType::U8, &[u64::MAX, 2], &d)
            .unwrap_err()
            .code(),
        Code::Overflow
    );
    assert_eq!(
        w.add_section(SectionKind::WEIGHTS, true, &d)
            .unwrap_err()
            .code(),
        Code::Duplicate
    );
    assert_eq!(
        w.add_section(SectionKind::SIGNATURE, false, &d)
            .unwrap_err()
            .code(),
        Code::Duplicate
    );
    w.add_section(SectionKind::GRAPH, true, &d).unwrap();
    assert_eq!(
        w.add_section(SectionKind::GRAPH, true, &d)
            .unwrap_err()
            .code(),
        Code::Duplicate
    );
    w.add_tensor("x", DType::U8, &[4], &d).unwrap();
    w.add_tensor("x", DType::U8, &[4], &d).unwrap();
    assert_eq!(w.to_vec().unwrap_err().code(), Code::Duplicate);
    let mut w = Writer::new();
    w.data_alignment(5000);
    assert_eq!(w.to_vec().unwrap_err().code(), Code::BadAlignment);
}

#[test]
fn write_file_is_atomic_and_readable() {
    let dir = std::env::temp_dir().join(format!("mim-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("m.mim");
    let d = f32_bytes(&[1.5, -2.5]);
    let mut w = Writer::new();
    w.add_tensor("t", DType::F32, &[2], &d).unwrap();
    w.write_file(&path).unwrap();
    w.write_file(&path).unwrap(); // overwrites
    let b = mim::read(&path).unwrap();
    assert_eq!(b, w.to_vec().unwrap());
    let left: Vec<_> = std::fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(left.len(), 1, "temporary files left behind: {left:?}");
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(mim::read(&path).unwrap_err().code(), Code::Io);
}

/// Every single-byte and every 8-byte mutation of the header of a valid
/// file, plus random ones: the reader returns a coded error or a file whose
/// accessors all work. It never panics.
#[test]
fn damaged_files_do_no_harm() {
    let base = {
        // A small file with a metadata section, so the walk is quick.
        let mut md = mim::Metadata::new();
        md.insert("general.name", mim::Value::String("m".into()));
        md.insert("xs", mim::Value::Strings(vec!["a".into(), "bc".into()]));
        md.insert("is", mim::Value::Ints(vec![1, -2]));
        let md = md.encode().unwrap();
        let (a, b) = (f32_bytes(&[1.0, 2.0]), [0u8; 34]);
        let mut w = Writer::new();
        w.data_alignment(4096);
        w.add_tensor("a", DType::F32, &[2], &a).unwrap();
        w.add_tensor("b", DType::Q8_0, &[32], &b).unwrap();
        w.add_section(SectionKind::METADATA, false, &md).unwrap();
        w.to_vec().unwrap()
    };
    let touch = |b: &[u8]| {
        if let Ok(f) = File::parse(b) {
            for t in f.tensors() {
                let _ = f.tensor_data(&t).len();
                assert_eq!(f.tensor(t.name).map(|x| x.offset), Some(t.offset));
            }
            let _ = f.verify_hashes();
            if let Ok(m) = f.metadata() {
                for (k, v) in m.iter() {
                    assert!(m.get(k).is_some());
                    let _ = v.to_owned();
                }
            }
        }
    };
    let head = 1024.min(base.len());
    for i in 0..head {
        for v in [0u8, 1, 0x7f, 0x80, 0xff] {
            let mut b = base.clone();
            b[i] = v;
            touch(&b);
        }
        for v in [u64::MAX, 1 << 63, (1 << 32) - 1] {
            if i + 8 <= base.len() {
                let mut b = base.clone();
                p64(&mut b, i, v);
                touch(&b);
            }
        }
    }
    let (times, other) = common::fuzz();
    let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ other;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for _ in 0..20_000 * times {
        let mut b = base.clone();
        for _ in 0..1 + next() % 4 {
            let i = (next() % head as u64) as usize;
            b[i] = next() as u8;
        }
        if next() % 16 == 0 {
            b.truncate((next() % (b.len() as u64 + 1)) as usize);
        }
        touch(&b);
    }
    for n in 0..200 {
        touch(&base[..n]);
    }
}

/// Two sections large enough to be hashed on their own threads: a fault in
/// either is found, and so is one in a small section beside them.
#[test]
fn large_sections_are_verified_in_parallel() {
    let big = vec![7u8; 5 << 20];
    let other = vec![9u8; 5 << 20];
    let small = [1u8; 100];
    let mut w = Writer::new();
    w.data_alignment(4096);
    w.add_tensor("big", DType::U8, &[5 << 20], &big).unwrap();
    w.add_section(SectionKind(77), false, &other).unwrap();
    w.add_section(SectionKind(78), false, &small).unwrap();
    let base = w.to_vec().unwrap();
    File::parse(&base).unwrap().verify_hashes().unwrap();
    let f = File::parse(&base).unwrap();
    for s in f.sections().iter() {
        let mut b = base.clone();
        b[(s.offset + s.length / 2) as usize] ^= 1;
        let e = File::parse(&b).unwrap().verify_hashes().unwrap_err();
        assert_eq!(e.code(), Code::HashMismatch, "section kind {}", s.kind.0);
    }
}

/// A file that several threads read comes out as it is, whatever its length.
#[test]
fn large_files_are_read_whole() {
    let path = std::env::temp_dir().join(format!("mim-read-{}", std::process::id()));
    let mut all: Vec<u8> = (0..(48u32 << 20) + 12_345)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8)
        .collect();
    for n in [all.len(), 48 << 20, 32 << 20, (32 << 20) - 1, 1, 0] {
        all.truncate(n);
        std::fs::write(&path, &all).unwrap();
        assert!(mim::read(&path).unwrap() == all, "{n} bytes");
    }
    std::fs::remove_file(&path).unwrap();
    assert_eq!(mim::read(&path).unwrap_err().code(), Code::Io);
}
