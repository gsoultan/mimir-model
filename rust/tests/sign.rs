//! What a signature covers, and files signed anew: `testdata/signed.mim` was
//! signed by the Go package.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use common::hex;
use mim::{Code, DType, Error, File, SectionKind, Sha256, Writer};
use std::cell::RefCell;

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/");

fn read(name: &str) -> Vec<u8> {
    mim::read(format!("{ROOT}{name}")).unwrap()
}

/// `sign_test.go` checks the same digest, and that the signature is of it.
#[test]
fn the_message_is_the_one_go_signs() {
    let bytes = read("signed.mim");
    let file = File::parse(&bytes).unwrap();
    let message = file.signed_message().unwrap();
    assert_eq!(
        hex(&Sha256::digest(&message)),
        "0a16e2404f9ad0dfa7d662da7e31618ea9cd8d7e5a44860132a33b12bbfff6d4"
    );

    // The same signature again makes the same file.
    let sig = file.signature().unwrap();
    let mut w = Writer::from_file(&file).unwrap();
    w.sign_with(*sig.public_key, sig.signer, sig.time, |m| {
        assert_eq!(m, message);
        Ok(*sig.value)
    })
    .unwrap();
    assert!(w.to_vec().unwrap() == bytes);
}

#[test]
fn files_are_signed_and_unsigned() {
    let files = [
        "compat/0.2-0.1/tiny-llama.mim",
        "pytorch/tiny-llama-kv.mim",
        "tokenizer/llama.mim",
    ];
    for name in files {
        let bytes = read(name);
        let file = File::parse(&bytes).unwrap();
        assert_eq!(file.signed_message().unwrap_err().code(), Code::Unsigned);
        // The file from PyTorch was laid out in another way, by Python.
        let again = Writer::from_file(&file).unwrap().to_vec().unwrap();
        assert_eq!(again == bytes, !name.starts_with("pytorch"), "{name}");
        for (hash, signer, time) in [(true, "", None), (false, "Team Ä", Some(1_700_000_000))] {
            let given = RefCell::new(vec![]);
            let mut w = Writer::from_file(&file).unwrap();
            w.hash(hash);
            let sign = |m: &[u8]| {
                *given.borrow_mut() = m.to_vec();
                Ok([7; 64])
            };
            w.sign_with([9; 32], signer, time, sign).unwrap();
            let signed = w.to_vec().unwrap();
            drop(w);
            let s = File::parse(&signed).unwrap();
            s.verify_hashes().unwrap();
            assert_eq!(s.preamble().minor, 3);
            let sig = s.signature().unwrap();
            assert_eq!((sig.public_key, sig.value), (&[9; 32], &[7; 64]));
            assert_eq!((sig.signer, sig.time), (signer, time));
            // Reading gives the message that writing did.
            assert_eq!(s.signed_message().unwrap(), given.into_inner());
            // Without the signature it is the file it was.
            assert!(Writer::from_file(&s).unwrap().to_vec().unwrap() == again);
        }
    }
}

/// Every change to what a file holds changes the message, or is refused.
#[test]
fn changes_change_the_message() {
    let data = [1u8; 24];
    let write = |tensor: &str, dtype, shape: &[u64], last: u8, section: &[u8], signer: &str, t| {
        let mut data = data;
        data[23] = last;
        let mut w = Writer::new();
        w.hash(false);
        w.add_tensor(tensor, dtype, shape, &data).unwrap();
        w.add_section(SectionKind(77), false, section).unwrap();
        w.sign_with([1; 32], signer, t, |_| Ok([2; 64])).unwrap();
        let b = w.to_vec().unwrap();
        File::parse(&b).unwrap().signed_message().unwrap()
    };
    let f32 = DType::F32;
    let messages = [
        write("a", f32, &[2, 3], 1, b"x", "me", Some(5)),
        write("b", f32, &[2, 3], 1, b"x", "me", Some(5)),
        write("a", DType::I32, &[2, 3], 1, b"x", "me", Some(5)),
        write("a", f32, &[3, 2], 1, b"x", "me", Some(5)),
        write("a", f32, &[2, 3], 2, b"x", "me", Some(5)),
        write("a", f32, &[2, 3], 1, b"y", "me", Some(5)),
        write("a", f32, &[2, 3], 1, b"x", "you", Some(5)),
        write("a", f32, &[2, 3], 1, b"x", "me", Some(6)),
        write("a", f32, &[2, 3], 1, b"x", "me", None),
    ];
    for (i, a) in messages.iter().enumerate() {
        assert!(messages[..i].iter().all(|b| a != b), "{i}");
    }

    // With hashes stored, damage is found by them.
    let mut bytes = read("signed.mim");
    *bytes.last_mut().unwrap() ^= 1;
    let e = File::parse(&bytes).unwrap().signed_message().unwrap_err();
    assert_eq!(e.code(), Code::HashMismatch);

    // A key that cannot sign fails the write, and so does a time before 1970.
    let mut w = Writer::new();
    w.sign_with([0; 32], "", None, |_| Err(Error::new(Code::Io, "no key")))
        .unwrap();
    assert_eq!(w.to_vec().unwrap_err().code(), Code::Io);
    let e = w.sign_with([0; 32], "", Some(0), |_| Ok([0; 64])).err();
    assert_eq!(e.unwrap().code(), Code::BadSignature);
}
