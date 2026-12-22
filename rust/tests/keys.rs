//! Signing and checking files with Ed25519 keys, from code and with
//! `mim-sign`.
#![cfg(feature = "sign")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use common::hex;
use mim::{
    key_id, parse_public_keys, public_key_pem, Code, DType, File, SectionKind, SigningKey, Writer,
};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

const ROOT: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/");

fn bytes(hex: &str) -> Vec<u8> {
    let digit = |i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap();
    (0..hex.len()).step_by(2).map(digit).collect()
}

/// RFC 8032, section 7.1, tests 1 and 2.
#[test]
fn signatures_are_those_of_rfc_8032() {
    for (seed, public, message, want) in [
        (
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
            "",
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e065224901555fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        ),
        (
            "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
            "72",
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        ),
    ] {
        let key = SigningKey::from_seed(&bytes(seed).try_into().unwrap());
        assert_eq!(hex(&key.public_key()), public);
        assert_eq!(hex(&key.sign(&bytes(message))), want);
    }
}

#[test]
fn the_file_go_signed_is_good_and_changes_are_found() {
    let good = mim::read(format!("{ROOT}signed.mim")).unwrap();
    let file = File::parse(&good).unwrap();
    let sig = file.verify_signature(&[]).unwrap();
    file.verify_signature(&[[1; 32], *sig.public_key]).unwrap();
    let e = file.verify_signature(&[[1; 32]]).unwrap_err();
    assert_eq!(e.code(), Code::UntrustedSignature);
    assert!(e.detail().contains(&hex(&key_id(sig.public_key))), "{e}");

    // Whatever byte is changed, a file that is still good holds the same.
    let holds = |f: &File<'_>| {
        let tensors = f.tensors().map(|t| {
            let data = f.tensor_data(&t).to_vec();
            (t.name.to_string(), t.dtype, t.shape.dims().to_vec(), data)
        });
        let mut sections: Vec<_> = f
            .sections()
            .iter()
            .filter(|s| s.kind != SectionKind::SIGNATURE)
            .map(|s| (s.kind.0, s.flags, f.section_bytes(&s).to_vec()))
            .collect();
        sections.sort();
        (tensors.collect::<Vec<_>>(), sections)
    };
    let want = holds(&file);
    let (mut bad, mut refused) = (good.clone(), 0);
    for i in 0..good.len() {
        for bit in [1, 0x80] {
            bad[i] ^= bit;
            if let Ok(f) = File::parse(&bad) {
                match f.verify_signature(&[]) {
                    Ok(_) => assert!(holds(&f) == want, "byte {i}"),
                    Err(_) => refused += 1,
                }
            }
            bad[i] = good[i];
        }
    }
    assert!(refused > 500, "{refused}");
}

#[test]
fn a_file_is_signed_with_a_key() {
    let key = SigningKey::from_seed(&[5; 32]);
    let mut w = Writer::new();
    w.add_tensor("a", DType::F32, &[2], &[0; 8]).unwrap();
    // Nothing the file stores shows the change below but the signature.
    w.hash(false).sign(&key, "Team A").unwrap();
    let mut b = w.to_vec().unwrap();
    let sig = File::parse(&b).unwrap();
    let sig = sig.verify_signature(&[key.public_key()]).unwrap();
    assert_eq!(sig.signer, "Team A");
    assert!(sig.time.unwrap() > 1_700_000_000);
    *b.last_mut().unwrap() ^= 1;
    let e = File::parse(&b).unwrap().verify_signature(&[]).unwrap_err();
    assert_eq!(e.code(), Code::BadSignature);
}

#[test]
fn keys_are_read_as_they_are_written() {
    let key = SigningKey::from_seed(&[5; 32]);
    let pem = key.to_pem();
    assert_eq!(
        pem,
        "-----BEGIN PRIVATE KEY-----\n\
         MC4CAQAwBQYDK2VwBCIEIAUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUFBQUF\n\
         -----END PRIVATE KEY-----\n"
    );
    let same = |text: &str| SigningKey::from_pem(text).unwrap().public_key() == key.public_key();
    assert!(same(&pem) && same(&pem.replace('\n', "\r\n")));
    let public = public_key_pem(&key.public_key());
    for bad in [
        "",
        "key",
        &public,
        &pem.repeat(2),
        &pem.replace("MC4", "MC5"),
        &pem.replace("BQUF\n", "BQ==\n"),
        &pem.replace("-----END PRIVATE KEY-----\n", ""),
        &pem.replace("END PRIVATE", "END PUBLIC"),
        &pem.replace("PRIVATE", "RSA PRIVATE"),
    ] {
        let e = SigningKey::from_pem(bad).unwrap_err();
        assert_eq!(e.code(), Code::BadSignature, "{bad}");
    }

    let raw = "GqR6zI8mZfn1Yl3TJbNsHWZi3nhXZYlRpD+VRkqEAFM=";
    let list = format!("# ours\n\n{raw}\n{public}  {raw}  \r\n# end");
    let keys = parse_public_keys(&list).unwrap();
    assert_eq!(keys.len(), 3);
    assert!(keys[0] == keys[2] && keys[1] == key.public_key());
    assert_eq!(parse_public_keys("# none\n").unwrap(), [[0; 32]; 0]);
    for bad in ["what", &raw[1..], &pem, "-----BEGIN PUBLIC KEY-----"] {
        assert!(parse_public_keys(bad).is_err(), "{bad}");
    }
    if cfg!(unix) {
        let [a, b] = [(); 2].map(|()| SigningKey::generate().unwrap().public_key());
        assert_ne!(a, b);
    }
}

fn folder(name: &str) -> PathBuf {
    let dir = Path::new(env!("CARGO_TARGET_TMPDIR")).join(name);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn mim_sign_signs_and_verifies() {
    let dir = folder("mim_sign");
    let run = |args: &[&str]| -> Output {
        let mut c = Command::new(env!("CARGO_BIN_EXE_mim-sign"));
        c.current_dir(&dir).args(args).output().unwrap()
    };
    let expect = |args: &[&str], code: i32, want: &str| {
        let out = run(args);
        assert_eq!(out.status.code(), Some(code), "{args:?}: {out:?}");
        let said = [out.stdout, out.stderr].concat();
        let said = String::from_utf8(said).unwrap();
        assert!(said.contains(want), "{args:?}: {said}");
    };
    let mut w = Writer::new();
    w.add_tensor("a", DType::F32, &[2], &[0; 8]).unwrap();
    w.write_file(dir.join("m.mim")).unwrap();
    for (name, seed) in [("team", 5), ("other", 6)] {
        let key = SigningKey::from_seed(&[seed; 32]);
        std::fs::write(dir.join(format!("{name}.key")), key.to_pem()).unwrap();
        let public = public_key_pem(&key.public_key());
        std::fs::write(dir.join(format!("{name}.pub")), public).unwrap();
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        expect(&["-keygen", "new"], 0, "wrote new.key and new.pub, key ");
        let mode = std::fs::metadata(dir.join("new.key")).unwrap();
        assert_eq!(mode.permissions().mode() & 0o777, 0o600);
        let before = std::fs::read(dir.join("new.key")).unwrap();
        expect(&["-keygen", "new"], 1, "new.key");
        assert_eq!(std::fs::read(dir.join("new.key")).unwrap(), before);
        expect(
            &["-key", "new.key", "-o", "n.mim", "m.mim"],
            0,
            "signed n.mim",
        );
        expect(&["-verify", "-trust=new.pub", "n.mim"], 0, "signature ok");
    }
    expect(&["-verify", "m.mim"], 1, "unsigned");
    let args = [
        "-key", "team.key", "-signer", "Team A", "-o", "s.mim", "m.mim",
    ];
    expect(&args, 0, "signed s.mim with key ");
    expect(&["-verify", "m.mim"], 1, "unsigned");
    let good = ["-verify", "-trust", "team.pub", "s.mim"];
    expect(&good, 0, "(\"Team A\"), signed 2");
    expect(
        &["-verify", "-trust", "other.pub", "s.mim"],
        1,
        "not trusted",
    );
    // Signed anew, in place.
    expect(&["-key", "other.key", "s.mim"], 0, "signed s.mim");
    expect(&good, 1, "not trusted");
    expect(&["--verify", "s.mim"], 0, "signature ok");

    // Damage is not signed over.
    let mut b = std::fs::read(dir.join("m.mim")).unwrap();
    *b.last_mut().unwrap() ^= 1;
    std::fs::write(dir.join("bad.mim"), b).unwrap();
    expect(&["-key", "team.key", "bad.mim"], 1, "hash-mismatch");
    std::fs::write(dir.join("none.pub"), "# none\n").unwrap();
    for (args, code, want) in [
        (&[][..], 2, "usage"),
        (&["m.mim"], 2, "usage"),
        (&["-key", "team.key"], 2, "want one file"),
        (&["-verify", "a", "b"], 2, "want one file"),
        (&["-keygen", "x", "a"], 2, "takes no files"),
        (&["-key"], 2, "needs a value"),
        (&["-what", "a"], 2, "unknown flag -what"),
        (&["-key", "team.pub", "m.mim"], 1, "PUBLIC KEY"),
        (&["-key", "no.key", "m.mim"], 1, "no.key"),
        (
            &["-verify", "-trust", "none.pub", "s.mim"],
            1,
            "no public keys",
        ),
        (&["-h"], 0, "usage"),
    ] {
        expect(args, code, want);
    }
}
