//! Signs `.mim` files and checks their signatures (spec/signing.md), as the
//! Go tool of the same name does:
//!
//! ```text
//! mim-sign -keygen name              writes name.key (keep it secret) and name.pub
//! mim-sign -key name.key [-signer "Team A"] [-o out.mim] model.mim
//! mim-sign -verify [-trust keys.pub] model.mim
//! ```
//!
//! Signing rewrites the file with a signature section; without `-o` it
//! replaces the input. `-verify` checks that the file is signed and has not
//! changed since, and with `-trust` that a key in that file signed it.

#[path = "shared/text.rs"]
mod text;

use mim::{key_id, parse_public_keys, public_key_pem, File, SigningKey, Writer};
use std::ffi::OsString;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use text::{quote, utc};

const USAGE: &str =
    "usage: mim-sign -keygen name | -key name.key model.mim | -verify [-trust keys.pub] model.mim
  -key file
    \tsign with the private key in file
  -keygen name
    \twrite a new key pair to name.key and name.pub
  -o string
    \twith -key, the signed output (default: replace the input)
  -signer string
    \twith -key, who is signing, recorded in the signature
  -trust file
    \twith -verify, accept only the public keys in file
  -verify
    \tcheck the file's signature";

type Error = Box<dyn std::error::Error>;
type Result<T> = std::result::Result<T, Error>;

enum Task {
    Generate(OsString),
    Sign {
        key: PathBuf,
        signer: String,
        input: PathBuf,
        out: PathBuf,
    },
    Verify {
        trust: Option<PathBuf>,
        input: PathBuf,
    },
}

fn main() -> ExitCode {
    let task = match arguments(std::env::args_os().skip(1)) {
        Ok(Some(task)) => task,
        Ok(None) => {
            eprintln!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("mim-sign: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let done = match &task {
        Task::Generate(name) => generate(name),
        Task::Sign {
            key,
            signer,
            input,
            out,
        } => sign(key, signer, input, out),
        Task::Verify { trust, input } => verify(trust.as_deref(), input),
    };
    match done {
        Ok(said) => {
            println!("{said}");
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("mim-sign: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Reads the arguments as Go's tools take them: flags first, with one dash
/// or two, and a value after `=` or as the next argument. `None` asks for
/// help.
fn arguments(mut args: impl Iterator<Item = OsString>) -> Result<Option<Task>> {
    let [mut keygen, mut key, mut out, mut trust] = [const { None::<OsString> }; 4];
    let mut signer = String::new();
    let mut check = false;
    let mut files = Vec::new();
    while let Some(arg) = args.next() {
        let text = arg.to_str().unwrap_or_default();
        if text == "--" {
            break;
        }
        let flag = text.strip_prefix("--").or(text.strip_prefix('-'));
        let Some(flag) = flag.filter(|f| !f.is_empty()) else {
            files.push(PathBuf::from(arg));
            break;
        };
        let (name, value) = match flag.split_once('=') {
            Some((name, value)) => (name, Some(OsString::from(value))),
            None => (flag, None),
        };
        match name {
            "h" | "help" => return Ok(None),
            "verify" => {
                check = match value.as_deref().map(|v| v.to_str().unwrap_or_default()) {
                    None | Some("1" | "t" | "T" | "true" | "TRUE" | "True") => true,
                    Some("0" | "f" | "F" | "false" | "FALSE" | "False") => false,
                    Some(v) => return Err(format!("-verify={v}: want true or false").into()),
                }
            }
            "keygen" | "key" | "o" | "trust" | "signer" => {
                let Some(value) = value.or_else(|| args.next()) else {
                    return Err(format!("flag -{name} needs a value").into());
                };
                if name == "signer" {
                    let text = value.into_string();
                    signer = text.map_err(|_| "-signer: the value is not UTF-8")?;
                    continue;
                }
                let value = Some(value).filter(|v| !v.is_empty());
                match name {
                    "keygen" => keygen = value,
                    "key" => key = value,
                    "o" => out = value,
                    _ => trust = value,
                }
            }
            _ => return Err(format!("unknown flag -{name}").into()),
        }
    }
    files.extend(args.map(PathBuf::from));
    if let Some(name) = keygen {
        return match files.is_empty() {
            true => Ok(Some(Task::Generate(name))),
            false => Err("-keygen takes no files".into()),
        };
    }
    if key.is_none() && !check {
        return Err("nothing to do".into());
    }
    let mut files = files.into_iter();
    let (Some(input), None) = (files.next(), files.next()) else {
        return Err("want one file".into());
    };
    Ok(Some(match key {
        Some(key) if !check => Task::Sign {
            key: key.into(),
            signer,
            out: out.map_or(input.clone(), PathBuf::from),
            input,
        },
        _ => Task::Verify {
            trust: trust.map(PathBuf::from),
            input,
        },
    }))
}

fn id(public_key: &[u8; 32]) -> String {
    format!("{:016x}", u64::from_be_bytes(key_id(public_key)))
}

/// What went wrong with which file.
fn at<E: std::fmt::Display>(path: &Path) -> impl Fn(E) -> String + '_ {
    move |e| format!("{}: {e}", path.display())
}

/// Writes a new key pair. The private key can be read by its owner only, and
/// takes the place of no other file.
fn generate(name: &OsString) -> Result<String> {
    let [private, public] = [".key", ".pub"].map(|end| {
        let mut path = name.clone();
        path.push(end);
        PathBuf::from(path)
    });
    let key = SigningKey::generate()?;
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
    let mut file = options.open(&private).map_err(at(&private))?;
    file.write_all(key.to_pem().as_bytes())?;
    file.sync_all()?;
    std::fs::write(&public, public_key_pem(&key.public_key())).map_err(at(&public))?;
    Ok(format!(
        "wrote {} and {}, key {}",
        private.display(),
        public.display(),
        id(&key.public_key())
    ))
}

fn sign(key: &Path, signer: &str, input: &Path, out: &Path) -> Result<String> {
    let text = std::fs::read_to_string(key).map_err(at(key))?;
    let private = SigningKey::from_pem(&text).map_err(at(key))?;
    let bytes = mim::read(input).map_err(at(input))?;
    let file = File::parse(&bytes).map_err(at(input))?;
    // A signature must not make damage look right.
    file.verify_hashes().map_err(at(input))?;
    let mut w = Writer::from_file(&file)?;
    w.sign(&private, signer)?;
    w.write_file(out).map_err(at(out))?;
    let id = id(&private.public_key());
    Ok(format!("signed {} with key {id}", out.display()))
}

fn verify(trust: Option<&Path>, input: &Path) -> Result<String> {
    let mut keys = Vec::new();
    if let Some(trust) = trust {
        let text = std::fs::read_to_string(trust).map_err(at(trust))?;
        keys = parse_public_keys(&text).map_err(at(trust))?;
        if keys.is_empty() {
            return Err(format!("{} holds no public keys", trust.display()).into());
        }
    }
    let bytes = mim::read(input).map_err(at(input))?;
    let file = File::parse(&bytes).map_err(at(input))?;
    let sig = file.verify_signature(&keys).map_err(at(input))?;
    let mut said = format!(
        "{}: signature ok, key {}",
        input.display(),
        id(sig.public_key)
    );
    if !sig.signer.is_empty() {
        said += &format!(" ({})", quote(sig.signer));
    }
    if let Some(t) = sig.time {
        said += &format!(", signed {}", utc(t));
    }
    Ok(said)
}
