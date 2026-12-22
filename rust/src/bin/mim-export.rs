//! Writes a `.mim` file as GGUF or ONNX, for llama.cpp, ONNX Runtime and the
//! tools built on them, as the Go tool of the same name does:
//!
//! ```text
//! mim-export -o model.gguf model.mim
//! mim-export -o model.onnx model.mim
//! mim-export -format onnx -o model.bin model.mim
//! ```
//!
//! GGUF holds the tensors and metadata, and suits language models. ONNX
//! holds the graph and the weights it reads. The input's hashes are checked
//! first.

use mim::export::{write_file, Format};
use mim::{File, SectionKind};
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

const USAGE: &str = "usage: mim-export [-format gguf|onnx] -o out model.mim";

fn main() -> ExitCode {
    let (input, out, format) = match arguments(std::env::args_os().skip(1)) {
        Ok(Some(a)) => a,
        Ok(None) => {
            eprintln!(
                "{USAGE}\n  -format string\n    \tgguf or onnx (default: from the output's \
                 extension)\n  -o file\n    \toutput file"
            );
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("mim-export: {e}");
            return ExitCode::from(2);
        }
    };
    match run(&input, &out, format) {
        Ok(size) => {
            eprintln!("wrote {} ({}, {size} bytes)", out.display(), format.name());
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("mim-export: {e}");
            ExitCode::FAILURE
        }
    }
}

type Arguments = (PathBuf, PathBuf, Format);

/// Flags come first, with one dash or two, as Go's tools take them. `None`
/// asks for help.
fn arguments(mut args: impl Iterator<Item = OsString>) -> Result<Option<Arguments>, String> {
    let (mut format, mut out, mut inputs) = (None, None, Vec::new());
    while let Some(arg) = args.next() {
        let text = arg.to_str().unwrap_or_default();
        if text == "--" {
            break;
        }
        let flag = text.strip_prefix("--").or(text.strip_prefix('-'));
        let Some(flag) = flag.filter(|f| !f.is_empty()) else {
            inputs.push(arg);
            break;
        };
        let (name, value) = match flag.split_once('=') {
            Some((name, value)) => (name, Some(OsString::from(value))),
            None => (flag, None),
        };
        let slot = match name {
            "h" | "help" => return Ok(None),
            "format" => &mut format,
            "o" => &mut out,
            _ => return Err(format!("unknown flag -{name}\n{USAGE}")),
        };
        *slot = value.or_else(|| args.next());
        if slot.is_none() {
            return Err(format!("flag -{name} needs a value\n{USAGE}"));
        }
    }
    inputs.extend(args);
    let (Some(out), [input]) = (out.filter(|o| !o.is_empty()), inputs.as_slice()) else {
        return Err(USAGE.into());
    };
    let named = format.filter(|f| !f.is_empty());
    let named = named.as_deref().or(Path::new(&out).extension());
    let named = named.unwrap_or_default().to_string_lossy();
    match Format::parse(&named) {
        Some(format) => Ok(Some((input.into(), out.into(), format))),
        None => Err(format!(
            "unknown format {named:?}: name it with -format gguf or -format onnx"
        )),
    }
}

fn run(input: &Path, out: &Path, format: Format) -> Result<u64, String> {
    let at = |e: mim::Error| format!("{}: {e}", input.display());
    let bytes = mim::read(input).map_err(at)?;
    let file = File::parse(&bytes).map_err(at)?;
    file.verify_hashes().map_err(at)?;
    if file.section(SectionKind::SIGNATURE).is_some() {
        #[cfg(feature = "sign")]
        file.verify_signature(&[]).map_err(at)?;
        #[cfg(not(feature = "sign"))]
        eprintln!(
            "mim-export: {} is signed, which this build cannot check",
            input.display()
        );
    }
    write_file(&file, format, out).map_err(|e| e.to_string())
}
