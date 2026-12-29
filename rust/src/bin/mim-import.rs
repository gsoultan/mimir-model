//! Converts GGUF, safetensors and ONNX files into `.mim`:
//!
//! ```text
//! mim-import [-o out.mim] [-bench] [-nohash] [-mmap] input.gguf
//! mim-import model.onnx
//! mim-import -graph [-ctx 2048] [-a8=false] [-kv f32] [-slots 1] tinyllama.gguf
//! mim-import -o model.mim model-00001-of-00002.safetensors model-00002-of-00002.safetensors
//! mim-import whisper-small/model.safetensors
//! mim-import -graph -ctx 4096 Qwen2.5-0.5B-Instruct/model.safetensors
//! ```
//!
//! A safetensors checkpoint with a `config.json` beside it is described
//! with that and the other files Hugging Face Transformers keeps there.
//!
//! `-mmap` converts without first reading the input into memory, which
//! `mim::map` explains.

use mim::import::{
    build_llama, from_hugging_face, merge, parse, parse_onnx, Format, HfFiles, LlamaOptions,
    Source, LLAMA_ARCHITECTURES,
};
use mim::{File, Value};
use std::ffi::OsString;
use std::io::{self, Write};
use std::ops::Deref;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

const USAGE: &str = "usage: mim-import [-o out.mim] [-bench] [-nohash] [-mmap] input...
  -a8
    \twith -graph, let runtimes round activations to 8 bits in quantized matrix products (default true)
  -bench
    \treport sizes and load times of the input and the output
  -ctx int
    \twith -graph, the key-value cache length (default: the model's context length)
  -graph
    \tbuild a runnable graph (GGUF or Hugging Face llama, qwen2, qwen3, gemma2, gemma3 or phi3)
  -kv string
    \twith -graph, the key-value cache dtype: f16 or f32 (default f16)
  -mmap
    \tdo not hold the inputs in memory; nobody may change them meanwhile
  -nohash
    \tdo not write section hashes
  -o string
    \toutput file (default: first input with the extension replaced by .mim)
  -slots int
    \twith -graph, the number of sequences the cache holds at once (default 1)";

type Error = Box<dyn std::error::Error>;
type Result<T> = std::result::Result<T, Error>;

struct Options {
    out: Option<PathBuf>,
    bench: bool,
    hash: bool,
    graph: bool,
    mmap: bool,
    llama: LlamaOptions,
    inputs: Vec<PathBuf>,
}

fn main() -> ExitCode {
    let options = match arguments(std::env::args_os().skip(1)) {
        Ok(Some(o)) => o,
        Ok(None) => {
            eprintln!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("mim-import: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&options) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("mim-import: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Reads the arguments: flags first, with one dash or two, and a value after
/// `=` or, but for a boolean's, as the next argument. `None` asks for help.
fn arguments(mut args: impl Iterator<Item = OsString>) -> Result<Option<Options>> {
    let mut o = Options {
        out: None,
        bench: false,
        hash: true,
        graph: false,
        mmap: false,
        llama: LlamaOptions {
            a8: true,
            f16_cache: true,
            slots: 1,
            ..LlamaOptions::default()
        },
        inputs: Vec::new(),
    };
    while let Some(arg) = args.next() {
        let text = arg.to_str().unwrap_or_default();
        if text == "--" {
            break;
        }
        let flag = text.strip_prefix("--").or(text.strip_prefix('-'));
        let Some(flag) = flag.filter(|f| !f.is_empty()) else {
            o.inputs.push(arg.into());
            break;
        };
        let (name, value) = match flag.split_once('=') {
            Some((name, value)) => (name, Some(OsString::from(value))),
            None => (flag, None),
        };
        match name {
            "h" | "help" => return Ok(None),
            "bench" => o.bench = truth(name, value)?,
            "nohash" => o.hash = !truth(name, value)?,
            "graph" => o.graph = truth(name, value)?,
            "mmap" => o.mmap = truth(name, value)?,
            "a8" => o.llama.a8 = truth(name, value)?,
            "o" | "ctx" | "slots" | "kv" => {
                let Some(value) = value.or_else(|| args.next()) else {
                    return Err(format!("flag -{name} needs a value").into());
                };
                let text = value.to_str().unwrap_or_default();
                match name {
                    "o" => o.out = Some(value.into()).filter(|p: &PathBuf| *p != Path::new("")),
                    "ctx" => o.llama.context = number(name, text)?,
                    "slots" => o.llama.slots = number(name, text)?,
                    _ => match text {
                        "f16" => o.llama.f16_cache = true,
                        "f32" => o.llama.f16_cache = false,
                        _ => return Err(format!("-kv {text}: want f16 or f32").into()),
                    },
                }
            }
            _ => return Err(format!("unknown flag -{name}").into()),
        }
    }
    o.inputs.extend(args.map(PathBuf::from));
    if o.inputs.is_empty() {
        return Err("no input".into());
    }
    Ok(Some(o))
}

fn truth(name: &str, value: Option<OsString>) -> Result<bool> {
    match value.as_deref().map(|v| v.to_str().unwrap_or_default()) {
        None | Some("1" | "t" | "T" | "true" | "TRUE" | "True") => Ok(true),
        Some("0" | "f" | "F" | "false" | "FALSE" | "False") => Ok(false),
        Some(v) => Err(format!("-{name}={v}: want true or false").into()),
    }
}

fn number(name: &str, text: &str) -> Result<u64> {
    text.parse()
        .map_err(|_| format!("-{name} {text}: want a whole number of 0 or more").into())
}

/// Reads an input by its extension (`.onnx`) or its first bytes.
fn source<'a>(path: &Path, b: &'a [u8]) -> Result<Source<'a>> {
    let onnx = path
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("onnx"));
    let s = if onnx { parse_onnx(b) } else { parse(b) };
    s.map_err(|e| format!("{}: {e}", path.display()).into())
}

/// A file, read or mapped into memory.
enum Bytes {
    Read(Vec<u8>),
    Mapped(mim::Mapped),
}

impl Deref for Bytes {
    type Target = [u8];

    fn deref(&self) -> &[u8] {
        match self {
            Bytes::Read(b) => b,
            Bytes::Mapped(b) => b,
        }
    }
}

fn load(path: &Path, mmap: bool) -> Result<Bytes> {
    let b = match mmap {
        true => mim::map(path).map(Bytes::Mapped),
        false => mim::read(path).map(Bytes::Read),
    };
    b.map_err(|e| format!("{}: {e}", path.display()).into())
}

fn default_output(input: &Path) -> PathBuf {
    let known = [".gguf", ".safetensors", ".onnx"];
    let name = input.file_name().unwrap_or_default();
    match name.to_str() {
        Some(n) if known.iter().any(|ext| n.ends_with(ext)) => input.with_extension("mim"),
        _ => {
            let mut all = input.as_os_str().to_owned();
            all.push(".mim");
            all.into()
        }
    }
}

fn run(o: &Options) -> Result<()> {
    let start = Instant::now();
    let Some(first) = o.inputs.first() else {
        return Err("no input".into());
    };
    let out = o.out.clone().unwrap_or_else(|| default_output(first));
    let files = o.inputs.iter().map(|p| load(p, o.mmap));
    let files: Vec<Bytes> = files.collect::<Result<_>>()?;
    let each = o.inputs.iter().zip(&files);
    let sources: Vec<Source<'_>> = each.map(|(p, b)| source(p, b)).collect::<Result<_>>()?;
    let mut s = merge(sources)?;
    if s.format == Format::Onnx {
        if files.len() > 1 {
            return Err("an ONNX model is converted on its own".into());
        }
        if o.bench {
            // The import computes some tensors (folded normalisations,
            // transposed weights), so the data is not that of the input.
            return Err("-bench does not support ONNX inputs".into());
        }
    }
    let mut note = String::new();
    if s.format == Format::Safetensors {
        let dir = first.parent().unwrap_or(Path::new(""));
        if let Some(arch) = hugging_face(&mut s, dir)? {
            note = format!(", a {arch} model described by its config.json");
        }
    }
    if o.graph {
        let known = match s.metadata.0.get("general.architecture") {
            Some(Value::String(a)) => LLAMA_ARCHITECTURES.contains(&a.as_str()),
            _ => false,
        };
        if s.format != Format::Gguf && !(s.format == Format::Safetensors && known) {
            return Err(
                "-graph needs a GGUF input or a Hugging Face checkpoint of a language model".into(),
            );
        }
        let c = build_llama(&mut s, &o.llama)?;
        note = format!(
            ", {} graph: {} layers, {} heads ({} key-value), context {}",
            c.arch, c.layers, c.heads, c.kv_heads, c.context
        );
        if c.slots > 1 {
            note += &format!(" in each of {} slots", c.slots);
        }
    }
    s.write_file(&out, o.hash)?;
    let size = std::fs::metadata(&out)?.len();
    let mut w = io::stdout().lock();
    writeln!(
        w,
        "wrote {}: {} tensors from {}, {size} bytes ({}){note}",
        out.display(),
        s.tensors.len(),
        s.format.name(),
        time(start.elapsed(), 3)
    )?;
    if !o.bench {
        return Ok(());
    }
    let input: usize = files.iter().map(|b| b.len()).sum();
    let format = s.format.name();
    drop(s);
    drop(files);

    // The work a loader has to do before inference: open and check the
    // file, and read every tensor byte.
    let start = Instant::now();
    let mut before = 0;
    for p in &o.inputs {
        let b = load(p, o.mmap)?;
        for t in &source(p, &b)?.tensors {
            before ^= touch(&t.data);
        }
    }
    let input_time = start.elapsed();
    let start = Instant::now();
    let mut after = 0;
    let b = load(&out, o.mmap)?;
    let f = File::parse(&b)?;
    for t in f.tensors() {
        after ^= touch(f.tensor_data(&t));
    }
    let output_time = start.elapsed();
    if before != after {
        let out = out.display();
        return Err(format!("tensor data read back from {out} differs from the input").into());
    }
    writeln!(w, "{:<12} {:>14} {:>14}", "", "size (bytes)", "open+read")?;
    writeln!(w, "{format:<12} {input:>14} {:>14}", time(input_time, 6))?;
    writeln!(w, "{:<12} {size:>14} {:>14}", "mim", time(output_time, 6))?;
    Ok(())
}

/// Describes `s` with the side files in `dir` and gives its architecture,
/// or `None` if there is no `config.json`.
fn hugging_face(s: &mut Source<'_>, dir: &Path) -> Result<Option<&'static str>> {
    let read = |name: &str| match std::fs::read(dir.join(name)) {
        Ok(b) => Ok(Some(b)),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(format!("{}: {e}", dir.join(name).display())),
    };
    let config = read("config.json")?;
    let generation_config = read("generation_config.json")?;
    let preprocessor = read("preprocessor_config.json")?;
    let tokenizer = read("tokenizer.json")?;
    let tokenizer_config = read("tokenizer_config.json")?;
    let sentence_transformers = read("config_sentence_transformers.json")?;
    let pooling = read("1_Pooling/config.json")?;
    if config.is_none() {
        return Ok(None);
    }
    let files = HfFiles {
        config: config.as_deref(),
        generation_config: generation_config.as_deref(),
        preprocessor: preprocessor.as_deref(),
        tokenizer: tokenizer.as_deref(),
        tokenizer_config: tokenizer_config.as_deref(),
        sentence_transformers: sentence_transformers.as_deref(),
        pooling: pooling.as_deref(),
    };
    Ok(Some(from_hugging_face(s, &files)?))
}

/// Reads one byte of each cache line, and gives their exclusive or.
fn touch(b: &[u8]) -> u8 {
    b.iter().step_by(64).fold(0, |s, x| s ^ x)
}

/// Seconds, milliseconds or microseconds, whichever reads best, to a whole
/// number of the unit of `digits` decimals of a second.
fn time(d: Duration, digits: usize) -> String {
    let s = d.as_secs_f64();
    let (n, places, unit) = match s {
        _ if s >= 1.0 => (s, digits, "s"),
        _ if s >= 1e-3 || digits <= 3 => (s * 1e3, digits.saturating_sub(3), "ms"),
        _ => (s * 1e6, 0, "µs"),
    };
    let text = format!("{n:.places$}");
    let short = match text.contains('.') {
        true => text.trim_end_matches('0').trim_end_matches('.'),
        false => &text,
    };
    format!("{short}{unit}")
}
