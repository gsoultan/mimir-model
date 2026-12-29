//! Measures how fast model files load and how much memory loading takes, for
//! mim, GGUF and safetensors files alike:
//!
//! ```text
//! mim-bench [-runs 5] [-cold] model.gguf model.safetensors model.mim ...
//! ```
//!
//! Each run is a process of its own, so that its memory starts from nothing.
//! It maps the file and reads its header, with the metadata and, if there is
//! one, the graph ready to run; and then reads every tensor, which is what a
//! loader has to do before the first token. The table gives the medians:
//!
//! ```text
//! open    time to map the file and read the header, metadata and graph
//! read    time to then read a byte of every cache line of every tensor
//! anon    the memory that is the process's own, after reading
//! mapped  the memory that is the file, shared by all who map it
//! ```
//!
//! With `-cold`, which is for Linux, the system first forgets what it has in
//! memory of the file, so reading includes the disk.

use mim::import::parse;
use mim::interp::Program;
use mim::{File, SectionKind};
use std::ffi::{OsStr, OsString};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitCode};
use std::time::Instant;

const USAGE: &str = "usage: mim-bench [-runs 5] [-cold] file...
  -cold
    \tdrop each file from the system's memory before each run (Linux)
  -runs int
    \truns per file (default 5)";

type Result<T> = std::result::Result<T, String>;

#[derive(Default)]
struct Options {
    runs: usize,
    cold: bool,
    /// Measure one load of one file and print it for the parent process.
    child: bool,
    files: Vec<PathBuf>,
}

fn main() -> ExitCode {
    let options = match arguments(std::env::args_os().skip(1)) {
        Ok(Some(o)) => o,
        Ok(None) => {
            eprintln!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("mim-bench: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    let done = match (options.child, options.files.as_slice()) {
        (true, [file]) => measure(file, options.cold).map(|run| println!("{}", run.line())),
        _ => compare(&options),
    };
    match done {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("mim-bench: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Flags come first, with one dash or two. `None` asks for help.
fn arguments(mut args: impl Iterator<Item = OsString>) -> Result<Option<Options>> {
    let mut o = Options {
        runs: 5,
        ..Options::default()
    };
    while let Some(arg) = args.next() {
        let text = arg.to_str().unwrap_or_default();
        if text == "--" {
            break;
        }
        let flag = text.strip_prefix("--").or(text.strip_prefix('-'));
        let Some(flag) = flag.filter(|f| !f.is_empty()) else {
            o.files.push(arg.into());
            break;
        };
        match flag {
            "h" | "help" => return Ok(None),
            "cold" => o.cold = true,
            "child" => o.child = true,
            _ => {
                let value = match flag.split_once('=') {
                    Some(("runs", value)) => value.to_owned(),
                    None if flag == "runs" => {
                        let value = args.next().ok_or("flag -runs needs a value")?;
                        value.to_string_lossy().into_owned()
                    }
                    _ => return Err(format!("unknown flag -{flag}")),
                };
                let runs = value.parse().ok().filter(|n| *n > 0);
                o.runs = runs.ok_or(format!("-runs {value}: want a number of 1 or more"))?;
            }
        }
    }
    o.files.extend(args.map(PathBuf::from));
    match o.files.is_empty() {
        true => Err("no file".into()),
        false => Ok(Some(o)),
    }
}

/// One load of one file. What the system does not tell is none.
#[derive(Clone, Default)]
struct Run {
    format: String,
    size: u64,
    tensors: u64,
    open_ns: u64,
    read_ns: u64,
    anon: Option<u64>,
    mapped: Option<u64>,
    /// The exclusive or of the bytes read.
    sum: u64,
}

impl Run {
    fn line(&self) -> String {
        let known = |n: Option<u64>| n.map_or("-".into(), |n| n.to_string());
        format!(
            "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            self.format,
            self.size,
            self.tensors,
            self.open_ns,
            self.read_ns,
            known(self.anon),
            known(self.mapped),
            self.sum
        )
    }

    fn from_line(line: &str) -> Option<Run> {
        let mut fields = line.trim_end().split('\t');
        let format = fields.next()?.to_owned();
        let mut next = || fields.next().map(|f| f.parse::<u64>().ok());
        Some(Run {
            format,
            size: next()??,
            tensors: next()??,
            open_ns: next()??,
            read_ns: next()??,
            anon: next()?,
            mapped: next()?,
            sum: next()??,
        })
    }
}

fn measure(path: &Path, cold: bool) -> Result<Run> {
    let at = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
    if cold {
        forget(path)?;
    }
    let start = Instant::now();
    let bytes = mim::map(path).map_err(|e| at(&e))?;
    let mut run = Run {
        size: bytes.len() as u64,
        ..Run::default()
    };
    let (source, file, program);
    let mut tensors: Vec<&[u8]> = if path.extension() == Some(OsStr::new("mim")) {
        run.format = "mim".into();
        file = File::parse(&bytes).map_err(|e| at(&e))?;
        // A loader needs the tokenizer and the hyperparameters, which are
        // read here of a GGUF or safetensors file too.
        file.metadata().map_err(|e| at(&e))?.to_owned();
        if file.section(SectionKind::GRAPH).is_some() {
            program = Program::load(&file).map_err(|e| at(&e))?;
            std::hint::black_box(&program);
            run.format += " + graph";
        }
        file.tensors().map(|t| file.tensor_data(&t)).collect()
    } else {
        source = parse(&bytes).map_err(|e| at(&e))?;
        run.format = source.format.name().into();
        source.tensors.iter().map(|t| &*t.data).collect()
    };
    run.open_ns = start.elapsed().as_nanos() as u64;

    // In the order of the file, whatever that of its index, so that the
    // system reads ahead for every format.
    tensors.sort_by_key(|t| t.as_ptr());
    let start = Instant::now();
    run.sum = tensors.iter().fold(0, |s, t| s ^ touch(t)).into();
    run.read_ns = start.elapsed().as_nanos() as u64;
    run.tensors = tensors.len() as u64;
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    let kilobytes = |key: &str| {
        let line = status.lines().find_map(|l| l.strip_prefix(key))?;
        let n: u64 = line.trim().strip_suffix(" kB")?.parse().ok()?;
        Some(n << 10)
    };
    run.anon = kilobytes("RssAnon:");
    run.mapped = kilobytes("RssFile:");
    Ok(run)
}

/// Has the system drop what it holds in memory of a file.
fn forget(path: &Path) -> Result<()> {
    if !cfg!(target_os = "linux") {
        return Err("-cold is for Linux only".into());
    }
    let mut from = OsString::from("if=");
    from.push(path);
    // With `count=0`, `nocache` is for all of the file.
    let done = Command::new("dd")
        .arg(from)
        .args(["iflag=nocache", "count=0", "status=none"])
        .status();
    match done {
        Ok(status) if status.success() => Ok(()),
        Ok(status) => Err(format!("dd: {status}")),
        Err(e) => Err(format!("dd: {e}")),
    }
}

/// Reads one byte of each cache line, and gives their exclusive or.
fn touch(b: &[u8]) -> u8 {
    b.iter().step_by(64).fold(0, |s, x| s ^ x)
}

/// Measures a file in a process of its own.
fn spawn(path: &Path, cold: bool) -> Result<Run> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let mut child = Command::new(exe);
    child.arg("-child");
    if cold {
        child.arg("-cold");
    }
    let out = child.arg("--").arg(path).output();
    let out = out.map_err(|e| e.to_string())?;
    if !out.status.success() {
        let said = String::from_utf8_lossy(&out.stderr);
        let said = said.trim();
        return Err(said.strip_prefix("mim-bench: ").unwrap_or(said).into());
    }
    Run::from_line(&String::from_utf8_lossy(&out.stdout))
        .ok_or_else(|| format!("{}: no result", path.display()))
}

fn compare(o: &Options) -> Result<()> {
    let mut rows = String::new();
    for path in &o.files {
        let mut runs = Vec::new();
        for _ in 0..o.runs {
            runs.push(spawn(path, o.cold)?);
        }
        let Some(first) = runs.first() else { continue };
        if runs.iter().any(|r| r.sum != first.sum) {
            let path = path.display();
            return Err(format!("{path}: its tensors changed between runs"));
        }
        let median = |of: fn(&Run) -> Option<u64>| {
            let mut all: Vec<Option<u64>> = runs.iter().map(of).collect();
            all.sort_unstable();
            all.get(all.len() / 2).copied().flatten()
        };
        rows += &format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} |\n",
            path.file_name().unwrap_or_default().to_string_lossy(),
            first.format,
            size(Some(first.size)),
            first.tensors,
            time(median(|r| Some(r.open_ns))),
            time(median(|r| Some(r.read_ns))),
            size(median(|r| r.anon)),
            size(median(|r| r.mapped)),
        );
    }
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    writeln!(
        io::stdout(),
        "median of {} runs, {} file, {}/{}, {cores} cores\n\n\
         | file | format | size | tensors | open | read | anon | mapped |\n\
         | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |\n{}",
        o.runs,
        if o.cold { "cold" } else { "warm" },
        std::env::consts::OS,
        std::env::consts::ARCH,
        rows.trim_end()
    )
    .map_err(|e| e.to_string())
}

fn size(n: Option<u64>) -> String {
    match n {
        None => "unknown".into(),
        Some(n) if n < 1 << 20 => format!("{:.0} KiB", n as f64 / 1024.0),
        Some(n) => format!("{:.1} MiB", n as f64 / f64::from(1 << 20)),
    }
}

fn time(ns: Option<u64>) -> String {
    let ms = ns.unwrap_or(0) as f64 / 1e6;
    match ms {
        _ if ms < 1.0 => format!("{:.0} µs", ms * 1e3),
        _ if ms < 1000.0 => format!("{ms:.2} ms"),
        _ => format!("{:.2} s", ms / 1e3),
    }
}
