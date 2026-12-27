//! Generates text with a language model stored as a `.mim` file with a
//! graph, such as one written by `mim-import -graph`:
//!
//! ```text
//! mim-run -m tinyllama.mim -p "Once upon a time" [-n 64] [-temp 0] [-seed 1] [-threads 0] [-ref] [-cache dir] [-mmap]
//! ```
//!
//! The prompt is run through the graph in one step, then each new token in
//! one of its own. The most likely token is chosen, or with `-temp` one is
//! drawn from the 40 most likely. The flags are those of the Go tool of the
//! same name, `-threads`, `-cache` and
//! `-mmap`. The model can also be at an `http://`,
//! `https://` or `s3://` URL, of which only what the graph uses is fetched,
//! or the whole once with `-cache`.

use mim::generate::{LanguageModel, Sampler};
use mim::interp::{Program, Until};
use mim::remote::{download, is_url, Remote};
use mim::tokenizer::Encoder;
use mim::File;
use std::ffi::OsString;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::{Duration, Instant};

const USAGE: &str =
    "usage: mim-run -m model.mim -p prompt [-n 64] [-temp 0] [-seed 1] [-threads 0] [-ref] [-cache dir] [-mmap]
  -cache dir
    \tkeep models from URLs in this directory, and use them from there
  -m string
    \tmodel file or URL (.mim with a graph)
  -mmap
    \tread the model file only as it is used; it must not change meanwhile
  -n int
    \tnumber of tokens to generate (default 64)
  -p string
    \tprompt
  -ref
    \trun composites exactly as the standard library defines them (slow)
  -seed int
    \trandom seed for sampling (default 1)
  -temp float
    \tsampling temperature; 0 picks the most likely token
  -threads int
    \tthreads to compute on; 0 takes one per core";

type Error = Box<dyn std::error::Error>;
type Result<T> = std::result::Result<T, Error>;

struct Options {
    model: PathBuf,
    cache: Option<PathBuf>,
    prompt: String,
    tokens: usize,
    temperature: f64,
    seed: i64,
    threads: usize,
    exact: bool,
    map: bool,
}

fn main() -> ExitCode {
    let options = match arguments(std::env::args_os().skip(1)) {
        Ok(Some(o)) => o,
        Ok(None) => {
            eprintln!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        Err(e) => {
            eprintln!("mim-run: {e}\n{USAGE}");
            return ExitCode::from(2);
        }
    };
    match run(&options) {
        Ok(stats) => {
            eprintln!("{stats}");
            ExitCode::SUCCESS
        }
        // Whoever read the text has seen enough.
        Err(e)
            if e.downcast_ref::<io::Error>()
                .is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe) =>
        {
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("mim-run: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Reads the arguments as Go's tools take them: with one dash or two, and a
/// value after `=` or as the next argument. `None` asks for help.
fn arguments(mut args: impl Iterator<Item = OsString>) -> Result<Option<Options>> {
    let mut o = Options {
        model: PathBuf::new(),
        cache: None,
        prompt: String::new(),
        tokens: 64,
        temperature: 0.0,
        seed: 1,
        threads: 0,
        exact: false,
        map: false,
    };
    while let Some(arg) = args.next() {
        let text = arg.to_str().unwrap_or_default();
        let flag = text.strip_prefix("--").or(text.strip_prefix('-'));
        let Some(flag) = flag.filter(|f| !f.is_empty()) else {
            return Err(format!("unexpected argument {}", arg.display()).into());
        };
        let (name, value) = match flag.split_once('=') {
            Some((name, value)) => (name, Some(OsString::from(value))),
            None => (flag, None),
        };
        match name {
            "h" | "help" => return Ok(None),
            "ref" | "mmap" => {
                let on = match value.as_deref().map(|v| v.to_str().unwrap_or_default()) {
                    None | Some("1" | "t" | "T" | "true" | "TRUE" | "True") => true,
                    Some("0" | "f" | "F" | "false" | "FALSE" | "False") => false,
                    Some(v) => return Err(format!("-{name}={v}: want true or false").into()),
                };
                match name {
                    "ref" => o.exact = on,
                    _ => o.map = on,
                }
            }
            "m" | "cache" | "p" | "n" | "temp" | "seed" | "threads" => {
                let Some(value) = value.or_else(|| args.next()) else {
                    return Err(format!("flag -{name} needs a value").into());
                };
                if name == "m" {
                    o.model = value.into();
                    continue;
                }
                if name == "cache" {
                    o.cache = Some(value.into());
                    continue;
                }
                let Some(text) = value.to_str() else {
                    return Err(format!("-{name}: the value is not UTF-8").into());
                };
                let wrong = |_| format!("-{name} {text}: want a whole number");
                match name {
                    "p" => o.prompt = text.into(),
                    "n" => o.tokens = text.parse().map_err(wrong)?,
                    "seed" => o.seed = text.parse().map_err(wrong)?,
                    "threads" => o.threads = text.parse().map_err(wrong)?,
                    _ => {
                        o.temperature = text
                            .parse()
                            .map_err(|_| format!("-{name} {text}: want a number"))?
                    }
                }
            }
            _ => return Err(format!("unknown flag -{name}").into()),
        }
    }
    if o.model.as_os_str().is_empty() {
        return Err("no model".into());
    }
    Ok(Some(o))
}

/// Writes the prompt and the text that follows to standard output, and
/// returns how long it took.
fn run(o: &Options) -> Result<String> {
    let start = Instant::now();
    let open = |path: &Path| match o.map {
        true => mim::map(path).map(|m| {
            m.prefetch();
            (Some(m), Vec::new())
        }),
        false => mim::read(path).map(|r| (None, r)),
    };
    let (mapped, read) = match (o.model.to_str().filter(|m| is_url(m)), &o.cache) {
        (Some(url), Some(dir)) => open(&download(url, dir, &Until::default())?)?,
        (Some(url), None) => {
            let mut remote = Remote::open(url, &Until::default())?;
            remote.fetch_graph(&Until::default())?;
            (None, remote.into_bytes())
        }
        (None, _) => open(&o.model)?,
    };
    let file = File::parse(mapped.as_deref().unwrap_or(&read))?;
    let program = Program::load(&file)?.fast_paths(!o.exact);
    let model = LanguageModel::with_program(&file, program)?;
    let loaded = start.elapsed();

    let tok = model.tokenizer();
    let mut ids = Vec::new();
    tok.encode(&o.prompt, true, &mut Encoder::new(), &mut ids)?;
    if ids.is_empty() {
        return Err("empty prompt".into());
    }
    if ids.len() >= model.context() {
        return Err(format!(
            "the prompt has {} tokens; the context holds {}",
            ids.len(),
            model.context()
        )
        .into());
    }
    let mut sampler = Sampler::new(o.temperature, o.seed as u64);
    let mut out = Text::new(io::stdout());
    out.write(o.prompt.as_bytes())?;
    model.program().with_threads(o.threads, |threads| {
        let mut g = model.generation(threads.session()?);
        let start = Instant::now();
        let mut logits = g.feed(&ids)?;
        let read = start.elapsed();
        let start = Instant::now();
        let mut made = 0;
        while made < o.tokens {
            let next = sampler.pick(logits);
            if next == tok.eos() {
                break;
            }
            made += 1;
            out.write(tok.piece(next))?;
            if made == o.tokens || g.position() >= model.context() {
                break;
            }
            logits = g.feed(&[next])?;
        }
        let wrote = start.elapsed();
        out.end()?;
        Ok(format!(
            "load {}; prompt {} tokens in {} ({:.1} tok/s); generated {made} tokens in {} ({:.2} tok/s)",
            short(loaded),
            ids.len(),
            short(read),
            rate(ids.len(), read),
            short(wrote),
            // The first came with the prompt.
            rate(made.saturating_sub(1), wrote)
        ))
    })
}

fn rate(n: usize, t: Duration) -> f64 {
    match t.as_secs_f64() {
        0.0 => 0.0,
        s => n as f64 / s,
    }
}

fn short(t: Duration) -> String {
    match t.as_millis() {
        ms @ ..1000 => format!("{ms}ms"),
        _ => format!("{:.3}s", t.as_secs_f64()),
    }
}

/// Text as it comes, held back while a token ends inside a character.
struct Text<W> {
    to: W,
    held: Vec<u8>,
}

impl<W: Write> Text<W> {
    fn new(to: W) -> Text<W> {
        Text {
            to,
            held: Vec::new(),
        }
    }

    fn write(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.held.extend_from_slice(bytes);
        let mut whole = 0;
        while let Some(rest) = self.held.get(whole..) {
            match std::str::from_utf8(rest) {
                Ok(_) => whole = self.held.len(),
                // Bytes that are no character go out as they are.
                Err(e) => match e.error_len() {
                    Some(n) => {
                        whole += e.valid_up_to() + n;
                        continue;
                    }
                    None => whole += e.valid_up_to(),
                },
            }
            break;
        }
        self.to
            .write_all(self.held.get(..whole).unwrap_or_default())?;
        self.held.drain(..whole);
        self.to.flush()
    }

    fn end(&mut self) -> io::Result<()> {
        self.held.push(b'\n');
        self.to.write_all(&self.held)?;
        self.held.clear();
        self.to.flush()
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn characters_come_out_whole() {
        let mut t = Text::new(Vec::new());
        for (piece, seen) in [
            (&b"a\xe2"[..], &b"a"[..]),
            (b"\x82", b"a"),
            (b"\xacb", "a€b".as_bytes()),
            (b"\xff\xf0", b"a\xe2\x82\xacb\xff"),
            (b"c", b"a\xe2\x82\xacb\xff\xf0c"),
            (b"\xc3", b"a\xe2\x82\xacb\xff\xf0c"),
        ] {
            t.write(piece).unwrap();
            assert_eq!(t.to, seen);
        }
        t.end().unwrap();
        assert_eq!(t.to, b"a\xe2\x82\xacb\xff\xf0c\xc3\n");
    }
}
