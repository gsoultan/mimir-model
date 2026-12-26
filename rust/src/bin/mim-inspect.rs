//! Prints what a `.mim` file holds: its layout, tensors, metadata and
//! graph. The output is that of the Go tool of the same name. Of a file at an
//! `http://`, `https://` or `s3://` URL it only fetches what it prints.

#[path = "shared/text.rs"]
mod text;

use mim::graph::{AttrValue, Graph, Run, Value};
use mim::interp::Until;
use mim::remote::{is_url, Remote};
use mim::{File, HashAlg, SectionKind, ValueRef};
use std::io::{self, BufWriter, Write};
use std::process::ExitCode;
use text::{quote, utc};

const USAGE: &str = "usage: mim-inspect [-verify] [-graph] [-meta] file.mim";

const BANNER: &str = "
  ╔══════════════════════════════╗
  ║  mim — crafted with care by  ║
  ║    Gembit Soultan Shirazi    ║
  ╚══════════════════════════════╝
";

#[derive(Default)]
struct Options {
    verify: bool,
    graph: bool,
    meta: bool,
}

fn main() -> ExitCode {
    let mut o = Options::default();
    let mut paths = Vec::new();
    for arg in std::env::args_os().skip(1) {
        // Flags come first, with one dash or two, as Go's tools take them.
        let flag = arg.to_str().filter(|_| paths.is_empty());
        match flag.and_then(|a| a.strip_prefix("--").or(a.strip_prefix('-'))) {
            Some("verify") => o.verify = true,
            Some("graph") => o.graph = true,
            Some("meta") => o.meta = true,
            Some("gembit") => {
                print!("{BANNER}");
                return ExitCode::SUCCESS;
            }
            Some("h" | "help") => {
                eprintln!(
                    "{USAGE}\n  -graph\n    \tprint the graph\n  -meta\n    \t\
                     print metadata\n  -verify\n    \tverify section hashes"
                );
                return ExitCode::SUCCESS;
            }
            Some(other) if !other.is_empty() => {
                eprintln!("unknown flag -{other}\n{USAGE}");
                return ExitCode::from(2);
            }
            _ => paths.push(arg),
        }
    }
    let [path] = paths.as_slice() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    let mut out = BufWriter::new(io::stdout().lock());
    let done = inspect(&mut out, path.as_ref(), &o).and_then(|()| Ok(out.flush()?));
    match done {
        Ok(()) => ExitCode::SUCCESS,
        // Whoever read the output has seen enough.
        Err(e)
            if e.downcast_ref::<io::Error>()
                .is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe) =>
        {
            ExitCode::SUCCESS
        }
        Err(e) => {
            let _ = out.flush();
            eprintln!("{e}");
            ExitCode::FAILURE
        }
    }
}

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn inspect(w: &mut impl Write, path: &std::path::Path, o: &Options) -> Result<()> {
    // The weights are only read to be hashed.
    let bytes = match (path.to_str().filter(|p| is_url(p)), o.verify) {
        (Some(url), verify) => {
            let mut remote = Remote::open(url, &Until::default())?;
            if verify {
                remote.fetch_all(&Until::default())?;
            }
            remote.into_bytes()
        }
        (None, true) => mim::read(path)?,
        (None, false) => mim::read_outline(path)?,
    };
    let f = File::parse(&bytes)?;
    let p = f.preamble();
    writeln!(
        w,
        "mim {}.{}  file {} bytes  data alignment {}\nindex  @{} +{}\nweights @{} +{}\nsections:",
        p.major,
        p.minor,
        p.file_length,
        p.data_alignment,
        p.index_offset,
        p.index_length,
        p.data_offset,
        p.data_length
    )?;
    for s in f.sections().iter() {
        let kind = s.kind.to_string();
        let required = if s.required() { " required" } else { "" };
        write!(w, "  {kind:<13} @{} +{}{required}  ", s.offset, s.length)?;
        if s.hash_alg == HashAlg::SHA256 {
            write!(w, "sha256 ")?;
            for b in s.hash.iter().take(4) {
                write!(w, "{b:02x}")?;
            }
            writeln!(w, "…")?;
        } else {
            writeln!(w, "no hash")?;
        }
    }
    let signed = f.section(SectionKind::SIGNATURE).is_some();
    if signed {
        let sig = f.signature()?;
        write!(w, "signed by key ")?;
        for b in sig.key_id() {
            write!(w, "{b:02x}")?;
        }
        if !sig.signer.is_empty() {
            write!(w, " ({})", quote(sig.signer))?;
        }
        if let Some(t) = sig.time {
            write!(w, " at {}", utc(t))?;
        }
        writeln!(w)?;
    }
    if o.verify {
        f.verify_hashes()?;
        writeln!(w, "hashes ok")?;
        #[cfg(feature = "sign")]
        if signed {
            f.verify_signature(&[])?;
            writeln!(w, "signature ok")?;
        }
    }
    writeln!(w, "tensors: {}", f.num_tensors())?;
    for t in f.tensors() {
        let shape = list(t.shape.dims());
        writeln!(
            w,
            "  {:<40} {:<12} {shape}  @{} +{}",
            t.name,
            t.dtype.name(),
            t.offset,
            t.length
        )?;
    }
    if o.meta {
        writeln!(w, "metadata:")?;
        for (k, v) in f.metadata()?.iter() {
            write!(w, "  {k} = ")?;
            // At most 100 bytes, which may end inside a character.
            let text = value(&v, 100);
            match text.as_bytes().get(..100) {
                Some(start) if text.len() > 100 => {
                    w.write_all(start)?;
                    writeln!(w, "…")?;
                }
                _ => writeln!(w, "{text}")?,
            }
        }
    }
    if o.graph {
        print_graph(w, &f.graph()?)?;
    }
    #[cfg(not(feature = "sign"))]
    if o.verify && signed {
        return Err("the hashes match, but this build cannot verify the signature".into());
    }
    Ok(())
}

/// A list as Go prints one.
fn list<T: ToString>(items: impl IntoIterator<Item = T>) -> String {
    format!("[{}]", join(items, " "))
}

fn join<T: ToString>(items: impl IntoIterator<Item = T>, sep: &str) -> String {
    let all: Vec<String> = items.into_iter().map(|i| i.to_string()).collect();
    all.join(sep)
}

/// A metadata value as Go prints it, or a little more than its first
/// `most` bytes.
fn value(v: &ValueRef<'_>, most: usize) -> String {
    // Each item takes at least a space.
    let n = most + 1;
    match v {
        ValueRef::Int(v) => v.to_string(),
        ValueRef::Uint(v) => v.to_string(),
        ValueRef::Float(v) => float(*v),
        ValueRef::Bool(v) => v.to_string(),
        ValueRef::String(v) => v.to_string(),
        ValueRef::Bytes(v) => list(v.iter().take(n)),
        ValueRef::Ints(v) => list(v.ints().take(n)),
        ValueRef::Floats(v) => list(v.floats().take(n).map(float)),
        ValueRef::Strings(v) => list(v.iter().take(n)),
    }
}

/// A float as Go's %g: the shortest digits that give it back, with an
/// exponent below 1e-4 and from 1e+06.
fn float(v: f64) -> String {
    if v.is_nan() {
        return "NaN".into();
    }
    if v.is_infinite() {
        return if v > 0.0 { "+Inf" } else { "-Inf" }.into();
    }
    let e = format!("{v:e}");
    let (digits, exp) = e.split_once('e').unwrap_or((&e, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    if (-4..6).contains(&exp) {
        return v.to_string();
    }
    let sign = if exp < 0 { '-' } else { '+' };
    format!("{digits}e{sign}{:02}", exp.abs())
}

fn print_graph(w: &mut impl Write, g: &Graph<'_>) -> Result<()> {
    writeln!(
        w,
        "graph: primitives v{}, stdlib v{}, {} values, {} subgraphs, {} composites",
        g.primitive_version(),
        g.stdlib_version(),
        g.num_values(),
        g.num_subgraphs(),
        g.composites().len()
    )?;
    let syms: Vec<_> = g.sym_dims().collect();
    for (i, s) in syms.iter().enumerate() {
        writeln!(w, "  symdim {i} {} bound {}", s.name, s.bound)?;
    }
    let one = |id: u32| {
        let Some(v): Option<Value<'_>> = g.value(id as usize) else {
            return format!("%{id}");
        };
        let name = match v.name {
            "" => format!("%{id}"),
            name => name.into(),
        };
        let dims = v.shape.dims().map(|d| {
            let sym = d.sym_index().and_then(|i| syms.get(i));
            sym.map_or_else(|| d.0.to_string(), |s| s.name.into())
        });
        format!("{name}:{}[{}]", v.dtype, join(dims, ","))
    };
    let all = |ids: Run<'_>| join(ids.iter().map(one), ", ");
    for (i, sg) in g.subgraphs().enumerate() {
        writeln!(
            w,
            "subgraph {i} ({}) -> ({})",
            all(sg.inputs()),
            all(sg.outputs())
        )?;
        for op in sg.ops() {
            let attrs = op.attrs().map(|a| {
                let v = match a.value {
                    AttrValue::Int(v) => v.to_string(),
                    AttrValue::Ints(v) => list(v.iter()),
                    AttrValue::Float(v) => float(v),
                    AttrValue::String(v) => quote(v),
                    AttrValue::DType(v) => v.to_string(),
                    AttrValue::Subgraph(v) => format!("subgraph {v}"),
                };
                format!("{}={v}", a.key)
            });
            writeln!(
                w,
                "  {} = {}[{}]({})",
                all(op.outputs()),
                op.opcode(),
                join(attrs, ", "),
                all(op.inputs())
            )?;
        }
    }
    for c in g.composites() {
        writeln!(
            w,
            "composite {}.v{} = subgraph {}",
            c.name, c.version, c.subgraph
        )?;
    }
    for u in g.updates() {
        let zero = g.value(u.variable as usize).is_some_and(|v| v.zero_init);
        let start = if zero { " (starts as zeros)" } else { "" };
        writeln!(w, "update {} <- {}{start}", one(u.variable), one(u.value))?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_print_as_in_go() {
        for (v, want) in [
            (1e6, "1e+06"),
            (123_456_789.0, "1.23456789e+08"),
            (999_999.5, "999999.5"),
            (1e21, "1e+21"),
            (1e-4, "0.0001"),
            (1.5e-7, "1.5e-07"),
            (-2.0, "-2"),
            (0.1, "0.1"),
            (0.0, "0"),
            (1e100, "1e+100"),
            (f64::NAN, "NaN"),
            (f64::INFINITY, "+Inf"),
            (f64::NEG_INFINITY, "-Inf"),
        ] {
            assert_eq!(float(v), want);
        }
        assert_eq!(quote("a\"\\\n\u{1}\u{85}é"), r#""a\"\\\n\x01\u0085é""#);
        assert_eq!(utc(951_827_696), "2000-02-29 12:34:56Z");
        assert_eq!(utc(1_766_275_199), "2025-12-20 23:59:59Z");
        assert_eq!(utc(1), "1970-01-01 00:00:01Z");
    }
}
