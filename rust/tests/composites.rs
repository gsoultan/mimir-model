//! The standard library's composites give the bits of their canonical
//! bodies: interp/digest_test.go runs those on the same operands and checks
//! the same digests, in testdata/composites.txt.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use common::graphs::{float, int, ints, named, string, Build};
use mim::graph::{Attr, AttrBuf, AttrValue};
use mim::interp::{supported, Program};
use mim::kernels::eval;
use mim::{DType, File, Opcode, Sha256, Tensor, TensorRef};

struct Rand(u64);

impl Rand {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// As digestOperand in Go.
    fn operand(&mut self, spec: &str) -> Tensor {
        let (dt, shape) = typ(spec);
        let mut t = Tensor::zeros(dt, &shape).unwrap();
        let n: usize = shape.iter().product();
        let value = |v: u64| ((v >> 44) as f64 - (1 << 19) as f64) / (1 << 17) as f64;
        if dt.is_block() {
            let src: Vec<f32> = (0..n).map(|_| value(self.next()) as f32).collect();
            mim::quantize(dt, &src, &mut t.data).unwrap();
            return t;
        }
        let below: Option<u64> = spec.split_once('@').map(|(_, n)| n.parse().unwrap());
        let w = dt.block_bytes() as usize;
        if is_float(dt) {
            let mut wide = Tensor::zeros(DType::F64, &shape).unwrap();
            for b in wide.data.chunks_mut(8) {
                b.copy_from_slice(&value(self.next()).to_le_bytes());
            }
            let to = Attr {
                key: "to",
                value: AttrValue::DType(dt),
            };
            eval(Opcode::CAST, [to], &[wide.view()], &mut t.view_mut()).unwrap();
            return t;
        }
        for b in t.data.chunks_mut(w) {
            let mut v = self.next();
            if dt == DType::BOOL {
                v >>= 63;
            } else if let Some(n) = below {
                v = (v >> 32) % n;
            }
            b.copy_from_slice(&v.to_le_bytes()[..w]);
        }
        t
    }
}

fn typ(spec: &str) -> (DType, Vec<usize>) {
    let spec = spec.split('@').next().unwrap();
    let (name, dims) = spec.split_once(':').unwrap();
    let dims = dims.split(',').map(|d| d.parse().unwrap()).collect();
    (DType::parse(name).unwrap(), dims)
}

fn is_float(dt: DType) -> bool {
    let floats = "f64 f32 f16 bf16 f8_e4m3 f8_e5m2";
    floats.split(' ').any(|n| n == dt.name())
}

fn attr(spec: &str) -> AttrBuf {
    let (key, v) = spec.split_once('=').unwrap();
    let (kind, v) = v.split_once(':').unwrap();
    match kind {
        "i" => int(key, v.parse().unwrap()),
        "f" => float(key, v.parse().unwrap()),
        "s" => string(key, v),
        "l" => ints(
            key,
            &v.split(',').map(|x| x.parse().unwrap()).collect::<Vec<_>>(),
        ),
        _ => panic!("{spec}"),
    }
}

fn digest(t: TensorRef<'_>) -> String {
    let w = t.dtype.block_bytes() as usize;
    let mut h = Sha256::new();
    for b in t.data.chunks(w) {
        let mut v = [0; 8];
        v[..w].copy_from_slice(b);
        let bits = u64::from_le_bytes(v);
        // The exponent all ones, and a mantissa.
        let nan = |exp: u32, mant: u32| bits << (64 - exp - mant) > !0 << (64 - exp);
        let is_nan = match t.dtype {
            DType::F64 => f64::from_bits(bits).is_nan(),
            DType::F32 => nan(8, 23),
            DType::F16 => nan(5, 10),
            DType::BF16 => nan(8, 7),
            _ => false,
        };
        h.update(&if is_nan { [0xFF; 8] } else { v });
    }
    common::hex(&h.finish()[..8])
}

#[test]
fn composites_match_their_canonical_bodies() {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../testdata/composites.txt");
    let text = std::fs::read_to_string(path).unwrap();
    let mut r = Rand(0x9e37_79b9_7f4a_7c15);
    let (mut cases, mut failures) = (0, vec![]);
    let mut seen = std::collections::BTreeSet::new();
    for line in text.lines() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        cases += 1;
        let f: Vec<&str> = line.split('|').map(str::trim).collect();
        seen.insert(f[0]);
        let mut b = Build::new();
        let operands: Vec<Tensor> = f[2].split(' ').map(|s| r.operand(s)).collect();
        let dims = |s: &[usize]| s.iter().map(|&d| d as i64).collect::<Vec<_>>();
        let ids: Vec<u32> = operands
            .iter()
            .enumerate()
            .map(|(i, t)| b.input(0, &format!("in{i}"), t.dtype, &dims(&t.shape)))
            .collect();
        let outs: Vec<u32> = f[3]
            .split(' ')
            .map(|s| {
                let (dt, shape) = typ(s);
                b.temp(dt, &dims(&shape))
            })
            .collect();
        let attrs = f[1].split_whitespace().map(attr).collect();
        b.push(0, Opcode::CALL, &ids, &outs, named(f[0], attrs));
        for (i, id) in outs.iter().enumerate() {
            b.output(0, &format!("out{i}"), *id);
        }
        let bytes = b.bytes();
        let names: Vec<String> = (0..ids.len()).map(|i| format!("in{i}")).collect();
        let feeds: Vec<(&str, TensorRef<'_>)> = names
            .iter()
            .zip(&operands)
            .map(|(n, t)| (n.as_str(), t.view()))
            .collect();
        let file = File::parse(&bytes).unwrap();
        let program = Program::load(&file).unwrap();
        let mut session = program.session().unwrap();
        // The second run finds the first one's leftovers in its buffers.
        for run in 0..2 {
            let got = match session.run(&feeds) {
                Ok(out) => {
                    let got: Vec<String> = out.iter().map(|(_, t)| digest(t)).collect();
                    got.join(" ")
                }
                Err(e) => e.to_string(),
            };
            if got != f[4] {
                failures.push(format!("run {run}: {line}: {got}"));
                break;
            }
        }
    }
    assert!(cases > 250, "only {cases} cases");
    // The Go interpreter has no bodies for these; tests/interp.rs has them.
    let only_here = ["log.v1", "log_softmax.v1", "rsqrt.v1", "variance.v1"];
    for key in supported() {
        assert!(
            seen.contains(key) || only_here.contains(key),
            "{key} is not tested"
        );
    }
    assert!(
        failures.is_empty(),
        "{} of {cases} fail:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
