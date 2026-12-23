//! LoRA adapter files: the rules of spec/adapters.md, as the Go tests
//! check them.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use mim::adapter::*;
use mim::{is_adapter, lora_metadata, Code, DType, File, GraphBuf, Metadata, SectionKind, Value};
use mim::{Result, Writer};

const BASE: &str = "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";

type Tensor = (String, DType, Vec<u64>);

fn sample() -> Vec<Tensor> {
    let mut out = Vec::new();
    for (target, dt, a, b) in [
        ("blk.0.attn_q.weight", DType::F32, [4, 16], [16, 4]),
        ("blk.0.attn_v.weight", DType::F16, [4, 16], [8, 4]),
        ("blk.1.attn_q.weight", DType::BF16, [2, 16], [16, 2]),
    ] {
        out.push((format!("{target}.lora_a"), dt, a.to_vec()));
        out.push((format!("{target}.lora_b"), dt, b.to_vec()));
    }
    out
}

fn write(md: Option<&Metadata>, tensors: &[Tensor], graph: bool) -> Vec<u8> {
    let zeros = vec![0u8; 1 << 16];
    let md = md.map(|m| m.encode().unwrap());
    let gb = GraphBuf::new().encode().unwrap();
    let mut w = Writer::new();
    for (name, dt, shape) in tensors {
        let n = mim::byte_size(*dt, shape).unwrap() as usize;
        w.add_tensor(name, *dt, shape, &zeros[..n]).unwrap();
    }
    if graph {
        w.add_section(SectionKind::GRAPH, true, &gb).unwrap();
    }
    if let Some(m) = &md {
        w.add_section(SectionKind::METADATA, false, m).unwrap();
    }
    w.to_vec().unwrap()
}

#[test]
fn reads_an_adapter() {
    let bytes = write(Some(&lora_metadata(16.0, Some(BASE))), &sample(), false);
    let f = File::parse(&bytes).unwrap();
    assert!(is_adapter(&f.metadata().unwrap()));
    let a = f.lora().unwrap();
    assert_eq!((a.alpha(), a.base(), a.num_layers()), (16.0, Some(BASE), 3));
    let layers: Vec<_> = a.layers().collect();
    assert_eq!(layers.len(), 3);
    let v = &layers[1];
    assert_eq!(v.target, "blk.0.attn_v.weight");
    assert_eq!((v.rank, v.input, v.output), (4, 16, 8));
    assert_eq!(v.a.dtype, DType::F16);
    assert_eq!(v.b.name, "blk.0.attn_v.weight.lora_b");
    assert_eq!(a.scale(&layers[2]), 8.0);

    // An unnamed base is fine, and so is an integer alpha.
    let mut md = lora_metadata(8.0, None);
    md.insert(KEY_LORA_ALPHA, Value::Int(8));
    let bytes = write(Some(&md), &sample()[..2], false);
    let a = File::parse(&bytes).unwrap().lora().unwrap();
    assert_eq!((a.alpha(), a.base()), (8.0, None));

    // A target may itself look like half a pair.
    let odd = |n: &str, s: [u64; 2]| (n.to_owned(), DType::F32, s.to_vec());
    let tensors = [
        odd("w.lora_a", [1, 2]),
        odd("w.lora_a.lora_a", [1, 3]),
        odd("w.lora_a.lora_b", [4, 1]),
        odd("w.lora_b", [5, 1]),
    ];
    let bytes = write(Some(&md), &tensors, false);
    let a = File::parse(&bytes).unwrap().lora().unwrap();
    let targets: Vec<_> = a.layers().map(|l| (l.target, l.output)).collect();
    assert_eq!(targets, [("w", 5), ("w.lora_a", 4)]);
}

#[test]
fn rejects_what_the_spec_rejects() {
    type EditMd = fn(&mut Metadata);
    let mds: &[(&str, EditMd)] = &[
        ("not an adapter", |m| {
            m.0.remove(KEY_GENERAL_TYPE);
        }),
        ("a model", |m| {
            m.insert(KEY_GENERAL_TYPE, Value::String("model".into()));
        }),
        ("not lora", |m| {
            m.insert(KEY_ADAPTER_TYPE, Value::String("ia3".into()));
        }),
        ("no alpha", |m| {
            m.0.remove(KEY_LORA_ALPHA);
        }),
        ("alpha as string", |m| {
            m.insert(KEY_LORA_ALPHA, Value::String("16".into()));
        }),
        ("zero alpha", |m| {
            m.insert(KEY_LORA_ALPHA, Value::Float(0.0));
        }),
        ("negative alpha", |m| {
            m.insert(KEY_LORA_ALPHA, Value::Int(-1));
        }),
        ("NaN alpha", |m| {
            m.insert(KEY_LORA_ALPHA, Value::Float(f64::NAN));
        }),
        ("infinite alpha", |m| {
            m.insert(KEY_LORA_ALPHA, Value::Float(f64::INFINITY));
        }),
        ("upper-case base", |m| {
            m.insert(KEY_ADAPTER_BASE, Value::String(BASE.to_uppercase()));
        }),
        ("base not a string", |m| {
            m.insert(KEY_ADAPTER_BASE, Value::Int(1));
        }),
    ];
    let bad = |bytes: &[u8]| File::parse(bytes).unwrap().lora().err().map(|e| e.code());
    for (name, edit) in mds {
        let mut md = lora_metadata(16.0, Some(BASE));
        edit(&mut md);
        let b = write(Some(&md), &sample(), false);
        assert_eq!(bad(&b), Some(Code::BadAdapter), "{name}");
    }

    let one = |n: &str| (n.to_owned(), DType::F32, vec![1, 1]);
    type EditTensors = Box<dyn Fn(&mut Vec<Tensor>)>;
    let tensors: Vec<(&str, EditTensors)> = vec![
        ("no pairs", Box::new(|t| t.clear())),
        ("A alone", Box::new(|t| drop(t.remove(1)))),
        ("B alone", Box::new(|t| drop(t.remove(2)))),
        ("ranks differ", Box::new(|t| t[1].2 = vec![16, 3])),
        ("rank 1", Box::new(|t| t[0].2 = vec![4])),
        ("zero dimension", Box::new(|t| t[0].2 = vec![4, 0])),
        (
            "quantized",
            Box::new(|t| {
                for x in &mut t[..2] {
                    x.1 = DType::Q8_0;
                    x.2 = vec![32, 32];
                }
            }),
        ),
        (
            "other tensor",
            Box::new(move |t| t.push(one("blk.0.attn_q.weight"))),
        ),
        ("empty target", Box::new(move |t| t.push(one(".lora_a")))),
        ("empty B target", Box::new(move |t| t.push(one(".lora_b")))),
    ];
    let md = lora_metadata(16.0, Some(BASE));
    for (name, edit) in &tensors {
        let mut t = sample();
        edit(&mut t);
        let b = write(Some(&md), &t, false);
        assert_eq!(bad(&b), Some(Code::BadAdapter), "{name}");
    }
    let b = write(Some(&md), &sample(), true);
    assert_eq!(bad(&b), Some(Code::BadAdapter), "with a graph");
    let b = write(None, &sample(), false);
    assert_eq!(bad(&b), Some(Code::BadAdapter), "without metadata");
}

#[test]
fn checks_the_base_model() {
    let bytes = write(Some(&lora_metadata(16.0, Some(BASE))), &sample(), false);
    let a = File::parse(&bytes).unwrap().lora().unwrap();
    let base = |v: Option<&[u64]>| {
        let q = |n: &str| (n.to_owned(), DType::F32, vec![16, 16]);
        let mut t = vec![q("blk.0.attn_q.weight"), q("blk.1.attn_q.weight")];
        if let Some(v) = v {
            t.push(("blk.0.attn_v.weight".into(), DType::F32, v.to_vec()));
        }
        write(None, &t, false)
    };
    let check = |b: Vec<u8>, sha: Option<&str>| -> Result<()> {
        a.check_base(&File::parse(&b).unwrap(), sha)
    };
    check(base(Some(&[8, 16])), Some(BASE)).unwrap();
    check(base(Some(&[8, 16])), None).unwrap();
    let other = "f".repeat(64);
    for (b, sha) in [
        (base(Some(&[8, 16])), Some(&other[..])),
        (base(Some(&[16, 16])), Some(BASE)),
        (base(Some(&[8])), Some(BASE)),
        (base(None), Some(BASE)),
    ] {
        assert_eq!(check(b, sha).unwrap_err().code(), Code::BadAdapter);
    }
}
