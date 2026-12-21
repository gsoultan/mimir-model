//! Counts heap allocations with a global allocator: after the first parse,
//! opening a file, looking tensors up, reading their bytes and reading
//! metadata allocate nothing.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]
#![allow(unsafe_code)]

mod common;

use mim::{AttrValue, DType, File, GraphScratch, Scratch, ValueRef};
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

struct Counting;
static ALLOCS: AtomicU64 = AtomicU64::new(0);

// SAFETY: defers to the system allocator; the counter does not allocate.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.alloc(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        ALLOCS.fetch_add(1, Relaxed);
        unsafe { System.realloc(p, l, n) }
    }
}

#[global_allocator]
static A: Counting = Counting;

fn allocs(f: impl FnOnce()) -> u64 {
    let before = ALLOCS.load(Relaxed);
    f();
    ALLOCS.load(Relaxed) - before
}

// One test, so nothing else allocates while it counts.
#[test]
fn warm_paths_allocate_nothing() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../testdata/compat/0.2-0.1/tiny-llama.mim"
    );
    let bytes = mim::read(path).unwrap();
    let sample = common::sample();
    let mut scratch = Scratch::new();
    File::parse_with(&bytes, &mut scratch).unwrap(); // grows the scratch once

    let mut sum = 0u64;
    let n = allocs(|| {
        for data in [&bytes, &sample, &bytes] {
            let f = File::parse_with(data, &mut scratch).unwrap();
            for t in f.tensors() {
                let again = f.tensor(t.name).unwrap();
                sum += f.tensor_data(&again).len() as u64 + again.shape.elems();
            }
            sum += f
                .sections()
                .iter()
                .map(|s| f.section_bytes(&s).len() as u64)
                .sum::<u64>();
            let m = f.metadata().unwrap();
            for (k, v) in m.iter() {
                match m.get(k).unwrap() {
                    ValueRef::Strings(s) => sum += s.iter().map(|x| x.len() as u64).sum::<u64>(),
                    ValueRef::Floats(x) => sum += x.floats().count() as u64,
                    ValueRef::Ints(x) => sum += x.ints().count() as u64,
                    ValueRef::String(s) => sum += s.len() as u64,
                    _ => sum += v.meta_type() as u64,
                }
            }
            assert!(f.tensor("no.such.tensor").is_none());
            assert!(m.get("no.such.key").is_none());
        }
    });
    assert!(sum > 0);
    assert_eq!(n, 0, "warm paths allocated {n} times");

    // Graphs: validating one and walking all of it.
    let f = File::parse(&bytes).unwrap();
    let mut gs = GraphScratch::new();
    f.graph_with(&mut gs).unwrap();
    let mut seen = 0u64;
    let n = allocs(|| {
        let g = f.graph_with(&mut gs).unwrap();
        for sg in g.subgraphs() {
            for op in sg.ops() {
                for id in op.inputs().iter().chain(op.outputs().iter()) {
                    let v = g.value(id as usize).unwrap();
                    seen += v.name.len() as u64 + v.shape.len() as u64;
                }
                for a in op.attrs() {
                    seen += match a.value {
                        AttrValue::Ints(x) => x.iter().count() as u64,
                        AttrValue::String(s) => s.len() as u64,
                        _ => a.key.len() as u64,
                    };
                }
            }
        }
    });
    assert!(seen > 0);
    assert_eq!(n, 0, "graph paths allocated {n} times");

    // Dequantizing on one thread.
    let src = vec![0u8; 8192];
    let mut dst = vec![0f32; 1024];
    let n = allocs(|| {
        for dt in [
            DType::F16,
            DType::BF16,
            DType::Q8_0,
            DType::Q4_0,
            DType::Q4_K,
            DType::Q6_K,
        ] {
            let len = mim::byte_size(dt, &[dst.len() as u64]).unwrap() as usize;
            mim::dequantize(dt, &src[..len], &mut dst).unwrap();
        }
    });
    assert_eq!(n, 0, "dequantize allocated {n} times");

    // A failed parse allocates only its error message.
    let mut bad = sample.clone();
    bad[0] = b'X';
    let n = allocs(|| assert!(File::parse_with(&bad, &mut scratch).is_err()));
    assert!(n <= 8, "a failed parse allocated {n} times");
}
