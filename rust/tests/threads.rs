//! Sessions that share their work between threads: the same bits whatever
//! the number of threads, and no way to hang or leave a session broken.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

mod common;

use common::graphs::{float, int, ints, Build};
use mim::interp::{Program, Session, Until};
use mim::{Code, DType, File, Opcode, Tensor, ValueKind};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::RwLock;
use std::time::{Duration, Instant};

const F: DType = DType::F32;

/// How often to repeat things: kernels are slow in debug builds.
const TIMES: usize = if cfg!(debug_assertions) { 1 } else { 10 };

fn random(shape: &[usize], seed: u64) -> Tensor {
    let mut r = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let data = (0..shape.iter().product())
        .flat_map(|_| {
            r ^= r << 13;
            r ^= r >> 7;
            r ^= r << 17;
            ((r >> 40) as f32 / (1 << 23) as f32 - 1.0).to_le_bytes()
        })
        .collect();
    Tensor {
        dtype: F,
        shape: shape.to_vec(),
        data,
    }
}

/// Held by the test that looks at the clock, for writing, and by the others,
/// for reading: with their threads beside its own there are many for each
/// core, and stopping can take as long as they please.
static CLOCK: RwLock<()> = RwLock::new(());

/// Every kernel that is shared, each with enough to do, on inputs of the
/// graph and on what it computes: the outputs are those of each.
fn everything() -> (Build, Vec<(&'static str, Tensor)>) {
    let mut b = Build::new();
    let x = b.input(0, "x", F, &[2, 8, 48, 64]);
    let w = b.input(0, "w", F, &[333, 64]);
    let m = b.input(0, "m", F, &[2, 1, 64, 70]);
    let k = b.input(0, "k", F, &[24, 4, 5, 5]);
    let bias = b.input(0, "bias", F, &[1, 24, 1, 1]);
    let part = b.input(0, "part", F, &[1, 8, 48, 1]);
    let mut outs = vec![];
    let to: (DType, &[i64]) = (F, &[2, 8, 48, 333]);
    let y = b.call(0, "linear.v1", &[x, w], to, vec![]);
    outs.push(y);
    outs.push(b.call(0, "matmul.v1", &[x, m], (F, &[2, 8, 48, 70]), vec![]));
    let same: (DType, &[i64]) = (F, &[2, 8, 48, 64]);
    let gate = b.call(0, "swiglu.v1", &[x, x], same, vec![]);
    outs.push(gate);
    let eps = vec![float("epsilon", 1e-5), int("axis", -1)];
    let norm = b.call(0, "rms_norm.v1", &[gate], same, eps);
    outs.push(norm);
    let attention = vec![int("causal", 1)];
    outs.push(b.call(0, "attention.v1", &[norm, x, gate], same, attention));
    // With operands that broadcast, along the last axis and the first.
    let y = b.call(0, "gelu_erf.v1", &[x], same, vec![]);
    let y = b.op(0, Opcode::MUL, &[y, part], same, vec![]);
    let more = b.op(0, Opcode::ADD, &[y, x], same, vec![]);
    let conv = || {
        vec![
            ints("strides", &[1, 2]),
            ints("pads", &[2, 2, 2, 2]),
            int("groups", 2),
        ]
    };
    let to: (DType, &[i64]) = (F, &[2, 24, 48, 32]);
    let y = b.call(0, "conv2d.v1", &[x, k], to, conv());
    outs.push(y);
    // With something after it, and pooling: the largest of two in a row.
    let y = b.call(0, "conv2d.v1", &[norm, k], to, conv());
    let y = b.op(0, Opcode::MUL, &[y, outs[5]], to, vec![]);
    outs.push(b.op(0, Opcode::MAX, &[bias, y], to, vec![]));
    let less: (DType, &[i64]) = (F, &[2, 8, 48, 332]);
    let [one, two] = [0, 1].map(|first| {
        let (begin, end) = ([0, 0, 0, first], [-1, -1, -1, first + 332]);
        let attrs = vec![ints("begin", &begin), ints("end", &end)];
        b.op(0, Opcode::SHRINK, &[outs[0]], less, attrs)
    });
    outs.push(b.op(0, Opcode::MAX, &[one, two], less, vec![]));
    outs.push(more);
    for (i, y) in outs.iter().enumerate() {
        b.output(0, &format!("y{i}"), *y);
    }
    let feeds = vec![
        ("x", random(&[2, 8, 48, 64], 1)),
        ("w", random(&[333, 64], 2)),
        ("m", random(&[2, 1, 64, 70], 3)),
        ("k", random(&[24, 4, 5, 5], 4)),
        ("bias", random(&[1, 24, 1, 1], 5)),
        ("part", random(&[1, 8, 48, 1], 6)),
    ];
    (b, feeds)
}

fn outputs(s: &mut Session<'_, '_>, feeds: &[(&str, Tensor)]) -> Vec<Vec<u8>> {
    let feeds: Vec<_> = feeds.iter().map(|(n, t)| (*n, t.view())).collect();
    let out = s.run(&feeds).unwrap();
    out.iter().map(|(_, t)| t.data.to_vec()).collect()
}

#[test]
fn any_number_of_threads_gives_the_same_bits() {
    let _beside = CLOCK.read();
    let (b, feeds) = everything();
    let bytes = b.bytes();
    let file = File::parse(&bytes).unwrap();
    for fast in [false, true] {
        let program = Program::load(&file).unwrap().fast_paths(fast);
        let want = outputs(&mut program.session().unwrap(), &feeds);
        for threads in [2, 3, 4, 7, 16] {
            program.with_threads(threads, |w| {
                assert_eq!(w.threads(), threads);
                let mut s = w.session().unwrap();
                for _ in 0..TIMES {
                    assert!(outputs(&mut s, &feeds) == want, "{threads} threads");
                }
            });
        }
    }
}

#[test]
fn sessions_on_many_threads_share_the_same_workers() {
    let _beside = CLOCK.read();
    let (b, feeds) = everything();
    let bytes = b.bytes();
    let file = File::parse(&bytes).unwrap();
    let program = Program::load(&file).unwrap().fast_paths(true);
    let want = outputs(&mut program.session().unwrap(), &feeds);
    program.with_threads(3, |w| {
        std::thread::scope(|t| {
            for _ in 0..6 {
                t.spawn(|| {
                    let mut s = w.session().unwrap();
                    for i in 0..2 * TIMES {
                        assert!(outputs(&mut s, &feeds) == want);
                        if i % 7 == 0 {
                            // Long enough for the others to fall asleep.
                            std::thread::sleep(Duration::from_millis(1));
                        }
                    }
                });
            }
        });
    });
}

#[test]
fn a_shared_run_stops_when_told_to_and_runs_again() {
    let _alone = CLOCK.write();
    // Too long for the deadline, and not for the test.
    let n = if cfg!(debug_assertions) { 400 } else { 1500 };
    let shape: (DType, &[i64]) = (F, &[n, n]);
    let mut b = Build::new();
    let x = b.input(0, "x", F, shape.1);
    let y = b.call(0, "matmul.v1", &[x, x], shape, vec![]);
    b.output(0, "y", y);
    stops(&b, &[n as usize; 2], false);

    let mut b = Build::new();
    let shape = [1, 64, n / 8, 100];
    let x = b.input(0, "x", F, &shape);
    let w = Tensor::zeros(F, &[512, 64, 5, 5]).unwrap();
    let w = b.stored("w", ValueKind::Weight, w);
    let pads = vec![ints("pads", &[2, 2, 2, 2])];
    let y = b.call(0, "conv2d.v1", &[x, w], (F, &[1, 512, n / 8, 100]), pads);
    b.output(0, "y", y);
    stops(&b, &shape.map(|n| n as usize), true);
}

fn stops(b: &Build, shape: &[usize], fast: bool) {
    let bytes = b.bytes();
    let file = File::parse(&bytes).unwrap();
    let program = Program::load(&file).unwrap().fast_paths(fast);
    let x = Tensor::zeros(F, shape).unwrap();
    let feeds = [("x", x.view())];
    program.with_threads(4, |w| {
        let mut s = w.session().unwrap();
        for _ in 0..3 {
            let start = Instant::now();
            let until = Until {
                deadline: Some(start + Duration::from_millis(5)),
                ..Until::default()
            };
            let e = s.run_until(&feeds, &until).err().unwrap();
            assert_eq!(e.code(), Code::Stopped);
            assert!(start.elapsed() < Duration::from_secs(1));
        }
        let stop = AtomicBool::new(false);
        std::thread::scope(|t| {
            t.spawn(|| {
                std::thread::sleep(Duration::from_millis(5));
                stop.store(true, Ordering::Relaxed);
            });
            let until = Until {
                stop: Some(&stop),
                ..Until::default()
            };
            let e = s.run_until(&feeds, &until).err().unwrap();
            assert_eq!(e.code(), Code::Stopped);
        });
        let out = s.run(&feeds).unwrap();
        assert!(out.at(0).unwrap().data.iter().all(|b| *b == 0));
    });
}

/// Threads end when the caller's closure does, however it does.
#[test]
fn threads_end_with_the_closure() {
    let _beside = CLOCK.read();
    let (b, feeds) = everything();
    let bytes = b.bytes();
    let file = File::parse(&bytes).unwrap();
    let program = Program::load(&file).unwrap().fast_paths(true);
    for i in 0..20 * TIMES {
        program.with_threads(1 + i % 5, |w| {
            if i % 20 == 0 {
                outputs(&mut w.session().unwrap(), &feeds);
            }
        });
    }
    // Keeping a session from being dropped keeps no thread alive.
    program.with_threads(3, |w| std::mem::forget(w.session().unwrap()));
    let unwound = std::panic::catch_unwind(|| {
        program.with_threads(3, |w| {
            outputs(&mut w.session().unwrap(), &feeds);
            panic!("in the caller's code");
        })
    });
    assert!(unwound.is_err());
    assert!(program.with_threads(0, |w| w.threads()) >= 1);
}
