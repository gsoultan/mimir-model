//! Times convolutional networks: one in the shape of ResNet-18, with random
//! weights, and the small CNN of the tests. The first is written to an ONNX
//! file whose name is printed, to time other programs on it.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use mim::import::parse_onnx;
use mim::interp::Program;
use mim::{DType, File, Tensor};
use std::hint::black_box;
use std::time::Instant;

fn main() {
    let path = format!("{}/resnet18.onnx", env!("CARGO_TARGET_TMPDIR"));
    std::fs::write(&path, resnet18()).unwrap();
    println!("{path}");
    time(&path, &[1, 3, 224, 224]);
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../testdata/onnx/tiny-cnn.onnx"
    );
    println!("{path}");
    for batch in [1, 8] {
        time(path, &[batch, 3, 16, 16]);
    }
}

fn time(path: &str, shape: &[usize]) {
    let model = std::fs::read(path).unwrap();
    let bytes = parse_onnx(&model).unwrap().to_vec(false).unwrap();
    let file = File::parse(&bytes).unwrap();
    let mut x = Tensor::zeros(DType::F32, shape).unwrap();
    for (i, b) in x.data.chunks_mut(4).enumerate() {
        b.copy_from_slice(&((i * 7 % 13) as f32 / 13.0 - 0.5).to_le_bytes());
    }
    for (fast, threads) in [(false, 1), (true, 1), (true, 4)] {
        let program = Program::load(&file).unwrap().fast_paths(fast);
        let name = program.graph().main().unwrap().inputs().iter().next();
        let name = program.graph().value(name.unwrap() as usize).unwrap().name;
        program.with_threads(threads, |w| {
            let mut s = w.session().unwrap();
            let mut run = || {
                let t = Instant::now();
                black_box(s.run(black_box(&[(name, x.view())])).unwrap());
                t.elapsed().as_secs_f64() * 1e3
            };
            let first = run();
            let start = Instant::now();
            let mut all = vec![run()];
            while all.len() < 1000 && start.elapsed().as_secs() < 5 {
                all.push(run());
            }
            all.sort_by(f64::total_cmp);
            let (least, middle) = (all[0], all[all.len() / 2]);
            let paths = if fast { "fast" } else { "exact" };
            println!(
                "{shape:?}, {paths} paths, {threads} threads: {middle:.3} ms, \
                 at best {least:.3}, the first time {first:.3}"
            );
        });
    }
}

/// A message of protocol buffers.
#[derive(Default)]
struct Message(Vec<u8>);

impl Message {
    fn number(&mut self, mut n: u64) {
        while n > 127 {
            self.0.push(n as u8 | 128);
            n >>= 7;
        }
        self.0.push(n as u8);
    }

    fn int(mut self, field: u64, n: i64) -> Self {
        self.number(field << 3);
        self.number(n as u64);
        self
    }

    fn bytes(mut self, field: u64, b: &[u8]) -> Self {
        self.number(field << 3 | 2);
        self.number(b.len() as u64);
        self.0.extend(b);
        self
    }

    fn text(self, field: u64, s: &str) -> Self {
        self.bytes(field, s.as_bytes())
    }

    fn message(self, field: u64, m: Message) -> Self {
        self.bytes(field, &m.0)
    }
}

/// The graph of an ONNX model in the making.
struct Net {
    graph: Message,
    names: usize,
    rand: u64,
}

impl Net {
    fn name(&mut self) -> String {
        self.names += 1;
        format!("t{}", self.names)
    }

    fn node(&mut self, op: &str, inputs: &[&str], attrs: &[(&str, &[i64])]) -> String {
        let name = self.name();
        let mut node = Message::default();
        for i in inputs {
            node = node.text(1, i);
        }
        node = node.text(2, &name).text(4, op);
        for (key, v) in attrs {
            let mut a = Message::default().text(1, key);
            a = match v {
                [n] => a.int(3, *n).int(20, 2),
                _ => v.iter().fold(a, |a, n| a.int(8, *n)).int(20, 7),
            };
            node = node.message(5, a);
        }
        self.graph = std::mem::take(&mut self.graph).message(1, node);
        name
    }

    /// Weights between `-scale` and `scale`, or all of them `scale`.
    fn weight(&mut self, shape: &[i64], scale: f32, random: bool) -> String {
        let name = self.name();
        let data = (0..shape.iter().product()).flat_map(|_| {
            self.rand = self
                .rand
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let r = (self.rand >> 40) as f32 / (1u32 << 23) as f32 - 1.0;
            (if random { r * scale } else { scale }).to_le_bytes()
        });
        let data: Vec<u8> = data.collect();
        let dims = |m: Message, n: &i64| m.int(1, *n);
        let t = shape.iter().fold(Message::default(), dims);
        let t = t.int(2, 1).text(8, &name).bytes(9, &data);
        self.graph = std::mem::take(&mut self.graph).message(5, t);
        name
    }

    /// A convolution and a batch norm, and a ReLU.
    fn conv(&mut self, x: &str, [i, o, k, s]: [i64; 4], relu: bool) -> String {
        // Outputs with the variance of the inputs, or twice that.
        let scale = (6.0 / (i * k * k) as f32).sqrt();
        let w = self.weight(&[o, i, k, k], scale, true);
        let attrs: [(&str, &[i64]); 3] = [
            ("kernel_shape", &[k, k]),
            ("strides", &[s, s]),
            ("pads", &[k / 2; 4]),
        ];
        let y = self.node("Conv", &[x, &w], &attrs);
        let [scale, bias, mean, variance] =
            [1.0, 0.0, 0.0, 1.0].map(|v| self.weight(&[o], v, false));
        let norm = [&*y, &scale, &bias, &mean, &variance];
        let y = self.node("BatchNormalization", &norm, &[]);
        match relu {
            true => self.node("Relu", &[&y], &[]),
            false => y,
        }
    }

    fn describe(&mut self, field: u64, name: &str, shape: &[i64]) {
        let dims = |m: Message, n: &i64| m.message(1, Message::default().int(1, *n));
        let shape = shape.iter().fold(Message::default(), dims);
        let t = Message::default().int(1, 1).message(2, shape);
        let t = Message::default().message(1, t);
        let v = Message::default().text(1, name).message(2, t);
        self.graph = std::mem::take(&mut self.graph).message(field, v);
    }
}

fn resnet18() -> Vec<u8> {
    let mut n = Net {
        graph: Message::default().text(2, "resnet18"),
        names: 0,
        rand: 1,
    };
    let y = n.conv("x", [3, 64, 7, 2], true);
    let attrs: [(&str, &[i64]); 3] = [
        ("kernel_shape", &[3, 3]),
        ("strides", &[2, 2]),
        ("pads", &[1; 4]),
    ];
    let mut x = n.node("MaxPool", &[&y], &attrs);
    let mut i = 64;
    for (o, s) in [64, 128, 256, 512]
        .map(|o| [(o, 1 + i64::from(o > 64)), (o, 1)])
        .concat()
    {
        let y = n.conv(&x, [i, o, 3, s], true);
        let y = n.conv(&y, [o, o, 3, 1], false);
        if s > 1 {
            x = n.conv(&x, [i, o, 1, s], false);
        }
        let sum = n.node("Add", &[&y, &x], &[]);
        x = n.node("Relu", &[&sum], &[]);
        i = o;
    }
    let y = n.node("GlobalAveragePool", &[&x], &[]);
    let y = n.node("Flatten", &[&y], &[]);
    let w = n.weight(&[1000, 512], 0.05, true);
    let b = n.weight(&[1000], 0.0, false);
    let y = n.node("Gemm", &[&y, &w, &b], &[("transB", &[1])]);
    n.describe(11, "x", &[1, 3, 224, 224]);
    n.describe(12, &y, &[1, 1000]);
    let opset = Message::default().int(2, 17);
    let model = Message::default().int(1, 8).message(8, opset);
    model.message(7, n.graph).0
}
