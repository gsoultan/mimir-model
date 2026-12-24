//! The kernels give the same bits in Go and in Rust: ref/digest_test.go has
//! the same operands and the same table of digests. Any NaN counts as one
//! value.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::indexing_slicing
)]

use mim::graph::{Attr, AttrValue, Ints, Opcode};
use mim::kernels::{eval, eval_new, num_inputs};
use mim::{DType, Sha256, Tensor};

const N: usize = 8192;

struct Rand(u64);

impl Rand {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// Random bit patterns, then for floats values of moderate size, which
    /// random patterns rarely are.
    fn operand(&mut self, dt: DType) -> Tensor {
        let mut t = Tensor::zeros(dt, &[4, N / 4]).unwrap();
        let mut moderate = Tensor::zeros(DType::F64, &[4, N / 4]).unwrap();
        let w = t.data.len() / N;
        for i in 0..N {
            let mut v = self.next();
            if dt == DType::BOOL {
                v >>= 63;
            }
            t.data[i * w..][..w].copy_from_slice(&v.to_le_bytes()[..w]);
            let f = ((v >> 44) as f64 - (1 << 19) as f64) / 4096.0;
            moderate.data[i * 8..][..8].copy_from_slice(&f.to_le_bytes());
        }
        if is_float(dt) {
            let mut rounded = Tensor::zeros(dt, &[4, N / 4]).unwrap();
            let attrs = [Attr {
                key: "to",
                value: AttrValue::DType(dt),
            }];
            eval(
                Opcode::CAST,
                attrs,
                &[moderate.view()],
                &mut rounded.view_mut(),
            )
            .unwrap();
            let half = N / 2 * w;
            t.data[half..].copy_from_slice(&rounded.data[half..]);
        }
        t
    }
}

fn is_float(dt: DType) -> bool {
    FLOATS.contains(&dt) || dt == DType::F8_E4M3 || dt == DType::F8_E5M2
}

fn is_nan(dt: DType, v: u64) -> bool {
    match dt {
        DType::F64 => f64::from_bits(v).is_nan(),
        DType::F32 => f32::from_bits(v as u32).is_nan(),
        DType::F16 => mim::f16_to_f32(v as u16).is_nan(),
        DType::BF16 => mim::bf16_to_f32(v as u16).is_nan(),
        DType::F8_E4M3 => mim::f8_e4m3_to_f32(v as u8).is_nan(),
        DType::F8_E5M2 => mim::f8_e5m2_to_f32(v as u8).is_nan(),
        _ => false,
    }
}

fn digest(t: &Tensor) -> String {
    let n: usize = t.shape.iter().product();
    let w = t.data.len() / n;
    let mut h = Sha256::new();
    for e in t.data.chunks(w) {
        let mut b = [0; 8];
        b[..w].copy_from_slice(e);
        if is_nan(t.dtype, u64::from_le_bytes(b)) {
            b = [0xFF; 8];
        }
        h.update(&b);
    }
    h.finish()[..8].iter().map(|b| format!("{b:02x}")).collect()
}

const FLOATS: [DType; 4] = [DType::F64, DType::F32, DType::F16, DType::BF16];
const INTS: [DType; 8] = [
    DType::I8,
    DType::U8,
    DType::I16,
    DType::U16,
    DType::I32,
    DType::U32,
    DType::I64,
    DType::U64,
];

#[test]
fn kernels_match_go() {
    let mut seen = 0;
    let mut wrong = Vec::new();
    let mut check = |name: String, op, attrs: &[Attr], inputs: &[&Tensor], dt, shape: &[usize]| {
        let views: Vec<_> = inputs.iter().map(|t| t.view()).collect();
        let y = eval_new(op, attrs.iter().copied(), &views, dt, shape).unwrap();
        let got = digest(&y);
        seen += 1;
        match DIGESTS.iter().find(|d| d.0 == name) {
            Some(d) if d.1 == got => {}
            _ => wrong.push(name),
        }
    };
    let mut r = Rand(0x9e37_79b9_7f4a_7c15);
    let shape = [4, N / 4];
    for dt in FLOATS.into_iter().chain(INTS) {
        let (a, b) = (r.operand(dt), r.operand(dt));
        let mut ops = vec![
            Opcode::NEG,
            Opcode::TRUNC,
            Opcode::ADD,
            Opcode::MUL,
            Opcode::MAX,
            Opcode::CMPLT,
            Opcode::CMPEQ,
        ];
        ops.extend(if is_float(dt) {
            &[
                Opcode::RECIP,
                Opcode::SQRT,
                Opcode::EXP2,
                Opcode::LOG2,
                Opcode::SIN,
            ][..]
        } else {
            &[
                Opcode::IDIV,
                Opcode::IMOD,
                Opcode::SHL,
                Opcode::SHR,
                Opcode::AND,
                Opcode::OR,
                Opcode::XOR,
            ][..]
        });
        // Go computes the pow of f64 in assembly, which differs in the last
        // bit.
        if is_float(dt) && dt != DType::F64 {
            ops.push(Opcode::POW);
        }
        for op in ops {
            let out = match op {
                Opcode::CMPLT | Opcode::CMPEQ => DType::BOOL,
                _ => dt,
            };
            let name = format!("{}/{}", op.name(), dt.name());
            let inputs = [&a, &b];
            check(
                name,
                op,
                &[],
                &inputs[..num_inputs(op).unwrap()],
                out,
                &shape,
            );
        }
        for mode in ["add", "mul", "max"] {
            for (axis, s) in [[1, N / 4], [4, 1]].iter().enumerate() {
                let axes = (axis as i64).to_le_bytes();
                let attrs = [
                    Attr {
                        key: "mode",
                        value: AttrValue::String(mode),
                    },
                    Attr {
                        key: "axes",
                        value: AttrValue::Ints(Ints::from_le_bytes(&axes)),
                    },
                ];
                let name = format!("reduce/{mode}/{axis}/{}", dt.name());
                check(name, Opcode::REDUCE, &attrs, &[&a], dt, s);
            }
        }
    }
    let all = || {
        let small = [DType::F8_E4M3, DType::F8_E5M2, DType::BOOL];
        FLOATS.into_iter().chain(small).chain(INTS)
    };
    for from in all() {
        let x = r.operand(from);
        for to in all() {
            let attrs = [Attr {
                key: "to",
                value: AttrValue::DType(to),
            }];
            let name = format!("cast/{}/{}", from.name(), to.name());
            check(name, Opcode::CAST, &attrs, &[&x], to, &shape);
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
    assert_eq!(seen, DIGESTS.len());
}

#[rustfmt::skip]
const DIGESTS: &[(&str, &str)] = &[
    ("pow/f32", "3b1bddf5e7a900ba"),
    ("pow/f16", "2ccf25f1ab1b7dcf"),
    ("pow/bf16", "b3f89862517d0bd2"),
    ("add/bf16", "a5977e8c67aa8c4b"),
    ("add/f16", "dce1861242666e6c"),
    ("add/f32", "420ebc55b5a5fa48"),
    ("add/f64", "bd292ce0c9aa4f1e"),
    ("add/i16", "ba4f5c0cd9214d65"),
    ("add/i32", "aef889f812da7ca4"),
    ("add/i64", "279c6b45904f4af7"),
    ("add/i8", "f3c558cef18ea5d3"),
    ("add/u16", "16daf04061d2bc0b"),
    ("add/u32", "a4941a11774cc35d"),
    ("add/u64", "e5fbc9b5f637b6dc"),
    ("add/u8", "b462ddf159604781"),
    ("and/i16", "bf351f206c6e7cde"),
    ("and/i32", "d7636e0a60b031ab"),
    ("and/i64", "694f52c189c14c25"),
    ("and/i8", "bfd349310aa75962"),
    ("and/u16", "ffb1d717715b187d"),
    ("and/u32", "4f2c0ddef36e7697"),
    ("and/u64", "00cd38430b3e2d4c"),
    ("and/u8", "ccc0e35132a7f37a"),
    ("cast/bf16/bf16", "6a365880495f32c0"),
    ("cast/bf16/bool", "648e196c2563cffd"),
    ("cast/bf16/f16", "df993eab49f6f3e3"),
    ("cast/bf16/f32", "dd09f2fb4db6b588"),
    ("cast/bf16/f64", "d6a6e86bdf9d30f1"),
    ("cast/bf16/f8_e4m3", "acbf7b8bc6d7b48d"),
    ("cast/bf16/f8_e5m2", "44a82221a247ac09"),
    ("cast/bf16/i16", "d39beb84db7d9eb5"),
    ("cast/bf16/i32", "5bf146d9c4c774bf"),
    ("cast/bf16/i64", "9d5c234b46913561"),
    ("cast/bf16/i8", "01d0af562b130240"),
    ("cast/bf16/u16", "769f1ae155eaccdf"),
    ("cast/bf16/u32", "7ca4edb586c513bd"),
    ("cast/bf16/u64", "c995c841e8326b3f"),
    ("cast/bf16/u8", "b5b6a5c695415329"),
    ("cast/bool/bf16", "16c02f97a39fd618"),
    ("cast/bool/bool", "cb9d88a6c3cd7579"),
    ("cast/bool/f16", "8edaf5bd9dbacfb1"),
    ("cast/bool/f32", "30b24a235d1744ed"),
    ("cast/bool/f64", "4efe73352cdcbc8b"),
    ("cast/bool/f8_e4m3", "0faa43c62ae190e3"),
    ("cast/bool/f8_e5m2", "fce2496c757e5ec8"),
    ("cast/bool/i16", "cb9d88a6c3cd7579"),
    ("cast/bool/i32", "cb9d88a6c3cd7579"),
    ("cast/bool/i64", "cb9d88a6c3cd7579"),
    ("cast/bool/i8", "cb9d88a6c3cd7579"),
    ("cast/bool/u16", "cb9d88a6c3cd7579"),
    ("cast/bool/u32", "cb9d88a6c3cd7579"),
    ("cast/bool/u64", "cb9d88a6c3cd7579"),
    ("cast/bool/u8", "cb9d88a6c3cd7579"),
    ("cast/f16/bf16", "77079b6a82bce122"),
    ("cast/f16/bool", "648e196c2563cffd"),
    ("cast/f16/f16", "1d5844d77fd42af6"),
    ("cast/f16/f32", "fd6940d5bc73e3d3"),
    ("cast/f16/f64", "0f1a384a3d8add56"),
    ("cast/f16/f8_e4m3", "18e0b35923188d14"),
    ("cast/f16/f8_e5m2", "af8325195bbc56ec"),
    ("cast/f16/i16", "5dbf01cb7df23664"),
    ("cast/f16/i32", "aa10b46948c73ad9"),
    ("cast/f16/i64", "b44915452b0ea6e4"),
    ("cast/f16/i8", "14c00ccd9ef70de7"),
    ("cast/f16/u16", "f779e64e74c82613"),
    ("cast/f16/u32", "f779e64e74c82613"),
    ("cast/f16/u64", "f779e64e74c82613"),
    ("cast/f16/u8", "0209a5180a2d0268"),
    ("cast/f32/bf16", "ce41afb03fe7134c"),
    ("cast/f32/bool", "648e196c2563cffd"),
    ("cast/f32/f16", "5c56ebc06e097cad"),
    ("cast/f32/f32", "6bdc2893d3c2beb5"),
    ("cast/f32/f64", "22123bccbfda571f"),
    ("cast/f32/f8_e4m3", "84f897922d2afd64"),
    ("cast/f32/f8_e5m2", "1bd8e9a1e7b59ec2"),
    ("cast/f32/i16", "9ae5c493a41d4c6b"),
    ("cast/f32/i32", "4d4ef0ef396a614e"),
    ("cast/f32/i64", "4d53b79c81f84be5"),
    ("cast/f32/i8", "af122e0ff00c98a2"),
    ("cast/f32/u16", "981f7eee8a87f222"),
    ("cast/f32/u32", "db1e07cfa4f1d6c7"),
    ("cast/f32/u64", "65f8a547168f7a5d"),
    ("cast/f32/u8", "c3ba9b751f694e40"),
    ("cast/f64/bf16", "9aa9c1977c2e1303"),
    ("cast/f64/bool", "648e196c2563cffd"),
    ("cast/f64/f16", "c9305ae2f00da505"),
    ("cast/f64/f32", "001c06db5ce1af48"),
    ("cast/f64/f64", "e223231c5c2755b3"),
    ("cast/f64/f8_e4m3", "ced1fd475cbbe9c6"),
    ("cast/f64/f8_e5m2", "cf6df3874046373b"),
    ("cast/f64/i16", "359a1db368daf0e1"),
    ("cast/f64/i32", "413c4074bd70f096"),
    ("cast/f64/i64", "fc1c9ec2c25de82a"),
    ("cast/f64/i8", "c0190dbf192c374a"),
    ("cast/f64/u16", "8b7b557651913013"),
    ("cast/f64/u32", "7f773464aa9cfb0e"),
    ("cast/f64/u64", "4aa7629bee097d87"),
    ("cast/f64/u8", "08a30876465c81d9"),
    ("cast/f8_e4m3/bf16", "d1fde4bee42e3685"),
    ("cast/f8_e4m3/bool", "3856c8000f9037f9"),
    ("cast/f8_e4m3/f16", "39e8140409fef5e2"),
    ("cast/f8_e4m3/f32", "68052d7faa949a32"),
    ("cast/f8_e4m3/f64", "6a762ebcd548ffac"),
    ("cast/f8_e4m3/f8_e4m3", "45871e0d31507dc0"),
    ("cast/f8_e4m3/f8_e5m2", "186f27421a0b1d77"),
    ("cast/f8_e4m3/i16", "de25949ded670e82"),
    ("cast/f8_e4m3/i32", "247a815f0438041c"),
    ("cast/f8_e4m3/i64", "0f0070cac4d7c2f2"),
    ("cast/f8_e4m3/i8", "3f00ff0516ae7e73"),
    ("cast/f8_e4m3/u16", "b6e56915c8fe2866"),
    ("cast/f8_e4m3/u32", "b6e56915c8fe2866"),
    ("cast/f8_e4m3/u64", "b6e56915c8fe2866"),
    ("cast/f8_e4m3/u8", "15223a0234e43c6b"),
    ("cast/f8_e5m2/bf16", "387df20ebfc948fb"),
    ("cast/f8_e5m2/bool", "bd5f8b688324e8cb"),
    ("cast/f8_e5m2/f16", "b88fdbc9b4c8feed"),
    ("cast/f8_e5m2/f32", "cfb5165058e5e2c8"),
    ("cast/f8_e5m2/f64", "b79798b6cd660e8b"),
    ("cast/f8_e5m2/f8_e4m3", "427bdb2278a2ffda"),
    ("cast/f8_e5m2/f8_e5m2", "ec94d4796a675a68"),
    ("cast/f8_e5m2/i16", "9956f47a81b4889d"),
    ("cast/f8_e5m2/i32", "84f7cc28057cfe71"),
    ("cast/f8_e5m2/i64", "5cccedf4ea602749"),
    ("cast/f8_e5m2/i8", "035a46a36a2407dc"),
    ("cast/f8_e5m2/u16", "c20d4cbc4fe0a217"),
    ("cast/f8_e5m2/u32", "4e9f0ad8cdb2ba35"),
    ("cast/f8_e5m2/u64", "0ce30a87159213d5"),
    ("cast/f8_e5m2/u8", "f1e28b5949eca8dd"),
    ("cast/i16/bf16", "25eb0cfb5c5ff5c7"),
    ("cast/i16/bool", "648e196c2563cffd"),
    ("cast/i16/f16", "0cbfd5a0f261ee7e"),
    ("cast/i16/f32", "c91c8eb7cc7b16e8"),
    ("cast/i16/f64", "f12f68cc2416239d"),
    ("cast/i16/f8_e4m3", "c6fe0a6b4e45839f"),
    ("cast/i16/f8_e5m2", "e3b762c25cd991ad"),
    ("cast/i16/i16", "ee717bb4d56b6874"),
    ("cast/i16/i32", "aa7ba9e943cf281b"),
    ("cast/i16/i64", "c3afb4954c850e81"),
    ("cast/i16/i8", "2e1f6069c5d9fc44"),
    ("cast/i16/u16", "ee717bb4d56b6874"),
    ("cast/i16/u32", "aa7ba9e943cf281b"),
    ("cast/i16/u64", "c3afb4954c850e81"),
    ("cast/i16/u8", "2e1f6069c5d9fc44"),
    ("cast/i32/bf16", "657f96574a10ad9f"),
    ("cast/i32/bool", "648e196c2563cffd"),
    ("cast/i32/f16", "5098c5cbf9557a26"),
    ("cast/i32/f32", "e4f9c3016be3ab7a"),
    ("cast/i32/f64", "98af639687a9bb62"),
    ("cast/i32/f8_e4m3", "24cdcbfbdd32b5c3"),
    ("cast/i32/f8_e5m2", "babba42141beeef0"),
    ("cast/i32/i16", "5b32b8f2877dea98"),
    ("cast/i32/i32", "a6b1c5e03bcb5f02"),
    ("cast/i32/i64", "e2a3067762f520df"),
    ("cast/i32/i8", "a3f579dedaeb8290"),
    ("cast/i32/u16", "5b32b8f2877dea98"),
    ("cast/i32/u32", "a6b1c5e03bcb5f02"),
    ("cast/i32/u64", "e2a3067762f520df"),
    ("cast/i32/u8", "a3f579dedaeb8290"),
    ("cast/i64/bf16", "decd2e6e5b051ef0"),
    ("cast/i64/bool", "648e196c2563cffd"),
    ("cast/i64/f16", "60d4bb2c2b7250e4"),
    ("cast/i64/f32", "2bd08d22c68ea96f"),
    ("cast/i64/f64", "bb72701df0b1e401"),
    ("cast/i64/f8_e4m3", "db110902ad633c70"),
    ("cast/i64/f8_e5m2", "14db178330cf3871"),
    ("cast/i64/i16", "0760276df74d1cfb"),
    ("cast/i64/i32", "2508a59e40bca84b"),
    ("cast/i64/i64", "c7258f08c0871a0d"),
    ("cast/i64/i8", "512459af935e5415"),
    ("cast/i64/u16", "0760276df74d1cfb"),
    ("cast/i64/u32", "2508a59e40bca84b"),
    ("cast/i64/u64", "c7258f08c0871a0d"),
    ("cast/i64/u8", "512459af935e5415"),
    ("cast/i8/bf16", "e7cca655e3bb3a9d"),
    ("cast/i8/bool", "0672a2fe49ad7ccb"),
    ("cast/i8/f16", "868b1a24e100da10"),
    ("cast/i8/f32", "711cc02276d1e07a"),
    ("cast/i8/f64", "1950ebd5fb120057"),
    ("cast/i8/f8_e4m3", "21036603de30e625"),
    ("cast/i8/f8_e5m2", "b654425116df0ec0"),
    ("cast/i8/i16", "c4ff6a4b0e139b9e"),
    ("cast/i8/i32", "4d37254a0be2e21c"),
    ("cast/i8/i64", "b3a230a3cb4b0d44"),
    ("cast/i8/i8", "c0010c81126953c6"),
    ("cast/i8/u16", "c4ff6a4b0e139b9e"),
    ("cast/i8/u32", "4d37254a0be2e21c"),
    ("cast/i8/u64", "b3a230a3cb4b0d44"),
    ("cast/i8/u8", "c0010c81126953c6"),
    ("cast/u16/bf16", "af112fdd1fc73503"),
    ("cast/u16/bool", "648e196c2563cffd"),
    ("cast/u16/f16", "4575ba910d9b8305"),
    ("cast/u16/f32", "7038c80e0ea164bd"),
    ("cast/u16/f64", "bf94ee751c7b85fc"),
    ("cast/u16/f8_e4m3", "78130a74d067e4f3"),
    ("cast/u16/f8_e5m2", "2cf3dada46d08cc7"),
    ("cast/u16/i16", "44875707889c7034"),
    ("cast/u16/i32", "44875707889c7034"),
    ("cast/u16/i64", "44875707889c7034"),
    ("cast/u16/i8", "329bdb9b85507cb8"),
    ("cast/u16/u16", "44875707889c7034"),
    ("cast/u16/u32", "44875707889c7034"),
    ("cast/u16/u64", "44875707889c7034"),
    ("cast/u16/u8", "329bdb9b85507cb8"),
    ("cast/u32/bf16", "aea6c0a98d15424e"),
    ("cast/u32/bool", "648e196c2563cffd"),
    ("cast/u32/f16", "e67bbd64bfabd8e5"),
    ("cast/u32/f32", "4be81eb55983c8e0"),
    ("cast/u32/f64", "505753093f963f62"),
    ("cast/u32/f8_e4m3", "ce0d9934b7d481d3"),
    ("cast/u32/f8_e5m2", "b53b6bfd951d7296"),
    ("cast/u32/i16", "114cd1aa57f76382"),
    ("cast/u32/i32", "7fb6e13dc72c000f"),
    ("cast/u32/i64", "7fb6e13dc72c000f"),
    ("cast/u32/i8", "4c90247174a20105"),
    ("cast/u32/u16", "114cd1aa57f76382"),
    ("cast/u32/u32", "7fb6e13dc72c000f"),
    ("cast/u32/u64", "7fb6e13dc72c000f"),
    ("cast/u32/u8", "4c90247174a20105"),
    ("cast/u64/bf16", "49e2915aa9f6b75e"),
    ("cast/u64/bool", "648e196c2563cffd"),
    ("cast/u64/f16", "e67bbd64bfabd8e5"),
    ("cast/u64/f32", "820a46071a2127e0"),
    ("cast/u64/f64", "98bdd2fc9c2f5659"),
    ("cast/u64/f8_e4m3", "ce0d9934b7d481d3"),
    ("cast/u64/f8_e5m2", "b53b6bfd951d7296"),
    ("cast/u64/i16", "8cb01fc1ee2638dc"),
    ("cast/u64/i32", "654fccdfb8dfa4c4"),
    ("cast/u64/i64", "e820d4e8e0dc5993"),
    ("cast/u64/i8", "06b704000f224051"),
    ("cast/u64/u16", "8cb01fc1ee2638dc"),
    ("cast/u64/u32", "654fccdfb8dfa4c4"),
    ("cast/u64/u64", "e820d4e8e0dc5993"),
    ("cast/u64/u8", "06b704000f224051"),
    ("cast/u8/bf16", "33d14ced81fb9260"),
    ("cast/u8/bool", "25c925d21f690647"),
    ("cast/u8/f16", "fa518d06c7199541"),
    ("cast/u8/f32", "52f572cf891ec160"),
    ("cast/u8/f64", "db56e7dc556a91a6"),
    ("cast/u8/f8_e4m3", "8fe625690513bb59"),
    ("cast/u8/f8_e5m2", "45bba345cb2180fd"),
    ("cast/u8/i16", "488feaaba97774a6"),
    ("cast/u8/i32", "488feaaba97774a6"),
    ("cast/u8/i64", "488feaaba97774a6"),
    ("cast/u8/i8", "488feaaba97774a6"),
    ("cast/u8/u16", "488feaaba97774a6"),
    ("cast/u8/u32", "488feaaba97774a6"),
    ("cast/u8/u64", "488feaaba97774a6"),
    ("cast/u8/u8", "488feaaba97774a6"),
    ("cmpeq/bf16", "ee634c13404e67f4"),
    ("cmpeq/f16", "de2f256064a0af79"),
    ("cmpeq/f32", "de2f256064a0af79"),
    ("cmpeq/f64", "de2f256064a0af79"),
    ("cmpeq/i16", "de2f256064a0af79"),
    ("cmpeq/i32", "de2f256064a0af79"),
    ("cmpeq/i64", "de2f256064a0af79"),
    ("cmpeq/i8", "a318428aeb39b5c3"),
    ("cmpeq/u16", "de2f256064a0af79"),
    ("cmpeq/u32", "de2f256064a0af79"),
    ("cmpeq/u64", "de2f256064a0af79"),
    ("cmpeq/u8", "81a51907015e8680"),
    ("cmplt/bf16", "1d4d87b5642b56f1"),
    ("cmplt/f16", "caca9c77c05422d3"),
    ("cmplt/f32", "478e133cefaf229d"),
    ("cmplt/f64", "0a315ce290aea983"),
    ("cmplt/i16", "3017848dde8aad3f"),
    ("cmplt/i32", "cdcb1479956f5c86"),
    ("cmplt/i64", "82b24ec326cdd1cc"),
    ("cmplt/i8", "b521ad79ba83aae8"),
    ("cmplt/u16", "8b34af9f5a658e95"),
    ("cmplt/u32", "07127a14931c5a42"),
    ("cmplt/u64", "885208f1afc23bc4"),
    ("cmplt/u8", "1320416924662e86"),
    ("exp2/bf16", "d7087d3aabfd09b4"),
    ("exp2/f16", "4a0086b24a7a133d"),
    ("exp2/f32", "0bf8c21e538e51f1"),
    ("exp2/f64", "67c50f033677821f"),
    ("idiv/i16", "09ab9a0d74cb67ce"),
    ("idiv/i32", "073b359987daa693"),
    ("idiv/i64", "50263345aa19fe9b"),
    ("idiv/i8", "eed45a279ae0b5f4"),
    ("idiv/u16", "8504cd1b2121056d"),
    ("idiv/u32", "9c36f7015f58f983"),
    ("idiv/u64", "30b3ccab4645a31d"),
    ("idiv/u8", "6dc6a7410a1bac3c"),
    ("imod/i16", "2912014c50b9a20b"),
    ("imod/i32", "003b86e37756fe3f"),
    ("imod/i64", "c621a6fe05e3cc74"),
    ("imod/i8", "ce52df98198dc3dc"),
    ("imod/u16", "2a6b0201ac789bfb"),
    ("imod/u32", "1a7f958e4c12ddc7"),
    ("imod/u64", "d610a34faa654227"),
    ("imod/u8", "e8b35e6b0aeb476e"),
    ("log2/bf16", "986bec4822e7e8b3"),
    ("log2/f16", "b72d23ccff41ef44"),
    ("log2/f32", "076fbef527967643"),
    ("log2/f64", "6a08c41ae36ae7c4"),
    ("max/bf16", "6dd20fb6b7fc27d6"),
    ("max/f16", "55cd76429fe3f945"),
    ("max/f32", "54f688c8a40fab96"),
    ("max/f64", "4aceabb393dda472"),
    ("max/i16", "df2315a0c1a5c96c"),
    ("max/i32", "a9eef26dbf7b2e3a"),
    ("max/i64", "1f73df53c74c9bb2"),
    ("max/i8", "dd35496046abf1be"),
    ("max/u16", "2b0efd3ff5925b1e"),
    ("max/u32", "724e849577bc05b9"),
    ("max/u64", "2dcf971795f9bdea"),
    ("max/u8", "18306bc532d76f2d"),
    ("mul/bf16", "c0ed5038eea3d4d2"),
    ("mul/f16", "69aaf43a660670aa"),
    ("mul/f32", "2eb9723ad0ffe6f3"),
    ("mul/f64", "eac41c006ca7e07b"),
    ("mul/i16", "b85c33a9d95e192f"),
    ("mul/i32", "181008d903635b2b"),
    ("mul/i64", "0455e21140ec187a"),
    ("mul/i8", "9e8475e0fbd7180f"),
    ("mul/u16", "217add9b72eca0fd"),
    ("mul/u32", "04fd787542cb88c7"),
    ("mul/u64", "681d31a3c1f62173"),
    ("mul/u8", "88920aa54e2f7820"),
    ("neg/bf16", "2fabcb7b584afd45"),
    ("neg/f16", "513530581cf45a9c"),
    ("neg/f32", "46b25c86445d6ae5"),
    ("neg/f64", "b0d26bf57416fafc"),
    ("neg/i16", "ebff32abb600efd1"),
    ("neg/i32", "2558bd86c54e1bd7"),
    ("neg/i64", "8af6fffa885c7f35"),
    ("neg/i8", "787245650fc4c916"),
    ("neg/u16", "a8966af5e9dd1cba"),
    ("neg/u32", "e3435c01b4922782"),
    ("neg/u64", "aa878b8a4110d332"),
    ("neg/u8", "fa42664e15bc91e6"),
    ("or/i16", "59a1b0c7ab52eff0"),
    ("or/i32", "5bfbc4c015086e64"),
    ("or/i64", "57980fc59b6e156b"),
    ("or/i8", "fff5d925d54d98d7"),
    ("or/u16", "c57c211c0bb5a958"),
    ("or/u32", "89421d40ed81c02a"),
    ("or/u64", "efa7d65a3ca8c6ba"),
    ("or/u8", "12114ff99ef07a1f"),
    ("recip/bf16", "0caf9ac49952ba57"),
    ("recip/f16", "931f05eb1298cc01"),
    ("recip/f32", "baddd4c8519380a9"),
    ("recip/f64", "d3f5d971a408454e"),
    ("reduce/add/0/bf16", "ec9a3fcad029e135"),
    ("reduce/add/0/f16", "1d7006ea27cd78d9"),
    ("reduce/add/0/f32", "3a060197d5984df3"),
    ("reduce/add/0/f64", "d45e8c8530e3145f"),
    ("reduce/add/0/i16", "f09a545c1f4838de"),
    ("reduce/add/0/i32", "2cc2d862a06935c1"),
    ("reduce/add/0/i64", "f29a196619a272c6"),
    ("reduce/add/0/i8", "c25d24172b9a00a7"),
    ("reduce/add/0/u16", "91337178c449cdf2"),
    ("reduce/add/0/u32", "23621d4488c556ad"),
    ("reduce/add/0/u64", "3fe88b5d3df07997"),
    ("reduce/add/0/u8", "9cb7c6847919eaad"),
    ("reduce/add/1/bf16", "bafbbd83c66f862a"),
    ("reduce/add/1/f16", "9fa8f928d00c708a"),
    ("reduce/add/1/f32", "33a36c1c1796f6ff"),
    ("reduce/add/1/f64", "b8a5b9bbf1437c08"),
    ("reduce/add/1/i16", "1b10cac4c3ac0715"),
    ("reduce/add/1/i32", "a18f970ffb29620d"),
    ("reduce/add/1/i64", "64a7210096ae8085"),
    ("reduce/add/1/i8", "2ef62270bd205f4a"),
    ("reduce/add/1/u16", "895a1562b5cceb8b"),
    ("reduce/add/1/u32", "fc8a7c1ea89008a2"),
    ("reduce/add/1/u64", "472f44c188b881cb"),
    ("reduce/add/1/u8", "a132b07062280f3c"),
    ("reduce/max/0/bf16", "0b0797e26ed85d85"),
    ("reduce/max/0/f16", "d4d4dea15be8680c"),
    ("reduce/max/0/f32", "70a167ce34c56c12"),
    ("reduce/max/0/f64", "276afa0c9863f1ef"),
    ("reduce/max/0/i16", "d18d54c0e361da7a"),
    ("reduce/max/0/i32", "e5382d90043aa10b"),
    ("reduce/max/0/i64", "f0f74310cf9b89d6"),
    ("reduce/max/0/i8", "e55415a955379056"),
    ("reduce/max/0/u16", "37887703e24ac8e1"),
    ("reduce/max/0/u32", "033bcb3befd48092"),
    ("reduce/max/0/u64", "43bf87b0b460ac33"),
    ("reduce/max/0/u8", "ec40ed0d797f48f1"),
    ("reduce/max/1/bf16", "d80087a7f7792dce"),
    ("reduce/max/1/f16", "19a043ea6b4a671d"),
    ("reduce/max/1/f32", "a378d1613b7d2192"),
    ("reduce/max/1/f64", "47d3acbb23693b80"),
    ("reduce/max/1/i16", "f879337fba3643a5"),
    ("reduce/max/1/i32", "8475cc4372b65e7a"),
    ("reduce/max/1/i64", "193d325ee2529910"),
    ("reduce/max/1/i8", "3c4046a74732fa9e"),
    ("reduce/max/1/u16", "758dd645636b9a4c"),
    ("reduce/max/1/u32", "ac7374f0bc36492e"),
    ("reduce/max/1/u64", "495bb188b9355022"),
    ("reduce/max/1/u8", "e0be9d4df5a0a86e"),
    ("reduce/mul/0/bf16", "8db47de17badc75a"),
    ("reduce/mul/0/f16", "042769a34a146672"),
    ("reduce/mul/0/f32", "c908cab22e4ba58d"),
    ("reduce/mul/0/f64", "0e526916730f3fce"),
    ("reduce/mul/0/i16", "c7b04174ff11fc5c"),
    ("reduce/mul/0/i32", "b2fa9b4508c1625a"),
    ("reduce/mul/0/i64", "e800dd850c314a12"),
    ("reduce/mul/0/i8", "9450df02e083b020"),
    ("reduce/mul/0/u16", "59417a10015d0d16"),
    ("reduce/mul/0/u32", "bd9233ab4b07ae69"),
    ("reduce/mul/0/u64", "d247ff12b0edf2ca"),
    ("reduce/mul/0/u8", "312ef1f53c18927d"),
    ("reduce/mul/1/bf16", "0efb9a213054ff6f"),
    ("reduce/mul/1/f16", "b34c3d82a2564b0a"),
    ("reduce/mul/1/f32", "4d2323d7b9efb9fe"),
    ("reduce/mul/1/f64", "49f5eb5b369257f7"),
    ("reduce/mul/1/i16", "66687aadf862bd77"),
    ("reduce/mul/1/i32", "66687aadf862bd77"),
    ("reduce/mul/1/i64", "66687aadf862bd77"),
    ("reduce/mul/1/i8", "66687aadf862bd77"),
    ("reduce/mul/1/u16", "66687aadf862bd77"),
    ("reduce/mul/1/u32", "66687aadf862bd77"),
    ("reduce/mul/1/u64", "66687aadf862bd77"),
    ("reduce/mul/1/u8", "66687aadf862bd77"),
    ("shl/i16", "db955118b5488c1d"),
    ("shl/i32", "de2f256064a0af79"),
    ("shl/i64", "de2f256064a0af79"),
    ("shl/i8", "8ffc7518ca119591"),
    ("shl/u16", "5d44b75acaa15d18"),
    ("shl/u32", "de2f256064a0af79"),
    ("shl/u64", "de2f256064a0af79"),
    ("shl/u8", "90f5a0398c73479b"),
    ("shr/i16", "f77a4ec0179ada83"),
    ("shr/i32", "ce86f7037483897e"),
    ("shr/i64", "907d23efb8f2e8d8"),
    ("shr/i8", "a1ecc0a769333abc"),
    ("shr/u16", "b269a67919bbdbc0"),
    ("shr/u32", "de2f256064a0af79"),
    ("shr/u64", "de2f256064a0af79"),
    ("shr/u8", "99d342f952ca0a7f"),
    ("sin/bf16", "6af4c91279816742"),
    ("sin/f16", "29f602197502b035"),
    ("sin/f32", "86e7331a239634ed"),
    ("sin/f64", "98a48a70af1d19b3"),
    ("sqrt/bf16", "13bd627d7e499fc1"),
    ("sqrt/f16", "0c3b63d9d6f22c5a"),
    ("sqrt/f32", "696f452334fa7d68"),
    ("sqrt/f64", "02a38e4f0d8a8bbb"),
    ("trunc/bf16", "b7abffb0807481df"),
    ("trunc/f16", "d8d32aadd380a99a"),
    ("trunc/f32", "059a48e77ea9afa4"),
    ("trunc/f64", "f3d86d1cb0ed5104"),
    ("trunc/i16", "12e451fc1e691449"),
    ("trunc/i32", "3b23e93577a85884"),
    ("trunc/i64", "d4e949d12eef7db9"),
    ("trunc/i8", "db443f9c45562a59"),
    ("trunc/u16", "e0a8cb89d37eedb9"),
    ("trunc/u32", "cb1570ef5fe738f5"),
    ("trunc/u64", "75bd8653aea6938a"),
    ("trunc/u8", "6bbd214d72d33c83"),
    ("xor/i16", "33a2fabeb3f48437"),
    ("xor/i32", "e047d52012cc664d"),
    ("xor/i64", "d91ae50223c7cac1"),
    ("xor/i8", "7f566da17874a4f1"),
    ("xor/u16", "d2529645f4ee09fc"),
    ("xor/u32", "dd1133469a789d11"),
    ("xor/u64", "1b6d3d7daf2a68cc"),
    ("xor/u8", "1d54ebaf1082caac"),
];
