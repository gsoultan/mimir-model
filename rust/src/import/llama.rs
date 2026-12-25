use super::build::{float, int, ints, string, to, Builder};
use super::{Source, SourceTensor};
use crate::error::{bail, Result};
use crate::graph::{AttrBuf, SymDimBuf, Update};
use crate::metadata::{Metadata, Value};
use crate::{byte_size, DType, Opcode, ValueKind};
use std::borrow::Cow;
use std::collections::HashSet;

/// Longer contexts are refused, so that a typo cannot ask for an enormous
/// cache.
const MAX_CONTEXT: u64 = 1 << 20;
const F16: DType = DType::F16;
const F32: DType = DType::F32;
const I64: DType = DType::I64;
const BOOL: DType = DType::BOOL;

const MAX_SLOTS: u64 = 1 << 10;

/// The values of `general.architecture` that [`build_llama`] knows.
pub const LLAMA_ARCHITECTURES: [&str; 6] = ["llama", "qwen2", "qwen3", "gemma2", "gemma3", "phi3"];

/// What [`build_llama`] writes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LlamaOptions {
    /// Positions of the key-value cache; 0 means the model's own context
    /// length.
    pub context: u64,
    /// Writes the matrix products with quantized weights as
    /// `dequant_matmul_a8`, which lets a runtime round the activations to
    /// 8-bit blocks as llama.cpp does, instead of `dequant_matmul`.
    pub a8: bool,
    /// Keeps the key-value cache in f16, in half the memory of f32.
    pub f16_cache: bool,
    /// Sequences the cache holds at once, so that a runtime can serve
    /// several requests in one run; 0 and 1 mean one. With more, the graph
    /// has a third input, `slots`.
    pub slots: u64,
}

/// The hyperparameters of a decoder-only transformer.
#[derive(Clone, Debug, PartialEq)]
pub struct LlamaConfig {
    /// One of [`LLAMA_ARCHITECTURES`].
    pub arch: String,
    /// Number of layers.
    pub layers: u64,
    /// Width of the embeddings.
    pub embed: u64,
    /// Width of the feed-forward layers.
    pub ffn: u64,
    /// Query heads.
    pub heads: u64,
    /// Key and value heads.
    pub kv_heads: u64,
    /// Features of a head.
    pub head_dim: u64,
    /// Features of a head that are rotated.
    pub rope_dims: u64,
    /// Base of the rotary frequencies.
    pub rope_theta: f64,
    /// Epsilon of the norms.
    pub norm_eps: f64,
    /// Number of tokens.
    pub vocab: u64,
    /// Positions the cache holds of each sequence.
    pub context: u64,
    /// The context length the model was trained with.
    pub max_context: u64,
    /// Sequences the cache holds at once.
    pub slots: u64,
    /// Divides the rotary frequencies of the global layers.
    pub rope_scale: Option<f64>,
    /// Scales the rotated features, as Phi 3's LongRoPE does.
    pub rope_attn_factor: Option<f64>,
    /// The sliding window of the local layers, in positions, and which
    /// layers are local: all but every n-th.
    pub window: Option<(u64, u64)>,
    /// The rotary base of the local layers, if it is not `rope_theta`.
    pub local_theta: Option<f64>,
    /// Scale of the attention scores, if it is not 1/√`head_dim`.
    pub attn_scale: Option<f64>,
    /// Caps the attention scores at ±c by c·tanh(x/c).
    pub attn_softcap: Option<f64>,
    /// Caps the logits in the same way.
    pub final_softcap: Option<f64>,
}

/// Reads the hyperparameters under the architecture's prefix.
struct Keys<'m> {
    md: &'m Metadata,
    arch: &'m str,
}

impl Keys<'_> {
    fn value(&self, key: &str) -> Option<&Value> {
        self.md.0.get(&format!("{}.{key}", self.arch))
    }

    fn str(&self, key: &str) -> &str {
        match self.value(key) {
            Some(Value::String(s)) => s,
            _ => "",
        }
    }

    /// A positive integer, or `None` when the key is missing.
    fn opt(&self, key: &str) -> Result<Option<u64>> {
        let v = match self.value(key) {
            None => return Ok(None),
            Some(Value::Int(v)) => u64::try_from(*v).unwrap_or(0),
            Some(Value::Uint(v)) => *v,
            Some(_) => 0,
        };
        if v == 0 || v > 1 << 24 {
            bail!(BadSource, "metadata {}.{key} is invalid", self.arch);
        }
        Ok(Some(v))
    }

    fn need(&self, key: &str) -> Result<u64> {
        match self.opt(key)? {
            Some(v) => Ok(v),
            None => bail!(BadSource, "metadata {}.{key} is missing", self.arch),
        }
    }

    /// A positive number, or `None` when the key is missing.
    fn float(&self, key: &str) -> Result<Option<f64>> {
        let v = match self.value(key) {
            None => return Ok(None),
            Some(Value::Float(v)) => *v,
            Some(Value::Int(v)) => *v as f64,
            Some(Value::Uint(v)) => *v as f64,
            Some(_) => 0.0,
        };
        if v > 0.0 && v.is_finite() {
            return Ok(Some(v));
        }
        bail!(BadSource, "metadata {}.{key} is invalid", self.arch)
    }
}

impl LlamaConfig {
    /// Reads the hyperparameters from GGUF's metadata, for a cache of
    /// `context` positions, or of the model's context length if that is 0.
    pub fn read(md: &Metadata, context: u64) -> Result<LlamaConfig> {
        let arch = match md.0.get("general.architecture") {
            Some(Value::String(s)) => s.as_str(),
            _ => "",
        };
        if !LLAMA_ARCHITECTURES.contains(&arch) {
            bail!(
                BadSource,
                "architecture {arch:?}: a graph can be built for {LLAMA_ARCHITECTURES:?} only"
            );
        }
        let k = Keys { md, arch };
        let layers = k.need("block_count")?;
        let embed = k.need("embedding_length")?;
        let ffn = k.need("feed_forward_length")?;
        let heads = k.need("attention.head_count")?;
        let max_context = k.need("context_length")?;
        let kv_heads = k.opt("attention.head_count_kv")?.unwrap_or(heads);
        if heads % kv_heads != 0 {
            bail!(
                BadSource,
                "{heads} heads are no multiple of {kv_heads} key-value heads"
            );
        }
        let head_dim = match k.opt("attention.key_length")? {
            Some(d) => d,
            None if embed % heads == 0 => embed / heads,
            None => bail!(
                BadSource,
                "the embedding length {embed} is no multiple of {heads} heads"
            ),
        };
        let values = k.opt("attention.value_length")?.unwrap_or(head_dim);
        if values != head_dim {
            bail!(
                BadSource,
                "values of {values} features for keys of {head_dim}"
            );
        }
        let rope_dims = k.opt("rope.dimension_count")?.unwrap_or(head_dim);
        if rope_dims % 2 != 0 || rope_dims > head_dim {
            bail!(
                BadSource,
                "{rope_dims} rotated features of heads of {head_dim}"
            );
        }
        let rope_theta = k.float("rope.freq_base")?.unwrap_or(10000.0);
        // llama.cpp reads a missing scaling type as linear, by 1 if the
        // file has no factor. Phi 3's LongRoPE is in its factor tensors.
        let rope_scale = match k.str("rope.scaling.type") {
            "" | "linear" => match k.float("rope.scaling.factor")? {
                Some(f) => Some(f),
                None => k.float("rope.scale_linear")?,
            },
            "none" => None,
            "longrope" if arch == "phi3" => None,
            s => bail!(BadSource, "rope scaling {s:?} is not supported for {arch}"),
        };
        let rope_attn_factor = k.float("rope.scaling.attn_factor")?;
        let Some(norm_eps) = k.float("attention.layer_norm_rms_epsilon")? else {
            bail!(
                BadSource,
                "metadata {arch}.attention.layer_norm_rms_epsilon is missing"
            );
        };
        let mut c = LlamaConfig {
            arch: arch.into(),
            layers,
            embed,
            ffn,
            heads,
            kv_heads,
            head_dim,
            rope_dims,
            rope_theta,
            norm_eps,
            vocab: 0,
            context: if context > 0 { context } else { max_context },
            max_context,
            slots: 1,
            rope_scale: rope_scale.filter(|f| *f != 1.0),
            rope_attn_factor: rope_attn_factor.filter(|f| *f != 1.0),
            window: None,
            local_theta: None,
            attn_scale: None,
            attn_softcap: None,
            final_softcap: None,
        };
        if arch == "gemma2" || arch == "gemma3" {
            let second = arch == "gemma2";
            // Gemma scales the queries by 1/√query_pre_attn_scalar, which
            // GGUF does not carry. llama.cpp takes it to be the head size,
            // but embedding/heads for the 27B models, which it knows by
            // their number of layers.
            let scalar = match (second, layers) {
                (true, 46) | (false, 62) => embed / heads,
                _ => head_dim,
            };
            c.attn_scale = Some(1.0 / (scalar as f64).sqrt()).filter(|s| s.is_finite());
            if second {
                c.attn_softcap = k.float("attn_logit_softcapping")?;
            }
            c.final_softcap = k.float("final_logit_softcapping")?;
            let window = k.opt("attention.sliding_window")?;
            let every = k.opt("attention.sliding_window_pattern")?;
            let theta = k.float("rope.freq_base_swa")?;
            if let Some(w) = window.or(second.then_some(4096)) {
                c.window = Some((w, every.unwrap_or(if second { 2 } else { 6 })));
                c.local_theta = Some(theta.unwrap_or(if second { rope_theta } else { 10000.0 }));
            }
        }
        if c.context > MAX_CONTEXT {
            bail!(
                BadSource,
                "a context of {} positions, more than {MAX_CONTEXT}",
                c.context
            );
        }
        Ok(c)
    }

    /// Whether layer `l` attends to a sliding window only.
    pub fn is_local(&self, l: u64) -> bool {
        self.window
            .is_some_and(|(_, every)| every > 0 && l % every < every - 1)
    }

    fn is_gemma(&self) -> bool {
        self.arch.starts_with("gemma")
    }
}

/// How a layer rotates its queries and keys.
struct Rope {
    version: i64,
    attrs: Vec<AttrBuf>,
    factors: Option<u32>,
}

/// The ropes of the global layers and of the local ones. llama.cpp rotates
/// adjacent pairs of features for the llama architecture, and the first
/// half of each head against the second for the others.
fn ropes(b: &mut Builder<'_, '_>, c: &LlamaConfig) -> Result<(Rope, Rope)> {
    let base = |theta| Rope {
        version: 1,
        attrs: vec![
            float("theta", theta),
            int("interleaved", (c.arch == "llama").into()),
            int("rotary_dims", c.rope_dims as i64),
        ],
        factors: None,
    };
    let mut global = base(c.rope_theta);
    let local = base(c.local_theta.unwrap_or(c.rope_theta));
    if let Some(f) = c.rope_scale {
        global.version = 2;
        global.attrs.push(float("freq_scale", 1.0 / f));
    }
    if let Some(f) = c.rope_attn_factor {
        global.version = 2;
        global.attrs.push(float("attn_factor", f));
    }
    if b.find(ROPE_FREQS).is_some() {
        let f = b.weight(ROPE_FREQS, &[c.rope_dims as i64 / 2])?;
        if b.dtype(f) != Some(F32) {
            bail!(BadSource, "tensor {ROPE_FREQS:?} is not f32");
        }
        global.version = 2;
        global.factors = Some(f);
    }
    Ok((global, local))
}

/// Divides the frequency of each rotary pair, from Llama 3.1 on.
const ROPE_FREQS: &str = "rope_freqs.weight";

fn rope(
    b: &mut Builder<'_, '_>,
    name: &str,
    x: u32,
    positions: u32,
    r: &Rope,
    shape: &[i64],
) -> u32 {
    let mut inputs = vec![x, positions];
    inputs.extend(r.factors);
    b.call(
        ("rope", r.version),
        &inputs,
        (name, F32, shape),
        r.attrs.iter().cloned(),
    )
}

/// x times the transpose of w, plus a bias if there is one: `linear` for
/// f32 weights, and `dequant_matmul` for the others or, with 8-bit
/// activations, `dequant_matmul_a8`, in the blocks llama.cpp pairs with the
/// dtype: 256 values for the K-quants and 32 for the rest.
fn matmul(
    b: &mut Builder<'_, '_>,
    a8: bool,
    name: &str,
    (x, w, bias): (u32, u32, Option<u32>),
    shape: &[i64],
) -> u32 {
    let mut inputs = vec![x, w];
    inputs.extend(bias);
    let out = (name, F32, shape);
    match b.dtype(w) {
        Some(F32) => b.call(("linear", 1), &inputs, out, []),
        Some(DType::Q4_K | DType::Q6_K) if a8 => {
            b.call(("dequant_matmul_a8", 2), &inputs, out, [int("block", 256)])
        }
        _ if a8 => b.call(("dequant_matmul_a8", 1), &inputs, out, []),
        _ => b.call(("dequant_matmul", 1), &inputs, out, []),
    }
}

/// Adds to a source the graph of its forward pass, with a key-value cache,
/// and returns the hyperparameters it read from GGUF's metadata.
///
/// It knows the decoder-only transformers of the Llama family, by
/// `general.architecture`: Llama 1 to 3 and Mistral (`llama`), Qwen 2, 2.5
/// and 3, Gemma 2 and 3, and Phi 3, 3.5 and 4 (`phi3`). A run takes a block
/// of tokens:
///
/// ```text
/// inputs:    tokens    i32[1, T]   token ids
///            positions i64[1, T]   their positions in the sequence
///            slots     i64[1, T]   their sequences, if there are several
/// outputs:   logits    f32[1, T, V]
/// variables: blk.N.cache_k, blk.N.cache_v  [1, kv_heads, C, head_dim]
/// ```
///
/// Each layer scatters its new keys and values into the cache at the
/// positions given, and attends over the whole cache with a mask that hides
/// what comes later. So a prompt is one run at positions 0 to T-1, and each
/// token after it a run with T = 1.
///
/// After an error the source may be left with some tensors changed.
pub fn build_llama(s: &mut Source<'_>, o: &LlamaOptions) -> Result<LlamaConfig> {
    let mut c = LlamaConfig::read(&s.metadata, o.context)?;
    if s.graph.is_some() {
        bail!(BadSource, "the source already has a graph");
    }
    if c.arch == "phi3" {
        split_phi3(s, &c)?;
    }
    let mut b = Builder::new(&mut s.tensors);
    let b = &mut b;
    let (table, table_dtype) = match b.find("token_embd.weight") {
        Some((i, t)) if matches!(*t.shape, [_, e] if e == c.embed) => {
            c.vocab = t.shape.first().copied().unwrap_or(0);
            (i, t.dtype)
        }
        _ => bail!(
            BadSource,
            "tensor token_embd.weight is missing or not [V, {}]",
            c.embed
        ),
    };
    c.slots = o.slots.max(1);
    if c.slots > MAX_SLOTS || c.slots * c.context > MAX_CONTEXT {
        bail!(
            BadSource,
            "a cache of {} slots of {} positions, more than {MAX_CONTEXT}",
            c.slots,
            c.context
        );
    }
    let cache_dtype = if o.f16_cache { F16 } else { F32 };
    // Each at most 2^24.
    let [e, f, h, hkv, d, v] =
        [c.embed, c.ffn, c.heads, c.kv_heads, c.head_dim, c.vocab].map(|x| x as i64);
    let cl = (c.slots * c.context) as i64;
    let (qd, kd) = (h * d, hkv * d);
    b.sym_dims = vec![SymDimBuf {
        name: "T".into(),
        bound: cl,
    }];
    // The first symbolic dimension, and also what reshape takes for one.
    const T: i64 = -1;

    let tokens = b.input(("tokens", DType::I32, &[1, T]));
    let positions = b.input(("positions", I64, &[1, T]));

    // The mask of every layer: the query at position p sees key j if not
    // p < j. With several slots, position p of slot s is s·C+p in the
    // cache, and sees s·C to s·C+p: the keys j < s·C are hidden too.
    let all: Vec<u8> = (0..cl).flat_map(i64::to_le_bytes).collect();
    let kpos = b.add(
        SourceTensor {
            name: "mim.kv_positions".into(),
            dtype: I64,
            shape: vec![1, 1, 1, cl as u64],
            data: Cow::Owned(all),
        },
        ValueKind::Const,
    )?;
    let (mut at, mut start) = (positions, None);
    if c.slots > 1 {
        let slots = b.input(("slots", I64, &[1, T]));
        let size = b.constant("slot_size", 2, I64, int("value", c.context as i64));
        let s = b.op(
            Opcode::MUL,
            &[slots, size],
            ("slot_start", I64, &[1, T]),
            [],
        );
        at = b.op(
            Opcode::ADD,
            &[s, positions],
            ("slot_positions", I64, &[1, T]),
            [],
        );
        start = Some(s);
    }
    let (column, grid) = ([1, 1, T, 1], [1, 1, T, cl]);
    let as_column = [ints("shape", &column)];
    let qpos = b.op(
        Opcode::RESHAPE,
        &[at],
        ("query_positions", I64, &column),
        as_column.clone(),
    );
    let mut hidden = b.op(
        Opcode::CMPLT,
        &[qpos, kpos],
        ("mask.future", BOOL, &grid),
        [],
    );
    if let Some(start) = start {
        let qstart = b.op(
            Opcode::RESHAPE,
            &[start],
            ("query_slot_start", I64, &column),
            as_column.clone(),
        );
        let before = b.op(
            Opcode::CMPLT,
            &[kpos, qstart],
            ("mask.other_slots", BOOL, &grid),
            [],
        );
        hidden = b.op(
            Opcode::OR,
            &[hidden, before],
            ("mask.hidden", BOOL, &grid),
            [],
        );
    }
    let truth = b.constant("true", 4, BOOL, int("value", 1));
    let mask = b.op(Opcode::XOR, &[hidden, truth], ("mask", BOOL, &grid), []);
    // A local layer's mask also hides the keys j < p - W + 1. Slots start C
    // apart and W < C matters only within one, so this has no slot term.
    let mut local_mask = mask;
    if let Some((w, _)) = c.window.filter(|(w, _)| *w < c.context) {
        let off = b.constant("window_offset", 4, I64, int("value", 1 - w as i64));
        let edge = b.op(
            Opcode::ADD,
            &[qpos, off],
            ("window_start", I64, &column),
            [],
        );
        let old = b.op(
            Opcode::CMPLT,
            &[kpos, edge],
            ("mask.outside_window", BOOL, &grid),
            [],
        );
        let either = b.op(
            Opcode::OR,
            &[hidden, old],
            ("mask.local_hidden", BOOL, &grid),
            [],
        );
        local_mask = b.op(
            Opcode::XOR,
            &[either, truth],
            ("mask.local", BOOL, &grid),
            [],
        );
    }
    let cache_index = b.op(
        Opcode::RESHAPE,
        &[at],
        ("cache_index", I64, &[T]),
        [ints("shape", &[T])],
    );

    let te = [1, T, e];
    let table = b.stored(table, ValueKind::Weight)?;
    let look_up = ("embedding", 1);
    let mut x = if table_dtype == F32
        || table_dtype.is_block()
        || matches!(table_dtype, DType::F8_E4M3 | DType::F8_E5M2)
    {
        b.call(look_up, &[table, tokens], ("embed", F32, &te), [])
    } else {
        let raw = b.call(
            look_up,
            &[table, tokens],
            ("embed.raw", table_dtype, &te),
            [],
        );
        b.op(Opcode::CAST, &[raw], ("embed", F32, &te), [to(F32)])
    };
    let scalar = |b: &mut Builder<'_, '_>, name, v| b.constant(name, 3, F32, float("value", v));
    if c.is_gemma() {
        let scale = scalar(b, "embed_scale", (e as f64).sqrt());
        x = b.op(Opcode::MUL, &[x, scale], ("embed.scaled", F32, &te), []);
    }

    let eps = [float("epsilon", c.norm_eps)];
    let norm = |b: &mut Builder<'_, '_>, name: &str, x, scale, shape: &[i64]| {
        let scale = b.f32_of(scale);
        b.call(
            ("rms_norm", 1),
            &[x, scale],
            (name, F32, shape),
            eps.clone(),
        )
    };
    let (global, local) = ropes(b, &c)?;
    let mut attn_attrs = vec![int("num_kv_heads", hkv)];
    attn_attrs.extend(c.attn_scale.map(|v| float("scale", v)));
    attn_attrs.extend(c.attn_softcap.map(|v| float("softcap", v)));
    let cache_shape = [1, hkv, cl, d];
    let head_norms = matches!(&*c.arch, "qwen3" | "gemma3");
    for l in 0..c.layers {
        let p = |name: &str| format!("blk.{l}.{name}");
        let attn_norm = b.weight(&p("attn_norm.weight"), &[e])?;
        let wq = b.weight(&p("attn_q.weight"), &[qd, e])?;
        let wk = b.weight(&p("attn_k.weight"), &[kd, e])?;
        let wv = b.weight(&p("attn_v.weight"), &[kd, e])?;
        let wo = b.weight(&p("attn_output.weight"), &[e, qd])?;
        let ffn_norm = b.weight(&p("ffn_norm.weight"), &[e])?;
        let wg = b.weight(&p("ffn_gate.weight"), &[f, e])?;
        let wu = b.weight(&p("ffn_up.weight"), &[f, e])?;
        let wd = b.weight(&p("ffn_down.weight"), &[e, f])?;
        let (mut q_norm, mut k_norm) = (None, None);
        if head_norms {
            q_norm = Some(b.weight(&p("attn_q_norm.weight"), &[d])?);
            k_norm = Some(b.weight(&p("attn_k_norm.weight"), &[d])?);
        }
        let mut post = None;
        if c.is_gemma() {
            let attn = b.weight(&p("post_attention_norm.weight"), &[e])?;
            post = Some((attn, b.weight(&p("post_ffw_norm.weight"), &[e])?));
        }
        let mut biases = [None; 3];
        if c.arch == "qwen2" {
            for (bias, (name, n)) in biases.iter_mut().zip([("q", qd), ("k", kd), ("v", kd)]) {
                let w = b.weight(&p(&format!("attn_{name}.bias")), &[n])?;
                *bias = Some(b.f32_of(w));
            }
        }
        let [bq, bk, bv] = biases;
        let cache_k = b.zeros((&p("cache_k"), cache_dtype, &cache_shape));
        let cache_v = b.zeros((&p("cache_v"), cache_dtype, &cache_shape));

        let y = norm(b, &p("attn_in"), x, attn_norm, &te);
        let q = matmul(b, o.a8, &p("q"), (y, wq, bq), &[1, T, qd]);
        let k = matmul(b, o.a8, &p("k"), (y, wk, bk), &[1, T, kd]);
        let v = matmul(b, o.a8, &p("v"), (y, wv, bv), &[1, T, kd]);
        // [1, T, n·D] to [1, n, T, D].
        let split = |b: &mut Builder<'_, '_>, name: &str, y, n, scale: Option<u32>| {
            let shape = [1, T, n, d];
            let mut y = b.op(
                Opcode::RESHAPE,
                &[y],
                (&p(&format!("{name}.heads")), F32, &shape),
                [ints("shape", &shape)],
            );
            if let Some(scale) = scale {
                y = norm(b, &p(&format!("{name}.normed")), y, scale, &shape);
            }
            b.op(
                Opcode::PERMUTE,
                &[y],
                (&p(&format!("{name}.bhtd")), F32, &[1, n, T, d]),
                [ints("perm", &[0, 2, 1, 3])],
            )
        };
        let q = split(b, "q", q, h, q_norm);
        let k = split(b, "k", k, hkv, k_norm);
        let mut v = split(b, "v", v, hkv, None);
        let (r, layer_mask) = match c.is_local(l) {
            true => (&local, local_mask),
            false => (&global, mask),
        };
        let kv_shape = [1, hkv, T, d];
        let q = rope(b, &p("q.rope"), q, positions, r, &[1, h, T, d]);
        let mut k = rope(b, &p("k.rope"), k, positions, r, &kv_shape);
        let mut attention = ("attention", 1);
        if o.f16_cache {
            // Rounded as they go into the cache, which version 2 reads as
            // they are.
            k = b.op(Opcode::CAST, &[k], (&p("k.f16"), F16, &kv_shape), [to(F16)]);
            v = b.op(Opcode::CAST, &[v], (&p("v.f16"), F16, &kv_shape), [to(F16)]);
            attention.1 = 2;
        }
        let store = |b: &mut Builder<'_, '_>, name: &str, variable, new| {
            let value = b.op(
                Opcode::SCATTER,
                &[variable, cache_index, new],
                (&p(name), cache_dtype, &cache_shape),
                [int("axis", 2)],
            );
            (Update { variable, value }, value)
        };
        let (update_k, k) = store(b, "cache_k.next", cache_k, k);
        let (update_v, v) = store(b, "cache_v.next", cache_v, v);
        b.updates.extend([update_k, update_v]);

        let mut y = b.call(
            attention,
            &[q, k, v, layer_mask],
            (&p("attn"), F32, &[1, h, T, d]),
            attn_attrs.iter().cloned(),
        );
        y = b.op(
            Opcode::PERMUTE,
            &[y],
            (&p("attn.bthd"), F32, &[1, T, h, d]),
            [ints("perm", &[0, 2, 1, 3])],
        );
        let merged = [1, T, qd];
        y = b.op(
            Opcode::RESHAPE,
            &[y],
            (&p("attn.merged"), F32, &merged),
            [ints("shape", &merged)],
        );
        y = matmul(b, o.a8, &p("attn_out"), (y, wo, None), &te);
        if let Some((scale, _)) = post {
            y = norm(b, &p("attn_post"), y, scale, &te);
        }
        x = b.op(Opcode::ADD, &[x, y], (&p("resid_attn"), F32, &te), []);

        let wide = [1, T, f];
        let y = norm(b, &p("ffn_in"), x, ffn_norm, &te);
        let gate = matmul(b, o.a8, &p("gate"), (y, wg, None), &wide);
        let up = matmul(b, o.a8, &p("up"), (y, wu, None), &wide);
        let y = if c.is_gemma() {
            b.call(
                ("geglu", 1),
                &[gate, up],
                (&p("geglu"), F32, &wide),
                [string("approximate", "tanh")],
            )
        } else {
            b.call(("swiglu", 1), &[gate, up], (&p("swiglu"), F32, &wide), [])
        };
        let mut y = matmul(b, o.a8, &p("down"), (y, wd, None), &te);
        if let Some((_, scale)) = post {
            y = norm(b, &p("ffn_post"), y, scale, &te);
        }
        x = b.op(Opcode::ADD, &[x, y], (&p("resid_ffn"), F32, &te), []);
    }

    let out_norm = b.weight("output_norm.weight", &[e])?;
    // Without a matrix of its own, the head is the embedding table.
    let head = match b.find("output.weight") {
        Some(_) => b.weight("output.weight", &[v, e])?,
        None => table,
    };
    x = norm(b, "final_norm", x, out_norm, &te);
    let tv = [1, T, v];
    let logits = if let Some(cap) = c.final_softcap {
        let raw = matmul(b, o.a8, "logits.raw", (x, head, None), &tv);
        let inverse = scalar(b, "logit_softcap.inv", 1.0 / cap);
        let y = b.op(
            Opcode::MUL,
            &[raw, inverse],
            ("logits.scaled", F32, &tv),
            [],
        );
        let y = b.call(("tanh", 1), &[y], ("logits.tanh", F32, &tv), []);
        let cap = scalar(b, "logit_softcap", cap);
        b.op(Opcode::MUL, &[y, cap], ("logits", F32, &tv), [])
    } else {
        matmul(b, o.a8, "logits", (x, head, None), &tv)
    };
    b.output(logits);
    s.graph = Some(b.finish()?);
    s.metadata
        .insert("mim.context_length", Value::Int(c.context as i64));
    if c.slots > 1 {
        s.metadata.insert("mim.slots", Value::Int(c.slots as i64));
    }
    Ok(c)
}

/// Gives Phi 3's weights the layout of the other families, so that the
/// graph, runtimes that load weights by name and LoRA adapters see the same
/// projections: each fused `attn_qkv` becomes `attn_q`, `attn_k` and
/// `attn_v`, and an `ffn_up` with the gate's rows ahead of its own becomes
/// `ffn_gate` and `ffn_up`. A row of a block-quantized tensor is whole
/// blocks, so each part is a slice. Of the LongRoPE factors it keeps those
/// llama.cpp uses for the cache's length, as `rope_freqs.weight`: the long
/// ones past the context the model was first trained on.
fn split_phi3(s: &mut Source<'_>, c: &LlamaConfig) -> Result<()> {
    let original = match s
        .metadata
        .0
        .get("phi3.rope.scaling.original_context_length")
    {
        Some(Value::Int(v)) => u64::try_from(*v).unwrap_or(0),
        Some(Value::Uint(v)) => *v,
        _ => 0,
    };
    let original = match original {
        0 | 0x7FFF_FFFF.. => c.max_context,
        v => v,
    };
    let (mut keep, mut drop) = ("rope_factors_short.weight", "rope_factors_long.weight");
    if c.context > original {
        (keep, drop) = (drop, keep);
    }
    let names: HashSet<String> = s.tensors.iter().map(|t| t.name.clone()).collect();
    if names.contains(drop) && !names.contains(keep) {
        bail!(
            BadSource,
            "tensor {keep:?} is missing, which a cache of {} positions needs",
            c.context
        );
    }
    let block = |name: &str, suffix: &str| -> Option<String> {
        let p = name.strip_suffix(suffix)?;
        let l = p.strip_prefix("blk.")?.strip_suffix('.')?;
        l.parse::<u32>().is_ok().then(|| p.to_owned())
    };
    let (qd, kd) = (c.heads * c.head_dim, c.kv_heads * c.head_dim);
    let mut out = Vec::with_capacity(s.tensors.len());
    for mut t in std::mem::take(&mut s.tensors) {
        if let Some(p) = block(&t.name, "attn_qkv.weight") {
            let parts = [("attn_q", qd), ("attn_k", kd), ("attn_v", kd)];
            split_rows(&t, &p, &parts, c.embed, &mut out)?;
        } else if let Some(p) = block(&t.name, "ffn_up.weight")
            .filter(|p| !names.contains(&format!("{p}ffn_gate.weight")))
        {
            let parts = [("ffn_gate", c.ffn), ("ffn_up", c.ffn)];
            split_rows(&t, &p, &parts, c.embed, &mut out)?;
        } else if t.name == keep && !names.contains(ROPE_FREQS) {
            t.name = ROPE_FREQS.into();
            out.push(t);
        } else if t.name != keep && t.name != drop {
            out.push(t);
        }
    }
    let mut seen = HashSet::with_capacity(out.len());
    for t in &out {
        if !seen.insert(&t.name) {
            bail!(BadSource, "tensor {:?} is both fused and apart", t.name);
        }
    }
    s.tensors = out;
    Ok(())
}

/// Splits a matrix by rows into tensors `{prefix}{name}.weight`.
fn split_rows<'a>(
    t: &SourceTensor<'a>,
    prefix: &str,
    parts: &[(&str, u64)],
    width: u64,
    out: &mut Vec<SourceTensor<'a>>,
) -> Result<()> {
    let total: u64 = parts.iter().map(|(_, rows)| rows).sum();
    if t.shape != [total, width] {
        bail!(
            BadSource,
            "tensor {:?} is {:?}, where {:?} is needed",
            t.name,
            t.shape,
            [total, width]
        );
    }
    let row = byte_size(t.dtype, &[width])?;
    let mut at = 0;
    for (name, rows) in parts {
        let n = rows * row;
        let data = match &t.data {
            Cow::Borrowed(b) => crate::bytes::sub(b, at, n).map(Cow::Borrowed),
            Cow::Owned(b) => crate::bytes::sub(b, at, n).map(|b| Cow::Owned(b.to_vec())),
        };
        let Some(data) = data else {
            bail!(BadSource, "tensor {:?} is too short", t.name);
        };
        at += n;
        out.push(SourceTensor {
            name: format!("{prefix}{name}.weight"),
            dtype: t.dtype,
            shape: vec![*rows, width],
            data,
        });
    }
    Ok(())
}
