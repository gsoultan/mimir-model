//! Decoder-only language models, described as llama.cpp's converter writes
//! them, so that `build_llama` builds the same graph as for the GGUF file.

use super::config::{Config, EMPTY};
use super::tokenizer::{Reader, BYTE, CONTROL, NORMAL, UNKNOWN, UNUSED, USER_DEFINED};
use super::{optional, HfFiles};
use crate::error::{bail, Result};
use crate::import::{Source, SourceTensor};
use crate::json::Json;
use crate::math;
use crate::metadata::{Metadata, Value};
use crate::{bf16_to_f32, byte_size, f16_to_f32, DType};
use std::borrow::Cow;
use std::collections::HashMap;

/// GGUF's name of a tensor, or `None` for one the model has no use for.
fn tensor_name(gemma: bool, name: &str) -> Result<Option<String>> {
    let known = match name {
        "model.embed_tokens.weight" => Some("token_embd.weight".into()),
        "model.norm.weight" => Some("output_norm.weight".into()),
        "lm_head.weight" => Some("output.weight".into()),
        _ => layer_tensor(gemma, name),
    };
    match known {
        Some(n) if n.is_empty() => Ok(None),
        Some(n) => Ok(Some(n)),
        None => bail!(BadSource, "tensor {name:?} is not part of the model"),
    }
}

fn layer_tensor(gemma: bool, name: &str) -> Option<String> {
    let (layer, rest) = name.strip_prefix("model.layers.")?.split_once('.')?;
    if layer.is_empty() || !layer.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let to = match rest {
        "input_layernorm.weight" => "attn_norm.weight",
        "post_attention_layernorm.weight" if gemma => "post_attention_norm.weight",
        "post_attention_layernorm.weight" => "ffn_norm.weight",
        "pre_feedforward_layernorm.weight" if gemma => "ffn_norm.weight",
        "post_feedforward_layernorm.weight" if gemma => "post_ffw_norm.weight",
        "self_attn.q_proj.weight" => "attn_q.weight",
        "self_attn.k_proj.weight" => "attn_k.weight",
        "self_attn.v_proj.weight" => "attn_v.weight",
        "self_attn.q_proj.bias" => "attn_q.bias",
        "self_attn.k_proj.bias" => "attn_k.bias",
        "self_attn.v_proj.bias" => "attn_v.bias",
        "self_attn.o_proj.weight" => "attn_output.weight",
        "self_attn.qkv_proj.weight" => "attn_qkv.weight",
        "self_attn.q_norm.weight" => "attn_q_norm.weight",
        "self_attn.k_norm.weight" => "attn_k_norm.weight",
        "mlp.gate_proj.weight" => "ffn_gate.weight",
        "mlp.up_proj.weight" | "mlp.gate_up_proj.weight" => "ffn_up.weight",
        "mlp.down_proj.weight" => "ffn_down.weight",
        _ if rest.ends_with("rotary_emb.inv_freq") => return Some(String::new()),
        _ => return None,
    };
    Some(format!("blk.{layer}.{to}"))
}

pub(super) fn language(
    s: &mut Source<'_>,
    arch: &str,
    top: &Config<'_, '_>,
    tokenizer: &Json<'_>,
    files: &HfFiles<'_>,
) -> Result<()> {
    let gemma = arch.starts_with("gemma");
    // The config of a model with images too has the language model's
    // nested. Its vision tower is left out.
    let nested = match top.get("text_config") {
        Some(_) if arch == "gemma3" => match top.sub("text_config") {
            Some(c) => Some(c),
            None => return top.fail("text_config", "is no object"),
        },
        _ => None,
    };
    let c = nested.as_ref().unwrap_or(top);
    let embed = c.need("hidden_size")?;
    let heads = c.need("num_attention_heads")?;
    let kv_heads = c.int("num_key_value_heads", heads)?;
    let context = c.need("max_position_embeddings")?;
    let vocab = c.need("vocab_size")?;
    let head_dim = match c.get("head_dim") {
        Some(Json::Number(_)) => c.need("head_dim")?,
        _ => embed / heads,
    };
    let mut rope_dims = head_dim;
    let part = c.float("partial_rotary_factor", 1.0)?;
    if part != 1.0 {
        rope_dims = (head_dim as f64 * part).round() as i64;
        if !(0..=head_dim).contains(&rope_dims) {
            return c.fail("partial_rotary_factor", format_args!("is {part}"));
        }
    }
    let theta = c.float("rope_theta", 10000.0)?;
    let md = &mut s.metadata;
    let mut set = |key: &str, v: Value| {
        md.insert(format!("{arch}.{key}"), v);
    };
    for (key, v) in [
        ("block_count", c.need("num_hidden_layers")?),
        ("embedding_length", embed),
        ("feed_forward_length", c.need("intermediate_size")?),
        ("context_length", context),
        ("attention.head_count", heads),
        ("attention.head_count_kv", kv_heads),
        ("rope.dimension_count", rope_dims),
    ] {
        set(key, Value::Int(v));
    }
    if head_dim * heads != embed || arch == "qwen3" || gemma {
        set("attention.key_length", Value::Int(head_dim));
        set("attention.value_length", Value::Int(head_dim));
    }
    set("rope.freq_base", Value::Float(theta));
    set(
        "attention.layer_norm_rms_epsilon",
        Value::Float(c.float("rms_norm_eps", 1e-6)?),
    );

    let mut extra = Vec::new();
    if let Some(r) = c.sub("rope_scaling") {
        match r.str("rope_type").or(r.str("type")).unwrap_or("") {
            "linear" => {
                set("rope.scaling.type", Value::String("linear".into()));
                set("rope.scaling.factor", Value::Float(r.float("factor", 1.0)?));
            }
            "llama3" if arch == "llama" => {
                let old = r.float("original_max_position_embeddings", 8192.0)?;
                let low = r.float("low_freq_factor", 1.0)?;
                let high = r.float("high_freq_factor", 4.0)?;
                let f = llama3_factors(theta, rope_dims, r.float("factor", 8.0)?, low, high, old);
                extra.push(vector("rope_freqs.weight", &f));
            }
            "longrope" | "su" if arch == "phi3" => {
                for (key, name) in [
                    ("short_factor", "rope_factors_short.weight"),
                    ("long_factor", "rope_factors_long.weight"),
                ] {
                    let f = r.floats(key)?.unwrap_or_default();
                    if f.len() as i64 != rope_dims / 2 {
                        return r.fail(
                            key,
                            format_args!(
                                "has {} factors for {rope_dims} rotated features",
                                f.len()
                            ),
                        );
                    }
                    extra.push(vector(name, &f));
                }
                let key = "original_max_position_embeddings";
                let original = match c.opt(key)? {
                    Some(v) => Some(v),
                    None => r.opt(key)?,
                };
                if let Some(original) = original {
                    let scale = context as f64 / original as f64;
                    let factor = match scale > 1.0 {
                        true => (1.0 + math::log(scale) / math::log(original as f64)).sqrt(),
                        false => 1.0,
                    };
                    set("rope.scaling.original_context_length", Value::Int(original));
                    set(
                        "rope.scaling.attn_factor",
                        Value::Float(r.float("attention_factor", factor)?),
                    );
                }
            }
            kind => {
                return r.fail(
                    "rope_type",
                    format_args!("{kind:?} is not supported for {arch}"),
                );
            }
        }
    }
    let mut softcaps = vec!["final_logit_softcapping"];
    match arch {
        "gemma2" => softcaps.push("attn_logit_softcapping"),
        "gemma3" => {
            let every = c.int("sliding_window_pattern", 6)?;
            let theta = c.float("rope_local_base_freq", 10000.0)?;
            set("attention.sliding_window_pattern", Value::Int(every));
            set("rope.freq_base_swa", Value::Float(theta));
        }
        _ => {
            softcaps.clear();
            let act = c.str("hidden_act").or(c.str("hidden_activation"));
            if act.is_some_and(|a| a != "silu") {
                return c.fail("hidden_act", format_args!("is {act:?}, not silu"));
            }
        }
    }
    if gemma {
        let window = c.int("sliding_window", 4096)?;
        set("attention.sliding_window", Value::Int(window));
    }
    for key in softcaps {
        let v = c.float(key, 0.0)?;
        if v > 0.0 {
            set(key, Value::Float(v));
        }
    }

    let mut all = Vec::with_capacity(s.tensors.len() + extra.len());
    for mut t in std::mem::take(&mut s.tensors) {
        let mut name = &*t.name;
        if arch == "gemma3" {
            if name.starts_with("vision_tower.") || name.starts_with("multi_modal_projector.") {
                continue;
            }
            name = name.strip_prefix("language_model.").unwrap_or(name);
        }
        let Some(name) = tensor_name(gemma, name)? else {
            continue;
        };
        t.name = name;
        if arch == "llama" && t.name.ends_with(".attn_q.weight") {
            t.data = interleave_rows(&t, heads as u64)?.into();
        } else if arch == "llama" && t.name.ends_with(".attn_k.weight") {
            t.data = interleave_rows(&t, kv_heads as u64)?.into();
        } else if gemma && t.name.ends_with("norm.weight") {
            t.data = plus_one(&t)?.into();
            t.dtype = DType::F32;
        }
        all.push(t);
    }
    all.append(&mut extra);
    s.tensors = all;
    if !s.metadata.0.contains_key("general.name") {
        let name = c.str("_name_or_path").unwrap_or(arch);
        s.metadata
            .insert("general.name", Value::String(name.into()));
    }
    vocabulary(&mut s.metadata, arch, top, tokenizer, files, vocab)
}

/// A one-dimensional f32 tensor.
fn vector(name: &str, v: &[f64]) -> SourceTensor<'static> {
    let data = v.iter().flat_map(|x| (*x as f32).to_le_bytes());
    SourceTensor {
        name: name.into(),
        dtype: DType::F32,
        shape: vec![v.len() as u64],
        data: Cow::Owned(data.collect()),
    }
}

/// Reorders the rows of a query or key projection from Transformers' layout,
/// which rotates the two halves of a head, to the adjacent pairs of
/// llama.cpp's llama rope: row 2j+k of a head of D rows is its row k·D/2+j.
fn interleave_rows(t: &SourceTensor<'_>, heads: u64) -> Result<Vec<u8>> {
    let (rows, width) = match *t.shape {
        [rows, width] if heads > 0 && rows % (2 * heads) == 0 => (rows, width),
        _ => bail!(
            BadSource,
            "tensor {:?} is {:?}, whose rows do not split into {heads} heads of pairs",
            t.name,
            t.shape
        ),
    };
    let row = byte_size(t.dtype, &[width])? as usize;
    if row == 0 {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(t.data.len());
    for head in t.data.chunks_exact(row * (rows / heads).max(1) as usize) {
        let (a, b) = head.split_at(head.len() / 2);
        for (a, b) in a.chunks_exact(row).zip(b.chunks_exact(row)) {
            out.extend_from_slice(a);
            out.extend_from_slice(b);
        }
    }
    Ok(out)
}

/// A Gemma norm's weight w as 1 + w in f32, as llama.cpp stores it.
fn plus_one(t: &SourceTensor<'_>) -> Result<Vec<u8>> {
    let mut out = Vec::with_capacity(t.data.len());
    let mut put = |x: f32| out.extend_from_slice(&(x + 1.0).to_le_bytes());
    let half = |b: &[u8]| u16::from_le_bytes(crate::bytes::arr(b, 0));
    match t.dtype {
        DType::F32 => t
            .data
            .chunks_exact(4)
            .for_each(|b| put(f32::from_le_bytes(crate::bytes::arr(b, 0)))),
        DType::F16 => t
            .data
            .chunks_exact(2)
            .for_each(|b| put(f16_to_f32(half(b)))),
        DType::BF16 => t
            .data
            .chunks_exact(2)
            .for_each(|b| put(bf16_to_f32(half(b)))),
        _ => bail!(BadSource, "tensor {:?} is {}, no float", t.name, t.dtype),
    }
    Ok(out)
}

/// What Llama 3.1 divides the frequency of each rotary pair by: 1 for the
/// fast ones, `factor` for the slow ones, and between them for the rest.
fn llama3_factors(base: f64, dims: i64, factor: f64, low: f64, high: f64, old: f64) -> Vec<f64> {
    let (low_wave, high_wave) = (old / low, old / high);
    let one = |i: i64| {
        let freq = 1.0 / math::pow(base, (2 * i) as f64 / dims as f64);
        let wave = 2.0 * std::f64::consts::PI / freq;
        if wave < high_wave {
            1.0
        } else if wave > low_wave {
            factor
        } else {
            let smooth = (old / wave - low) / (high - low);
            1.0 / ((1.0 - smooth) / factor + smooth)
        }
    };
    (0..dims / 2).map(one).collect()
}

/// Describes the tokenizer as GGUF does: byte-level BPE as `gpt2`, with the
/// pre-tokenizer llama.cpp names for the family, or SentencePiece's BPE as
/// `llama`, where the token that the r-th merge makes scores -r, so that
/// merging by score follows the order of the merges.
fn vocabulary(
    md: &mut Metadata,
    arch: &str,
    c: &Config<'_, '_>,
    tokenizer: &Json<'_>,
    files: &HfFiles<'_>,
    size: i64,
) -> Result<()> {
    let t = Reader::new(tokenizer)?;
    let tc = optional("tokenizer_config.json", files.tokenizer_config)?;
    let tc = Config::new(tc.as_ref().unwrap_or(EMPTY));
    let gen = optional("generation_config.json", files.generation_config)?;
    let gen = Config::new(gen.as_ref().unwrap_or(EMPTY));
    let v;
    let mut sentence_piece = false;
    if t.kind == "BPE" && t.component("pre_tokenizer", "ByteLevel").is_some() {
        let pre = match arch {
            "llama" => "llama-bpe",
            "qwen2" | "qwen3" => "qwen2",
            "phi3" => "dbrx",
            _ => bail!(
                BadSource,
                "tokenizer.json: byte-level BPE is not supported for {arch}"
            ),
        };
        let merges;
        (v, merges) = t.bpe(size)?;
        md.insert("tokenizer.ggml.model", Value::String("gpt2".into()))
            .insert("tokenizer.ggml.pre", Value::String(pre.into()))
            .insert("tokenizer.ggml.merges", Value::Strings(merges));
    } else if t.kind == "BPE" && t.model("byte_fallback").and_then(Json::as_bool) == Some(true) {
        sentence_piece = true;
        let ids = t.ids()?;
        let mut all = t.vocab(&ids, Some(size))?;
        for (token, id) in &ids {
            let byte = token.len() == 6 && token.starts_with("<0x") && token.ends_with('>');
            all.set(*id, token, if byte { BYTE } else { NORMAL });
        }
        let ids: HashMap<&str, usize> = ids.into_iter().collect();
        let mut scores = vec![0.0; all.tokens.len()];
        let mut made = String::new();
        for ((a, b), r) in t.merges()?.into_iter().zip(1..) {
            made.clear();
            made.push_str(a);
            made.push_str(b);
            let score = ids.get(&*made).and_then(|id| scores.get_mut(*id));
            if let Some(score) = score.filter(|s| **s == 0.0) {
                *score = -f64::from(r);
            }
        }
        let unknown = t.model("unk_token").and_then(Json::as_str);
        let unknown = unknown.and_then(|u| ids.get(u).copied());
        if let Some(id) = unknown {
            md.insert("tokenizer.ggml.unknown_token_id", Value::Int(id as i64));
        }
        for a in &t.added {
            let kind = match a.special {
                _ if unknown == Some(a.id) => UNKNOWN,
                true => CONTROL,
                false => USER_DEFINED,
            };
            match all.tokens.get(a.id) {
                Some(s) if !s.is_empty() => all.set_type(a.id, kind),
                _ => all.set(a.id, a.content, kind),
            }
        }
        if let Some(id) = unknown {
            all.set_type(id, UNKNOWN);
        }
        all.fill(UNUSED, |i| format!("<unused{i}>"));
        v = all;
        md.insert("tokenizer.ggml.model", Value::String("llama".into()))
            .insert("tokenizer.ggml.scores", Value::Floats(scores))
            .insert(
                "tokenizer.ggml.add_space_prefix",
                Value::Bool(t.adds_space_prefix()),
            );
    } else {
        bail!(
            BadSource,
            "tokenizer.json: a {:?} model is not supported for {arch}: want byte-level BPE, or BPE \
             with byte fallback",
            t.kind
        );
    }

    // tokenizer_config.json names a special token, as a string or an
    // object; the other configs have its id, or a list of them.
    let named = |key: &str| -> Option<i64> {
        let j = tc.get(key)?;
        let name = j.as_str().or_else(|| j.get("content")?.as_str())?;
        v.id(name).filter(|_| !name.is_empty())
    };
    let special = |key: &str| {
        let id = |c: &Config<'_, '_>| {
            let id = match c.get(&format!("{key}_id"))? {
                Json::Array(all) => all.first()?.as_i64()?,
                id => id.as_i64()?,
            };
            (0..v.tokens.len() as i64).contains(&id).then_some(id)
        };
        named(key).or_else(|| id(&gen)).or_else(|| id(c))
    };
    let Some(eos) = special("eos_token") else {
        bail!(
            BadSource,
            "neither tokenizer_config.json nor config.json names an end-of-text token"
        );
    };
    let bos = special("bos_token").unwrap_or(eos);
    md.insert("tokenizer.ggml.eos_token_id", Value::Int(eos))
        .insert("tokenizer.ggml.bos_token_id", Value::Int(bos));
    if let Some(id) = special("pad_token") {
        md.insert("tokenizer.ggml.pad_token_id", Value::Int(id));
    }
    if let Some(id) = named("unk_token") {
        md.insert("tokenizer.ggml.unknown_token_id", Value::Int(id));
    }
    let add_bos = tc.bool("add_bos_token").unwrap_or_else(|| {
        let silent = matches!(t.json, Json::Object(o) if !o.contains_key("post_processor"));
        let first = v.tokens.get(bos as usize);
        first.is_some_and(|token| t.starts_with(token))
            || silent && (sentence_piece || arch == "llama")
    });
    md.insert("tokenizer.ggml.add_bos_token", Value::Bool(add_bos));
    if let Some(template) = tc.str("chat_template").filter(|t| !t.is_empty()) {
        md.insert("tokenizer.chat_template", Value::String(template.into()));
    }
    md.insert("tokenizer.ggml.tokens", Value::Strings(v.tokens))
        .insert("tokenizer.ggml.token_type", Value::Ints(v.types));
    Ok(())
}
