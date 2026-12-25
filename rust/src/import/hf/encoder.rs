//! Text encoders for embeddings and re-ranking.

use super::config::Config;
use super::tokenizer::{Reader, CONTROL, NORMAL, UNKNOWN, UNUSED, USER_DEFINED};
use super::{classes, optional, HfFiles};
use crate::error::{bail, Result};
use crate::json::Json;
use crate::metadata::{Metadata, Value};

// GGUF's pooling types.
const MEAN: i64 = 1;
const CLS: i64 = 2;
const LAST: i64 = 3;
const RANK: i64 = 4;

/// Describes a BERT, XLM-RoBERTa or Nomic BERT checkpoint. Next to GGUF's
/// keys it writes `position_offset`, the position of the first token,
/// `query_prompt` and `document_prompt`.
pub(super) fn encoder(
    md: &mut Metadata,
    arch: &str,
    c: &Config<'_, '_>,
    tokenizer: &Json<'_>,
    files: &HfFiles<'_>,
) -> Result<()> {
    let nomic = arch == "nomic-bert";
    // The names of the fields, and the context length when it is missing.
    let (names, context) = match nomic {
        true => (
            ["n_positions", "n_embd", "n_inner", "n_layer", "n_head"],
            2048,
        ),
        false => (
            [
                "max_position_embeddings",
                "hidden_size",
                "intermediate_size",
                "num_hidden_layers",
                "num_attention_heads",
            ],
            512,
        ),
    };
    let [positions, embed, ffn, layers, heads] = names;
    let mut offset = 0;
    let mut eps = "layer_norm_eps";
    if nomic {
        eps = "layer_norm_epsilon";
        c.one_of("activation_function", &["swiglu"])?;
        let mut base = c.float("rotary_emb_base", 0.0)?;
        if let Some(r) = c.sub("rope_parameters").filter(|_| base == 0.0) {
            base = r.float("rope_theta", 0.0)?;
        }
        if base == 0.0 {
            base = 1000.0;
        }
        md.insert("nomic-bert.rope.freq_base", Value::Float(base));
    } else {
        c.one_of("hidden_act", &["gelu"])?;
        c.one_of("position_embedding_type", &["absolute"])?;
        if c.str("model_type") == Some("xlm-roberta") {
            let pad = c.get("pad_token_id").and_then(Json::as_i64);
            offset = pad.filter(|p| (0..1 << 24).contains(p)).unwrap_or(1) + 1;
        }
    }
    for (key, v) in [
        ("context_length", c.int(positions, context)?),
        ("embedding_length", c.need(embed)?),
        ("feed_forward_length", c.need(ffn)?),
        ("block_count", c.need(layers)?),
        ("attention.head_count", c.need(heads)?),
        ("token_type_count", c.int("type_vocab_size", 2)?),
        ("position_offset", offset),
        ("pooling_type", pooling(c, files)?),
    ] {
        md.insert(format!("{arch}.{key}"), Value::Int(v));
    }
    md.insert(
        format!("{arch}.attention.layer_norm_epsilon"),
        Value::Float(c.float(eps, 1e-12)?),
    );
    let file = files.sentence_transformers;
    if let Some(j) = optional("config_sentence_transformers.json", file)? {
        let prompt = |key| {
            j.get("prompts")?
                .get(key)?
                .as_str()
                .filter(|p| !p.is_empty())
        };
        let document = prompt("document").or_else(|| prompt("passage"));
        for (key, p) in [
            ("query_prompt", prompt("query")),
            ("document_prompt", document),
        ] {
            if let Some(p) = p {
                md.insert(format!("{arch}.{key}"), Value::String(p.into()));
            }
        }
    }
    vocabulary(md, &Reader::new(tokenizer)?)
}

fn pooling(c: &Config<'_, '_>, files: &HfFiles<'_>) -> Result<i64> {
    let file = optional("1_Pooling/config.json", files.pooling)?;
    if classes(c.json).any(|a| a.ends_with("ForSequenceClassification")) {
        return Ok(RANK);
    }
    let Some(j) = file else {
        return Ok(CLS);
    };
    let modes = [
        ("pooling_mode_mean_tokens", MEAN),
        ("pooling_mode_cls_token", CLS),
        ("pooling_mode_lasttoken", LAST),
    ];
    let on = |(mode, _): &&(&str, i64)| j.get(mode).and_then(Json::as_bool) == Some(true);
    match modes.iter().find(on) {
        Some((_, pooling)) => Ok(*pooling),
        None => bail!(
            BadSource,
            "1_Pooling/config.json: no pooling mode of the mean, cls or last token is on"
        ),
    }
}

/// Describes a WordPiece tokenizer (`bert`) or a Unigram one (`t5`).
fn vocabulary(md: &mut Metadata, t: &Reader<'_, '_>) -> Result<()> {
    let mut ids = Vec::new();
    match t.kind {
        "WordPiece" => {
            ids = t.ids()?;
            let lower = match t.component("normalizer", "BertNormalizer") {
                Some(n) => n.get("lowercase").and_then(Json::as_bool) == Some(true),
                None => t.component("normalizer", "Lowercase").is_some(),
            };
            md.insert("tokenizer.ggml.model", Value::String("bert".into()))
                .insert("tokenizer.ggml.lowercase", Value::Bool(lower));
        }
        "Unigram" => {
            let all = t.model("vocab").and_then(Json::as_array).unwrap_or(&[]);
            let mut scores = Vec::with_capacity(all.len());
            for (i, p) in all.iter().enumerate() {
                let (token, score) = match p.as_array() {
                    Some([token, score]) => (token.as_str(), score.as_f64()),
                    _ => (None, None),
                };
                let (Some(token), Some(score)) = (token, score) else {
                    bail!(
                        BadSource,
                        "tokenizer.json: token {i} is not a piece and its score"
                    );
                };
                ids.push((token, i));
                scores.push(score);
            }
            md.insert("tokenizer.ggml.model", Value::String("t5".into()))
                .insert("tokenizer.ggml.scores", Value::Floats(scores))
                .insert(
                    "tokenizer.ggml.add_space_prefix",
                    Value::Bool(t.adds_space_prefix()),
                );
        }
        kind => bail!(
            BadSource,
            "tokenizer.json: a {kind:?} model, where an encoder has WordPiece or Unigram"
        ),
    }
    let mut v = t.vocab(&ids, None)?;
    for (token, id) in ids {
        v.set(id, token, if token.is_empty() { 0 } else { NORMAL });
    }
    for a in &t.added {
        v.set(
            a.id,
            a.content,
            if a.content.is_empty() { 0 } else { NORMAL },
        );
    }
    v.fill(UNUSED, |i| format!("[unused{i}]"));
    for a in &t.added {
        v.set_type(a.id, if a.special { CONTROL } else { USER_DEFINED });
    }
    let named = t.model("unk_token").and_then(Json::as_str);
    let unknown = t
        .model("unk_id")
        .and_then(Json::as_i64)
        .filter(|id| (0..v.tokens.len() as i64).contains(id))
        .or_else(|| v.id(named?))
        .or_else(|| v.id("[UNK]"))
        .or_else(|| v.id("<unk>"));
    let find = |a, b| v.id(a).or_else(|| v.id(b));
    let special = [
        ("padding", find("[PAD]", "<pad>")),
        ("unknown", unknown),
        ("cls", find("[CLS]", "<s>")),
        ("seperator", find("[SEP]", "</s>")), // GGUF's spelling
        ("mask", find("[MASK]", "<mask>")),
    ];
    for (name, id) in special {
        match id {
            Some(id) => {
                md.insert(format!("tokenizer.ggml.{name}_token_id"), Value::Int(id));
            }
            None if name == "mask" => (),
            None => bail!(BadSource, "tokenizer.json: no {name} token"),
        }
    }
    if let Some(id) = unknown {
        v.set_type(id as usize, UNKNOWN);
    }
    md.insert("tokenizer.ggml.tokens", Value::Strings(v.tokens))
        .insert("tokenizer.ggml.token_type", Value::Ints(v.types));
    Ok(())
}
