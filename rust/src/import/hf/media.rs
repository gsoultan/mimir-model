//! Whisper, for speech, and CLIP, for images and text.

use super::config::{Config, EMPTY};
use super::tokenizer::{Reader, Vocab};
use super::{optional, HfFiles};
use crate::error::{bail, Result};
use crate::json::Json;
use crate::metadata::{Metadata, Value};

/// The id of a token the model cannot do without.
fn token(v: &Vocab, name: &str) -> Result<Value> {
    match v.id(name) {
        Some(id) => Ok(Value::Int(id)),
        None => bail!(BadSource, "tokenizer.json has no token {name}"),
    }
}

/// Describes a Whisper checkpoint. Its tokenizer is byte-level BPE, with the
/// added tokens (the languages, the tasks and the timestamps) as control
/// tokens.
pub(super) fn whisper(
    md: &mut Metadata,
    c: &Config<'_, '_>,
    tokenizer: &Json<'_>,
    files: &HfFiles<'_>,
) -> Result<()> {
    let gen = optional("generation_config.json", files.generation_config)?;
    let gen = Config::new(gen.as_ref().unwrap_or(EMPTY));
    let pre = optional("preprocessor_config.json", files.preprocessor)?;
    let pre = Config::new(pre.as_ref().unwrap_or(EMPTY));
    c.one_of("activation_function", &["gelu"])?;
    let vocab = c.need("vocab_size")?;
    for (key, v) in [
        ("vocab_size", vocab),
        ("embedding_length", c.need("d_model")?),
        ("mel_bins", c.int("num_mel_bins", 80)?),
        ("encoder.block_count", c.need("encoder_layers")?),
        ("encoder.head_count", c.need("encoder_attention_heads")?),
        ("encoder.feed_forward_length", c.need("encoder_ffn_dim")?),
        (
            "encoder.context_length",
            c.int("max_source_positions", 1500)?,
        ),
        ("decoder.block_count", c.need("decoder_layers")?),
        ("decoder.head_count", c.need("decoder_attention_heads")?),
        ("decoder.feed_forward_length", c.need("decoder_ffn_dim")?),
        (
            "decoder.context_length",
            c.int("max_target_positions", 448)?,
        ),
        ("sample_rate", pre.int("sampling_rate", 16000)?),
        ("fft_length", pre.int("n_fft", 400)?),
        ("hop_length", pre.int("hop_length", 160)?),
        ("chunk_length", pre.int("chunk_length", 30)?),
    ] {
        md.insert(format!("whisper.{key}"), Value::Int(v));
    }
    // Older checkpoints have these in the config itself.
    for key in ["suppress_tokens", "begin_suppress_tokens"] {
        let ids = match gen.ids(key)? {
            Some(ids) => ids,
            None => c.ids(key)?.unwrap_or_default(),
        };
        if let Some(id) = ids.iter().find(|id| **id >= vocab) {
            bail!(BadSource, "{key} has {id}, of a vocabulary of {vocab}");
        }
        md.insert(format!("whisper.{key}"), Value::Ints(ids));
    }
    // OpenAI tells a multilingual model by its vocabulary, as the English
    // ones have one token fewer.
    let multilingual = gen.bool("is_multilingual").unwrap_or(vocab >= 51865);
    let (v, merges) = Reader::new(tokenizer)?.bpe(vocab)?;
    md.insert("whisper.multilingual", Value::Bool(multilingual))
        .insert("tokenizer.ggml.model", Value::String("gpt2".into()))
        .insert("tokenizer.ggml.pre", Value::String("gpt2".into()))
        .insert(
            "tokenizer.ggml.bos_token_id",
            token(&v, "<|startoftranscript|>")?,
        )
        .insert("tokenizer.ggml.eos_token_id", token(&v, "<|endoftext|>")?)
        .insert("tokenizer.ggml.add_bos_token", Value::Bool(false));
    vocabulary(md, v, merges);
    Ok(())
}

fn vocabulary(md: &mut Metadata, v: Vocab, merges: Vec<String>) {
    md.insert("tokenizer.ggml.tokens", Value::Strings(v.tokens))
        .insert("tokenizer.ggml.token_type", Value::Ints(v.types))
        .insert("tokenizer.ggml.merges", Value::Strings(merges));
}

/// Describes a CLIP checkpoint. Its tokenizer has lower-case words whose
/// last piece ends in `</w>`.
pub(super) fn clip(
    md: &mut Metadata,
    c: &Config<'_, '_>,
    tokenizer: &Json<'_>,
    files: &HfFiles<'_>,
) -> Result<()> {
    let pre = optional("preprocessor_config.json", files.preprocessor)?;
    let pre = Config::new(pre.as_ref().unwrap_or(EMPTY));
    let (Some(text), Some(vision)) = (c.sub("text_config"), c.sub("vision_config")) else {
        bail!(BadSource, "text_config or vision_config is missing");
    };
    md.insert(
        "clip.projection_dim",
        Value::Int(c.int("projection_dim", 512)?),
    );
    for (name, p) in [("text", &text), ("vision", &vision)] {
        for (key, v) in [
            ("embedding_length", p.need("hidden_size")?),
            ("block_count", p.need("num_hidden_layers")?),
            ("head_count", p.need("num_attention_heads")?),
            ("feed_forward_length", p.need("intermediate_size")?),
        ] {
            md.insert(format!("clip.{name}.{key}"), Value::Int(v));
        }
        let act = p.one_of("hidden_act", &["quick_gelu", "gelu"])?;
        let eps = p.float("layer_norm_eps", 1e-5)?;
        md.insert(format!("clip.{name}.activation"), Value::String(act.into()))
            .insert(format!("clip.{name}.layer_norm_epsilon"), Value::Float(eps));
    }
    if vision.int("num_channels", 3)? != 3 {
        return vision.fail("num_channels", "is not 3");
    }
    let vocab = text.need("vocab_size")?;
    let size = vision.int("image_size", 224)?;
    // The shorter side is resized to `size` and the middle square of
    // `crop_size` cut out. Either is a number or an object.
    let side = |key| -> Result<i64> {
        match pre.sub(key) {
            Some(s) if s.get("shortest_edge").is_some() => s.int("shortest_edge", size),
            Some(s) => s.int("height", size),
            None if matches!(pre.get(key), Some(Json::Number(_))) => pre.int(key, size),
            None => Ok(size),
        }
    };
    let (resize, crop) = (side("size")?, side("crop_size")?);
    if crop != size {
        return pre.fail("crop_size", format_args!("is {crop} for images of {size}"));
    }
    for (key, v) in [
        ("text.vocab_size", vocab),
        (
            "text.context_length",
            text.int("max_position_embeddings", 77)?,
        ),
        ("vision.image_size", size),
        ("vision.patch_size", vision.need("patch_size")?),
        ("image.resize", resize),
        ("image.crop", crop),
    ] {
        md.insert(format!("clip.{key}"), Value::Int(v));
    }
    let mean = pre.floats("image_mean")?;
    let mean = mean.unwrap_or_else(|| vec![0.48145466, 0.4578275, 0.40821073]);
    let std = pre.floats("image_std")?;
    let std = std.unwrap_or_else(|| vec![0.26862954, 0.26130258, 0.27577711]);
    if mean.len() != 3 || std.len() != 3 || !std.iter().all(|x| *x > 0.0) {
        return pre.fail("image_mean", "and image_std are not three numbers each");
    }
    md.insert("clip.image.mean", Value::Floats(mean))
        .insert("clip.image.std", Value::Floats(std));

    let t = Reader::new(tokenizer)?;
    let (v, merges) = t.bpe(vocab)?;
    if t.model("end_of_word_suffix").and_then(Json::as_str) != Some("</w>") {
        bail!(BadSource, "tokenizer.json: words do not end in </w>");
    }
    let end = token(&v, "<|endoftext|>")?;
    md.insert("tokenizer.ggml.model", Value::String("clip".into()))
        .insert("tokenizer.ggml.bos_token_id", token(&v, "<|startoftext|>")?)
        .insert("tokenizer.ggml.eos_token_id", end.clone())
        .insert("tokenizer.ggml.padding_token_id", end);
    vocabulary(md, v, merges);
    Ok(())
}
