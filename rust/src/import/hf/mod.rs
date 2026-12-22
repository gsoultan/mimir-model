mod config;
mod encoder;
mod language;
mod media;
mod tokenizer;

use super::{Format, Source};
use crate::error::{bail, Result};
use crate::json::Json;
use crate::metadata::Value;
use config::Config;

/// The side files of a Hugging Face Transformers checkpoint. Its
/// safetensors weights need `config.json` and `tokenizer.json` to be a
/// model; the others are read when the model has them.
#[derive(Clone, Copy, Debug, Default)]
pub struct HfFiles<'a> {
    /// `config.json`: the architecture and its hyperparameters.
    pub config: Option<&'a [u8]>,
    /// `tokenizer.json`.
    pub tokenizer: Option<&'a [u8]>,
    /// `tokenizer_config.json`: the special tokens, whether a text starts
    /// with one, and the chat template.
    pub tokenizer_config: Option<&'a [u8]>,
    /// `generation_config.json`.
    pub generation_config: Option<&'a [u8]>,
    /// `preprocessor_config.json`: how sound or images are prepared.
    pub preprocessor: Option<&'a [u8]>,
    /// `config_sentence_transformers.json`: the prompts of an embedding
    /// model.
    pub sentence_transformers: Option<&'a [u8]>,
    /// `1_Pooling/config.json`: how an embedding model pools.
    pub pooling: Option<&'a [u8]>,
}

fn by_class(class: &str) -> Option<&'static str> {
    Some(match class {
        "WhisperForConditionalGeneration" => "whisper",
        "CLIPModel" => "clip",
        "LlamaForCausalLM" | "MistralForCausalLM" => "llama",
        "Qwen2ForCausalLM" => "qwen2",
        "Qwen3ForCausalLM" => "qwen3",
        "Gemma2ForCausalLM" => "gemma2",
        "Gemma3ForCausalLM" | "Gemma3ForConditionalGeneration" => "gemma3",
        "Phi3ForCausalLM" => "phi3",
        "BertModel"
        | "BertForSequenceClassification"
        | "XLMRobertaModel"
        | "XLMRobertaForSequenceClassification" => "bert",
        "NomicBertModel" => "nomic-bert",
        _ => return None,
    })
}

fn by_type(model_type: &str) -> Option<&'static str> {
    Some(match model_type {
        "whisper" => "whisper",
        "clip" => "clip",
        "llama" | "mistral" => "llama",
        "qwen2" => "qwen2",
        "qwen3" => "qwen3",
        "gemma2" => "gemma2",
        "gemma3" | "gemma3_text" => "gemma3",
        "phi3" => "phi3",
        "bert" | "xlm-roberta" => "bert",
        "nomic_bert" => "nomic-bert",
        _ => return None,
    })
}

/// The classes a config names.
fn classes<'j>(config: &'j Json<'_>) -> impl Iterator<Item = &'j str> {
    let all = config.get("architectures").and_then(Json::as_array);
    all.unwrap_or(&[]).iter().filter_map(Json::as_str)
}

/// Adds to a safetensors checkpoint of Hugging Face Transformers the
/// metadata that a runtime needs, read from its side files: the
/// architecture, which it returns, the hyperparameters under the
/// architecture's prefix and the tokenizer, all as GGUF names them.
///
/// It knows
///
/// - the language models [`build_llama`](super::build_llama) builds graphs
///   for: Llama, Mistral, Qwen 2 and 3, Gemma 2 and 3 and Phi 3. Their
///   tensors get the names and layout of GGUF, as llama.cpp's converter
///   writes them;
/// - Whisper (`whisper`) and CLIP (`clip`);
/// - the text encoders BERT and XLM-RoBERTa (`bert`) and Nomic BERT
///   (`nomic-bert`), for embeddings and re-ranking.
///
/// The tensors of all but the language models keep their names. After an
/// error the source may be left with some of the metadata.
pub fn from_hugging_face(s: &mut Source<'_>, files: &HfFiles<'_>) -> Result<&'static str> {
    if s.format != Format::Safetensors {
        bail!(
            BadSource,
            "a {} file, where safetensors is needed",
            s.format.name()
        );
    }
    let config = parse("config.json", files.config)?;
    let model_type = config.get("model_type").and_then(Json::as_str);
    let arch = classes(&config)
        .find_map(by_class)
        .or_else(|| by_type(model_type?));
    let Some(arch) = arch else {
        bail!(
            BadSource,
            "config.json: model {:?} of type {model_type:?} is not known: want Whisper, CLIP, a \
             Llama, Mistral, Qwen 2 or 3, Gemma 2 or 3 or Phi 3 language model, or a BERT, \
             XLM-RoBERTa or Nomic BERT encoder",
            classes(&config).collect::<Vec<_>>()
        );
    };
    let c = Config::new(&config);
    let tokenizer = parse("tokenizer.json", files.tokenizer)?;
    s.metadata
        .insert("general.architecture", Value::String(arch.into()));
    let name = c.str("_name_or_path").filter(|n| !n.is_empty());
    if let Some(name) = name {
        s.metadata
            .insert("general.name", Value::String(name.into()));
    }
    let done = match arch {
        "whisper" => media::whisper(&mut s.metadata, &c, &tokenizer, files),
        "clip" => media::clip(&mut s.metadata, &c, &tokenizer, files),
        "bert" | "nomic-bert" => encoder::encoder(&mut s.metadata, arch, &c, &tokenizer, files),
        _ => language::language(s, arch, &c, &tokenizer, files),
    };
    match done {
        Ok(()) => Ok(arch),
        Err(e) => Err(e.context(format_args!("{arch}"))),
    }
}

fn parse<'a>(name: &str, file: Option<&'a [u8]>) -> Result<Json<'a>> {
    match optional(name, file)? {
        Some(j) => Ok(j),
        None => bail!(BadSource, "there is no {name}"),
    }
}

/// A side file, which must be a JSON object, if there is one.
fn optional<'a>(name: &str, file: Option<&'a [u8]>) -> Result<Option<Json<'a>>> {
    let Some(file) = file else {
        return Ok(None);
    };
    match Json::parse(file).map_err(|e| e.context(format_args!("{name}")))? {
        j @ Json::Object(_) => Ok(Some(j)),
        _ => bail!(BadSource, "{name} is not an object"),
    }
}
