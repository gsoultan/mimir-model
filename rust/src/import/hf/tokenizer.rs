use crate::error::{bail, Result};
use crate::json::Json;
use std::borrow::Cow;
use std::collections::BTreeMap;

// Token types of `tokenizer.ggml.token_type`.
pub(super) const NORMAL: i64 = 1;
pub(super) const UNKNOWN: i64 = 2;
pub(super) const CONTROL: i64 = 3;
pub(super) const USER_DEFINED: i64 = 4;
pub(super) const UNUSED: i64 = 5;
pub(super) const BYTE: i64 = 6;

const MAX_TOKENS: i64 = 1 << 24;

pub(super) struct Added<'j> {
    pub id: usize,
    pub content: &'j str,
    pub special: bool,
}

/// A `tokenizer.json`.
pub(super) struct Reader<'j, 'a> {
    pub json: &'j Json<'a>,
    pub kind: &'j str,
    pub added: Vec<Added<'j>>,
}

/// A vocabulary by id, with the type of each token.
pub(super) struct Vocab {
    pub tokens: Vec<String>,
    pub types: Vec<i64>,
}

impl Vocab {
    /// An empty vocabulary, where a type of 0 marks an id without a token.
    fn new(size: usize) -> Vocab {
        Vocab {
            tokens: vec![String::new(); size],
            types: vec![0; size],
        }
    }

    /// The id of a token.
    pub fn id(&self, token: &str) -> Option<i64> {
        self.tokens
            .iter()
            .position(|t| t == token)
            .map(|i| i as i64)
    }

    pub fn set(&mut self, id: usize, token: &str, kind: i64) {
        if let Some(t) = self.tokens.get_mut(id) {
            token.clone_into(t);
        }
        self.set_type(id, kind);
    }

    pub fn set_type(&mut self, id: usize, kind: i64) {
        if let Some(t) = self.types.get_mut(id) {
            *t = kind;
        }
    }

    /// Names the ids that have no token, which the checkpoint's embeddings
    /// still have a row for.
    pub fn fill(&mut self, kind: i64, name: impl Fn(usize) -> String) {
        for (i, (token, t)) in self.tokens.iter_mut().zip(&mut self.types).enumerate() {
            if *t == 0 {
                *token = name(i);
                *t = kind;
            }
        }
    }
}

impl<'j, 'a> Reader<'j, 'a> {
    pub fn new(json: &'j Json<'a>) -> Result<Self> {
        let kind = json.get("model").and_then(|m| m.get("type"));
        let added = json.get("added_tokens").and_then(Json::as_array);
        let added = added.unwrap_or(&[]).iter().map(|a| {
            let content = a.get("content").and_then(Json::as_str).unwrap_or("");
            match a.get("id").and_then(Json::as_i64) {
                Some(id @ 0..MAX_TOKENS) => Ok(Added {
                    id: id as usize,
                    content,
                    special: a.get("special").and_then(Json::as_bool) == Some(true),
                }),
                id => bail!(
                    BadSource,
                    "tokenizer.json: added token {content:?} has id {id:?}"
                ),
            }
        });
        Ok(Reader {
            json,
            kind: kind.and_then(Json::as_str).unwrap_or(""),
            added: added.collect::<Result<_>>()?,
        })
    }

    pub fn model(&self, key: &str) -> Option<&'j Json<'a>> {
        self.json.get("model")?.get(key)
    }

    /// The map of tokens to ids.
    pub fn ids(&self) -> Result<Vec<(&'j str, usize)>> {
        let empty = BTreeMap::new();
        let map: &BTreeMap<Cow<'_, str>, Json<'_>> = match self.model("vocab") {
            Some(Json::Object(map)) => map,
            None => return Ok(Vec::from_iter(empty)),
            _ => bail!(BadSource, "tokenizer.json: the vocabulary is no object"),
        };
        let mut all = Vec::with_capacity(map.len());
        for (token, id) in map {
            match id.as_i64() {
                Some(id @ 0..MAX_TOKENS) => all.push((&**token, id as usize)),
                _ => bail!(BadSource, "tokenizer.json: token {token:?} has a bad id"),
            }
        }
        Ok(all)
    }

    /// A vocabulary with room for `ids` and the added tokens: of `size`
    /// tokens, or as few as hold them.
    pub fn vocab(&self, ids: &[(&str, usize)], size: Option<i64>) -> Result<Vocab> {
        let used = ids.iter().map(|(_, id)| *id);
        let used = used.chain(self.added.iter().map(|a| a.id));
        let used = used.max().map_or(0, |id| id + 1);
        let size = size.map_or(used, |s| s as usize);
        if used > size {
            bail!(
                BadSource,
                "tokenizer.json: {used} token ids for a vocabulary of {size}"
            );
        }
        Ok(Vocab::new(size))
    }

    /// The merges, each two pieces.
    pub fn merges(&self) -> Result<Vec<(&'j str, &'j str)>> {
        let all = self.model("merges").and_then(Json::as_array).unwrap_or(&[]);
        let mut merges = Vec::with_capacity(all.len());
        for (i, m) in all.iter().enumerate() {
            let pair = match m {
                Json::String(s) => s.split_once(' '),
                Json::Array(a) => match &**a {
                    [Json::String(a), Json::String(b)] => Some((&**a, &**b)),
                    _ => None,
                },
                _ => None,
            };
            match pair {
                Some(pair) => merges.push(pair),
                None => bail!(BadSource, "tokenizer.json: merge {i} is not two pieces"),
            }
        }
        Ok(merges)
    }

    /// The vocabulary of a byte-level BPE model, whose added tokens are all
    /// control tokens, and its merges as "left right".
    pub fn bpe(&self, size: i64) -> Result<(Vocab, Vec<String>)> {
        if self.kind != "BPE" {
            bail!(
                BadSource,
                "tokenizer.json: a {:?} model, where BPE is needed",
                self.kind
            );
        }
        let ids = self.ids()?;
        if ids.is_empty() {
            bail!(BadSource, "tokenizer.json: an empty vocabulary");
        }
        let mut v = self.vocab(&ids, Some(size))?;
        for (token, id) in ids {
            v.set(id, token, NORMAL);
        }
        for a in &self.added {
            v.set(a.id, a.content, CONTROL);
        }
        v.fill(CONTROL, |i| format!("<|unused_{i}|>"));
        let merges = self.merges()?;
        Ok((v, merges.iter().map(|(a, b)| format!("{a} {b}")).collect()))
    }

    /// The normalizer, pre-tokenizer or post-processor of a type, alone or
    /// in a sequence.
    pub fn component(&self, part: &str, kind: &str) -> Option<&'j Json<'a>> {
        fn find<'j, 'a>(v: &'j Json<'a>, kind: &str) -> Option<&'j Json<'a>> {
            if v.get("type").and_then(Json::as_str) == Some(kind) {
                return Some(v);
            }
            let lists = ["normalizers", "pretokenizers", "processors"];
            lists
                .iter()
                .filter_map(|k| v.get(k)?.as_array())
                .flatten()
                .find_map(|v| find(v, kind))
        }
        find(self.json.get(part)?, kind)
    }

    /// Whether a SentencePiece tokenizer puts ▁ before the text: by a
    /// normalizer, or a pre-tokenizer that does so unless told not to.
    pub fn adds_space_prefix(&self) -> bool {
        if let Some(p) = self.component("normalizer", "Prepend") {
            return p.get("prepend").and_then(Json::as_str) == Some("▁");
        }
        let Some(m) = self.component("pre_tokenizer", "Metaspace") else {
            return false;
        };
        match m.get("prepend_scheme").and_then(Json::as_str) {
            Some(s) => s != "never",
            None => m.get("add_prefix_space").and_then(Json::as_bool) != Some(false),
        }
    }

    /// Whether the post-processor puts the special token `token` first.
    pub fn starts_with(&self, token: &str) -> bool {
        let first = || {
            let t = self.component("post_processor", "TemplateProcessing")?;
            let first = t.get("single")?.as_array()?.first()?;
            first.get("SpecialToken")?.get("id")?.as_str()
        };
        first() == Some(token)
    }
}
