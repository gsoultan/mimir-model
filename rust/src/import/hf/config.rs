use crate::error::{bail, Result};
use crate::json::Json;

/// Reads the fields of a config.
pub(super) struct Config<'j, 'a> {
    pub json: &'j Json<'a>,
    path: &'j str,
}

/// The empty config, for a side file that is missing.
pub(super) const EMPTY: &Json<'static> = &Json::Null;

impl<'j, 'a> Config<'j, 'a> {
    pub fn new(json: &'j Json<'a>) -> Self {
        Config { json, path: "" }
    }

    /// The object in a field.
    pub fn sub(&self, key: &'j str) -> Option<Config<'j, 'a>> {
        match self.json.get(key) {
            Some(json @ Json::Object(_)) => Some(Config { json, path: key }),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&'j Json<'a>> {
        self.json.get(key)
    }

    /// An error about a field.
    pub fn fail<T>(&self, key: &str, why: impl std::fmt::Display) -> Result<T> {
        let dot = if self.path.is_empty() { "" } else { "." };
        bail!(BadSource, "{}{dot}{key} {why}", self.path)
    }

    /// A positive integer, if the field is there.
    pub fn opt(&self, key: &str) -> Result<Option<i64>> {
        let Some(v) = self.get(key) else {
            return Ok(None);
        };
        match v.as_i64() {
            Some(n) if (1..=1 << 24).contains(&n) => Ok(Some(n)),
            _ => self.fail(key, "is no positive integer, or too large"),
        }
    }

    pub fn int(&self, key: &str, default: i64) -> Result<i64> {
        Ok(self.opt(key)?.unwrap_or(default))
    }

    pub fn need(&self, key: &str) -> Result<i64> {
        match self.opt(key)? {
            Some(n) => Ok(n),
            None => self.fail(key, "is missing"),
        }
    }

    pub fn float(&self, key: &str, default: f64) -> Result<f64> {
        match self.get(key) {
            None => Ok(default),
            Some(v) => match v.as_f64() {
                Some(x) => Ok(x),
                None => self.fail(key, "is no number"),
            },
        }
    }

    pub fn str(&self, key: &str) -> Option<&'j str> {
        self.get(key).and_then(Json::as_str)
    }

    pub fn bool(&self, key: &str) -> Option<bool> {
        self.get(key).and_then(Json::as_bool)
    }

    /// Fails unless a field is missing or one of some strings, the first
    /// being the default.
    pub fn one_of(&self, key: &str, all: &[&'j str]) -> Result<&'j str> {
        let v = self.str(key).or(all.first().copied()).unwrap_or("");
        if !all.contains(&v) {
            return self.fail(key, format_args!("is {v:?}, not one of {all:?}"));
        }
        Ok(v)
    }

    pub fn floats(&self, key: &str) -> Result<Option<Vec<f64>>> {
        let Some(all) = self.get(key).and_then(Json::as_array) else {
            return Ok(None);
        };
        match all.iter().map(Json::as_f64).collect() {
            Some(all) => Ok(Some(all)),
            None => self.fail(key, "holds something that is no number"),
        }
    }

    /// A list of token ids, which some configs hold as a string.
    pub fn ids(&self, key: &str) -> Result<Option<Vec<i64>>> {
        let inner;
        let v = match self.get(key) {
            Some(Json::String(s)) => {
                inner = Json::parse(s.as_bytes())?;
                Some(&inner)
            }
            v => v,
        };
        let Some(all) = v.and_then(Json::as_array) else {
            return Ok(None);
        };
        let id = |v: &Json<'_>| v.as_i64().filter(|id| *id >= 0);
        match all.iter().map(id).collect() {
            Some(all) => Ok(Some(all)),
            None => self.fail(key, "holds something that is no token id"),
        }
    }
}
