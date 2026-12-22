//! A small JSON reader for the side files of model formats. It takes the
//! grammar of RFC 8259 and nothing more, bounds the depth, and keeps
//! numbers as they are written.

use crate::error::{bail, Result};
use std::borrow::Cow;
use std::collections::BTreeMap;

const MAX_DEPTH: usize = 200;

/// A JSON value, borrowing what it can from the text.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Json<'a> {
    Null,
    Bool(bool),
    Number(&'a str),
    String(Cow<'a, str>),
    Array(Vec<Json<'a>>),
    /// Of a repeated key, the last value.
    Object(BTreeMap<Cow<'a, str>, Json<'a>>),
}

impl<'a> Json<'a> {
    pub(crate) fn parse(text: &'a [u8]) -> Result<Json<'a>> {
        let Ok(text) = std::str::from_utf8(text) else {
            bail!(BadSource, "JSON that is not UTF-8");
        };
        let mut p = Parser { text, at: 0 };
        let v = p.value(0)?;
        match p.peek() {
            None => Ok(v),
            Some(_) => p.fail("text after the value"),
        }
    }

    /// The value of a key of an object, unless it is null.
    pub(crate) fn get(&self, key: &str) -> Option<&Json<'a>> {
        match self {
            Json::Object(o) => o.get(key).filter(|v| **v != Json::Null),
            _ => None,
        }
    }

    pub(crate) fn as_str(&self) -> Option<&str> {
        match self {
            Json::String(s) => Some(s),
            _ => None,
        }
    }

    pub(crate) fn as_u64(&self) -> Option<u64> {
        match self {
            Json::Number(n) => n.parse().ok(),
            _ => None,
        }
    }

    pub(crate) fn as_i64(&self) -> Option<i64> {
        match self {
            Json::Number(n) => n.parse().ok(),
            _ => None,
        }
    }

    /// A number that is finite.
    pub(crate) fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Number(n) => n.parse().ok().filter(|v: &f64| v.is_finite()),
            _ => None,
        }
    }

    pub(crate) fn as_bool(&self) -> Option<bool> {
        match self {
            Json::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub(crate) fn as_array(&self) -> Option<&[Json<'a>]> {
        match self {
            Json::Array(a) => Some(a),
            _ => None,
        }
    }
}

struct Parser<'a> {
    text: &'a str,
    at: usize,
}

impl<'a> Parser<'a> {
    fn fail<T>(&self, what: &str) -> Result<T> {
        bail!(BadSource, "JSON: {what} at byte {}", self.at)
    }

    /// The next byte that is not white space.
    fn peek(&mut self) -> Option<u8> {
        loop {
            match self.text.as_bytes().get(self.at)? {
                b' ' | b'\t' | b'\n' | b'\r' => self.at += 1,
                b => return Some(*b),
            }
        }
    }

    fn eat(&mut self, word: &str) -> bool {
        let found = self
            .text
            .as_bytes()
            .get(self.at..)
            .is_some_and(|t| t.starts_with(word.as_bytes()));
        if found {
            self.at += word.len();
        }
        found
    }

    fn value(&mut self, depth: usize) -> Result<Json<'a>> {
        if depth > MAX_DEPTH {
            return self.fail("too many levels");
        }
        match self.peek() {
            Some(b'{') => {
                self.at += 1;
                let mut all = BTreeMap::new();
                if self.peek() == Some(b'}') {
                    self.at += 1;
                    return Ok(Json::Object(all));
                }
                loop {
                    if self.peek() != Some(b'"') {
                        return self.fail("a key is missing");
                    }
                    let key = self.string()?;
                    self.peek();
                    if !self.eat(":") {
                        return self.fail("a colon is missing");
                    }
                    let v = self.value(depth + 1)?;
                    all.insert(key, v);
                    self.peek();
                    if self.eat("}") {
                        return Ok(Json::Object(all));
                    }
                    if !self.eat(",") {
                        return self.fail("a comma is missing");
                    }
                }
            }
            Some(b'[') => {
                self.at += 1;
                let mut all = Vec::new();
                if self.peek() == Some(b']') {
                    self.at += 1;
                    return Ok(Json::Array(all));
                }
                loop {
                    all.push(self.value(depth + 1)?);
                    self.peek();
                    if self.eat("]") {
                        return Ok(Json::Array(all));
                    }
                    if !self.eat(",") {
                        return self.fail("a comma is missing");
                    }
                }
            }
            Some(b'"') => Ok(Json::String(self.string()?)),
            Some(b'-' | b'0'..=b'9') => self.number(),
            _ if self.eat("null") => Ok(Json::Null),
            _ if self.eat("true") => Ok(Json::Bool(true)),
            _ if self.eat("false") => Ok(Json::Bool(false)),
            _ => self.fail("a value is missing"),
        }
    }

    fn digits(&mut self) -> usize {
        let rest = self.text.as_bytes().get(self.at..).unwrap_or(&[]);
        let n = rest.iter().take_while(|b| b.is_ascii_digit()).count();
        self.at += n;
        n
    }

    fn number(&mut self) -> Result<Json<'a>> {
        let start = self.at;
        self.eat("-");
        let zero = self.eat("0");
        let n = self.digits();
        // 0 stands alone; other numbers do not start with it.
        if zero != (n == 0) {
            return self.fail("a bad number");
        }
        if self.eat(".") && self.digits() == 0 {
            return self.fail("a bad number");
        }
        if self.eat("e") || self.eat("E") {
            let _ = self.eat("+") || self.eat("-");
            if self.digits() == 0 {
                return self.fail("a bad number");
            }
        }
        Ok(Json::Number(self.text.get(start..self.at).unwrap_or("")))
    }

    /// The string that starts at the quote here.
    fn string(&mut self) -> Result<Cow<'a, str>> {
        self.at += 1;
        let mut whole: Option<String> = None;
        loop {
            let rest = self.text.get(self.at..).unwrap_or("");
            let plain = rest
                .bytes()
                .position(|b| b == b'"' || b == b'\\' || b < 0x20);
            let Some((part, after)) = plain.and_then(|n| rest.split_at_checked(n)) else {
                return self.fail("a string without an end");
            };
            self.at += part.len() + 1;
            match after.as_bytes().first() {
                Some(b'"') => {
                    return Ok(match whole {
                        None => Cow::Borrowed(part),
                        Some(s) => Cow::Owned(s + part),
                    });
                }
                Some(b'\\') => {
                    let c = self.escape()?;
                    let s = whole.get_or_insert_with(String::new);
                    s.push_str(part);
                    s.push(c);
                }
                _ => return self.fail("a control character in a string"),
            }
        }
    }

    fn hex(&mut self) -> Result<u32> {
        let four = self.text.get(self.at..self.at + 4).unwrap_or("");
        if four.len() != 4 || !four.bytes().all(|b| b.is_ascii_hexdigit()) {
            return self.fail("a bad escape");
        }
        self.at += 4;
        Ok(u32::from_str_radix(four, 16).unwrap_or(0))
    }

    /// What follows a backslash. Half a surrogate pair is U+FFFD.
    fn escape(&mut self) -> Result<char> {
        let c = self.text.as_bytes().get(self.at).copied();
        self.at += 1;
        Ok(match c {
            Some(c @ (b'"' | b'\\' | b'/')) => c.into(),
            Some(b'b') => '\x08',
            Some(b'f') => '\x0C',
            Some(b'n') => '\n',
            Some(b'r') => '\r',
            Some(b't') => '\t',
            Some(b'u') => {
                let mut c = self.hex()?;
                if (0xD800..0xDC00).contains(&c) {
                    let back = self.at;
                    if self.eat("\\u") {
                        match self.hex()? {
                            low @ 0xDC00..=0xDFFF => {
                                c = 0x10000 + ((c - 0xD800) << 10) + (low - 0xDC00);
                            }
                            _ => self.at = back, // an escape of its own
                        }
                    }
                }
                char::from_u32(c).unwrap_or('\u{FFFD}')
            }
            _ => {
                self.at -= 1;
                return self.fail("a bad escape");
            }
        })
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn reads_what_the_grammar_allows() {
        let j = Json::parse(
            br#" {"a":[1,-0.5e+3,"x\n\u00e9\ud83d\ude00\ud800z",true,null,{}],"b":2,"b":3} "#,
        );
        let j = j.unwrap();
        let a = j.get("a").unwrap().as_array().unwrap();
        assert_eq!(a.first().unwrap().as_u64(), Some(1));
        assert_eq!(a.get(1), Some(&Json::Number("-0.5e+3")));
        assert_eq!(a.get(2).unwrap().as_str(), Some("x\né😀\u{FFFD}z"));
        assert_eq!(a.get(5), Some(&Json::Object(BTreeMap::new())));
        assert_eq!(j.get("b").unwrap().as_u64(), Some(3));
        for bad in [
            "",
            "{",
            "[1,]",
            "{\"a\"}",
            "{\"a\":1,}",
            "01",
            "-",
            "1.",
            "1e",
            "+1",
            ".5",
            "tru",
            "\"",
            "\"\\x\"",
            "\"\\u12\"",
            "\"\n\"",
            "1 2",
            "{a:1}",
            "'a'",
            "\"\\u+123\"",
            "nullx",
        ] {
            assert!(Json::parse(bad.as_bytes()).is_err(), "{bad}");
        }
        assert!(Json::parse(&[b'"', 0xFF, b'"']).is_err());
        assert!(Json::parse("[".repeat(1 << 20).as_bytes()).is_err());
        assert!(Json::parse(format!("{}{}", "[".repeat(200), "]".repeat(200)).as_bytes()).is_ok());
    }
}
