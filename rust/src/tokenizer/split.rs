//! Cuts text into the words that byte-level BPE merges within.

use super::unicode::RUNS;

pub(super) const OTHER: u8 = 0;
pub(super) const LETTER: u8 = 1;
pub(super) const NUMBER: u8 = 2;
pub(super) const SPACE: u8 = 3;

const ASCII: [u8; 128] = {
    let mut t = [OTHER; 128];
    let mut i = 0u8;
    while i < 128 {
        let class = match i {
            b'A'..=b'Z' | b'a'..=b'z' => LETTER,
            b'0'..=b'9' => NUMBER,
            9..=13 | b' ' => SPACE,
            _ => OTHER,
        };
        #[allow(clippy::indexing_slicing)] // i < 128, checked when compiled
        {
            t[i as usize] = class;
        }
        i += 1;
    }
    t
};

/// The class of a character.
pub(super) fn class(c: char) -> u8 {
    let c = c as u32;
    if let Some(class) = ASCII.get(c as usize) {
        return *class;
    }
    // The blocks of Chinese characters and Hangul syllables.
    if (0x4E00..=0x9FFF).contains(&c) || (0xAC00..=0xD7A3).contains(&c) {
        return LETTER;
    }
    let after = RUNS.partition_point(|r| r >> 2 <= c);
    match after.checked_sub(1).and_then(|i| RUNS.get(i)) {
        Some(r) => (r & 3) as u8,
        None => OTHER,
    }
}

/// The class and length of the character at byte `i`, `None` at the end.
#[inline]
fn look(text: &str, i: usize) -> Option<(u8, usize)> {
    let b = *text.as_bytes().get(i)?;
    if let Some(class) = ASCII.get(usize::from(b)) {
        return Some((*class, 1));
    }
    let c = text.get(i..)?.chars().next()?;
    Some((class(c), c.len_utf8()))
}

/// Skips characters of one class.
#[inline]
fn skip(text: &str, mut i: usize, want: u8) -> usize {
    while let Some((class, len)) = look(text, i) {
        if class != want {
            break;
        }
        i += len;
    }
    i
}

/// Where the word that starts at byte `pos` of `text` ends, by the
/// expression of the Llama 3 pre-tokenizer,
///
/// ```text
/// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}|
///  ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
/// ```
///
/// with at most `digits` numbers in a word: 3, and 1 for Qwen 2. Always
/// past `pos`, unless that is the end.
pub(super) fn word_end(text: &str, pos: usize, digits: usize) -> usize {
    let bytes = text.as_bytes();
    let at = |i: usize| bytes.get(i).copied();
    let Some((class, len)) = look(text, pos) else {
        return text.len();
    };
    let first = at(pos);
    if first == Some(b'\'') {
        let next = |i| at(pos + i).map(|b| b.to_ascii_lowercase());
        match (next(1), next(2)) {
            (Some(b's' | b't' | b'm' | b'd'), _) => return pos + 2,
            (Some(b'r' | b'v'), Some(b'e')) | (Some(b'l'), Some(b'l')) => return pos + 3,
            _ => (),
        }
    }
    let newline = |b| matches!(b, Some(b'\r' | b'\n'));
    // [^\r\n\p{L}\p{N}]?\p{L}+
    let next = pos + len;
    if class == LETTER {
        return skip(text, next, LETTER);
    }
    if class == NUMBER {
        let mut end = next;
        for _ in 1..digits {
            match look(text, end) {
                Some((NUMBER, len)) => end += len,
                _ => break,
            }
        }
        return end;
    }
    if !newline(first) && matches!(look(text, next), Some((LETTER, _))) {
        return skip(text, next, LETTER);
    }
    //  ?[^\s\p{L}\p{N}]+[\r\n]*
    let start = if first == Some(b' ') { next } else { pos };
    if matches!(look(text, start), Some((OTHER, _))) {
        let mut end = skip(text, start, OTHER);
        while newline(at(end)) {
            end += 1;
        }
        return end;
    }
    // White space: up to its last line end, or all but the last character
    // when a word follows, or all of it.
    let (mut end, mut last, mut line) = (pos, pos, None);
    while let Some((SPACE, len)) = look(text, end) {
        if newline(at(end)) {
            line = Some(end + len);
        }
        last = end;
        end += len;
    }
    match line {
        Some(line) => line,
        None if last > pos && end < text.len() => last,
        None => end.max(next),
    }
}
