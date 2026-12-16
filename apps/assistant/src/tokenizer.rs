//! Byte-level BPE, as Whisper's and Qwen's `tokenizer.json` configure it:
//! text is split into words by Qwen's rules, mapped from bytes to
//! printable characters, and merged. Special tokens in the text stand for
//! themselves.

use std::collections::HashMap;

use serde_json::Value;

pub struct Tokenizer {
    ids: HashMap<String, u32>,
    tokens: Vec<String>,
    ranks: HashMap<(String, String), usize>,
    /// Special tokens, longest first.
    specials: Vec<(String, u32)>,
    /// Printable character standing for each byte.
    byte_chars: [char; 256],
    char_bytes: HashMap<char, u8>,
}

impl Tokenizer {
    pub fn load(path: &std::path::Path) -> Result<Self, String> {
        let bytes = std::fs::read(path).map_err(|e| format!("{path:?}: {e}"))?;
        let json: Value = serde_json::from_slice(&bytes).map_err(|e| format!("{path:?}: {e}"))?;
        if json["model"]["type"] != "BPE" {
            return Err(format!("{path:?}: not BPE"));
        }
        Self::parse(&json).ok_or_else(|| format!("{path:?}: malformed tokens or merges"))
    }

    fn parse(json: &Value) -> Option<Self> {
        // Tokens are in a table by their ids.
        const MOST: u64 = 1 << 24;
        let number = |id: &Value| Some(id.as_u64().filter(|&id| id < MOST)? as u32);
        let model = &json["model"];
        let mut ids = HashMap::new();
        for (token, id) in model["vocab"].as_object()? {
            ids.insert(token.clone(), number(id)?);
        }
        let mut specials = Vec::new();
        for added in json["added_tokens"].as_array()? {
            let content = added["content"].as_str().filter(|s| !s.is_empty())?;
            let id = number(&added["id"])?;
            ids.insert(content.to_string(), id);
            specials.push((content.to_string(), id));
        }
        specials.sort_by_key(|(s, _)| std::cmp::Reverse(s.len()));
        let count = ids.values().max().map_or(0, |&id| id as usize + 1);
        let mut tokens = vec![String::new(); count];
        for (token, &id) in ids.iter() {
            tokens[id as usize] = token.clone();
        }
        let ranks = (model["merges"].as_array()?.iter())
            .enumerate()
            .map(|(rank, merge)| {
                let pair = match *merge {
                    Value::String(ref s) => s.split_once(' ')?,
                    _ => (merge[0].as_str()?, merge[1].as_str()?),
                };
                Some(((pair.0.to_string(), pair.1.to_string()), rank))
            })
            .collect::<Option<_>>()?;

        // GPT-2's map: printable bytes stand for themselves, others are moved
        // past 255 in order.
        let mut byte_chars = ['\0'; 256];
        let mut extra = 0;
        for byte in 0..=255u8 {
            let printable = matches!(byte, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
            byte_chars[byte as usize] = if printable {
                byte as char
            } else {
                extra += 1;
                char::from_u32(255 + extra).unwrap()
            };
        }
        let char_bytes = (0..=255u8).map(|b| (byte_chars[b as usize], b)).collect();
        Some(Self {
            ids,
            tokens,
            ranks,
            specials,
            byte_chars,
            char_bytes,
        })
    }

    /// The id of a token, such as a special one.
    pub fn id(&self, token: &str) -> Option<u32> {
        self.ids.get(token).copied()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        let mut rest = text;
        while !rest.is_empty() {
            // Up to the next special token.
            let next = (self.specials.iter())
                .filter_map(|(s, id)| rest.find(s.as_str()).map(|at| (at, s.len(), *id)))
                .min_by_key(|&(at, len, _)| (at, std::cmp::Reverse(len)));
            let (plain, special) = match next {
                Some((at, len, id)) => (&rest[..at], Some((len, id))),
                None => (rest, None),
            };
            for word in split_words(plain) {
                self.merge(word, &mut ids);
            }
            match special {
                Some((len, id)) => {
                    ids.push(id);
                    rest = &rest[plain.len() + len..];
                }
                None => break,
            }
        }
        ids
    }

    fn merge(&self, word: &str, ids: &mut Vec<u32>) {
        let mut symbols: Vec<String> = (word.bytes())
            .map(|b| self.byte_chars[b as usize].to_string())
            .collect();
        loop {
            let best = (symbols.windows(2).enumerate())
                .filter_map(|(i, pair)| {
                    let rank = self.ranks.get(&(pair[0].clone(), pair[1].clone()))?;
                    Some((*rank, i))
                })
                .min();
            let Some((_, i)) = best else { break };
            let right = symbols.remove(i + 1);
            symbols[i].push_str(&right);
        }
        ids.extend(symbols.iter().filter_map(|s| self.ids.get(s)));
    }

    /// Bytes of a token, which may end in the middle of a character.
    pub fn decode(&self, id: u32) -> Vec<u8> {
        let Some(token) = self.tokens.get(id as usize) else {
            return Vec::new();
        };
        match token
            .chars()
            .map(|c| self.char_bytes.get(&c).copied())
            .collect()
        {
            Some(bytes) => bytes,
            None => token.as_bytes().to_vec(), // added tokens are plain text
        }
    }
}

/// Text of tokens as they come, whole characters at a time.
#[derive(Default)]
pub struct Utf8 {
    pending: Vec<u8>,
}

impl Utf8 {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend(bytes);
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(text) => text.len(),
            Err(e) => e.valid_up_to(),
        };
        String::from_utf8(self.pending.drain(..valid).collect()).unwrap()
    }
}

/// Qwen's split: `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|
/// \p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`.
fn split_words(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let offset = |i: usize| chars.get(i).map_or(text.len(), |&(o, _)| o);
    let letter = |c: char| c.is_alphabetic();
    let number = |c: char| c.is_numeric();
    let newline = |c: char| c == '\r' || c == '\n';
    let other = |c: char| !c.is_whitespace() && !letter(c) && !number(c);
    let run = |from: usize, f: &dyn Fn(char) -> bool| {
        (from..chars.len())
            .find(|&j| !f(chars[j].1))
            .unwrap_or(chars.len())
    };
    let at = |i: usize| chars.get(i).map(|&(_, c)| c);
    let mut pieces = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i].1;
        let rest = text[offset(i)..].to_lowercase();
        let contraction = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
            .iter()
            .find(|c| rest.starts_with(*c));
        let end = if let Some(c) = contraction {
            i + c.len()
        } else if letter(c) {
            run(i, &letter)
        } else if !newline(c) && !number(c) && at(i + 1).is_some_and(letter) {
            run(i + 1, &letter)
        } else if number(c) {
            i + 1
        } else if other(c) || c == ' ' && at(i + 1).is_some_and(other) {
            let start = if c == ' ' { i + 1 } else { i };
            run(run(start, &other), &newline)
        } else {
            // Whitespace: through the last newline of a run with one, or
            // leaving the last one for the word that follows.
            let end = run(i, &|c| c.is_whitespace());
            match (i..end).rev().find(|&j| newline(chars[j].1)) {
                Some(last) => last + 1,
                None if end < chars.len() && end - i > 1 => end - 1,
                None => end,
            }
        };
        pieces.push(&text[offset(i)..offset(end)]);
        i = end;
    }
    pieces
}

#[cfg(test)]
mod tests {
    #[test]
    fn splits_as_qwen() {
        let words = super::split_words("Hello, world! It's 42.\n\nOK  then");
        assert_eq!(
            words,
            [
                "Hello", ",", " world", "!", " It", "'s", " ", "4", "2", ".\n\n", "OK", " ",
                " then"
            ]
        );
    }
}
