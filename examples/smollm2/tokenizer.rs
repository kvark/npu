//! Byte-level BPE, as configured in SmolLM2's `tokenizer.json`: digits are
//! split individually, then text is split GPT-2 style, mapped from bytes to
//! printable characters, and merged.

use std::collections::HashMap;

use serde_json::Value;

pub struct Tokenizer {
    ids: HashMap<String, u32>,
    tokens: Vec<String>,
    ranks: HashMap<(String, String), usize>,
    /// Printable character standing for each byte.
    byte_chars: [char; 256],
    char_bytes: HashMap<char, u8>,
}

impl Tokenizer {
    pub fn load(path: &std::path::Path) -> Self {
        let json: Value = serde_json::from_slice(&std::fs::read(path).expect("tokenizer"))
            .expect("tokenizer JSON");
        let model = &json["model"];
        assert_eq!(model["type"], "BPE");
        let mut ids = HashMap::new();
        for (token, id) in model["vocab"].as_object().unwrap() {
            ids.insert(token.clone(), id.as_u64().unwrap() as u32);
        }
        for added in json["added_tokens"].as_array().unwrap() {
            let content = added["content"].as_str().unwrap().to_string();
            ids.insert(content, added["id"].as_u64().unwrap() as u32);
        }
        let mut tokens = vec![String::new(); ids.len()];
        for (token, &id) in ids.iter() {
            tokens[id as usize] = token.clone();
        }
        let ranks = (model["merges"].as_array().unwrap().iter())
            .enumerate()
            .map(|(rank, merge)| {
                let pair = match *merge {
                    Value::String(ref s) => s.split_once(' ').unwrap(),
                    _ => (merge[0].as_str().unwrap(), merge[1].as_str().unwrap()),
                };
                ((pair.0.to_string(), pair.1.to_string()), rank)
            })
            .collect();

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
        Self {
            ids,
            tokens,
            ranks,
            byte_chars,
            char_bytes,
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        for piece in split_digits(text).into_iter().flat_map(split_words) {
            let mut symbols: Vec<String> = (piece.bytes())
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
            ids.extend(symbols.iter().map(|s| self.ids[s]));
        }
        ids
    }

    /// Bytes of a token, which may end in the middle of a character.
    pub fn decode(&self, id: u32) -> Vec<u8> {
        let token = &self.tokens[id as usize];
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

/// Isolates every digit.
fn split_digits(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let mut start = 0;
    for (i, c) in text.char_indices() {
        if c.is_numeric() {
            if start < i {
                pieces.push(&text[start..i]);
            }
            pieces.push(&text[i..i + c.len_utf8()]);
            start = i + c.len_utf8();
        }
    }
    if start < text.len() {
        pieces.push(&text[start..]);
    }
    pieces
}

/// GPT-2's split: `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+|
/// ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`.
fn split_words(text: &str) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let offset = |i: usize| chars.get(i).map_or(text.len(), |&(o, _)| o);
    let is_other = |c: char| !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric();
    let run = |from: usize, f: &dyn Fn(char) -> bool| {
        (from..chars.len())
            .find(|&j| !f(chars[j].1))
            .unwrap_or(chars.len())
    };
    let mut pieces = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let rest = &text[offset(i)..];
        let contraction = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d"]
            .iter()
            .find(|c| rest.starts_with(*c));
        let j = if chars[i].1 == ' ' { i + 1 } else { i };
        let end = if let Some(c) = contraction {
            i + c.len()
        } else if j < chars.len() && chars[j].1.is_alphabetic() {
            run(j, &|c| c.is_alphabetic())
        } else if j < chars.len() && chars[j].1.is_numeric() {
            run(j, &|c| c.is_numeric())
        } else if j < chars.len() && is_other(chars[j].1) {
            run(j, &is_other)
        } else {
            // Whitespace: leave the last one for the word that follows.
            let end = run(i, &|c| c.is_whitespace());
            if end < chars.len() && end - i > 1 {
                end - 1
            } else {
                end
            }
        };
        pieces.push(&text[offset(i)..offset(end)]);
        i = end;
    }
    pieces
}
