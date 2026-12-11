// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! The Qwen byte-level BPE decoder.

use std::collections::HashMap;

use anyhow::{Context, Result, anyhow, bail};
use mahbot_rlx_gguf::{MetaValue, Skipped};

use crate::loader::Model;

pub struct Encoder {
    ids: HashMap<String, usize>,
    merges: HashMap<(String, String), u32>,
    byte_to_char: [char; 256],
}

pub struct Decoder {
    text: Vec<u8>,
    starts: Vec<u32>,
    ordinary: Vec<bool>,
}

impl Encoder {
    pub fn from_model(model: &Model) -> Result<Self> {
        rule_set(model)?;
        check_specials(model)?;
        let tokens = table(model, "tokenizer.ggml.tokens")?;
        let mut ids = HashMap::with_capacity(tokens.count());
        for (id, token) in tokens.strings()?.enumerate() {
            ids.insert(token?.to_string(), id);
        }
        let pairs = table(model, "tokenizer.ggml.merges")?;
        let mut merges = HashMap::with_capacity(pairs.count());
        for (rank, item) in pairs.strings()?.enumerate() {
            let pair = item?;
            let at = pair
                .char_indices()
                .find(|(i, c)| *c == ' ' && *i >= 1)
                .map(|(i, _)| i)
                .ok_or_else(|| anyhow!("merge `{pair}` has no separator"))?;
            merges
                .entry((pair[..at].to_string(), pair[at + 1..].to_string()))
                .or_insert(rank as u32);
        }
        Ok(Self {
            ids,
            merges,
            byte_to_char: byte_to_char(),
        })
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        for piece in pretokenize(text) {
            out.extend(self.encode_piece(&piece));
        }
        out
    }

    fn encode_piece(&self, piece: &str) -> Vec<usize> {
        let mut word: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();
        while word.len() > 1 {
            let mut best: Option<(u32, (String, String))> = None;
            for i in 0..word.len() - 1 {
                let pair = (word[i].clone(), word[i + 1].clone());
                if let Some(&rank) = self.merges.get(&pair) {
                    if best.as_ref().is_none_or(|(best_rank, _)| rank < *best_rank) {
                        best = Some((rank, pair));
                    }
                }
            }
            let Some((_, (a, b))) = best else { break };
            let mut merged = Vec::with_capacity(word.len());
            let mut i = 0;
            while i < word.len() {
                if i + 1 < word.len() && word[i] == a && word[i + 1] == b {
                    merged.push(format!("{a}{b}"));
                    i += 2;
                } else {
                    merged.push(word[i].clone());
                    i += 1;
                }
            }
            word = merged;
        }
        word.into_iter()
            .filter_map(|w| self.ids.get(&w).copied())
            .collect()
    }
}

impl Decoder {
    pub fn from_model(model: &Model) -> Result<Self> {
        rule_set(model)?;
        check_specials(model)?;
        let tokens = table(model, "tokenizer.ggml.tokens")?;
        let kinds = table(model, "tokenizer.ggml.token_type")?;
        let back = char_to_byte();
        let mut text = Vec::with_capacity(tokens.text_len());
        let mut ordinary = Vec::with_capacity(kinds.count());
        let mut starts = Vec::with_capacity(tokens.count() + 1);
        starts.push(0u32);
        for token in tokens.strings()? {
            for ch in token?.chars() {
                if let Some(&byte) = back.get(&ch) {
                    text.push(byte);
                }
            }
            starts.push(u32::try_from(text.len()).context("the vocabulary is wider than 4 GiB")?);
        }
        for kind in kinds.u32s()? {
            ordinary.push(kind? == 1);
        }
        Ok(Self {
            text,
            starts,
            ordinary,
        })
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            let (Some(&from), Some(&to)) =
                (self.starts.get(id), self.starts.get(id.saturating_add(1)))
            else {
                continue;
            };
            if !self.ordinary.get(id).copied().unwrap_or(true) {
                continue;
            }
            bytes.extend_from_slice(&self.text[from as usize..to as usize]);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn table<'m>(model: &'m Model, key: &str) -> Result<Skipped<'m>> {
    model
        .file
        .skipped(key)
        .ok_or_else(|| anyhow!("`{key}` is missing or not an array"))
}

fn rule_set(model: &Model) -> Result<()> {
    let kind = model
        .file
        .metadata
        .get("tokenizer.ggml.model")
        .and_then(MetaValue::as_str)
        .ok_or_else(|| anyhow!("`tokenizer.ggml.model` is missing or not a string"))?;
    if kind != "gpt2" {
        bail!("`tokenizer.ggml.model` is `{kind}`, a rule set this crate does not implement");
    }
    Ok(())
}

fn check_specials(model: &Model) -> Result<()> {
    for key in ["tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id"] {
        if let Some(value) = model.file.metadata.get(key) {
            value
                .as_u64()
                .ok_or_else(|| anyhow!("`{key}` is present but not an unsigned integer"))?;
        }
    }
    Ok(())
}

fn alphabet() -> [(u8, char); 256] {
    let mut pairs: Vec<(u8, char)> = (b'!'..=b'~')
        .chain(0xA1..=0xAC)
        .chain(0xAE..=0xFF)
        .map(|b| (b, b as char))
        .collect();
    let mut n = 0u32;
    for b in 0u8..=255 {
        if !pairs.iter().any(|(known, _)| *known == b) {
            pairs.push((b, char::from_u32(256 + n).expect("a scalar value")));
            n += 1;
        }
    }
    pairs.try_into().expect("the alphabet is 256 bytes")
}

fn byte_to_char() -> [char; 256] {
    let mut map = [char::REPLACEMENT_CHARACTER; 256];
    for (b, c) in alphabet() {
        map[b as usize] = c;
    }
    map
}

fn char_to_byte() -> HashMap<char, u8> {
    alphabet().into_iter().map(|(b, c)| (c, b)).collect()
}

fn pretokenize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == ' ' && i + 1 < chars.len() && chars[i + 1].is_alphabetic() {
            let start = i;
            i += 2;
            while i < chars.len() && chars[i].is_alphabetic() {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
        } else if c == ' '
            && i + 1 < chars.len()
            && !chars[i + 1].is_whitespace()
            && !chars[i + 1].is_alphabetic()
            && !chars[i + 1].is_numeric()
        {
            let start = i;
            i += 1;
            while i < chars.len()
                && !chars[i].is_whitespace()
                && !chars[i].is_alphabetic()
                && !chars[i].is_numeric()
            {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
        } else if c == '\'' && i + 1 < chars.len() {
            let rest: String = chars[i + 1..].iter().take(3).collect();
            let lower = rest.to_ascii_lowercase();
            let take =
                if lower.starts_with("re") || lower.starts_with("ve") || lower.starts_with("ll") {
                    2
                } else if lower.starts_with('s')
                    || lower.starts_with('t')
                    || lower.starts_with('m')
                    || lower.starts_with('d')
                {
                    1
                } else {
                    0
                };
            if take > 0 {
                out.push(chars[i..i + 1 + take].iter().collect());
                i += 1 + take;
            } else {
                let start = i;
                i += 1;
                while i < chars.len()
                    && !chars[i].is_whitespace()
                    && !chars[i].is_alphabetic()
                    && !chars[i].is_numeric()
                {
                    i += 1;
                }
                out.push(chars[start..i].iter().collect());
            }
        } else if c.is_whitespace() {
            let start = i;
            while i < chars.len() && chars[i].is_whitespace() {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
        } else if c.is_alphabetic() {
            let start = i;
            while i < chars.len() && chars[i].is_alphabetic() {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
        } else if c.is_numeric() {
            out.push(c.to_string());
            i += 1;
        } else {
            let start = i;
            while i < chars.len()
                && !chars[i].is_whitespace()
                && !chars[i].is_alphabetic()
                && !chars[i].is_numeric()
            {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen3_tts_known_phrase() {
        let Ok(dir) = crate::loader::models_dir() else {
            eprintln!("skipped: the model directory is not installed");
            return;
        };
        let Some((body, _)) = crate::loader::pair_files(crate::loader::Role::Synthesis) else {
            return;
        };
        let path = dir.join(body);
        if !path.exists() {
            eprintln!("skipped: {} is not on this machine", path.display());
            return;
        }
        let model = Model::open(path).unwrap();
        let t = Encoder::from_model(&model).unwrap();
        assert_eq!(
            t.encode("Hello world. This is a test."),
            vec![9707, 1879, 13, 1096, 374, 264, 1273, 13]
        );
        assert_eq!(t.encode("people's"), vec![16069, 594]);
    }
}
