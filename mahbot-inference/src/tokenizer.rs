// RLX — versatile ML compiler + runtime.
// Copyright (C) 2026 Eugene Hauptmann, Nataliya Kosmyna.
// SPDX-License-Identifier: MIT OR Apache-2.0

//! Byte-level BPE: the split `tokenizer.ggml.pre` names, then the file's merges.
//!
//! Both halves read their tables straight from the mapping, so the file must be one opened
//! with the vocabulary left in it (`Model::open`, `loader::open_file`); a plain open
//! materialises the tables and they read as missing.

use std::collections::HashMap;

use anyhow::{Context, Result, anyhow, bail};
use mahbot_rlx_gguf::{GgufFile, MetaValue, Skipped};

/// The pre-tokenizer a file declares, applied before the merges.
#[derive(Clone, Copy)]
enum Rule {
    /// `qwen2`: one digit per piece. The two shipped models declare it.
    Qwen2,
    /// `lfm2`: the llama-3 expression, up to three digits per piece, and the whole-piece
    /// lookup before the merges.
    Lfm2,
}

impl Rule {
    /// `ignore_merges`: a piece that is itself an entry is emitted whole, unmerged.
    fn ignore_merges(self) -> bool {
        matches!(self, Self::Lfm2)
    }

    fn split(self, text: &str) -> Vec<String> {
        let piece = match self {
            Self::Qwen2 => qwen2_piece,
            Self::Lfm2 => lfm2_piece,
        };
        let chars: Vec<char> = text.chars().collect();
        let mut out = Vec::new();
        let mut i = 0;
        while i < chars.len() {
            let end = piece(&chars, i);
            out.push(chars[i..end].iter().collect());
            i = end;
        }
        out
    }
}

/// The ids a file declares that are not text. `encode` injects none of them — the caller
/// owns that convention — so they are read on request rather than baked into a constant.
#[derive(Debug)]
pub struct Specials {
    pub bos: Option<usize>,
    pub eos: Option<usize>,
    pub add_bos: bool,
}

pub struct Encoder {
    ids: HashMap<String, usize>,
    merges: HashMap<(String, String), u32>,
    byte_to_char: [char; 256],
    rule: Rule,
}

pub struct Decoder {
    text: Vec<u8>,
    starts: Vec<u32>,
    ordinary: Vec<bool>,
}

impl Encoder {
    pub fn from_file(file: &GgufFile) -> Result<Self> {
        bpe_model(file)?;
        let rule = rule(file)?;
        let tokens = table(file, "tokenizer.ggml.tokens")?;
        let mut ids = HashMap::with_capacity(tokens.count());
        for (id, token) in tokens.strings()?.enumerate() {
            ids.insert(token?.to_string(), id);
        }
        let pairs = table(file, "tokenizer.ggml.merges")?;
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
            rule,
        })
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        for piece in self.rule.split(text) {
            out.extend(self.encode_piece(&piece));
        }
        out
    }

    /// The id a token's own bytes name, for a caller that has to place a special token the file
    /// declares in its vocabulary rather than in its metadata: `encode` would split and merge the
    /// same string into ordinary pieces.
    pub fn id(&self, token: &str) -> Option<usize> {
        self.ids.get(token).copied()
    }

    fn encode_piece(&self, piece: &str) -> Vec<usize> {
        let mut word: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();
        if self.rule.ignore_merges()
            && let Some(&id) = self.ids.get(&word.concat())
        {
            return vec![id];
        }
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
    /// The pre-tokenizer is the encoder's business: a file declaring a rule this crate does
    /// not implement still decodes, because ids-to-text never splits.
    pub fn from_file(file: &GgufFile) -> Result<Self> {
        bpe_model(file)?;
        let tokens = table(file, "tokenizer.ggml.tokens")?;
        let kinds = table(file, "tokenizer.ggml.token_type")?;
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

fn table<'m>(file: &'m GgufFile, key: &str) -> Result<Skipped<'m>> {
    file.skipped(key)
        .ok_or_else(|| anyhow!("`{key}` is missing or not an array"))
}

/// `tokenizer.ggml.model`: the byte-level BPE both directions are built on.
fn bpe_model(file: &GgufFile) -> Result<()> {
    let kind = file
        .metadata
        .get("tokenizer.ggml.model")
        .and_then(MetaValue::as_str)
        .ok_or_else(|| anyhow!("`tokenizer.ggml.model` is missing or not a string"))?;
    if kind != "gpt2" {
        bail!(
            "`tokenizer.ggml.model` is `{kind}`, a tokenizer model this crate does not implement"
        );
    }
    Ok(())
}

/// `tokenizer.ggml.pre`. A file stating none is split the way both shipped models are;
/// one stating a rule this crate does not implement is refused by name rather than split
/// by another family's.
fn rule(file: &GgufFile) -> Result<Rule> {
    let Some(value) = file.metadata.get("tokenizer.ggml.pre") else {
        return Ok(Rule::Qwen2);
    };
    match value.as_str() {
        Some("qwen2") => Ok(Rule::Qwen2),
        Some("lfm2") => Ok(Rule::Lfm2),
        Some(other) => bail!(
            "`tokenizer.ggml.pre` is `{other}`, a pre-tokenizer this crate does not implement"
        ),
        None => bail!("`tokenizer.ggml.pre` is present but not a string"),
    }
}

/// `tokenizer.ggml.bos_token_id`, `eos_token_id` and `add_bos_token`. Text-to-ids reads
/// none of these, so a file that types one oddly still encodes.
pub fn specials(file: &GgufFile) -> Result<Specials> {
    Ok(Specials {
        bos: id(file, "tokenizer.ggml.bos_token_id")?,
        eos: id(file, "tokenizer.ggml.eos_token_id")?,
        add_bos: flag(file, "tokenizer.ggml.add_bos_token")?,
    })
}

fn id(file: &GgufFile, key: &str) -> Result<Option<usize>> {
    let Some(value) = file.metadata.get(key) else {
        return Ok(None);
    };
    let id = value
        .as_u64()
        .ok_or_else(|| anyhow!("`{key}` is present but not an unsigned integer"))?;
    usize::try_from(id)
        .map(Some)
        .map_err(|_| anyhow!("`{key}` is {id}, wider than a token index on this target"))
}

fn flag(file: &GgufFile, key: &str) -> Result<bool> {
    match file.metadata.get(key) {
        None => Ok(false),
        Some(MetaValue::Bool(on)) => Ok(*on),
        Some(_) => bail!("`{key}` is present but not a boolean"),
    }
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

/// The `qwen2` split as the product has always applied it:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
/// narrowed to a hand-written approximation of it. It differs from the expression on a
/// doubled space and on a whitespace run holding a newline (both kept whole), on whitespace
/// that is not a space before a letter (`"\u{a0}и"`, `"\tb"`: split, not attached), on
/// punctuation before a letter (`.` + `a` where the expression gives the single piece `.a`)
/// and on the newlines a punctuation run would keep. It is kept as it is so the shipped
/// models' ids do not move, and the pins below hold it.
fn qwen2_piece(chars: &[char], i: usize) -> usize {
    let rest = &chars[i..];
    let c = rest[0];
    let apostrophe = contraction(rest);
    if apostrophe > 0 {
        i + apostrophe
    } else if c == ' ' && rest.len() > 1 && rest[1].is_alphabetic() {
        i + 1 + letters(&rest[1..])
    } else if c == ' ' && rest.len() > 1 && punctuation(rest[1]) {
        i + 1 + puncts(&rest[1..])
    } else if c.is_whitespace() {
        i + rest.iter().take_while(|c| c.is_whitespace()).count()
    } else if c.is_alphabetic() {
        i + letters(rest)
    } else if c.is_numeric() {
        i + 1
    } else {
        i + puncts(rest)
    }
}

/// The `lfm2` split:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`,
/// its alternatives tried in order at every position. `\p{L}` is `char::is_alphabetic`, a
/// superset that is exact for Latin and Cyrillic and wider for `Nl`, combining marks and
/// other Alphabetic non-letters such as `Ⓐ` (U+24B6) — and because the letter test runs
/// before the digit test, an `Nl` character such as `Ⅻ` splits as a letter where
/// `\p{N}{1,3}` would have taken it. `\p{N}` is `char::is_numeric`, exactly that class. The
/// byte alphabet is the GPT-2 table this family's vocabulary is built on.
fn lfm2_piece(chars: &[char], i: usize) -> usize {
    let rest = &chars[i..];
    // `(?i:s)` reaches `ſ` through Unicode case folding, which the ASCII `contraction` does
    // not — so this arm lives with the rule that folds, not with the one the product ships.
    if rest.len() > 1 && rest[0] == '\'' && rest[1] == 'ſ' {
        return i + 2;
    }
    let apostrophe = contraction(rest);
    if apostrophe > 0 {
        return i + apostrophe;
    }
    if rest[0].is_alphabetic() {
        return i + letters(rest);
    }
    if !newline(rest[0]) && !rest[0].is_numeric() && rest.len() > 1 && rest[1].is_alphabetic() {
        return i + 1 + letters(&rest[1..]);
    }
    if rest[0].is_numeric() {
        return i + rest.iter().take(3).take_while(|c| c.is_numeric()).count();
    }
    let led = rest[0] == ' ' && rest.len() > 1 && punctuation(rest[1]);
    if led || punctuation(rest[0]) {
        let start = usize::from(led);
        let run = puncts(&rest[start..]);
        let tail = rest[start + run..]
            .iter()
            .take_while(|c| newline(**c))
            .count();
        i + start + run + tail
    } else {
        i + whitespace(rest)
    }
}

/// `\s*[\r\n]+` first, so a run holding a newline ends on its last newline; then
/// `\s+(?!\S)`, which takes a run at the end of the string whole and leaves the final
/// whitespace of any other run to start the next piece; then `\s+` for a lone space.
fn whitespace(rest: &[char]) -> usize {
    let run = rest.iter().take_while(|c| c.is_whitespace()).count();
    if let Some(last) = rest[..run].iter().rposition(|c| newline(*c)) {
        return last + 1;
    }
    if run == rest.len() || run == 1 {
        return run;
    }
    run - 1
}

/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)` at the head of `rest`, as its length in chars.
fn contraction(rest: &[char]) -> usize {
    if rest.len() < 2 || rest[0] != '\'' {
        return 0;
    }
    let third = rest.get(2).map(|c| c.to_ascii_lowercase());
    match rest[1].to_ascii_lowercase() {
        's' | 't' | 'm' | 'd' => 2,
        'r' | 'v' if third == Some('e') => 3,
        'l' if third == Some('l') => 3,
        _ => 0,
    }
}

fn letters(rest: &[char]) -> usize {
    rest.iter().take_while(|c| c.is_alphabetic()).count()
}

fn puncts(rest: &[char]) -> usize {
    rest.iter().take_while(|c| punctuation(**c)).count()
}

fn newline(c: char) -> bool {
    matches!(c, '\r' | '\n')
}

fn punctuation(c: char) -> bool {
    !c.is_whitespace() && !c.is_alphabetic() && !c.is_numeric()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `qwen2`, as the two shipped models have always been split: a digit a piece, a
    /// doubled space kept whole, punctuation held apart from the letter it precedes, and
    /// Cyrillic through `is_alphabetic`.
    const QWEN2: &[(&str, &[&str])] = &[
        (
            "Hello world. This is a test.",
            &["Hello", " world", ".", " This", " is", " a", " test", "."],
        ),
        ("people's", &["people", "'s"]),
        (".a", &[".", "a"]),
        ("1234567", &["1", "2", "3", "4", "5", "6", "7"]),
        ("  double space", &["  ", "double", " space"]),
        ("Привет мир", &["Привет", " мир"]),
    ];

    #[test]
    fn the_shipped_rule_splits_without_a_model() {
        for (text, pieces) in QWEN2 {
            assert_eq!(Rule::Qwen2.split(text), *pieces, "{text}");
        }
        // `(?i:s)` reaches `ſ` through Unicode case folding in `lfm2` only: `qwen2` keeps
        // the ASCII fold it has always had, so the shipped split does not move.
        assert_eq!(Rule::Qwen2.split("'ſing"), ["'", "ſing"]);
    }

    /// `lfm2`, one case per alternative: the pieces the split yields, and the ids the LFM3
    /// vocabulary gives them (asserted with the models present, below).
    const LFM2: &[(&str, &[&str], &[usize])] = &[
        // `\p{L}+`, ` ?\p{L}+` and the punctuation piece, on an ordinary sentence.
        (
            "Hello world. This is a test.",
            &["Hello", " world", ".", " This", " is", " a", " test", "."],
            &[35808, 1530, 22, 969, 355, 267, 1426, 22],
        ),
        // `(?i:...)`: a contraction, and the same one shouted.
        ("people's", &["people", "'s"], &[14942, 589]),
        ("we'LL", &["we", "'LL"], &[711, 15, 4591]),
        // `[^\r\n\p{L}\p{N}]?\p{L}+` takes the full stop into the word; `qwen2` does not.
        (".a", &[".a"], &[19618]),
        // `\p{N}{1,3}`: three digits a piece, not one.
        ("1234567", &["123", "456", "7"], &[9792, 25677, 31]),
        // `\s+(?!\S)` leaves the last space of the run to lead the next word.
        (
            "  double space",
            &[" ", " double", " space"],
            &[229, 6026, 2993],
        ),
        // `\s+(?!\S)`: at the end of the string it takes the run whole.
        ("trailing  ", &["trailing", "  "], &[18809, 7705, 266]),
        // `\s*[\r\n]+`: a lone newline is its own piece.
        ("a\nb", &["a", "\n", "b"], &[73, 207, 74]),
        // ` ?[^\s\p{L}\p{N}]+[\r\n]*` keeps the newlines with the punctuation.
        ("x.\n\ny", &["x", ".\n\n", "y"], &[96, 63908, 97]),
        // Cyrillic through `is_alphabetic` and the GPT-2 byte alphabet.
        ("Привет мир", &["Привет", " мир"], &[6744, 12827, 48681]),
        // A tool token is text here: `encode` matches no special, so this splits and
        // merges like any other run of characters.
        (
            "<tool_call>",
            &["<tool", "_call", ">"],
            &[36, 46765, 88099, 38],
        ),
        // `is_alphabetic` is wider than `\p{L}`: `Ⅻ` is `Nl`, so the letter test takes it
        // and the digits start after it, where `\p{N}{1,3}` would have taken `Ⅻ12`.
        ("Ⅻ123", &["Ⅻ", "123"], &[46236, 113, 9792]),
        // `ignore_merges`: ` isoceles` is an entry, so it is emitted whole rather than
        // merged into ` is` + `oc` + `eles`. `LFM3-1.7B-Base/tokenizer.json` and llama.cpp
        // both set it; dropping the whole-piece lookup in `encode_piece` gives
        // [597, 355, 465, 6558, 26870] instead.
        (
            "The isoceles triangle",
            &["The", " isoceles", " triangle"],
            &[597, 93473, 26870],
        ),
    ];

    #[test]
    fn the_new_rule_splits_without_a_model() {
        for (text, pieces, _) in LFM2 {
            assert_eq!(Rule::Lfm2.split(text), *pieces, "{text}");
        }
        // The one character the two rules fold differently.
        assert_eq!(Rule::Lfm2.split("'ſing"), ["'ſ", "ing"]);
    }

    /// The witnesses that need the model root: run with `--features hand-run`. An absent
    /// file, or a vocabulary whose tables differ from the pins, fails here rather than
    /// skipping — a tokenizer test that skips has verified nothing.
    #[cfg(feature = "hand-run")]
    mod models {
        use super::*;
        use crate::loader::{LFM3_MODEL, Role, models_dir, open_file, pair_files};

        /// `qwen2`'s ids on both shipped vocabularies, which share a Qwen3 prefix.
        const SHIPPED: &[(&str, &[usize])] = &[
            (
                "Hello world. This is a test.",
                &[9707, 1879, 13, 1096, 374, 264, 1273, 13],
            ),
            ("people's", &[16069, 594]),
            (".a", &[13, 64]),
            ("1234567", &[16, 17, 18, 19, 20, 21, 22]),
            ("  double space", &[256, 4331, 3550]),
            ("Привет мир", &[53645, 26991, 8178, 137144]),
        ];

        fn shipped(role: Role) -> Encoder {
            let (body, _) = pair_files(role).expect("the shipped pair");
            let path = models_dir().expect("the model root").join(body);
            let file = open_file(&path).unwrap_or_else(|e| panic!("{}: {e:#}", path.display()));
            Encoder::from_file(&file).expect("the shipped tokenizer opens")
        }

        #[test]
        fn the_shipped_models_split_as_they_always_have() {
            for role in [Role::Synthesis, Role::Recognition] {
                let encoder = shipped(role);
                for (text, ids) in SHIPPED {
                    assert_eq!(encoder.encode(text), *ids, "{text}");
                }
            }
        }

        /// The `lfm2` tables by digest: the ids below belong to exactly these bytes, so a
        /// different file fails here instead of moving them.
        const LFM3_TOKENS: &str =
            "9a0b876358a938c08d92f917b241f0a0dc9280f4bbe98d50f1918a640535b275";
        const LFM3_MERGES: &str =
            "fc7ed53a83d2dc27b0d7fc2582d5fd4c19fea1ca073174131e13e35958041ea5";

        fn table_digest(file: &GgufFile, key: &str) -> String {
            use sha2::{Digest, Sha256};
            let mut hash = Sha256::new();
            let items = table(file, key)
                .expect("the table")
                .strings()
                .expect("strings");
            for item in items {
                let item = item.expect("a token");
                hash.update((item.len() as u64).to_le_bytes());
                hash.update(item.as_bytes());
            }
            crate::measurements::hex(&hash.finalize())
        }

        /// The model root's `LFM3-1.7B-Q8_0.gguf`, the file that declares `lfm2`. It fails
        /// here rather than skipping when it is absent or is not the file these ids came
        /// from.
        fn lfm3() -> GgufFile {
            let path = models_dir().expect("the model root").join(LFM3_MODEL);
            let file = open_file(&path).unwrap_or_else(|e| panic!("{}: {e:#}", path.display()));
            assert_eq!(table_digest(&file, "tokenizer.ggml.tokens"), LFM3_TOKENS);
            assert_eq!(table_digest(&file, "tokenizer.ggml.merges"), LFM3_MERGES);
            file
        }

        #[test]
        fn the_new_rule_tokenizes_the_pinned_file() {
            let encoder = Encoder::from_file(&lfm3()).expect("the lfm3 tokenizer opens");
            for (text, _, ids) in LFM2 {
                assert_eq!(encoder.encode(text), *ids, "{text}");
            }
        }

        /// The LFM3 file's own special ids, read rather than assumed: neither is added
        /// automatically, and `add_bos` is the file's, not llama.cpp's table default.
        #[test]
        fn the_lfm3_file_declares_its_specials() {
            let declared = specials(&lfm3()).expect("the lfm3 specials read");
            assert_eq!((declared.bos, declared.eos), (Some(124_894), Some(124_900)));
            assert!(!declared.add_bos);
        }
    }
}
