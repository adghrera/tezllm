//! Byte-level BPE tokenizer built from GGUF metadata.
//!
//! Semantics (validated against HF `tokenizers` 1.0.1 for Qwen3 — see
//! `tests/golden_qwen3.json`):
//!
//! 1. NFC-normalize the whole input.
//! 2. Split on literal *added* tokens (GGUF `token_type` 3 = CONTROL and
//!    4 = USER_DEFINED), longest-match first, left to right. These are the
//!    `<|...|>` / `<tool_call>`-style strings; they are never BPE-merged.
//! 3. Split each remaining text span with the Qwen/GPT-4o-family split regex
//!    (behavior = Isolated, i.e. every regex match is one fragment).
//! 4. BPE each fragment: UTF-8 bytes -> GPT-2 byte-to-unicode mapped chars ->
//!    repeatedly merge the lowest-rank adjacent pair (all its occurrences).
//! 5. Decode: vocab string -> reverse byte map -> UTF-8.
//!
//! GGUF stores every token string in *mapped* form (e.g. space is `Ġ` U+0120,
//! never a literal `0x20`), which is why encoding maps bytes and decoding
//! un-maps them.

use std::collections::HashMap;
use std::path::Path;

use fancy_regex::Regex;
use thiserror::Error;
use unicode_normalization::UnicodeNormalization;

use tezllm_gguf::GgufFile;

pub type Result<T> = std::result::Result<T, TokError>;

#[derive(Debug, Error)]
pub enum TokError {
    #[error("gguf: {0}")]
    Gguf(#[from] tezllm_gguf::GgufError),
    #[error("missing metadata key: {0}")]
    MissingMeta(&'static str),
    #[error("tokenizer.ggml.tokens/token_type length mismatch: {tokens} vs {types}")]
    VocabTypeMismatch { tokens: usize, types: usize },
    #[error("split regex: {0}")]
    Regex(#[from] fancy_regex::Error),
    #[error("BPE produced a symbol not in the vocabulary: {0:?}")]
    SymbolNotInVocab(String),
}

/// GGUF `tokenizer.ggml.token_type` values.
pub const TYPE_NORMAL: i64 = 1;
pub const TYPE_CONTROL: i64 = 3;
pub const TYPE_USER_DEFINED: i64 = 4;
pub const TYPE_UNUSED: i64 = 5;
pub const TYPE_BYTE: i64 = 6;

/// Qwen split regex, verbatim from `tokenizer.json` (behavior = Isolated).
///
/// `(?i:'s|'t|…)` contractions · optional-leading-char + letters · single digit ·
/// optional-space + non-space/non-alnum runs (+ trailing newlines) · whitespace+newlines ·
/// trailing whitespace (`\s+(?!\S)`) · any whitespace. Total: it matches every char.
const SPLIT_PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Size of the reverse byte-map (every mapped char is < U+0180).
const CHAR_MAP_LEN: usize = 0x180;
/// Sentinel in [`Tokenizer::char_to_byte`] meaning "not a byte-level char".
const NO_BYTE: u16 = u16::MAX;

/// GPT-2 `bytes_to_unicode`: map each of the 256 byte values to a char.
///
/// Bytes in `!"..~`, `¡..¬`, `®..ÿ` map to themselves; the rest map to
/// `U+0100 + n` for the n-th such byte in ascending order.
fn byte_to_unicode() -> [char; 256] {
    let mut self_mapped = [false; 256];
    for b in (33u16..=126).chain(161..=172).chain(174..=255) {
        self_mapped[b as usize] = true;
    }
    let mut map = ['\0'; 256];
    let mut n = 0u16;
    for b in 0u16..256 {
        let cp = if self_mapped[b as usize] {
            b
        } else {
            let c = 0x100 + n;
            n += 1;
            c
        };
        map[b as usize] = char::from_u32(cp as u32).expect("mapped codepoint is valid");
    }
    map
}

/// Inverse of [`byte_to_unicode`]: mapped char -> byte. Unset entries are [`NO_BYTE`].
fn build_rev(map: &[char; 256]) -> [u16; CHAR_MAP_LEN] {
    let mut rev = [NO_BYTE; CHAR_MAP_LEN];
    for (b, &c) in map.iter().enumerate() {
        let ci = c as u32 as usize;
        debug_assert!(ci < CHAR_MAP_LEN, "mapped char {c:?} exceeds table");
        rev[ci] = b as u16;
    }
    rev
}

/// A tokenizer loaded from GGUF metadata. Standalone (owns its vocab), so the
/// [`GgufFile`] can be dropped after [`Tokenizer::from_gguf`].
pub struct Tokenizer {
    /// BPE-searchable vocab: NORMAL token string -> id.
    vocab: HashMap<String, i32>,
    /// Merge rank: the literal GGUF merges entry `"first second"` -> rank.
    ranks: HashMap<String, u32>,
    /// Literal added tokens (CONTROL + USER_DEFINED), sorted longest-first.
    added: Vec<(String, i32)>,
    /// Every token string by id (NORMAL + added + unused), for decode.
    tokens: Vec<String>,
    split_re: Regex,
    byte_to_char: [char; 256],
    char_to_byte: [u16; CHAR_MAP_LEN],
    bos_id: Option<i32>,
    eos_id: Option<i32>,
    pad_id: Option<i32>,
    /// Model-supplied Jinja chat template (GGUF `tokenizer.chat_template`), if present.
    chat_template: Option<String>,
}

impl Tokenizer {
    /// Open one or more GGUF parts and build the tokenizer from the first part's
    /// metadata. Convenience wrapper over [`Tokenizer::from_gguf`].
    pub fn open<P: AsRef<Path>>(paths: &[P]) -> Result<Self> {
        let f = GgufFile::open(paths)?;
        Self::from_gguf(&f)
    }

    /// Build the tokenizer from an already-open [`GgufFile`]. Only tokenizer
    /// metadata is read; tensor data is untouched.
    pub fn from_gguf(f: &GgufFile) -> Result<Self> {
        let tokens_arr = f
            .meta_array("tokenizer.ggml.tokens")
            .ok_or(TokError::MissingMeta("tokenizer.ggml.tokens"))?;
        let types_arr = f
            .meta_array("tokenizer.ggml.token_type")
            .ok_or(TokError::MissingMeta("tokenizer.ggml.token_type"))?;
        if tokens_arr.len() != types_arr.len() {
            return Err(TokError::VocabTypeMismatch {
                tokens: tokens_arr.len(),
                types: types_arr.len(),
            });
        }

        let tokens: Vec<String> = tokens_arr
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();

        let mut vocab: HashMap<String, i32> = HashMap::with_capacity(tokens_arr.len());
        let mut added: Vec<(String, i32)> = Vec::new();
        for (id, (tok, ty)) in tokens.iter().zip(types_arr.iter()).enumerate() {
            match ty.as_i64().unwrap_or(i64::MIN) {
                TYPE_NORMAL => {
                    vocab.insert(tok.clone(), id as i32);
                }
                TYPE_CONTROL | TYPE_USER_DEFINED => added.push((tok.clone(), id as i32)),
                // TYPE_UNUSED (pad placeholders) and TYPE_BYTE: not BPE-searchable,
                // not literal-matched.
                _ => {}
            }
        }
        // Longest first so the first `starts_with` hit at a position is the longest.
        added.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        let merges = f
            .meta_array("tokenizer.ggml.merges")
            .ok_or(TokError::MissingMeta("tokenizer.ggml.merges"))?;
        let mut ranks: HashMap<String, u32> = HashMap::with_capacity(merges.len());
        for (rank, m) in merges.iter().enumerate() {
            if let Some(s) = m.as_str() {
                ranks.insert(s.to_string(), rank as u32);
            }
        }

        let bos_id = f.meta_u64("tokenizer.ggml.bos_token_id").map(|v| v as i32);
        let eos_id = f.meta_u64("tokenizer.ggml.eos_token_id").map(|v| v as i32);
        let pad_id = f.meta_u64("tokenizer.ggml.padding_token_id").map(|v| v as i32);
        let chat_template = f.meta_str("tokenizer.chat_template").map(str::to_owned);

        let split_re = Regex::new(SPLIT_PATTERN)?;
        let byte_to_char = byte_to_unicode();
        let char_to_byte = build_rev(&byte_to_char);

        Ok(Self {
            vocab,
            ranks,
            added,
            tokens,
            split_re,
            byte_to_char,
            char_to_byte,
            bos_id,
            eos_id,
            pad_id,
            chat_template,
        })
    }

    /// Tokenize `text` (no BOS/EOS added; the caller controls those).
    pub fn encode(&self, text: &str) -> Result<Vec<i32>> {
        let norm: String = text.nfc().collect();
        let mut out: Vec<i32> = Vec::new();
        let n = norm.len();
        let mut text_start = 0usize;
        let mut i = 0usize;

        while i < n {
            // Longest literal added-token match at this position, if any.
            let rest = &norm[i..];
            let mut hit: Option<(&str, i32)> = None;
            for (tok, id) in &self.added {
                if rest.starts_with(tok.as_str()) {
                    hit = Some((tok, *id));
                    break;
                }
            }
            match hit {
                Some((tok, id)) => {
                    if i > text_start {
                        self.encode_text(&norm[text_start..i], &mut out)?;
                    }
                    out.push(id);
                    i += tok.len();
                    text_start = i;
                }
                None => {
                    i += norm[i..].chars().next().map_or(1, |c| c.len_utf8());
                }
            }
        }
        if text_start < n {
            self.encode_text(&norm[text_start..], &mut out)?;
        }
        Ok(out)
    }

    /// Regex-split a text span into fragments and BPE each one.
    fn encode_text(&self, s: &str, out: &mut Vec<i32>) -> Result<()> {
        for cap in self.split_re.captures_iter(s) {
            let cap = cap?;
            if let Some(m) = cap.get(0) {
                out.extend(self.bpe(m.as_str())?);
            }
        }
        Ok(())
    }

    /// BPE a single fragment: bytes -> mapped chars -> lowest-rank-pair merges.
    fn bpe(&self, fragment: &str) -> Result<Vec<i32>> {
        let mut symbols: Vec<String> = fragment
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_char[b as usize].to_string())
            .collect();
        if symbols.len() <= 1 {
            return symbols.iter().map(|s| self.lookup(s)).collect();
        }

        // Reusable key buffer: pair lookups are "first second".
        let mut key = String::with_capacity(64);
        loop {
            let mut best_rank = u32::MAX;
            let mut best_pos = usize::MAX;
            for i in 0..symbols.len() - 1 {
                key.clear();
                key.push_str(&symbols[i]);
                key.push(' ');
                key.push_str(&symbols[i + 1]);
                if let Some(&r) = self.ranks.get(key.as_str()) {
                    if r < best_rank {
                        best_rank = r;
                        best_pos = i;
                    }
                }
            }
            if best_pos == usize::MAX {
                break; // no mergeable pair left
            }

            let first = symbols[best_pos].clone();
            let second = symbols[best_pos + 1].clone();
            let merged = format!("{first}{second}");

            // Merge *all* occurrences of this pair, left to right (GPT-2 semantics).
            let mut next: Vec<String> = Vec::with_capacity(symbols.len());
            let mut i = 0;
            while i < symbols.len() {
                if i + 1 < symbols.len() && symbols[i] == first && symbols[i + 1] == second {
                    next.push(merged.clone());
                    i += 2;
                } else {
                    next.push(symbols[i].clone());
                    i += 1;
                }
            }
            symbols = next;
            if symbols.len() == 1 {
                break;
            }
        }

        symbols.iter().map(|s| self.lookup(s)).collect()
    }

    fn lookup(&self, s: &str) -> Result<i32> {
        self.vocab
            .get(s)
            .copied()
            .ok_or_else(|| TokError::SymbolNotInVocab(s.to_string()))
    }

    /// Decode token ids back to text (reverse byte map + UTF-8, lossy on bad bytes).
    pub fn decode(&self, ids: &[i32]) -> String {
        String::from_utf8_lossy(&self.decode_bytes(ids)).into_owned()
    }

    /// Decode token ids to their raw byte sequence (no UTF-8 validation).
    ///
    /// This is the byte-level view behind [`Tokenizer::decode`]; streaming
    /// consumers use it to buffer partial multi-byte characters across tokens
    /// and only emit complete UTF-8.
    pub fn decode_bytes(&self, ids: &[i32]) -> Vec<u8> {
        let mut bytes: Vec<u8> = Vec::new();
        for &id in ids {
            if id < 0 {
                continue;
            }
            if let Some(s) = self.tokens.get(id as usize) {
                for c in s.chars() {
                    let cu = c as u32;
                    if (cu as usize) < CHAR_MAP_LEN {
                        let b = self.char_to_byte[cu as usize];
                        if b != NO_BYTE {
                            bytes.push(b as u8);
                            continue;
                        }
                    }
                    // Not a byte-level char (cannot happen for a valid byte-level
                    // vocab); keep it visible rather than dropping it.
                    let mut buf = [0u8; 4];
                    bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                }
            }
        }
        bytes
    }

    /// The raw vocab string for a token id (mapped form for NORMAL tokens,
    /// literal for added tokens). `None` for out-of-range ids.
    pub fn token_to_string(&self, id: i32) -> Option<&str> {
        if id < 0 {
            return None;
        }
        self.tokens.get(id as usize).map(|s| s.as_str())
    }

    pub fn n_vocab(&self) -> usize {
        self.tokens.len()
    }
    pub fn bos(&self) -> Option<i32> {
        self.bos_id
    }
    pub fn eos(&self) -> Option<i32> {
        self.eos_id
    }
    pub fn pad(&self) -> Option<i32> {
        self.pad_id
    }

    /// The model-supplied Jinja chat template (GGUF `tokenizer.chat_template`),
    /// if the export included one.
    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn byte_to_unicode_table() {
        let m = byte_to_unicode();
        assert_eq!(m[0x00], '\u{100}'); // first non-self-mapped byte -> Ā
        assert_eq!(m[0x0a], '\u{10a}'); // newline -> Ċ
        assert_eq!(m[0x20], '\u{120}'); // space -> Ġ
        assert_eq!(m[0x21], '!'); // self-mapped
        assert_eq!(m[0x7e], '~'); // self-mapped
        assert_eq!(m[0xc3], '\u{c3}'); // self-mapped (174..=255)
        assert_eq!(m[0xff], '\u{ff}'); // self-mapped
    }

    #[test]
    fn rev_map_inverts_byte_map() {
        let m = byte_to_unicode();
        let rev = build_rev(&m);
        for b in 0u16..256 {
            let c = m[b as usize];
            assert_eq!(rev[c as u32 as usize], b, "byte {b} <-> char {c:?}");
        }
    }
}