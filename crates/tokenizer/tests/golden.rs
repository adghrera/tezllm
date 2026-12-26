//! Validate the Rust tokenizer against HF `tokenizers` 1.0.1 golden output
//! (`golden_qwen3.json`, generated from the Qwen3 tokenizer.json oracle).
//!
//! Skipped gracefully when the GGUF model is not present (e.g. CI).

use std::path::Path;
use tezllm_tokenizer::Tokenizer;

const GOLDEN: &str = include_str!("golden_qwen3.json");

fn model_path() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
}

fn load() -> Option<Tokenizer> {
    let path = model_path();
    if !path.exists() {
        eprintln!("SKIP: model not found at {}", path.display());
        return None;
    }
    Some(Tokenizer::open(&[path]).expect("tokenizer load"))
}

#[test]
fn encode_matches_oracle() {
    let Some(tok) = load() else { return };
    let golden: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(GOLDEN).expect("parse golden");

    let mut n = 0;
    for (input, exp) in &golden {
        let exp_ids: Vec<i32> = exp["ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        let got = tok
            .encode(input)
            .unwrap_or_else(|e| panic!("encode({input:?}): {e}"));
        assert_eq!(got, exp_ids, "ids mismatch for input {:?}", input);

        let exp_toks: Vec<&str> = exp["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        let got_toks: Vec<&str> = got
            .iter()
            .map(|&id| tok.token_to_string(id).unwrap_or("<missing>"))
            .collect();
        assert_eq!(got_toks, exp_toks, "tokens mismatch for input {:?}", input);
        n += 1;
    }
    eprintln!("verified {n} golden cases");
    assert!(n > 0, "no golden cases loaded");
}

#[test]
fn decode_roundtrips_nfc_text() {
    let Some(tok) = load() else { return };
    // For NFC text with no added tokens, decode(encode(s)) == s.
    for s in [
        "hello world",
        "the quick brown fox",
        "你好，世界！",
        "3.14",
        "don't",
        "function\tdefine(value) -> Result<(), Error> { return Ok(value); }",
        "Hello 🌍 world",
    ] {
        let ids = tok.encode(s).unwrap();
        assert_eq!(tok.decode(&ids), s, "roundtrip failed for {:?}", s);
    }
}

#[test]
fn all_bytes_are_representable() {
    let Some(tok) = load() else { return };
    // Every single byte must encode+decode losslessly (byte-level coverage).
    for b in 0u32..256 {
        let ch = char::from_u32(b).unwrap(); // valid for b < 0xD800
        // Build a string containing just this byte via its UTF-8 encoding only if
        // it's a valid scalar; skip surrogate range (never valid in a String).
        if (0xD800..0xE000).contains(&b) {
            continue;
        }
        let s = ch.to_string();
        let ids = tok.encode(&s).unwrap_or_else(|e| panic!("encode byte {b}: {e}"));
        assert_eq!(tok.decode(&ids), s, "byte {b} roundtrip failed");
    }
}