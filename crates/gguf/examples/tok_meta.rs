//! Inspect GGUF tokenizer metadata in detail: token_type breakdown, added-token
//! id ranges, merges format, special ids.
//!
//! cargo run -p tezllm-gguf --example tok_meta -- <model.gguf>

use std::collections::BTreeMap;
use tezllm_gguf::{strings, GgufFile, GgufValue};

fn type_str(v: &GgufValue) -> i64 {
    v.as_i64().unwrap_or(i64::MIN)
}

fn main() {
    let args: Vec<std::path::PathBuf> = std::env::args().skip(1).map(Into::into).collect();
    assert!(!args.is_empty(), "usage: tok_meta <model.gguf>");
    let f = GgufFile::open(&args).expect("open gguf");

    let tokens = f.meta_array("tokenizer.ggml.tokens").expect("tokens");
    let types = f.meta_array("tokenizer.ggml.token_type").expect("token_type");
    assert_eq!(tokens.len(), types.len(), "tokens/token_type length mismatch");

    // Count token_type values and track id ranges per type.
    let mut counts: BTreeMap<i64, usize> = BTreeMap::new();
    let mut range: BTreeMap<i64, (usize, usize)> = BTreeMap::new();
    for (id, t) in types.iter().enumerate() {
        let tv = type_str(t);
        *counts.entry(tv).or_default() += 1;
        let e = range.entry(tv).or_insert((id, id));
        e.0 = e.0.min(id);
        e.1 = e.1.max(id);
    }
    println!("== token_type counts ==");
    for (tv, n) in &counts {
        let (lo, hi) = range[tv];
        println!("  type {tv:>2}: count={n:<7} ids {lo}..{hi}");
    }

    // Show sample tokens per type.
    println!("\n== samples per type ==");
    for tv in counts.keys() {
        let first: Vec<(usize, String)> = types
            .iter()
            .enumerate()
            .filter(|(_, t)| type_str(t) == *tv)
            .take(4)
            .map(|(i, _)| (i, tokens[i].as_str().unwrap_or("?").to_string()))
            .collect();
        let last: Vec<(usize, String)> = types
            .iter()
            .enumerate()
            .filter(|(_, t)| type_str(t) == *tv)
            .rev()
            .take(3)
            .map(|(i, _)| (i, tokens[i].as_str().unwrap_or("?").to_string()))
            .collect();
        println!("  type {tv}: first={first:?}");
        println!("           last ={last:?}");
    }

    // Special ids.
    println!("\n== special ids ==");
    for key in [
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.padding_token_id",
        "tokenizer.ggml.unk_token_id",
        "tokenizer.ggml.add_bos_token",
        "tokenizer.ggml.add_eos_token",
        "tokenizer.ggml.remove_extra_whitespaces",
    ] {
        match f.metadata.get(key) {
            Some(v) => println!("  {key} = {v:?}"),
            None => println!("  {key} = <absent>"),
        }
    }
    for key in ["tokenizer.ggml.eos_token_id", "tokenizer.ggml.padding_token_id"] {
        if let Some(id) = f.meta_u64(key) {
            if let Some(s) = tokens.get(id as usize).and_then(|v| v.as_str()) {
                println!("  {key} -> token[{id}] = {s:?}");
            }
        }
    }

    // Merges format: confirm every entry is exactly two non-empty space-separated parts.
    println!("\n== merges ==");
    if let Some(m) = f.meta_array("tokenizer.ggml.merges") {
        let first: Vec<&str> = strings(m).take(6).collect();
        println!("  len={} first={first:?}", m.len());
        let mut two_part = 0;
        let mut weird = 0;
        let mut weird_examples: Vec<String> = Vec::new();
        for v in m {
            if let Some(s) = v.as_str() {
                let parts: Vec<&str> = s.split(' ').collect();
                if parts.len() == 2 && !parts[0].is_empty() && !parts[1].is_empty() {
                    two_part += 1;
                } else {
                    weird += 1;
                    if weird_examples.len() < 5 {
                        weird_examples.push(s.to_string());
                    }
                }
            }
        }
        println!("  two-part(space-separated)={two_part} weird={weird}");
        if !weird_examples.is_empty() {
            println!("  weird examples: {weird_examples:?}");
        }
    }

    // Cross-check the added-token region against tokenizer.json (ids 151643..=151668).
    println!("\n== added-token region (ids 151643..151668) ==");
    for id in 151643..=151668usize {
        if let Some(t) = tokens.get(id) {
            let tv = types.get(id).map(type_str).unwrap_or(-99);
            println!("  id={id} type={tv} tok={:?}", t.as_str().unwrap_or("?"));
        }
    }

    // Verify the first vocab entries are the byte-level single chars.
    println!("\n== first 16 vocab entries ==");
    for (id, t) in strings(tokens).take(16).enumerate() {
        println!("  id={id} {t:?}");
    }
}