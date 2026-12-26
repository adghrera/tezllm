//! Dump GGUF metadata + tensor table — the empirical workhorse for bring-up.
//!
//! cargo run -p tezllm-gguf --example dump -- <model.gguf [part2.gguf ...]>

use std::path::PathBuf;
use tezllm_gguf::{strings, GgufFile, GgufValue};

fn main() {
    let args: Vec<PathBuf> = std::env::args().skip(1).map(PathBuf::from).collect();
    assert!(!args.is_empty(), "usage: dump <model.gguf [more parts...]>");

    let f = GgufFile::open(&args).expect("failed to open GGUF");

    println!("== parts: {} | alignment: {} | arch: {:?}", f.n_parts(), f.alignment, f.architecture());
    println!("== total tensor bytes: {:.2} GiB", f.total_tensor_bytes() as f64 / (1u64 << 30) as f64);

    println!("\n== metadata ==");
    let mut keys: Vec<&String> = f.metadata.keys().collect();
    keys.sort();
    for k in keys {
        let v = &f.metadata[k];
        match v {
            GgufValue::Array(a) => {
                let elem = a.first().map(|x| x.type_name()).unwrap_or("?");
                println!("{k:<58} array<{elem}> len={}", a.len());
            }
            GgufValue::Str(s) if s.len() > 120 => {
                println!("{k:<58} str<{} bytes> {:?}", s.len(), &s[..60.min(s.len())]);
            }
            other => println!("{k:<58} {other:?}"),
        }
    }

    println!("\n== tokenizer ==");
    if let Some(pre) = f.meta_str("tokenizer.ggml.pre") {
        println!("pre: {pre}");
    }
    if let Some(model) = f.meta_str("tokenizer.ggml.model") {
        println!("model: {model}");
    }
    if let Some(v) = f.meta_array("tokenizer.ggml.tokens") {
        let strs: Vec<&str> = strings(v).take(12).collect();
        println!("vocab len={} first12={:?}", v.len(), strs);
        // look for byte-level symbols (U+0100..U+017F) vs raw unicode
        let all: Vec<&str> = strings(v).collect();
        let byte_syms = all.iter().filter(|s| s.chars().any(|c| ('\u{100}'..='\u{17f}').contains(&c))).count();
        println!("vocab entries containing byte-symbols: {byte_syms} / {}", all.len());
        let sp = all.iter().filter(|s| s.starts_with(' ')).count();
        println!("vocab entries starting with raw space: {sp}");
    }
    if let Some(v) = f.meta_array("tokenizer.ggml.merges") {
        let first: Vec<&str> = strings(v).take(5).collect();
        println!("merges len={} first5={:?}", v.len(), first);
    }
    if let Some(v) = f.meta_array("tokenizer.ggml.added_tokens") {
        println!("added_tokens len={}", v.len());
        for a in v.iter().take(8) {
            println!("  {a:?}");
        }
    }
    if let Some(t) = f.meta_str("tokenizer.chat_template") {
        println!("chat_template: {} bytes", t.len());
    }

    println!("\n== tensors (first 16) ==");
    for t in f.tensors.iter().take(16) {
        println!(
            "{:<44} shape={:?} dtype={:<6} part={} off={:#x} nbytes={}",
            t.name,
            t.shape,
            t.dtype.name(),
            t.part,
            t.offset,
            t.nbytes().unwrap_or(0)
        );
    }

    println!("\n== key tensors ==");
    for name in [
        "token_embd.weight",
        "output.weight",
        "output_norm.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_q.norm.weight",
        "blk.0.attn_k.weight",
        "blk.0.ffn_gate.weight",
        "blk.35.ffn_down.weight",
    ] {
        if let Some(t) = f.tensor(name) {
            println!(
                "{name:<32} shape={:?} dims(file)={:?} dtype={} nbytes={}",
                t.shape,
                t.dims,
                t.dtype.name(),
                t.nbytes().unwrap_or(0)
            );
        } else {
            println!("{name:<32} <absent>");
        }
    }

    // Sanity: cross-check embedding dims against metadata.
    if let (Some(t), Some(embd)) = (f.tensor("token_embd.weight"), f.meta_u64("qwen3.embedding_length")) {
        println!("\nembedding_length meta = {embd}; token_embd shape = {:?}", t.shape);
    }
}