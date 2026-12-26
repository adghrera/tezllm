//! Differential-fuzz harness: read a JSON array of strings on stdin, write
//! `[{"input": ..., "ids": [...]}, ...]` on stdout. Used by the Python fuzz
//! script to compare this encoder against the HF `tokenizers` oracle.
//!
//! cargo run -p tezllm-tokenizer --example fuzz_encode -- <model.gguf> < inputs.json

use std::io::Read;
use tezllm_tokenizer::Tokenizer;

fn main() {
    let model = std::env::args()
        .nth(1)
        .expect("usage: fuzz_encode <model.gguf>  (JSON array of strings on stdin)");
    let tok = Tokenizer::open(&[model]).expect("load tokenizer");

    let mut buf = String::new();
    std::io::stdin().read_to_string(&mut buf).expect("read stdin");
    let inputs: Vec<String> = serde_json::from_str(&buf).expect("parse input JSON array");

    let mut out: Vec<serde_json::Value> = Vec::with_capacity(inputs.len());
    for s in &inputs {
        let ids = tok.encode(s).unwrap_or_else(|e| {
            eprintln!("encode error for {s:?}: {e}");
            Vec::new()
        });
        out.push(serde_json::json!({ "input": s, "ids": ids }));
    }
    serde_json::to_writer(std::io::stdout().lock(), &out).expect("write stdout");
}