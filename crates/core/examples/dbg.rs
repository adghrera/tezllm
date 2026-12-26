//! Debug utility: audit the weight-data path and prompt tokenization on a real
//! model, without touching the GPU.
//!
//! Run: `cargo run -p tezllm-core --example dbg -- <model.gguf>`

use std::path::Path;

use tezllm_hip::refcpu;

fn dtype_code(t: tezllm_gguf::GGUFType) -> i32 {
    use tezllm_gguf::GGUFType as G;
    match t {
        G::F32 => refcpu::F32,
        G::F16 => refcpu::F16,
        G::BF16 => refcpu::BF16,
        G::Q4_0 => refcpu::Q4_0,
        G::Q8_0 => refcpu::Q8_0,
        G::Q4_K => refcpu::Q4_K,
        G::Q6_K => refcpu::Q6_K,
        _ => panic!("unsupported dtype {t:?}"),
    }
}

fn stats(label: &str, vals: &[f32]) {
    let mut nan = 0usize;
    let mut inf = 0usize;
    let (mut mn, mut mx, mut sum) = (f32::INFINITY, f32::NEG_INFINITY, 0.0f64);
    for &v in vals {
        if v.is_nan() {
            nan += 1;
        } else if v.is_infinite() {
            inf += 1;
        } else {
            mn = mn.min(v);
            mx = mx.max(v);
            sum += v as f64;
        }
    }
    let mean = if vals.is_empty() { 0.0 } else { sum / vals.len() as f64 };
    println!(
        "  {label}: n={} min={mn:.4} max={mx:.4} mean={mean:.5} nan={nan} inf={inf}",
        vals.len()
    );
}

fn main() {
    let path = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf".into());
    println!("== {path} ==");
    let gguf = tezllm_gguf::GgufFile::open(&[Path::new(&path)]).expect("open gguf");

    // ---- 1) quantized weight rows: dequant stats must look like real weights.
    println!("\n-- quantized tensors (dequant of row 0 and a middle row) --");
    for name in [
        "token_embd.weight",
        "blk.0.attn_q.weight",
        "blk.0.attn_k.weight",
        "blk.0.attn_v.weight",
        "blk.0.attn_output.weight",
        "blk.0.ffn_gate.weight",
        "blk.0.ffn_up.weight",
        "blk.0.ffn_down.weight",
        "blk.35.attn_q.weight",
        "blk.35.ffn_down.weight",
    ] {
        let t = gguf.require_tensor(name).expect(name);
        let bytes = gguf.tensor_data(t).expect("data");
        let (rows, cols) = t.rows_cols().expect("rows_cols");
        let dt = dtype_code(t.dtype);
        let rb = refcpu::row_bytes(dt, cols as usize).expect("row_bytes");
        println!(
            "{name}: shape=({rows},{cols}) dtype={:?} row_bytes={rb} data_len={} (expect {})",
            t.dtype,
            bytes.len(),
            rows as usize * rb
        );
        assert_eq!(bytes.len(), rows as usize * rb, "data length mismatch for {name}");
        let row0 = refcpu::dequant_row(dt, &bytes[0..rb], cols as usize);
        stats("row0", &row0);
        if rows > 100 {
            let r = rows as usize / 2;
            let row = refcpu::dequant_row(dt, &bytes[r * rb..(r + 1) * rb], cols as usize);
            stats(&format!("row{r}"), &row);
        }
        println!("  first8: {:?}", &row0[..8.min(row0.len())]);
    }

    // ---- 2) F32 norm weights: should be ~1-ish, all finite.
    println!("\n-- norm tensors (F32) --");
    for name in [
        "blk.0.attn_norm.weight",
        "blk.0.attn_q_norm.weight",
        "blk.0.attn_k_norm.weight",
        "blk.0.ffn_norm.weight",
        "output_norm.weight",
    ] {
        let t = gguf.require_tensor(name).expect(name);
        let bytes = gguf.tensor_data(t).expect("data");
        let vals: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        stats(name, &vals);
        println!("  first8: {:?}", &vals[..8.min(vals.len())]);
    }

    // ---- 3) tokenization of the rendered chat prompt.
    println!("\n-- prompt tokenization --");
    let tok = tezllm_tokenizer::Tokenizer::from_gguf(&gguf).expect("tokenizer");
    let prompt = tezllm_core::chat::qwen3_chat_prompt(None, "The capital of France is");
    println!("rendered: {prompt:?}");
    let ids = tok.encode(&prompt).expect("encode");
    println!("ids ({}): {ids:?}", ids.len());
    for &id in &ids {
        println!("  {id:>7} -> {:?}", tok.token_to_string(id));
    }
    let dec = tok.decode(&ids);
    println!("decode round-trip identical: {}", dec == prompt);

    // ---- 4) sanity: single-token encoding of special tokens.
    println!("\n-- special token round-trips --");
    for s in [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
    ] {
        let id = tok.encode(s).expect("encode special");
        println!("{s:?} -> {id:?} -> {:?}", tok.decode(&id));
    }
    println!("\nbos={:?} eos={:?} pad={:?} n_vocab={}", tok.bos(), tok.eos(), tok.pad(), tok.n_vocab());
}