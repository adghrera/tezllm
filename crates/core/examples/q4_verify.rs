//! Qwen4 (`qwen4exp`) CPU forward-pass verification against the llama.cpp
//! oracle dumps.
//!
//! Runs the tezllm reference forward pass over a prompt and compares every
//! intermediate it dumps (tok_embd, hc_init, per-layer attn_in / block_out /
//! hc_mid / ffn_in / ffn_out / l_last, head_mix_out, logits) against the
//! matching `q4dump/*.bin` file produced by `qwen4_dump`.
//!
//!   cargo run -p tezllm-core --release --example q4_verify -- \
//!     <part1.gguf> <part2.gguf> [/tmp/opencode/q4_dumps] ["prompt"]
//!
//! Layout note: every dump is accumulated token-major (one token's flat block
//! appended per `forward_token` call), which is exactly ggml's column-major
//! `[dim, n_tokens]` byte order, so a flat element-wise compare is valid.

use std::path::Path;

use tezllm_core::qwen4::weights::Qwen4Weights;
use tezllm_core::qwen4::{DumpSink, Qwen4Forward, Qwen4State};
use tezllm_core::Qwen4Config;

fn read_f32s(path: &Path) -> Option<Vec<f32>> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() % 4 != 0 {
        return None;
    }
    Some(
        bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    )
}

/// Cosine similarity + max abs / max rel error between two equal-length f32 vecs.
fn compare(mine: &[f32], oracle: &[f32]) -> (f64, f64, f64) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut max_rel = 0.0f64;
    for i in 0..mine.len() {
        let a = mine[i] as f64;
        let b = oracle[i] as f64;
        dot += a * b;
        na += a * a;
        nb += b * b;
        let ae = (a - b).abs();
        max_abs = max_abs.max(ae);
        max_rel = max_rel.max(ae / b.abs().max(1e-6));
    }
    let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
    (cos, max_abs, max_rel)
}

fn argmax(v: &[f32]) -> (usize, f32) {
    let mut best = 0;
    let mut bv = v[0];
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    (best, bv)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let root = "/home/u/git/tezllm";
    let (p1, p2) = if args.len() >= 2 {
        (args[0].clone(), args[1].clone())
    } else {
        (
            format!("{root}/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"),
            format!("{root}/models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"),
        )
    };
    let dump_dir = if args.len() >= 3 {
        args[2].clone()
    } else {
        "/tmp/opencode/q4_dumps".to_string()
    };
    let prompt = if args.len() >= 4 {
        args[3].clone()
    } else {
        "The capital of France is".to_string()
    };

    let f = tezllm_gguf::GgufFile::open(&[p1.as_str(), p2.as_str()]).expect("open gguf");
    let cfg = Qwen4Config::from_gguf(&f).expect("config");
    let n_trunk = cfg.n_layer - cfg.nextn_predict_layers;
    println!(
        "n_layer={} nextn_predict={} n_trunk={} (full-attn in trunk: {})",
        cfg.n_layer,
        cfg.nextn_predict_layers,
        n_trunk,
        (0..n_trunk).filter(|&i| cfg.is_full_attn(i)).count()
    );

    let tok = tezllm_tokenizer::Tokenizer::from_gguf(&f).expect("tokenizer");
    let tokens = tok.encode(&prompt).expect("encode");
    println!("prompt {:?} -> {} tokens: {:?}", prompt, tokens.len(), tokens);
    assert!(!tokens.is_empty(), "empty tokenization");

    println!("loading weights (host copy of ~34 GiB)...");
    let t0 = std::time::Instant::now();
    let w = Qwen4Weights::load(&f, n_trunk).expect("weights");
    println!("weights loaded in {:.1}s", t0.elapsed().as_secs_f64());

    let mut fwd = Qwen4Forward::new(w, cfg.clone(), n_trunk).expect("forward");
    let mut state = Qwen4State::new(&fwd.cfg, 64, n_trunk);
    let mut dump = DumpSink::new();

    let mut last_logits: Vec<f32> = Vec::new();
    for (i, &t) in tokens.iter().enumerate() {
        let t0 = std::time::Instant::now();
        let logits = fwd
            .forward_token(t as usize, &mut state, &mut dump)
            .unwrap_or_else(|e| panic!("forward_token {i}: {e}"));
        let (id, val) = argmax(&logits);
        println!(
            "tok {i} (id {t:>6}): {:.2}s  argmax=#{id} ({val:.4})",
            t0.elapsed().as_secs_f64()
        );
        last_logits = logits;
    }

    // --- top-1 next-token check ------------------------------------------------
    let (top_id, top_val) = argmax(&last_logits);
    println!("\nnext-token after prompt: #{} ({top_val:.4})  [oracle top-1 = #11751 'Paris']", top_id);

    // --- per-dump comparison against the oracle --------------------------------
    let dump_path = Path::new(&dump_dir);
    let mut names: Vec<&String> = dump.data.keys().collect();
    names.sort();
    let mut worst_cos = 1.0f64;
    let mut worst_name = String::new();
    let mut n_cmp = 0;
    let mut n_skip = 0;
    for name in names {
        let mine = &dump.data[name];
        let file = dump_path.join(format!("q4dump_{}.bin", name));
        // The oracle's moe_topk dump is a truncated view: the dumper memcpy'd
        // the first n_tok*8 i32 of the [256, n_tok] argsort buffer (1024-byte
        // token stride), so it only holds tok0's top-40 — not a per-token
        // top-8. The valid per-token reference is the top-8 implied by the
        // oracle's complete moe_probs dump.
        if name.ends_with(".moe_topk") {
            let probs_file = dump_path.join(format!("q4dump_{}.moe_probs.bin", &name[..name.len() - ".moe_topk".len()]));
            match read_f32s(&probs_file) {
                Some(probs) => {
                    let n_expert = 256usize;
                    let n_used = 8usize;
                    let n_tok = mine.len() / n_used;
                    assert_eq!(probs.len(), n_tok * n_expert, "moe_probs length mismatch for {name}");
                    let mut n_exact = 0usize;
                    let mut n_set = 0usize;
                    for t in 0..n_tok {
                        let col = &probs[t * n_expert..(t + 1) * n_expert];
                        let mut order: Vec<usize> = (0..n_expert).collect();
                        order.sort_by(|&a, &b| col[b].partial_cmp(&col[a]).unwrap_or(std::cmp::Ordering::Equal));
                        let mut o_top: Vec<i32> = order[..n_used].iter().map(|&x| x as i32).collect();
                        let mut m_top: Vec<i32> = mine[t * n_used..(t + 1) * n_used].iter().map(|&x| x as i32).collect();
                        n_exact += m_top.iter().zip(o_top.iter()).filter(|(&a, &b)| a == b).count();
                        o_top.sort_unstable();
                        m_top.sort_unstable();
                        n_set += m_top.iter().zip(o_top.iter()).filter(|(&a, &b)| a == b).count();
                    }
                    println!(
                        "{name:<18} expert-id vs oracle-probs top-8: exact {}/{} ({:.1}%)  set {}/{} ({:.1}%)",
                        n_exact,
                        n_tok * n_used,
                        100.0 * n_exact as f64 / (n_tok * n_used) as f64,
                        n_set,
                        n_tok * n_used,
                        100.0 * n_set as f64 / (n_tok * n_used) as f64
                    );
                    n_cmp += 1;
                    continue;
                }
                None => {
                    n_skip += 1;
                    continue;
                }
            }
        }
        let oracle = match read_f32s(&file) {
            Some(o) => o,
            None => {
                n_skip += 1;
                continue;
            }
        };
        if oracle.len() != mine.len() {
            println!("{name:<18} LENGTH MISMATCH mine={} oracle={}", mine.len(), oracle.len());
            continue;
        }
        let (cos, mae, mre) = compare(mine, &oracle);
        n_cmp += 1;
        if cos < worst_cos {
            worst_cos = cos;
            worst_name = name.to_string();
        }
        // Only print the interesting ones + anything that diverges.
        let flag = if cos < 0.999 { "  <-- DIVERGED" } else { "" };
        if name.contains(".attn_in") || name.ends_with("tok_embd") || name.ends_with("hc_init")
            || name.ends_with("logits") || name.ends_with("head_mix_out") || name.contains(".ple_")
            || cos < 0.9999
        {
            println!(
                "{name:<18} cos={cos:.6} max_abs={mae:.2e} max_rel={mre:.2e}{flag}"
            );
        }
    }
    println!(
        "\ncompared {n_cmp} dumps (skipped {n_skip} with no oracle file); worst cosine {worst_cos:.6} at {worst_name}"
    );
}