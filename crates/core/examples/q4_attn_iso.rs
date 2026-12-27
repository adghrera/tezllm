//! Attention isolation experiment.
//!
//! Feeds the ORACLE's own `attn_in` and KV cache (from its `k_rope`/`v` dumps)
//! into tezllm's `attn_layer` and compares the result against the oracle's
//! `block_out` (and the per-stage dumps q_normed / k_normed / q_rope / k_rope /
//! v / attn_pregate / attn_gated).
//!
//! If every attention layer reproduces the oracle at cos ≈ 1.0, the attention
//! math is correct and any end-to-end divergence is upstream noise amplification
//! (different f32 accumulation order vs ggml), not a structural bug.
//!
//!   cargo run -p tezllm-core --release --example q4_attn_iso -- \
//!     <part1.gguf> <part2.gguf> [/tmp/opencode/q4_dumps]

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

fn cos(mine: &[f32], oracle: &[f32]) -> (f64, f64) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_abs = 0.0f64;
    for i in 0..mine.len().min(oracle.len()) {
        let a = mine[i] as f64;
        let b = oracle[i] as f64;
        dot += a * b;
        na += a * a;
        nb += b * b;
        max_abs = max_abs.max((a - b).abs());
    }
    (dot / (na.sqrt() * nb.sqrt()).max(1e-12), max_abs)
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
    let dump_dir = Path::new(if args.len() >= 3 { args[2].as_str() } else { "/tmp/opencode/q4_dumps" });

    let f = tezllm_gguf::GgufFile::open(&[p1.as_str(), p2.as_str()]).expect("open gguf");
    let cfg = Qwen4Config::from_gguf(&f).expect("config");
    let n_trunk = cfg.n_layer - cfg.nextn_predict_layers;

    println!("loading weights...");
    let w = Qwen4Weights::load(&f, n_trunk).expect("weights");
    let mut fwd = Qwen4Forward::new(w, cfg.clone(), n_trunk).expect("forward");
    let mut state = Qwen4State::new(&fwd.cfg, 64, n_trunk);

    let e = cfg.n_embd; // 2048
    let kv_dim = cfg.n_head_kv * cfg.head_dim; // 512

    let attn_layers: Vec<usize> = (0..n_trunk).filter(|&i| cfg.is_full_attn(i)).collect();
    println!("full-attn layers: {attn_layers:?}");

    // per-stage oracle dumps (token-major concatenated, like the .bin layout)
    let stages = ["q_normed", "k_normed", "q_rope", "k_rope", "v", "attn_pregate", "attn_gated"];

    let mut overall_worst = 1.0f64;
    for &il in &attn_layers {
        let get = |s: &str| read_f32s(&dump_dir.join(format!("q4dump_{il}.{s}.bin")));
        let attn_in = get("attn_in").unwrap_or_else(|| panic!("layer {il}: no attn_in dump"));
        let k_rope_o = get("k_rope").unwrap_or_else(|| panic!("layer {il}: no k_rope dump"));
        let v_o = get("v").unwrap_or_else(|| panic!("layer {il}: no v dump"));
        let block_out = get("block_out").unwrap_or_else(|| panic!("layer {il}: no block_out dump"));
        let oracle_stage: Vec<(&str, Vec<f32>)> =
            stages.iter().filter_map(|s| get(s).map(|v| (*s, v))).collect();

        let n_tok = attn_in.len() / e;
        assert_eq!(k_rope_o.len(), n_tok * kv_dim);
        assert_eq!(v_o.len(), n_tok * kv_dim);
        assert_eq!(block_out.len(), n_tok * e);

        let slot = fwd.kv_slot[il];
        assert_ne!(slot, usize::MAX, "layer {il} has no kv slot");

        let mut worst_tok = 1.0f64;
        let mut stage_worst: Vec<(&str, f64)> = stages.iter().map(|s| (*s, 1.0)).collect();

        for t in 0..n_tok {
            // prefill the KV cache at positions 0..t from the oracle
            for p in 0..t {
                state.k_cache[slot][p * kv_dim..(p + 1) * kv_dim]
                    .copy_from_slice(&k_rope_o[p * kv_dim..(p + 1) * kv_dim]);
                state.v_cache[slot][p * kv_dim..(p + 1) * kv_dim]
                    .copy_from_slice(&v_o[p * kv_dim..(p + 1) * kv_dim]);
            }

            let mut dump = DumpSink::new();
            let out = fwd
                .attn_layer(il, &attn_in[t * e..(t + 1) * e], &mut state, t, &mut dump)
                .unwrap_or_else(|er| panic!("layer {il} tok {t}: {er}"));

            let (c, mae) = cos(&out, &block_out[t * e..(t + 1) * e]);
            worst_tok = worst_tok.min(c);
            println!(
                "layer {il:>2} tok {t}: block_out cos={c:.6} max_abs={mae:.2e}"
            );

            for (s, o) in &oracle_stage {
                let per = o.len() / n_tok;
                let m = &dump.data[&format!("{il}.{s}")];
                assert_eq!(m.len(), per, "stage {s} length mismatch");
                let (c, _) = cos(m, &o[t * per..(t + 1) * per]);
                let entry = stage_worst.iter_mut().find(|(n, _)| *n == *s).unwrap();
                entry.1 = entry.1.min(c);
                if std::env::var("Q4_ISO_DETAIL").is_ok() && (*s == "q_rope" || *s == "k_rope") {
                    println!("    layer {il} tok {t}: {s} cos={c:.6}");
                }
                // Recover the oracle's rope table: from (qn[p], qn[p+32]) and
                // (rope[p], rope[p+32]) solve for (cos_p, sin_p).
                if std::env::var("Q4_ISO_TABLE").is_ok() && *s == "q_rope" && il == 3 && t >= 1 {
                    let qn = &oracle_stage.iter().find(|(n, _)| *n == "q_normed").unwrap().1;
                    let per_t = qn.len() / n_tok;
                    let qn_t = &qn[t * per_t..(t + 1) * per_t];
                    let rope_t = &o[t * per..(t + 1) * per];
                    let hd = 256usize;
                    // my table: theta = pos * (1e7)^(-2p/64)
                    let theta_scale = (1e7f32).powf(-2.0 / 64.0);
                    for h in 0..2 {
                        for p in 0..4 {
                            let a = qn_t[h * hd + p] as f64;
                            let b = qn_t[h * hd + p + 32] as f64;
                            let x = rope_t[h * hd + p] as f64;
                            let y = rope_t[h * hd + p + 32] as f64;
                            let det = a * a + b * b;
                            let cp = (a * x + b * y) / det;
                            let sp = (a * y - b * x) / det;
                            let theta_oracle = sp.atan2(cp);
                            let mut theta_mine = t as f32;
                            for _ in 0..p {
                                theta_mine *= theta_scale;
                            }
                            println!(
                                "    TABLE L{il} tok{t} h{h} pair{p}: oracle theta={theta_oracle:.6} (cos={cp:.6} sin={sp:.6})  mine theta={theta_mine:.6} (cos={:.6} sin={:.6})",
                                theta_mine.cos(),
                                theta_mine.sin()
                            );
                        }
                    }
                }
            }
        }

        let stage_str: Vec<String> = stage_worst
            .iter()
            .map(|(s, c)| format!("{s}={c:.6}"))
            .collect();
        println!(
            "layer {il:>2}: worst block_out cos={worst_tok:.6}   stages: {}",
            stage_str.join(" ")
        );
        overall_worst = overall_worst.min(worst_tok);
    }

    println!("\nOVERALL worst block_out cos = {overall_worst:.6}");
    if overall_worst > 0.999 {
        println!("=> attention math reproduces the oracle given oracle inputs: CORRECT");
    } else {
        println!("=> attention diverges from the oracle even with oracle inputs: STRUCTURAL BUG");
    }
}