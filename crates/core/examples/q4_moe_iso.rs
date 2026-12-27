//! MoE isolation experiment.
//!
//! Feeds the ORACLE's own `ffn_in` into tezllm's `moe_ffn` and compares the
//! result against the oracle's `ffn_out`, `moe_topk`, `moe_weights`,
//! `moe_probs` and `shared_gate_sigmoid`.
//!
//! If the MoE reproduces the oracle at cos ≈ 1.0 given oracle inputs, the FFN
//! math is correct and any end-to-end ffn_out divergence is upstream noise
//! amplified by top-8 routing chaos, not a structural bug.
//!
//!   cargo run -p tezllm-core --release --example q4_moe_iso -- \
//!     <part1.gguf> <part2.gguf> [/tmp/opencode/q4_dumps]

use std::path::Path;

use tezllm_core::qwen4::weights::Qwen4Weights;
use tezllm_core::qwen4::{DumpSink, Qwen4Forward};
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

fn read_i32s(path: &Path) -> Option<Vec<i32>> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() % 4 != 0 {
        return None;
    }
    Some(
        bytes
            .chunks_exact(4)
            .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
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
    let fwd = Qwen4Forward::new(w, cfg.clone(), n_trunk).expect("forward");

    let e = cfg.n_embd; // 2048
    let n_used = cfg.expert_used; // 8

    let mut overall_worst = 1.0f64;
    let mut total_exact = 0usize;
    let mut total_set = 0usize;
    let mut total_ids = 0usize;

    for il in 0..n_trunk {
        let get = |s: &str| read_f32s(&dump_dir.join(format!("q4dump_{il}.{s}.bin")));
        let ffn_in = get("ffn_in").unwrap_or_else(|| panic!("layer {il}: no ffn_in dump"));
        let ffn_out_o = get("ffn_out").unwrap_or_else(|| panic!("layer {il}: no ffn_out dump"));
        let probs_o = get("moe_probs").unwrap_or_else(|| panic!("layer {il}: no moe_probs dump"));
        let weights_o = get("moe_weights").unwrap_or_else(|| panic!("layer {il}: no moe_weights dump"));
        let topk_o = read_i32s(&dump_dir.join(format!("q4dump_{il}.moe_topk.bin")))
            .unwrap_or_else(|| panic!("layer {il}: no moe_topk dump"));
        let shared_o = get("shared_gate_sigmoid");

        let n_tok = ffn_in.len() / e;
        assert_eq!(ffn_out_o.len(), n_tok * e);
        assert_eq!(probs_o.len(), n_tok * cfg.expert_count);
        assert_eq!(weights_o.len(), n_tok * n_used);
        // The oracle's moe_topk dump is a TRUNCATED VIEW: the dumper memcpy'd
        // the first n_tok*n_used i32 of the [256, n_tok] argsort buffer (whose
        // column stride is 256), so only tok0's ranks 0..(n_tok*n_used) are
        // present — not a per-token top-8. Only tok0's first 8 entries are a
        // valid top-8; for every token we compare against the top-8 implied by
        // the oracle's own dumped probs instead.
        assert!(topk_o.len() <= cfg.expert_count, "layer {il}: unexpected moe_topk dump size");

        let mut worst_tok = 1.0f64;
        let mut worst_probs = 1.0f64;
        let mut worst_weights = 1.0f64;
        let mut layer_exact = 0usize;
        let mut layer_set = 0usize;

        for t in 0..n_tok {
            let mut dump = DumpSink::new();
            let out = fwd
                .moe_ffn(il, &ffn_in[t * e..(t + 1) * e], &mut dump)
                .unwrap_or_else(|er| panic!("layer {il} tok {t}: {er}"));

            let (c, mae) = cos(&out, &ffn_out_o[t * e..(t + 1) * e]);
            worst_tok = worst_tok.min(c);

            // routing: the oracle's moe_topk dump is a truncated view (only
            // tok0's top-40 is present), so the valid per-token reference is the
            // top-8 derived from the oracle's COMPLETE moe_probs dump. Compare
            // element-wise (same desc order) and as a set.
            let mine_topk: Vec<i32> = dump.data[&format!("{il}.moe_topk")]
                .iter()
                .map(|&x| x as i32)
                .collect();
            let o_probs = &probs_o[t * cfg.expert_count..(t + 1) * cfg.expert_count];
            let mut o_order: Vec<usize> = (0..cfg.expert_count).collect();
            o_order.sort_by(|&a, &b| o_probs[b].partial_cmp(&o_probs[a]).unwrap_or(std::cmp::Ordering::Equal));
            let o_topk: Vec<i32> = o_order[..n_used].iter().map(|&x| x as i32).collect();
            let exact = mine_topk.iter().zip(o_topk.iter()).filter(|(&a, &b)| a == b).count();
            let mut sm: Vec<i32> = mine_topk.clone();
            let mut so: Vec<i32> = o_topk.clone();
            sm.sort_unstable();
            so.sort_unstable();
            let set_match = sm.iter().zip(so.iter()).filter(|(&a, &b)| a == b).count();
            layer_exact += exact;
            layer_set += set_match;

            // cross-check tok0 against the raw dump's true top-8 (dump[0..8])
            if t == 0 {
                let dump_top8: Vec<i32> = topk_o[..n_used].to_vec();
                let dump_match = mine_topk.iter().zip(dump_top8.iter()).filter(|(&a, &b)| a == b).count();
                if dump_match != n_used {
                    println!("    layer {il}: WARN tok0 top-8 != raw dump top-8 ({dump_match}/8)");
                }
            }

            // weights + probs
            let my_w = &dump.data[&format!("{il}.moe_weights")];
            let (cw, _) = cos(my_w, &weights_o[t * n_used..(t + 1) * n_used]);
            worst_weights = worst_weights.min(cw);
            let my_p = &dump.data[&format!("{il}.moe_probs")];
            let (cp, _) = cos(my_p, &probs_o[t * cfg.expert_count..(t + 1) * cfg.expert_count]);
            worst_probs = worst_probs.min(cp);

            if std::env::var("Q4_MOE_DETAIL").is_ok() {
                println!(
                    "layer {il:>2} tok {t}: ffn_out cos={c:.6} max_abs={mae:.2e}  topk exact={exact}/8 set={set_match}/8  weights cos={cw:.6}  probs cos={cp:.6}"
                );
                if exact < set_match || set_match < n_used {
                    println!("    mine topk: {sm:?}");
                    println!("    orcl topk: {so:?}");
                }
            }
        }

        total_exact += layer_exact;
        total_set += layer_set;
        total_ids += n_tok * n_used;
        overall_worst = overall_worst.min(worst_tok);

        let shared_str = match &shared_o {
            Some(so) => {
                let mut worst_sh = 1.0f64;
                for t in 0..n_tok {
                    let mut dump = DumpSink::new();
                    fwd.moe_ffn(il, &ffn_in[t * e..(t + 1) * e], &mut dump).unwrap();
                    let my_sh = dump.data[&format!("{il}.shared_gate")][0];
                    worst_sh = worst_sh.min((my_sh - so[t]).abs() as f64);
                }
                format!(" shared_gate max_abs={worst_sh:.2e}")
            }
            None => String::new(),
        };

        println!(
            "layer {il:>2}: worst ffn_out cos={worst_tok:.6}  probs cos={worst_probs:.6}  weights cos={worst_weights:.6}  topk exact={}/{} set={}/{}{shared_str}",
            layer_exact,
            n_tok * n_used,
            layer_set,
            n_tok * n_used,
        );
    }

    println!("\nOVERALL worst ffn_out cos = {overall_worst:.6}");
    println!(
        "routing: element-wise exact {}/{} ({:.1}%)   set overlap {}/{} ({:.1}%)",
        total_exact,
        total_ids,
        100.0 * total_exact as f64 / total_ids as f64,
        total_set,
        total_ids,
        100.0 * total_set as f64 / total_ids as f64
    );
    if overall_worst > 0.999 {
        println!("=> MoE reproduces the oracle given oracle inputs: CORRECT");
    } else {
        println!("=> MoE diverges from the oracle even with oracle inputs: STRUCTURAL BUG");
    }
}