//! Probe: print dtype/shape/bytes of the tensors Qwen4 decode reads, to
//! ground bandwidth math. GGUF-only (no device).
//!   cargo run -p tezllm-core --release --example q4_shapes -- <p1> <p2>
use tezllm_gguf::{GGUFType, GgufFile};

fn main() {
    let mut args = std::env::args().skip(1);
    let p1 = args.next().expect("part1");
    let p2 = args.next().expect("part2");
    let f = GgufFile::open(&[p1.as_str(), p2.as_str()]).expect("open");

    let want = |name: &str| {
        if let Some(t) = f.tensor(name) {
            let cols = t.shape[t.shape.len() - 1];
            let rows: u64 = t.n_elements / cols;
            let rb = match t.dtype {
                GGUFType::Q4_K => (cols / 256) * 144,
                GGUFType::Q5_K => (cols / 256) * 176,
                GGUFType::Q6_K => (cols / 256) * 210,
                GGUFType::Q8_0 => (cols / 32) * 34,
                GGUFType::F32 => cols * 4,
                GGUFType::BF16 | GGUFType::F16 => cols * 2,
                _ => 0,
            };
            println!(
                "{name:<44} {:?} rows={rows} cols={cols} row_bytes={rb} total={}",
                t.dtype,
                t.nbytes().unwrap_or(0)
            );
        } else {
            println!("{name:<44} MISSING");
        }
    };

    // one SSM layer (blk.0), one full-attn layer (blk.3), head, PLE layer
    for l in [0usize, 3] {
        println!("--- blk.{l} ---");
        for s in [
            "attn_qkv_gate.weight",
            "ssm_beta_alpha.weight",
            "ssm_out.weight",
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "hc_attn_down_inject.weight",
            "hc_attn_up.weight",
            "hc_ffn_down_inject.weight",
            "hc_ffn_up.weight",
            "ffn_gate_inp.weight",
            "ffn_gate_exps.weight",
            "ffn_up_exps.weight",
            "ffn_down_exps.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        ] {
            want(&format!("blk.{l}.{s}"));
        }
    }
    println!("--- head ---");
    for s in ["output_hc_down.weight", "output_hc_up.weight", "output.weight"] {
        want(s);
    }
    println!("--- ple (blk.1) ---");
    for s in ["ple_key.weight", "ple_value.weight"] {
        want(&format!("blk.1.{s}"));
    }
    want("token_embd.weight");
}