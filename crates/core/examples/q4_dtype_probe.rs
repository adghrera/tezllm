//! Print dtype + shape of the tensors the Qwen4 GPU batching plan touches.
//!   cargo run -p tezllm-core --release --example q4_dtype_probe -- <p1> <p2>

use tezllm_gguf::GgufFile;

fn main() {
    let mut args = std::env::args().skip(1);
    let p1 = args.next().expect("part1");
    let p2 = args.next().expect("part2");
    let f = GgufFile::open(&[p1.as_str(), p2.as_str()]).expect("open");

    let names = [
        // SSM layer 0
        "blk.0.attn_qkv_gate.weight",
        "blk.0.ssm_beta_alpha.weight",
        "blk.0.ssm_out.weight",
        // full-attn layer 3
        "blk.3.attn_q.weight",
        "blk.3.attn_k.weight",
        "blk.3.attn_v.weight",
        "blk.3.attn_output.weight",
        // hyper-connections (layer 0)
        "blk.0.hc_attn_up.weight",
        "blk.0.hc_attn_down_inject.weight",
        "blk.0.hc_ffn_up.weight",
        "blk.0.hc_ffn_down_inject.weight",
        // MoE (layer 0)
        "blk.0.ffn_gate_inp.weight",
        "blk.0.ffn_gate_exps.weight",
        "blk.0.ffn_up_exps.weight",
        "blk.0.ffn_down_exps.weight",
        "blk.0.ffn_gate_shexp.weight",
        "blk.0.ffn_up_shexp.weight",
        "blk.0.ffn_down_shexp.weight",
        // head + PLE
        "output.weight",
        "blk.1.ple_key.weight",
        "blk.1.ple_value.weight",
    ];
    for name in names {
        match f.require_tensor(name) {
            Ok(t) => {
                let data = f.tensor_data(t).expect("data");
                println!(
                    "{:<40} dtype={:?} shape={:?} bytes={}",
                    name,
                    t.dtype,
                    t.shape,
                    data.len()
                );
            }
            Err(e) => println!("{:<40} ERR {e}", name),
        }
    }
}
