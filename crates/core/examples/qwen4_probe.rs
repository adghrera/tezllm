//! Bring-up probe: parse Qwen4 config, print layer layout + tensor totals.
use tezllm_core::Qwen4Config;
fn main() {
    let p1 = std::env::args().nth(1).expect("part1 path");
    let p2 = std::env::args().nth(2).expect("part2 path");
    let f = tezllm_gguf::GgufFile::open(&[p1.as_str(), p2.as_str()]).expect("open");
    let c = Qwen4Config::from_gguf(&f).expect("config");
    println!("n_layer={} n_embd={} vocab={} ctx={}", c.n_layer, c.n_embd, c.vocab_size, c.context_length);
    println!("n_head={} n_kv={} head_dim={} interval={}", c.n_head, c.n_head_kv, c.head_dim, c.full_attention_interval);
    println!("full_attn layers: {:?}", (0..c.n_layer).filter(|&i| c.is_full_attn(i)).collect::<Vec<_>>());
    println!("n_full_attn={} n_ssm={}", c.n_full_attn(), c.n_ssm());
    println!("moe: experts={} used={} ffn={} shared_ffn={}", c.expert_count, c.expert_used, c.expert_ffn, c.shared_ffn);
    println!("ssm: inner={} state={} groups={} dt_rank={} conv={}", c.ssm_inner, c.ssm_state, c.ssm_groups, c.ssm_dt_rank, c.ssm_conv_kernel);
    println!("hc: count={} low_rank={} | indexer: heads={} kdim={} top_k={}", c.hc_count, c.hc_low_rank, c.indexer_n_head, c.indexer_key_dim, c.indexer_top_k);
    println!("rope: dim={} theta={} sections={:?} | ple: layers={:?} ngram={}", c.rope_dim, c.rope_theta, c.rope_sections, c.ple_layers, c.ple_ngram);
    println!("nextn={} tensors={}", c.nextn_predict_layers, f.tensors.len());
}
