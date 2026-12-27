//! Qwen4 (`qwen4exp`) multi-token generation smoke test.
//!
//! The oracle dumps only cover a single prompt batch, so they cannot validate
//! the decode path: SSM recurrence state, KV-cache growth, and PLE conv/token
//! state carried across `forward_token` calls. This example runs the reference
//! forward autoregressively (greedy) and prints the generated continuation, so
//! a human can eyeball coherence. It also checks that the KV cache actually
//! grows and that no state panics out of bounds.
//!
//!   cargo run -p tezllm-core --release --example q4_generate -- \
//!     <part1.gguf> <part2.gguf> ["prompt"] [n_tokens]

use tezllm_core::qwen4::weights::Qwen4Weights;
use tezllm_core::qwen4::{DumpSink, Qwen4Forward, Qwen4State};
use tezllm_core::Qwen4Config;

fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    let mut bv = v[0];
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    best
}

fn main() {
    let mut args = std::env::args().skip(1);
    let p1 = args.next().expect("usage: q4_generate <part1.gguf> <part2.gguf> [prompt] [n_tokens]");
    let p2 = args.next().expect("missing part2.gguf");
    let prompt = args
        .next()
        .unwrap_or_else(|| "The capital of France is".to_string());
    let n_new: usize = args.next().map(|s| s.parse().unwrap()).unwrap_or(8);

    let f = tezllm_gguf::GgufFile::open(&[p1.as_str(), p2.as_str()]).expect("open gguf");
    let cfg = Qwen4Config::from_gguf(&f).expect("config");
    let n_trunk = cfg.n_layer - cfg.nextn_predict_layers;

    println!("loading weights...");
    let w = Qwen4Weights::load(&f, n_trunk).expect("weights");
    let mut fwd = Qwen4Forward::new(w, cfg.clone(), n_trunk).expect("forward");

    let tok = tezllm_tokenizer::Tokenizer::from_gguf(&f).expect("tokenizer");
    let prompt_ids = tok.encode(&prompt).expect("encode");
    println!("prompt: {prompt:?} -> {} tokens {prompt_ids:?}", prompt_ids.len());

    // generous max_seq so the KV cache never overflows during the smoke test
    let max_seq = prompt_ids.len() + n_new + 8;
    let mut state = Qwen4State::new(&fwd.cfg, max_seq, n_trunk);

    let mut ids: Vec<i32> = prompt_ids.clone();
    let mut dump = DumpSink::new();

    // prefill: one token at a time (the reference feeds the whole prompt as one
    // batch, but the per-token forward with carried state is equivalent for a
    // causal model and exercises the same state updates)
    let t_prefill = std::time::Instant::now();
    for (i, &id) in prompt_ids.iter().enumerate() {
        let logits = fwd
            .forward_token(id as usize, &mut state, &mut dump)
            .unwrap_or_else(|e| panic!("prefill {i}: {e}"));
        if i == prompt_ids.len() - 1 {
            let (top, val) = {
                let mut best = 0usize;
                let mut bv = logits[0];
                for (j, &x) in logits.iter().enumerate() {
                    if x > bv {
                        bv = x;
                        best = j;
                    }
                }
                (best, bv)
            };
            println!(
                "prefill done in {:.2}s; next-token = #{} ({val:.4}) {:?}",
                t_prefill.elapsed().as_secs_f64(),
                top,
                tok.decode(&[top as i32])
            );
            ids.push(top as i32);
        }
    }

    // decode: greedy, n_new tokens
    let t_decode = std::time::Instant::now();
    for step in 0..n_new {
        let cur = *ids.last().unwrap() as usize;
        let logits = fwd
            .forward_token(cur, &mut state, &mut dump)
            .unwrap_or_else(|e| panic!("decode {step}: {e}"));
        let next = argmax(&logits);
        ids.push(next as i32);
        let piece = tok.decode(&[next as i32]);
        println!("  decode {step:>2}: #{} {piece:?}", next);
    }
    let dt = t_decode.elapsed().as_secs_f64();
    println!("decoded {n_new} tokens in {dt:.2}s ({:.1} tok/s)", n_new as f64 / dt);

    // sanity: KV cache must be filled for every EXECUTED token. `ids` has one
    // more entry than the number of forward_token calls (the last generated
    // token is pending — it has not been fed back yet), so exactly
    // ids.len()-1 positions (0..ids.len()-1) must be non-zero.
    let full = (0..n_trunk).find(|&i| cfg.is_full_attn(i)).unwrap();
    let slot = fwd.kv_slot[full];
    let kv_dim = cfg.n_head_kv * cfg.head_dim;
    let n_exec = ids.len() - 1;
    let mut filled = 0usize;
    for p in 0..n_exec {
        let nz = state.k_cache[slot][p * kv_dim..(p + 1) * kv_dim]
            .iter()
            .filter(|&&x| x != 0.0)
            .count();
        filled += nz;
        if nz < kv_dim {
            println!("  KV layer {full} pos {p}: {nz}/{kv_dim} non-zero");
        }
    }
    println!(
        "KV cache layer {full}: {filled} of {} cells non-zero ({} executed tokens; last id pending)",
        n_exec * kv_dim,
        n_exec
    );

    let full_text = tok.decode(&ids);
    println!("\nfull text: {full_text:?}");
}