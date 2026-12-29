//! Qwen4 (`qwen4exp`) **GPU-accelerated** generation.
//!
//! The forward pass (`Qwen4Forward`) is backend-agnostic: it only calls
//! `HostTensor::gemv` / `gemv_rows` for the matrix multiplies. Uploading every
//! matrix tensor to the device (`Qwen4Weights::load_gpu`) makes those calls run
//! the HIP GEMV kernels; everything else (SSM recurrence, attention, hyper-
//! connections, MoE routing, PLE) stays on the host, operating on the f32
//! activations the kernels hand back. This is the first end-to-end GPU path for
//! Qwen4 — a stepping stone toward moving the non-GEMV ops to the device too.
//!
//!   cargo run -p tezllm-core --release --example q4_gpu_generate -- \
//!     <part1.gguf> <part2.gguf> ["prompt"] [n_tokens]

use std::time::Instant;

use tezllm_core::qwen4::weights::Qwen4Weights;
use tezllm_core::qwen4::{DumpSink, Qwen4Forward, Qwen4State};
use tezllm_core::Qwen4Config;
use tezllm_hip::Device;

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
    let p1 = args.next().expect("usage: q4_gpu_generate <part1.gguf> <part2.gguf> [prompt] [n_tokens]");
    let p2 = args.next().expect("missing part2.gguf");
    let prompt = args
        .next()
        .unwrap_or_else(|| "The capital of France is".to_string());
    let n_new: usize = args.next().map(|s| s.parse().unwrap()).unwrap_or(8);

    Device::init(0).expect("device init");
    let f = tezllm_gguf::GgufFile::open(&[p1.as_str(), p2.as_str()]).expect("open gguf");
    let cfg = Qwen4Config::from_gguf(&f).expect("config");
    let n_trunk = cfg.n_layer - cfg.nextn_predict_layers;

    println!("loading weights + uploading matrices to device...");
    let t0 = Instant::now();
    let w = Qwen4Weights::load_gpu(&f, n_trunk).expect("weights (gpu)");
    println!("  upload done in {:.2}s", t0.elapsed().as_secs_f64());
    let mut fwd = Qwen4Forward::new(w, cfg.clone(), n_trunk).expect("forward");

    let tok = tezllm_tokenizer::Tokenizer::from_gguf(&f).expect("tokenizer");
    let prompt_ids = tok.encode(&prompt).expect("encode");
    println!("prompt: {prompt:?} -> {} tokens {prompt_ids:?}", prompt_ids.len());

    let max_seq = prompt_ids.len() + n_new + 8;
    let mut state = Qwen4State::new(&fwd.cfg, max_seq, n_trunk);
    let mut ids: Vec<i32> = prompt_ids.clone();
    let mut dump = DumpSink::new();

    // prefill: one token at a time (equivalent to the reference's batched prefill
    // for a causal model, and exercises the same carried state).
    let t_prefill = Instant::now();
    for (i, &id) in prompt_ids.iter().enumerate() {
        let logits = fwd
            .forward_token(id as usize, &mut state, &mut dump)
            .unwrap_or_else(|e| panic!("prefill {i}: {e}"));
        if i == prompt_ids.len() - 1 {
            let top = argmax(&logits);
            println!(
                "prefill done in {:.2}s; next-token = #{} {:?}",
                t_prefill.elapsed().as_secs_f64(),
                top,
                tok.decode(&[top as i32])
            );
            ids.push(top as i32);
        }
    }

    // decode: greedy, n_new tokens. With the T-034 screened head built
    // (TEZLLM_QWEN4_HEAD_SCREEN, default on), run the screened argmax loop
    // so T-033 stats capture the screened head's wall cost (S_HEAD slot).
    tezllm_core::qwen4::weights::profile_reset();
    tezllm_core::qwen4::forward::profile_reset_phases();
    tezllm_core::qwen4::stats::mark_decode_start();
    let screened = fwd.head_screen.is_some();
    let t_decode = Instant::now();
    for step in 0..n_new {
        let cur = *ids.last().unwrap() as usize;
        let next = if screened {
            fwd
                .forward_token_screened(cur, &mut state)
                .unwrap_or_else(|e| panic!("decode {step}: {e}"))
        } else {
            let logits = fwd
                .forward_token(cur, &mut state, &mut dump)
                .unwrap_or_else(|e| panic!("decode {step}: {e}"));
            argmax(&logits) as i32
        };
        ids.push(next);
        let piece = tok.decode(&[next]);
        println!("  decode {step:>2}: #{} {piece:?}", next);
    }
    let dt = t_decode.elapsed().as_secs_f64();
    println!("decoded {n_new} tokens in {dt:.2}s ({:.1} tok/s)", n_new as f64 / dt);
    if std::env::var_os("TEZLLM_T033_STATS").is_some() {
        tezllm_core::qwen4::stats::report();
    }
    if std::env::var_os("TEZLLM_PROFILE").is_some() || std::env::var_os("TEZLLM_PROFILE_CALLS").is_some() {
        let gemv = tezllm_core::qwen4::weights::profile_gemv_secs();
        println!(
            "[profile] {} | gemv = {:.1}% of decode, non-gemv (CPU logic) = {:.3}s",
            tezllm_core::qwen4::weights::profile_report(),
            100.0 * gemv / dt,
            dt - gemv
        );
        print!("[profile] per-phase:{}", tezllm_core::qwen4::forward::profile_phase_report());
        if std::env::var_os("TEZLLM_PROFILE_CALLS").is_some() {
            print!("[profile] per-call-type:\n{}", tezllm_core::qwen4::weights::profile_dump_calls());
        }
    }

    let full_text = tok.decode(&ids);
    println!("\nfull text: {full_text:?}");
}