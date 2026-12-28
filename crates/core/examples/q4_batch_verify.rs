//! Batched vs per-token Qwen4 forward: `forward_batch` must match
//! sequential `forward_token_h` on the same token sequence (up to GEMM
//! rounding). Used to validate batched MTP verification.
//!
//!   cargo run -p tezllm-core --release --example q4_batch_verify -- \
//!     <part1.gguf> <part2.gguf> ["prompt"]

use tezllm_core::qwen4::weights::Qwen4Weights;
use tezllm_core::qwen4::{DumpSink, Qwen4Forward, Qwen4State};
use tezllm_core::Qwen4Config;
use tezllm_hip::Device;

fn main() {
    let mut args = std::env::args().skip(1);
    let p1 = args.next().expect("usage: q4_batch_verify <part1.gguf> <part2.gguf> [prompt]");
    let p2 = args.next().expect("missing part2.gguf");
    let prompt = args.next().unwrap_or_else(|| "The capital of France is".to_string());

    Device::init(0).expect("device init");
    let f = tezllm_gguf::GgufFile::open(&[p1.as_str(), p2.as_str()]).expect("open gguf");
    let cfg = Qwen4Config::from_gguf(&f).expect("config");
    let n_trunk = cfg.n_layer - cfg.nextn_predict_layers;
    let w = Qwen4Weights::load_gpu(&f, n_trunk).expect("weights (gpu)");
    let mut fwd = Qwen4Forward::new(w, cfg.clone(), n_trunk).expect("forward");
    let tok = tezllm_tokenizer::Tokenizer::from_gguf(&f).expect("tokenizer");
    let ids = tok.encode(&prompt).expect("encode");
    println!("prompt -> {} tokens", ids.len());

    let max_seq = ids.len() + 16;
    let mut state_seq = Qwen4State::new(&fwd.cfg, max_seq, n_trunk);
    let mut dump = DumpSink::new();
    let mut seq: Vec<(Vec<f32>, Vec<f32>)> = Vec::new();
    for &id in &ids {
        seq.push(fwd.forward_token_h(id as usize, &mut state_seq, &mut dump).unwrap());
    }
    let mut state_batch = Qwen4State::new(&fwd.cfg, max_seq, n_trunk);
    let t0 = std::time::Instant::now();
    let batch = fwd.forward_batch(&ids, &mut state_batch, &mut dump).unwrap();
    println!("forward_batch({}) in {:.3}s", ids.len(), t0.elapsed().as_secs_f64());
    assert_eq!(seq.len(), batch.len());
    let mut worst = 0.0f32;
    for (i, ((ls, hs), (lb, hb))) in seq.iter().zip(&batch).enumerate() {
        let dl = ls.iter().zip(lb).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let dh = hs.iter().zip(hb).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let argmax_s = ls.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        let argmax_b = lb.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0;
        worst = worst.max(dl);
        println!("token {i}: logits max|diff|={dl:.5} h max|diff|={dh:.5} argmax {argmax_s} vs {argmax_b}");
    }
    println!("worst logits diff: {worst:.5}");
    assert!(worst < 0.05, "batched forward diverged from sequential");
    println!("OK: forward_batch matches forward_token_h");
}