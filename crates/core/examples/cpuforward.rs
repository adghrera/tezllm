//! CPU reference forward for Qwen3 — ground truth to compare the GPU path.
//!
//! Mirrors `tezllm_core::engine::Engine::forward` exactly, but runs entirely on
//! the host with `refcpu` dequantization. If this produces coherent text while
//! the GPU engine does not, the bug is in the GPU kernels; if this also fails,
//! the architecture wiring itself is wrong.
//!
//! Run: `cargo run --release -p tezllm-core --example cpuforward -- <model.gguf> [prompt]`

use std::path::Path;
use std::time::Instant;

use tezllm_core::chat;
use tezllm_core::Qwen3Config;
use tezllm_gguf::{GGUFType, GgufFile};
use tezllm_hip::refcpu;
use tezllm_tokenizer::Tokenizer;

fn dtype_code(t: GGUFType) -> i32 {
    match t {
        GGUFType::F32 => refcpu::F32,
        GGUFType::F16 => refcpu::F16,
        GGUFType::BF16 => refcpu::BF16,
        GGUFType::Q4_0 => refcpu::Q4_0,
        GGUFType::Q8_0 => refcpu::Q8_0,
        GGUFType::Q4_K => refcpu::Q4_K,
        GGUFType::Q6_K => refcpu::Q6_K,
        _ => panic!("unsupported dtype {t:?}"),
    }
}

/// Dequantize a tensor to row-major f32, parallelizing rows across threads.
fn dequant(f: &GgufFile, name: &str) -> Vec<f32> {
    let t = f.require_tensor(name).unwrap_or_else(|e| panic!("{name}: {e}"));
    let bytes = f.tensor_data(t).unwrap();
    let (rows, cols) = t.rows_cols().unwrap();
    let dt = dtype_code(t.dtype);
    let rb = refcpu::row_bytes(dt, cols as usize).unwrap();
    let (rows, cols) = (rows as usize, cols as usize);
    assert_eq!(bytes.len(), rows * rb, "{name}: length mismatch");

    if rows * cols < 200_000 {
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            out.extend_from_slice(&refcpu::dequant_row(dt, &bytes[r * rb..(r + 1) * rb], cols));
        }
        return out;
    }

    let nthreads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8).min(32);
    let chunk = rows.div_ceil(nthreads);
    std::thread::scope(|s| {
        let mut handles = Vec::new();
        for ti in 0..nthreads {
            let r0 = ti * chunk;
            let r1 = (r0 + chunk).min(rows);
            if r0 >= r1 {
                continue;
            }
            handles.push(s.spawn(move || {
                let mut local = Vec::with_capacity((r1 - r0) * cols);
                for r in r0..r1 {
                    local.extend_from_slice(&refcpu::dequant_row(dt, &bytes[r * rb..(r + 1) * rb], cols));
                }
                local
            }));
        }
        let mut out = Vec::with_capacity(rows * cols);
        for h in handles {
            out.extend_from_slice(&h.join().unwrap());
        }
        out
    })
}

fn norm(x: &[f32]) -> f32 {
    x.iter().map(|v| v * v).sum::<f32>().sqrt()
}

fn gemv(w: &[f32], cols: usize, x: &[f32]) -> Vec<f32> {
    let rows = w.len() / cols;
    (0..rows)
        .map(|o| {
            let row = &w[o * cols..(o + 1) * cols];
            row.iter().zip(x).map(|(&a, &b)| a * b).sum()
        })
        .collect()
}

fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(&v, &wi)| v * scale * wi).collect()
}

fn rmsnorm_heads(x: &mut [f32], w: &[f32], n_heads: usize, head_dim: usize, eps: f32) {
    for h in 0..n_heads {
        let row = &mut x[h * head_dim..(h + 1) * head_dim];
        let ss: f32 = row.iter().map(|v| v * v).sum();
        let scale = 1.0 / (ss / head_dim as f32 + eps).sqrt();
        for (i, v) in row.iter_mut().enumerate() {
            *v *= scale * w[i];
        }
    }
}

fn rope(x: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        for i in 0..half {
            let freq = pos as f32 * theta.powf(-2.0 * i as f32 / head_dim as f32);
            let (s, c) = freq.sin_cos();
            let x0 = x[h * head_dim + i];
            let x1 = x[h * head_dim + i + half];
            x[h * head_dim + i] = x0 * c - x1 * s;
            x[h * head_dim + i + half] = x0 * s + x1 * c;
        }
    }
}

fn swiglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter().zip(up).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect()
}

#[allow(clippy::too_many_arguments)]
fn attn(
    q: &[f32], k_cache: &[Vec<f32>], v_cache: &[Vec<f32>], n_heads_q: usize, n_heads_kv: usize,
    head_dim: usize, pos: usize, scale: f32,
) -> Vec<f32> {
    let gqa = n_heads_q / n_heads_kv;
    let mut out = vec![0.0f32; n_heads_q * head_dim];
    for h in 0..n_heads_q {
        let hkv = h / gqa;
        let mut scores = Vec::with_capacity(pos + 1);
        for j in 0..=pos {
            let kr = &k_cache[j];
            let dot: f32 = (0..head_dim).map(|t| q[h * head_dim + t] * kr[hkv * head_dim + t]).sum();
            scores.push(dot * scale);
        }
        let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exps: Vec<f32> = scores.iter().map(|s| (s - mx).exp()).collect();
        let sum: f32 = exps.iter().sum();
        for j in 0..=pos {
            let p = exps[j] / sum;
            let vr = &v_cache[j];
            for t in 0..head_dim {
                out[h * head_dim + t] += p * vr[hkv * head_dim + t];
            }
        }
    }
    out
}

struct Layer {
    attn_norm: Vec<f32>,
    attn_q: Vec<f32>,
    attn_k: Vec<f32>,
    attn_v: Vec<f32>,
    attn_output: Vec<f32>,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: Vec<f32>,
    ffn_up: Vec<f32>,
    ffn_down: Vec<f32>,
}

struct CpuModel {
    cfg: Qwen3Config,
    token_embd: Vec<f32>,
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
    /// `[layer][pos][n_kv*head_dim]` — each layer owns its own K/V history.
    kv_k: Vec<Vec<Vec<f32>>>,
    kv_v: Vec<Vec<Vec<f32>>>,
}

impl CpuModel {
    fn load(gguf: &GgufFile, cfg: Qwen3Config) -> Self {
        let token_embd = dequant(gguf, "token_embd.weight");
        let output_norm = dequant(gguf, "output_norm.weight");
        let mut layers = Vec::with_capacity(cfg.n_layer);
        for i in 0..cfg.n_layer {
            let g = |s: &str| dequant(gguf, &format!("blk.{i}.{s}"));
            layers.push(Layer {
                attn_norm: g("attn_norm.weight"),
                attn_q: g("attn_q.weight"),
                attn_k: g("attn_k.weight"),
                attn_v: g("attn_v.weight"),
                attn_output: g("attn_output.weight"),
                attn_q_norm: g("attn_q_norm.weight"),
                attn_k_norm: g("attn_k_norm.weight"),
                ffn_norm: g("ffn_norm.weight"),
                ffn_gate: g("ffn_gate.weight"),
                ffn_up: g("ffn_up.weight"),
                ffn_down: g("ffn_down.weight"),
            });
        }
        let mut kv_k = Vec::with_capacity(cfg.n_layer);
        let mut kv_v = Vec::with_capacity(cfg.n_layer);
        for _ in 0..cfg.n_layer {
            kv_k.push(Vec::new());
            kv_v.push(Vec::new());
        }
        Self { cfg, token_embd, output_norm, layers, kv_k, kv_v }
    }

    /// Forward one token at `pos`. Returns logits if `want_logits`.
    /// Appends ||x|| after embed and after each layer's residual to `trace`.
    #[allow(clippy::too_many_arguments)]
    fn forward(&mut self, token: i32, pos: usize, want_logits: bool, mut trace: Option<&mut Vec<f32>>) -> Option<Vec<f32>> {
        let c = &self.cfg;
        let (n_embd, n_head, n_kv, head_dim, n_ffn) =
            (c.n_embd, c.n_head, c.n_head_kv, c.head_dim, c.n_ffn);
        let qdim = n_head * head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let mut x =
            self.token_embd[token as usize * n_embd..(token as usize + 1) * n_embd].to_vec();
        if let Some(tr) = &mut trace {
            tr.push(norm(&x));
        }

        for (l, lw) in self.layers.iter().enumerate() {
            let h = rmsnorm(&x, &lw.attn_norm, c.rms_eps);
            let mut q = gemv(&lw.attn_q, n_embd, &h);
            let mut k = gemv(&lw.attn_k, n_embd, &h);
            let v = gemv(&lw.attn_v, n_embd, &h);
            rmsnorm_heads(&mut q, &lw.attn_q_norm, n_head, head_dim, c.rms_eps);
            rmsnorm_heads(&mut k, &lw.attn_k_norm, n_kv, head_dim, c.rms_eps);
            rope(&mut q, n_head, head_dim, pos, c.rope_theta);
            rope(&mut k, n_kv, head_dim, pos, c.rope_theta);
            self.kv_k[l].push(k);
            self.kv_v[l].push(v);
            let attn_out = attn(&q, &self.kv_k[l], &self.kv_v[l], n_head, n_kv, head_dim, pos, scale);
            let o = gemv(&lw.attn_output, qdim, &attn_out);
            for (xi, &oi) in x.iter_mut().zip(o.iter()) {
                *xi += oi;
            }
            let h = rmsnorm(&x, &lw.ffn_norm, c.rms_eps);
            let gate = gemv(&lw.ffn_gate, n_embd, &h);
            let up = gemv(&lw.ffn_up, n_embd, &h);
            let act = swiglu(&gate, &up);
            let down = gemv(&lw.ffn_down, n_ffn, &act);
            for (xi, &di) in x.iter_mut().zip(down.iter()) {
                *xi += di;
            }
            if let Some(tr) = &mut trace {
                tr.push(norm(&x));
            }
        }

        let x = rmsnorm(&x, &self.output_norm, c.rms_eps);
        if want_logits {
            Some(gemv(&self.token_embd, n_embd, &x))
        } else {
            None
        }
    }
}

fn top5(logits: &[f32], tok: &Tokenizer) {
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    for &i in idx.iter().take(5) {
        println!("  {:>7}  {:>10.4}  {:?}", i, logits[i], tok.token_to_string(i as i32));
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().unwrap_or_else(|| "models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf".into());
    let prompt_text = args.next().unwrap_or_else(|| "The capital of France is".into());

    let gguf = GgufFile::open(&[Path::new(&path)]).expect("open");
    let cfg = Qwen3Config::from_gguf(&gguf).expect("config");
    let tok = Tokenizer::from_gguf(&gguf).expect("tokenizer");

    let t0 = Instant::now();
    let mut model = CpuModel::load(&gguf, cfg);
    eprintln!("dequant+load done in {:.1}s", t0.elapsed().as_secs_f64());

    let prompt = chat::qwen3_chat_prompt(None, &prompt_text);
    let ids = tok.encode(&prompt).expect("encode");
    eprintln!("prompt ({} tokens): {:?}", ids.len(), ids);
    eprintln!("prompt decoded: {:?}", tok.decode(&ids));
    for &id in &ids {
        eprintln!("  {id} => {:?}", tok.token_to_string(id));
    }

    // Prefill, tracing only the final prompt token.
    let n = ids.len();
    let mut logits = None;
    let mut trace = Vec::new();
    for (i, &id) in ids.iter().enumerate() {
        let tr = if i + 1 == n { Some(&mut trace) } else { None };
        logits = model.forward(id, i, i + 1 == n, tr);
    }

    println!("\n== per-layer ||x|| (embed + {} layers) ==", trace.len() - 1);
    for (i, v) in trace.iter().enumerate() {
        println!("  [{:>2}] {v:.4}", i);
    }

    let lg = logits.expect("logits");
    println!("\n== top-5 logits for first generated token ==");
    top5(&lg, &tok);

    // Greedy decode: each step argmaxes the current logits, then forwards the
    // chosen token to get the next logits.
    println!("\n== greedy continuation ==");
    let mut gen_ids: Vec<i32> = Vec::new();
    let mut cur = Some(lg);
    let mut pos = n;
    for _ in 0..8 {
        let lg = cur.take().expect("logits");
        let next = lg.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).unwrap().0 as i32;
        gen_ids.push(next);
        cur = model.forward(next, pos, true, None);
        pos += 1;
    }
    println!("ids: {gen_ids:?}");
    println!("text: {:?}", tok.decode(&gen_ids));
}