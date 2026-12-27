//! Pure-Rust CPU inference backend — the portable fallback for machines with
//! no supported AMD GPU / ROCm.
//!
//! [`CpuBackend`] mirrors [`GpuBackend`](crate::engine::GpuBackend)'s forward
//! pass exactly, but runs entirely on the host:
//!
//! - Weights stay in their on-disk (quantized) layout in host memory; the
//!   GEMV dequantizes on the fly through `tezllm_hip::refcpu` (the golden
//!   reference the kernels are validated against), so the CPU footprint matches
//!   the model file instead of a full fp32 expansion.
//! - The GEMV is parallelized across output rows (one `refcpu::gemv` per
//!   contiguous chunk), so a multi-core host keeps it practical.
//! - Every other op (RMSNorm, RoPE, SwiGLU, causal attention) is a direct
//!   pure-Rust mirror of the HIP kernel it replaces.
//!
//! It is selected through [`BackendKind::Cpu`](crate::BackendKind::Cpu) /
//! [`Engine::load_backend`](crate::Engine::load_backend), or automatically by
//! [`Engine::load_auto`](crate::Engine::load_auto) when no GPU is available.

use tezllm_gguf::GgufFile;
use tezllm_hip::refcpu;

use crate::backend::Backend;
use crate::config::Qwen3Config;
use crate::weights::hip_dtype;
use crate::{CoreError, Result};

// ---------------------------------------------------------------------------
// host-resident weights (quantized, dequantized on the fly by refcpu)
// ---------------------------------------------------------------------------

/// A weight tensor resident in host memory, kept in its on-disk (quantized)
/// layout. Row `o` occupies `bytes[o*rb .. (o+1)*rb]` with
/// `rb = refcpu::row_bytes(dtype, cols)`.
struct HostTensor {
    bytes: Vec<u8>,
    dtype: i32,
    rows: usize,
    cols: usize,
}

impl HostTensor {
    fn load(f: &GgufFile, name: &str) -> Result<Self> {
        let t = f.require_tensor(name)?;
        let bytes = f.tensor_data(t)?.to_vec();
        let (rows, cols) = t.rows_cols()?;
        let dtype = hip_dtype(t.dtype).ok_or_else(|| CoreError::UnsupportedDtype {
            name: name.to_string(),
            dtype: t.dtype as u32,
        })?;
        Ok(Self { bytes, dtype, rows: rows as usize, cols: cols as usize })
    }

    /// `y = W·x` — parallel across output rows, each chunk the serial
    /// [`refcpu::gemv`] reference (bit-identical results).
    fn gemv(&self, x: &[f32]) -> Vec<f32> {
        gemv_parallel(&self.bytes, self.dtype, self.rows, self.cols, x)
    }

    /// Dequantize a single row to fp32 (the embedding gather).
    fn row(&self, r: usize) -> Vec<f32> {
        let rb = refcpu::row_bytes(self.dtype, self.cols).expect("row_bytes for a loaded dtype");
        refcpu::dequant_row(self.dtype, &self.bytes[r * rb..(r + 1) * rb], self.cols)
    }
}

/// Row-parallel GEMV over quantized weights. Splits `rows` into contiguous
/// chunks across threads; each chunk is computed by a single [`refcpu::gemv`]
/// call on the corresponding byte slice (which indexes rows relatively), so the
/// result is identical to the serial reference.
fn gemv_parallel(w: &[u8], dtype: i32, rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let rb = refcpu::row_bytes(dtype, cols).expect("row_bytes for a loaded dtype");
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows)
        .min(32);
    if nthreads <= 1 {
        return refcpu::gemv(w, dtype, rows, cols, x);
    }
    let chunk = rows.div_ceil(nthreads);
    std::thread::scope(|s| {
        let mut handles = Vec::with_capacity(nthreads);
        for ti in 0..nthreads {
            let r0 = ti * chunk;
            let r1 = (r0 + chunk).min(rows);
            if r0 >= r1 {
                continue;
            }
            handles.push(s.spawn(move || {
                refcpu::gemv(&w[r0 * rb..r1 * rb], dtype, r1 - r0, cols, x)
            }));
        }
        let mut out = Vec::with_capacity(rows);
        for h in handles {
            out.extend_from_slice(&h.join().expect("gemv thread panicked"));
        }
        out
    })
}

/// Load a (small) tensor and dequantize it to a flat fp32 vector — the norms.
fn load_norm(f: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let t = f.require_tensor(name)?;
    let bytes = f.tensor_data(t)?;
    let (rows, cols) = t.rows_cols()?;
    let dtype = hip_dtype(t.dtype).ok_or_else(|| CoreError::UnsupportedDtype {
        name: name.to_string(),
        dtype: t.dtype as u32,
    })?;
    let (rows, cols) = (rows as usize, cols as usize);
    let rb = refcpu::row_bytes(dtype, cols).expect("row_bytes for a loaded dtype");
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        out.extend_from_slice(&refcpu::dequant_row(dtype, &bytes[r * rb..(r + 1) * rb], cols));
    }
    Ok(out)
}

/// Per-transformer-block weights, CPU layout.
struct CpuLayer {
    attn_norm: Vec<f32>,
    attn_q: HostTensor,
    attn_k: HostTensor,
    attn_v: HostTensor,
    attn_output: HostTensor,
    attn_q_norm: Vec<f32>,
    attn_k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: HostTensor,
    ffn_up: HostTensor,
    ffn_down: HostTensor,
}

/// All model weights in host memory.
struct CpuWeights {
    /// Tied embedding / lm_head table, `[vocab, n_embd]`.
    token_embd: HostTensor,
    output_norm: Vec<f32>,
    layers: Vec<CpuLayer>,
}

impl CpuWeights {
    fn load(f: &GgufFile, n_layer: usize) -> Result<Self> {
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            let m = |s: &str| HostTensor::load(f, &format!("blk.{i}.{s}"));
            let n = |s: &str| load_norm(f, &format!("blk.{i}.{s}"));
            layers.push(CpuLayer {
                attn_norm: n("attn_norm.weight")?,
                attn_q: m("attn_q.weight")?,
                attn_k: m("attn_k.weight")?,
                attn_v: m("attn_v.weight")?,
                attn_output: m("attn_output.weight")?,
                attn_q_norm: n("attn_q_norm.weight")?,
                attn_k_norm: n("attn_k_norm.weight")?,
                ffn_norm: n("ffn_norm.weight")?,
                ffn_gate: m("ffn_gate.weight")?,
                ffn_up: m("ffn_up.weight")?,
                ffn_down: m("ffn_down.weight")?,
            });
        }
        Ok(Self {
            token_embd: HostTensor::load(f, "token_embd.weight")?,
            output_norm: load_norm(f, "output_norm.weight")?,
            layers,
        })
    }

    /// Total host bytes occupied by weights (quantized matrices + fp32 norms).
    fn total_bytes(&self) -> usize {
        let mut n = self.token_embd.bytes.len() + self.output_norm.len() * 4;
        for l in &self.layers {
            n += l.attn_norm.len() * 4
                + l.attn_q.bytes.len()
                + l.attn_k.bytes.len()
                + l.attn_v.bytes.len()
                + l.attn_output.bytes.len()
                + l.attn_q_norm.len() * 4
                + l.attn_k_norm.len() * 4
                + l.ffn_norm.len() * 4
                + l.ffn_gate.bytes.len()
                + l.ffn_up.bytes.len()
                + l.ffn_down.bytes.len();
        }
        n
    }
}

// ---------------------------------------------------------------------------
// pure-Rust mirrors of the HIP kernels
// ---------------------------------------------------------------------------

/// Single-row RMSNorm: `y = x·rsqrt(mean(x²)+eps)·w`.
fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let ss: f32 = x.iter().map(|v| v * v).sum();
    let scale = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    x.iter().zip(w).map(|(&v, &wi)| v * scale * wi).collect()
}

/// Per-head RMSNorm in place (the QK-norm): each `head_dim` row is normalized
/// independently with the shared weight.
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

/// NeoX-style RoPE in place over `n_heads` rows of `head_dim` at position
/// `pos`; `inv_freq_i = theta^(-2i/head_dim)`.
fn rope(x: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    for h in 0..n_heads {
        for i in 0..half {
            let freq = pos as f32 * theta.powf(-2.0 * i as f32 / head_dim as f32);
            let (sin, cos) = freq.sin_cos();
            let x0 = x[h * head_dim + i];
            let x1 = x[h * head_dim + i + half];
            x[h * head_dim + i] = x0 * cos - x1 * sin;
            x[h * head_dim + i + half] = x0 * sin + x1 * cos;
        }
    }
}

/// SwiGLU: `out = silu(gate)·up`.
fn swiglu(gate: &[f32], up: &[f32]) -> Vec<f32> {
    gate.iter().zip(up).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect()
}

/// Causal single-query attention over a position-indexed KV cache, with the
/// usual softmax. `gqa = n_heads_q / n_heads_kv` query heads share each KV head.
#[allow(clippy::too_many_arguments)]
fn attn(
    q: &[f32],
    k_cache: &[Vec<f32>],
    v_cache: &[Vec<f32>],
    n_heads_q: usize,
    n_heads_kv: usize,
    head_dim: usize,
    pos: usize,
    scale: f32,
) -> Vec<f32> {
    let gqa = n_heads_q / n_heads_kv;
    let mut out = vec![0.0f32; n_heads_q * head_dim];
    for h in 0..n_heads_q {
        let hkv = h / gqa;
        let mut scores = Vec::with_capacity(pos + 1);
        for j in 0..=pos {
            let kr = &k_cache[j];
            let dot: f32 =
                (0..head_dim).map(|t| q[h * head_dim + t] * kr[hkv * head_dim + t]).sum();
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

/// Write a K/V row into the position-indexed cache at `pos`, growing as needed.
/// Positions are filled sequentially, so this appends in the common case.
fn write_kv(cache: &mut Vec<Vec<f32>>, row: Vec<f32>, pos: usize) {
    if cache.len() <= pos {
        cache.resize(pos + 1, Vec::new());
    }
    cache[pos] = row;
}

// ---------------------------------------------------------------------------
// the backend
// ---------------------------------------------------------------------------

/// The pure-Rust CPU backend. See the [module docs](self) for details.
pub struct CpuBackend {
    weights: CpuWeights,
    /// `[layer][pos]` — each layer owns an independent K/V history, indexed by
    /// sequence position (so a re-prefill overwrites in place, like the GPU).
    kv_k: Vec<Vec<Vec<f32>>>,
    kv_v: Vec<Vec<Vec<f32>>>,
    max_seq: usize,
}

impl CpuBackend {
    pub(crate) fn load(f: &GgufFile, config: &Qwen3Config, ctx_len: usize) -> Result<Self> {
        let weights = CpuWeights::load(f, config.n_layer)?;
        let mut kv_k = Vec::with_capacity(config.n_layer);
        let mut kv_v = Vec::with_capacity(config.n_layer);
        for _ in 0..config.n_layer {
            kv_k.push(Vec::new());
            kv_v.push(Vec::new());
        }
        Ok(Self { weights, kv_k, kv_v, max_seq: ctx_len })
    }
}

impl CpuBackend {
    /// Run one forward step for `token` at sequence position `pos`, returning
    /// the final hidden state (residual stream after the output norm). Also
    /// writes this token's K/V into the cache.
    fn step(&mut self, cfg: &Qwen3Config, token: i32, pos: usize) -> Result<Vec<f32>> {
        if pos >= self.max_seq {
            return Err(CoreError::CtxOverflow { pos, max: self.max_seq });
        }
        let (n_head, n_kv, head_dim) = (cfg.n_head, cfg.n_head_kv, cfg.head_dim);
        let scale = 1.0 / (head_dim as f32).sqrt();

        // Embedding gather: dequantize just this token's row.
        let mut x = self.weights.token_embd.row(token as usize);

        for (l, lw) in self.weights.layers.iter().enumerate() {
            // Attention pre-norm.
            let h = rmsnorm(&x, &lw.attn_norm, cfg.rms_eps);
            // QKV projections.
            let mut q = lw.attn_q.gemv(&h);
            let mut k = lw.attn_k.gemv(&h);
            let v = lw.attn_v.gemv(&h);
            // Per-head QK RMSNorm (in place), then RoPE (in place).
            rmsnorm_heads(&mut q, &lw.attn_q_norm, n_head, head_dim, cfg.rms_eps);
            rmsnorm_heads(&mut k, &lw.attn_k_norm, n_kv, head_dim, cfg.rms_eps);
            rope(&mut q, n_head, head_dim, pos, cfg.rope_theta);
            rope(&mut k, n_kv, head_dim, pos, cfg.rope_theta);
            // KV cache write — into *this layer's* slice, at position `pos`.
            write_kv(&mut self.kv_k[l], k, pos);
            write_kv(&mut self.kv_v[l], v, pos);
            // Causal attention over this layer's cache.
            let attn_out =
                attn(&q, &self.kv_k[l], &self.kv_v[l], n_head, n_kv, head_dim, pos, scale);
            // Output projection + residual.
            let o = lw.attn_output.gemv(&attn_out);
            for (xi, &oi) in x.iter_mut().zip(o.iter()) {
                *xi += oi;
            }
            // FFN pre-norm.
            let h = rmsnorm(&x, &lw.ffn_norm, cfg.rms_eps);
            // Gate / up projections, SwiGLU, down projection, residual.
            let gate = lw.ffn_gate.gemv(&h);
            let up = lw.ffn_up.gemv(&h);
            let act = swiglu(&gate, &up);
            let down = lw.ffn_down.gemv(&act);
            for (xi, &di) in x.iter_mut().zip(down.iter()) {
                *xi += di;
            }
        }

        // Final norm; the hidden state is the residual stream after this.
        let x = rmsnorm(&x, &self.weights.output_norm, cfg.rms_eps);
        Ok(x)
    }
}

impl Backend for CpuBackend {
    fn weight_bytes(&self) -> usize {
        self.weights.total_bytes()
    }

    fn ctx_len(&self) -> usize {
        self.max_seq
    }

    fn forward(
        &mut self,
        cfg: &Qwen3Config,
        token: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let x = self.step(cfg, token, pos)?;
        if want_logits {
            // Tied lm_head: logits = token_embd · hidden.
            Ok(Some(self.weights.token_embd.gemv(&x)))
        } else {
            Ok(None)
        }
    }

    fn embed(&mut self, cfg: &Qwen3Config, token: i32, pos: usize) -> Result<Vec<f32>> {
        self.step(cfg, token, pos)
    }
}

// ---------------------------------------------------------------------------
// tests (pure-Rust ops — no GPU or model needed, so these run in CI)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rmsnorm_normalizes_then_scales() {
        let x = vec![1.0f32, 2.0, 3.0, 4.0];
        let w = vec![1.0f32; 4];
        let y = rmsnorm(&x, &w, 1e-5);
        // mean(x²) = 30/4 = 7.5
        let scale = 1.0 / (7.5f32 + 1e-5).sqrt();
        for (i, &v) in y.iter().enumerate() {
            assert!((v - x[i] * scale).abs() < 1e-5, "elem {i}: {v}");
        }
    }

    #[test]
    fn rmsnorm_heads_are_independent() {
        // 2 heads of head_dim 2; head 1 is 3× head 0, so after normalization
        // both rows become identical.
        let mut x = vec![1.0f32, 1.0, 3.0, 3.0];
        let w = vec![1.0f32, 1.0];
        rmsnorm_heads(&mut x, &w, 2, 2, 1e-5);
        assert!((x[0] - x[2]).abs() < 1e-5);
        assert!((x[1] - x[3]).abs() < 1e-5);
        // head 0: mean(x²)=1 → scale≈1 → [1,1]
        assert!((x[0] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn rope_at_position_zero_is_identity() {
        let mut x = vec![1.0f32, 2.0, 3.0, 4.0]; // 1 head, head_dim 4
        rope(&mut x, 1, 4, 0, 5e6);
        for (i, &v) in x.iter().enumerate() {
            let expect = [1.0f32, 2.0, 3.0, 4.0][i];
            assert!((v - expect).abs() < 1e-6, "elem {i}: {v}");
        }
    }

    #[test]
    fn rope_preserves_norm() {
        // RoPE is a rotation; it must preserve the vector's L2 norm.
        let mut x = vec![0.3f32, -0.7, 0.5, 0.2]; // 1 head, head_dim 4
        let before: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        rope(&mut x, 1, 4, 7, 5e6);
        let after: f32 = x.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((before - after).abs() < 1e-5, "{before} vs {after}");
    }

    #[test]
    fn swiglu_is_silu_times_up() {
        let gate = vec![1.0f32, -1.0, 0.0];
        let up = vec![2.0f32; 3];
        let out = swiglu(&gate, &up);
        let silu = |g: f32| g / (1.0 + (-g).exp());
        assert!((out[0] - silu(1.0) * 2.0).abs() < 1e-6);
        assert!((out[1] - silu(-1.0) * 2.0).abs() < 1e-6);
        assert!(out[2].abs() < 1e-6); // silu(0) = 0
    }

    #[test]
    fn gemv_parallel_matches_serial_reference() {
        // F32 matrix, more rows than threads so chunking is exercised.
        let (cols, rows) = (64usize, 40usize);
        let w: Vec<f32> = (0..rows * cols).map(|i| ((i % 13) as f32 - 6.0) * 0.1).collect();
        let wb = crate::f32s_to_bytes(&w);
        let x: Vec<f32> = (0..cols).map(|i| ((i % 7) as f32 - 3.0) * 0.2).collect();
        let expect = refcpu::gemv(&wb, refcpu::F32, rows, cols, &x);
        let got = gemv_parallel(&wb, refcpu::F32, rows, cols, &x);
        assert_eq!(expect.len(), got.len());
        for (i, (&e, &g)) in expect.iter().zip(got.iter()).enumerate() {
            assert!((e - g).abs() < 1e-5, "row {i}: {e} vs {g}");
        }
    }

    #[test]
    fn attn_is_a_convex_combination_of_v() {
        // 1 query head, 1 kv head, head_dim 2, two positions.
        let q = vec![1.0f32, 0.0];
        let k_cache = vec![vec![1.0f32, 0.0], vec![0.0f32, 1.0]];
        let v_cache = vec![vec![10.0f32, 20.0], vec![30.0, 40.0]];
        let out = attn(&q, &k_cache, &v_cache, 1, 1, 2, 1, 1.0);
        // scores = [dot(q,k0), dot(q,k1)] = [1, 0]; softmax = [e/(e+1), 1/(e+1)]
        let e = (1.0f32).exp();
        let p0 = e / (e + 1.0);
        let p1 = 1.0 / (e + 1.0);
        assert!((out[0] - (p0 * 10.0 + p1 * 30.0)).abs() < 1e-5);
        assert!((out[1] - (p0 * 20.0 + p1 * 40.0)).abs() < 1e-5);
    }

    #[test]
    fn write_kv_indexes_and_overwrites() {
        let mut cache: Vec<Vec<f32>> = Vec::new();
        write_kv(&mut cache, vec![1.0, 2.0], 0);
        write_kv(&mut cache, vec![3.0, 4.0], 1);
        assert_eq!(cache[0], vec![1.0, 2.0]);
        assert_eq!(cache[1], vec![3.0, 4.0]);
        // Re-prefill overwrites in place (like the GPU cache_write at `pos`).
        write_kv(&mut cache, vec![9.0, 9.0], 0);
        assert_eq!(cache[0], vec![9.0, 9.0]);
        assert_eq!(cache.len(), 2);
    }
}