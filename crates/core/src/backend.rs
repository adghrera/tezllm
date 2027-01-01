//! Compute-backend abstraction for [`Engine`](crate::Engine).
//!
//! The engine's generation loop (prefill, sampling, the KV-cache-aware chat
//! session) is backend-agnostic: it only needs a [`Backend`] that can run one
//! forward step. Two backends ship with tezllm:
//!
//! - **GPU** ([`GpuBackend`](crate::engine::GpuBackend)): the HIP kernels in
//!   `tezllm-hip` — the fast, default path.
//! - **CPU** ([`CpuBackend`](crate::cpu::CpuBackend)): a pure-Rust fallback
//!   built on `tezllm_hip::refcpu`, so tezllm runs on any machine, even
//!   without a supported AMD GPU / ROCm.
//!
//! Pick one with [`Engine::load_backend`](crate::Engine::load_backend), or let
//! [`Engine::load_auto`](crate::Engine::load_auto) choose (honouring
//! `TEZLLM_DEVICE` and falling back from GPU to CPU when no GPU is present).

use crate::config::Qwen3Config;
use crate::Result;

/// A device that can run the per-token forward pass.
///
/// Implementations own all device state (weights, KV cache, scratch buffers);
/// the engine drives them token by token. `forward` writes the token's K/V
/// into the backend's cache and, when `want_logits`, returns the logits for
/// the *next* token.
pub trait Backend: Send {
    /// Total bytes occupied by model weights on this backend.
    fn weight_bytes(&self) -> usize;

    /// Sequence positions this backend's KV cache can hold.
    fn ctx_len(&self) -> usize;

    /// Run one forward step: embed `token` at sequence position `pos`, write
    /// its K/V into the cache, and (if `want_logits`) return the logits for
    /// the next token. `cfg` is the (fixed) model geometry.
    fn forward(
        &mut self,
        cfg: &Qwen3Config,
        token: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>>;

    /// Run one forward step and return the **final hidden state** — the
    /// residual stream after the output norm, *before* the lm_head. Same
    /// KV-cache side effects as [`Self::forward`]. This is the embedding of
    /// `token` under last-token pooling.
    fn embed(&mut self, cfg: &Qwen3Config, token: i32, pos: usize) -> Result<Vec<f32>>;

    /// Forward a batch of tokens at consecutive positions starting at
    /// `start_pos`, returning the logits for the token after the last one
    /// when `want_logits` (else `None`). The default implementation runs
    /// the single-token [`Self::forward`] in sequence; backends with a
    /// batched (GEMM) path override it and report it via
    /// [`Self::supports_batch_prefill`].
    fn forward_batch(
        &mut self,
        cfg: &Qwen3Config,
        tokens: &[i32],
        start_pos: usize,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let mut logits = None;
        for (i, &tok) in tokens.iter().enumerate() {
            logits = self.forward(cfg, tok, start_pos + i, want_logits && i + 1 == tokens.len())?;
        }
        Ok(logits)
    }

    /// Whether this backend has a batched-prefill (GEMM) path worth using
    /// when `TEZLLM_PREFILL_GEMM` is set. Backends without one keep the
    /// per-token prefill regardless of the flag.
    /// Whether this backend has a screened greedy head (T-029). The
    /// engine's decode loop uses [`Backend::forward_argmax`] only when
    /// this returns true; the default is false.
    fn has_head_screen(&self) -> bool {
        false
    }

    /// Greedy decode step returning the argmax token directly (T-029):
    /// forwards `token` at `pos` and computes the next token without
    /// materializing the full logits row. Only valid for pure greedy
    /// generation (no penalties, no logprobs); callers must check
    /// [`Backend::has_head_screen`].
    fn forward_argmax(
        &mut self,
        _cfg: &crate::Qwen3Config,
        _token: i32,
        _pos: usize,
    ) -> crate::Result<i32> {
        Err(crate::CoreError::Config("forward_argmax unsupported".into()))
    }

    fn supports_batch_prefill(&self) -> bool {
        false
    }

    /// Select the active KV slot for single-token [`Self::forward`]
    /// calls (T-042 continuous batching). Default: single slot, no-op.
    fn set_slot(&mut self, _slot: usize) {}

    /// Number of KV slots this backend can hold concurrently.
    fn n_slots(&self) -> usize {
        1
    }

    /// Forward one token for each of several independent sequences in
    /// one batched pass: `rows` are `(token, pos, kv_slot)`; returns
    /// the logits after each row's token, in row order. The default
    /// runs [`Self::forward`] per row (correct, no weight sharing);
    /// the GPU backend batches the projections into one GEMM per
    /// layer. Used by the T-042 decode-prioritised scheduler.
    fn forward_multi(
        &mut self,
        cfg: &Qwen3Config,
        rows: &[(i32, usize, usize)],
    ) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(rows.len());
        for &(tok, pos, slot) in rows {
            self.set_slot(slot);
            out.push(
                self.forward(cfg, tok, pos, true)?
                    .ok_or_else(|| crate::CoreError::Config("missing logits".into()))?,
            );
        }
        Ok(out)
    }

    /// Snapshot the first `n_pos` positions of slot `slot`'s KV cache
    /// (T-042 prefix checkpoint). `None` when unsupported.
    fn snapshot_kv(&self, _slot: usize, _n_pos: usize) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }

    /// Restore a [`Self::snapshot_kv`] blob into slot `slot`.
    fn restore_kv(&mut self, _slot: usize, _data: &[u8], _n_pos: usize) -> Result<bool> {
        Ok(false)
    }

    /// Restore the first `n_pos` positions from a snapshot captured
    /// for `src_len` positions (shared-prefix reuse).
    fn restore_kv_partial(&mut self, _slot: usize, _data: &[u8], _n_pos: usize, _src_len: usize) -> Result<bool> {
        Ok(false)
    }

    /// Forward a batch of tokens and return the logits after **each** of
    /// them (one `Vec` per token, in order). Used by speculative decoding
    /// (T-013) to verify a whole draft in one batched pass. The default
    /// implementation runs [`Self::forward`] per token; batched backends
    /// override it with a GEMM pass over all rows at once.
    fn forward_batch_logits(
        &mut self,
        cfg: &Qwen3Config,
        tokens: &[i32],
        start_pos: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(tokens.len());
        for (i, &tok) in tokens.iter().enumerate() {
            out.push(
                self.forward(cfg, tok, start_pos + i, true)?
                    .ok_or_else(|| crate::CoreError::Config("missing logits".into()))?,
            );
        }
        Ok(out)
    }
}

/// Which backend the engine runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendKind {
    /// HIP GPU — requires a ROCm-equipped AMD GPU and compiled kernels.
    /// This is tezllm's fast, default path.
    Gpu,
    /// Pure-Rust CPU fallback (no GPU required); slower, but portable.
    Cpu,
}

impl BackendKind {
    /// Parse a backend name (case-insensitive): `"gpu"` or `"cpu"`.
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "gpu" | "hip" | "cuda" => Some(BackendKind::Gpu),
            "cpu" => Some(BackendKind::Cpu),
            _ => None,
        }
    }

    /// The backend named by the `TEZLLM_DEVICE` env var, if any. Unset (or
    /// unrecognised) means "prefer the GPU" — the historical default.
    pub fn from_env() -> Option<Self> {
        std::env::var("TEZLLM_DEVICE").ok().and_then(|s| Self::parse(&s))
    }
}

impl std::fmt::Display for BackendKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BackendKind::Gpu => f.write_str("gpu"),
            BackendKind::Cpu => f.write_str("cpu"),
        }
    }
}