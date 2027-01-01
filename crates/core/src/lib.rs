//! tezllm inference runtime: Qwen3 forward pass, KV cache, sampling.
//!
//! Layers:
//! - [`config`]: [`Qwen3Config`] parsed from `qwen3.*` GGUF metadata.
//! - [`weights`]: uploads every tensor to GPU memory ([`weights::Weights`]).
//! - [`kv_cache`]: fp32 KV cache ([`kv_cache::KvCache`]).
//! - [`backend`]: the [`Backend`] abstraction + [`BackendKind`] (GPU / CPU)
//!   selection.
//! - [`engine`]: [`Engine`] — the backend-agnostic generation loop, and the
//!   default [`GpuBackend`](engine::GpuBackend) over the HIP kernels.
//! - [`cpu`]: [`CpuBackend`](cpu::CpuBackend) — a pure-Rust fallback backend.
//! - [`sampler`]: greedy / temperature / top-k / top-p sampling.
//! - [`chat`]: hardcoded Qwen3 instruct chat template.

pub mod backend;
pub mod batch;
pub mod chat;
pub mod config;
pub mod cpu;
pub mod engine;
pub mod kv_cache;
pub mod pool;
pub mod qwen4;
pub mod qwen4_config;
pub mod sampler;
pub mod weights;

pub use backend::{Backend, BackendKind};
pub use config::Qwen3Config;
pub use qwen4_config::Qwen4Config;
pub use engine::{ChatReply, ChatSession, Engine, GenOutput, GenStats};
pub use qwen4::{Qwen4ChatSession, Qwen4Engine};
pub use sampler::{
    apply_logit_bias, apply_penalties, log_softmax_at, top_logprobs, GenParams, Sampler,
    TokenLogprob,
};
pub use tezllm_tokenizer::Tokenizer;

use tezllm_gguf::GgufError;
use tezllm_tokenizer::TokError;

#[derive(Debug, thiserror::Error)]
pub enum CoreError {
    #[error("gguf: {0}")]
    Gguf(#[from] GgufError),
    #[error("hip: {0}")]
    Hip(#[from] tezllm_hip::Error),
    #[error("tokenizer: {0}")]
    Tok(#[from] TokError),
    #[error("config: {0}")]
    Config(String),
    #[error("tensor '{name}' has dtype {dtype} which no kernel supports")]
    UnsupportedDtype { name: String, dtype: u32 },
    #[error("context overflow: position {pos} exceeds max_seq {max}")]
    CtxOverflow { pos: usize, max: usize },
    #[error("empty prompt")]
    EmptyPrompt,
    #[error("MTP nextn block not loaded (TEZLLM_QWEN4_MTP not set)")]
    MissingNextn,
    #[error("chat template: {0}")]
    ChatTemplate(String),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, CoreError>;

/// Little-endian f32 slice <-> bytes (device readback / upload).
pub fn bytes_to_f32s(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

pub fn f32s_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}