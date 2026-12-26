//! Qwen3 architecture config, read from `qwen3.*` GGUF metadata.

use tezllm_gguf::GgufFile;

use crate::{CoreError, Result};

#[derive(Debug, Clone)]
pub struct Qwen3Config {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub n_ffn: usize,
    pub vocab_size: usize,
    /// RoPE base (Qwen3: 5e6).
    pub rope_theta: f32,
    /// Shared RMSNorm epsilon (`qwen3.attention.layer_norm_rms_epsilon`).
    pub rms_eps: f32,
    pub context_length: usize,
}

impl Qwen3Config {
    pub fn from_gguf(f: &GgufFile) -> Result<Self> {
        let u64_of = |key: &str| {
            f.meta_u64(key)
                .ok_or_else(|| CoreError::Config(format!("missing metadata key `{key}`")))
        };
        let f32_of = |key: &str| {
            f.meta_f32(key)
                .ok_or_else(|| CoreError::Config(format!("missing metadata key `{key}`")))
        };

        let n_layer = u64_of("qwen3.block_count")? as usize;
        let n_embd = u64_of("qwen3.embedding_length")? as usize;
        let n_head = u64_of("qwen3.attention.head_count")? as usize;
        let n_head_kv = u64_of("qwen3.attention.head_count_kv")? as usize;
        let head_dim = u64_of("qwen3.attention.key_length")? as usize;
        let n_ffn = u64_of("qwen3.feed_forward_length")? as usize;
        let context_length = u64_of("qwen3.context_length")? as usize;
        let rope_theta = f32_of("qwen3.rope.freq_base")?;
        let rms_eps = f32_of("qwen3.attention.layer_norm_rms_epsilon")?;

        // Vocabulary size comes from the (tied) embedding table.
        let vocab_size = f.require_tensor("token_embd.weight")?.shape[0] as usize;

        // Sanity: key_length must equal value_length, and the head layout must
        // match the q/k projection shapes.
        let value_length = u64_of("qwen3.attention.value_length")?;
        if value_length != head_dim as u64 {
            return Err(CoreError::Config(format!(
                "key_length {head_dim} != value_length {value_length}"
            )));
        }
        let q_rows = f.require_tensor("blk.0.attn_q.weight")?.shape[0] as usize;
        if q_rows != n_head * head_dim {
            return Err(CoreError::Config(format!(
                "attn_q rows {q_rows} != n_head*head_dim {}",
                n_head * head_dim
            )));
        }
        let k_rows = f.require_tensor("blk.0.attn_k.weight")?.shape[0] as usize;
        if k_rows != n_head_kv * head_dim {
            return Err(CoreError::Config(format!(
                "attn_k rows {k_rows} != n_head_kv*head_dim {}",
                n_head_kv * head_dim
            )));
        }

        Ok(Self {
            n_layer,
            n_embd,
            n_head,
            n_head_kv,
            head_dim,
            n_ffn,
            vocab_size,
            rope_theta,
            rms_eps,
            context_length,
        })
    }

    /// Floats per KV-cache row (one sequence position): `n_head_kv * head_dim`.
    pub fn kv_row_stride(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
}