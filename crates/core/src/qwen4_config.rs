//! Qwen4-35B (`qwen4exp`) architecture config, read from `qwen4exp.*` GGUF metadata.
//!
//! Qwen4 is a hybrid: every 4th block (interval) is full attention, the rest are
//! SSM (gated-delta linear attention) blocks; all blocks carry a 256-expert MoE
//! (8 active + a shared expert) and 4-stream hyper-connections. Attention layers
//! additionally carry a lightning indexer (sparse top-k attention). This module
//! parses the full hyperparameter set the port needs; the forward pass that
//! consumes it is tracked in T-009.

use tezllm_gguf::{GgufFile, GgufValue};

use crate::{CoreError, Result};

/// Qwen4-35B (`qwen4exp`) hyperparameters.
#[derive(Debug, Clone)]
pub struct Qwen4Config {
    // --- core ---
    pub n_layer: usize,
    pub n_embd: usize,
    pub vocab_size: usize,
    pub context_length: usize,
    pub rms_eps: f32,

    // --- attention (full-attn layers) ---
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// Full-attention blocks every `full_attention_interval` layers (0-based:
    /// layer `i` is full-attn iff `i % interval == interval - 1` … see
    /// `is_full_attn`). Qwen4: interval 4, 11 of 41 layers.
    pub full_attention_interval: usize,

    // --- lightning indexer (full-attn layers) ---
    pub indexer_n_head: usize,
    pub indexer_key_dim: usize,
    pub indexer_top_k: usize,

    // --- RoPE (M-RoPE: rope dims split into sections) ---
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rope_sections: Vec<i32>,

    // --- MoE ---
    pub expert_count: usize,
    pub expert_used: usize,
    pub expert_ffn: usize,
    pub shared_ffn: usize,

    // --- SSM (gated-delta linear attention) ---
    pub ssm_inner: usize,
    pub ssm_state: usize,
    pub ssm_groups: usize,
    pub ssm_dt_rank: usize,
    pub ssm_conv_kernel: usize,

    // --- hyper-connections ---
    pub hc_count: usize,
    pub hc_low_rank: usize,

    // --- PLE (per-layer embedding, one block) ---
    pub ple_layers: Vec<i32>,
    pub ple_ngram: usize,
    pub ple_conv_kernel: usize,
    pub ple_heads_per_ngram: usize,
    pub ple_layer_multipliers: Vec<u64>,
    pub ple_head_offsets: Vec<u64>,
    pub ple_head_vocab_sizes: Vec<u64>,
    pub embedding_len_per_layer_input: usize,
    pub ple_eos_token_id: u64,
    pub ple_image_token_id: u64,

    // --- MTP (nextn) ---
    pub nextn_predict_layers: usize,

    /// Per-layer full-attn mask (len == n_layer): true for full-attention blocks.
    pub full_attn: Vec<bool>,
}

impl Qwen4Config {
    pub fn from_gguf(f: &GgufFile) -> Result<Self> {
        let u = |key: &str| {
            f.meta_u64(key)
                .ok_or_else(|| CoreError::Config(format!("missing metadata key `{key}`")))
        };
        let f32_of = |key: &str| {
            f.meta_f32(key)
                .ok_or_else(|| CoreError::Config(format!("missing metadata key `{key}`")))
        };
        let i32_arr = |key: &str| -> Result<Vec<i32>> {
            let a = f
                .meta_array(key)
                .ok_or_else(|| CoreError::Config(format!("missing array key `{key}`")))?;
            a.iter()
                .map(|v| match v {
                    GgufValue::I32(x) => Ok(*x),
                    GgufValue::U32(x) => Ok(*x as i32),
                    other => Err(CoreError::Config(format!(
                        "`{key}`: expected i32 array, got {other:?}"
                    ))),
                })
                .collect()
        };
        let u64_arr = |key: &str| -> Result<Vec<u64>> {
            let a = f
                .meta_array(key)
                .ok_or_else(|| CoreError::Config(format!("missing array key `{key}`")))?;
            a.iter()
                .map(|v| match v {
                    GgufValue::U64(x) => Ok(*x),
                    GgufValue::I32(x) => Ok(*x as u64),
                    other => Err(CoreError::Config(format!(
                        "`{key}`: expected u64 array, got {other:?}"
                    ))),
                })
                .collect()
        };

        let n_layer = u("qwen4exp.block_count")? as usize;
        let n_embd = u("qwen4exp.embedding_length")? as usize;
        let context_length = u("qwen4exp.context_length")? as usize;
        let rms_eps = f32_of("qwen4exp.attention.layer_norm_rms_epsilon")?;

        let n_head = u("qwen4exp.attention.head_count")? as usize;
        let n_head_kv = u("qwen4exp.attention.head_count_kv")? as usize;
        let head_dim = u("qwen4exp.attention.key_length")? as usize;
        let full_attention_interval = u("qwen4exp.full_attention_interval")? as usize;
        let value_length = u("qwen4exp.attention.value_length")?;
        if value_length != head_dim as u64 {
            return Err(CoreError::Config(format!(
                "key_length {head_dim} != value_length {value_length}"
            )));
        }

        let indexer_n_head = u("qwen4exp.attention.indexer.head_count")? as usize;
        let indexer_key_dim = u("qwen4exp.attention.indexer.key_length")? as usize;
        let indexer_top_k = u("qwen4exp.attention.indexer.top_k")? as usize;

        let rope_dim = u("qwen4exp.rope.dimension_count")? as usize;
        let rope_theta = f32_of("qwen4exp.rope.freq_base")?;
        let rope_sections = i32_arr("qwen4exp.rope.dimension_sections")?;

        let expert_count = u("qwen4exp.expert_count")? as usize;
        let expert_used = u("qwen4exp.expert_used_count")? as usize;
        let expert_ffn = u("qwen4exp.expert_feed_forward_length")? as usize;
        let shared_ffn = u("qwen4exp.expert_shared_feed_forward_length")? as usize;

        let ssm_inner = u("qwen4exp.ssm.inner_size")? as usize;
        let ssm_state = u("qwen4exp.ssm.state_size")? as usize;
        let ssm_groups = u("qwen4exp.ssm.group_count")? as usize;
        let ssm_dt_rank = u("qwen4exp.ssm.time_step_rank")? as usize;
        let ssm_conv_kernel = u("qwen4exp.ssm.conv_kernel")? as usize;

        let hc_count = u("qwen4exp.hyper_connection.count")? as usize;
        let hc_low_rank = u("qwen4exp.hyper_connection.low_rank")? as usize;

        let ple_layers = i32_arr("qwen4exp.ple.layers")?;
        let ple_ngram = u("qwen4exp.ple.ngram_size")? as usize;
        let ple_conv_kernel = u("qwen4exp.ple.conv_kernel")? as usize;
        let ple_heads_per_ngram = u("qwen4exp.ple.heads_per_ngram")? as usize;
        let ple_layer_multipliers = u64_arr("qwen4exp.ple.layer_multipliers")?;
        let ple_head_offsets = u64_arr("qwen4exp.ple.head_offsets")?;
        let ple_head_vocab_sizes = u64_arr("qwen4exp.ple.head_vocab_sizes")?;
        let embedding_len_per_layer_input =
            u("qwen4exp.embedding_length_per_layer_input")? as usize;
        let ple_eos_token_id = f.meta_u64("qwen4exp.ple.eos_token_id").unwrap_or(0);
        let ple_image_token_id = f.meta_u64("qwen4exp.ple.image_token_id").unwrap_or(0);

        let nextn_predict_layers = u("qwen4exp.nextn_predict_layers")? as usize;

        // Vocabulary size from the (tied) embedding table.
        let vocab_size = f.require_tensor("token_embd.weight")?.shape[0] as usize;

        // Full-attn mask: llama.cpp marks full-attention layers via
        // `attention.recurrent_layers` (false == full attention). Fall back to
        // the interval rule if the array is absent.
        let full_attn = match f.meta_array("qwen4exp.attention.recurrent_layers") {
            Some(arr) => arr
                .iter()
                .map(|v| match v {
                    GgufValue::Bool(b) => Ok(!b), // recurrent == SSM, not full-attn
                    other => Err(CoreError::Config(format!(
                        "recurrent_layers: expected bool, got {other:?}"
                    ))),
                })
                .collect::<Result<Vec<bool>>>()?,
            None => (0..n_layer)
                .map(|i| full_attention_interval > 0 && i % full_attention_interval == full_attention_interval - 1)
                .collect(),
        };
        if full_attn.len() != n_layer {
            return Err(CoreError::Config(format!(
                "recurrent_layers len {} != block_count {n_layer}",
                full_attn.len()
            )));
        }

        // Sanity: the k/v projection row counts must match the GQA head layout
        // (n_head_kv * head_dim). The q projection is *gated* — Qwen4 projects
        // q to n_head * head_dim * 2 (a per-head sigmoid gate, as in the
        // reference's `n_embd_head_k * n_head * 2`), so we only require it to
        // be a positive multiple of n_head * head_dim.
        let attn_idx = full_attn
            .iter()
            .position(|&b| b)
            .ok_or_else(|| CoreError::Config("no full-attention layer found".into()))?;
        let kv_dim = n_head_kv * head_dim;
        let k_rows = f.require_tensor(&format!("blk.{attn_idx}.attn_k.weight"))?.shape[0] as usize;
        if k_rows != kv_dim {
            return Err(CoreError::Config(format!(
                "attn_k rows {k_rows} != n_head_kv*head_dim {kv_dim}"
            )));
        }
        let v_rows = f.require_tensor(&format!("blk.{attn_idx}.attn_v.weight"))?.shape[0] as usize;
        if v_rows != kv_dim {
            return Err(CoreError::Config(format!(
                "attn_v rows {v_rows} != n_head_kv*head_dim {kv_dim}"
            )));
        }
        let q_rows = f.require_tensor(&format!("blk.{attn_idx}.attn_q.weight"))?.shape[0] as usize;
        let q_base = n_head * head_dim;
        if q_rows == 0 || q_rows % q_base != 0 {
            return Err(CoreError::Config(format!(
                "attn_q rows {q_rows} not a multiple of n_head*head_dim {q_base}"
            )));
        }

        Ok(Self {
            n_layer,
            n_embd,
            vocab_size,
            context_length,
            rms_eps,
            n_head,
            n_head_kv,
            head_dim,
            full_attention_interval,
            indexer_n_head,
            indexer_key_dim,
            indexer_top_k,
            rope_dim,
            rope_theta,
            rope_sections,
            expert_count,
            expert_used,
            expert_ffn,
            shared_ffn,
            ssm_inner,
            ssm_state,
            ssm_groups,
            ssm_dt_rank,
            ssm_conv_kernel,
            hc_count,
            hc_low_rank,
            ple_layers,
            ple_ngram,
            ple_conv_kernel,
            ple_heads_per_ngram,
            ple_layer_multipliers,
            ple_head_offsets,
            ple_head_vocab_sizes,
            embedding_len_per_layer_input,
            ple_eos_token_id,
            ple_image_token_id,
            nextn_predict_layers,
            full_attn,
        })
    }

    /// Is layer `i` a full-attention layer (vs an SSM layer)?
    #[inline]
    pub fn is_full_attn(&self, i: usize) -> bool {
        self.full_attn.get(i).copied().unwrap_or(false)
    }

    pub fn n_full_attn(&self) -> usize {
        self.full_attn.iter().filter(|&&b| b).count()
    }

    pub fn n_ssm(&self) -> usize {
        self.n_layer - self.n_full_attn()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parse the real Qwen4-35B model if present; otherwise skip. The model is
    /// gitignored, so this is a manual/bring-up check:
    ///   cargo test -p tezllm-core --release -- --ignored qwen4_config
    #[test]
    #[ignore]
    fn qwen4_config_parses_real_model() {
        // Resolve the workspace root from the crate dir so the test works no
        // matter where cargo runs it from. The model is gitignored, so this is
        // a manual/bring-up check (skip if absent).
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/", "..", "/..");
        let p1 = format!("{root}/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
        let p2 = format!("{root}/models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf");
        if !std::path::Path::new(&p1).exists() {
            eprintln!("skipping: {p1} not found");
            return;
        }
        let f = tezllm_gguf::GgufFile::open(&[p1.as_str(), p2.as_str()]).expect("open");
        let c = Qwen4Config::from_gguf(&f).expect("config");
        assert_eq!(c.n_layer, 41);
        assert_eq!(c.n_embd, 2048);
        assert_eq!(c.n_head, 16);
        assert_eq!(c.n_head_kv, 2);
        assert_eq!(c.head_dim, 256);
        assert_eq!(c.full_attention_interval, 4);
        assert_eq!(c.n_full_attn(), 11);
        assert_eq!(c.n_ssm(), 30);
        assert_eq!(c.expert_count, 256);
        assert_eq!(c.expert_used, 8);
        assert_eq!(c.expert_ffn, 512);
        assert_eq!(c.ssm_inner, 4096);
        assert_eq!(c.ssm_state, 128);
        assert_eq!(c.ssm_groups, 16);
        assert_eq!(c.ssm_dt_rank, 32);
        assert_eq!(c.hc_count, 4);
        assert_eq!(c.hc_low_rank, 256);
        assert_eq!(c.indexer_top_k, 2048);
        assert_eq!(c.vocab_size, 248320);
        assert_eq!(c.rope_sections.len(), 4);
        assert_eq!(c.ple_layers, vec![1]);
        // full-attn layers are 3, 7, 11, ... (interval 4, 0-based last-of-group)
        assert!(c.is_full_attn(3));
        assert!(c.is_full_attn(7));
        assert!(!c.is_full_attn(0));
        println!(
            "qwen4 config OK: {} layers ({} full-attn, {} SSM), vocab {}",
            c.n_layer,
            c.n_full_attn(),
            c.n_ssm(),
            c.vocab_size
        );
    }
}