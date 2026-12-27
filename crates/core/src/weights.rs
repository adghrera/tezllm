//! Uploads every model tensor to GPU memory, keeping its layout metadata.

use std::ffi::c_void;

use tezllm_gguf::{GGUFType, GgufFile};
use tezllm_hip::{refcpu, Buffer};

use crate::Result;

/// One tensor resident on the device, with the layout the kernels need.
pub struct WeightTensor {
    pub buf: Buffer,
    /// HIP/GGUF dtype code (see [`tezllm_hip::refcpu`]).
    pub dtype: i32,
    pub rows: usize,
    pub cols: usize,
}

impl WeightTensor {
    fn upload(f: &GgufFile, name: &str) -> Result<Self> {
        let t = f.require_tensor(name)?;
        let bytes = f.tensor_data(t)?;
        let buf = Buffer::upload(bytes)?;
        let (rows, cols) = t.rows_cols()?;
        let dtype = hip_dtype(t.dtype)
            .ok_or_else(|| crate::CoreError::UnsupportedDtype {
                name: name.to_string(),
                dtype: t.dtype as u32,
            })?;
        Ok(Self { buf, dtype, rows: rows as usize, cols: cols as usize })
    }

    #[inline]
    pub fn ptr(&self) -> *const c_void {
        self.buf.ptr().cast_const()
    }

    /// Device bytes for a 1-D tensor of `n` floats (norms, biases).
    #[inline]
    pub fn f32_ptr(&self) -> *const f32 {
        self.buf.ptr().cast::<f32>()
    }
}

/// Map a GGUF dtype to the kernel/refcpu dtype code, or `None` if unsupported.
/// Shared by the GPU backend (`weights`) and the CPU backend (`cpu`).
pub(crate) fn hip_dtype(t: GGUFType) -> Option<i32> {
    Some(match t {
        GGUFType::F32 => refcpu::F32,
        GGUFType::F16 => refcpu::F16,
        GGUFType::BF16 => refcpu::BF16,
        GGUFType::Q4_0 => refcpu::Q4_0,
        GGUFType::Q8_0 => refcpu::Q8_0,
        GGUFType::Q4_K => refcpu::Q4_K,
        GGUFType::Q5_K => refcpu::Q5_K,
        GGUFType::Q6_K => refcpu::Q6_K,
        GGUFType::IQ4_NL => refcpu::IQ4_NL,
        _ => return None,
    })
}

/// Per-transformer-block weights.
///
/// Q/K/V and gate/up are kept as separate tensors: mixed-quant GGUF files
/// (e.g. Qwen3-4B Q4_K_M, where `attn_q`/`attn_k` are Q4_K but `attn_v` is
/// Q6_K) do not share a dtype, so they cannot be fused into one GEMV. Each
/// tensor gets its own kernel launch; the results are identical to a fused
/// launch (rows are independent), just with a few more launches per layer.
pub struct LayerWeights {
    pub attn_norm: WeightTensor,
    pub attn_q: WeightTensor,
    pub attn_k: WeightTensor,
    pub attn_v: WeightTensor,
    pub attn_output: WeightTensor,
    pub attn_q_norm: WeightTensor,
    pub attn_k_norm: WeightTensor,
    pub ffn_norm: WeightTensor,
    pub ffn_gate: WeightTensor,
    pub ffn_up: WeightTensor,
    pub ffn_down: WeightTensor,
}

impl LayerWeights {
    fn upload(f: &GgufFile, idx: usize) -> Result<Self> {
        let g = |suffix: &str| WeightTensor::upload(f, &format!("blk.{idx}.{suffix}"));
        Ok(Self {
            attn_norm: g("attn_norm.weight")?,
            attn_q: g("attn_q.weight")?,
            attn_k: g("attn_k.weight")?,
            attn_v: g("attn_v.weight")?,
            attn_output: g("attn_output.weight")?,
            attn_q_norm: g("attn_q_norm.weight")?,
            attn_k_norm: g("attn_k_norm.weight")?,
            ffn_norm: g("ffn_norm.weight")?,
            ffn_gate: g("ffn_gate.weight")?,
            ffn_up: g("ffn_up.weight")?,
            ffn_down: g("ffn_down.weight")?,
        })
    }
}

/// All model weights on the device.
pub struct Weights {
    /// Tied embedding / lm_head table, `[vocab, n_embd]`.
    pub token_embd: WeightTensor,
    pub output_norm: WeightTensor,
    pub layers: Vec<LayerWeights>,
}

impl Weights {
    pub fn upload(f: &GgufFile, n_layer: usize) -> Result<Self> {
        let mut layers = Vec::with_capacity(n_layer);
        for i in 0..n_layer {
            layers.push(LayerWeights::upload(f, i)?);
        }
        Ok(Self {
            token_embd: WeightTensor::upload(f, "token_embd.weight")?,
            output_norm: WeightTensor::upload(f, "output_norm.weight")?,
            layers,
        })
    }

    /// Total device bytes occupied by weights (for logging / memory checks).
    pub fn total_bytes(&self) -> usize {
        let mut n = self.token_embd.buf.size() + self.output_norm.buf.size();
        for l in &self.layers {
            n += l.attn_norm.buf.size()
                + l.attn_q.buf.size()
                + l.attn_k.buf.size()
                + l.attn_v.buf.size()
                + l.attn_output.buf.size()
                + l.attn_q_norm.buf.size()
                + l.attn_k_norm.buf.size()
                + l.ffn_norm.buf.size()
                + l.ffn_gate.buf.size()
                + l.ffn_up.buf.size()
                + l.ffn_down.buf.size();
        }
        n
    }
}