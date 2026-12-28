//! fp32 KV cache: `[n_layer, max_seq, n_head_kv, head_dim]` per K and V.
//!
//! Every transformer layer owns an independent K/V slice; sharing one buffer
//! across layers makes each layer overwrite the previous layer's K/V at the
//! same sequence position, corrupting causal attention for every token but the
//! first. The per-layer base pointer is `layer_stride = max_seq * row_stride`
//! floats past the previous layer's.

use tezllm_hip::Buffer;

use crate::Result;

pub struct KvCache {
    pub k: Buffer,
    pub v: Buffer,
    pub max_seq: usize,
    pub n_layer: usize,
    /// Elements between consecutive sequence positions: `n_head_kv * head_dim`.
    pub row_stride: usize,
    /// When true, the cache stores fp16 (half the bytes); `row_stride` is
    /// still counted in elements.
    pub fp16: bool,
}

impl KvCache {
    pub fn new(max_seq: usize, n_layer: usize, n_head_kv: usize, head_dim: usize) -> Result<Self> {
        Self::new_with_dtype(max_seq, n_layer, n_head_kv, head_dim, false)
    }

    pub fn new_with_dtype(
        max_seq: usize,
        n_layer: usize,
        n_head_kv: usize,
        head_dim: usize,
        fp16: bool,
    ) -> Result<Self> {
        let row_stride = n_head_kv * head_dim;
        let bytes = n_layer
            .checked_mul(max_seq)
            .and_then(|n| n.checked_mul(row_stride))
            .and_then(|n| n.checked_mul(if fp16 { 2 } else { 4 }))
            .ok_or_else(|| crate::CoreError::Config("KV cache size overflow".into()))?;
        Ok(Self {
            k: Buffer::alloc(bytes)?,
            v: Buffer::alloc(bytes)?,
            max_seq,
            n_layer,
            row_stride,
            fp16,
        })
    }

    /// Floats between the start of one layer's cache and the next:
    /// `max_seq * row_stride`.
    #[inline]
    pub fn layer_stride(&self) -> usize {
        self.max_seq * self.row_stride
    }

    #[inline]
    pub fn k_ptr(&self) -> *mut f32 {
        self.k.ptr().cast::<f32>()
    }
    #[inline]
    pub fn v_ptr(&self) -> *mut f32 {
        self.v.ptr().cast::<f32>()
    }

    /// Base pointer for layer `l`'s K cache.
    #[inline]
    pub fn k_ptr_layer(&self, l: usize) -> *mut f32 {
        unsafe { self.k_ptr().add(l * self.layer_stride()) }
    }
    /// Base pointer for layer `l`'s V cache.
    #[inline]
    pub fn v_ptr_layer(&self, l: usize) -> *mut f32 {
        unsafe { self.v_ptr().add(l * self.layer_stride()) }
    }
    /// Base pointer for layer `l`'s K cache as fp16 (when `fp16`).
    #[inline]
    pub fn k_ptr_layer_fp16(&self, l: usize) -> *mut u16 {
        unsafe { self.k.ptr().cast::<u16>().add(l * self.layer_stride()) }
    }
    /// Base pointer for layer `l`'s V cache as fp16 (when `fp16`).
    #[inline]
    pub fn v_ptr_layer_fp16(&self, l: usize) -> *mut u16 {
        unsafe { self.v.ptr().cast::<u16>().add(l * self.layer_stride()) }
    }
}