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
    /// Snapshot the first `n_pos` positions of every layer's K and V
    /// (T-042 prefix checkpoint): K layers then V layers, each layer's
    /// first `n_pos * row_stride` elements, in buffer byte order.
    /// The result restores byte-identically via [`Self::restore_prefix`].
    pub fn snapshot_prefix(&self, n_pos: usize) -> Result<Vec<u8>> {
        let elem = if self.fp16 { 2 } else { 4 };
        let chunk = n_pos.checked_mul(self.row_stride).ok_or_else(|| crate::CoreError::Config("kv snapshot overflow".into()))? * elem;
        let mut out = Vec::with_capacity(2 * self.n_layer * chunk);
        for buf in [&self.k, &self.v] {
            for l in 0..self.n_layer {
                out.extend_from_slice(&buf.download_range(l * self.layer_stride() * elem, chunk)?);
            }
        }
        Ok(out)
    }

    /// Restore a [`Self::snapshot_prefix`] blob into the first `n_pos`
    /// positions of every layer. Returns an error on size mismatch.
    pub fn restore_prefix(&self, data: &[u8], n_pos: usize) -> Result<()> {
        let elem = if self.fp16 { 2 } else { 4 };
        let chunk = n_pos.checked_mul(self.row_stride).ok_or_else(|| crate::CoreError::Config("kv restore overflow".into()))? * elem;
        if data.len() != 2 * self.n_layer * chunk {
            return Err(crate::CoreError::Config(format!(
                "kv restore: expected {} bytes for {n_pos} positions, got {}",
                2 * self.n_layer * chunk,
                data.len()
            )));
        }
        for (i, buf) in [&self.k, &self.v].into_iter().enumerate() {
            for l in 0..self.n_layer {
                let off = (i * self.n_layer + l) * chunk;
                buf.copy_from_host_range(l * self.layer_stride() * elem, &data[off..off + chunk])?;
            }
        }
        Ok(())
    }

    /// Restore the first `n_pos` positions from a snapshot captured
    /// for `src_len` positions (`n_pos <= src_len`): the source blob
    /// has `src_len` positions per layer, only the first `n_pos` of
    /// each layer are copied. Used to reuse the shared prefix of a
    /// longer cached prompt.
    pub fn restore_prefix_partial(&self, data: &[u8], n_pos: usize, src_len: usize) -> Result<()> {
        let elem = if self.fp16 { 2 } else { 4 };
        let src_chunk = src_len.checked_mul(self.row_stride).ok_or_else(|| crate::CoreError::Config("kv restore overflow".into()))? * elem;
        let dst_chunk = n_pos.checked_mul(self.row_stride).ok_or_else(|| crate::CoreError::Config("kv restore overflow".into()))? * elem;
        if data.len() != 2 * self.n_layer * src_chunk {
            return Err(crate::CoreError::Config(format!(
                "kv restore_partial: expected {} bytes for src_len {src_len}, got {}",
                2 * self.n_layer * src_chunk,
                data.len()
            )));
        }
        for (i, buf) in [&self.k, &self.v].into_iter().enumerate() {
            for l in 0..self.n_layer {
                let off = (i * self.n_layer + l) * src_chunk;
                buf.copy_from_host_range(l * self.layer_stride() * elem, &data[off..off + dst_chunk])?;
            }
        }
        Ok(())
    }

    /// Base pointer for layer `l`'s V cache as fp16 (when `fp16`).
    #[inline]
    pub fn v_ptr_layer_fp16(&self, l: usize) -> *mut u16 {
        unsafe { self.v.ptr().cast::<u16>().add(l * self.layer_stride()) }
    }
}