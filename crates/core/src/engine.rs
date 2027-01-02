//! The inference engine: a backend-agnostic generation loop over a pluggable
//! [`Backend`].
//!
//! [`Engine`] owns the model config, the tokenizer, and a compute backend
//! (GPU or CPU). Its generation logic — prefill, sampling, stop handling, and
//! the KV-cache-aware [`ChatSession`] — is backend-agnostic: it only needs the
//! backend to run one forward step per token.
//!
//! The default [`GpuBackend`] runs the per-token forward pass over the HIP
//! kernels: embed → per-layer (pre-norm → QKV → per-head QK-norm → RoPE →
//! KV-cache write → causal attention → o-proj → residual → pre-norm →
//! gate/up → SwiGLU → down → residual) → final norm → tied lm_head.
//! Activations and the KV cache are fp32; weights stay quantized on-device and
//! are dequantized inside the GEMV kernel. Single-token (GEMV) decode — the P0
//! correctness-first path; batching/prefill fusion is P4 work.
//!
//! The pure-Rust CPU fallback lives in [`crate::cpu`].

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use tezllm_gguf::GgufFile;
use tezllm_hip::{self as hip, Buffer, Device};
use tezllm_tokenizer::Tokenizer;

use crate::backend::{Backend, BackendKind};
use crate::chat;
use crate::config::Qwen3Config;
use crate::cpu::CpuBackend;
use crate::kv_cache::KvCache;
use crate::sampler::{
    apply_logit_bias, apply_penalties, log_softmax_at, top_logprobs, GenParams, Sampler,
    TokenLogprob,
};
use crate::weights::Weights;
use crate::{bytes_to_f32s, CoreError, Result};

// ---------------------------------------------------------------------------
// GPU backend — the HIP kernels (the default, fast path)
// ---------------------------------------------------------------------------

/// f32 pointer into a device buffer.
#[inline]
fn fp(buf: &Buffer) -> *mut f32 {
    buf.ptr().cast::<f32>()
}

/// MMVQ-style Q4_K GEMV (T-019), behind `TEZLLM_GEMV_MMVQ=1` (default
/// off). Qwen3-only: only this backend's forward calls it, so Qwen4's
/// GEMV paths are unaffected. Falls back to the warp-per-row GEMV when
/// the shape is not a large-row Q4_K matrix.
fn mmvq_enabled() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| std::env::var("TEZLLM_GEMV_MMVQ").is_ok())
}

/// Fused QK front-end (T-025): one launch for q/k norm + RoPE + cache
/// writes instead of six. Default off.
fn fuse_qk_enabled() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| std::env::var("TEZLLM_FUSE_QK").is_ok())
}

/// Single MMVQ launch per QKV / gate-up group (T-026). Default off.
fn gemv_group_enabled() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| std::env::var("TEZLLM_GEMV_GROUP").is_ok())
}

/// T-037 mode specialization: split a mixed-dtype group into contiguous
/// same-dtype runs — single-job runs use the standalone MMVQ kernel,
/// multi-job runs use the mode-specialized group kernel (each variant
/// carries only its dtype's inlined row body). Default off.
fn group_spec_enabled() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| std::env::var("TEZLLM_T037_GROUP_SPEC").is_ok())
}

/// Q4_K MMVQ with 2 warps per row (T-027). Default off.
fn mmvq_2warp_enabled() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| std::env::var("TEZLLM_MMVQ_2WARP").is_ok())
}

/// Screened greedy output head (T-029). Default off.
fn head_screen_enabled() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| std::env::var("TEZLLM_HEAD_SCREEN").is_ok())
}

/// Weight read-ahead on a side stream (T-030). Default off.
fn readahead_enabled() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| std::env::var("TEZLLM_READAHEAD").is_ok())
}

/// Read-ahead slice size in MiB (T-030); default 12 (gufo's best of 4/8/12
/// with a 32 MB L2).
fn readahead_mb() -> usize {
    static ONCE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| {
        std::env::var("TEZLLM_READAHEAD_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(12)
    })
}

/// Persistent Q4_K GEMV (T-028 fallback). Default off.
fn persistent_enabled() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| std::env::var("TEZLLM_PERSISTENT").is_ok())
}

fn gemv(
    w: *const std::ffi::c_void,
    dtype: i32,
    rows: usize,
    cols: usize,
    x: *const f32,
    y: *mut f32,
) -> Result<()> {
    if persistent_enabled() && dtype == 12 && cols % 256 == 0 {
        // Persistent Q4_K (T-028): stage x once per block, loop over rows.
        thread_local! {
            static BUFS: std::cell::RefCell<std::collections::HashMap<usize, (Buffer, Buffer)>> =
                std::cell::RefCell::new(std::collections::HashMap::new());
        }
        let (qx_ptr, xs_ptr) = BUFS.with(|bufs| {
            let mut bufs = bufs.borrow_mut();
            let entry = bufs.entry(cols).or_insert_with(|| {
                (
                    Buffer::alloc(cols).expect("persistent qx"),
                    Buffer::alloc(cols / 32 * 4).expect("persistent xs"),
                )
            });
            (entry.0.ptr().cast::<i8>(), entry.1.ptr().cast::<f32>())
        });
        if unsafe { hip::quantize_x8(x, qx_ptr, xs_ptr, cols) }.is_ok()
            && unsafe { hip::gemv_q4k_mmvq_persistent(w, rows, cols, qx_ptr, xs_ptr, y) }.is_ok()
        {
            return Ok(());
        }
    }
    if mmvq_2warp_enabled() && dtype == 12 && cols % 256 == 0 {
        // 2-warp-per-row Q4_K (T-027): quantize then dot with the pair kernel.
        // Scratch sized per cols (q/o use different widths); keyed cache.
        thread_local! {
            static BUFS: std::cell::RefCell<std::collections::HashMap<usize, (Buffer, Buffer)>> =
                std::cell::RefCell::new(std::collections::HashMap::new());
        }
        let (qx_ptr, xs_ptr) = BUFS.with(|bufs| {
            let mut bufs = bufs.borrow_mut();
            let entry = bufs.entry(cols).or_insert_with(|| {
                (
                    Buffer::alloc(cols).expect("2warp qx"),
                    Buffer::alloc(cols / 32 * 4).expect("2warp xs"),
                )
            });
            (entry.0.ptr().cast::<i8>(), entry.1.ptr().cast::<f32>())
        });
        if unsafe { hip::quantize_x8(x, qx_ptr, xs_ptr, cols) }.is_ok()
            && unsafe { hip::gemv_q4k_mmvq_2warp(w, rows, cols, qx_ptr, xs_ptr, y) }.is_ok()
        {
            return Ok(());
        }
    }
    if mmvq_enabled()
        && ((dtype == 12 || dtype == 14) && cols % 256 == 0 || dtype == 8 && cols % 128 == 0)
    {
        // SAFETY: same pointer validity requirements as hip::gemv.
        if unsafe { hip::gemv_mmvq(w, dtype, rows, cols, x, y) }.is_ok() {
            return Ok(());
        }
    }
    // SAFETY: same pointer validity requirements as hip::gemv.
    unsafe { hip::gemv(w, dtype, rows, cols, x, y) }.map_err(Into::into)
}

/// Several GEMVs over one shared input `x` (q/k/v or gate/up), with the
/// MMVQ activation quantized once into `qx`/`xs` for the whole group
/// (T-019). Falls back to the warp-per-row GEMV per job when MMVQ is off
/// or any job is not a Q4_K/Q6_K shape with cols % 256 == 0.
fn gemv_mmvq_group(
    qx: &Buffer,
    xs: &Buffer,
    desc_buf: &mut Buffer,
    cum_buf: &mut Buffer,
    desc_cache: &mut Vec<u8>,
    cum_cache: &mut Vec<i32>,
    x: *const f32,
    cols: usize,
    jobs: &[(*const std::ffi::c_void, i32, usize, *mut f32)],
) -> Result<()> {
    if mmvq_enabled() && gemv_group_enabled() && cols % 256 == 0
        && !jobs.is_empty()
        && jobs.iter().all(|(_, d, _, _)| *d == 12 || *d == 14)
        && unsafe { hip::quantize_x8(x, qx.ptr().cast(), xs.ptr().cast(), cols) }.is_ok()
    {
        if group_spec_enabled() {
            // T-037 mode specialization: split the group into contiguous
            // runs of one dtype. Single-job runs go through the standalone
            // MMVQ kernel; multi-job runs launch the mode-specialized group
            // kernel (fixed_mode), so no kernel carries both row bodies.
            // The quantization above serves every run; descriptor uploads
            // here are fresh each call (the shared cache slot alternates
            // between call sites and never hits for mixed groups anyway).
            let mut i = 0;
            while i < jobs.len() {
                let mut j = i + 1;
                while j < jobs.len() && jobs[j].1 == jobs[i].1 {
                    j += 1;
                }
                let run = &jobs[i..j];
                let ok = if run.len() == 1 {
                    let &(w, d, rows, y) = &run[0];
                    // SAFETY: same pointer validity requirements as hip::gemv.
                    unsafe {
                        hip::gemv_mmvq_preq(w, d, rows, cols, qx.ptr().cast(), xs.ptr().cast(), y)
                    }
                    .is_ok()
                } else {
                    let fixed_mode = if run[0].1 == 12 { 0 } else { 1 };
                    let mut descs: Vec<tezllm_hip::MmvqGroupDesc> =
                        Vec::with_capacity(run.len());
                    let mut cum: Vec<i32> = vec![0];
                    let mut ok = true;
                    for &(w, d, rows, y) in run {
                        match tezllm_hip::refcpu::row_bytes(d, cols) {
                            Some(rb) => {
                                descs.push(tezllm_hip::MmvqGroupDesc {
                                    w,
                                    y,
                                    row_bytes: rb as i64,
                                    rows: rows as i32,
                                    cols: cols as i32,
                                    mode: if d == 12 { 0 } else { 1 },
                                    n_blocks: (cols / 256) as i32,
                                });
                                cum.push(*cum.last().unwrap() + rows as i32);
                            }
                            None => {
                                ok = false;
                                break;
                            }
                        }
                    }
                    ok && {
                        let desc_bytes = unsafe {
                            std::slice::from_raw_parts(
                                descs.as_ptr().cast::<u8>(),
                                std::mem::size_of::<tezllm_hip::MmvqGroupDesc>() * descs.len(),
                            )
                        };
                        // SAFETY: same pointer validity requirements as hip::gemv.
                        unsafe {
                            hip::memcpy_h2d(
                                desc_buf.ptr(),
                                desc_bytes.as_ptr().cast(),
                                desc_bytes.len(),
                            )
                            .is_ok()
                                && hip::memcpy_h2d(
                                    cum_buf.ptr(),
                                    cum.as_ptr().cast(),
                                    cum.len() * 4,
                                )
                                .is_ok()
                                && hip::gemv_mmvq_group(
                                    desc_buf.ptr().cast(),
                                    cum_buf.ptr().cast(),
                                    run.len(),
                                    *cum.last().unwrap() as usize,
                                    qx.ptr().cast(),
                                    xs.ptr().cast(),
                                    cols,
                                    fixed_mode,
                                )
                                .is_ok()
                        }
                    }
                };
                if !ok {
                    // This run could not launch: fall back to the generic
                    // GEMV per job, then continue with the remaining runs.
                    for &(w, d, rows, y) in run {
                        // SAFETY: same pointer validity requirements as hip::gemv.
                        unsafe { hip::gemv(w, d, rows, cols, x, y) }.map_err(CoreError::from)?;
                    }
                }
                i = j;
            }
            return Ok(());
        }
        // One descriptor launch for the whole group (T-026).
        let mut descs: Vec<tezllm_hip::MmvqGroupDesc> = Vec::with_capacity(jobs.len());
        let mut cum: Vec<i32> = vec![0];
        for &(w, d, rows, y) in jobs {
            let rb = tezllm_hip::refcpu::row_bytes(d, cols).ok_or_else(|| CoreError::Config(format!("gemv_mmvq_group: row_bytes dtype {d}")))?;
            descs.push(tezllm_hip::MmvqGroupDesc {
                w,
                y,
                row_bytes: rb as i64,
                rows: rows as i32,
                cols: cols as i32,
                mode: if d == 12 { 0 } else { 1 },
                n_blocks: (cols / 256) as i32,
            });
            cum.push(cum.last().unwrap() + rows as i32);
        }
        // Descriptor bytes repeat every token; skip the sync upload when
        // the bytes are unchanged (T-026 cache).
        let desc_bytes = unsafe {
            std::slice::from_raw_parts(
                descs.as_ptr().cast::<u8>(),
                std::mem::size_of::<tezllm_hip::MmvqGroupDesc>() * descs.len(),
            )
            .to_vec()
        };
        let need_upload = *desc_cache != desc_bytes || *cum_cache != cum;
        let ok = unsafe {
            (need_upload
                && hip::memcpy_h2d(desc_buf.ptr(), desc_bytes.as_ptr().cast(), desc_bytes.len()).is_ok()
                && hip::memcpy_h2d(cum_buf.ptr(), cum.as_ptr().cast(), cum.len() * 4).is_ok())
                || !need_upload
        } && unsafe {
            hip::gemv_mmvq_group(
                desc_buf.ptr().cast(),
                cum_buf.ptr().cast(),
                jobs.len(),
                *cum.last().unwrap() as usize,
                qx.ptr().cast(),
                xs.ptr().cast(),
                cols,
                -1,
            )
            .is_ok()
        };
        if ok {
            *desc_cache = desc_bytes;
            *cum_cache = cum;
            return Ok(());
        }
        // Fall through to the per-tensor launches below.
    }
    if mmvq_enabled()
        && ((cols % 256 == 0 && jobs.iter().all(|(_, d, _, _)| *d == 12 || *d == 14))
            || (cols % 128 == 0 && jobs.iter().all(|(_, d, _, _)| *d == 8)))
        && unsafe { hip::quantize_x8(x, qx.ptr().cast(), xs.ptr().cast(), cols) }.is_ok()
    {
        for &(w, d, rows, y) in jobs {
            // SAFETY: same pointer validity requirements as hip::gemv.
            if unsafe { hip::gemv_mmvq_preq(w, d, rows, cols, qx.ptr().cast(), xs.ptr().cast(), y) }
                .is_err()
            {
                // SAFETY: same pointer validity requirements as hip::gemv.
                unsafe { hip::gemv(w, d, rows, cols, x, y) }.map_err(CoreError::from)?;
            }
        }
        return Ok(());
    }
    for &(w, d, rows, y) in jobs {
        // SAFETY: same pointer validity requirements as hip::gemv.
        unsafe { hip::gemv(w, d, rows, cols, x, y) }.map_err(CoreError::from)?;
    }
    Ok(())
}

/// The default backend: the per-token forward pass over the HIP kernels.
pub struct GpuBackend {
    weights: Weights,
    /// Per-sequence dense KV caches (T-042): one slot per concurrent
    /// sequence. Slot 0 is the single-stream cache; extra slots are
    /// allocated only when `TEZLLM_BATCH` is set at load time.
    kvs: Vec<KvCache>,
    /// Active KV slot for single-token `step()` calls.
    active_kv: usize,

    // Scratch activation buffers (device, fp32), reused across tokens/layers.
    x: Buffer,        // [n_embd]            residual stream
    h: Buffer,        // [n_embd]            normed input to a projection
    // Fused projections: one GEMV each over the concatenated weight.
    // qkv = [q | k | v] laid out contiguously; gu = [gate | up].
    qkv: Buffer,      // [qdim + 2*kvdim]
    gu: Buffer,       // [2*n_ffn]
    attn_out: Buffer, // [n_head*head_dim]
    /// Split-K attention partials: [MAX_ATTN_SPLITS][n_head][head_dim].
    attn_partial: Buffer,
    /// Split-K attention (m, l) per tile/head: [MAX_ATTN_SPLITS][n_head][2].
    attn_ml: Buffer,
    o: Buffer,        // [n_embd]            o-proj output
    act: Buffer,      // [n_ffn]             swiglu output
    down: Buffer,     // [n_embd]            ffn down output
    logits: Buffer,   // [vocab]
    // MMVQ shared-quantization scratch (T-019): int8 activation + per-32
    // scales, sized for the widest input (n_ffn). One quantization serves
    // the q/k/v or gate/up group over the same input vector.
    qx: Buffer,       // [max(n_embd, n_ffn)] int8
    xs: Buffer,       // [max(n_embd, n_ffn) / 32] fp32 scales
    /// MMVQ group descriptors (T-026): up to 4 jobs, prefix sums.
    mmvq_desc: Buffer, // [4] MmvqGroupDesc
    mmvq_cum: Buffer,  // [5] i32
    /// Last uploaded descriptor bytes (T-026): descriptors repeat every
    /// token, so re-uploading them per group costs a sync copy each time.
    mmvq_desc_cache: Vec<u8>,
    mmvq_cum_cache: Vec<i32>,
    /// Dummy scratch for the read-ahead kernel (T-030).
    readahead_dummy: Buffer,
    // Batched-prefill scratch (T-015/T-038): [MAX_CHUNK][...] row-major matrices.
    // Only used when TEZLLM_PREFILL_GEMM is set; the single-token path never
    // touches them, so disabling the flag restores the old behaviour exactly.
    xb: Buffer,       // [MAX_CHUNK][n_embd]
    hb: Buffer,       // [MAX_CHUNK][n_embd]
    qkvb: Buffer,     // [MAX_CHUNK][qdim + 2*kvdim]
    gub: Buffer,      // [MAX_CHUNK][2*n_ffn]
    attn_out_b: Buffer, // [MAX_CHUNK][qdim]
    ob: Buffer,       // [MAX_CHUNK][n_embd]
    actb: Buffer,     // [MAX_CHUNK][n_ffn]
    downb: Buffer,    // [MAX_CHUNK][n_embd]
    logits_b: Buffer, // [MAX_CHUNK][vocab] (batched lm_head for spec decode)
    /// Device scalars read by the step kernels: [token, pos] as i32. The
    /// HIP-graph capture (T-016) bakes the kernel sequence once; only
    /// these two values change per token, so they live in device memory
    /// and are uploaded with one small copy before each launch.
    scalars: Buffer,
    /// Captured HIP graph of one `step()` (T-016), behind
    /// `TEZLLM_HIP_GRAPHS=1` (default off). `graph_failed` latches a
    /// capture/instantiate error so the plain launch path takes over.
    graph_exec: Option<u64>,
    graph_failed: bool,
    /// Screened greedy output head (T-029), built at load when
    /// `TEZLLM_HEAD_SCREEN=1` and the (tied) lm_head is Q6_K. `None`
    /// otherwise; decode then uses the full-head GEMV.
    head_screen: Option<Box<HeadScreen>>,
}

/// Device state for the screened output head (T-029).
struct HeadScreen {
    sketch: Buffer,   // [rows * (cols/4 + cols/32)] 2-bit dithered sketch
    u: Buffer,        // [rows] upper bounds
    best: Buffer,     // [ceil(rows/16)] nomination words
    prep: Buffer,     // [3 * cols/32] per-token dot coefficients
    scalars: Buffer,  // [4] threshold, n0, count, overflow
    list: Buffer,     // [CAP] candidate rows
    out_rows: Buffer, // [CAP+1] exact-pass row ids
    out_vals: Buffer, // [CAP+1] exact-pass logits
    base: u32,
    rows: usize,
    cols: usize,
    row_bytes: usize,
    n_best: usize,
}

/// Candidate cap; on overflow the token falls back to the full head.
const HEAD_SCREEN_CAP: usize = 4096;

impl HeadScreen {
    /// Build the sketch of a Q6_K matrix (one-time, at load).
    fn build_q6k(w: *const std::ffi::c_void, rows: usize, cols: usize, row_bytes: usize) -> Result<Self> {
        // Zeroed: the range kernel seeds an atomicMax from this word.
        let peak = Buffer::upload(&[0u8; 4])?;
        unsafe {
            hip::hs_range_q6k(w, rows, cols, row_bytes, peak.ptr().cast())?;
        }
        Device::synchronize()?;
        let peak_bits = u32::from_ne_bytes(peak.download()?[0..4].try_into().unwrap());
        // gufo's base math: round the peak up to a scale step, then keep
        // 255 steps of head-room in a u8 scale code.
        const STEP: u32 = 1 << 18;
        let top = peak_bits.div_ceil(STEP) * STEP;
        if top >= 0x7F80_0000 || top < 0x3000_0000 || top < 255 * STEP {
            return Err(CoreError::Config("head screen: peak out of range".into()));
        }
        let base = top - 255 * STEP;
        let sketch = Buffer::alloc(rows * (cols / 4 + cols / 32))?;
        unsafe {
            hip::hs_encode_q6k(w, rows, cols, row_bytes, base, sketch.ptr())?;
        }
        Device::synchronize()?;
        Ok(Self {
            u: Buffer::alloc(rows * 4)?,
            best: Buffer::alloc(rows.div_ceil(16) * 8)?,
            prep: Buffer::alloc(3 * (cols / 32) * 4)?,
            scalars: Buffer::alloc(16)?,
            list: Buffer::alloc(HEAD_SCREEN_CAP * 4)?,
            out_rows: Buffer::alloc((HEAD_SCREEN_CAP + 1) * 4)?,
            out_vals: Buffer::alloc((HEAD_SCREEN_CAP + 1) * 4)?,
            base,
            rows,
            cols,
            row_bytes,
            n_best: rows.div_ceil(16),
            sketch,
        })
    }
}

/// Legacy prefill chunk size (T-015). Chunks are padded to the
/// configured chunk (`prefill_chunk()`); only real tokens write KV /
/// run attention.
pub const MAX_BATCH: usize = 8;

/// Largest prefill chunk the batched scratch buffers are sized for
/// (T-038). `TEZLLM_PREFILL_CHUNK` selects 8, 16, 32 (default), 64 or
/// 128; anything else falls back to 32. Decode never uses these buffers.
pub const MAX_CHUNK: usize = 128;

/// Prefill chunk size for the batched (GEMM) path, from
/// `TEZLLM_PREFILL_CHUNK` (default 32, T-038 A/B winner: +4.6% at
/// 2048 prompts, decode unchanged). Cached after first read.
pub fn prefill_chunk() -> usize {
    static ONCE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| {
        std::env::var("TEZLLM_PREFILL_CHUNK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| matches!(n, 8 | 16 | 32 | 64 | 128))
            .unwrap_or(32)
    })
}

impl GpuBackend {
    /// The active slot's KV cache (single-token paths).
    fn kv(&self) -> &KvCache {
        &self.kvs[self.active_kv]
    }

    /// Select the active KV slot for subsequent single-token steps.
    fn set_slot(&mut self, slot: usize) {
        if slot < self.kvs.len() {
            self.active_kv = slot;
        }
    }

    /// Number of KV slots allocated at load (1 unless `TEZLLM_BATCH`).
    fn n_slots(&self) -> usize {
        self.kvs.len()
    }

    /// Snapshot the first `n_pos` positions of slot `slot`'s KV.
    fn snapshot_kv(&self, slot: usize, n_pos: usize) -> Result<Vec<u8>> {
        self.kvs.get(slot).ok_or_else(|| CoreError::Config(format!("kv slot {slot} missing")))?.snapshot_prefix(n_pos)
    }

    /// Restore a snapshot into slot `slot` (first `n_pos` positions).
    fn restore_kv(&mut self, slot: usize, data: &[u8], n_pos: usize) -> Result<()> {
        self.kvs.get(slot).ok_or_else(|| CoreError::Config(format!("kv slot {slot} missing")))?.restore_prefix(data, n_pos)
    }

    /// Upload every tensor and allocate all device state for the model.
    fn load(f: &GgufFile, config: &Qwen3Config, ctx_len: usize) -> Result<Self> {
        // Initialize the HIP runtime and select device 0. Errors (and so
        // triggers the CPU fallback in `Engine::load_auto`) when no GPU is
        // present. The `Device` handle itself is only metadata; the runtime
        // and primary context are retained by the driver.
        Device::init(0)?;
        let weights = Weights::upload(f, config.n_layer)?;
        // TEZLLM_KV_FP16=1: store K/V as fp16 (halves attention traffic);
        // default off — the fp32 cache path is untouched when unset.
        let kv_fp16 = std::env::var("TEZLLM_KV_FP16").is_ok();
        let n_slots = if std::env::var("TEZLLM_BATCH").is_ok() {
            std::env::var("TEZLLM_BATCH_SLOTS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(8)
                .clamp(1, 16)
        } else {
            1
        };
        let mut kvs = Vec::with_capacity(n_slots);
        for _ in 0..n_slots {
            kvs.push(KvCache::new_with_dtype(
                ctx_len, config.n_layer, config.n_head_kv, config.head_dim, kv_fp16,
            )?);
        }

        let e = config.n_embd;
        let qdim = config.n_head * config.head_dim;
        let kvdim = config.n_head_kv * config.head_dim;
        let ffn = config.n_ffn;
        let vocab = config.vocab_size;
        // T-029: build the screened-head sketch before the struct literal
        // moves `weights` (Q6_K tied lm_head only, flag-gated, one-time).
        let head_screen = {
            let te = &weights.token_embd;
            if head_screen_enabled()
                && te.dtype == 14 // Q6_K
                && te.cols % 256 == 0
            {
                let rb = te.buf.size() / te.rows;
                Some(Box::new(HeadScreen::build_q6k(te.ptr(), te.rows, te.cols, rb)?))
            } else {
                None
            }
        };
        Ok(Self {
            weights,
            kvs,
            active_kv: 0,
            x: Buffer::alloc(e * 4)?,
            h: Buffer::alloc(e * 4)?,
            // One fused GEMV per projection: qkv holds q,k,v contiguously;
            // gu holds gate then up.
            qkv: Buffer::alloc((qdim + 2 * kvdim) * 4)?,
            gu: Buffer::alloc(2 * ffn * 4)?,
            attn_out: Buffer::alloc(qdim * 4)?,
            attn_partial: Buffer::alloc(hip::MAX_ATTN_SPLITS * qdim * 4)?,
            attn_ml: Buffer::alloc(hip::MAX_ATTN_SPLITS * config.n_head * 2 * 4)?,
            o: Buffer::alloc(e * 4)?,
            act: Buffer::alloc(ffn * 4)?,
            down: Buffer::alloc(e * 4)?,
            logits: Buffer::alloc(vocab * 4)?,
            qx: Buffer::alloc(e.max(ffn))?,
            xs: Buffer::alloc(e.max(ffn) / 32 * 4)?,
            mmvq_desc: Buffer::alloc(std::mem::size_of::<tezllm_hip::MmvqGroupDesc>() * 4)?,
            mmvq_cum: Buffer::alloc(5 * 4)?,
            mmvq_desc_cache: Vec::new(),
            mmvq_cum_cache: Vec::new(),
            readahead_dummy: Buffer::alloc(4)?,
            head_screen,
            xb: Buffer::alloc(MAX_CHUNK * e * 4)?,
            hb: Buffer::alloc(MAX_CHUNK * e * 4)?,
            qkvb: Buffer::alloc(MAX_CHUNK * (qdim + 2 * kvdim) * 4)?,
            gub: Buffer::alloc(MAX_CHUNK * 2 * ffn * 4)?,
            attn_out_b: Buffer::alloc(MAX_CHUNK * qdim * 4)?,
            ob: Buffer::alloc(MAX_CHUNK * e * 4)?,
            actb: Buffer::alloc(MAX_CHUNK * ffn * 4)?,
            downb: Buffer::alloc(MAX_CHUNK * e * 4)?,
            logits_b: Buffer::alloc(MAX_CHUNK * vocab * 4)?,
            scalars: Buffer::alloc(8)?,
            graph_exec: None,
            graph_failed: false,
        })
    }

    fn graphs_enabled() -> bool {
        static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ONCE.get_or_init(|| std::env::var("TEZLLM_HIP_GRAPHS").is_ok())
    }

    /// Upload the [token, pos] scalars the step kernels read.
    fn upload_scalars(&self, token: i32, pos: usize) -> Result<()> {
        let vals = [token, pos as i32];
        // SAFETY: `scalars` is a live device buffer of 8 bytes.
        unsafe { hip::memcpy_h2d(self.scalars.ptr().cast(), vals.as_ptr().cast(), 8) }
            .map_err(Into::into)
    }

    fn upload_pos(&self, pos: usize) -> Result<()> {
        let val = pos as i32;
        // SAFETY: `scalars` is a live device buffer; pos lives at offset 4.
        unsafe {
            hip::memcpy_h2d(
                self.scalars.ptr().cast::<std::ffi::c_void>().add(4),
                &val as *const i32 as *const std::ffi::c_void,
                4,
            )
        }
        .map_err(Into::into)
    }

    /// Run one `step()` for the scalars already uploaded, capturing it
    /// into a HIP graph on first use when graphs are enabled.
    fn step_graph_or_plain(&mut self, cfg: &Qwen3Config, token: i32, pos: usize) -> Result<()> {
        if !Self::graphs_enabled() || self.graph_failed {
            self.upload_scalars(token, pos)?;
            return self.step(cfg, pos);
        }
        if let Some(exec) = self.graph_exec {
            self.upload_scalars(token, pos)?;
            // SAFETY: `exec` was instantiated from this backend's capture.
            return unsafe { hip::graph_launch(exec, 0) }.map_err(Into::into);
        }
        // First use: capture this very step, then launch the graph.
        self.upload_scalars(token, pos)?;
        let c = cfg;
        let max_cols = c.n_embd.max(c.n_ffn);
        // SAFETY: prealloc only allocates scratch buffers.
        if unsafe { hip::prealloc(max_cols, c.vocab_size) }.is_err() {
            self.graph_failed = true;
            return self.step(cfg, pos);
        }
        let stream = match unsafe { hip::stream_create() } {
            Ok(s) => s,
            Err(_) => {
                self.graph_failed = true;
                return self.step(cfg, pos);
            }
        };
        hip::set_stream(stream);
        hip::suppress_sync(true);
        let captured = (|| -> Result<u64> {
            unsafe { hip::graph_begin_capture(stream) }.map_err(CoreError::from)?;
            let r = self.step(cfg, pos);
            if let Err(e) = r {
                let _ = unsafe { hip::graph_end_capture(stream) };
                return Err(e);
            }
            unsafe { hip::graph_end_capture(stream) }.map_err(CoreError::from)
        })();
        hip::set_stream(0);
        hip::suppress_sync(false);
        let _ = unsafe { hip::stream_destroy(stream) };
        if std::env::var("TEZLLM_HIP_GRAPHS_DEBUG").is_ok() {
            eprintln!("hip-graph: capture result: {captured:?}");
        }
        let graph = match captured {
            Ok(g) => g,
            Err(_) => {
                self.graph_failed = true;
                return self.step(cfg, pos);
            }
        };
        let exec = match unsafe { hip::graph_instantiate(graph) } {
            Ok(e) => e,
            Err(_) => {
                let _ = unsafe { hip::graph_destroy(graph) };
                self.graph_failed = true;
                return self.step(cfg, pos);
            }
        };
        let _ = unsafe { hip::graph_destroy(graph) };
        self.graph_exec = Some(exec);
        if std::env::var("TEZLLM_HIP_GRAPHS_DEBUG").is_ok() {
            eprintln!("hip-graph: captured and instantiated (T-016)");
        }
        // SAFETY: `exec` was just instantiated from this backend's capture.
        unsafe { hip::graph_launch(exec, 0) }.map_err(Into::into)
    }
}

impl GpuBackend {
    /// Run one forward step for the [token, pos] scalars already uploaded
    /// to `self.scalars`, leaving the final hidden state (residual stream
    /// after the output norm) in `self.x`. Also writes this token's K/V
    /// into the cache. The caller uploads the scalars (see
    /// `step_graph_or_plain`); this split is what makes the step
    /// capturable into a HIP graph.
    fn step(&mut self, cfg: &Qwen3Config, pos: usize) -> Result<()> {
        let c = cfg;
        let (n_embd, n_head, n_kv, head_dim, n_ffn) =
            (c.n_embd, c.n_head, c.n_head_kv, c.head_dim, c.n_ffn);
        let qdim = n_head * head_dim;
        let kvdim = n_kv * head_dim;
        let kv_stride = self.kv().row_stride;
        let scale = 1.0 / (head_dim as f32).sqrt();

        // Embedding gather (token read from the device scalars).
        let token_ptr = self.scalars.ptr().cast::<u32>();
        let pos_ptr = unsafe { self.scalars.ptr().cast::<std::ffi::c_void>().add(4).cast::<i32>() };
        unsafe {
            hip::embed(
                self.weights.token_embd.ptr(),
                self.weights.token_embd.dtype,
                token_ptr,
                n_embd,
                fp(&self.x),
            )?;
        }

        for (l, lw) in self.weights.layers.iter().enumerate() {
            // Attention pre-norm, fused with the previous layer's FFN
            // residual add (layer 0 has no residual yet).
            unsafe {
                if l == 0 {
                    hip::rmsnorm(
                        fp(&self.x), lw.attn_norm.f32_ptr(), fp(&self.h),
                        1, n_embd, n_embd, n_embd, c.rms_eps,
                    )?;
                } else {
                    hip::rmsnorm_add(
                        fp(&self.x), fp(&self.down), lw.attn_norm.f32_ptr(), fp(&self.h),
                        1, n_embd, n_embd, n_embd, c.rms_eps,
                    )?;
                }
            }
            // QKV projections — one GEMV per tensor (mixed-quant files give
            // q/k/v different dtypes, so they cannot be fused). The outputs
            // land in the shared `qkv` scratch buffer at q | k | v offsets.
            let (q, k, v) = unsafe {
                let qkv = fp(&self.qkv);
                (qkv, qkv.add(qdim), qkv.add(qdim + kvdim))
            };
            gemv_mmvq_group(
                &self.qx, &self.xs, &mut self.mmvq_desc, &mut self.mmvq_cum,
                &mut self.mmvq_desc_cache, &mut self.mmvq_cum_cache,
                fp(&self.h),
                n_embd,
                &[
                    (lw.attn_q.ptr(), lw.attn_q.dtype, qdim, q),
                    (lw.attn_k.ptr(), lw.attn_k.dtype, kvdim, k),
                    (lw.attn_v.ptr(), lw.attn_v.dtype, kvdim, v),
                ],
            )?;
            // Weight read-ahead (T-030): warm layer l's gate/up weights
            // on the side stream while attention + o-proj (latency-bound
            // at short context) run on the main stream.
            if readahead_enabled() {
                let budget = readahead_mb() << 20;
                let gate_b = lw.ffn_gate.buf.size();
                let up_b = lw.ffn_up.buf.size();
                let d = self.readahead_dummy.ptr().cast::<f32>();
                unsafe {
                    let n_gate = budget.min(gate_b) & !7usize;
                    if n_gate > 0 {
                        hip::readahead(lw.ffn_gate.ptr(), n_gate, d)?;
                    }
                    let n_up = budget.saturating_sub(gate_b).min(up_b) & !7usize;
                    if n_up > 0 {
                        hip::readahead(lw.ffn_up.ptr(), n_up, d)?;
                    }
                }
            }
            unsafe {
                if fuse_qk_enabled() {
                    // Fused front-end (T-025): norm + RoPE + cache writes
                    // in one launch; attention reads the cache as usual.
                    if self.kv().fp16 {
                        let (k_base, v_base) = (
                            self.kv().k_ptr_layer_fp16(l),
                            self.kv().v_ptr_layer_fp16(l),
                        );
                        hip::qk_norm_rope_cache_fp16(
                            q, lw.attn_q_norm.f32_ptr(), k, lw.attn_k_norm.f32_ptr(), v,
                            k_base, v_base, pos_ptr, n_head, n_kv, head_dim, kv_stride,
                            c.rms_eps, c.rope_theta,
                        )?;
                    } else {
                        let (k_base, v_base) = (self.kv().k_ptr_layer(l), self.kv().v_ptr_layer(l));
                        hip::qk_norm_rope_cache(
                            q, lw.attn_q_norm.f32_ptr(), k, lw.attn_k_norm.f32_ptr(), v,
                            k_base, v_base, pos_ptr, n_head, n_kv, head_dim, kv_stride,
                            c.rms_eps, c.rope_theta,
                        )?;
                    }
                    if self.kv().fp16 {
                        let (k_base, v_base) = (
                            self.kv().k_ptr_layer_fp16(l),
                            self.kv().v_ptr_layer_fp16(l),
                        );
                        hip::attn_fp16(
                            q, k_base, v_base, fp(&self.attn_out),
                            fp(&self.attn_partial), fp(&self.attn_ml),
                            n_head, n_kv, head_dim, pos_ptr, scale, kv_stride, pos,
                        )?;
                    } else {
                        let (k_base, v_base) = (self.kv().k_ptr_layer(l), self.kv().v_ptr_layer(l));
                        hip::attn(
                            q, k_base, v_base, fp(&self.attn_out),
                            fp(&self.attn_partial), fp(&self.attn_ml),
                            n_head, n_kv, head_dim, pos_ptr, scale, kv_stride, pos,
                        )?;
                    }
                } else {
                    // Per-head QK RMSNorm (in place), then RoPE (in place).
                    hip::rmsnorm(
                        q, lw.attn_q_norm.f32_ptr(), q,
                        n_head, head_dim, head_dim, head_dim, c.rms_eps,
                    )?;
                    hip::rmsnorm(
                        k, lw.attn_k_norm.f32_ptr(), k,
                        n_kv, head_dim, head_dim, head_dim, c.rms_eps,
                    )?;
                    hip::rope(q, n_head, head_dim, pos_ptr, c.rope_theta)?;
                    hip::rope(k, n_kv, head_dim, pos_ptr, c.rope_theta)?;
                    // KV cache write — into *this layer's* slice of the cache.
                    if self.kv().fp16 {
                        let (k_base, v_base) = (
                            self.kv().k_ptr_layer_fp16(l),
                            self.kv().v_ptr_layer_fp16(l),
                        );
                        hip::cache_write_fp16(k_base, k, pos_ptr, kvdim, kv_stride)?;
                        hip::cache_write_fp16(v_base, v, pos_ptr, kvdim, kv_stride)?;
                    } else {
                        let (k_base, v_base) = (self.kv().k_ptr_layer(l), self.kv().v_ptr_layer(l));
                        hip::cache_write(k_base, k, pos_ptr, kvdim, kv_stride)?;
                        hip::cache_write(v_base, v, pos_ptr, kvdim, kv_stride)?;
                    }
                    if self.kv().fp16 {
                        let (k_base, v_base) = (
                            self.kv().k_ptr_layer_fp16(l),
                            self.kv().v_ptr_layer_fp16(l),
                        );
                        hip::attn_fp16(
                            q, k_base, v_base, fp(&self.attn_out),
                            fp(&self.attn_partial), fp(&self.attn_ml),
                            n_head, n_kv, head_dim, pos_ptr, scale, kv_stride, pos,
                        )?;
                    } else {
                        let (k_base, v_base) = (self.kv().k_ptr_layer(l), self.kv().v_ptr_layer(l));
                        // Causal attention over this layer's cache.
                        hip::attn(
                            q, k_base, v_base, fp(&self.attn_out),
                            fp(&self.attn_partial), fp(&self.attn_ml),
                            n_head, n_kv, head_dim, pos_ptr, scale, kv_stride, pos,
                        )?;
                    }
                }
            }
            // Output projection + residual.
            unsafe {
                gemv(
                    lw.attn_output.ptr(), lw.attn_output.dtype, n_embd, qdim,
                    fp(&self.attn_out), fp(&self.o),
                )?;
            }
            // FFN pre-norm, fused with the attention residual add.
            unsafe {
                hip::rmsnorm_add(
                    fp(&self.x), fp(&self.o), lw.ffn_norm.f32_ptr(), fp(&self.h),
                    1, n_embd, n_embd, n_embd, c.rms_eps,
                )?;
            }
            // Gate / up projections — one GEMV per tensor (mixed-quant files
            // give gate/up different dtypes, so they cannot be fused), SwiGLU,
            // down projection, residual.
            let gu = fp(&self.gu);
            let gate = gu;
            let up = unsafe { gu.add(n_ffn) };
            gemv_mmvq_group(
                &self.qx, &self.xs, &mut self.mmvq_desc, &mut self.mmvq_cum,
                &mut self.mmvq_desc_cache, &mut self.mmvq_cum_cache,
                fp(&self.h),
                n_embd,
                &[
                    (lw.ffn_gate.ptr(), lw.ffn_gate.dtype, n_ffn, gate),
                    (lw.ffn_up.ptr(), lw.ffn_up.dtype, n_ffn, up),
                ],
            )?;
            unsafe {
                hip::swiglu(gate, up, fp(&self.act), n_ffn)?;
                gemv(
                    lw.ffn_down.ptr(), lw.ffn_down.dtype, n_embd, n_ffn, fp(&self.act), fp(&self.down),
                )?;
                // Residual add fused into the next layer's attention
                // pre-norm (`hip::rmsnorm_add` at the top of the loop).
            }
        }

        // Final norm (in place), fused with the last layer's FFN
        // residual add. The hidden state stays in `self.x`.
        unsafe {
            hip::rmsnorm_add(
                fp(&self.x), fp(&self.down), self.weights.output_norm.f32_ptr(), fp(&self.x),
                1, n_embd, n_embd, n_embd, c.rms_eps,
            )?;
        }
        Ok(())
    }

    /// GEMM for a prefill chunk: FP16 WMMA path by default when the
    /// chunk is a multiple of 16 (T-039, +51% @512 / +41% @2048 in
    /// alternating A/B; kill switch `TEZLLM_PREFILL_WMMA=0`/`false`);
    /// falls back to the plain warp GEMM on any error.
    fn gemm_prefill(
        w: *const std::ffi::c_void, dtype: i32, rows: usize, cols: usize,
        x: *const f32, y: *mut f32, chunk: usize,
    ) -> Result<()> {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let on = *ON.get_or_init(|| !matches!(std::env::var("TEZLLM_PREFILL_WMMA").ok().as_deref(), Some("0") | Some("false") | Some("False") | Some("FALSE")));
        if on && chunk % 16 == 0 {
            // T-047 tile sweep: TEZLLM_PREFILL_TILE="32,16" (default,
            // +21% @512 / +18% @2048 in alternating A/B; "16" is the
            // kill switch back to the 16x16 kernel), "16,32" or "32,32"
            // (tile units x 16).
            static TILE: std::sync::OnceLock<(i32, i32)> = std::sync::OnceLock::new();
            let (tm, tn) = *TILE.get_or_init(|| {
                let v = std::env::var("TEZLLM_PREFILL_TILE").unwrap_or_default();
                match v.as_str() {
                    "16" => (1, 1),
                    "16,32" => (1, 2),
                    "32,32" => (2, 2),
                    _ => (2, 1),
                }
            });
            if tm == 1 && tn == 1 {
                if unsafe { hip::gemm_wmma(w, dtype, rows, cols, x, y, chunk) }.is_ok() {
                    return Ok(());
                }
            } else if unsafe { hip::gemm_wmma_tile(w, dtype, rows, cols, x, y, chunk, tm, tn) }.is_ok() {
                return Ok(());
            }
        }
        unsafe { hip::gemm(w, dtype, rows, cols, x, y, chunk) }.map_err(Into::into)
    }

    /// Batched forward for `tokens` at positions `start_pos..`, leaving the
    /// final hidden state of the *last* token in `self.x`. The chunk is
    /// padded to `chunk` rows (padding rows are embedded with the last
    /// token but never write KV / run attention, so they cannot affect the
    /// real tokens). Projections use GEMM; norms, rope, cache writes,
    /// attention, SwiGLU and residuals run per real token.
    fn step_batch(&mut self, cfg: &Qwen3Config, tokens: &[i32], start_pos: usize, chunk: usize) -> Result<()> {
        let rows: Vec<(i32, usize, usize)> = tokens.iter().enumerate().map(|(i, &tok)| (tok, start_pos + i, self.active_kv)).collect();
        self.step_batch_multi(cfg, &rows, chunk)
    }

    /// Multi-sequence batched forward (T-042): each row is
    /// `(token, pos, kv_slot)` for an independent sequence; projections
    /// are GEMMs over all rows, KV writes and attention are per row
    /// into that row's own slot. Padding rows (up to `chunk`) are
    /// embedded with the last row's token but never write KV or run
    /// attention. Leaves the last real row's final hidden state in
    /// `self.x`.
    fn step_batch_multi(&mut self, cfg: &Qwen3Config, rows: &[(i32, usize, usize)], chunk: usize) -> Result<()> {
        debug_assert!(!rows.is_empty() && rows.len() <= chunk);
        for &(_, pos, slot) in rows {
            if slot >= self.kvs.len() || pos >= self.kv().max_seq {
                return Err(CoreError::CtxOverflow { pos, max: self.kv().max_seq });
            }
        }
        let tokens: Vec<i32> = rows.iter().map(|&(tok, _, _)| tok).collect();
        let c = cfg;
        let (n_embd, n_head, n_kv, head_dim, n_ffn) =
            (c.n_embd, c.n_head, c.n_head_kv, c.head_dim, c.n_ffn);
        let qdim = n_head * head_dim;
        let kvdim = n_kv * head_dim;
        let kv_stride = self.kv().row_stride;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let n = tokens.len();
        let pad = tokens.last().copied().unwrap_or(0);

        // Embedding gather for all rows (padded rows reuse the last token).
        let token_ptr = self.scalars.ptr().cast::<u32>();
        for r in 0..chunk {
            let tok = if r < n { tokens[r] } else { pad };
            self.upload_scalars(tok, 0)?;
            unsafe {
                hip::embed(
                    self.weights.token_embd.ptr(),
                    self.weights.token_embd.dtype,
                    token_ptr,
                    n_embd,
                    fp(&self.xb).add(r * n_embd),
                )?;
            }
        }

        for (l, lw) in self.weights.layers.iter().enumerate() {
            // Attention pre-norm, batched over rows.
            unsafe {
                hip::rmsnorm(
                    fp(&self.xb), lw.attn_norm.f32_ptr(), fp(&self.hb),
                    chunk, n_embd, n_embd, n_embd, c.rms_eps,
                )?;
            }
            // QKV projections as GEMM into three [chunk][rows] blocks:
            // all Q rows, then all K rows, then all V rows (GEMM writes each
            // projection contiguously, not interleaved per token).
            let (q, k, v) = unsafe {
                let q = fp(&self.qkvb);
                (q, q.add(chunk * qdim), q.add(chunk * (qdim + kvdim)))
            };
            unsafe {
                Self::gemm_prefill(lw.attn_q.ptr(), lw.attn_q.dtype, qdim, n_embd, fp(&self.hb), q, chunk)?;
                Self::gemm_prefill(lw.attn_k.ptr(), lw.attn_k.dtype, kvdim, n_embd, fp(&self.hb), k, chunk)?;
                Self::gemm_prefill(lw.attn_v.ptr(), lw.attn_v.dtype, kvdim, n_embd, fp(&self.hb), v, chunk)?;
                // Per-head QK RMSNorm, batched over rows x heads.
                hip::rmsnorm(q, lw.attn_q_norm.f32_ptr(), q, chunk * n_head, head_dim, head_dim, head_dim, c.rms_eps)?;
                hip::rmsnorm(k, lw.attn_k_norm.f32_ptr(), k, chunk * n_kv, head_dim, head_dim, head_dim, c.rms_eps)?;
            }
            // RoPE, KV-cache write and attention, per real row.
            for t in 0..n {
                let (pos, slot) = (rows[t].1, rows[t].2);
                self.upload_pos(pos)?;
                let pos_ptr = unsafe { self.scalars.ptr().cast::<std::ffi::c_void>().add(4).cast::<i32>() };
                let (qr, kr, vr) = unsafe { (q.add(t * qdim), k.add(t * kvdim), v.add(t * kvdim)) };
                unsafe {
                    hip::rope(qr, n_head, head_dim, pos_ptr, c.rope_theta)?;
                    hip::rope(kr, n_kv, head_dim, pos_ptr, c.rope_theta)?;
                    if self.kvs[slot].fp16 {
                        let (k_base, v_base) = (
                            self.kvs[slot].k_ptr_layer_fp16(l),
                            self.kvs[slot].v_ptr_layer_fp16(l),
                        );
                        hip::cache_write_fp16(k_base, kr, pos_ptr, kvdim, kv_stride)?;
                        hip::cache_write_fp16(v_base, vr, pos_ptr, kvdim, kv_stride)?;
                        hip::attn_fp16(
                            qr, k_base, v_base, fp(&self.attn_out_b).add(t * qdim),
                            fp(&self.attn_partial), fp(&self.attn_ml),
                            n_head, n_kv, head_dim, pos_ptr, scale, kv_stride, pos,
                        )?;
                    } else {
                        let (k_base, v_base) = (self.kvs[slot].k_ptr_layer(l), self.kvs[slot].v_ptr_layer(l));
                        hip::cache_write(k_base, kr, pos_ptr, kvdim, kv_stride)?;
                        hip::cache_write(v_base, vr, pos_ptr, kvdim, kv_stride)?;
                        hip::attn(
                            qr, k_base, v_base, fp(&self.attn_out_b).add(t * qdim),
                            fp(&self.attn_partial), fp(&self.attn_ml),
                            n_head, n_kv, head_dim, pos_ptr, scale, kv_stride, pos,
                        )?;
                    }
                }
            }
            // Output projection as GEMM, then residual per row.
            unsafe {
                Self::gemm_prefill(
                    lw.attn_output.ptr(), lw.attn_output.dtype, n_embd, qdim,
                    fp(&self.attn_out_b), fp(&self.ob), chunk,
                )?;
                for t in 0..chunk {
                    hip::add(
                        fp(&self.xb).add(t * n_embd), fp(&self.ob).add(t * n_embd),
                        fp(&self.xb).add(t * n_embd), n_embd,
                    )?;
                }
            }
            // FFN pre-norm, batched.
            unsafe {
                hip::rmsnorm(
                    fp(&self.xb), lw.ffn_norm.f32_ptr(), fp(&self.hb),
                    chunk, n_embd, n_embd, n_embd, c.rms_eps,
                )?;
            }
            // Gate / up as GEMM (two [chunk][n_ffn] blocks), SwiGLU
            // per row, down as GEMM, residual.
            let (gate, up) = unsafe {
                let gate = fp(&self.gub);
                (gate, gate.add(chunk * n_ffn))
            };
            unsafe {
                Self::gemm_prefill(lw.ffn_gate.ptr(), lw.ffn_gate.dtype, n_ffn, n_embd, fp(&self.hb), gate, chunk)?;
                Self::gemm_prefill(lw.ffn_up.ptr(), lw.ffn_up.dtype, n_ffn, n_embd, fp(&self.hb), up, chunk)?;
                for t in 0..chunk {
                    hip::swiglu(
                        gate.add(t * n_ffn), up.add(t * n_ffn),
                        fp(&self.actb).add(t * n_ffn), n_ffn,
                    )?;
                }
                Self::gemm_prefill(
                    lw.ffn_down.ptr(), lw.ffn_down.dtype, n_embd, n_ffn,
                    fp(&self.actb), fp(&self.downb), chunk,
                )?;
                for t in 0..chunk {
                    hip::add(
                        fp(&self.xb).add(t * n_embd), fp(&self.downb).add(t * n_embd),
                        fp(&self.xb).add(t * n_embd), n_embd,
                    )?;
                }
            }
        }

        // Final norm, batched, then copy the last real row into self.x.
        unsafe {
            hip::rmsnorm(
                fp(&self.xb), self.weights.output_norm.f32_ptr(), fp(&self.xb),
                chunk, n_embd, n_embd, n_embd, c.rms_eps,
            )?;
            hip::copy(fp(&self.xb).add((n - 1) * n_embd), fp(&self.x), n_embd)?;
        }
        Ok(())
    }
}

impl GpuBackend {
    /// Full-head greedy argmax (T-029 fallback and the plain path's
    /// semantics): lm_head GEMV + host argmax with the sampler's
    /// tie-break (first max wins).
    fn full_argmax(&mut self, cfg: &Qwen3Config) -> Result<i32> {
        unsafe {
            gemv(
                self.weights.token_embd.ptr(), self.weights.token_embd.dtype,
                cfg.vocab_size, cfg.n_embd, fp(&self.x), fp(&self.logits),
            )?;
        }
        Device::synchronize()?;
        let bytes = self.logits.download()?;
        let lg = bytes_to_f32s(&bytes);
        let mut best = 0usize;
        let mut bestv = f32::NEG_INFINITY;
        for (i, &v) in lg.iter().enumerate() {
            if v > bestv {
                bestv = v;
                best = i;
            }
        }
        Ok(best as i32)
    }

    /// Greedy decode step with the screened head (T-029): forwards `token`
    /// at `pos`, then bounds every lm_head row from its 2-bit sketch and
    /// computes exact logits only for rows that can still win. Returns the
    /// argmax token; falls back to the full head on any irregularity
    /// (candidate overflow, unexpected count).
    fn screened_argmax(&mut self, cfg: &Qwen3Config, token: i32, pos: usize) -> Result<i32> {
        if self.head_screen.is_none() {
            // No sketch (flag off at load, non-Q6_K head): plain full head.
            if pos >= self.kv().max_seq {
                return Err(CoreError::CtxOverflow { pos, max: self.kv().max_seq });
            }
            self.step_graph_or_plain(cfg, token, pos)?;
            return self.full_argmax(cfg);
        }
        if pos >= self.kv().max_seq {
            return Err(CoreError::CtxOverflow { pos, max: self.kv().max_seq });
        }
        self.step_graph_or_plain(cfg, token, pos)?;
        let hs = self.head_screen.as_ref().unwrap();
        let w = self.weights.token_embd.ptr();
        let dbg = std::env::var("TEZLLM_HS_DEBUG").is_ok();
        let mut t = std::time::Instant::now();
        let mut mark = |label: &str, t: &mut std::time::Instant, tot: &mut f64| {
            let e = t.elapsed().as_secs_f64();
            *tot += e;
            if dbg {
                eprintln!("[hs:{label}] {:+.3} ms", e * 1e3);
            }
            *t = std::time::Instant::now();
        };
        let (mut t_scan, mut t_cand, mut t_exact, mut t_host) = (0f64, 0f64, 0f64, 0f64);
        unsafe {
            let (qx, xs) = (self.qx.ptr().cast::<i8>(), self.xs.ptr().cast::<f32>());
            hip::quantize_x8(fp(&self.x), qx, xs, hs.cols)?;
            hip::hs_prep(qx, xs, hs.prep.ptr().cast(), hs.cols)?;
            hip::hs_scan(
                hs.sketch.ptr(), hs.base, qx, hs.prep.ptr().cast(),
                hs.u.ptr().cast(), hs.best.ptr().cast::<u64>(), hs.rows, hs.cols,
            )?;
            hip::hs_clear(hs.scalars.ptr().cast())?;
            hip::hs_threshold(
                hs.best.ptr().cast::<u64>(), hs.n_best, w, qx, xs,
                hs.cols, hs.row_bytes, hs.scalars.ptr().cast(),
            )?;
            hip::hs_candidates(
                hs.u.ptr().cast(), hs.scalars.ptr().cast(), hs.rows,
                hs.list.ptr().cast(), HEAD_SCREEN_CAP,
            )?;
            // Fixed-grid exact pass (sentinel entries past the list), so
            // the whole token needs a single device round trip.
            hip::hs_exact(
                w, hs.list.ptr().cast::<std::ffi::c_int>(), hs.scalars.ptr().cast(),
                self.qx.ptr().cast::<i8>(), self.xs.ptr().cast::<f32>(),
                hs.cols, hs.row_bytes, HEAD_SCREEN_CAP + 1,
                hs.out_rows.ptr().cast(), hs.out_vals.ptr().cast(),
            )?;
            mark("scan", &mut t, &mut t_scan);
        }
        Device::synchronize()?;
        let sc = hs.scalars.download()?;
        mark("cand", &mut t, &mut t_cand);
        let sci: [i32; 4] = core::array::from_fn(|i| i32::from_ne_bytes(sc[i * 4..i * 4 + 4].try_into().unwrap()));
        let count = sci[2] as usize;
        if std::env::var("TEZLLM_HS_DEBUG").is_ok() {
            eprintln!("[hs] count {count} overflow {} pos {pos}", sci[3]);
        }
        if sci[3] != 0 || count == 0 || count > HEAD_SCREEN_CAP {
            // Overflow (or an impossible count): this token pays the full
            // head once. Rare by the dither bound; exactness is preserved.
            return self.full_argmax(cfg);
        }
        let rows_b = hs.out_rows.download()?;
        let vals_b = hs.out_vals.download()?;
        mark("exact", &mut t, &mut t_exact);
        let ids: &[i32] = unsafe {
            std::slice::from_raw_parts(rows_b.as_ptr().cast::<i32>(), count + 1)
        };
        let vals = bytes_to_f32s(&vals_b)[..count + 1].to_vec();
        if dbg {
            eprintln!(
                "[hs] total scan {t_scan:.3} cand {t_cand:.3} exact {t_exact:.3} host {t_host:.3} ms"
            );
        }
        // Sampler tie-break: first (lowest) index wins on equal logits.
        let mut best = ids[0];
        let mut bestv = vals[0];
        for (i, (&r, &v)) in ids.iter().zip(vals.iter()).enumerate().skip(1) {
            let _ = i;
            if v > bestv || (v == bestv && r < best) {
                bestv = v;
                best = r;
            }
        }
        mark("host", &mut t, &mut t_host);
        Ok(best)
    }
}

impl Backend for GpuBackend {
    fn weight_bytes(&self) -> usize {
        self.weights.total_bytes()
    }

    fn has_head_screen(&self) -> bool {
        self.head_screen.is_some()
    }

    fn forward_argmax(
        &mut self,
        cfg: &Qwen3Config,
        token: i32,
        pos: usize,
    ) -> Result<i32> {
        self.screened_argmax(cfg, token, pos)
    }

    fn ctx_len(&self) -> usize {
        self.kv().max_seq
    }

    fn set_slot(&mut self, slot: usize) {
        GpuBackend::set_slot(self, slot);
    }

    fn n_slots(&self) -> usize {
        GpuBackend::n_slots(self)
    }

    fn snapshot_kv(&self, slot: usize, n_pos: usize) -> Result<Option<Vec<u8>>> {
        Ok(Some(GpuBackend::snapshot_kv(self, slot, n_pos)?))
    }

    fn restore_kv(&mut self, slot: usize, data: &[u8], n_pos: usize) -> Result<bool> {
        GpuBackend::restore_kv(self, slot, data, n_pos)?;
        Ok(true)
    }

    fn restore_kv_partial(&mut self, slot: usize, data: &[u8], n_pos: usize, src_len: usize) -> Result<bool> {
        self.kvs.get(slot).ok_or_else(|| CoreError::Config(format!("kv slot {slot} missing")))?.restore_prefix_partial(data, n_pos, src_len)?;
        Ok(true)
    }

    fn forward_multi(
        &mut self,
        cfg: &Qwen3Config,
        rows: &[(i32, usize, usize)],
    ) -> Result<Vec<Vec<f32>>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        if rows.len() == 1 {
            // Single row: the MMVQ GEMV path (`step`) beats a B=1 GEMM.
            let (tok, pos, slot) = rows[0];
            self.set_slot(slot);
            return Ok(vec![self.forward(cfg, tok, pos, true)?.ok_or_else(|| CoreError::Config("missing logits".into()))?]);
        }
        // Batched trunk pass over all rows (one GEMM per layer; the
        // per-row final hidden states stay in xb), then one batched
        // lm_head over all rows.
        // Pad to the kernel's power-of-two sizes (1/2/4/8/...); larger
        // batches go through the BT=16 tiled kernels via gemm_prefill.
        let pad = rows.len().next_power_of_two();
        self.step_batch_multi(cfg, rows, pad)?;
        unsafe {
            hip::gemm(
                self.weights.token_embd.ptr(), self.weights.token_embd.dtype,
                cfg.vocab_size, cfg.n_embd, fp(&self.xb), fp(&self.logits_b), pad,
            )?;
        }
        Device::synchronize()?;
        let bytes = self.logits_b.download()?;
        let all = bytes_to_f32s(&bytes);
        Ok(all
            .chunks(cfg.vocab_size)
            .take(rows.len())
            .map(|c| c.to_vec())
            .collect())
    }

    fn forward(
        &mut self,
        cfg: &Qwen3Config,
        token: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        if pos >= self.kv().max_seq {
            return Err(CoreError::CtxOverflow { pos, max: self.kv().max_seq });
        }
        self.step_graph_or_plain(cfg, token, pos)?;
        if want_logits {
            // Tied lm_head: logits = token_embd · hidden.
            unsafe {
                gemv(
                    self.weights.token_embd.ptr(), self.weights.token_embd.dtype,
                    cfg.vocab_size, cfg.n_embd, fp(&self.x), fp(&self.logits),
                )?;
            }
            Device::synchronize()?;
            let bytes = self.logits.download()?;
            Ok(Some(bytes_to_f32s(&bytes)))
        } else {
            Ok(None)
        }
    }

    fn embed(&mut self, cfg: &Qwen3Config, token: i32, pos: usize) -> Result<Vec<f32>> {
        if pos >= self.kv().max_seq {
            return Err(CoreError::CtxOverflow { pos, max: self.kv().max_seq });
        }
        self.upload_scalars(token, pos)?;
        self.step(cfg, pos)?;
        Device::synchronize()?;
        let bytes = self.x.download()?;
        Ok(bytes_to_f32s(&bytes))
    }

    fn forward_batch(
        &mut self,
        cfg: &Qwen3Config,
        tokens: &[i32],
        start_pos: usize,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        let chunk = prefill_chunk();
        if tokens.is_empty() || tokens.len() > chunk {
            // Out of range for the batched path: fall back to single-token.
            let mut logits = None;
            for (i, &tok) in tokens.iter().enumerate() {
                logits = self.forward(cfg, tok, start_pos + i, want_logits && i + 1 == tokens.len())?;
            }
            return Ok(logits);
        }
        self.step_batch(cfg, tokens, start_pos, chunk)?;
        if want_logits {
            unsafe {
                gemv(
                    self.weights.token_embd.ptr(), self.weights.token_embd.dtype,
                    cfg.vocab_size, cfg.n_embd, fp(&self.x), fp(&self.logits),
                )?;
            }
            Device::synchronize()?;
            let bytes = self.logits.download()?;
            Ok(Some(bytes_to_f32s(&bytes)))
        } else {
            Ok(None)
        }
    }

    fn supports_batch_prefill(&self) -> bool {
        true
    }

    fn forward_batch_logits(
        &mut self,
        cfg: &Qwen3Config,
        tokens: &[i32],
        start_pos: usize,
    ) -> Result<Vec<Vec<f32>>> {
        let chunk = prefill_chunk();
        if tokens.is_empty() || tokens.len() > chunk {
            let mut out = Vec::with_capacity(tokens.len());
            for (i, &tok) in tokens.iter().enumerate() {
                out.push(
                    self.forward(cfg, tok, start_pos + i, true)?
                        .ok_or_else(|| CoreError::Config("missing logits".into()))?,
                );
            }
            return Ok(out);
        }
        self.step_batch(cfg, tokens, start_pos, chunk)?;
        // Batched lm_head over all rows at once (weight read once).
        unsafe {
            hip::gemm(
                self.weights.token_embd.ptr(), self.weights.token_embd.dtype,
                cfg.vocab_size, cfg.n_embd, fp(&self.xb), fp(&self.logits_b), chunk,
            )?;
        }
        Device::synchronize()?;
        let bytes = self.logits_b.download()?;
        let all = bytes_to_f32s(&bytes);
        Ok(all
            .chunks(cfg.vocab_size)
            .take(tokens.len())
            .map(|c| c.to_vec())
            .collect())
    }
}

// ---------------------------------------------------------------------------
// the engine — backend-agnostic generation loop
// ---------------------------------------------------------------------------

/// Outcome of one speculative round (T-013).
enum SpecAction {
    /// Stop generation (a sampled token hit a stop id, or `on_token`
    /// returned `false`).
    Done,
    /// Continue with these logits at `pos` (the next position to forward).
    Continue(Option<Vec<f32>>, usize),
}

/// N-gram prompt-lookup draft (T-013): find the longest suffix of
/// `context` (window 6 down to 2 tokens) that occurred earlier in the
/// context, and return the tokens that followed that earlier occurrence
/// (up to `max_len`). Empty when no earlier occurrence exists — the caller
/// then falls back to a normal single-token step. The draft is only a
/// proposal; the model verifies it, so a bad draft costs at most one
/// batched pass and never changes the output.
fn draft_ngram(context: &[i32], max_len: usize) -> Vec<i32> {
    if max_len == 0 || context.len() < 3 {
        return Vec::new();
    }
    for w in (2..=6usize).rev() {
        if context.len() < w + 1 {
            continue;
        }
        let suffix = &context[context.len() - w..];
        // Most recent earlier occurrence first; `i + w < len` guarantees
        // at least one continuation token follows it.
        for i in (0..context.len() - w).rev() {
            if i + w < context.len() && &context[i..i + w] == suffix {
                let end = (i + w + max_len).min(context.len());
                return context[i + w..end].to_vec();
            }
        }
    }
    Vec::new()
}

/// The inference engine: model config + tokenizer + a compute [`Backend`].
///
/// Generation (prefill, sampling, stop handling) and the KV-cache-aware
/// [`ChatSession`] are backend-agnostic; the backend only runs `forward`.
/// Choose a backend with [`Engine::load_backend`], or let
/// [`Engine::load_auto`] pick one (honouring `TEZLLM_DEVICE`, falling back from
/// GPU to CPU when no GPU is present).
pub struct Engine {
    pub config: Qwen3Config,
    /// Shared so the serving layer can tokenize/detokenize without contending
    /// with the engine's mutable borrow during generation.
    pub tokenizer: Arc<Tokenizer>,
    backend: Box<dyn Backend>,
}

impl Engine {
    /// Load a model from one or more GGUF parts on the **GPU** (the default
    /// backend) and allocate all device state.
    ///
    /// `ctx_len` bounds the KV cache (sequence positions). The model's own
    /// `context_length` may be far larger; clamp to what you can afford.
    pub fn load<P: AsRef<Path>>(paths: &[P], ctx_len: usize) -> Result<Self> {
        Self::load_backend(paths, ctx_len, BackendKind::Gpu)
    }

    /// Load a model on an explicit backend.
    pub fn load_backend<P: AsRef<Path>>(
        paths: &[P],
        ctx_len: usize,
        kind: BackendKind,
    ) -> Result<Self> {
        let gguf = GgufFile::open(paths)?;
        let config = Qwen3Config::from_gguf(&gguf)?;
        let tokenizer = Arc::new(Tokenizer::from_gguf(&gguf)?);
        let backend: Box<dyn Backend> = match kind {
            BackendKind::Gpu => Box::new(GpuBackend::load(&gguf, &config, ctx_len)?),
            BackendKind::Cpu => Box::new(CpuBackend::load(&gguf, &config, ctx_len)?),
        };
        Ok(Self { config, tokenizer, backend })
    }

    /// Load a model **strictly on the CPU backend**, never touching the GPU.
    ///
    /// Identical to [`Engine::load_backend`] with [`BackendKind::Cpu`], but
    /// written so it references no GPU/kernel code at all — which lets CPU-only
    /// consumers (e.g. the end-to-end generation tests, or a build without
    /// ROCm) link and run without the HIP kernel library.
    pub fn load_cpu<P: AsRef<Path>>(paths: &[P], ctx_len: usize) -> Result<Self> {
        let gguf = GgufFile::open(paths)?;
        let config = Qwen3Config::from_gguf(&gguf)?;
        let tokenizer = Arc::new(Tokenizer::from_gguf(&gguf)?);
        let backend: Box<dyn Backend> = Box::new(CpuBackend::load(&gguf, &config, ctx_len)?);
        Ok(Self { config, tokenizer, backend })
    }

    /// Load a model, choosing the backend automatically:
    /// - `TEZLLM_DEVICE=cpu|gpu` forces that backend exactly;
    /// - otherwise the GPU is preferred, falling back to the CPU when no GPU is
    ///   available, so tezllm still runs on machines without ROCm.
    pub fn load_auto<P: AsRef<Path>>(paths: &[P], ctx_len: usize) -> Result<Self> {
        match BackendKind::from_env() {
            Some(kind) => Self::load_backend(paths, ctx_len, kind),
            None => match Self::load_backend(paths, ctx_len, BackendKind::Gpu) {
                Ok(engine) => Ok(engine),
                Err(e) => {
                    eprintln!("warning: GPU backend unavailable ({e}); falling back to CPU");
                    Self::load_backend(paths, ctx_len, BackendKind::Cpu)
                }
            },
        }
    }

    /// Convert this engine into a decode-prioritised batch scheduler
    /// (T-042) sharing this engine's backend. Requires the GPU backend
    /// loaded with `TEZLLM_BATCH` set (extra KV slots); without it the
    /// scheduler runs with a single slot and rejects multi-request
    /// batches.
    pub fn into_batch_scheduler(self, budget: usize) -> crate::batch::BatchScheduler {
        crate::batch::BatchScheduler::new(self.backend, self.config, self.tokenizer, budget)
    }

    /// Total bytes occupied by model weights on the backend.
    pub fn weight_bytes(&self) -> usize {
        self.backend.weight_bytes()
    }

    /// Sequence positions the KV cache can hold.
    pub fn ctx_len(&self) -> usize {
        self.backend.ctx_len()
    }

    /// Run one forward step for `token` at sequence position `pos`, delegating
    /// to the backend. Writes the token's K/V into the cache and (if
    /// `want_logits`) returns the logits for the next token.
    pub fn forward(
        &mut self,
        token: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        self.backend.forward(&self.config, token, pos, want_logits)
    }

    /// Embed `prompt` with **last-token pooling**: run the whole prompt
    /// through the model and return the final hidden state of the *last*
    /// token (residual stream after the output norm, before the lm_head).
    /// This is the standard decoder-only embedding recipe.
    ///
    /// Leaves the KV cache populated with the prompt; the next `generate`
    /// call overwrites it from position 0, so no explicit clear is needed.
    pub fn embed(&mut self, prompt: &[i32]) -> Result<Vec<f32>> {
        if prompt.is_empty() {
            return Err(CoreError::EmptyPrompt);
        }
        let n = prompt.len();
        for (i, &tok) in prompt.iter().enumerate() {
            if i + 1 == n {
                // Last token: return its hidden state.
                return self.backend.embed(&self.config, tok, i);
            }
            // Earlier tokens: just advance the KV cache.
            self.backend.forward(&self.config, tok, i, false)?;
        }
        unreachable!("prompt is non-empty")
    }

    /// Generate up to `max_tokens` tokens after `prompt` (prefill from
    /// position 0). Returns only the generated ids (not the prompt), plus
    /// prefill/decode timing stats. Stops early on any `stop` token.
    pub fn generate(&mut self, prompt: &[i32], params: &GenParams, stop: &[i32]) -> Result<GenOutput> {
        self.generate_streamed(prompt, params, stop, &mut |_| true)
    }

    /// Like [`Engine::generate`], but calls `on_token` for every generated
    /// token id as it is produced (after the stop check, before the next
    /// forward pass). If `on_token` returns `false`, generation stops early
    /// (used by the serving API to honour request-level stop sequences).
    pub fn generate_streamed(
        &mut self,
        prompt: &[i32],
        params: &GenParams,
        stop: &[i32],
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenOutput> {
        if prompt.is_empty() {
            return Err(CoreError::EmptyPrompt);
        }
        let n = prompt.len();
        let mut logits = None;
        let t_prefill = Instant::now();
        // Batched prefill (T-015): when TEZLLM_PREFILL_GEMM is set and the
        // backend has a GEMM path, forward the prompt in chunks of `prefill_chunk()`
        // (weight read once per chunk). Default off — the per-token loop
        // below is the behaviour on every model.
        let use_batch = std::env::var("TEZLLM_PREFILL_GEMM").is_ok()
            && self.backend.supports_batch_prefill();
        if use_batch {
            let chunk = prefill_chunk();
            let mut start = 0;
            while start < n {
                let end = (start + chunk).min(n);
                logits = self.backend.forward_batch(
                    &self.config,
                    &prompt[start..end],
                    start,
                    end == n,
                )?;
                start = end;
            }
        } else {
            for (i, &tok) in prompt.iter().enumerate() {
                logits = self.forward(tok, i, i + 1 == n)?;
            }
        }
        let prefill_secs = t_prefill.elapsed().as_secs_f64();

        let mut out: Vec<i32> = Vec::new();
        let mut lp: Vec<TokenLogprob> = Vec::new();
        let want_lp = params.logprobs || params.top_logprobs > 0;
        let t_decode = Instant::now();
        self.decode_until_stop(
            logits,
            n,
            params,
            prompt,
            stop,
            &mut out,
            &mut lp,
            &mut |tok| on_token(tok),
        )?;
        let decode_secs = t_decode.elapsed().as_secs_f64();

        let completion_tokens = out.len();
        Ok(GenOutput {
            tokens: out,
            stats: GenStats {
                prompt_tokens: n,
                prefill_secs,
                completion_tokens,
                decode_secs,
            },
            token_logprobs: if want_lp { Some(lp) } else { None },
        })
    }

    /// Sample from `logits` until a stop token or `max_tokens` is reached.
    /// Every accepted token is forwarded through the model, so the KV cache
    /// ends up containing exactly the tokens appended to `out` (at
    /// positions `pos`, `pos+1`, ...). `logits` must be the logits produced
    /// by the token at position `pos - 1` (or the prefill's last token).
    /// `prompt` is the full context (prompt + any prior conversation) used
    /// by the repetition penalty; `on_token` is invoked for each accepted
    /// token (streaming hook); if it returns `false`, decoding stops before
    /// that token is forwarded.
    ///
    /// The sampler is re-seeded from `params.seed` on every call, so each
    /// generation is reproducible for a fixed seed.
    /// One speculative round (T-013): draft up to 4 tokens from n-grams of
    /// the context, verify them against the model, and append the accepted
    /// prefix plus one correction/bonus token. Returns `None` when no draft
    /// is proposed (caller falls back to a normal step), `Some(Done)` when
    /// generation should stop, or `Some(Continue)` with the next logits and
    /// position. Greedy only: the first draft token is checked against the
    /// incoming logits before any batched work, so a miss costs one normal
    /// forward, not a wasted batch.
    #[allow(clippy::too_many_arguments)]
    fn spec_round(
        &mut self,
        lg: &[f32],
        pos: usize,
        params: &GenParams,
        prompt: &[i32],
        stop: &[i32],
        out: &mut Vec<i32>,
        on_token: &mut dyn FnMut(i32) -> bool,
        sampler: &mut Sampler,
    ) -> Result<Option<SpecAction>> {
        let mut context: Vec<i32> = Vec::with_capacity(prompt.len() + out.len());
        context.extend_from_slice(prompt);
        context.extend_from_slice(out);
        let remaining = params.max_tokens - out.len();
        let draft_max = std::env::var("TEZLLM_DRAFT_TOKENS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(2)
            .clamp(1, MAX_BATCH);
        let draft = draft_ngram(&context, remaining.min(draft_max));
        if draft.is_empty() {
            return Ok(None);
        }
        let first = sampler.sample(&lg, params);
        if stop.contains(&first) {
            return Ok(Some(SpecAction::Done));
        }
        if first != draft[0] {
            out.push(first);
            if !on_token(first) {
                return Ok(Some(SpecAction::Done));
            }
            let need = out.len() < params.max_tokens;
            let next = self.forward(first, pos, need)?;
            return Ok(Some(SpecAction::Continue(next, pos + 1)));
        }
        // First draft token confirmed: verify the whole draft in one
        // batched pass. batch[i] = logits after forwarding draft[i].
        let batch = self.backend.forward_batch_logits(&self.config, &draft, pos)?;
        let k = draft.len();
        for j in 1..k {
            out.push(draft[j - 1]);
            if !on_token(draft[j - 1]) {
                return Ok(Some(SpecAction::Done));
            }
            if out.len() >= params.max_tokens {
                return Ok(Some(SpecAction::Continue(None, pos + j)));
            }
            let mut lj = batch[j - 1].clone();
            apply_penalties(&mut lj, params, prompt, out);
            apply_logit_bias(&mut lj, &params.logit_bias);
            let s = sampler.sample(&lj, params);
            if stop.contains(&s) {
                return Ok(Some(SpecAction::Done));
            }
            if s != draft[j] {
                out.push(s);
                if !on_token(s) {
                    return Ok(Some(SpecAction::Done));
                }
                let need = out.len() < params.max_tokens;
                let next = self.forward(s, pos + j, need)?;
                return Ok(Some(SpecAction::Continue(next, pos + j + 1)));
            }
        }
        // All draft tokens accepted: append the last one, then a bonus.
        out.push(draft[k - 1]);
        if !on_token(draft[k - 1]) {
            return Ok(Some(SpecAction::Done));
        }
        if out.len() >= params.max_tokens {
            return Ok(Some(SpecAction::Continue(None, pos + k)));
        }
        let mut lb = batch[k - 1].clone();
        apply_penalties(&mut lb, params, prompt, out);
        apply_logit_bias(&mut lb, &params.logit_bias);
        let bonus = sampler.sample(&lb, params);
        if stop.contains(&bonus) {
            return Ok(Some(SpecAction::Done));
        }
        out.push(bonus);
        if !on_token(bonus) {
            return Ok(Some(SpecAction::Done));
        }
        let need = out.len() < params.max_tokens;
        let next = self.forward(bonus, pos + k, need)?;
        Ok(Some(SpecAction::Continue(next, pos + k + 1)))
    }

    fn decode_until_stop(
        &mut self,
        mut logits: Option<Vec<f32>>,
        mut pos: usize,
        params: &GenParams,
        prompt: &[i32],
        stop: &[i32],
        out: &mut Vec<i32>,
        lp: &mut Vec<TokenLogprob>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<()> {
        let mut sampler = Sampler::new(params.seed);
        let want_lp = params.logprobs || params.top_logprobs > 0;
        // Screened greedy head (T-029): pure greedy with no penalties or
        // logprobs can take the backend's argmax shortcut (sketch-bounded
        // lm_head, no full-vocab GEMV or download). Default off.
        let screen_ok = head_screen_enabled()
            && self.backend.has_head_screen()
            && params.temperature < 1e-6
            && !want_lp
            && params.logit_bias.is_empty()
            && params.repetition_penalty == 1.0
            && params.presence_penalty == 0.0
            && params.frequency_penalty == 0.0;
        let mut screened: Option<i32> = None;
        // TEZLLM_PHASES=1: wall-clock breakdown of the decode loop into
        // forward (GPU) vs sample (CPU) vs other (debug aid, cf. TEZLLM_SYNC).
        let phases = std::env::var("TEZLLM_PHASES").is_ok();
        let (mut t_fwd, mut t_smp, t_begin) = (0f64, 0f64, Instant::now());
        while out.len() < params.max_tokens {
            let next = if let Some(t) = screened.take() {
                // Screened step (T-029): the backend's screened head
                // already selected this token on the previous iteration.
                t
            } else {
                let mut lg = logits
                    .take()
                    .ok_or_else(|| CoreError::Config("missing logits".into()))?;
                let t_s0 = Instant::now();
                apply_penalties(&mut lg, params, prompt, out);
                // logit_bias last: the bias lands on the final distribution
                // the sampler (and any logprob recording) sees.
                apply_logit_bias(&mut lg, &params.logit_bias);
                // Speculative decoding (T-013): greedy-only, n-gram draft
                // verified in one batched pass. Default off; when no draft
                // is proposed, fall through to the normal single-token step.
                let spec_enabled = std::env::var("TEZLLM_SPEC_DECODE").is_ok()
                    && params.temperature < 1e-6
                    && !want_lp
                    && self.backend.supports_batch_prefill();
                if spec_enabled {
                    if let Some(action) = self.spec_round(
                        &lg, pos, params, prompt, stop, out, on_token, &mut sampler,
                    )? {
                        match action {
                            SpecAction::Done => break,
                            SpecAction::Continue(next_logits, next_pos) => {
                                logits = next_logits;
                                pos = next_pos;
                                continue;
                            }
                        }
                    }
                }
                let next = sampler.sample(&lg, params);
                t_smp += t_s0.elapsed().as_secs_f64();
                // Record logprobs from the exact distribution we sampled
                // from (penalties + temperature + filtering already applied).
                // Kept 1:1 with `out` (stop tokens break above, before the
                // push).
                if want_lp && (next as usize) < lg.len() {
                    let top = if params.top_logprobs > 0 {
                        top_logprobs(&lg, params.top_logprobs)
                            .into_iter()
                            .map(|(id, l)| (id as i32, l))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    lp.push(TokenLogprob {
                        token: next,
                        logprob: log_softmax_at(&lg, next as usize),
                        top,
                    });
                }
                next
            };
            if stop.contains(&next) {
                break;
            }
            out.push(next);
            if !on_token(next) {
                break;
            }
            // Skip the logits GEMV when this is the final token.
            let need_logits = out.len() < params.max_tokens;
            let t_f0 = Instant::now();
            if screen_ok && need_logits {
                // Screened greedy head (T-029): forward + sketch-bounded
                // argmax in one round trip; no full-vocab GEMV or download.
                screened = Some(self.backend.forward_argmax(&self.config, next, pos)?);
            } else {
                logits = self.forward(next, pos, need_logits)?;
            }
            t_fwd += t_f0.elapsed().as_secs_f64();
            pos += 1;
        }
        if phases {
            let total = t_begin.elapsed().as_secs_f64();
            let n = out.len().max(1);
            let other = total - t_fwd - t_smp;
            eprintln!(
                "phases ({} tok): total {:.1} ms | forward {:.1} ms ({:.1} ms/tok) | \
                 sample {:.1} ms ({:.2} ms/tok) | other {:.1} ms",
                out.len(),
                total * 1e3,
                t_fwd * 1e3,
                t_fwd * 1e3 / n as f64,
                t_smp * 1e3,
                t_smp * 1e3 / n as f64,
                other * 1e3,
            );
        }
        Ok(())
    }
}

/// Timing/throughput stats for one generation (prefill + decode phases).
#[derive(Debug, Clone, Copy, Default)]
pub struct GenStats {
    /// Tokens processed during prefill.
    pub prompt_tokens: usize,
    /// Wall-clock seconds spent in prefill.
    pub prefill_secs: f64,
    /// Tokens generated during decode.
    pub completion_tokens: usize,
    /// Wall-clock seconds spent in decode.
    pub decode_secs: f64,
}

impl GenStats {
    /// Prefill throughput (tokens/sec); 0 if unmeasured.
    pub fn prefill_tps(&self) -> f64 {
        if self.prefill_secs > 0.0 {
            self.prompt_tokens as f64 / self.prefill_secs
        } else {
            0.0
        }
    }

    /// Decode throughput (tokens/sec); 0 if unmeasured.
    pub fn decode_tps(&self) -> f64 {
        if self.decode_secs > 0.0 {
            self.completion_tokens as f64 / self.decode_secs
        } else {
            0.0
        }
    }
}

/// Output of [`Engine::generate`]: the generated tokens plus timing stats.
#[derive(Debug, Clone)]
pub struct GenOutput {
    pub tokens: Vec<i32>,
    pub stats: GenStats,
    /// Per-token log-probabilities, 1:1 with `tokens`. `Some` only when
    /// `GenParams::logprobs` (or `top_logprobs`) was requested.
    pub token_logprobs: Option<Vec<TokenLogprob>>,
}

/// Result of one chat turn.
#[derive(Debug, Clone)]
pub struct ChatReply {
    /// Decoded assistant text (stop tokens excluded).
    pub text: String,
    /// Number of tokens generated.
    pub n_tokens: usize,
    /// Prefill/decode timing stats for this turn.
    pub stats: GenStats,
}

/// Stateful multi-turn chat over a single [`Engine`].
///
/// The KV cache is reused across turns: each turn only forwards the tokens
/// that are new relative to the cached token stream (longest common prefix
/// of the newly rendered+encoded conversation against what is already fed).
/// If re-tokenizing the grown conversation diverges from the cached stream
/// (BPE seam effects at the assistant/user boundary), the engine is simply
/// re-prefilled from position 0 — always correct, occasionally slower.
pub struct ChatSession {
    engine: Engine,
    system: Option<String>,
    history: Vec<chat::Message>,
    /// Token ids currently resident in the KV cache (positions `0..len`).
    fed: Vec<i32>,
}

impl ChatSession {
    pub fn new(engine: Engine, system: Option<&str>) -> Self {
        Self {
            engine,
            system: system.map(str::to_owned),
            history: Vec::new(),
            fed: Vec::new(),
        }
    }

    pub fn engine(&self) -> &Engine {
        &self.engine
    }
    pub fn engine_mut(&mut self) -> &mut Engine {
        &mut self.engine
    }
    pub fn history(&self) -> &[chat::Message] {
        &self.history
    }

    /// Forget the conversation and the cached token stream. The KV cache is
    /// overwritten from position 0 on the next turn; no explicit clear needed.
    pub fn reset(&mut self) {
        self.history.clear();
        self.fed.clear();
    }

    /// Append a user message and generate the assistant reply.
    pub fn send(&mut self, user: &str, params: &GenParams) -> Result<ChatReply> {
        self.history.push(chat::Message::user(user));
        self.turn(params)
    }

    /// Generate the next assistant turn from the current history.
    pub fn turn(&mut self, params: &GenParams) -> Result<ChatReply> {
        let text = chat::render_auto(
            self.engine.tokenizer.chat_template(),
            self.system.as_deref(),
            &self.history,
        )?;
        let all = self.engine.tokenizer.encode(&text)?;

        // Longest common prefix with the cached token stream.
        let mut prefix = 0;
        while prefix < self.fed.len() && prefix < all.len() && self.fed[prefix] == all[prefix] {
            prefix += 1;
        }
        // Divergence inside already-cached content (template or BPE seam
        // changed the tokenization): re-prefill the whole conversation.
        if prefix < self.fed.len() {
            prefix = 0;
        }
        // `fed` must mirror exactly the tokens we are confident are cached and
        // correct: all[0..prefix]. Truncate drops any stale tail (only matters
        // on the re-prefill path, where prefix resets to 0).
        self.fed.truncate(prefix);

        // Forward the new tokens, keeping the last one's logits.
        let mut logits = None;
        let mut pos = prefix;
        let t_prefill = Instant::now();
        for (i, &tok) in all[prefix..].iter().enumerate() {
            logits = self.engine.forward(tok, pos, i + 1 == all.len() - prefix)?;
            pos += 1;
        }
        let prefill_secs = t_prefill.elapsed().as_secs_f64();
        let prefill_tokens = all.len().saturating_sub(prefix);
        self.fed.extend_from_slice(&all[prefix..]);

        // Degenerate case: the new encoding added no tokens (the conversation
        // is fully cached). Re-forward the last token to obtain logits.
        if logits.is_none() {
            if let Some(&last) = all.last() {
                logits = self.engine.forward(last, all.len() - 1, true)?;
            }
        }

        // Generate the reply; every accepted token is forwarded, so the
        // cache ends up containing exactly `fed` afterwards.
        let stop = chat::stop_token_ids(self.engine.tokenizer.eos());
        let mut out: Vec<i32> = Vec::new();
        let t_decode = Instant::now();
        self.engine.decode_until_stop(
            logits,
            pos,
            params,
            &all,
            &stop,
            &mut out,
            // ChatSession has no logprob channel (the CLI never requests
            // them); collection stays off for chat turns.
            &mut Vec::new(),
            &mut |_: i32| true,
        )?;
        let decode_secs = t_decode.elapsed().as_secs_f64();
        self.fed.extend_from_slice(&out);

        let reply_text = self.engine.tokenizer.decode(&out);
        self.history.push(chat::Message::assistant(reply_text.clone()));
        Ok(ChatReply {
            text: reply_text,
            n_tokens: out.len(),
            stats: GenStats {
                prompt_tokens: prefill_tokens,
                prefill_secs,
                completion_tokens: out.len(),
                decode_secs,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs the Qwen3 GGUF in models/ and a GPU; run with --ignored"]
    fn batched_prefill_matches_single_token() {
        let root = env!("CARGO_MANIFEST_DIR");
        let root = std::path::Path::new(root)
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let p = root.join("models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf");
        if !p.exists() {
            eprintln!("skipping: Qwen3 model not present");
            return;
        }
        // 25-token prompt: 3 full chunks + a padded partial chunk.
        let prompt = "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is";
        let params = GenParams {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            seed: 0x5EED,
            max_tokens: 4,
            ..Default::default()
        };
        let mut engine = Engine::load(&[p.clone()], 512).expect("load gpu");
        let ids = engine.tokenizer.encode(prompt).expect("encode");
        let plain = engine.generate(&ids, &params, &[]).expect("generate plain");
        // Same generation with the batched (GEMM) prefill enabled.
        std::env::set_var("TEZLLM_PREFILL_GEMM", "1");
        let batched = engine.generate(&ids, &params, &[]).expect("generate batched");
        std::env::remove_var("TEZLLM_PREFILL_GEMM");
        assert_eq!(
            plain.tokens, batched.tokens,
            "batched prefill must reproduce the per-token generation: {plain:?} vs {batched:?}"
        );
        let text = engine.tokenizer.decode(&batched.tokens);
        assert!(text.contains("Rome"), "expected 'Rome', got {text:?}");
    }

    #[test]
    fn draft_ngram_finds_repeated_suffix() {
        // "The capital of France is" pattern: suffix "is Paris" seen before.
        let ctx = [1, 2, 3, 4, 5, 6, 1, 2, 3, 4];
        assert_eq!(draft_ngram(&ctx, 4), vec![5, 6, 1, 2]);
        assert_eq!(draft_ngram(&ctx, 1), vec![5]);
        // No repeat -> empty.
        assert!(draft_ngram(&[1, 2, 3, 4, 5], 4).is_empty());
        assert!(draft_ngram(&[1, 2], 4).is_empty());
        // Longest window wins over a shorter one.
        let ctx = [7, 8, 9, 10, 11, 7, 8, 9, 10];
        assert_eq!(draft_ngram(&ctx, 4), vec![11, 7, 8, 9]);
    }

    #[test]
    #[ignore = "needs the Qwen3 GGUF in models/ and a GPU; run with --ignored"]
    fn kv_fp16_matches_fp32() {
        let root = env!("CARGO_MANIFEST_DIR");
        let root = std::path::Path::new(root)
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let p = root.join("models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf");
        if !p.exists() {
            eprintln!("skipping: Qwen3 model not present");
            return;
        }
        let prompt = "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of Portugal is Lisbon. The capital of";
        let params = GenParams {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            seed: 0x5EED,
            max_tokens: 32,
            ..Default::default()
        };
        let mut engine = Engine::load(&[p.clone()], 512).expect("load fp32");
        let ids = engine.tokenizer.encode(prompt).expect("encode");
        let fp32 = engine.generate(&ids, &params, &[]).expect("generate fp32");
        std::env::set_var("TEZLLM_KV_FP16", "1");
        let mut engine = Engine::load(&[p], 512).expect("load fp16");
        let fp16 = engine.generate(&ids, &params, &[]).expect("generate fp16");
        std::env::remove_var("TEZLLM_KV_FP16");
        assert_eq!(
            fp32.tokens, fp16.tokens,
            "fp16 KV must reproduce fp32 greedy output: {fp32:?} vs {fp16:?}"
        );
    }

    #[test]
    #[ignore = "needs the Qwen3 GGUF in models/ and a GPU; run with --ignored"]
    fn spec_decode_matches_greedy() {
        let root = env!("CARGO_MANIFEST_DIR");
        let root = std::path::Path::new(root)
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let p = root.join("models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf");
        if !p.exists() {
            eprintln!("skipping: Qwen3 model not present");
            return;
        }
        // Repetitive prompt: n-gram drafts should hit often.
        let prompt = "The capital of France is Paris. The capital of Germany is Berlin. The capital of Italy is Rome. The capital of Spain is Madrid. The capital of";
        let params = GenParams {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            seed: 0x5EED,
            max_tokens: 16,
            ..Default::default()
        };
        let mut engine = Engine::load(&[p.clone()], 512).expect("load gpu");
        let ids = engine.tokenizer.encode(prompt).expect("encode");
        let plain = engine.generate(&ids, &params, &[]).expect("generate plain");
        std::env::set_var("TEZLLM_SPEC_DECODE", "1");
        let spec = engine.generate(&ids, &params, &[]).expect("generate spec");
        std::env::remove_var("TEZLLM_SPEC_DECODE");
        assert_eq!(
            plain.tokens, spec.tokens,
            "spec decode must reproduce greedy output: {plain:?} vs {spec:?}"
        );
    }
}