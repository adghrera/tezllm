//! ROCm/HIP compute backend for tezllm.
//!
//! Two layers:
//! - Raw FFI to the HIP runtime (`hipMalloc`, `hipMemcpy`, …) and to the
//!   compiled kernel entry points in `libtezllm_kernels.a` (built by build.rs).
//! - `Device` / `Buffer` wrappers with checked error handling.
//!
//! Kernel entry points are `unsafe fn`: the caller guarantees that pointers
//! are valid device memory of at least the stated length. `TEZLLM_SYNC=1`
//! makes every kernel call synchronize (debug aid; off by default).
//!
//! The `refcpu` module reimplements every quant layout on the CPU — it is the
//! golden reference the kernel unit tests compare against, and the basis for
//! a future CPU fallback path.

use std::{
    ffi::{c_void, CStr},
    os::raw::c_char,
    sync::atomic::{AtomicBool, Ordering},
};

pub mod heartbeat;

// ---------------------------------------------------------------------------
// errors
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
#[error("HIP error {code}: {message}")]
pub struct Error {
    code: i32,
    message: String,
}

#[derive(Debug, thiserror::Error)]
pub enum InitError {
    #[error("no HIP devices found")]
    NoDevices,
    #[error("device index {0} out of range (found {1})")]
    DeviceOutOfRange(usize, usize),
}

type Result<T> = std::result::Result<T, Error>;

fn check(code: i32) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let message = unsafe {
        let p = hipGetErrorString(code);
        if p.is_null() {
            format!("code {code}")
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    Err(Error { code, message })
}

/// One GEMV job for the MMVQ group kernel (T-026): `w` is the weight
/// matrix start, `y` the output start, `mode` 0 = Q4_K, 1 = Q6_K.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct MmvqGroupDesc {
    pub w: *const c_void,
    pub y: *mut f32,
    pub row_bytes: i64,
    pub rows: i32,
    pub cols: i32,
    pub mode: i32,
    pub n_blocks: i32,
}

extern "C" {
    fn hipStreamCreate(stream: *mut *mut c_void) -> i32;
    fn hipStreamCreateWithFlags(stream: *mut *mut c_void, flags: u32) -> i32;
    fn tezllm_readahead(
        w: *const c_void, bytes: i64, dummy: *mut f32, stream: *mut c_void,
    ) -> i32;
    fn hipStreamDestroy(stream: *mut c_void) -> i32;
    fn hipStreamBeginCapture(stream: *mut c_void, mode: i32) -> i32;
    fn hipStreamEndCapture(stream: *mut c_void, graph: *mut *mut c_void) -> i32;
    fn hipGraphInstantiate(
        graph_exec: *mut *mut c_void, graph: *mut c_void,
        params: *mut c_void, deps: *mut c_void, flags: u32,
    ) -> i32;
    fn hipGraphLaunch(graph_exec: *mut c_void, stream: *mut c_void) -> i32;
    fn hipGraphDestroy(graph: *mut c_void) -> i32;
    fn hipGraphExecDestroy(graph_exec: *mut c_void) -> i32;
}

/// Check a kernel return code; optionally synchronize (TEZLLM_SYNC=1).
/// With TEZLLM_PROFILE=1, synchronize after every call and record the
/// per-call durations (µs); after 200 calls, print them (in call order)
/// and stop profiling. The call order is deterministic within a forward
/// step, so the pattern repeats every layer.
fn finish(code: i32) -> Result<()> {
    check(code)?;
    if PROFILE_EVERY_CALL.load(Ordering::Relaxed) {
        Device::synchronize()?;
        let now = std::time::Instant::now();
        let mut last = PROFILE_LAST.lock().unwrap();
        if let Some(prev) = *last {
            let mut hist = PROFILE_HIST.lock().unwrap();
            hist.push(now.duration_since(prev).as_secs_f64() * 1e6);
            if hist.len() >= 200 {
                eprintln!("profile: per-call durations (µs), first 200 calls:");
                for (i, d) in hist.iter().enumerate() {
                    eprintln!("  call {i:3}: {d:9.1}");
                }
                PROFILE_EVERY_CALL.store(false, Ordering::Relaxed);
                hist.clear();
            }
        }
        *last = Some(now);
    } else if SYNC_EVERY_CALL.load(Ordering::Relaxed) {
        Device::synchronize()?;
    }
    Ok(())
}

static SYNC_EVERY_CALL: AtomicBool = AtomicBool::new(false);
/// HIP stream used by the kernel wrappers (0 = legacy default stream).
/// HIP-graph capture sets this to the capture stream for the duration of
/// one `step()`; every other call site leaves it at 0.
static CURRENT_STREAM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Set the stream the kernel wrappers launch on (0 = legacy default).
pub fn set_stream(stream: u64) {
    CURRENT_STREAM.store(stream, Ordering::Relaxed);
}

/// Suppress the TEZLLM_SYNC / TEZLLM_PROFILE synchronizations in
/// [`finish`] while HIP graph capture runs (synchronizing during
/// capture is illegal). `on` disables them; pass `false` to restore
/// the env-flag behaviour (read fresh, so the default off stays off).
pub fn suppress_sync(on: bool) {
    if on {
        SYNC_EVERY_CALL.store(false, Ordering::Relaxed);
        PROFILE_EVERY_CALL.store(false, Ordering::Relaxed);
    } else {
        let sync = std::env::var("TEZLLM_SYNC")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        let profile = std::env::var("TEZLLM_PROFILE")
            .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
            .unwrap_or(false);
        SYNC_EVERY_CALL.store(sync, Ordering::Relaxed);
        PROFILE_EVERY_CALL.store(profile, Ordering::Relaxed);
    }
}

fn current_stream() -> *mut c_void {
    CURRENT_STREAM.load(Ordering::Relaxed) as usize as *mut c_void
}
static PROFILE_EVERY_CALL: AtomicBool = AtomicBool::new(false);
static PROFILE_LAST: std::sync::Mutex<Option<std::time::Instant>> = std::sync::Mutex::new(None);
static PROFILE_HIST: std::sync::Mutex<Vec<f64>> = std::sync::Mutex::new(Vec::new());

fn init_sync_flag() {
    // Called lazily via a wrapper so we read the env exactly once.
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::SeqCst) {
        let sync = std::env::var("TEZLLM_SYNC").map(|v| v == "1" || v.eq_ignore_ascii_case("true")).unwrap_or(false);
        SYNC_EVERY_CALL.store(sync, Ordering::Relaxed);
        let profile = std::env::var("TEZLLM_PROFILE").map(|v| v == "1" || v.eq_ignore_ascii_case("true")).unwrap_or(false);
        PROFILE_EVERY_CALL.store(profile, Ordering::Relaxed);
    }
}

// ---------------------------------------------------------------------------
// HIP runtime FFI
// ---------------------------------------------------------------------------

const HIP_MEMCPY_HOST_TO_DEVICE: i32 = 1;
const HIP_MEMCPY_DEVICE_TO_HOST: i32 = 2;

extern "C" {
    fn hipInit(flags: u32) -> i32;
    fn hipGetDeviceCount(count: *mut i32) -> i32;
    fn hipSetDevice(device: i32) -> i32;
    fn hipDeviceGetName(name: *mut c_char, len: i32, dev: i32) -> i32;
    fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> i32;
    fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> i32;
    fn hipFree(ptr: *mut c_void) -> i32;
    fn hipMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;
    fn hipMemset(ptr: *mut c_void, value: i32, count: usize) -> i32;
    fn hipHostMalloc(ptr: *mut *mut c_void, size: usize, flags: u32) -> i32;
    fn hipHostFree(ptr: *mut c_void) -> i32;
    fn hipDeviceSynchronize() -> i32;
    fn hipGetErrorString(err: i32) -> *const c_char;
    fn hipMemsetAsync(ptr: *mut c_void, value: i32, count: usize, stream: *mut c_void) -> i32;
    fn hipEventCreateWithFlags(event: *mut *mut c_void, flags: u32) -> i32;
    fn hipEventRecord(event: *mut c_void, stream: *mut c_void) -> i32;
    fn hipEventSynchronize(event: *mut c_void) -> i32;
    fn hipEventElapsedTime(ms: *mut f32, start: *mut c_void, end: *mut c_void) -> i32;
    fn hipEventDestroy(event: *mut c_void) -> i32;
}

/// T-033 diagnostic: GPU event-pair timers (default flags = timing enabled).
/// `Event::record` is async (a GPU timestamp write); elapsed time is only
/// readable after `synchronize`. Used to attribute in-sequence decode time
/// per kernel/phase without host-side round trips.
pub struct Event(*mut c_void);
impl Event {
    pub fn new() -> Result<Event> {
        let mut e: *mut c_void = std::ptr::null_mut();
        check(unsafe { hipEventCreateWithFlags(&mut e, 0) })?;
        Ok(Event(e))
    }
    pub fn record(&self) -> Result<()> {
        check(unsafe { hipEventRecord(self.0, current_stream()) })
    }
    pub fn synchronize(&self) -> Result<()> {
        check(unsafe { hipEventSynchronize(self.0) })
    }
    pub fn elapsed_ms_since(&self, start: &Event) -> Result<f32> {
        let mut ms = 0f32;
        check(unsafe { hipEventElapsedTime(&mut ms, start.0, self.0) })?;
        Ok(ms)
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        unsafe { hipEventDestroy(self.0) };
    }
}
// Event handles are process-global GPU timestamps; recording/syncing happen
// from the single decode thread (same pattern as `Pinned`).
unsafe impl Send for Event {}
unsafe impl Sync for Event {}

/// `hipHostMalloc` flag: default (page-locked, DMA-able) host memory.
const HIP_HOST_MALLOC_DEFAULT: u32 = 0;

// ---------------------------------------------------------------------------
// kernel entry points (libtezllm_kernels.a)
// ---------------------------------------------------------------------------

/// One GEMV group in a batched [`gemv_multi`] launch (must match the C++
/// `GemvMultiDesc` in `tezllm_kernels.hip` exactly: 3 pointers, an i64, then
/// four i32 — 48 bytes, 8-byte aligned, no padding).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemvMultiDesc {
    /// Device: row-major quantized weights for this group.
    pub w: *const c_void,
    /// Device: this group's input vector (`cols` floats).
    pub x: *const f32,
    /// Device: this group's output (`rows` floats).
    pub y: *mut f32,
    /// Bytes per weight row for this group's dtype/cols.
    pub row_bytes: i64,
    pub rows: i32,
    pub cols: i32,
    /// Internal dtype code (see [`gemv_mode_of`]).
    pub mode: i32,
    /// `cols / 256` for K-quants, else 0.
    pub n_blocks: i32,
}

/// One GEMV group in a fast [`gemv_multi_fast`] launch (must match the C++
/// `GemvMultiDescQ` in `tezllm_kernels.hip` exactly: 4 pointers, an i64,
/// then four i32 — 48 bytes, 8-byte aligned, no padding). The group's input
/// is pre-quantized to int8 (`qx`, `cols` bytes) with per-32 scales (`xs`,
/// `cols / 32` floats).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GemvMultiDescQ {
    /// Device: row-major quantized weights for this group.
    pub w: *const c_void,
    /// Device: this group's pre-quantized input (`cols` int8 values).
    pub qx: *const i8,
    /// Device: per-32-value scales for `qx` (`cols / 32` floats).
    pub xs: *const f32,
    /// Device: this group's output (`rows` floats).
    pub y: *mut f32,
    /// Bytes per weight row for this group's dtype/cols.
    pub row_bytes: i64,
    pub rows: i32,
    pub cols: i32,
    /// Internal dtype code (see [`gemv_mode_of`]).
    pub mode: i32,
    /// `cols / 256` for K-quants, else 0.
    pub n_blocks: i32,
}

/// Map a GGUF dtype code to the kernel's internal MODE constant (mirrors
/// `mode_of` in `tezllm_kernels.hip`). Returns `None` for unknown dtypes.
pub fn gemv_mode_of(gguf_dtype: i32) -> Option<i32> {
    // internal: F32=0 F16=1 BF16=2 Q4_0=3 Q8_0=4 Q4_K=5 Q6_K=6 IQ4_NL=7 Q5_K=8
    Some(match gguf_dtype {
        0 => 0,   // F32
        1 => 1,   // F16
        30 => 2,  // BF16
        2 => 3,   // Q4_0
        8 => 4,   // Q8_0
        12 => 5,  // Q4_K
        14 => 6,  // Q6_K
        20 => 7,  // IQ4_NL
        13 => 8,  // Q5_K
        _ => return None,
    })
}

extern "C" {
    fn tezllm_gemv(
        w: *const c_void, dtype: i32, rows: i32, cols: i32, x: *const f32, y: *mut f32,
        stream: *mut c_void,
    ) -> i32;
    fn tezllm_gemv_pitch(
        w: *const c_void, dtype: i32, rows: i32, cols: i32, x: *const f32, y: *mut f32,
        row_pitch: i64, stream: *mut c_void,
    ) -> i32;
    fn tezllm_gemv_mmvq(
        w: *const c_void, dtype: i32, rows: i32, cols: i32, x: *const f32, y: *mut f32,
        stream: *mut c_void, use_dpp: i32,
    ) -> i32;
    fn tezllm_quantize_x8(
        x: *const f32, qx: *mut i8, xs: *mut f32, cols: i32, stream: *mut c_void,
    ) -> i32;
    fn tezllm_gemv_mmvq_preq(
        w: *const c_void, dtype: i32, rows: i32, cols: i32,
        qx: *const i8, xs: *const f32, y: *mut f32, stream: *mut c_void, use_dpp: i32,
    ) -> i32;
    fn tezllm_gemv_q4k_mmvq_persistent(
        w: *const c_void, rows: i32, cols: i32,
        qx: *const i8, xs: *const f32, y: *mut f32, stream: *mut c_void,
    ) -> i32;
    fn tezllm_gemv_q4k_mmvq_2warp(
        w: *const c_void, rows: i32, cols: i32,
        qx: *const i8, xs: *const f32, y: *mut f32, stream: *mut c_void,
    ) -> i32;
    fn tezllm_gemv_mmvq_group(
        descs: *const MmvqGroupDesc, row_cum: *const i32,
        n_groups: i32, total_rows: i32,
        qx: *const i8, xs: *const f32, cols: i32, stream: *mut c_void,
        use_dpp: i32, fixed_mode: i32,
    ) -> i32;
    fn tezllm_hs_clear(scalars: *mut f32, stream: *mut c_void) -> i32;
    fn tezllm_hs_range_q6k(
        w: *const c_void, rows: i32, cols: i32, row_bytes: i64, peak: *mut u32,
        stream: *mut c_void,
    ) -> i32;
    fn tezllm_hs_encode_q6k(
        w: *const c_void, rows: i32, cols: i32, row_bytes: i64, base: u32,
        sketch: *mut c_void, stream: *mut c_void,
    ) -> i32;
    fn tezllm_hs_prep(
        xq: *const i8, xs: *const f32, prep: *mut f32, cols: i32, stream: *mut c_void,
    ) -> i32;
    fn tezllm_hs_scan(
        sketch: *const c_void, base: u32, xq: *const i8, prep: *const f32,
        u: *mut f32, best: *mut u64, rows: i32, cols: i32, stream: *mut c_void,
    ) -> i32;
    fn tezllm_hs_threshold(
        best: *const u64, n_best: i32, w: *const c_void, qx: *const i8,
        xs: *const f32, cols: i32, row_bytes: i64, scalars: *mut f32,
        stream: *mut c_void,
    ) -> i32;
    fn tezllm_hs_candidates(
        u: *const f32, scalars: *const f32, rows: i32, list: *mut i32, cap: i32,
        stream: *mut c_void,
    ) -> i32;
    fn tezllm_hs_exact(
        w: *const c_void, list: *const i32, scalars: *const f32, qx: *const i8,
        xs: *const f32, cols: i32, row_bytes: i64, n_entries: i32,
        out_rows: *mut i32, out_vals: *mut f32, stream: *mut c_void,
    ) -> i32;
    fn tezllm_prealloc(max_cols: i32, max_rows: i32) -> i32;
    fn tezllm_gemv_q8_0_silu(
        w: *const c_void, rows: i32, cols: i32, x: *const f32, y: *mut f32, inv: f32,
    ) -> i32;
    fn tezllm_gemv_multi(
        descs: *const GemvMultiDesc, row_cum: *const i32, n_groups: i32, total_rows: i32,
    ) -> i32;
    fn tezllm_gemm(
        w: *const c_void, dtype: i32, rows: i32, cols: i32, x: *const f32, y: *mut f32,
        n_tokens: i32,
    ) -> i32;
    fn tezllm_gemm_wmma_tile(
        w: *const c_void, dtype: i32, rows: i32, cols: i32,
        x: *const f32, y: *mut f32, n_tokens: i32, tm_units: i32, tn_units: i32,
    ) -> i32;
    fn tezllm_gemm_wmma(
        w: *const c_void, dtype: i32, rows: i32, cols: i32, x: *const f32, y: *mut f32,
        n_tokens: i32,
    ) -> i32;
    fn tezllm_quantize_x8_rows(
        x: *const f32, qx: *mut i8, xs: *mut f32, n_rows: i32, cols: i32, stream: *mut c_void,
    ) -> i32;
    fn tezllm_gemm_fast(
        w: *const c_void, dtype: i32, rows: i32, cols: i32, qx: *const i8, xs: *const f32,
        y: *mut f32, n_tokens: i32,
    ) -> i32;
    fn tezllm_gemv_multi_fast(
        descs: *const GemvMultiDescQ, row_cum: *const i32, n_groups: i32, total_rows: i32,
    ) -> i32;
    fn tezllm_copy(src: *const f32, dst: *mut f32, n: i32) -> i32;
    fn tezllm_embed(
        table: *const c_void, dtype: i32, token_ptr: *const u32, cols: i32, out: *mut f32,
        stream: *mut c_void,
    ) -> i32;
    fn tezllm_rmsnorm(
        x: *mut f32, addend: *const f32, w: *const f32, y: *mut f32,
        n_rows: i32, n_cols: i32, x_stride: i64, y_stride: i64, eps: f32,
        stream: *mut c_void,
    ) -> i32;
    fn tezllm_moe_reduce(
        dn: *const f32, w: *const f32, out: *mut f32, n_slots: i32, e: i32,
    ) -> i32;
    fn tezllm_add(a: *const f32, b: *const f32, c: *mut f32, n: i32, stream: *mut c_void) -> i32;
    fn tezllm_swiglu(gate: *const f32, up: *const f32, out: *mut f32, n: i32, stream: *mut c_void) -> i32;
    fn tezllm_swiglu_multi(gu: *const f32, act: *mut f32, pairs: i32, n: i32) -> i32;
    fn tezllm_rope(x: *mut f32, n_heads: i32, head_dim: i32, pos_ptr: *const i32, theta: f32, stream: *mut c_void) -> i32;
    fn tezllm_cache_write(
        cache: *mut f32, src: *const f32, pos_ptr: *const i32, n: i32, row_stride: i64,
        stream: *mut c_void,
    ) -> i32;
    fn tezllm_cache_write_fp16(
        cache: *mut u16, src: *const f32, pos_ptr: *const i32, n: i32, row_stride: i64,
        stream: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn tezllm_qk_norm_rope_cache(
        q: *mut f32, wq: *const f32, k: *mut f32, wk: *const f32, v: *const f32,
        k_cache: *mut f32, v_cache: *mut f32, pos_ptr: *const i32,
        n_head: i32, n_kv: i32, head_dim: i32, kv_stride: i64, eps: f32, theta: f32,
        stream: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn tezllm_qk_norm_rope_cache_fp16(
        q: *mut f32, wq: *const f32, k: *mut f32, wk: *const f32, v: *const f32,
        k_cache: *mut u16, v_cache: *mut u16, pos_ptr: *const i32,
        n_head: i32, n_kv: i32, head_dim: i32, kv_stride: i64, eps: f32, theta: f32,
        stream: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn tezllm_attn(
        q: *const f32, k_cache: *const f32, v_cache: *const f32, out: *mut f32,
        partial: *mut f32, ml: *mut f32,
        n_heads_q: i32, n_heads_kv: i32, head_dim: i32, pos_ptr: *const i32, scale: f32,
        kv_row_stride: i64, n_tiles: i32, stream: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn tezllm_attn_fp16(
        q: *const f32, k_cache: *const u16, v_cache: *const u16, out: *mut f32,
        partial: *mut f32, ml: *mut f32,
        n_heads_q: i32, n_heads_kv: i32, head_dim: i32, pos_ptr: *const i32, scale: f32,
        kv_row_stride: i64, n_tiles: i32, stream: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn tezllm_ssm_step(
        qkv_mixed: *const f32, z: *const f32, ba: *const f32,
        conv_state: *mut f32, state: *mut f32,
        conv_w: *const f32, norm_w: *const f32, dt: *const f32,
        conv_out: *mut f32, normed: *mut f32,
        channels: i32, d_inner: i32, d_state: i32,
        n_k_heads: i32, n_v_heads: i32, k: i32,
        eps: f32, scale: f32,
    ) -> i32;
    fn tezllm_hc_rmsnorm(
        x: *const f32, w: *const f32, y: *mut f32,
        e: i32, hc: i32, eps: f32,
    ) -> i32;
    fn tezllm_hc_lo(
        lo_inject: *const f32, lo: *mut f32, inject: *mut f32,
        n_lo: i32, hc: i32, inv_hc: f32,
    ) -> i32;
    fn tezllm_hc_inject(
        lo_inject: *const f32, inject: *mut f32,
        n_lo: i32, hc: i32, inv_hc: f32,
    ) -> i32;
    fn tezllm_hc_gated_mean(
        xn: *const f32, gate: *const f32, mixed: *mut f32,
        e: i32, hc: i32, inv_hc: f32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn tezllm_hc_mix_fused(
        x: *const f32, norm_w: *const f32, xn: *mut f32,
        down_w: *const c_void, down_rows: i32, down_cols: i32, down_splits: i32,
        lo_inject: *mut f32, inject: *mut f32,
        n_lo: i32, want_inject: i32,
        up_w: *const c_void, up_rows: i32, up_cols: i32, inv: f32,
        gate: *mut f32, mixed: *mut f32,
        e: i32, hc: i32, eps: f32, inv_hc: f32,
        ctl: *mut c_void, grid: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn tezllm_hc_combine(
        res: *mut f32, block_out: *const f32, inject: *const f32,
        e: i32, hc: i32,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn tezllm_moe_router(
        logits: *const f32, x: *const f32, shexp_gate: *const f32,
        gate_w: *const c_void, up_w: *const c_void, down_w: *const c_void,
        sh_gate_w: *const c_void, sh_up_w: *const c_void, sh_down_w: *const c_void,
        gu_y: *mut f32, dn_y: *mut f32, act: *const f32,
        ids: *mut i32, wgt: *mut f32, descs: *mut GemvMultiDesc,
        gu_cum: *mut i32, dn_cum: *mut i32,
        n_expert: i32, n_used: i32, ff: i32, e: i32,
        rb_ge: i64, rb_de: i64, rb_shg: i64, rb_shd: i64,
        mode_ge: i32, nb_ge: i32, mode_de: i32, nb_de: i32, mode_sh: i32,
    ) -> i32;
    fn tezllm_dev_expf(x: *const f32, out: *mut u32, n: i32) -> i32;
}

// ---------------------------------------------------------------------------
// Device
// ---------------------------------------------------------------------------

/// An initialized GPU device.
pub struct Device {
    pub index: i32,
    pub name: String,
    pub total_bytes: usize,
    pub free_bytes: usize,
}

impl Device {
    /// Initialize the HIP runtime and query device `index` (default 0).
    pub fn init(index: i32) -> std::result::Result<Self, Error> {
        init_sync_flag();
        check(unsafe { hipInit(0) })?;
        let mut count = 0i32;
        check(unsafe { hipGetDeviceCount(&mut count) })?;
        if index < 0 || (index as usize) >= count as usize {
            return Err(Error {
                code: -1,
                message: format!("device index {index} out of range (found {count})"),
            });
        }
        check(unsafe { hipSetDevice(index) })?;

        let mut name_buf = [0i8; 256];
        check(unsafe { hipDeviceGetName(name_buf.as_mut_ptr(), 256, index) })?;
        let name = {
            let bytes: &[u8] = unsafe {
                std::slice::from_raw_parts(name_buf.as_ptr().cast::<u8>(), name_buf.len())
            };
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            String::from_utf8_lossy(&bytes[..end]).into_owned()
        };

        let (mut free, mut total) = (0usize, 0usize);
        check(unsafe { hipMemGetInfo(&mut free, &mut total) })?;

        Ok(Self { index, name, total_bytes: total, free_bytes: free })
    }

    /// Which GPU arch the kernels were compiled for (build-time info).
    pub fn kernel_archs() -> &'static str {
        option_env!("TEZLLM_KERNEL_ARCHS").unwrap_or("unknown")
    }

    pub fn synchronize() -> Result<()> {
        check(unsafe { hipDeviceSynchronize() })
    }

    /// (free, total) bytes of device memory.
    pub fn mem_info() -> Result<(usize, usize)> {
        let (mut free, mut total) = (0usize, 0usize);
        check(unsafe { hipMemGetInfo(&mut free, &mut total) })?;
        Ok((free, total))
    }
}

// ---------------------------------------------------------------------------
// Buffer
// ---------------------------------------------------------------------------

/// A block of uninitialized device memory.
pub struct Buffer {
    ptr: *mut c_void,
    size: usize,
}

// Device memory is not aliasing host memory; single-stream use in tezllm.
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    pub fn alloc(size: usize) -> Result<Self> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check(unsafe { hipMalloc(&mut ptr, size) })?;
        Ok(Self { ptr, size })
    }

    /// Allocate and copy host bytes to the device.
    pub fn upload(host: &[u8]) -> Result<Self> {
        let buf = Self::alloc(host.len())?;
        if !host.is_empty() {
            check(unsafe {
                hipMemcpy(buf.ptr, host.as_ptr().cast(), host.len(), HIP_MEMCPY_HOST_TO_DEVICE)
            })?;
        }
        Ok(buf)
    }

    /// Copy host bytes into this existing buffer (no reallocation). `host` must
    /// be at most `self.size()` bytes. Used for small per-launch scratch writes
    /// (e.g. a GEMV input vector) where allocating a fresh buffer each call
    /// would pay `hipMalloc` every time.
    pub fn copy_from_host(&self, host: &[u8]) -> Result<()> {
        if host.len() > self.size {
            return Err(Error {
                code: -1,
                message: format!(
                    "copy_from_host: {} bytes exceed buffer size {}",
                    host.len(),
                    self.size
                ),
            });
        }
        if !host.is_empty() {
            check(unsafe {
                hipMemcpy(self.ptr, host.as_ptr().cast(), host.len(), HIP_MEMCPY_HOST_TO_DEVICE)
            })?;
        }
        Ok(())
    }

    /// Copy device bytes back to the host.
    pub fn download(&self) -> Result<Vec<u8>> {
        let mut out = vec![0u8; self.size];
        check(unsafe {
            hipMemcpy(out.as_mut_ptr().cast(), self.ptr, self.size, HIP_MEMCPY_DEVICE_TO_HOST)
        })?;
        Ok(out)
    }

    /// Copy the first `len` device bytes back to the host (a prefix of the
    /// buffer). Used when a kernel wrote fewer outputs than the buffer holds
    /// (e.g. one expert's GEMV rows out of a large per-expert matrix), so we
    /// do not pay a full-buffer copy every launch.
    pub fn download_partial(&self, len: usize) -> Result<Vec<u8>> {
        let len = len.min(self.size);
        let mut out = vec![0u8; len];
        if len > 0 {
            check(unsafe {
                hipMemcpy(out.as_mut_ptr().cast(), self.ptr, len, HIP_MEMCPY_DEVICE_TO_HOST)
            })?;
        }
        Ok(out)
    }

    /// Copy `len` device bytes starting at `offset` back to the host.
    pub fn download_range(&self, offset: usize, len: usize) -> Result<Vec<u8>> {
        if offset.checked_add(len).map_or(true, |end| end > self.size) {
            return Err(Error {
                code: -1,
                message: format!("download_range: offset {offset} + len {len} exceeds buffer size {}", self.size),
            });
        }
        let mut out = vec![0u8; len];
        if len > 0 {
            check(unsafe {
                hipMemcpy(out.as_mut_ptr().cast(), unsafe { self.ptr.add(offset) }, len, HIP_MEMCPY_DEVICE_TO_HOST)
            })?;
        }
        Ok(out)
    }

    /// Copy host bytes into this buffer at `offset` (no reallocation).
    pub fn copy_from_host_range(&self, offset: usize, host: &[u8]) -> Result<()> {
        if offset.checked_add(host.len()).map_or(true, |end| end > self.size) {
            return Err(Error {
                code: -1,
                message: format!("copy_from_host_range: offset {offset} + {} bytes exceeds buffer size {}", host.len(), self.size),
            });
        }
        if !host.is_empty() {
            check(unsafe {
                hipMemcpy(unsafe { self.ptr.add(offset) }, host.as_ptr().cast(), host.len(), HIP_MEMCPY_HOST_TO_DEVICE)
            })?;
        }
        Ok(())
    }

    /// Copy `len` bytes from a [`Pinned`] staging buffer to the device.
    /// Pinned (page-locked) sources use a direct DMA path; pageable sources
    /// pay a driver-side staging copy per call (~10-20µs even for small
    /// buffers), which dominated short GEMV round trips.
    pub fn copy_from_pinned(&self, pin: &Pinned, len: usize) -> Result<()> {
        if len > self.size || len > pin.size {
            return Err(Error {
                code: -1,
                message: format!("copy_from_pinned: {len} bytes exceed buffer/pin size"),
            });
        }
        if len > 0 {
            check(unsafe {
                hipMemcpy(self.ptr, pin.ptr, len, HIP_MEMCPY_HOST_TO_DEVICE)
            })?;
        }
        Ok(())
    }

    /// Copy the first `len` device bytes into a [`Pinned`] staging buffer.
    /// The caller then `memcpy`s the pinned bytes into a host `Vec`.
    pub fn download_to_pinned(&self, pin: &mut Pinned, len: usize) -> Result<()> {
        if len > self.size || len > pin.size {
            return Err(Error {
                code: -1,
                message: format!("download_to_pinned: {len} bytes exceed buffer/pin size"),
            });
        }
        if len > 0 {
            check(unsafe {
                hipMemcpy(pin.ptr, self.ptr, len, HIP_MEMCPY_DEVICE_TO_HOST)
            })?;
        }
        Ok(())
    }

    /// Fill the whole buffer with zero bytes.
    pub fn memset_zero(&self) -> Result<()> {
        check(unsafe { hipMemset(self.ptr, 0, self.size) })
    }

    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn size(&self) -> usize {
        self.size
    }
}

/// Page-locked (pinned) host memory for staging `hipMemcpy` transfers.
/// Allocated once and reused across launches; the hot GEMV paths copy the
/// activation into a `Pinned` buffer (plain `memcpy`) and then issue the
/// DMA copy from it, avoiding the driver's per-call pageable staging.
pub struct Pinned {
    ptr: *mut c_void,
    size: usize,
}

unsafe impl Send for Pinned {}
unsafe impl Sync for Pinned {}

impl Pinned {
    pub fn alloc(size: usize) -> Result<Self> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check(unsafe { hipHostMalloc(&mut ptr, size, HIP_HOST_MALLOC_DEFAULT) })?;
        Ok(Self { ptr, size })
    }

    /// Copy host bytes into this pinned buffer (`memcpy`, not a DMA copy).
    pub fn store(&mut self, host: &[u8]) -> Result<()> {
        if host.len() > self.size {
            return Err(Error {
                code: -1,
                message: format!("Pinned::store: {} bytes exceed {}", host.len(), self.size),
            });
        }
        if !host.is_empty() {
            unsafe {
                std::ptr::copy_nonoverlapping(host.as_ptr().cast(), self.ptr, host.len());
            }
        }
        Ok(())
    }

    /// Read the first `len` bytes of this pinned buffer into a fresh `Vec`.
    pub fn take(&self, len: usize) -> Vec<u8> {
        let len = len.min(self.size);
        let mut out = vec![0u8; len];
        if len > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(self.ptr.cast::<u8>(), out.as_mut_ptr(), len);
            }
        }
        out
    }

    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn size(&self) -> usize {
        self.size
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                hipHostFree(self.ptr);
            }
        }
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                hipFree(self.ptr);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// kernel wrappers (unsafe: pointers must be valid device memory)
// ---------------------------------------------------------------------------

/// y[o] = Σ_i W[o,i]·x[i]; W is `rows×cols` in `dtype` layout, row-major.
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemv(
    w: *const c_void, dtype: i32, rows: usize, cols: usize, x: *const f32, y: *mut f32,
) -> Result<()> {
    finish(tezllm_gemv(w, dtype, rows as i32, cols as i32, x, y, current_stream()))
}

/// Pitch-aware GEMV (T-033): `row_pitch` is the on-device row stride in bytes
/// (>= [`refcpu::row_bytes`](crate::refcpu::row_bytes)(dtype, cols)); row `r`
/// is addressed at `w + r*row_pitch`. Bit-identical outputs to [`gemv`] for
/// the same weight values — used when weights were repacked with a padded row
/// pitch to dodge memory-partition camping (the F32 Qwen4 MoE router: native
/// 8192 B rows land exactly on partition boundaries).
pub unsafe fn gemv_pitch(
    w: *const c_void, dtype: i32, rows: usize, cols: usize, x: *const f32, y: *mut f32,
    row_pitch: usize,
) -> Result<()> {
    finish(tezllm_gemv_pitch(
        w, dtype, rows as i32, cols as i32, x, y, row_pitch as i64, current_stream(),
    ))
}

/// T-037 butterfly path for the MMVQ kernels (default **on**).
/// `TEZLLM_T037_DPP=0` (or `false`) is the kill switch restoring the
/// `__shfl_xor_sync` tree. The DPP/permlane reduction is bit-identical to
/// the shfl tree (same partner lanes, same add order; verified on
/// gfx1151), so this only changes which instructions compute the same
/// values. See `mmvq_bfly2` in the kernel sources.
///
/// Default-on evidence (2026-12-30, alternating A/B, best config
/// `--gemv-mmvq --fuse-qk --head-screen`, 64 tok x3): 3/3 pairs positive,
/// mean of means 59.0 vs 57.3 tok/s (+2.9%); greedy byte-identical on
/// both reference sets in all shipping modes. See docs/BENCHMARKS.md.
fn t037_dpp() -> i32 {
    static ONCE: std::sync::OnceLock<i32> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| {
        match std::env::var("TEZLLM_T037_DPP") {
            Ok(v) if v == "0" || v.eq_ignore_ascii_case("false") => 0,
            _ => 1,
        }
    })
}

/// MMVQ-style Q4_K GEMV (T-019): int8 activation quantization + 8-warp
/// K-split sudot4 dots. Returns an error for unsupported shapes; callers
/// fall back to [`gemv`].
pub unsafe fn gemv_mmvq(
    w: *const c_void, dtype: i32, rows: usize, cols: usize, x: *const f32, y: *mut f32,
) -> Result<()> {
    finish(tezllm_gemv_mmvq(
        w, dtype, rows as i32, cols as i32, x, y, current_stream(), t037_dpp(),
    ))
}

/// Quantize `x` to int8 (per-32 max-abs scale) into caller-provided
/// buffers, for reuse by [`gemv_mmvq_preq`] across several GEMVs over the
/// same input.
pub unsafe fn quantize_x8(
    x: *const f32, qx: *mut i8, xs: *mut f32, cols: usize,
) -> Result<()> {
    finish(tezllm_quantize_x8(x, qx, xs, cols as i32, current_stream()))
}

/// MMVQ GEMV over an already-quantized `x` (see [`quantize_x8`]).
pub unsafe fn gemv_mmvq_preq(
    w: *const c_void, dtype: i32, rows: usize, cols: usize,
    qx: *const i8, xs: *const f32, y: *mut f32,
) -> Result<()> {
    finish(tezllm_gemv_mmvq_preq(
        w, dtype, rows as i32, cols as i32, qx, xs, y, current_stream(), t037_dpp(),
    ))
}

/// Persistent Q4_K MMVQ (T-028 fallback), over an already-quantized x.
pub unsafe fn gemv_q4k_mmvq_persistent(
    w: *const c_void, rows: usize, cols: usize, qx: *const i8, xs: *const f32, y: *mut f32,
) -> Result<()> {
    finish(tezllm_gemv_q4k_mmvq_persistent(w, rows as i32, cols as i32, qx, xs, y, current_stream()))
}

/// Q4_K MMVQ with 2 warps per row (T-027), over an already-quantized x.
pub unsafe fn gemv_q4k_mmvq_2warp(
    w: *const c_void, rows: usize, cols: usize, qx: *const i8, xs: *const f32, y: *mut f32,
) -> Result<()> {
    finish(tezllm_gemv_q4k_mmvq_2warp(w, rows as i32, cols as i32, qx, xs, y, current_stream()))
}

/// One MMVQ launch for several GEMV jobs over one shared quantized input.
/// `descs`/`row_cum` must be device buffers; `row_cum` has `n_groups + 1`
/// entries (prefix sums of `descs[i].rows`).
///
/// `fixed_mode` (T-037): -1 = mixed group (the kernel carries both row
/// bodies); 0 = every descriptor is Q4_K; 1 = every descriptor is Q6_K.
/// Single-dtype groups can use a mode-specialized kernel that drops the
/// unused body. The caller guarantees the modes; `descs` is a device
/// buffer and cannot be checked here.
pub unsafe fn gemv_mmvq_group(
    descs: *const MmvqGroupDesc, row_cum: *const i32, n_groups: usize, total_rows: usize,
    qx: *const i8, xs: *const f32, cols: usize, fixed_mode: i32,
) -> Result<()> {
    finish(tezllm_gemv_mmvq_group(
        descs, row_cum, n_groups as i32, total_rows as i32, qx, xs, cols as i32,
        current_stream(), t037_dpp(), fixed_mode,
    ))
}

/// Allocate the lazily-grown GEMV scratch buffers up front, so HIP graph
/// capture never hits a hipMalloc (illegal during capture).
pub unsafe fn prealloc(max_cols: usize, max_rows: usize) -> Result<()> {
    finish(tezllm_prealloc(max_cols as i32, max_rows as i32))
}

/// HIP graph helpers for the decode-step capture (T-016). Stream/graph
/// handles are opaque `u64`s; 0 is the legacy default stream.
pub unsafe fn stream_create() -> Result<u64> {
    let mut stream: *mut c_void = std::ptr::null_mut();
    check(hipStreamCreate(&mut stream))?;
    Ok(stream as usize as u64)
}

pub unsafe fn stream_destroy(stream: u64) -> Result<()> {
    check(hipStreamDestroy(stream as usize as *mut c_void))
}

/// Lazy singleton stream for weight read-ahead (T-030). Never destroyed;
/// read-ahead kernels only read weights, so they need no synchronization
/// with the main stream.
static READAHEAD_STREAM: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

pub unsafe fn readahead_stream() -> Result<u64> {
    let cur = READAHEAD_STREAM.load(Ordering::Relaxed);
    if cur != 0 {
        return Ok(cur);
    }
    // Non-blocking: the legacy default stream must not synchronize with
    // this stream (a blocking stream would serialize every main-stream
    // kernel behind the prefetch, turning it into pure overhead).
    let mut stream: *mut c_void = std::ptr::null_mut();
    check(hipStreamCreateWithFlags(&mut stream, 1 /* hipStreamNonBlocking */))?;
    let stream = stream as usize as u64;
    match READAHEAD_STREAM.compare_exchange(0, stream, Ordering::SeqCst, Ordering::Relaxed) {
        Ok(_) => Ok(stream),
        Err(prev) => {
            let _ = stream_destroy(stream);
            Ok(prev)
        }
    }
}

/// Warm `bytes` of `w` into L2 on the read-ahead stream (T-030).
/// `dummy` must be a live device float; the kernel only writes it in an
/// unreachable branch (to keep the loads alive).
pub unsafe fn readahead(w: *const c_void, bytes: usize, dummy: *mut f32) -> Result<()> {
    // During HIP-graph capture the wrappers run on the capture stream;
    // a side stream cannot be captured alongside it, so read-ahead is
    // simply skipped (graph mode then runs without it).
    if CURRENT_STREAM.load(Ordering::Relaxed) != 0 {
        return Ok(());
    }
    let stream = readahead_stream()? as usize as *mut c_void;
    finish(tezllm_readahead(w, bytes as i64, dummy, stream))
}

// --- T-029: screened greedy output head -------------------------------------

/// One-time: global peak |w| bits of a Q6_K matrix, for the sketch base.
pub unsafe fn hs_range_q6k(w: *const c_void, rows: usize, cols: usize, row_bytes: usize, peak: *mut u32) -> Result<()> {
    finish(tezllm_hs_range_q6k(w, rows as i32, cols as i32, row_bytes as i64, peak, current_stream()))
}

/// One-time: encode the 2-bit dithered sketch of a Q6_K matrix.
pub unsafe fn hs_encode_q6k(w: *const c_void, rows: usize, cols: usize, row_bytes: usize, base: u32, sketch: *mut c_void) -> Result<()> {
    finish(tezllm_hs_encode_q6k(w, rows as i32, cols as i32, row_bytes as i64, base, sketch, current_stream()))
}

/// Per-token prep of the quantized-x dot coefficients.
pub unsafe fn hs_prep(xq: *const i8, xs: *const f32, prep: *mut f32, cols: usize) -> Result<()> {
    finish(tezllm_hs_prep(xq, xs, prep, cols as i32, current_stream()))
}

/// Per-token sketch scan: upper bounds U[rows] and per-block nominations.
pub unsafe fn hs_scan(sketch: *const c_void, base: u32, xq: *const i8, prep: *const f32, u: *mut f32, best: *mut u64, rows: usize, cols: usize) -> Result<()> {
    finish(tezllm_hs_scan(sketch, base, xq, prep, u, best, rows as i32, cols as i32, current_stream()))
}

/// Per-token threshold from the best nominated row's exact MMVQ logit.
pub unsafe fn hs_threshold(best: *const u64, n_best: usize, w: *const c_void, qx: *const i8, xs: *const f32, cols: usize, row_bytes: usize, scalars: *mut f32) -> Result<()> {
    finish(tezllm_hs_threshold(best, n_best as i32, w, qx, xs, cols as i32, row_bytes as i64, scalars, current_stream()))
}

/// Per-token candidate collection (U_r >= threshold).
pub unsafe fn hs_candidates(u: *const f32, scalars: *const f32, rows: usize, list: *mut i32, cap: usize) -> Result<()> {
    finish(tezllm_hs_candidates(u, scalars, rows as i32, list, cap as i32, current_stream()))
}

/// Per-token exact MMVQ dots for the candidate rows (plus the nominee).
pub unsafe fn hs_exact(w: *const c_void, list: *const i32, scalars: *const f32, qx: *const i8, xs: *const f32, cols: usize, row_bytes: usize, n_entries: usize, out_rows: *mut i32, out_vals: *mut f32) -> Result<()> {
    finish(tezllm_hs_exact(w, list, scalars, qx, xs, cols as i32, row_bytes as i64, n_entries as i32, out_rows, out_vals, current_stream()))
}

/// Clear the candidate count/overflow words between tokens.
pub unsafe fn hs_clear(scalars: *mut f32) -> Result<()> {
    finish(tezllm_hs_clear(scalars, current_stream()))
}

pub unsafe fn graph_begin_capture(stream: u64) -> Result<()> {
    check(hipStreamBeginCapture(stream as usize as *mut c_void, 0))
}

pub unsafe fn graph_end_capture(stream: u64) -> Result<u64> {
    let mut graph: *mut c_void = std::ptr::null_mut();
    check(hipStreamEndCapture(stream as usize as *mut c_void, &mut graph))?;
    Ok(graph as usize as u64)
}

pub unsafe fn graph_instantiate(graph: u64) -> Result<u64> {
    let mut exec: *mut c_void = std::ptr::null_mut();
    check(hipGraphInstantiate(
        &mut exec, graph as usize as *mut c_void,
        std::ptr::null_mut(), std::ptr::null_mut(), 0,
    ))?;
    Ok(exec as usize as u64)
}

pub unsafe fn graph_launch(exec: u64, stream: u64) -> Result<()> {
    check(hipGraphLaunch(exec as usize as *mut c_void, stream as usize as *mut c_void))
}

pub unsafe fn graph_destroy(graph: u64) -> Result<()> {
    check(hipGraphDestroy(graph as usize as *mut c_void))
}

pub unsafe fn graph_exec_destroy(exec: u64) -> Result<()> {
    check(hipGraphExecDestroy(exec as usize as *mut c_void))
}

/// Blocking host->device copy (used to upload the graph's token/pos
/// scalars before launching the captured step).
pub unsafe fn memcpy_h2d(dst: *mut c_void, src: *const c_void, count: usize) -> Result<()> {
    check(hipMemcpy(dst, src, count, HIP_MEMCPY_HOST_TO_DEVICE))
}

/// Q8_0 GEMV with `silu(inv*x[i])` applied to the input on the fly.
/// Fuses the hc low-rank activation into the up-projection.
pub unsafe fn gemv_q8_0_silu(
    w: *const c_void, rows: usize, cols: usize, x: *const f32, y: *mut f32, inv: f32,
) -> Result<()> {
    finish(tezllm_gemv_q8_0_silu(w, rows as i32, cols as i32, x, y, inv))
}

/// Batched GEMV: run `descs.len()` independent row-groups in ONE launch.
/// `row_cum` is the prefix sum of per-group `rows` (len = groups+1, last entry
/// = total rows); `descs`/`row_cum` must be **device** memory. Each group's
/// `x`/`y`/`w` are device pointers (see [`GemvMultiDesc`]).
pub unsafe fn gemv_multi(
    descs: *const GemvMultiDesc, row_cum: *const i32, n_groups: usize, total_rows: usize,
) -> Result<()> {
    finish(tezllm_gemv_multi(descs, row_cum, n_groups as i32, total_rows as i32))
}

/// Batched GEMM: Y[t] = W · X[t] for t in [0, n_tokens). `x` is
/// `[n_tokens][cols]` row-major, `y` is `[n_tokens][rows]` row-major.
/// `n_tokens` must be 1, 2, 4 or 8 (callers pad to a power of two).
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm(
    w: *const c_void, dtype: i32, rows: usize, cols: usize, x: *const f32, y: *mut f32,
    n_tokens: usize,
) -> Result<()> {
    finish(tezllm_gemm(w, dtype, rows as i32, cols as i32, x, y, n_tokens as i32))
}

/// FP16 WMMA GEMM (T-039): requires `n_tokens % 16 == 0` and
/// `cols % 16 == 0`; returns an error otherwise so callers fall back.
pub unsafe fn gemm_wmma_tile(
    w: *const c_void, dtype: i32, rows: usize, cols: usize,
    x: *const f32, y: *mut f32, n_tokens: usize, tm_units: i32, tn_units: i32,
) -> Result<()> {
    finish(tezllm_gemm_wmma_tile(w, dtype, rows as i32, cols as i32, x, y, n_tokens as i32, tm_units, tn_units))
}

pub unsafe fn gemm_wmma(
    w: *const c_void, dtype: i32, rows: usize, cols: usize, x: *const f32, y: *mut f32,
    n_tokens: usize,
) -> Result<()> {
    finish(tezllm_gemm_wmma(w, dtype, rows as i32, cols as i32, x, y, n_tokens as i32))
}

/// Quantize `n_rows` fp32 activation rows `[n_rows][cols]` to int8 (per-32
/// max-abs scale). `qx` takes `n_rows * cols` int8 values, `xs` takes
/// `n_rows * (cols / 32)` scales. Requires `cols % 32 == 0`.
pub unsafe fn quantize_x8_rows(
    x: *const f32, qx: *mut i8, xs: *mut f32, n_rows: usize, cols: usize,
) -> Result<()> {
    finish(tezllm_quantize_x8_rows(x, qx, xs, n_rows as i32, cols as i32, current_stream()))
}

/// Fast batched GEMM (T-021): same layout as [`gemm`], but quantizes `x`
/// to int8 first (into caller-provided `qx`/`xs` scratch) and runs the
/// shared-staged `sudot4` kernel. Q4_K/Q6_K/Q8_0 only; returns an error
/// for other dtypes/shapes so callers fall back to [`gemm`].
#[allow(clippy::too_many_arguments)]
pub unsafe fn gemm_fast(
    w: *const c_void, dtype: i32, rows: usize, cols: usize, x: *const f32, y: *mut f32,
    n_tokens: usize, qx: *mut i8, xs: *mut f32,
) -> Result<()> {
    quantize_x8_rows(x, qx, xs, n_tokens, cols)?;
    finish(tezllm_gemm_fast(w, dtype, rows as i32, cols as i32, qx, xs, y, n_tokens as i32))
}

/// Fast batched GEMV (T-021): same `row_cum` scheme as [`gemv_multi`], but
/// each descriptor's input is pre-quantized to int8 (see
/// [`GemvMultiDescQ`]). Q4_K/Q6_K/Q8_0 only; callers fall back to
/// [`gemv_multi`] for other dtypes/shapes.
pub unsafe fn gemv_multi_fast(
    descs: *const GemvMultiDescQ, row_cum: *const i32, n_groups: usize, total_rows: usize,
) -> Result<()> {
    finish(tezllm_gemv_multi_fast(descs, row_cum, n_groups as i32, total_rows as i32))
}

/// dst[0..n) = src[0..n).
pub unsafe fn copy(src: *const f32, dst: *mut f32, n: usize) -> Result<()> {
    finish(tezllm_copy(src, dst, n as i32))
}

/// out[0..cols) = dequant(table[token, :]).
pub unsafe fn embed(
    table: *const c_void, dtype: i32, token_ptr: *const u32, cols: usize, out: *mut f32,
) -> Result<()> {
    finish(tezllm_embed(table, dtype, token_ptr, cols as i32, out, current_stream()))
}

/// Per-row RMSNorm: y[r,:] = x[r,:]·rsqrt(mean(x[r,:]²)+eps)·w.
/// `x_stride`/`y_stride` in floats between rows. In-place (x==y) is safe.
#[allow(clippy::too_many_arguments)]
pub unsafe fn rmsnorm(
    x: *const f32, w: *const f32, y: *mut f32,
    n_rows: usize, n_cols: usize, x_stride: usize, y_stride: usize, eps: f32,
) -> Result<()> {
    // SAFETY: kernel only writes through `x` when an addend is given;
    // the plain path passes a null addend, so `x` is read-only here.
    finish(tezllm_rmsnorm(
        x.cast_mut(), std::ptr::null(), w, y, n_rows as i32, n_cols as i32,
        x_stride as i64, y_stride as i64, eps, current_stream(),
    ))
}

/// RMSNorm fused with the residual add: y = (x + addend)·norm·w.
/// Saves one `add` launch per residual connection on the decode path.
#[allow(clippy::too_many_arguments)]
pub unsafe fn rmsnorm_add(
    x: *const f32, addend: *const f32, w: *const f32, y: *mut f32,
    n_rows: usize, n_cols: usize, x_stride: usize, y_stride: usize, eps: f32,
) -> Result<()> {
    // SAFETY: the fused path writes `x + addend` back into `x` in place;
    // callers pass a mutable residual-stream buffer.
    finish(tezllm_rmsnorm(
        x.cast_mut(), addend, w, y, n_rows as i32, n_cols as i32, x_stride as i64,
        y_stride as i64, eps, current_stream(),
    ))
}

/// out[d] = Σ_slot w[slot] * dn[slot*e + d] (MoE down weighted sum).
pub unsafe fn moe_reduce(
    dn: *const f32, w: *const f32, out: *mut f32, n_slots: usize, e: usize,
) -> Result<()> {
    finish(tezllm_moe_reduce(dn, w, out, n_slots as i32, e as i32))
}

/// c = a + b (may alias).
pub unsafe fn add(a: *const f32, b: *const f32, c: *mut f32, n: usize) -> Result<()> {
    finish(tezllm_add(a, b, c, n as i32, current_stream()))
}

/// out = silu(gate)·up.
pub unsafe fn swiglu(gate: *const f32, up: *const f32, out: *mut f32, n: usize) -> Result<()> {
    finish(tezllm_swiglu(gate, up, out, n as i32, current_stream()))
}

/// SwiGLU for `pairs` gate/up pairs laid out consecutively in `gu` into
/// `act`, in one launch.
pub unsafe fn swiglu_multi(gu: *const f32, act: *mut f32, pairs: usize, n: usize) -> Result<()> {
    finish(tezllm_swiglu_multi(gu, act, pairs as i32, n as i32))
}

/// One gated-delta SSM step (one token, one layer) on device. `qkv_mixed`,
/// `z` and `ba` are device buffers; the conv/recurrent state is device
/// resident and updated in place; `normed` receives the gated-norm output.
#[allow(clippy::too_many_arguments)]
pub unsafe fn ssm_step(
    qkv_mixed: *const f32, z: *const f32, ba: *const f32,
    conv_state: *mut f32, state: *mut f32,
    conv_w: *const f32, norm_w: *const f32, dt: *const f32,
    conv_out: *mut f32, normed: *mut f32,
    channels: usize, d_inner: usize, d_state: usize,
    n_k_heads: usize, n_v_heads: usize, k: usize,
    eps: f32, scale: f32,
) -> Result<()> {
    finish(tezllm_ssm_step(
        qkv_mixed, z, ba, conv_state, state, conv_w, norm_w, dt, conv_out, normed,
        channels as i32, d_inner as i32, d_state as i32,
        n_k_heads as i32, n_v_heads as i32, k as i32, eps, scale,
    ))
}

/// Hyper-connection grouped RMSNorm: `y[r] = x[r] * rsqrt(mean+eps) * w[r]`
/// with per-stream weights `w` of length `hc * e`.
pub unsafe fn hc_rmsnorm(
    x: *const f32, w: *const f32, y: *mut f32,
    e: usize, hc: usize, eps: f32,
) -> Result<()> {
    finish(tezllm_hc_rmsnorm(x, w, y, e as i32, hc as i32, eps))
}

/// Hyper-connection low-rank split: `lo = silu(lo_inject[..n_lo] * inv_hc)`,
/// `inject = lo_inject[n_lo..n_lo+hc] * inv_hc`.
pub unsafe fn hc_lo(
    lo_inject: *const f32, lo: *mut f32, inject: *mut f32,
    n_lo: usize, hc: usize, inv_hc: f32,
) -> Result<()> {
    finish(tezllm_hc_lo(lo_inject, lo, inject, n_lo as i32, hc as i32, inv_hc))
}

/// Hyper-connection inject only: `inject[i] = lo_inject[n_lo + i] * inv_hc`.
pub unsafe fn hc_inject(
    lo_inject: *const f32, inject: *mut f32,
    n_lo: usize, hc: usize, inv_hc: f32,
) -> Result<()> {
    finish(tezllm_hc_inject(lo_inject, inject, n_lo as i32, hc as i32, inv_hc))
}

/// Hyper-connection gated stream mean: `mixed[d] = mean_c(xn * sigmoid(gate))`.
pub unsafe fn hc_gated_mean(
    xn: *const f32, gate: *const f32, mixed: *mut f32,
    e: usize, hc: usize, inv_hc: f32,
) -> Result<()> {
    finish(tezllm_hc_gated_mean(xn, gate, mixed, e as i32, hc as i32, inv_hc))
}

/// T-035: the whole hyper-connection mixer in ONE launch — grouped RMSNorm,
/// down split-K GEMV (+ deterministic reduce + inject split), up silu GEMV
/// and gated mean. Bit-exact against the six-launch chain it replaces (see
/// `hc_mix_fused_kernel`); Q8_0 only, shapes guarded by the caller. `ctl` is
/// a zeroed 32-byte control buffer (reset by the kernel itself for the next
/// launch); `grid` the block count.
#[allow(clippy::too_many_arguments)]
pub unsafe fn hc_mix_fused(
    x: *const f32, norm_w: *const f32, xn: *mut f32,
    down_w: *const c_void, down_rows: usize, down_cols: usize, down_splits: usize,
    lo_inject: *mut f32, inject: *mut f32,
    n_lo: usize, want_inject: bool,
    up_w: *const c_void, up_rows: usize, up_cols: usize, inv: f32,
    gate: *mut f32, mixed: *mut f32,
    e: usize, hc: usize, eps: f32, inv_hc: f32,
    ctl: *mut c_void, grid: usize,
) -> Result<()> {
    finish(tezllm_hc_mix_fused(
        x, norm_w, xn, down_w, down_rows as i32, down_cols as i32,
        down_splits as i32, lo_inject, inject, n_lo as i32, want_inject as i32,
        up_w, up_rows as i32, up_cols as i32, inv, gate, mixed,
        e as i32, hc as i32, eps, inv_hc, ctl, grid as i32,
    ))
}

/// T-032: hyper-connection residual combine — `res[c*e + d] += block_out[d] *
/// (2 * sigmoid(inject[c]))`, glibc-bit-exact against the host loop (see
/// `hc_combine_kernel`).
pub unsafe fn hc_combine(
    res: *mut f32, block_out: *const f32, inject: *const f32,
    e: usize, hc: usize,
) -> Result<()> {
    finish(tezllm_hc_combine(res, block_out, inject, e as i32, hc as i32))
}

/// T-032: device-side MoE router for one layer — softmax + top-k + gate
/// scaling + shared gate + the `gemv_multi` descriptors for the gate/up and
/// down batches, all in one launch. Bit-exact against the host router math
/// (see `moe_router_kernel`). `descs` holds `(2*n_used + 2) + (n_used + 1)`
/// entries; `gu_cum` / `dn_cum` are the row prefix sums for the two batches.
#[allow(clippy::too_many_arguments)]
pub unsafe fn moe_router(
    logits: *const f32, x: *const f32, shexp_gate: *const f32,
    gate_w: *const c_void, up_w: *const c_void, down_w: *const c_void,
    sh_gate_w: *const c_void, sh_up_w: *const c_void, sh_down_w: *const c_void,
    gu_y: *mut f32, dn_y: *mut f32, act: *const f32,
    ids: *mut i32, wgt: *mut f32, descs: *mut GemvMultiDesc,
    gu_cum: *mut i32, dn_cum: *mut i32,
    n_expert: usize, n_used: usize, ff: usize, e: usize,
    rb_ge: usize, rb_de: usize, rb_shg: usize, rb_shd: usize,
    mode_ge: i32, nb_ge: i32, mode_de: i32, nb_de: i32, mode_sh: i32,
) -> Result<()> {
    finish(tezllm_moe_router(
        logits, x, shexp_gate, gate_w, up_w, down_w, sh_gate_w, sh_up_w, sh_down_w,
        gu_y, dn_y, act, ids, wgt, descs, gu_cum, dn_cum,
        n_expert as i32, n_used as i32, ff as i32, e as i32,
        rb_ge as i64, rb_de as i64, rb_shg as i64, rb_shd as i64,
        mode_ge, nb_ge, mode_de, nb_de, mode_sh,
    ))
}

/// T-032 test hook: `dev_expf_glibc` over `n` floats (bit-exactness sweep).
pub unsafe fn dev_expf(x: *const f32, out: *mut u32, n: usize) -> Result<()> {
    finish(tezllm_dev_expf(x, out, n as i32))
}

/// NeoX-style RoPE in place over `n_heads` rows of `head_dim` at position `pos`.
/// `theta` is the rope base (e.g. 5e6 for Qwen3); inv_freq_i = theta^(-2i/head_dim).
pub unsafe fn rope(
    x: *mut f32, n_heads: usize, head_dim: usize, pos_ptr: *const i32, theta: f32,
) -> Result<()> {
    finish(tezllm_rope(x, n_heads as i32, head_dim as i32, pos_ptr, theta, current_stream()))
}

/// cache[pos, 0..n) = src (row_stride floats between positions).
pub unsafe fn cache_write(
    cache: *mut f32, src: *const f32, pos_ptr: *const i32, n: usize, row_stride: usize,
) -> Result<()> {
    finish(tezllm_cache_write(cache, src, pos_ptr, n as i32, row_stride as i64, current_stream()))
}

/// Fused QK front-end (T-025): q/k RMSNorm + RoPE + KV cache write in one
/// launch. `q`/`k` are normalized and rotated in place; k/v land in the
/// per-layer cache at `pos_ptr`. `kv_stride` is in elements (fp32 cache).
#[allow(clippy::too_many_arguments)]
pub unsafe fn qk_norm_rope_cache(
    q: *mut f32, wq: *const f32, k: *mut f32, wk: *const f32, v: *const f32,
    k_cache: *mut f32, v_cache: *mut f32, pos_ptr: *const i32,
    n_head: usize, n_kv: usize, head_dim: usize, kv_stride: usize, eps: f32, theta: f32,
) -> Result<()> {
    finish(tezllm_qk_norm_rope_cache(
        q, wq, k, wk, v, k_cache, v_cache, pos_ptr,
        n_head as i32, n_kv as i32, head_dim as i32, kv_stride as i64, eps, theta,
        current_stream(),
    ))
}

/// Like [`qk_norm_rope_cache`], but the caches store fp16.
#[allow(clippy::too_many_arguments)]
pub unsafe fn qk_norm_rope_cache_fp16(
    q: *mut f32, wq: *const f32, k: *mut f32, wk: *const f32, v: *const f32,
    k_cache: *mut u16, v_cache: *mut u16, pos_ptr: *const i32,
    n_head: usize, n_kv: usize, head_dim: usize, kv_stride: usize, eps: f32, theta: f32,
) -> Result<()> {
    finish(tezllm_qk_norm_rope_cache_fp16(
        q, wq, k, wk, v, k_cache, v_cache, pos_ptr,
        n_head as i32, n_kv as i32, head_dim as i32, kv_stride as i64, eps, theta,
        current_stream(),
    ))
}

/// Like [`cache_write`], but the cache stores fp16 (converting on write).
pub unsafe fn cache_write_fp16(
    cache: *mut u16, src: *const f32, pos_ptr: *const i32, n: usize, row_stride: usize,
) -> Result<()> {
    finish(tezllm_cache_write_fp16(cache, src, pos_ptr, n as i32, row_stride as i64, current_stream()))
}

/// Causal single-query attention with online softmax over the KV cache.
/// `partial`/`ml` are scratch for the split-K path (long contexts): they
/// must hold at least `MAX_ATTN_SPLITS * n_heads_q * head_dim` and
/// `MAX_ATTN_SPLITS * n_heads_q * 2` floats respectively.
#[allow(clippy::too_many_arguments)]
pub unsafe fn attn(
    q: *const f32, k_cache: *const f32, v_cache: *const f32, out: *mut f32,
    partial: *mut f32, ml: *mut f32,
    n_heads_q: usize, n_heads_kv: usize, head_dim: usize, pos_ptr: *const i32, scale: f32,
    kv_row_stride: usize, pos_hint: usize,
) -> Result<()> {
    finish(tezllm_attn(
        q, k_cache, v_cache, out, partial, ml,
        n_heads_q as i32, n_heads_kv as i32, head_dim as i32, pos_ptr, scale,
        kv_row_stride as i64, attn_tiles(pos_hint), current_stream(),
    ))
}

/// Split-K attention tile count for position `pos` (T-031): enough tiles
/// to keep ~16 live positions per tile, capped at MAX_ATTN_SPLITS. Any
/// count is correct (the kernel derives `chunk` from the device-side pos
/// so the launched tiles always cover the live span); this only tunes
/// occupancy, so short contexts stop launching 32 nearly-idle tiles per
/// head.
fn attn_tiles(pos: usize) -> i32 {
    (((pos + 1) + 15) / 16).clamp(1, MAX_ATTN_SPLITS as usize) as i32
}

/// Like [`attn`], but K/V are read from an fp16 cache (converted to fp32
/// on load; scores and accumulation stay fp32).
#[allow(clippy::too_many_arguments)]
pub unsafe fn attn_fp16(
    q: *const f32, k_cache: *const u16, v_cache: *const u16, out: *mut f32,
    partial: *mut f32, ml: *mut f32,
    n_heads_q: usize, n_heads_kv: usize, head_dim: usize, pos_ptr: *const i32, scale: f32,
    kv_row_stride: usize, pos_hint: usize,
) -> Result<()> {
    finish(tezllm_attn_fp16(
        q, k_cache, v_cache, out, partial, ml,
        n_heads_q as i32, n_heads_kv as i32, head_dim as i32, pos_ptr, scale,
        kv_row_stride as i64, attn_tiles(pos_hint), current_stream(),
    ))
}

/// Maximum position tiles the split-K attention kernel uses per head.
pub const MAX_ATTN_SPLITS: usize = 32;

// ---------------------------------------------------------------------------
// CPU reference dequantization (golden values for kernel tests)
// ---------------------------------------------------------------------------

pub mod refcpu {
    //! Pure-Rust mirror of the kernel quant layouts. dtype codes are GGUF
    //! tensor types: F32=0, F16=1, Q4_0=2, Q8_0=8, Q4_K=12, Q6_K=14, BF16=30.

    use half::f16;

    pub const F32: i32 = 0;
    pub const F16: i32 = 1;
    pub const Q4_0: i32 = 2;
    pub const Q5_K: i32 = 13;
    pub const Q8_0: i32 = 8;
    pub const Q4_K: i32 = 12;
    pub const Q6_K: i32 = 14;
    pub const IQ4_NL: i32 = 20;
    pub const BF16: i32 = 30;

    /// Bytes per row of `cols` elements in `dtype`.
    pub fn row_bytes(dtype: i32, cols: usize) -> Option<usize> {
        Some(match dtype {
            F32 => cols * 4,
            F16 | BF16 => cols * 2,
            Q4_0 | Q8_0 => {
                assert_eq!(cols % 32, 0, "Q4_0/Q8_0 rows must be multiples of 32");
                cols / 32 * if dtype == Q4_0 { 18 } else { 34 }
            }
            IQ4_NL => {
                assert_eq!(cols % 32, 0, "IQ4_NL rows must be multiples of 32");
                cols / 32 * 18
            }
            Q4_K | Q6_K | Q5_K => {
                assert_eq!(cols % 256, 0, "K-quants rows must be multiples of 256");
                cols / 256 * match dtype {
                    Q4_K => 144,
                    Q5_K => 176,
                    _ => 210,
                }
            }
            other => panic!("unsupported dtype {other}"),
        })
    }

    fn fp16_at(row: &[u8], byte_off: usize) -> f32 {
        let bits = u16::from_le_bytes([row[byte_off], row[byte_off + 1]]);
        f16::from_bits(bits).to_f32()
    }

    /// Dequantize element `i` of a row (row layout per [`row_bytes`]).
    pub fn dequant_at(dtype: i32, row: &[u8], i: usize) -> f32 {
        match dtype {
            F32 => f32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap()),
            F16 => fp16_at(row, i * 2),
            BF16 => {
                let bits = u16::from_le_bytes([row[i * 2], row[i * 2 + 1]]);
                f32::from_bits((bits as u32) << 16)
            }
            Q4_0 => {
                let b = i / 32;
                let r = i % 32;
                let blk = &row[b * 18..];
                let d = fp16_at(blk, 0);
                let byte = blk[2 + r / 2];
                let nib = if r % 2 == 0 { byte & 0xF } else { byte >> 4 };
                (nib as i32 - 8) as f32 * d
            }
            Q8_0 => {
                let b = i / 32;
                let r = i % 32;
                let blk = &row[b * 34..];
                let d = fp16_at(blk, 0);
                blk[2 + r] as i8 as f32 * d
            }
            Q4_K => {
                let b = i / 256;
                let r = i % 256;
                let blk = &row[b * 144..];
                let d = fp16_at(blk, 0);
                let dmin = fp16_at(blk, 2);
                let (sc, qs) = (&blk[4..16], &blk[16..144]);
                let j = r / 32;
                let (s, m) = if j < 4 {
                    (sc[j] & 63, sc[j + 4] & 63)
                } else {
                    (
                        (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4),
                        (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
                    )
                };
                let g = r / 64;
                let l = r % 64;
                let byte = qs[g * 32 + (l & 31)];
                let nib = if l < 32 { byte & 0xF } else { byte >> 4 };
                d * s as f32 * nib as f32 - dmin * m as f32
            }
            Q6_K => {
                let b = i / 256;
                let r = i % 256;
                let blk = &row[b * 210..];
                let d = fp16_at(blk, 208);
                let (ql, qh, sc) = (&blk[0..128], &blk[128..192], &blk[192..208]);
                let n = r / 128;
                let li = r % 128;
                let g = li / 32;
                let l = li % 32;
                let is = l / 16;
                let byte = ql[n * 64 + l + if g % 2 == 1 { 32 } else { 0 }];
                let low = if g < 2 { byte & 0xF } else { byte >> 4 };
                let high = (qh[n * 32 + l] >> (2 * g)) & 3;
                let q = (low | (high << 4)) as i32 - 32;
                d * sc[n * 8 + is + 2 * g] as i8 as f32 * q as f32
            }
            IQ4_NL => {
                // 32-value non-linear 4-bit block: fp16 `d` + 16 packed-nibble
                // bytes. Byte j holds the low nibble for value j and the high
                // nibble for value j+16; each indexes a 16-entry lattice.
                const LATTICE: [i32; 16] = [
                    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
                ];
                let b = i / 32;
                let r = i % 32;
                let blk = &row[b * 18..];
                let d = fp16_at(blk, 0);
                let byte = blk[2 + (r % 16)];
                let nib = if r < 16 { byte & 0xF } else { byte >> 4 };
                d * LATTICE[nib as usize] as f32
            }
            Q5_K => {
                // 256-value super-block: d, dmin, 12 packed scale bytes, then
                // qh[32] (5th bit) and qs[128] (low 4 bits). Same scale/min
                // unpack as Q4_K. Each 64-value group reuses one qs[32] span:
                // the low nibbles feed the even 32-value sub-block, the high
                // nibbles the odd one; the 5th bit comes from qh[l] bit 2g /
                // 2g+1 (g = sub-block pair). Values are unsigned 0..31.
                let b = i / 256;
                let r = i % 256;
                let blk = &row[b * 176..];
                let d = fp16_at(blk, 0);
                let dmin = fp16_at(blk, 2);
                let (sc, qh, ql) = (&blk[4..16], &blk[16..48], &blk[48..176]);
                let sb = r / 32; // sub-block 0..7
                let (s, m) = if sb < 4 {
                    (sc[sb] & 63, sc[sb + 4] & 63)
                } else {
                    (
                        (sc[sb + 4] & 0xF) | ((sc[sb - 4] >> 6) << 4),
                        (sc[sb + 4] >> 4) | ((sc[sb] >> 6) << 4),
                    )
                };
                let l = r % 32;
                let g = sb / 2;
                let ql_byte = ql[g * 32 + l];
                let bit = (qh[l] >> (2 * g + (sb & 1))) & 1;
                let q = (if sb & 1 == 0 { ql_byte & 0xF } else { ql_byte >> 4 })
                    + if bit == 1 { 16 } else { 0 };
                d * s as f32 * q as f32 - dmin * m as f32
            }
            other => panic!("unsupported dtype {other}"),
        }
    }

    /// Dequantize a full row.
    pub fn dequant_row(dtype: i32, row: &[u8], cols: usize) -> Vec<f32> {
        (0..cols).map(|i| dequant_at(dtype, row, i)).collect()
    }

    /// CPU GEMV reference: y = W·x.
    pub fn gemv(w: &[u8], dtype: i32, rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
        let rb = row_bytes(dtype, cols).unwrap();
        (0..rows)
            .map(|o| {
                let row = &w[o * rb..o * rb + rb];
                (0..cols).map(|i| dequant_at(dtype, row, i) * x[i]).sum()
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------
// tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;

    /// Kernel-vs-CPU equivalence. Requires a GPU and compiled kernels;
    /// run with: cargo test -p tezllm-hip -- --ignored
    fn gpu_or_skip() -> Option<Device> {
        match Device::init(0) {
            Ok(d) => Some(d),
            Err(e) => {
                eprintln!("skipping GPU test: {e}");
                None
            }
        }
    }

    fn xorshift(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    fn hs_dither_bits_host(column: usize) -> u32 {
        let mut h = (column as u32).wrapping_add(1).wrapping_mul(0x9E3779B9);
        h ^= h >> 16;
        h = h.wrapping_mul(0x85EBCA6B);
        h ^= h >> 13;
        h = h.wrapping_mul(0xC2B2AE35);
        h >> 16
    }

    fn random_f32s(n: usize, seed: &mut u64) -> Vec<f32> {
        (0..n)
            .map(|_| (xorshift(seed) >> 40) as f32 / (1u32 << 24) as f32 - 1.0)
            .collect()
    }

    fn pos_buf(pos: usize) -> Buffer {
        let v = pos as i32;
        Buffer::upload(&v.to_ne_bytes()).unwrap()
    }

    fn f32s_to_bytes(v: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(v.len() * 4);
        for &x in v {
            out.extend_from_slice(&x.to_le_bytes());
        }
        out
    }

    fn bytes_to_f32s(b: &[u8]) -> Vec<f32> {
        b.chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }

    /// Valid normal fp16 constants for scale fields: 1.0 and 0.25.
    const FP16_ONE: [u8; 2] = [0x00, 0x3C];
    const FP16_QTR: [u8; 2] = [0x00, 0x34];

    /// Build a `rows×cols` matrix in `dtype` layout:
    /// - F32/F16/BF16: random finite values encoded directly.
    /// - quant types: random payload bytes, but every block's scale fields are
    ///   set to valid fp16 constants so dequantization stays finite.
    fn make_matrix(dtype: i32, rows: usize, cols: usize, seed: &mut u64) -> Vec<u8> {
        let rb = refcpu::row_bytes(dtype, cols).unwrap();
        let mut out = vec![0u8; rows * rb];
        match dtype {
            refcpu::F32 | refcpu::F16 | refcpu::BF16 => {
                let vals = random_f32s(rows * cols, seed);
                let es = if dtype == refcpu::F32 { 4 } else { 2 };
                for (o, v) in vals.iter().enumerate() {
                    let row = o / cols;
                    let col = o % cols;
                    let bits = match dtype {
                        refcpu::F32 => v.to_bits(),
                        refcpu::F16 => f16::from_f32(*v).to_bits() as u32,
                        _ => (v.to_bits() >> 16) as u32, // BF16: truncate
                    };
                    let bytes: [u8; 4] = bits.to_le_bytes();
                    let at = row * rb + col * es;
                    out[at..at + es].copy_from_slice(&bytes[..es]);
                }
            }
            refcpu::Q4_0 | refcpu::Q8_0 => {
                let block_bytes = if dtype == refcpu::Q4_0 { 18 } else { 34 };
                let payload = if dtype == refcpu::Q4_0 { 16 } else { 32 };
                for b in 0..rows * (cols / 32) {
                    let base = b * block_bytes;
                    for j in 0..payload {
                        out[base + 2 + j] = (xorshift(seed) & 0xFF) as u8;
                    }
                    out[base..base + 2].copy_from_slice(&FP16_ONE);
                }
            }
            refcpu::Q4_K => {
                for b in 0..rows * (cols / 256) {
                    let base = b * 144;
                    for j in 4..144 {
                        out[base + j] = (xorshift(seed) & 0xFF) as u8;
                    }
                    out[base..base + 2].copy_from_slice(&FP16_ONE); // d
                    out[base + 2..base + 4].copy_from_slice(&FP16_QTR); // dmin
                }
            }
            refcpu::Q6_K => {
                for b in 0..rows * (cols / 256) {
                    let base = b * 210;
                    for j in 0..208 {
                        out[base + j] = (xorshift(seed) & 0xFF) as u8;
                    }
                    out[base + 208..base + 210].copy_from_slice(&FP16_ONE); // d
                }
            }
            refcpu::IQ4_NL => {
                // 18 B/block: fp16 d + 16 packed-nibble bytes.
                for b in 0..rows * (cols / 32) {
                    let base = b * 18;
                    for j in 2..18 {
                        out[base + j] = (xorshift(seed) & 0xFF) as u8;
                    }
                    out[base..base + 2].copy_from_slice(&FP16_ONE); // d
                }
            }
            refcpu::Q5_K => {
                // 176 B/block: fp16 d, fp16 dmin, 12 B scales, 32 B qh, 128 B qs.
                for b in 0..rows * (cols / 256) {
                    let base = b * 176;
                    for j in 4..176 {
                        out[base + j] = (xorshift(seed) & 0xFF) as u8;
                    }
                    out[base..base + 2].copy_from_slice(&FP16_ONE);   // d
                    out[base + 2..base + 4].copy_from_slice(&FP16_QTR); // dmin
                }
            }
            other => panic!("unsupported dtype {other}"),
        }
        out
    }

    #[test]
    fn iq4_nl_dequant_matches_lattice() {
        // One 32-value IQ4_NL block: fp16 d = 2.0, then 16 packed-nibble
        // bytes. qs[0] = 0x21 -> low nibble 1 (value 0), high nibble 2
        // (value 16). Lattice = [-127,-104,-83,...]; value = d * lattice[nib].
        let mut row = vec![0u8; 18];
        row[0..2].copy_from_slice(&f16::from_f32(2.0).to_le_bytes());
        row[2] = 0x21;
        assert_eq!(refcpu::dequant_at(refcpu::IQ4_NL, &row, 0), 2.0 * -104.0);
        assert_eq!(refcpu::dequant_at(refcpu::IQ4_NL, &row, 16), 2.0 * -83.0);
        // value 1 -> qs[1] = 0 -> nibble 0 -> lattice[0] = -127
        assert_eq!(refcpu::dequant_at(refcpu::IQ4_NL, &row, 1), 2.0 * -127.0);
        assert_eq!(refcpu::row_bytes(refcpu::IQ4_NL, 2048).unwrap(), 2048 / 32 * 18);
    }

    #[test]
    fn q5_k_dequant_matches_spec() {
        // Minimal 256-value block: d = 1, dmin = 0 (no min term), scales
        // sc[0] = 5 (sub-block 0), sc[1] = 4 (sub-block 1); qh[0] = 0x03
        // (5th bit set for both sb0 bit0 and sb1 bit1); qs[0] = 0x72 (low
        // nibble 2, high nibble 7).
        let mut row = vec![0u8; 176];
        row[0..2].copy_from_slice(&f16::from_f32(1.0).to_le_bytes());
        row[2..4].copy_from_slice(&f16::from_f32(0.0).to_le_bytes());
        row[4] = 5;     // sc[0] -> s for sub-block 0
        row[5] = 4;     // sc[1] -> s for sub-block 1
        row[16] = 0x03; // qh[0]
        row[48] = 0x72; // qs[0]
        // sb0 (even -> low nibble), g=0, 5th bit = (qh[0]>>0)&1 = 1:
        //   q = 2 + 16 = 18, val = 1*5*18 = 90
        assert_eq!(refcpu::dequant_at(refcpu::Q5_K, &row, 0), 90.0);
        // sb1 (odd -> high nibble), g=0, 5th bit = (qh[0]>>1)&1 = 1:
        //   q = 7 + 16 = 23, val = 1*4*23 = 92
        assert_eq!(refcpu::dequant_at(refcpu::Q5_K, &row, 32), 92.0);
        // same with the 5th bit clear: q = 2, val = 1*5*2 = 10
        row[16] = 0x00;
        assert_eq!(refcpu::dequant_at(refcpu::Q5_K, &row, 0), 10.0);
        assert_eq!(refcpu::row_bytes(refcpu::Q5_K, 512).unwrap(), 512 / 256 * 176);
    }

    #[test]
    #[ignore]
    fn qk_norm_rope_cache_matches_separate() {
        let Some(_dev) = gpu_or_skip() else { return };
        Device::synchronize().unwrap();
        let (n_head, n_kv, head_dim) = (4usize, 2usize, 128usize);
        let pos = 7i32;
        let kv_stride = n_kv * head_dim;
        let mut seed = 0x5EED_0001_0002_0003_u64;
        let q = random_f32s(n_head * head_dim, &mut seed);
        let k = random_f32s(n_kv * head_dim, &mut seed);
        let v = random_f32s(n_kv * head_dim, &mut seed);
        let wq = random_f32s(head_dim, &mut seed);
        let wk = random_f32s(head_dim, &mut seed);
        let theta = 5_000_000.0f32;
        let eps = 1e-6f32;
        let up = |data: &[f32]| Buffer::upload(&f32s_to_bytes(data)).unwrap();
        let pos_buf = Buffer::upload(&pos.to_le_bytes()).unwrap();
        // Separate path.
        let q_a = up(&q);
        let k_a = up(&k);
        let v_a = up(&v);
        // Cache buffers must cover position `pos` (pos * kv_stride + kv_dim).
        let kc_a = Buffer::alloc((pos as usize + 1) * kv_stride * 4).unwrap();
        let vc_a = Buffer::alloc((pos as usize + 1) * kv_stride * 4).unwrap();
        let wq_a = up(&wq);
        let wk_a = up(&wk);
        unsafe {
            rmsnorm(q_a.ptr().cast(), wq_a.ptr().cast(), q_a.ptr().cast(), n_head, head_dim, head_dim, head_dim, eps).unwrap();
            rmsnorm(k_a.ptr().cast(), wk_a.ptr().cast(), k_a.ptr().cast(), n_kv, head_dim, head_dim, head_dim, eps).unwrap();
            rope(q_a.ptr().cast(), n_head, head_dim, pos_buf.ptr().cast(), theta).unwrap();
            rope(k_a.ptr().cast(), n_kv, head_dim, pos_buf.ptr().cast(), theta).unwrap();
            cache_write(kc_a.ptr().cast(), k_a.ptr().cast(), pos_buf.ptr().cast(), n_kv * head_dim, kv_stride).unwrap();
            cache_write(vc_a.ptr().cast(), v_a.ptr().cast(), pos_buf.ptr().cast(), n_kv * head_dim, kv_stride).unwrap();
            Device::synchronize().unwrap();
        }
        // Fused path.
        let q_b = up(&q);
        let k_b = up(&k);
        let v_b = up(&v);
        let kc_b = Buffer::alloc((pos as usize + 1) * kv_stride * 4).unwrap();
        let vc_b = Buffer::alloc((pos as usize + 1) * kv_stride * 4).unwrap();
        let wq_b = up(&wq);
        let wk_b = up(&wk);
        unsafe {
            qk_norm_rope_cache(
                q_b.ptr().cast(), wq_b.ptr().cast(), k_b.ptr().cast(), wk_b.ptr().cast(),
                v_b.ptr().cast(), kc_b.ptr().cast(), vc_b.ptr().cast(), pos_buf.ptr().cast(),
                n_head, n_kv, head_dim, kv_stride, eps, theta,
            )
            .unwrap();
        }
        Device::synchronize().unwrap();
        let check = |name: &str, a: Buffer, b: Buffer, off: usize, n: usize| {
            let ga = bytes_to_f32s(&a.download().unwrap());
            let gb = bytes_to_f32s(&b.download().unwrap());
            for (i, (x, y)) in ga[off..off + n].iter().zip(gb[off..off + n].iter()).enumerate() {
                assert!((x - y).abs() < 2e-4 * x.abs().max(1.0), "{name}[{i}]: separate {x} vs fused {y}");
            }
        };
        check("q", q_a, q_b, 0, n_head * head_dim);
        check("k_cache", kc_a, kc_b, pos as usize * kv_stride, n_kv * head_dim);
        check("v_cache", vc_a, vc_b, pos as usize * kv_stride, n_kv * head_dim);
    }

    #[test]
    #[ignore]
    fn gemv_mmvq_group_bandwidth() {
        let Some(_dev) = gpu_or_skip() else { return };
        // QKV shape: q 4096 Q4_K, k 1024 Q4_K, v 1024 Q6_K, cols 2560.
        let cols = 2560usize;
        let mut seed = 0x600D_0001_0002_0003_u64;
        let x = random_f32s(cols, &mut seed);
        let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
        let qx = Buffer::alloc(cols).unwrap();
        let xs = Buffer::alloc(cols / 32 * 4).unwrap();
        unsafe { quantize_x8(xbuf.ptr().cast(), qx.ptr().cast(), xs.ptr().cast(), cols) }.unwrap();
        let specs: Vec<(i32, usize)> = vec![(refcpu::Q4_K, 4096), (refcpu::Q4_K, 1024), (refcpu::Q6_K, 1024)];
        let mut wbufs = Vec::new();
        let mut ybufs = Vec::new();
        let mut cum = vec![0i32];
        for (dtype, rows) in &specs {
            let rb = refcpu::row_bytes(*dtype, cols).unwrap() as i64;
            let wb = Buffer::upload(&make_matrix(*dtype, *rows, cols, &mut seed)).unwrap();
            let yb = Buffer::alloc(rows * 4).unwrap();
            wbufs.push(wb);
            ybufs.push(yb);
            cum.push(cum.last().unwrap() + *rows as i32);
        }
        let total = *cum.last().unwrap() as usize;
        let make_descs = |wbufs: &[Buffer], ybufs: &[Buffer]| {
            let mut d = Vec::new();
            for (((dtype, rows), wb), yb) in specs.iter().zip(wbufs.iter()).zip(ybufs.iter()) {
                d.push(MmvqGroupDesc {
                    w: wb.ptr() as *const std::ffi::c_void,
                    y: yb.ptr().cast::<f32>(),
                    row_bytes: refcpu::row_bytes(*dtype, cols).unwrap() as i64,
                    rows: *rows as i32,
                    cols: cols as i32,
                    mode: if *dtype == refcpu::Q4_K { 0 } else { 1 },
                    n_blocks: (cols / 256) as i32,
                });
            }
            d
        };
        let desc_buf = Buffer::alloc(std::mem::size_of::<MmvqGroupDesc>() * 3).unwrap();
        let cum_buf = Buffer::alloc(cum.len() * 4).unwrap();
        unsafe {
            memcpy_h2d(desc_buf.ptr(), make_descs(&wbufs, &ybufs).as_ptr().cast(), std::mem::size_of::<MmvqGroupDesc>() * 3).unwrap();
            memcpy_h2d(cum_buf.ptr(), cum.as_ptr().cast(), cum.len() * 4).unwrap();
        }
        let wbytes: f64 = specs.iter().map(|(d, r)| *r as f64 * refcpu::row_bytes(*d, cols).unwrap() as f64).sum();
        let run_group = || {
            for _ in 0..10 {
                unsafe { gemv_mmvq_group(desc_buf.ptr().cast(), cum_buf.ptr().cast(), 3, total, qx.ptr().cast(), xs.ptr().cast(), cols, -1) }.unwrap();
            }
            Device::synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..100 {
                unsafe { gemv_mmvq_group(desc_buf.ptr().cast(), cum_buf.ptr().cast(), 3, total, qx.ptr().cast(), xs.ptr().cast(), cols, -1) }.unwrap();
            }
            Device::synchronize().unwrap();
            wbytes * 100.0 / t0.elapsed().as_secs_f64() / 1e9
        };
        let run_preq = || {
            for _ in 0..10 {
                for (((dtype, rows), wb), yb) in specs.iter().zip(wbufs.iter()).zip(ybufs.iter()) {
                    unsafe { gemv_mmvq_preq(wb.ptr(), *dtype, *rows, cols, qx.ptr().cast(), xs.ptr().cast(), yb.ptr().cast()) }.unwrap();
                }
            }
            Device::synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..100 {
                for (((dtype, rows), wb), yb) in specs.iter().zip(wbufs.iter()).zip(ybufs.iter()) {
                    unsafe { gemv_mmvq_preq(wb.ptr(), *dtype, *rows, cols, qx.ptr().cast(), xs.ptr().cast(), yb.ptr().cast()) }.unwrap();
                }
            }
            Device::synchronize().unwrap();
            wbytes * 100.0 / t0.elapsed().as_secs_f64() / 1e9
        };
        // Correctness: group output must match per-tensor preq output.
        unsafe { gemv_mmvq_group(desc_buf.ptr().cast(), cum_buf.ptr().cast(), 3, total, qx.ptr().cast(), xs.ptr().cast(), cols, -1) }.unwrap();
        Device::synchronize().unwrap();
        let group_out: Vec<Vec<f32>> = ybufs.iter().map(|b| bytes_to_f32s(&b.download().unwrap())).collect();
        for ((dtype, rows), wb) in specs.iter().zip(wbufs.iter()) {
            let yb = Buffer::alloc(rows * 4).unwrap();
            unsafe { gemv_mmvq_preq(wb.ptr(), *dtype, *rows, cols, qx.ptr().cast(), xs.ptr().cast(), yb.ptr().cast()) }.unwrap();
            Device::synchronize().unwrap();
            let got = bytes_to_f32s(&yb.download().unwrap());
            let want = &group_out[specs.iter().position(|s| s.0 == *dtype && s.1 == *rows).unwrap()];
            for (i, (a, b)) in got.iter().zip(want.iter()).enumerate() {
                assert!((a - b).abs() < 1e-3 * a.abs().max(1.0), "dtype {dtype} row {i}: preq {a} vs group {b}");
            }
        }
        eprintln!("QKV group {:.1} GB/s | preq {:.1} GB/s", run_group(), run_preq());
    }

    /// T-029 cost breakdown on the real lm_head shape: full-head GEMV vs
    /// the screened pipeline (prep + scan + threshold + candidates +
    /// small exact pass), all measured back-to-back with one sync.
    #[test]
    #[ignore]
    fn head_screen_real_shape_cost() {
        let Some(_dev) = gpu_or_skip() else { return };
        let (rows, cols) = (151936usize, 2560usize);
        let rb = refcpu::row_bytes(refcpu::Q6_K, cols).unwrap();
        let mut seed = 0x5C2E_0001_0002_0003_u64;
        let wbytes = make_matrix(refcpu::Q6_K, rows, cols, &mut seed);
        let wbuf = Buffer::upload(&wbytes).unwrap();
        let peak = Buffer::upload(&[0u8; 4]).unwrap();
        unsafe { hs_range_q6k(wbuf.ptr(), rows, cols, rb, peak.ptr().cast()).unwrap() };
        Device::synchronize().unwrap();
        let peak_bits = u32::from_ne_bytes(peak.download().unwrap()[0..4].try_into().unwrap());
        const STEP: u32 = 1 << 18;
        let top = peak_bits.div_ceil(STEP) * STEP;
        assert!(top >= 0x3000_0000 && top >= 255 * STEP);
        let base = top - 255 * STEP;
        let sketch = Buffer::upload(&vec![0u8; rows * (cols / 4 + cols / 32)]).unwrap();
        unsafe { hs_encode_q6k(wbuf.ptr(), rows, cols, rb, base, sketch.ptr()).unwrap() };
        Device::synchronize().unwrap();
        // Input + quantization.
        let x = random_f32s(cols, &mut seed);
        let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
        let qx = Buffer::alloc(cols).unwrap();
        let xs = Buffer::alloc(cols / 32 * 4).unwrap();
        unsafe { quantize_x8(xbuf.ptr().cast(), qx.ptr().cast(), xs.ptr().cast(), cols).unwrap() };
        let u = Buffer::alloc(rows * 4).unwrap();
        let best = Buffer::alloc(rows.div_ceil(16) * 8).unwrap();
        let prep = Buffer::alloc(3 * (cols / 32) * 4).unwrap();
        let scalars = Buffer::upload(&vec![0u8; 16]).unwrap();
        let list = Buffer::alloc(4096 * 4).unwrap();
        let out_rows = Buffer::alloc(4097 * 4).unwrap();
        let out_vals = Buffer::alloc(4097 * 4).unwrap();
        let n_best = rows.div_ceil(16);
        let time = |label: &str, f: &dyn Fn()| {
            for _ in 0..3 { f(); }
            Device::synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..20 { f(); }
            Device::synchronize().unwrap();
            eprintln!("[hs-cost] {label}: {:.3} ms", t0.elapsed().as_secs_f64() * 1e3 / 20.0);
        };
        let y = Buffer::alloc(rows * 4).unwrap();
        time("full head gemv_mmvq_preq", &|| unsafe {
            gemv_mmvq_preq(wbuf.ptr(), refcpu::Q6_K, rows, cols, qx.ptr().cast(), xs.ptr().cast(), y.ptr().cast()).unwrap();
        });
        time("screened pipeline", &|| unsafe {
            hs_prep(qx.ptr().cast(), xs.ptr().cast(), prep.ptr().cast(), cols).unwrap();
            hs_scan(sketch.ptr(), base, qx.ptr().cast(), prep.ptr().cast(), u.ptr().cast(), best.ptr().cast::<u64>(), rows, cols).unwrap();
            hs_clear(scalars.ptr().cast()).unwrap();
            hs_threshold(best.ptr().cast::<u64>(), n_best, wbuf.ptr(), qx.ptr().cast(), xs.ptr().cast(), cols, rb, scalars.ptr().cast()).unwrap();
            hs_candidates(u.ptr().cast(), scalars.ptr().cast(), rows, list.ptr().cast(), 4096).unwrap();
            hs_exact(wbuf.ptr(), list.ptr().cast::<std::ffi::c_int>(), scalars.ptr().cast(), qx.ptr().cast(), xs.ptr().cast(), cols, rb, 2048, out_rows.ptr().cast(), out_vals.ptr().cast()).unwrap();
        });
        time("scan only", &|| unsafe {
            hs_scan(sketch.ptr(), base, qx.ptr().cast(), prep.ptr().cast(), u.ptr().cast(), best.ptr().cast::<u64>(), rows, cols).unwrap();
        });
    }

    /// T-029: the screened greedy head must return the full-head argmax.
    /// Builds a sketch of a random Q6_K matrix, runs the whole per-token
    /// pipeline (prep -> scan -> threshold -> candidates -> exact), and
    /// compares against the full MMVQ GEMV argmax over all rows.
    #[test]
    #[ignore]
    fn head_screen_matches_full_argmax() {
        let Some(_dev) = gpu_or_skip() else { return };
        let (rows, cols) = (512usize, 512usize);
        let rb = refcpu::row_bytes(refcpu::Q6_K, cols).unwrap();
        let mut seed = 0x5C2E_0001_0002_0003_u64;
        let wbytes = make_matrix(refcpu::Q6_K, rows, cols, &mut seed);
        let wbuf = Buffer::upload(&wbytes).unwrap();
        // Sketch build (one-time).
        let peak = Buffer::upload(&[0u8; 4]).unwrap();
        unsafe { hs_range_q6k(wbuf.ptr(), rows, cols, rb, peak.ptr().cast()).unwrap() };
        Device::synchronize().unwrap();
        let peak_bits = u32::from_ne_bytes(peak.download().unwrap()[0..4].try_into().unwrap());
        const STEP: u32 = 1 << 18;
        let top = peak_bits.div_ceil(STEP) * STEP;
        assert!(top >= 0x3000_0000 && top >= 255 * STEP, "peak {peak_bits:08x}");
        let base = top - 255 * STEP;
        let sketch = Buffer::alloc(rows * (cols / 4 + cols / 32)).unwrap();
        unsafe { hs_encode_q6k(wbuf.ptr(), rows, cols, rb, base, sketch.ptr()).unwrap() };
        Device::synchronize().unwrap();
        // Full-head reference over several inputs.
        let u = Buffer::alloc(rows * 4).unwrap();
        let best = Buffer::alloc(rows.div_ceil(16) * 8).unwrap();
        let prep = Buffer::alloc(3 * (cols / 32) * 4).unwrap();
        let scalars = Buffer::alloc(16).unwrap();
        let list = Buffer::alloc(4096 * 4).unwrap();
        let out_rows = Buffer::alloc(4097 * 4).unwrap();
        let out_vals = Buffer::alloc(4097 * 4).unwrap();
        let n_best = rows.div_ceil(16);
        let mut mismatches = 0usize;
        let mut total_candidates = 0usize;
        for t in 0..8 {
            let x = random_f32s(cols, &mut seed);
            let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
            let qx = Buffer::alloc(cols).unwrap();
            let xs = Buffer::alloc(cols / 32 * 4).unwrap();
            unsafe { quantize_x8(xbuf.ptr().cast(), qx.ptr().cast(), xs.ptr().cast(), cols).unwrap() };
            // Reference: full mmvq preq GEMV over every row.
            let yfull = Buffer::alloc(rows * 4).unwrap();
            unsafe { gemv_mmvq_preq(wbuf.ptr(), refcpu::Q6_K, rows, cols, qx.ptr().cast(), xs.ptr().cast(), yfull.ptr().cast()).unwrap() };
            Device::synchronize().unwrap();
            let full = bytes_to_f32s(&yfull.download().unwrap());
            let mut want = 0usize;
            let mut want_v = f32::NEG_INFINITY;
            for (i, &v) in full.iter().enumerate() {
                if v > want_v { want_v = v; want = i; }
            }
            // Host-side reference of the sketch value S (decodes the
            // sketch bytes directly) to validate the formula.
            let sk = sketch.download().unwrap();
            let xq_h = qx.download().unwrap();
            let xq_h: Vec<i8> = xq_h.iter().map(|&b| b as i8).collect();
            let xs_h = bytes_to_f32s(&xs.download().unwrap());
            let nb = cols / 32;
            let stride = cols / 4 + nb;
            let mut s_host = vec![0f32; rows];
            for r in 0..rows {
                let row = &sk[r * stride..r * stride + stride];
                let mut acc = 0f64;
                for b in 0..nb {
                    let code = row[(cols >> 2) + b] as u32;
                    let s = f32::from_bits(base + (code << 18)) as f64;
                    let mut d = 0i64;
                    let mut w = 0f64;
                    for j in 0..32 {
                        let col = b * 32 + j;
                        // Transposed layout: value j at word j/16,
                        // bits 8*(j%4) + 2*((j%16)/4).
                        let mut cw8 = [0u8; 8];
                        cw8.copy_from_slice(&row[b * 8..b * 8 + 8]);
                        let cw = u64::from_le_bytes(cw8);
                        let pos = 32 * (j / 16) + 8 * (j % 4) + 2 * ((j % 16) / 4);
                        let c2 = (((cw >> pos) & 3) as i64);
                        let q = xq_h[col] as i64;
                        d += c2 * q;
                        let u = ((hs_dither_bits_host(col) as f64) + 0.5) / 65536.0;
                        w += (u + 1.0) * q as f64;
                    }
                    acc += s * (xs_h[b] as f64 / 1.5) * d as f64
                        - s * (xs_h[b] as f64) * w / 1.5;
                }
                s_host[r] = acc as f32;
            }
            let mut smax = 0usize;
            let mut smaxv = f32::NEG_INFINITY;
            let mut err_max = 0f64;
            for r in 0..rows {
                if s_host[r] > smaxv { smaxv = s_host[r]; smax = r; }
                err_max = err_max.max((s_host[r] - full[r]).abs() as f64);
            }
            eprintln!("t={t}: host-S argmax {smax} (exact argmax {want}), max|S-exact| {err_max:.3}");
            // Round-trip check (t=0 only): w' from the sketch vs refcpu w.
            if t == 0 {
                use refcpu;
                let rb = refcpu::row_bytes(refcpu::Q6_K, cols).unwrap();
                let mut worst = 0f64;
                let mut worst_at = (0usize, 0usize);
                for r in 0..4 {
                    let wrow = &wbytes[r * rb..(r + 1) * rb];
                    let row = &sk[r * stride..r * stride + stride];
                    for b in 0..nb {
                        let code = row[(cols >> 2) + b] as u32;
                        let s = f32::from_bits(base + (code << 18));
                        let mut cw8 = [0u8; 8];
                        cw8.copy_from_slice(&row[b * 8..b * 8 + 8]);
                        let cw = u64::from_le_bytes(cw8);
                        for j in 0..32 {
                            let col = b * 32 + j;
                            let pos = 32 * (j / 16) + 8 * (j % 4) + 2 * ((j % 16) / 4);
                            let c = (((cw >> pos) & 3) as usize);
                            let u = ((hs_dither_bits_host(col) as f64) + 0.5) / 65536.0;
                            let wp = s as f64 * ((c as f64 + 0.5 - u) / 1.5 - 1.0);
                            let w = refcpu::dequant_at(refcpu::Q6_K, wrow, col);
                            let err = (w as f64 - wp).abs();
                            if err > worst { worst = err; worst_at = (r, col); }
                        }
                    }
                }
                eprintln!("round-trip worst |w-w'| = {worst:.4} at {worst_at:?}");
            }
            // Screened pipeline.
            unsafe {
                hs_prep(qx.ptr().cast(), xs.ptr().cast(), prep.ptr().cast(), cols).unwrap();
                hs_scan(sketch.ptr(), base, qx.ptr().cast(), prep.ptr().cast(), u.ptr().cast(), best.ptr().cast::<u64>(), rows, cols).unwrap();
                hs_clear(scalars.ptr().cast()).unwrap();
                hs_threshold(best.ptr().cast::<u64>(), n_best, wbuf.ptr(), qx.ptr().cast(), xs.ptr().cast(), cols, rb, scalars.ptr().cast()).unwrap();
                hs_candidates(u.ptr().cast(), scalars.ptr().cast(), rows, list.ptr().cast(), 4096).unwrap();
            }
            Device::synchronize().unwrap();
            let sc = scalars.download().unwrap();
            let sci: [i32; 4] = core::array::from_fn(|i| i32::from_ne_bytes(sc[i * 4..i * 4 + 4].try_into().unwrap()));
            assert_eq!(sci[3], 0, "candidate overflow");
            let count = sci[2] as usize;
            assert!(count > 0 && count <= 4096, "count {count}");
            total_candidates += count;
            unsafe {
                hs_exact(wbuf.ptr(), list.ptr().cast::<std::ffi::c_int>(), scalars.ptr().cast(), qx.ptr().cast(), xs.ptr().cast(), cols, rb, count + 1, out_rows.ptr().cast(), out_vals.ptr().cast()).unwrap();
            }
            Device::synchronize().unwrap();
            let rb_b = out_rows.download().unwrap();
            let vb = out_vals.download().unwrap();
            let ids: &[i32] = unsafe { std::slice::from_raw_parts(rb_b.as_ptr().cast::<i32>(), count + 1) };
            let vals = bytes_to_f32s(&vb);
            let mut got = ids[0];
            let mut got_v = vals[0];
            for (&r, &v) in ids.iter().zip(vals.iter()).skip(1) {
                if v > got_v || (v == got_v && r < got) { got_v = v; got = r; }
            }
            if got as usize != want {
                mismatches += 1;
                eprintln!("t={t}: screened {got} ({got_v}) vs full {want} ({want_v}), candidates {count}");
            }
        }
        eprintln!("head screen: {total_candidates} candidates over 8 inputs ({rows} rows)");
        assert_eq!(mismatches, 0, "screened argmax diverged");
    }

    /// T-034 cost breakdown on the Qwen4 lm_head shape (248320x2048 Q6_K):
    /// sketch build (one-time), the default full-head warp GEMV, the full
    /// MMVQ GEMV (the screened path's fallback semantics), and the screened
    /// pipeline (prep + scan + threshold + candidates + exact), all measured
    /// back-to-back with one sync. Weights are synthetic random Q6_K, so the
    /// candidate counts are not representative of real prompts (those come
    /// from TEZLLM_HS_DEBUG on the CLI); the numbers bound the kernel costs.
    #[test]
    #[ignore]
    fn qwen4_head_screen_real_shape_cost() {
        let Some(_dev) = gpu_or_skip() else { return };
        let (rows, cols) = (248320usize, 2048usize);
        let rb = refcpu::row_bytes(refcpu::Q6_K, cols).unwrap();
        assert_eq!(rb, 1680);
        let mut seed = 0x5C2E_0001_0002_0004_u64;
        let wbytes = make_matrix(refcpu::Q6_K, rows, cols, &mut seed);
        let wbuf = Buffer::upload(&wbytes).unwrap();
        // Sketch build (one-time at load in production): range + base + encode.
        let t_build = std::time::Instant::now();
        let peak = Buffer::upload(&[0u8; 4]).unwrap();
        unsafe { hs_range_q6k(wbuf.ptr(), rows, cols, rb, peak.ptr().cast()).unwrap() };
        Device::synchronize().unwrap();
        let peak_bits = u32::from_ne_bytes(peak.download().unwrap()[0..4].try_into().unwrap());
        const STEP: u32 = 1 << 18;
        let top = peak_bits.div_ceil(STEP) * STEP;
        assert!(top >= 0x3000_0000 && top >= 255 * STEP);
        let base = top - 255 * STEP;
        let sketch = Buffer::upload(&vec![0u8; rows * (cols / 4 + cols / 32)]).unwrap();
        unsafe { hs_encode_q6k(wbuf.ptr(), rows, cols, rb, base, sketch.ptr()).unwrap() };
        Device::synchronize().unwrap();
        eprintln!(
            "[q4-hs-cost] sketch build: {:.0} ms ({} MB sketch)",
            t_build.elapsed().as_secs_f64() * 1e3,
            rows * (cols / 4 + cols / 32) / 1_000_000
        );
        // Input + quantization.
        let x = random_f32s(cols, &mut seed);
        let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
        let qx = Buffer::alloc(cols).unwrap();
        let xs = Buffer::alloc(cols / 32 * 4).unwrap();
        unsafe { quantize_x8(xbuf.ptr().cast(), qx.ptr().cast(), xs.ptr().cast(), cols).unwrap() };
        let u = Buffer::alloc(rows * 4).unwrap();
        let best = Buffer::alloc(rows.div_ceil(16) * 8).unwrap();
        let prep = Buffer::alloc(3 * (cols / 32) * 4).unwrap();
        let scalars = Buffer::upload(&vec![0u8; 16]).unwrap();
        let list = Buffer::alloc(4096 * 4).unwrap();
        let out_rows = Buffer::alloc(4097 * 4).unwrap();
        let out_vals = Buffer::alloc(4097 * 4).unwrap();
        let n_best = rows.div_ceil(16);
        let time = |label: &str, f: &dyn Fn()| {
            for _ in 0..3 { f(); }
            Device::synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..20 { f(); }
            Device::synchronize().unwrap();
            eprintln!("[q4-hs-cost] {label}: {:.3} ms", t0.elapsed().as_secs_f64() * 1e3 / 20.0);
        };
        let y = Buffer::alloc(rows * 4).unwrap();
        // The default (unscreened) full head: warp kernel over f32 x.
        time("full head gemv (warp, f32 x)", &|| unsafe {
            gemv(wbuf.ptr(), refcpu::Q6_K, rows, cols, xbuf.ptr().cast(), y.ptr().cast()).unwrap();
        });
        // The screened path's fallback semantics: full MMVQ over quantized x.
        time("full head gemv_mmvq_preq", &|| unsafe {
            gemv_mmvq_preq(wbuf.ptr(), refcpu::Q6_K, rows, cols, qx.ptr().cast(), xs.ptr().cast(), y.ptr().cast()).unwrap();
        });
        time("screened pipeline", &|| unsafe {
            hs_prep(qx.ptr().cast(), xs.ptr().cast(), prep.ptr().cast(), cols).unwrap();
            hs_scan(sketch.ptr(), base, qx.ptr().cast(), prep.ptr().cast(), u.ptr().cast(), best.ptr().cast::<u64>(), rows, cols).unwrap();
            hs_clear(scalars.ptr().cast()).unwrap();
            hs_threshold(best.ptr().cast::<u64>(), n_best, wbuf.ptr(), qx.ptr().cast(), xs.ptr().cast(), cols, rb, scalars.ptr().cast()).unwrap();
            hs_candidates(u.ptr().cast(), scalars.ptr().cast(), rows, list.ptr().cast(), 4096).unwrap();
            hs_exact(wbuf.ptr(), list.ptr().cast::<std::ffi::c_int>(), scalars.ptr().cast(), qx.ptr().cast(), xs.ptr().cast(), cols, rb, 4097, out_rows.ptr().cast(), out_vals.ptr().cast()).unwrap();
        });
        time("scan only", &|| unsafe {
            hs_scan(sketch.ptr(), base, qx.ptr().cast(), prep.ptr().cast(), u.ptr().cast(), best.ptr().cast::<u64>(), rows, cols).unwrap();
        });
        // Candidate stats for this (synthetic) input.
        unsafe {
            hs_clear(scalars.ptr().cast()).unwrap();
            hs_threshold(best.ptr().cast::<u64>(), n_best, wbuf.ptr(), qx.ptr().cast(), xs.ptr().cast(), cols, rb, scalars.ptr().cast()).unwrap();
            hs_candidates(u.ptr().cast(), scalars.ptr().cast(), rows, list.ptr().cast(), 4096).unwrap();
        }
        Device::synchronize().unwrap();
        let sc = scalars.download().unwrap();
        let sci: [i32; 4] = core::array::from_fn(|i| i32::from_ne_bytes(sc[i * 4..i * 4 + 4].try_into().unwrap()));
        eprintln!(
            "[q4-hs-cost] synthetic input: count {} overflow {}",
            sci[2], sci[3]
        );
    }

    /// T-034: the screened greedy head must return the full-head argmax on
    /// the Qwen4 lm_head shape (248320x2048 Q6_K). Same construction as the
    /// T-029 small-shape test, with the candidate cap lifted to the row count
    /// so the test checks the dither bound itself rather than cap sizing
    /// (production runs cap 4096 with a full-head fallback). Reference: the
    /// full MMVQ GEMV argmax — the semantics the exact pass and the
    /// overflow fallback share.
    #[test]
    #[ignore]
    fn qwen4_head_screen_matches_full_argmax() {
        let Some(_dev) = gpu_or_skip() else { return };
        let (rows, cols) = (248320usize, 2048usize);
        let rb = refcpu::row_bytes(refcpu::Q6_K, cols).unwrap();
        let mut seed = 0x5C2E_0001_0002_0005_u64;
        let wbytes = make_matrix(refcpu::Q6_K, rows, cols, &mut seed);
        let wbuf = Buffer::upload(&wbytes).unwrap();
        // Sketch build (one-time).
        let peak = Buffer::upload(&[0u8; 4]).unwrap();
        unsafe { hs_range_q6k(wbuf.ptr(), rows, cols, rb, peak.ptr().cast()).unwrap() };
        Device::synchronize().unwrap();
        let peak_bits = u32::from_ne_bytes(peak.download().unwrap()[0..4].try_into().unwrap());
        const STEP: u32 = 1 << 18;
        let top = peak_bits.div_ceil(STEP) * STEP;
        assert!(top >= 0x3000_0000 && top >= 255 * STEP, "peak {peak_bits:08x}");
        let base = top - 255 * STEP;
        let sketch = Buffer::alloc(rows * (cols / 4 + cols / 32)).unwrap();
        unsafe { hs_encode_q6k(wbuf.ptr(), rows, cols, rb, base, sketch.ptr()).unwrap() };
        Device::synchronize().unwrap();
        let u = Buffer::alloc(rows * 4).unwrap();
        let best = Buffer::alloc(rows.div_ceil(16) * 8).unwrap();
        let prep = Buffer::alloc(3 * (cols / 32) * 4).unwrap();
        let scalars = Buffer::alloc(16).unwrap();
        // Cap lifted to the row count: the list can hold every row, so
        // overflow cannot mask a bound failure.
        let list = Buffer::alloc(rows * 4).unwrap();
        let out_rows = Buffer::alloc((rows + 1) * 4).unwrap();
        let out_vals = Buffer::alloc((rows + 1) * 4).unwrap();
        let n_best = rows.div_ceil(16);
        let mut mismatches = 0usize;
        let mut total_candidates = 0usize;
        for t in 0..4 {
            let x = random_f32s(cols, &mut seed);
            let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
            let qx = Buffer::alloc(cols).unwrap();
            let xs = Buffer::alloc(cols / 32 * 4).unwrap();
            unsafe { quantize_x8(xbuf.ptr().cast(), qx.ptr().cast(), xs.ptr().cast(), cols).unwrap() };
            // Reference: full mmvq preq GEMV over every row.
            let yfull = Buffer::alloc(rows * 4).unwrap();
            unsafe { gemv_mmvq_preq(wbuf.ptr(), refcpu::Q6_K, rows, cols, qx.ptr().cast(), xs.ptr().cast(), yfull.ptr().cast()).unwrap() };
            Device::synchronize().unwrap();
            let full = bytes_to_f32s(&yfull.download().unwrap());
            let mut want = 0usize;
            let mut want_v = f32::NEG_INFINITY;
            for (i, &v) in full.iter().enumerate() {
                if v > want_v { want_v = v; want = i; }
            }
            // Screened pipeline (cap = rows: no overflow possible).
            unsafe {
                hs_prep(qx.ptr().cast(), xs.ptr().cast(), prep.ptr().cast(), cols).unwrap();
                hs_scan(sketch.ptr(), base, qx.ptr().cast(), prep.ptr().cast(), u.ptr().cast(), best.ptr().cast::<u64>(), rows, cols).unwrap();
                hs_clear(scalars.ptr().cast()).unwrap();
                hs_threshold(best.ptr().cast::<u64>(), n_best, wbuf.ptr(), qx.ptr().cast(), xs.ptr().cast(), cols, rb, scalars.ptr().cast()).unwrap();
                hs_candidates(u.ptr().cast(), scalars.ptr().cast(), rows, list.ptr().cast(), rows).unwrap();
            }
            Device::synchronize().unwrap();
            let sc = scalars.download().unwrap();
            let sci: [i32; 4] = core::array::from_fn(|i| i32::from_ne_bytes(sc[i * 4..i * 4 + 4].try_into().unwrap()));
            assert_eq!(sci[3], 0, "candidate overflow");
            let count = sci[2] as usize;
            assert!(count > 0 && count <= rows, "count {count}");
            total_candidates += count;
            unsafe {
                hs_exact(wbuf.ptr(), list.ptr().cast::<std::ffi::c_int>(), scalars.ptr().cast(), qx.ptr().cast(), xs.ptr().cast(), cols, rb, count + 1, out_rows.ptr().cast(), out_vals.ptr().cast()).unwrap();
            }
            Device::synchronize().unwrap();
            let rb_b = out_rows.download().unwrap();
            let vb = out_vals.download().unwrap();
            let ids: &[i32] = unsafe { std::slice::from_raw_parts(rb_b.as_ptr().cast::<i32>(), count + 1) };
            let vals = bytes_to_f32s(&vb);
            let mut got = ids[0];
            let mut got_v = vals[0];
            for (&r, &v) in ids.iter().zip(vals.iter()).skip(1) {
                if v > got_v || (v == got_v && r < got) { got_v = v; got = r; }
            }
            if got as usize != want {
                mismatches += 1;
                eprintln!("t={t}: screened {got} ({got_v}) vs full {want} ({want_v}), candidates {count}");
            } else {
                eprintln!("t={t}: ok (winner {want}), candidates {count}/{rows}");
            }
        }
        eprintln!(
            "qwen4 head screen: {total_candidates} candidates over 4 inputs ({rows} rows)"
        );
        assert_eq!(mismatches, 0, "screened argmax diverged");
    }

    #[test]
    #[ignore]
    fn gemv_q4k_2warp_bandwidth() {
        let Some(_dev) = gpu_or_skip() else { return };
        let (rows, cols) = (9728usize, 2560usize);
        let mut seed = 0x2_0001_0002_0003_u64;
        let x = random_f32s(cols, &mut seed);
        let wbytes = make_matrix(refcpu::Q4_K, rows, cols, &mut seed);
        let wbuf = Buffer::upload(&wbytes).unwrap();
        let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
        let qx = Buffer::alloc(cols).unwrap();
        let xs = Buffer::alloc(cols / 32 * 4).unwrap();
        let ybuf = Buffer::alloc(rows * 4).unwrap();
        unsafe { quantize_x8(xbuf.ptr().cast(), qx.ptr().cast(), xs.ptr().cast(), cols) }.unwrap();
        let wb = (rows * refcpu::row_bytes(refcpu::Q4_K, cols).unwrap()) as f64;
        let bench = |f: &dyn Fn() -> Result<()>| -> f64 {
            for _ in 0..10 { f().unwrap(); }
            Device::synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..100 { f().unwrap(); }
            Device::synchronize().unwrap();
            wb * 100.0 / t0.elapsed().as_secs_f64() / 1e9
        };
        let warp = bench(&|| unsafe {
            gemv_mmvq_preq(wbuf.ptr(), refcpu::Q4_K, rows, cols, qx.ptr().cast(), xs.ptr().cast(), ybuf.ptr().cast())
        });
        let two = bench(&|| unsafe {
            gemv_q4k_mmvq_2warp(wbuf.ptr(), rows, cols, qx.ptr().cast(), xs.ptr().cast(), ybuf.ptr().cast())
        });
        eprintln!("Q4_K gate warp-per-row {warp:.1} GB/s | 2-warp {two:.1} GB/s");
        assert!((two - warp).abs() < 1e9, "sanity");
    }

    #[test]
    #[ignore]
    fn gemv_matches_cpu_reference() {
        let Some(_dev) = gpu_or_skip() else { return };

        let rows = 64usize;
        let cols = 512usize; // multiple of 256 → valid for every quant type
        let mut seed = 0x0123_4567_89AB_CDEF_u64;
        let x = random_f32s(cols, &mut seed);

        for dtype in [
            refcpu::F32, refcpu::F16, refcpu::BF16,
            refcpu::Q4_0, refcpu::Q8_0, refcpu::Q4_K, refcpu::Q6_K,
            refcpu::IQ4_NL, refcpu::Q5_K,
        ] {
            let bytes = make_matrix(dtype, rows, cols, &mut seed);
            let expected = refcpu::gemv(&bytes, dtype, rows, cols, &x);

            let wbuf = Buffer::upload(&bytes).unwrap();
            let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
            let ybuf = Buffer::alloc(rows * 4).unwrap();
            unsafe {
                gemv(wbuf.ptr(), dtype, rows, cols, xbuf.ptr().cast(), ybuf.ptr().cast())
            }
            .unwrap();
            Device::synchronize().unwrap();
            let got = bytes_to_f32s(&ybuf.download().unwrap());

            let mut checked = 0;
            for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
                if !e.is_finite() {
                    continue; // random fp16 payload can produce inf/nan on both sides
                }
                let scale = e.abs().max(1.0);
                assert!(
                    (g - e).abs() < 2e-3 * scale,
                    "dtype {dtype} output {i}: gpu {g} vs cpu {e}"
                );
                checked += 1;
            }
            assert!(checked > rows / 2, "dtype {dtype}: too many non-finite results");
        }
    }

    #[test]
    #[ignore]
    fn gemm_fast_matches_cpu_reference() {
        let Some(_dev) = gpu_or_skip() else { return };
        // Fast sudot4 GEMM (T-021) must match the CPU reference within
        // int8-quantization rounding for every token count.
        for dtype in [refcpu::Q4_K, refcpu::Q6_K, refcpu::Q8_0] {
            for (rows, cols) in [(64usize, 512usize), (33, 1024), (17, 2048)] {
                let mut seed = 0x0BAD_C0DE_1234_5678_u64.wrapping_add(dtype as u64 * 7919);
                let bytes = make_matrix(dtype, rows, cols, &mut seed);
                let wbuf = Buffer::upload(&bytes).unwrap();
                for n_tokens in [1usize, 2, 4, 8] {
                    let mut xs: Vec<f32> = Vec::new();
                    for _ in 0..n_tokens {
                        xs.extend(random_f32s(cols, &mut seed));
                    }
                    let xbuf = Buffer::upload(&f32s_to_bytes(&xs)).unwrap();
                    let ybuf = Buffer::alloc(n_tokens * rows * 4).unwrap();
                    let qxbuf = Buffer::alloc(n_tokens * cols).unwrap();
                    let qxsbuf = Buffer::alloc(n_tokens * cols / 32 * 4).unwrap();
                    unsafe {
                        gemm_fast(
                            wbuf.ptr(), dtype, rows, cols,
                            xbuf.ptr().cast(), ybuf.ptr().cast(), n_tokens,
                            qxbuf.ptr().cast(), qxsbuf.ptr().cast(),
                        )
                    }
                    .unwrap();
                    Device::synchronize().unwrap();
                    let got = bytes_to_f32s(&ybuf.download().unwrap());
                    // Int8 activation quantization makes per-element ratios
                    // meaningless for near-zero outputs (cancellation); use
                    // the RMS relative error, as in the MMVQ test.
                    let mut se = 0.0f64;
                    let mut sr = 0.0f64;
                    for t in 0..n_tokens {
                        let expected = refcpu::gemv(&bytes, dtype, rows, cols, &xs[t * cols..(t + 1) * cols]);
                        for (g, e) in got[t * rows..(t + 1) * rows].iter().zip(expected.iter()) {
                            se += ((*g - *e) as f64).powi(2);
                            sr += (*e as f64).powi(2);
                        }
                    }
                    let n_out = (n_tokens * rows) as f64;
                    let rms_err = (se / n_out).sqrt();
                    let rms_ref = (sr / n_out).sqrt();
                    assert!(
                        rms_err < 0.02 * (1.0 + rms_ref),
                        "dtype {dtype} {rows}x{cols} B={n_tokens}: rms error {rms_err} vs rms reference {rms_ref}"
                    );
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn gemm_fast_b_consistency() {
        let Some(_dev) = gpu_or_skip() else { return };
        // Same quantized input through B=1 and B=8 must agree to fp32
        // rounding: both kernels quantize identically and accumulate in
        // the same order per token.
        for dtype in [refcpu::Q4_K, refcpu::Q6_K, refcpu::Q8_0] {
            let (rows, cols) = (37usize, 2048usize);
            let mut seed = 0xC0FF_EE00_1234_5678_u64.wrapping_add(dtype as u64);
            let bytes = make_matrix(dtype, rows, cols, &mut seed);
            let wbuf = Buffer::upload(&bytes).unwrap();
            let x1 = random_f32s(cols, &mut seed);
            let mut xs8 = Vec::new();
            for _ in 0..8 {
                xs8.extend(random_f32s(cols, &mut seed));
            }
            xs8[..cols].clone_from_slice(&x1);
            let xbuf1 = Buffer::upload(&f32s_to_bytes(&x1)).unwrap();
            let xbuf8 = Buffer::upload(&f32s_to_bytes(&xs8)).unwrap();
            let y1 = Buffer::alloc(rows * 4).unwrap();
            let y8 = Buffer::alloc(8 * rows * 4).unwrap();
            let qx1 = Buffer::alloc(cols).unwrap();
            let qxs1 = Buffer::alloc(cols / 32 * 4).unwrap();
            let qx8 = Buffer::alloc(8 * cols).unwrap();
            let qxs8 = Buffer::alloc(8 * cols / 32 * 4).unwrap();
            unsafe {
                gemm_fast(wbuf.ptr(), dtype, rows, cols, xbuf1.ptr().cast(), y1.ptr().cast(), 1, qx1.ptr().cast(), qxs1.ptr().cast())
            }
            .unwrap();
            unsafe {
                gemm_fast(wbuf.ptr(), dtype, rows, cols, xbuf8.ptr().cast(), y8.ptr().cast(), 8, qx8.ptr().cast(), qxs8.ptr().cast())
            }
            .unwrap();
            Device::synchronize().unwrap();
            let a = bytes_to_f32s(&y1.download().unwrap());
            let b = bytes_to_f32s(&y8.download().unwrap());
            let mut worst = 0.0f32;
            for i in 0..rows {
                worst = worst.max((a[i] - b[i]).abs() / (1.0 + a[i].abs()));
            }
            assert!(worst < 1e-4, "dtype {dtype}: B=1 vs B=8 worst rel diff {worst}");
        }
    }

    #[test]
    #[ignore]
    fn gemv_multi_fast_vs_gemm_fast_b1() {
        let Some(_dev) = gpu_or_skip() else { return };
        // One gemv_multi_fast group must match gemm_fast B=1 on the same
        // quantized input (same math, different staging layout).
        for dtype in [refcpu::Q4_K, refcpu::Q6_K, refcpu::Q8_0] {
            for cols in [512usize, 1024, 2048, 4096] {
                let rows = 37usize;
                let mut seed = 0xBEEF_1234_5678_9ABC_u64.wrapping_add(dtype as u64 * 31 + cols as u64);
                let bytes = make_matrix(dtype, rows, cols, &mut seed);
                let wbuf = Buffer::upload(&bytes).unwrap();
                let x = random_f32s(cols, &mut seed);
                let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
                let y_gemm = Buffer::alloc(rows * 4).unwrap();
                let y_multi = Buffer::alloc(rows * 4).unwrap();
                let qx = Buffer::alloc(cols).unwrap();
                let qxs = Buffer::alloc(cols / 32 * 4).unwrap();
                unsafe {
                    gemm_fast(wbuf.ptr(), dtype, rows, cols, xbuf.ptr().cast(), y_gemm.ptr().cast(), 1, qx.ptr().cast(), qxs.ptr().cast())
                }
                .unwrap();
                // Re-quantize into fresh buffers for the multi launch.
                let qx2 = Buffer::alloc(cols).unwrap();
                let qxs2 = Buffer::alloc(cols / 32 * 4).unwrap();
                unsafe { quantize_x8_rows(xbuf.ptr().cast(), qx2.ptr().cast(), qxs2.ptr().cast(), 1, cols) }.unwrap();
                let rb = refcpu::row_bytes(dtype, cols).unwrap() as i64;
                let desc = GemvMultiDescQ {
                    w: wbuf.ptr(),
                    qx: qx2.ptr().cast(),
                    xs: qxs2.ptr().cast(),
                    y: y_multi.ptr().cast(),
                    row_bytes: rb,
                    rows: rows as i32,
                    cols: cols as i32,
                    mode: gemv_mode_of(dtype).unwrap(),
                    n_blocks: if cols % 256 == 0 { (cols / 256) as i32 } else { 0 },
                };
                let mut db = Vec::new();
                db.extend_from_slice(&(desc.w as usize).to_le_bytes());
                db.extend_from_slice(&(desc.qx as usize).to_le_bytes());
                db.extend_from_slice(&(desc.xs as usize).to_le_bytes());
                db.extend_from_slice(&(desc.y as usize).to_le_bytes());
                db.extend_from_slice(&desc.row_bytes.to_le_bytes());
                db.extend_from_slice(&desc.rows.to_le_bytes());
                db.extend_from_slice(&desc.cols.to_le_bytes());
                db.extend_from_slice(&desc.mode.to_le_bytes());
                db.extend_from_slice(&desc.n_blocks.to_le_bytes());
                let desc_buf = Buffer::upload(&db).unwrap();
                let cum_buf = Buffer::upload(&[0i32, rows as i32].iter().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
                unsafe { gemv_multi_fast(desc_buf.ptr() as *const GemvMultiDescQ, cum_buf.ptr() as *const i32, 1, rows) }.unwrap();
                Device::synchronize().unwrap();
                let a = bytes_to_f32s(&y_gemm.download().unwrap());
                let b = bytes_to_f32s(&y_multi.download().unwrap());
                // Same int8 quantization of x in both paths, but the
                // accumulation order differs, so near-zero outputs can
                // differ by more than 1e-4 relatively. Compare RMS
                // relative error instead (as in the refcpu tests).
                let mut se = 0.0f64;
                let mut sa = 0.0f64;
                for i in 0..rows {
                    se += ((a[i] - b[i]) as f64).powi(2);
                    sa += (a[i] as f64).powi(2);
                }
                let rms_err = (se / rows as f64).sqrt();
                let rms_ref = (sa / rows as f64).sqrt();
                assert!(
                    rms_err < 0.005 * (1.0 + rms_ref),
                    "dtype {dtype} cols {cols}: multi vs gemm B=1 rms err {rms_err} vs rms ref {rms_ref}"
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn gemm_fast_async_cold_bandwidth() {
        let Some(_dev) = gpu_or_skip() else { return };
        // Async-cold bandwidth (T-021): enqueue `iters` launches back to
        // back, sync once. The queue stays full, so the GPU clock stays
        // up and the number is a DRAM proxy (sync-per-iteration numbers
        // are polluted by idle clock drop). Compare plain gemm vs the
        // fast sudot4 gemm on Qwen4-shaped matrices.
        let shapes: &[(i32, usize, usize)] = &[
            (refcpu::Q4_K, 512, 2048),
            (refcpu::Q6_K, 2048, 512),
            (refcpu::Q4_K, 4096, 2048),
            (refcpu::Q6_K, 2048, 2048),
            (refcpu::Q8_0, 512, 2048),
            (refcpu::Q8_0, 2048, 512),
        ];
        let iters = 30usize;
        for (dtype, rows, cols) in shapes {
            // Rotate 4 distinct matrices so the weight stream evicts L2
            // between launches (single-matrix repeats are L2-resident
            // and flatter the faster kernel). 4 * wbytes should exceed
            // the L2 for the large shapes; small shapes stay L2-warm.
            let mut wbufs: Vec<Buffer> = Vec::new();
            for m in 0..4usize {
                let mut seed = 0xBADA_0000_1111_2222_u64.wrapping_add(*dtype as u64 * 31 + *rows as u64 + m as u64 * 7919);
                wbufs.push(Buffer::upload(&make_matrix(*dtype, *rows, *cols, &mut seed)).unwrap());
            }
            let rb = refcpu::row_bytes(*dtype, *cols).unwrap();
            let wbytes = (*rows * rb) as f64;
            for n_tokens in [1usize, 4, 8] {
                let mut seed = 0xBADA_9999_8888_7777_u64.wrapping_add(*dtype as u64);
                let mut xs = Vec::new();
                for _ in 0..n_tokens {
                    xs.extend(random_f32s(*cols, &mut seed));
                }
                let xbuf = Buffer::upload(&f32s_to_bytes(&xs)).unwrap();
                let ybuf = Buffer::alloc(n_tokens * rows * 4).unwrap();
                let qxbuf = Buffer::alloc(n_tokens * cols).unwrap();
                let qxsbuf = Buffer::alloc(n_tokens * cols / 32 * 4).unwrap();
                for _ in 0..10 {
                    unsafe { gemm(wbufs[0].ptr(), *dtype, *rows, *cols, xbuf.ptr().cast(), ybuf.ptr().cast(), n_tokens) }.unwrap();
                }
                Device::synchronize().unwrap();
                let t0 = std::time::Instant::now();
                for i in 0..iters * 4 {
                    unsafe { gemm(wbufs[i % 4].ptr(), *dtype, *rows, *cols, xbuf.ptr().cast(), ybuf.ptr().cast(), n_tokens) }.unwrap();
                }
                Device::synchronize().unwrap();
                let plain_s = t0.elapsed().as_secs_f64();
                let t1 = std::time::Instant::now();
                for i in 0..iters * 4 {
                    unsafe {
                        gemm_fast(
                            wbufs[i % 4].ptr(), *dtype, *rows, *cols, xbuf.ptr().cast(), ybuf.ptr().cast(),
                            n_tokens, qxbuf.ptr().cast(), qxsbuf.ptr().cast(),
                        )
                    }
                    .unwrap();
                }
                Device::synchronize().unwrap();
                let fast_s = t1.elapsed().as_secs_f64();
                let gb = |s: f64| wbytes * (iters * 4) as f64 / s / 1e9;
                eprintln!(
                    "dtype {dtype} {rows}x{cols} B={n_tokens}: plain {:.1} GB/s | fast {:.1} GB/s",
                    gb(plain_s),
                    gb(fast_s)
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn gemv_multi_async_cold_bandwidth() {
        let Some(_dev) = gpu_or_skip() else { return };
        // Async-cold bandwidth for the batched GEMV (MoE expert slices):
        // one group, plain gemv_multi vs gemv_multi_fast, back-to-back
        // launches, sync once.
        let shapes: &[(i32, usize, usize)] = &[
            (refcpu::Q4_K, 512, 2048),
            (refcpu::Q6_K, 2048, 512),
            (refcpu::Q4_K, 4096, 2048),
            (refcpu::Q8_0, 512, 2048),
        ];
        let iters = 100usize;
        for (dtype, rows, cols) in shapes {
            let mut seed = 0xCAFE_0000_1111_2222_u64.wrapping_add(*dtype as u64 * 31 + *rows as u64);
            let bytes = make_matrix(*dtype, *rows, *cols, &mut seed);
            let wbuf = Buffer::upload(&bytes).unwrap();
            let rb = refcpu::row_bytes(*dtype, *cols).unwrap() as i64;
            let wbytes = (*rows * rb as usize) as f64;
            let x = random_f32s(*cols, &mut seed);
            let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
            let ybuf = Buffer::alloc(rows * 4).unwrap();
            let qxbuf = Buffer::alloc(*cols).unwrap();
            let qxsbuf = Buffer::alloc(*cols / 32 * 4).unwrap();
            unsafe { quantize_x8_rows(xbuf.ptr().cast(), qxbuf.ptr().cast(), qxsbuf.ptr().cast(), 1, *cols) }.unwrap();
            let make_desc = |w: *const c_void, x: *const f32, y: *mut f32, qx: *const i8, xs: *const f32, fast: bool| -> Vec<u8> {
                let mut b = Vec::new();
                if fast {
                    b.extend_from_slice(&(w as usize).to_le_bytes());
                    b.extend_from_slice(&(qx as usize).to_le_bytes());
                    b.extend_from_slice(&(xs as usize).to_le_bytes());
                    b.extend_from_slice(&(y as usize).to_le_bytes());
                } else {
                    b.extend_from_slice(&(w as usize).to_le_bytes());
                    b.extend_from_slice(&(x as usize).to_le_bytes());
                    b.extend_from_slice(&(y as usize).to_le_bytes());
                }
                b.extend_from_slice(&rb.to_le_bytes());
                b.extend_from_slice(&(*rows as i32).to_le_bytes());
                b.extend_from_slice(&(*cols as i32).to_le_bytes());
                b.extend_from_slice(&gemv_mode_of(*dtype).unwrap().to_le_bytes());
                b.extend_from_slice(&(if *cols % 256 == 0 { (*cols / 256) as i32 } else { 0 }).to_le_bytes());
                b
            };
            let cum = Buffer::upload(&[0i32, *rows as i32].iter().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            let plain_desc = Buffer::upload(&make_desc(wbuf.ptr(), xbuf.ptr().cast(), ybuf.ptr().cast(), std::ptr::null(), std::ptr::null(), false)).unwrap();
            let fast_desc = Buffer::upload(&make_desc(wbuf.ptr(), xbuf.ptr().cast(), ybuf.ptr().cast(), qxbuf.ptr().cast(), qxsbuf.ptr().cast(), true)).unwrap();
            for _ in 0..10 {
                unsafe { gemv_multi(plain_desc.ptr() as *const GemvMultiDesc, cum.ptr() as *const i32, 1, *rows) }.unwrap();
            }
            Device::synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                unsafe { gemv_multi(plain_desc.ptr() as *const GemvMultiDesc, cum.ptr() as *const i32, 1, *rows) }.unwrap();
            }
            Device::synchronize().unwrap();
            let plain_s = t0.elapsed().as_secs_f64();
            for _ in 0..10 {
                unsafe { gemv_multi_fast(fast_desc.ptr() as *const GemvMultiDescQ, cum.ptr() as *const i32, 1, *rows) }.unwrap();
            }
            Device::synchronize().unwrap();
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                unsafe { gemv_multi_fast(fast_desc.ptr() as *const GemvMultiDescQ, cum.ptr() as *const i32, 1, *rows) }.unwrap();
            }
            Device::synchronize().unwrap();
            let fast_s = t1.elapsed().as_secs_f64();
            eprintln!(
                "dtype {dtype} {rows}x{cols}: plain {:.1} GB/s | fast {:.1} GB/s",
                wbytes * iters as f64 / plain_s / 1e9,
                wbytes * iters as f64 / fast_s / 1e9
            );
        }
    }

    #[test]
    #[ignore]
    fn gemv_multi_moe_shape_bandwidth() {
        let Some(_dev) = gpu_or_skip() else { return };
        // Real MoE shapes (Qwen4): gate/up = 18 groups x 512 rows, Q4_K,
        // cols 2048, all sharing one input; down = 9 groups x 2048 rows,
        // Q6_K, cols 512, one distinct input per group. Async-cold:
        // back-to-back launches, sync once.
        let run = |dtype: i32, groups: usize, rows: usize, cols: usize, shared: bool, fast: bool| -> f64 {
            let mut seed = 0xCAFE_0000_0000_u64.wrapping_add(dtype as u64 * 97 + groups as u64);
            let rb = refcpu::row_bytes(dtype, cols).unwrap() as i64;
            let wbufs: Vec<Buffer> = (0..groups)
                .map(|_| Buffer::upload(&make_matrix(dtype, rows, cols, &mut seed)).unwrap())
                .collect();
            let xs: Vec<Vec<f32>> = if shared {
                vec![random_f32s(cols, &mut seed)]
            } else {
                (0..groups).map(|_| random_f32s(cols, &mut seed)).collect()
            };
            let xbufs: Vec<Buffer> = xs.iter().map(|x| Buffer::upload(&f32s_to_bytes(x)).unwrap()).collect();
            let ybuf = Buffer::alloc(groups * rows * 4).unwrap();
            let qxbufs: Vec<Buffer> = xbufs.iter().map(|_| Buffer::alloc(cols).unwrap()).collect();
            let qxsbufs: Vec<Buffer> = xbufs.iter().map(|_| Buffer::alloc(cols / 32 * 4).unwrap()).collect();
            for (i, xb) in xbufs.iter().enumerate() {
                unsafe { quantize_x8_rows(xb.ptr().cast(), qxbufs[i].ptr().cast(), qxsbufs[i].ptr().cast(), 1, cols) }.unwrap();
            }
            let mut desc_bytes = Vec::new();
            let mut cum: Vec<i32> = vec![0];
            for (gi, wb) in wbufs.iter().enumerate() {
                let xi = if shared { 0 } else { gi };
                let y = unsafe { (ybuf.ptr().cast::<f32>()).add(gi * rows) };
                if fast {
                    desc_bytes.extend_from_slice(&(wb.ptr() as usize).to_le_bytes());
                    desc_bytes.extend_from_slice(&(qxbufs[xi].ptr().cast::<i8>() as usize).to_le_bytes());
                    desc_bytes.extend_from_slice(&(qxsbufs[xi].ptr().cast::<f32>() as usize).to_le_bytes());
                    desc_bytes.extend_from_slice(&(y as usize).to_le_bytes());
                } else {
                    desc_bytes.extend_from_slice(&(wb.ptr() as usize).to_le_bytes());
                    desc_bytes.extend_from_slice(&(xbufs[xi].ptr().cast::<f32>() as usize).to_le_bytes());
                    desc_bytes.extend_from_slice(&(y as usize).to_le_bytes());
                }
                desc_bytes.extend_from_slice(&rb.to_le_bytes());
                desc_bytes.extend_from_slice(&(rows as i32).to_le_bytes());
                desc_bytes.extend_from_slice(&(cols as i32).to_le_bytes());
                desc_bytes.extend_from_slice(&gemv_mode_of(dtype).unwrap().to_le_bytes());
                desc_bytes.extend_from_slice(&(if cols % 256 == 0 { (cols / 256) as i32 } else { 0 }).to_le_bytes());
                cum.push(cum.last().unwrap() + rows as i32);
            }
            let desc_buf = Buffer::upload(&desc_bytes).unwrap();
            let cum_buf = Buffer::upload(&cum.iter().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            let total_rows = groups * rows;
            let wbytes = (groups * rows * rb as usize) as f64;
            let launch = |desc_buf: &Buffer| {
                if fast {
                    unsafe { gemv_multi_fast(desc_buf.ptr() as *const GemvMultiDescQ, cum_buf.ptr() as *const i32, groups, total_rows) }
                } else {
                    unsafe { gemv_multi(desc_buf.ptr() as *const GemvMultiDesc, cum_buf.ptr() as *const i32, groups, total_rows) }
                }
            };
            for _ in 0..10 { launch(&desc_buf).unwrap(); }
            Device::synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..100 { launch(&desc_buf).unwrap(); }
            Device::synchronize().unwrap();
            wbytes * 100.0 / t0.elapsed().as_secs_f64() / 1e9
        };
        eprintln!("gate/up 18x512 Q4_K cols2048 shared: plain {:.1} GB/s | fast {:.1} GB/s",
            run(refcpu::Q4_K, 18, 512, 2048, true, false),
            run(refcpu::Q4_K, 18, 512, 2048, true, true));
        eprintln!("down 9x2048 Q6_K cols512 distinct: plain {:.1} GB/s | fast {:.1} GB/s",
            run(refcpu::Q6_K, 9, 2048, 512, false, false),
            run(refcpu::Q6_K, 9, 2048, 512, false, true));
        // Real down-expert dtype is Q5_K (fast path does not cover it).
        eprintln!("down 9x2048 Q5_K cols512 distinct: plain {:.1} GB/s",
            run(refcpu::Q5_K, 9, 2048, 512, false, false));
        // T-033 attribution controls: the gu/dn gap (213 vs 166) could be
        // (a) Q5_K dequant ALU cost or (b) per-row structure — dn has 2
        // blocks/row vs gu's 8, so the 5-step warp butterfly costs 4x more
        // per byte. Same-bytes swaps isolate each: Q4_K at dn's shape vs
        // Q5_K at gu's shape.
        eprintln!("ctrl Q4_K 9x2048 cols512 distinct (dn shape, q4k): {:.1} GB/s",
            run(refcpu::Q4_K, 9, 2048, 512, false, false));
        eprintln!("ctrl Q5_K 18x512 cols2048 shared (gu shape, q5k): {:.1} GB/s",
            run(refcpu::Q5_K, 18, 512, 2048, true, false));
    }

    #[test]
    #[ignore]
    fn gemv_cold_pool_bandwidth() {
        let Some(_dev) = gpu_or_skip() else { return };
        // T-033 attribution: `gemv_multi_async_cold_bandwidth` and
        // `gemv_multi_moe_shape_bandwidth` re-read the SAME weight buffers
        // 100x, so a set that fits the <=28 MiB MALL stays (partly)
        // cache-resident and the reported GB/s overstates the true DRAM
        // rate. Each shape here gets a pool of P independent weight sets
        // (pool >> MALL) carved out of one big buffer: "warm" always
        // launches set 0, "cold" cycles the pool so every launch streams
        // DRAM-cold weights. The cold number is what in-sequence decode
        // bandwidth should be compared against.
        let timed = |launch: &dyn Fn(usize), set_bytes: usize, iters: usize, pool_sets: usize| -> (f64, f64) {
            for _ in 0..10 {
                launch(0);
            }
            Device::synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                launch(0);
            }
            Device::synchronize().unwrap();
            let warm = set_bytes as f64 * iters as f64 / t0.elapsed().as_secs_f64() / 1e9;
            let t0 = std::time::Instant::now();
            for i in 0..iters {
                launch(i % pool_sets);
            }
            Device::synchronize().unwrap();
            let cold = set_bytes as f64 * iters as f64 / t0.elapsed().as_secs_f64() / 1e9;
            (warm, cold)
        };

        // gemv_multi shape: `groups` row-groups, one shared or per-group x.
        let multi = |name: &str, dtype: i32, groups: &[usize], cols: usize,
                     shared_x: bool, pool_sets: usize, iters: usize| {
            let rb = refcpu::row_bytes(dtype, cols).unwrap() as usize;
            let set_rows: usize = groups.iter().sum();
            let set_bytes = set_rows * rb;
            let mode = gemv_mode_of(dtype).unwrap();
            let n_blocks = if cols % 256 == 0 { (cols / 256) as i32 } else { 0 };
            let mut seed = 0x7E44_0000_0000_0001u64 ^ (dtype as u64) ^ (cols as u64) ^ (pool_sets as u64 * 31);
            let pool = make_matrix(dtype, set_rows * pool_sets, cols, &mut seed);
            let pool_buf = Buffer::upload(&pool).unwrap();
            let n_x = if shared_x { 1 } else { groups.len() };
            let xs: Vec<Buffer> = (0..n_x)
                .map(|_| Buffer::upload(&f32s_to_bytes(&random_f32s(cols, &mut seed))).unwrap())
                .collect();
            let ybuf = Buffer::alloc(set_rows * 4).unwrap();
            let mut desc_sets: Vec<Buffer> = Vec::with_capacity(pool_sets);
            let mut cum_sets: Vec<Buffer> = Vec::with_capacity(pool_sets);
            for p in 0..pool_sets {
                let mut desc_bytes: Vec<u8> = Vec::new();
                let mut cum: Vec<i32> = vec![0];
                for (gi, &rows) in groups.iter().enumerate() {
                    let w = unsafe {
                        (pool_buf.ptr() as *mut u8)
                            .add(p * set_bytes + (*cum.last().unwrap() as usize) * rb)
                    };
                    let x = xs[if shared_x { 0 } else { gi }].ptr().cast::<f32>();
                    let y = unsafe { (ybuf.ptr().cast::<f32>()).add(*cum.last().unwrap() as usize) };
                    desc_bytes.extend_from_slice(&(w as usize).to_le_bytes());
                    desc_bytes.extend_from_slice(&(x as usize).to_le_bytes());
                    desc_bytes.extend_from_slice(&(y as usize).to_le_bytes());
                    desc_bytes.extend_from_slice(&(rb as i64).to_le_bytes());
                    desc_bytes.extend_from_slice(&(rows as i32).to_le_bytes());
                    desc_bytes.extend_from_slice(&(cols as i32).to_le_bytes());
                    desc_bytes.extend_from_slice(&mode.to_le_bytes());
                    desc_bytes.extend_from_slice(&n_blocks.to_le_bytes());
                    cum.push(cum.last().unwrap() + rows as i32);
                }
                desc_sets.push(Buffer::upload(&desc_bytes).unwrap());
                cum_sets.push(Buffer::upload(&cum.iter().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>()).unwrap());
            }
            let launch = |p: usize| unsafe {
                gemv_multi(
                    desc_sets[p].ptr() as *const GemvMultiDesc,
                    cum_sets[p].ptr() as *const i32,
                    groups.len(),
                    set_rows,
                ).unwrap()
            };
            let (warm, cold) = timed(&launch, set_bytes, iters, pool_sets);
            eprintln!("{name}: warm {warm:.1} GB/s | cold {cold:.1} GB/s");
        };

        // Single-launch shapes through the tezllm_gemv dispatcher (split-K
        // where the in-sequence path uses it).
        let single = |name: &str, dtype: i32, rows: usize, cols: usize,
                      pool_sets: usize, iters: usize| {
            let rb = refcpu::row_bytes(dtype, cols).unwrap() as usize;
            let set_bytes = rows * rb;
            let mut seed = 0x51A6_0000_0000_0001u64 ^ (dtype as u64) ^ (rows as u64 * 131);
            let pool = make_matrix(dtype, rows * pool_sets, cols, &mut seed);
            let pool_buf = Buffer::upload(&pool).unwrap();
            let xbuf = Buffer::upload(&f32s_to_bytes(&random_f32s(cols, &mut seed))).unwrap();
            let ybuf = Buffer::alloc(rows * 4).unwrap();
            let launch = |p: usize| unsafe {
                let w = (pool_buf.ptr() as *mut u8).add(p * set_bytes);
                gemv(w as *const c_void, dtype, rows, cols,
                     xbuf.ptr().cast::<f32>(), ybuf.ptr().cast::<f32>()).unwrap()
            };
            let (warm, cold) = timed(&launch, set_bytes, iters, pool_sets);
            eprintln!("{name}: warm {warm:.1} GB/s | cold {cold:.1} GB/s");
        };

        // Qwen4 decode shapes (in-sequence GB/s from the T-032 phase timing).
        multi("moe gu  18x512    Q4_K 2048 shared-x (in-seq 122)", refcpu::Q4_K, &[512; 18], 2048, true, 16, 192);
        multi("moe dn   9x2048   Q5_K  512 distinct-x (in-seq 89)", refcpu::Q5_K, &[2048; 9], 512, false, 24, 312);
        multi("ssm qkvz 12288+64 Q8_0 2048 shared-x (in-seq ~150)", refcpu::Q8_0, &[12288, 64], 2048, true, 8, 72);
        multi("attn qkv 8192+512+512 Q8_0 2048 shared-x", refcpu::Q8_0, &[8192, 512, 512], 2048, true, 8, 96);
        single("ssm out 2048x4096 Q8_0 warp (in-seq ~150)", refcpu::Q8_0, 2048, 4096, 16, 224);
        single("hc down  260x8192 Q8_0 splitk", refcpu::Q8_0, 260, 8192, 64, 896);
        single("hc up   8192x256  Q8_0 (in-seq uses the fused-silu variant)", refcpu::Q8_0, 8192, 256, 64, 896);
        single("router   256x2048 F32 splitk (in-seq 69)", refcpu::F32, 256, 2048, 64, 960);
        single("head  248320x2048 Q6_K splitk2 (in-seq 166; 417 MB > MALL)", refcpu::Q6_K, 248320, 2048, 1, 8);
    }

    /// One shape's pool of independent weight sets for cold-bandwidth tests:
    /// `descs[p]`/`cums[p]` point `launch(p)` at set `p` of the pool.
    struct ColdPool {
        _pool: Buffer,
        _xs: Vec<Buffer>,
        _y: Buffer,
        descs: Vec<Buffer>,
        cums: Vec<Buffer>,
        set_bytes: usize,
        n_groups: usize,
        total_rows: usize,
        n_sets: usize,
    }

    impl ColdPool {
        fn new(dtype: i32, groups: &[usize], cols: usize, shared_x: bool, pool_sets: usize, tag: u64) -> ColdPool {
            let rb = refcpu::row_bytes(dtype, cols).unwrap() as usize;
            let set_rows: usize = groups.iter().sum();
            let set_bytes = set_rows * rb;
            let mode = gemv_mode_of(dtype).unwrap();
            let n_blocks = if cols % 256 == 0 { (cols / 256) as i32 } else { 0 };
            let mut seed = 0x9011_0000_0000_0001u64 ^ (dtype as u64) ^ (tag << 32) ^ (pool_sets as u64 * 7919);
            let pool = make_matrix(dtype, set_rows * pool_sets, cols, &mut seed);
            let pool = Buffer::upload(&pool).unwrap();
            let n_x = if shared_x { 1 } else { groups.len() };
            let xs: Vec<Buffer> = (0..n_x)
                .map(|_| Buffer::upload(&f32s_to_bytes(&random_f32s(cols, &mut seed))).unwrap())
                .collect();
            let y = Buffer::alloc(set_rows * 4).unwrap();
            let mut descs = Vec::with_capacity(pool_sets);
            let mut cums = Vec::with_capacity(pool_sets);
            for p in 0..pool_sets {
                let mut db: Vec<u8> = Vec::new();
                let mut cum: Vec<i32> = vec![0];
                for (gi, &rows) in groups.iter().enumerate() {
                    let w = unsafe {
                        (pool.ptr() as *mut u8)
                            .add(p * set_bytes + (*cum.last().unwrap() as usize) * rb)
                    };
                    let x = xs[if shared_x { 0 } else { gi }].ptr().cast::<f32>();
                    let y = unsafe { (y.ptr().cast::<f32>()).add(*cum.last().unwrap() as usize) };
                    db.extend_from_slice(&(w as usize).to_le_bytes());
                    db.extend_from_slice(&(x as usize).to_le_bytes());
                    db.extend_from_slice(&(y as usize).to_le_bytes());
                    db.extend_from_slice(&(rb as i64).to_le_bytes());
                    db.extend_from_slice(&(rows as i32).to_le_bytes());
                    db.extend_from_slice(&(cols as i32).to_le_bytes());
                    db.extend_from_slice(&mode.to_le_bytes());
                    db.extend_from_slice(&n_blocks.to_le_bytes());
                    cum.push(cum.last().unwrap() + rows as i32);
                }
                descs.push(Buffer::upload(&db).unwrap());
                cums.push(Buffer::upload(&cum.iter().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>()).unwrap());
            }
            ColdPool {
                _pool: pool, _xs: xs, _y: y, descs, cums,
                set_bytes, n_groups: groups.len(), total_rows: set_rows, n_sets: pool_sets,
            }
        }

        fn launch(&self, p: usize) {
            unsafe {
                gemv_multi(
                    self.descs[p].ptr() as *const GemvMultiDesc,
                    self.cums[p].ptr() as *const i32,
                    self.n_groups,
                    self.total_rows,
                )
                .unwrap()
            }
        }
    }

    #[test]
    #[ignore]
    fn gemv_cold_pool_pollution() {
        let Some(_dev) = gpu_or_skip() else { return };
        // T-033 attribution: in-sequence GEMVs run at 0.72-0.87x the
        // cold-pool rate (gu 122 vs 159, dn 89 vs 124, ssm ~150 vs 197-212,
        // head 166 vs 190). Candidate cause: in-sequence, MALL is full of
        // dirty lines (activations, SSM state, KV updates) written by the
        // interleaved small kernels; streaming cold weights evicts them, so
        // weight misses also trigger writebacks (extra DRAM write traffic +
        // latency). The cold-pool test streams read-only (clean) weights
        // into an otherwise-empty MALL. Simulate the pollution: async-memset
        // an 8 MiB filler between launches, and time the GEMV itself with
        // event pairs (the memset's own GPU time must not count).
        let filler = vec![0u8; 8 << 20];
        let filler_buf = Buffer::upload(&filler).unwrap();

        // Event-pair timing of `iters` launches, optionally polluted.
        let measure = |pool: &ColdPool, iters: usize, pollute: bool| -> f64 {
            for i in 0..10 {
                pool.launch(i % pool.n_sets);
            }
            Device::synchronize().unwrap();
            let starts: Vec<Event> = (0..iters).map(|_| Event::new().unwrap()).collect();
            let ends: Vec<Event> = (0..iters).map(|_| Event::new().unwrap()).collect();
            let t0 = std::time::Instant::now();
            for i in 0..iters {
                if pollute {
                    check(unsafe {
                        hipMemsetAsync(filler_buf.ptr(), 0, filler.len(), current_stream())
                    })
                    .unwrap();
                }
                starts[i].record().unwrap();
                pool.launch(i % pool.n_sets);
                ends[i].record().unwrap();
            }
            Device::synchronize().unwrap();
            let wall = t0.elapsed().as_secs_f64();
            let gpu: f64 = (0..iters)
                .map(|i| ends[i].elapsed_ms_since(&starts[i]).unwrap() as f64 / 1e3)
                .sum();
            eprintln!(
                "  [{} iters, wall {:.1} ms, kernel gpu {:.1} ms, per-launch {:.1} us]",
                iters,
                wall * 1e3,
                gpu * 1e3,
                gpu * 1e6 / iters as f64
            );
            pool.set_bytes as f64 * iters as f64 / gpu / 1e9
        };

        let gu = ColdPool::new(refcpu::Q4_K, &[512; 18], 2048, true, 16, 1);
        let dn = ColdPool::new(refcpu::Q5_K, &[2048; 9], 512, false, 24, 2);
        let qkvz = ColdPool::new(refcpu::Q8_0, &[12288, 64], 2048, true, 8, 3);

        eprintln!("gu 18x512 Q4_K cols2048 (in-seq 122 GB/s):");
        let gu_c = measure(&gu, 256, false);
        eprintln!("  clean    {gu_c:.1} GB/s");
        let gu_p = measure(&gu, 256, true);
        eprintln!("  polluted {gu_p:.1} GB/s");
        eprintln!("dn 9x2048 Q5_K cols512 (in-seq 89 GB/s):");
        let dn_c = measure(&dn, 384, false);
        eprintln!("  clean    {dn_c:.1} GB/s");
        let dn_p = measure(&dn, 384, true);
        eprintln!("  polluted {dn_p:.1} GB/s");
        eprintln!("qkvz 12288+64 Q8_0 cols2048 (in-seq ~150 GB/s):");
        let q_c = measure(&qkvz, 96, false);
        eprintln!("  clean    {q_c:.1} GB/s");
        let q_p = measure(&qkvz, 96, true);
        eprintln!("  polluted {q_p:.1} GB/s");

        // Kernel mixing: the MoE phase alternates gu (10.6 MB) and dn
        // (6.5 MB) launches with small kernels between them. Does the mix
        // itself cost bandwidth (DRAM row/bank locality, MALL thrash)?
        let n = 96;
        for _ in 0..5 {
            gu.launch(0);
            dn.launch(0);
        }
        Device::synchronize().unwrap();
        let t0 = std::time::Instant::now();
        for i in 0..n {
            gu.launch(i % 16);
            dn.launch(i % 24);
        }
        Device::synchronize().unwrap();
        let dt = t0.elapsed().as_secs_f64();
        let solo =
            gu.set_bytes as f64 * n as f64 / (gu_c * 1e9) + dn.set_bytes as f64 * n as f64 / (dn_c * 1e9);
        eprintln!(
            "moe mix gu+dn interleaved x{n}: actual {:.3} s vs solo-sum {:.3} s ({:.1} GB/s combined vs clean-pool ceiling)",
            dt,
            solo,
            (gu.set_bytes + dn.set_bytes) as f64 * n as f64 / dt / 1e9
        );
    }

    #[test]
    #[ignore]
    fn gemv_cold_pool_scatter() {
        let Some(_dev) = gpu_or_skip() else { return };
        // T-033: in-seq GEMVs run at a uniform ~0.85x of cold-pool rates.
        // Candidate: in-seq, each launch reads scattered expert chunks
        // across ~300 MB (the router picks 8 of 256 experts per token),
        // while the cold-pool test walks contiguous sets laid out linearly
        // (near-sequential macro stream). Simulate both: gu-like Q4_K shape
        // with 16 routed groups, (a) contiguous 16-set pool, (b) 16 random
        // expert slots inside one 151 MB tensor, cycled over 32 random
        // configs. Also measures the REAL in-seq hc-up kernel
        // (gemv_q8_0_silu, fused silu) cold — the earlier cold number used
        // the plain gemv, a different kernel.
        let timed = |launch: &dyn Fn(usize), set_bytes: usize, iters: usize, pool_sets: usize| -> f64 {
            for i in 0..10 {
                launch(i % pool_sets);
            }
            Device::synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for i in 0..iters {
                launch(i % pool_sets);
            }
            Device::synchronize().unwrap();
            set_bytes as f64 * iters as f64 / t0.elapsed().as_secs_f64() / 1e9
        };

        // --- gu-like: 16 groups x 512 rows, Q4_K cols 2048 (1152 B/row)
        let rb = 1152usize;
        let grp_rows = 512usize;
        let n_grp = 16usize;
        let set_rows = n_grp * grp_rows;
        let set_bytes = set_rows * rb;
        let mode = gemv_mode_of(refcpu::Q4_K).unwrap();
        let n_blocks = (2048 / 256) as i32;

        let mut seed = 0x5C47_0000_0000_0001u64;
        let xbuf = Buffer::upload(&f32s_to_bytes(&random_f32s(2048, &mut seed))).unwrap();
        let ybuf = Buffer::alloc(set_rows * 4).unwrap();

        // Upload a batch of descriptors (one group per weight pointer).
        let mk = |ws: Vec<*const c_void>| -> (Buffer, Buffer) {
            let descs: Vec<GemvMultiDesc> = ws
                .into_iter()
                .enumerate()
                .map(|(gi, w)| GemvMultiDesc {
                    w,
                    x: xbuf.ptr().cast::<f32>(),
                    y: unsafe { (ybuf.ptr() as *mut f32).add(gi * grp_rows) },
                    row_bytes: rb as i64,
                    rows: grp_rows as i32,
                    cols: 2048,
                    mode,
                    n_blocks,
                })
                .collect();
            let cum: Vec<i32> = (0..=n_grp).map(|g| (g * grp_rows) as i32).collect();
            let desc_bytes =
                unsafe { std::slice::from_raw_parts(descs.as_ptr() as *const u8, descs.len() * 48) };
            (
                Buffer::upload(desc_bytes).unwrap(),
                Buffer::upload(&cum.iter().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>()).unwrap(),
            )
        };

        // (a) contiguous: 16 sets, one big buffer, sets laid out linearly.
        let pool_a = make_matrix(refcpu::Q4_K, set_rows * 16, 2048, &mut seed);
        let pool_a = Buffer::upload(&pool_a).unwrap();
        let mut descs_a = Vec::new();
        let mut cums_a = Vec::new();
        for p in 0..16 {
            let base = unsafe { (pool_a.ptr() as *mut u8).add(p * set_bytes) };
            let ws: Vec<*const c_void> = (0..n_grp)
                .map(|gi| unsafe { (base as *const c_void).add(gi * grp_rows * rb) })
                .collect();
            let (d, c) = mk(ws);
            descs_a.push(d);
            cums_a.push(c);
        }
        let launch_a = |p: usize| unsafe {
            gemv_multi(
                descs_a[p].ptr() as *const GemvMultiDesc,
                cums_a[p].ptr() as *const i32,
                n_grp,
                set_rows,
            )
            .unwrap()
        };
        let contig = timed(&launch_a, set_bytes, 512, 16);

        // (b) scattered: one 151 MB tensor of 256 expert slots (512 rows
        // each); 32 configs of 16 random distinct slots.
        let slots = 256usize;
        let big = make_matrix(refcpu::Q4_K, slots * grp_rows, 2048, &mut seed);
        let big = Buffer::upload(&big).unwrap();
        let mut descs_b = Vec::new();
        let mut cums_b = Vec::new();
        for _cfg in 0..32 {
            let mut picked: Vec<usize> = (0..slots).collect();
            // partial Fisher-Yates for 16 distinct slots
            for i in 0..n_grp {
                let j = i + (xorshift(&mut seed) as usize) % (slots - i);
                picked.swap(i, j);
            }
            picked.truncate(n_grp);
            let ws: Vec<*const c_void> = picked
                .iter()
                .map(|&s| unsafe { (big.ptr() as *mut u8).add(s * grp_rows * rb) } as *const c_void)
                .collect();
            let (d, c) = mk(ws);
            descs_b.push(d);
            cums_b.push(c);
        }
        let launch_b = |p: usize| unsafe {
            gemv_multi(
                descs_b[p].ptr() as *const GemvMultiDesc,
                cums_b[p].ptr() as *const i32,
                n_grp,
                set_rows,
            )
            .unwrap()
        };
        let scat = timed(&launch_b, set_bytes, 512, 32);
        eprintln!(
            "gu-like 16x512 Q4_K cols2048: contiguous-set {contig:.1} GB/s | scattered-expert {scat:.1} GB/s"
        );

        // --- hc up: the real in-seq kernel (gemv_q8_0_silu), 8192x256 Q8_0.
        let rows = 8192usize;
        let cols = 256usize;
        let rbu = refcpu::row_bytes(refcpu::Q8_0, cols).unwrap() as usize;
        let set_bytes_u = rows * rbu;
        let pool_u = make_matrix(refcpu::Q8_0, rows * 64, cols, &mut seed);
        let pool_u = Buffer::upload(&pool_u).unwrap();
        let xu = Buffer::upload(&f32s_to_bytes(&random_f32s(cols, &mut seed))).unwrap();
        let yu = Buffer::alloc(rows * 4).unwrap();
        let launch_u = |p: usize| unsafe {
            gemv_q8_0_silu(
                (pool_u.ptr() as *mut u8).add(p * set_bytes_u) as *const c_void,
                rows,
                cols,
                xu.ptr().cast::<f32>(),
                yu.ptr().cast::<f32>(),
                0.25,
            )
            .unwrap()
        };
        let hu = timed(&launch_u, set_bytes_u, 896, 64);
        eprintln!("hc up gemv_q8_0_silu 8192x256 Q8_0 (in-seq 90 GB/s): cold {hu:.1} GB/s");
    }

    #[test]
    #[ignore]
    fn gemv_cold_pool_mixed() {
        let Some(_dev) = gpu_or_skip() else { return };
        // T-033: exact in-sequence launch composition replica, cold.
        // In-seq gu = 16 Q4_K routed groups (512 rows, cols 2048) + 2 Q8_0
        // shared groups (512 rows, cols 2048), shared x; dn = 8 Q5_K routed
        // groups (2048 rows, cols 512) + 1 Q8_0 shared group, per-group x.
        // Earlier cold tests used single-dtype groups — if the mixed launch
        // is the slower one, the in-seq "gap" is composition, not context.
        let timed = |launch: &dyn Fn(usize), set_bytes: usize, iters: usize, pool_sets: usize| -> f64 {
            for i in 0..10 {
                launch(i % pool_sets);
            }
            Device::synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for i in 0..iters {
                launch(i % pool_sets);
            }
            Device::synchronize().unwrap();
            set_bytes as f64 * iters as f64 / t0.elapsed().as_secs_f64() / 1e9
        };

        let mut seed = 0x4D49_0000_0000_0001u64;

        // --- gu replica: 16 Q4_K + 2 Q8_0, shared x (cols 2048)
        {
            let rb4 = refcpu::row_bytes(refcpu::Q4_K, 2048).unwrap() as usize; // 1152
            let rb8 = refcpu::row_bytes(refcpu::Q8_0, 2048).unwrap() as usize; // 2176
            let rows = 512usize;
            let n_routed = 16usize;
            let set_rows = n_routed * rows + 2 * rows;
            let set_bytes = n_routed * rows * rb4 + 2 * rows * rb8;
            let mode4 = gemv_mode_of(refcpu::Q4_K).unwrap();
            let mode8 = gemv_mode_of(refcpu::Q8_0).unwrap();
            // routed pool: 16 sets x 16 groups x 512 rows Q4_K
            let pool = make_matrix(refcpu::Q4_K, n_routed * rows * 16, 2048, &mut seed);
            let pool = Buffer::upload(&pool).unwrap();
            // shared expert weights: fixed Q8_0 gate/up (like in-seq)
            let shg = Buffer::upload(&make_matrix(refcpu::Q8_0, rows, 2048, &mut seed)).unwrap();
            let shu = Buffer::upload(&make_matrix(refcpu::Q8_0, rows, 2048, &mut seed)).unwrap();
            let x = Buffer::upload(&f32s_to_bytes(&random_f32s(2048, &mut seed))).unwrap();
            let y = Buffer::alloc(set_rows * 4).unwrap();
            let mut descs = Vec::new();
            let mut cums = Vec::new();
            for p in 0..16 {
                let base = unsafe { (pool.ptr() as *mut u8).add(p * n_routed * rows * rb4) };
                let mut db: Vec<GemvMultiDesc> = Vec::new();
                let mut cum: Vec<i32> = vec![0];
                for gi in 0..n_routed {
                    let w = unsafe { (base as *const c_void).add(gi * rows * rb4) };
                    db.push(GemvMultiDesc {
                        w,
                        x: x.ptr().cast::<f32>(),
                        y: unsafe { (y.ptr() as *mut f32).add(cum[cum.len() - 1] as usize) },
                        row_bytes: rb4 as i64,
                        rows: rows as i32,
                        cols: 2048,
                        mode: mode4,
                        n_blocks: 8,
                    });
                    cum.push(cum[cum.len() - 1] + rows as i32);
                }
                for (si, sh) in [shg.ptr(), shu.ptr()].iter().enumerate() {
                    db.push(GemvMultiDesc {
                        w: *sh,
                        x: x.ptr().cast::<f32>(),
                        y: unsafe { (y.ptr() as *mut f32).add(cum[cum.len() - 1] as usize) },
                        row_bytes: rb8 as i64,
                        rows: rows as i32,
                        cols: 2048,
                        mode: mode8,
                        n_blocks: 0,
                    });
                    let _ = si;
                    cum.push(cum[cum.len() - 1] + rows as i32);
                }
                descs.push(Buffer::upload(&unsafe {
                    std::slice::from_raw_parts(db.as_ptr() as *const u8, db.len() * 48)
                })
                .unwrap());
                cums.push(Buffer::upload(&cum.iter().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>()).unwrap());
            }
            let launch = |p: usize| unsafe {
                gemv_multi(
                    descs[p].ptr() as *const GemvMultiDesc,
                    cums[p].ptr() as *const i32,
                    18,
                    set_rows,
                )
                .unwrap()
            };
            let g = timed(&launch, set_bytes, 512, 16);
            eprintln!("gu replica 16 Q4_K + 2 Q8_0 (in-seq 135 GB/s): cold {g:.1} GB/s");
        }

        // --- dn replica: 8 Q5_K + 1 Q8_0, per-group x (cols 512)
        {
            let rb5 = refcpu::row_bytes(refcpu::Q5_K, 512).unwrap() as usize; // 352
            let rb8 = refcpu::row_bytes(refcpu::Q8_0, 512).unwrap() as usize; // 544
            let rows = 2048usize;
            let n_routed = 8usize;
            let set_rows = n_routed * rows + rows;
            let set_bytes = n_routed * rows * rb5 + rows * rb8;
            let mode5 = gemv_mode_of(refcpu::Q5_K).unwrap();
            let mode8 = gemv_mode_of(refcpu::Q8_0).unwrap();
            let pool = make_matrix(refcpu::Q5_K, n_routed * rows * 24, 512, &mut seed);
            let pool = Buffer::upload(&pool).unwrap();
            let shd = Buffer::upload(&make_matrix(refcpu::Q8_0, rows, 512, &mut seed)).unwrap();
            let xs: Vec<Buffer> = (0..n_routed + 1)
                .map(|_| Buffer::upload(&f32s_to_bytes(&random_f32s(512, &mut seed))).unwrap())
                .collect();
            let y = Buffer::alloc(set_rows * 4).unwrap();
            let mut descs = Vec::new();
            let mut cums = Vec::new();
            for p in 0..24 {
                let base = unsafe { (pool.ptr() as *mut u8).add(p * n_routed * rows * rb5) };
                let mut db: Vec<GemvMultiDesc> = Vec::new();
                let mut cum: Vec<i32> = vec![0];
                for gi in 0..n_routed {
                    let w = unsafe { (base as *const c_void).add(gi * rows * rb5) };
                    db.push(GemvMultiDesc {
                        w,
                        x: xs[gi].ptr().cast::<f32>(),
                        y: unsafe { (y.ptr() as *mut f32).add(cum[cum.len() - 1] as usize) },
                        row_bytes: rb5 as i64,
                        rows: rows as i32,
                        cols: 512,
                        mode: mode5,
                        n_blocks: 2,
                    });
                    cum.push(cum[cum.len() - 1] + rows as i32);
                }
                db.push(GemvMultiDesc {
                    w: shd.ptr(),
                    x: xs[n_routed].ptr().cast::<f32>(),
                    y: unsafe { (y.ptr() as *mut f32).add(cum[cum.len() - 1] as usize) },
                    row_bytes: rb8 as i64,
                    rows: rows as i32,
                    cols: 512,
                    mode: mode8,
                    n_blocks: 0,
                });
                cum.push(cum[cum.len() - 1] + rows as i32);
                descs.push(Buffer::upload(&unsafe {
                    std::slice::from_raw_parts(db.as_ptr() as *const u8, db.len() * 48)
                })
                .unwrap());
                cums.push(Buffer::upload(&cum.iter().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>()).unwrap());
            }
            let launch = |p: usize| unsafe {
                gemv_multi(
                    descs[p].ptr() as *const GemvMultiDesc,
                    cums[p].ptr() as *const i32,
                    9,
                    set_rows,
                )
                .unwrap()
            };
            let d = timed(&launch, set_bytes, 384, 24);
            eprintln!("dn replica 8 Q5_K + 1 Q8_0 (in-seq 96 GB/s): cold {d:.1} GB/s");
        }
    }

    #[test]
    #[ignore]
    fn gemv_multi_fast_q4k_cols4096_debug() {
        let Some(_dev) = gpu_or_skip() else { return };
        for rows in [8usize, 37, 40] {
            let cols = 4096usize;
            let mut seed = 0xDEB0_4096_1234_5678_u64;
            let bytes = make_matrix(refcpu::Q4_K, rows, cols, &mut seed);
            let wbuf = Buffer::upload(&bytes).unwrap();
            let x = random_f32s(cols, &mut seed);
            let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
            let y = Buffer::alloc(rows * 4).unwrap();
            let qx = Buffer::alloc(cols).unwrap();
            let qxs = Buffer::alloc(cols / 32 * 4).unwrap();
            unsafe { quantize_x8_rows(xbuf.ptr().cast(), qx.ptr().cast(), qxs.ptr().cast(), 1, cols) }.unwrap();
            let rb = refcpu::row_bytes(refcpu::Q4_K, cols).unwrap() as i64;
            let desc = GemvMultiDescQ {
                w: wbuf.ptr(), qx: qx.ptr().cast(), xs: qxs.ptr().cast(), y: y.ptr().cast(),
                row_bytes: rb, rows: rows as i32, cols: cols as i32,
                mode: gemv_mode_of(refcpu::Q4_K).unwrap(), n_blocks: (cols / 256) as i32,
            };
            let mut db = Vec::new();
            db.extend_from_slice(&(desc.w as usize).to_le_bytes());
            db.extend_from_slice(&(desc.qx as usize).to_le_bytes());
            db.extend_from_slice(&(desc.xs as usize).to_le_bytes());
            db.extend_from_slice(&(desc.y as usize).to_le_bytes());
            db.extend_from_slice(&desc.row_bytes.to_le_bytes());
            db.extend_from_slice(&desc.rows.to_le_bytes());
            db.extend_from_slice(&desc.cols.to_le_bytes());
            db.extend_from_slice(&desc.mode.to_le_bytes());
            db.extend_from_slice(&desc.n_blocks.to_le_bytes());
            let desc_buf = Buffer::upload(&db).unwrap();
            let cum_buf = Buffer::upload(&[0i32, rows as i32].iter().flat_map(|c| c.to_le_bytes()).collect::<Vec<u8>>()).unwrap();
            unsafe { gemv_multi_fast(desc_buf.ptr() as *const GemvMultiDescQ, cum_buf.ptr() as *const i32, 1, rows) }.unwrap();
            Device::synchronize().unwrap();
            let got = bytes_to_f32s(&y.download().unwrap());
            let cpu = refcpu::gemv(&bytes, refcpu::Q4_K, rows, cols, &x);
            let mut worst = 0.0f32;
            for i in 0..rows {
                worst = worst.max((got[i] - cpu[i]).abs() / (1.0 + cpu[i].abs()));
            }
            eprintln!("rows {rows}: worst rel diff {worst}");
        }
    }

    #[test]
    #[ignore]
    fn gemv_multi_fast_matches_cpu_reference() {
        let Some(_dev) = gpu_or_skip() else { return };
        // Fast batched GEMV (T-021) over pre-quantized inputs, two groups
        // sharing one input and one with its own.
        let cols = 512usize;
        let mut seed = 0xF00D_BA11_2233_4455_u64;
        let x0 = random_f32s(cols, &mut seed);
        let x1 = random_f32s(cols, &mut seed);
        let mut descs: Vec<GemvMultiDescQ> = Vec::new();
        let mut row_cum: Vec<i32> = vec![0];
        let mut expected: Vec<Vec<f32>> = Vec::new();
        let mut bufs: Vec<Buffer> = Vec::new();
        for (dtype, rows, x) in [(refcpu::Q4_K, 32usize, &x0), (refcpu::Q6_K, 17, &x0), (refcpu::Q8_0, 23, &x1)] {
            let bytes = make_matrix(dtype, rows, cols, &mut seed);
            expected.push(refcpu::gemv(&bytes, dtype, rows, cols, x));
            let w = Buffer::upload(&bytes).unwrap();
            let xb = Buffer::upload(&f32s_to_bytes(x)).unwrap();
            let yb = Buffer::alloc(rows * 4).unwrap();
            let qxb = Buffer::alloc(cols).unwrap();
            let qxsb = Buffer::alloc(cols / 32 * 4).unwrap();
            unsafe {
                quantize_x8_rows(xb.ptr().cast(), qxb.ptr().cast(), qxsb.ptr().cast(), 1, cols)
            }
            .unwrap();
            let rb = refcpu::row_bytes(dtype, cols).unwrap() as i64;
            descs.push(GemvMultiDescQ {
                w: w.ptr(),
                qx: qxb.ptr().cast(),
                xs: qxsb.ptr().cast(),
                y: yb.ptr().cast(),
                row_bytes: rb,
                rows: rows as i32,
                cols: cols as i32,
                mode: gemv_mode_of(dtype).unwrap(),
                n_blocks: if cols % 256 == 0 { (cols / 256) as i32 } else { 0 },
            });
            row_cum.push(row_cum.last().unwrap() + rows as i32);
            bufs.push(w);
            bufs.push(xb);
            bufs.push(yb);
            bufs.push(qxb);
            bufs.push(qxsb);
        }
        let desc_buf = Buffer::upload(&{
            let mut b = Vec::new();
            for d in &descs {
                b.extend_from_slice(&{
                    let mut v = Vec::new();
                    v.extend_from_slice(&(d.w as usize).to_le_bytes());
                    v.extend_from_slice(&(d.qx as usize).to_le_bytes());
                    v.extend_from_slice(&(d.xs as usize).to_le_bytes());
                    v.extend_from_slice(&(d.y as usize).to_le_bytes());
                    v.extend_from_slice(&d.row_bytes.to_le_bytes());
                    v.extend_from_slice(&d.rows.to_le_bytes());
                    v.extend_from_slice(&d.cols.to_le_bytes());
                    v.extend_from_slice(&d.mode.to_le_bytes());
                    v.extend_from_slice(&d.n_blocks.to_le_bytes());
                    v
                });
            }
            b
        }).unwrap();
        let cum_buf = Buffer::upload(&{
            let mut b = Vec::new();
            for c in &row_cum {
                b.extend_from_slice(&c.to_le_bytes());
            }
            b
        }).unwrap();
        let total_rows: usize = *row_cum.last().unwrap() as usize;
        unsafe {
            gemv_multi_fast(desc_buf.ptr() as *const GemvMultiDescQ, cum_buf.ptr() as *const i32, descs.len(), total_rows)
        }
        .unwrap();
        Device::synchronize().unwrap();
        let mut se = 0.0f64;
        let mut sr = 0.0f64;
        let mut n_out = 0usize;
        for (gi, d) in descs.iter().enumerate() {
            // The desc y buffers were allocated in `bufs` order
            // (w, x, y, qx, qxs per group).
            let y = bytes_to_f32s(&bufs[gi * 5 + 2].download().unwrap());
            for (g, e) in y.iter().zip(expected[gi].iter()) {
                se += ((*g - *e) as f64).powi(2);
                sr += (*e as f64).powi(2);
                n_out += 1;
            }
        }
        let rms_err = (se / n_out as f64).sqrt();
        let rms_ref = (sr / n_out as f64).sqrt();
        assert!(
            rms_err < 0.02 * (1.0 + rms_ref),
            "rms error {rms_err} vs rms reference {rms_ref}"
        );
    }

    #[test]
    #[ignore]
    fn gemv_multi_matches_cpu_reference() {
        let Some(_dev) = gpu_or_skip() else { return };

        let cols = 512usize; // %128 and %256 → exercises both fast paths
        let mut seed = 0xDEAD_BEEF_CAFE_1234_u64;

        // Four groups of mixed dtype, batched into ONE launch. Q8_0 + Q4_K +
        // Q5_K hit the warp fast paths; BF16 hits the generic dequant path.
        let groups: [(i32, usize); 4] = [
            (refcpu::Q8_0, 64),
            (refcpu::Q4_K, 32),
            (refcpu::Q5_K, 16),
            (refcpu::BF16, 8),
        ];

        // Per-group weights, inputs, and expected outputs (from refcpu).
        let mut wbufs = Vec::new();
        let mut xs: Vec<Vec<f32>> = Vec::new();
        let mut expected: Vec<Vec<f32>> = Vec::new();
        for &(dtype, rows) in groups.iter() {
            let bytes = make_matrix(dtype, rows, cols, &mut seed);
            let x = random_f32s(cols, &mut seed);
            let exp = refcpu::gemv(&bytes, dtype, rows, cols, &x);
            wbufs.push(Buffer::upload(&bytes).unwrap());
            xs.push(x);
            expected.push(exp);
        }

        // row prefix-sum + total.
        let mut row_cum = vec![0i32];
        for &(_, rows) in groups.iter() {
            row_cum.push(row_cum.last().unwrap() + rows as i32);
        }
        let total_rows = *row_cum.last().unwrap() as usize;

        // Concatenate all inputs into one x buffer (16B-aligned group offsets).
        let mut x_all = Vec::with_capacity(cols * groups.len());
        let mut x_off = vec![0usize; groups.len()];
        for (gi, x) in xs.iter().enumerate() {
            x_off[gi] = x_all.len();
            x_all.extend_from_slice(x);
        }
        let xbuf = Buffer::upload(&f32s_to_bytes(&x_all)).unwrap();
        let ybuf = Buffer::alloc(total_rows * 4).unwrap();

        // Build the descriptor array (device pointers into xbuf/ybuf/wbufs).
        let descs: Vec<GemvMultiDesc> = groups
            .iter()
            .enumerate()
            .map(|(gi, &(dtype, rows))| {
                let mode = gemv_mode_of(dtype).expect("known dtype");
                let rb = refcpu::row_bytes(dtype, cols).unwrap() as i64;
                GemvMultiDesc {
                    w: wbufs[gi].ptr(),
                    x: unsafe { (xbuf.ptr() as *const f32).add(x_off[gi]) },
                    y: unsafe { (ybuf.ptr() as *mut f32).add(row_cum[gi] as usize) },
                    row_bytes: rb,
                    rows: rows as i32,
                    cols: cols as i32,
                    mode,
                    n_blocks: if cols % 256 == 0 && (dtype == refcpu::Q4_K || dtype == refcpu::Q6_K || dtype == refcpu::Q5_K) {
                        (cols / 256) as i32
                    } else {
                        0
                    },
                }
            })
            .collect();

        let desc_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                descs.as_ptr() as *const u8,
                descs.len() * std::mem::size_of::<GemvMultiDesc>(),
            )
        };
        let descs_buf = Buffer::upload(desc_bytes).unwrap();
        let cum_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                row_cum.as_ptr() as *const u8,
                row_cum.len() * 4,
            )
        };
        let cum_buf = Buffer::upload(cum_bytes).unwrap();

        unsafe {
            gemv_multi(
                descs_buf.ptr() as *const GemvMultiDesc,
                cum_buf.ptr() as *const i32,
                groups.len(),
                total_rows,
            )
        }
        .unwrap();
        Device::synchronize().unwrap();
        let got = bytes_to_f32s(&ybuf.download().unwrap());
        assert_eq!(got.len(), total_rows);

        // Compare each group's slice against its refcpu reference.
        for (gi, &(dtype, rows)) in groups.iter().enumerate() {
            let slice = &got[row_cum[gi] as usize..row_cum[gi + 1] as usize];
            let mut checked = 0;
            for (i, (g, e)) in slice.iter().zip(expected[gi].iter()).enumerate() {
                if !e.is_finite() {
                    continue;
                }
                let scale = e.abs().max(1.0);
                assert!(
                    (g - e).abs() < 2e-3 * scale,
                    "group {gi} dtype {dtype} row {i}: gpu {g} vs cpu {e}"
                );
                checked += 1;
            }
            assert!(checked > rows / 2, "group {gi} dtype {dtype}: too many non-finite");
        }
    }

    /// Repro for the real-model first batch: two Q8_0 groups sharing ONE input
    /// (x_off == 0 for both) at cols=2048 (the isolated test above used cols=512
    /// with a distinct x per group). Mirrors `Qwen4Weights::gemv_batch`'s
    /// shared-x dedup + persistent-buffer layout.
    #[test]
    #[ignore]
    fn gemv_multi_shared_x_cols2048() {
        let Some(_dev) = gpu_or_skip() else { return };

        let cols = 2048usize;
        let mut seed = 0x1234_5678_9ABC_DEF0_u64;
        let groups: [(i32, usize); 2] = [(refcpu::Q8_0, 256), (refcpu::Q8_0, 64)];

        // One shared input for both groups.
        let x = random_f32s(cols, &mut seed);

        // Generate each group's weights ONCE (make_matrix advances the seed).
        let mut wbufs = Vec::new();
        let mut expected: Vec<Vec<f32>> = Vec::new();
        for &(dtype, rows) in groups.iter() {
            let bytes = make_matrix(dtype, rows, cols, &mut seed);
            expected.push(refcpu::gemv(&bytes, dtype, rows, cols, &x));
            wbufs.push(Buffer::upload(&bytes).unwrap());
        }

        let mut row_cum = vec![0i32];
        for &(_, rows) in groups.iter() {
            row_cum.push(row_cum.last().unwrap() + rows as i32);
        }
        let total_rows = *row_cum.last().unwrap() as usize;

        // Shared x: single copy at offset 0; both descs point at it.
        let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
        let ybuf = Buffer::alloc(total_rows * 4).unwrap();

        let descs: Vec<GemvMultiDesc> = groups
            .iter()
            .enumerate()
            .map(|(gi, &(dtype, rows))| {
                let mode = gemv_mode_of(dtype).expect("known dtype");
                let rb = refcpu::row_bytes(dtype, cols).unwrap() as i64;
                GemvMultiDesc {
                    w: wbufs[gi].ptr(),
                    x: unsafe { (xbuf.ptr() as *const f32).add(0) },
                    y: unsafe { (ybuf.ptr() as *mut f32).add(row_cum[gi] as usize) },
                    row_bytes: rb,
                    rows: rows as i32,
                    cols: cols as i32,
                    mode,
                    n_blocks: 0,
                }
            })
            .collect();

        let desc_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                descs.as_ptr() as *const u8,
                descs.len() * std::mem::size_of::<GemvMultiDesc>(),
            )
        };
        let descs_buf = Buffer::upload(desc_bytes).unwrap();
        let cum_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(row_cum.as_ptr() as *const u8, row_cum.len() * 4) };
        let cum_buf = Buffer::upload(cum_bytes).unwrap();

        unsafe {
            gemv_multi(
                descs_buf.ptr() as *const GemvMultiDesc,
                cum_buf.ptr() as *const i32,
                groups.len(),
                total_rows,
            )
        }
        .unwrap();
        Device::synchronize().unwrap();
        let got = bytes_to_f32s(&ybuf.download().unwrap());
        assert_eq!(got.len(), total_rows);

        for (gi, &(dtype, _)) in groups.iter().enumerate() {
            let slice = &got[row_cum[gi] as usize..row_cum[gi + 1] as usize];
            for (i, (g, e)) in slice.iter().zip(expected[gi].iter()).enumerate() {
                if !e.is_finite() {
                    continue;
                }
                let scale = e.abs().max(1.0);
                assert!(
                    (g - e).abs() < 2e-3 * scale,
                    "group {gi} dtype {dtype} row {i}: gpu {g} vs cpu {e}"
                );
            }
        }
    }

    /// Faithful repro of the real model's first batch: persistent over-allocated
    /// buffers with partial upload (like `BatchBufs`), shared x, two Q8_0 groups
    /// `[12288, 2048]` + `[64, 2048]` (total_rows=12352). Checks the launch does
    /// not fault at the real row count (correctness is covered by the small test
    /// above; this one targets a row-count / buffer-size dependent fault).
    #[test]
    #[ignore]
    fn gemv_multi_large_rows_no_fault() {
        let Some(_dev) = gpu_or_skip() else { return };

        let cols = 2048usize;
        let mut seed = 0xCAFE_F00D_1234_5678_u64;
        let x = random_f32s(cols, &mut seed);

        // Large group (qkvz-like) + small group (ba-like).
        let big = make_matrix(refcpu::Q8_0, 12288, cols, &mut seed);
        let small = make_matrix(refcpu::Q8_0, 64, cols, &mut seed);
        let w_big = Buffer::upload(&big).unwrap();
        let w_small = Buffer::upload(&small).unwrap();

        let total_rows = 12288 + 64;
        let row_cum = [0i32, 12288, 12352];

        // Persistent-style over-allocated buffers with PARTIAL upload.
        let xbuf = Buffer::alloc(16384 * 4).unwrap();
        xbuf.copy_from_host(&f32s_to_bytes(&x)).unwrap();
        let ybuf = Buffer::alloc(32768 * 4).unwrap();
        let descs_buf = Buffer::alloc(32 * std::mem::size_of::<GemvMultiDesc>()).unwrap();
        let cum_buf = Buffer::alloc(33 * 4).unwrap();

        let descs = [
            GemvMultiDesc {
                w: w_big.ptr(),
                x: unsafe { (xbuf.ptr() as *const f32).add(0) },
                y: unsafe { (ybuf.ptr() as *mut f32).add(0) },
                row_bytes: refcpu::row_bytes(refcpu::Q8_0, cols).unwrap() as i64,
                rows: 12288,
                cols: cols as i32,
                mode: gemv_mode_of(refcpu::Q8_0).unwrap(),
                n_blocks: 0,
            },
            GemvMultiDesc {
                w: w_small.ptr(),
                x: unsafe { (xbuf.ptr() as *const f32).add(0) },
                y: unsafe { (ybuf.ptr() as *mut f32).add(12288) },
                row_bytes: refcpu::row_bytes(refcpu::Q8_0, cols).unwrap() as i64,
                rows: 64,
                cols: cols as i32,
                mode: gemv_mode_of(refcpu::Q8_0).unwrap(),
                n_blocks: 0,
            },
        ];
        let desc_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                descs.as_ptr() as *const u8,
                descs.len() * std::mem::size_of::<GemvMultiDesc>(),
            )
        };
        descs_buf.copy_from_host(desc_bytes).unwrap();
        let cum_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(row_cum.as_ptr() as *const u8, row_cum.len() * 4) };
        cum_buf.copy_from_host(cum_bytes).unwrap();

        unsafe {
            gemv_multi(
                descs_buf.ptr() as *const GemvMultiDesc,
                cum_buf.ptr() as *const i32,
                2,
                total_rows,
            )
        }
        .unwrap();
        // This synchronize is where an illegal access would surface.
        Device::synchronize().expect("gemv_multi large-rows launch faulted");
        let got = bytes_to_f32s(&ybuf.download_partial(total_rows * 4).unwrap());
        assert_eq!(got.len(), total_rows);
        let finite = got.iter().filter(|v| v.is_finite()).count();
        assert!(finite > total_rows / 2, "too many non-finite: {finite}/{total_rows}");
    }

    /// Bandwidth microbenchmark: single tuned GEMV kernels vs the batched
    /// `gemv_multi_warp_kernel`, at the shapes the Qwen4 forward actually uses.
    /// Prints effective GB/s per path (diagnostic; not a correctness gate).
    #[test]
    #[ignore]
    fn gemv_bandwidth_single_vs_multi() {
        let Some(_dev) = gpu_or_skip() else { return };
        let mut seed = 0xBEEF_1234_CAFE_5678_u64;
        let cols = 2048usize;
        let x = random_f32s(cols, &mut seed);
        let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();

        fn time_n(iters: usize, f: impl Fn(usize)) -> f64 {
            for i in 0..3 {
                f(i);
            }
            Device::synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for i in 0..iters {
                f(i);
            }
            Device::synchronize().unwrap();
            t0.elapsed().as_secs_f64() / iters as f64
        }

        // --- Q8_0 12288x2048: single fast path vs multi (1 group) ------------
        let q8 = make_matrix(refcpu::Q8_0, 12288, cols, &mut seed);
        let w_q8 = Buffer::upload(&q8).unwrap();
        let ybuf = Buffer::alloc(16384 * 4).unwrap();
        let bytes_q8 = 12288 * refcpu::row_bytes(refcpu::Q8_0, cols).unwrap();

        let t = time_n(10, |_| unsafe {
            gemv(
                w_q8.ptr(), refcpu::Q8_0, 12288, cols,
                xbuf.ptr() as *const f32, ybuf.ptr() as *mut f32,
            )
            .unwrap();
        });
        println!("[bw] single Q8_0 12288x2048: {:.3}ms  {:.0} GB/s", t * 1e3, bytes_q8 as f64 / t / 1e9);

        // multi-kernel setup shared by the batched cases
        let descs_buf = Buffer::alloc(32 * std::mem::size_of::<GemvMultiDesc>()).unwrap();
        let cum_buf = Buffer::alloc(33 * 4).unwrap();
        let mk_desc = |w: *const c_void, dtype: i32, rows: i32, y_off: i32| -> GemvMultiDesc {
            GemvMultiDesc {
                w,
                x: xbuf.ptr() as *const f32,
                y: unsafe { (ybuf.ptr() as *mut f32).add(y_off as usize) },
                row_bytes: refcpu::row_bytes(dtype, cols).unwrap() as i64,
                rows,
                cols: cols as i32,
                mode: gemv_mode_of(dtype).unwrap(),
                n_blocks: 0,
            }
        };
        let upload_descs = |descs: &[GemvMultiDesc], row_cum: &[i32]| {
            let db: &[u8] = unsafe {
                std::slice::from_raw_parts(descs.as_ptr() as *const u8, descs.len() * std::mem::size_of::<GemvMultiDesc>())
            };
            descs_buf.copy_from_host(db).unwrap();
            let cb: &[u8] = unsafe { std::slice::from_raw_parts(row_cum.as_ptr() as *const u8, row_cum.len() * 4) };
            cum_buf.copy_from_host(cb).unwrap();
        };

        let d1 = [mk_desc(w_q8.ptr(), refcpu::Q8_0, 12288, 0)];
        upload_descs(&d1, &[0, 12288]);
        let t = time_n(10, |_| unsafe {
            gemv_multi(descs_buf.ptr() as *const GemvMultiDesc, cum_buf.ptr() as *const i32, 1, 12288).unwrap();
        });
        println!("[bw] multi  Q8_0 12288x2048 (1 group):  {:.3}ms  {:.0} GB/s", t * 1e3, bytes_q8 as f64 / t / 1e9);

        // --- SSM-like: 12288 + 2048 Q8_0 sharing x ---------------------------
        let q8s = make_matrix(refcpu::Q8_0, 2048, cols, &mut seed);
        let w_q8s = Buffer::upload(&q8s).unwrap();
        let d2 = [
            mk_desc(w_q8.ptr(), refcpu::Q8_0, 12288, 0),
            mk_desc(w_q8s.ptr(), refcpu::Q8_0, 2048, 12288),
        ];
        upload_descs(&d2, &[0, 12288, 14336]);
        let bytes2 = bytes_q8 + 2048 * refcpu::row_bytes(refcpu::Q8_0, cols).unwrap();
        let t = time_n(10, |_| unsafe {
            gemv_multi(descs_buf.ptr() as *const GemvMultiDesc, cum_buf.ptr() as *const i32, 2, 14336).unwrap();
        });
        println!("[bw] multi  Q8_0 12288+2048 (SSM):      {:.3}ms  {:.0} GB/s", t * 1e3, bytes2 as f64 / t / 1e9);

        // --- MoE-like: single Q4_K 512 vs 16 groups of Q4_K 512 ---------------
        let q4 = make_matrix(refcpu::Q4_K, 512, cols, &mut seed);
        let w_q4 = Buffer::upload(&q4).unwrap();
        let rb4 = refcpu::row_bytes(refcpu::Q4_K, cols).unwrap();
        let t = time_n(10, |_| unsafe {
            gemv(w_q4.ptr(), refcpu::Q4_K, 512, cols, xbuf.ptr() as *const f32, ybuf.ptr() as *mut f32).unwrap();
        });
        println!("[bw] single Q4_K 512x2048:              {:.3}ms  {:.0} GB/s", t * 1e3, (512 * rb4) as f64 / t / 1e9);

        let mut descs16: Vec<GemvMultiDesc> = Vec::new();
        let mut cum = vec![0i32];
        let w_q4_big = Buffer::upload(&make_matrix(refcpu::Q4_K, 512 * 16, cols, &mut seed)).unwrap();
        for g in 0..16 {
            descs16.push(GemvMultiDesc {
                w: unsafe { (w_q4_big.ptr() as *mut u8).add(g * 512 * rb4) } as *const c_void,
                x: xbuf.ptr() as *const f32,
                y: unsafe { (ybuf.ptr() as *mut f32).add(g * 512) },
                row_bytes: rb4 as i64,
                rows: 512,
                cols: cols as i32,
                mode: gemv_mode_of(refcpu::Q4_K).unwrap(),
                n_blocks: if cols % 256 == 0 { (cols / 256) as i32 } else { 0 },
            });
            cum.push(cum.last().unwrap() + 512);
        }
        upload_descs(&descs16, &cum);
        let bytes16 = 16 * 512 * rb4;
        let t = time_n(10, |_| unsafe {
            gemv_multi(descs_buf.ptr() as *const GemvMultiDesc, cum_buf.ptr() as *const i32, 16, 8192).unwrap();
        });
        println!("[bw] multi  Q4_K 16x512x2048 (MoE gu):  {:.3}ms  {:.0} GB/s", t * 1e3, bytes16 as f64 / t / 1e9);
    }

    /// Host-overhead probe: the per-call costs the hybrid forward pays on every
    /// GEMV (synchronous pageable hipMemcpy, kernel launch, host Vec allocs).
    /// Diagnostic; prints microseconds per operation.
    #[test]
    #[ignore]
    fn gemv_overhead_probe() {
        let Some(_dev) = gpu_or_skip() else { return };
        let mut seed = 0x1234_5678_9ABC_DEF0_u64;

        // --- H2D: copy_from_host, pageable source ----------------------------
        for &(kb, label) in &[(8usize, "8KB"), (48, "48KB"), (256, "256KB")] {
            let src = vec![7u8; kb * 1024];
            let dst = Buffer::alloc(kb * 1024).unwrap();
            let n = 2000;
            for _ in 0..50 {
                dst.copy_from_host(&src).unwrap();
            }
            let t0 = std::time::Instant::now();
            for _ in 0..n {
                dst.copy_from_host(&src).unwrap();
            }
            println!("[ovh] H2D {label:>6} sync pageable: {:6.1} us", t0.elapsed().as_secs_f64() * 1e6 / n as f64);
        }

        // --- D2H: download_partial -------------------------------------------
        for &(kb, label) in &[(8usize, "8KB"), (48, "48KB"), (256, "256KB")] {
            let src = vec![7u8; kb * 1024];
            let buf = Buffer::upload(&src).unwrap();
            let n = 2000;
            for _ in 0..50 {
                buf.download_partial(kb * 1024).unwrap();
            }
            let t0 = std::time::Instant::now();
            for _ in 0..n {
                buf.download_partial(kb * 1024).unwrap();
            }
            println!("[ovh] D2H {label:>6} sync pageable: {:6.1} us (incl. Vec alloc)", t0.elapsed().as_secs_f64() * 1e6 / n as f64);
        }

        // --- kernel launch only (1-row Q8_0 GEMV ≈ launch + tiny work) -------
        let cols = 2048usize;
        let small = make_matrix(refcpu::Q8_0, 1, cols, &mut seed);
        let w = Buffer::upload(&small).unwrap();
        let x = random_f32s(cols, &mut seed);
        let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
        let ybuf = Buffer::alloc(4).unwrap();
        let n = 2000;
        for _ in 0..50 {
            unsafe { gemv(w.ptr(), refcpu::Q8_0, 1, cols, xbuf.ptr() as *const f32, ybuf.ptr() as *mut f32) }.unwrap();
        }
        Device::synchronize().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..n {
            unsafe { gemv(w.ptr(), refcpu::Q8_0, 1, cols, xbuf.ptr() as *const f32, ybuf.ptr() as *mut f32) }.unwrap();
        }
        Device::synchronize().unwrap();
        println!("[ovh] kernel launch (1-row Q8_0, sync-after-all): {:6.1} us", t0.elapsed().as_secs_f64() * 1e6 / n as f64);

        // --- host-side costs: Vec alloc + f32→bytes conversion ---------------
        let v = vec![1.0f32; 2048];
        let n2 = 20000;
        let t0 = std::time::Instant::now();
        for _ in 0..n2 {
            let mut out: Vec<u8> = Vec::with_capacity(2048 * 4);
            for &x in v.iter() {
                out.extend_from_slice(&x.to_le_bytes());
            }
            std::hint::black_box(out);
        }
        println!("[ovh] f32→bytes 2048 elems (alloc+convert): {:6.1} us", t0.elapsed().as_secs_f64() * 1e6 / n2 as f64);

        let t0 = std::time::Instant::now();
        for _ in 0..n2 {
            let out = vec![0u8; 48 * 1024];
            std::hint::black_box(out);
        }
        println!("[ovh] vec![0u8; 48KB] alloc:                {:6.1} us", t0.elapsed().as_secs_f64() * 1e6 / n2 as f64);

        // --- Device::synchronize alone (idle) ---------------------------------
        let n3 = 2000;
        let t0 = std::time::Instant::now();
        for _ in 0..n3 {
            Device::synchronize().unwrap();
        }
        println!("[ovh] Device::synchronize (idle):           {:6.1} us", t0.elapsed().as_secs_f64() * 1e6 / n3 as f64);
    }

    /// Does concurrent CPU load slow the GPU kernels (APU power/clock sharing)?
    /// Times the same single Q8_0 12288x2048 GEMV with 0 / 1 / 4 / 16 CPU
    /// spin threads. Diagnostic.
    #[test]
    #[ignore]
    fn gemv_bandwidth_under_cpu_load() {
        let Some(_dev) = gpu_or_skip() else { return };
        let mut seed = 0x9999_8888_7777_6666_u64;
        let cols = 2048usize;
        let q8 = make_matrix(refcpu::Q8_0, 12288, cols, &mut seed);
        let w = Buffer::upload(&q8).unwrap();
        let x = random_f32s(cols, &mut seed);
        let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
        let ybuf = Buffer::alloc(12288 * 4).unwrap();
        let bytes = 12288 * refcpu::row_bytes(refcpu::Q8_0, cols).unwrap();

        for &nthreads in &[0usize, 1, 4, 16] {
            let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let handles: Vec<_> = (0..nthreads)
                .map(|_| {
                    let stop = stop.clone();
                    std::thread::spawn(move || {
                        let mut v = 1.0000001f64;
                        while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                            for _ in 0..10000 {
                                v = v.mul_add(1.0000001, 0.5);
                            }
                            std::hint::black_box(v);
                        }
                    })
                })
                .collect();
            // warmup + timed
            for _ in 0..3 {
                unsafe { gemv(w.ptr(), refcpu::Q8_0, 12288, cols, xbuf.ptr() as *const f32, ybuf.ptr() as *mut f32) }.unwrap();
            }
            Device::synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..20 {
                unsafe { gemv(w.ptr(), refcpu::Q8_0, 12288, cols, xbuf.ptr() as *const f32, ybuf.ptr() as *mut f32) }.unwrap();
            }
            Device::synchronize().unwrap();
            let t = t0.elapsed().as_secs_f64() / 20.0;
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            for h in handles {
                h.join().unwrap();
            }
            println!("[load] cpu_threads={nthreads:>2}: {:.3}ms  {:.0} GB/s", t * 1e3, bytes as f64 / t / 1e9);
        }
    }

    /// Single-kernel GEMV bandwidth across the exact shapes the Qwen4 forward
    /// uses (rows × cols × dtype), to find where the fast path cliffs.
    #[test]
    #[ignore]
    fn gemv_single_shape_sweep() {
        let Some(_dev) = gpu_or_skip() else { return };
        let mut seed = 0x5555_AAAA_1111_2222_u64;
        let x2048 = random_f32s(2048, &mut seed);
        let x4096 = random_f32s(4096, &mut seed);
        let x8192 = random_f32s(8192, &mut seed);
        let xbuf2048 = Buffer::upload(&f32s_to_bytes(&x2048)).unwrap();
        let xbuf4096 = Buffer::upload(&f32s_to_bytes(&x4096)).unwrap();
        let xbuf8192 = Buffer::upload(&f32s_to_bytes(&x8192)).unwrap();
        let ybuf = Buffer::alloc(1 << 22).unwrap();

        let mut bench = |label: &str, dtype: i32, rows: usize, cols: usize, xbuf: &Buffer| {
            let w = Buffer::upload(&make_matrix(dtype, rows, cols, &mut seed)).unwrap();
            let bytes = rows * refcpu::row_bytes(dtype, cols).unwrap();
            for _ in 0..3 {
                unsafe { gemv(w.ptr(), dtype, rows, cols, xbuf.ptr() as *const f32, ybuf.ptr() as *mut f32) }.unwrap();
            }
            Device::synchronize().unwrap();
            let iters = if bytes > 100_000_000 { 20 } else { 200 };
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                unsafe { gemv(w.ptr(), dtype, rows, cols, xbuf.ptr() as *const f32, ybuf.ptr() as *mut f32) }.unwrap();
            }
            Device::synchronize().unwrap();
            let t = t0.elapsed().as_secs_f64() / iters as f64;
            println!(
                "[shape] {label:<28} {rows:>7}x{cols:<5} dtype{dtype:<2} {:.3}ms  {:.0} GB/s",
                t * 1e3,
                bytes as f64 / t / 1e9
            );
        };

        // Q8_0 (dtype 8): ssm_out (2048x4096), hc shapes, attn out
        bench("ssm_out Q8_0", 8, 2048, 4096, &xbuf4096);
        bench("hc_up Q8_0", 8, 8192, 256, &xbuf2048); // 256-col row is 8 blocks? cols=256
        bench("hc_dn Q8_0", 8, 260, 8192, &xbuf8192); // cols=8192 needs x of 8192
        bench("ssm_batch1 Q8_0", 8, 12288, 2048, &xbuf2048);
        bench("ssm_batch2 Q8_0", 8, 2048, 2048, &xbuf2048);
        // Q6_K (14) / Q5_K (13) / Q4_K (12)
        bench("head Q6_K", 14, 248320, 2048, &xbuf2048);
        bench("moe_dn Q5_K", 13, 2048, 512, &xbuf2048);
        bench("moe_gu Q4_K", 12, 512, 2048, &xbuf2048);
    }

    /// Per-launch wall time with a CPU busy-wait gap between launches, to
    /// measure GPU wake-up latency after idle (the hybrid forward idles the
    /// GPU during host-side logic between every GEMV). Diagnostic.
    #[test]
    #[ignore]
    fn gemv_launch_after_idle_gap() {
        let Some(_dev) = gpu_or_skip() else { return };
        let mut seed = 0x7777_6666_5555_4444_u64;
        let cols = 2048usize;
        let q8 = make_matrix(refcpu::Q8_0, 2048, 4096, &mut seed);
        let w = Buffer::upload(&q8).unwrap();
        let x = random_f32s(4096, &mut seed);
        let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
        let ybuf = Buffer::alloc(2048 * 4).unwrap();

        for &gap_us in &[0usize, 50, 100, 200, 500, 1000] {
            // warmup
            for _ in 0..3 {
                unsafe { gemv(w.ptr(), 8, 2048, 4096, xbuf.ptr() as *const f32, ybuf.ptr() as *mut f32) }.unwrap();
            }
            Device::synchronize().unwrap();
            let n = 100;
            let t0 = std::time::Instant::now();
            for _ in 0..n {
                if gap_us > 0 {
                    // busy-wait `gap_us` on the CPU (GPU idles)
                    let g0 = std::time::Instant::now();
                    while g0.elapsed().as_micros() < gap_us as u128 {
                        std::hint::spin_loop();
                    }
                }
                unsafe { gemv(w.ptr(), 8, 2048, 4096, xbuf.ptr() as *const f32, ybuf.ptr() as *mut f32) }.unwrap();
                Device::synchronize().unwrap();
            }
            let per = t0.elapsed().as_secs_f64() / n as f64;
            println!(
                "[gap] {gap_us:>5}us idle gap: launch+exec = {:.3}ms (kernel alone ~0.030ms)",
                per * 1e3
            );
        }
    }

    /// Engine-loop shape: pinned H2D + launch + pinned D2H, with a CPU spin
    /// gap between iterations (like host logic between GEMVs), heartbeat on.
    /// Decomposes the per-call fixed overhead vs the kernel itself.
    #[test]
    #[ignore]
    fn gemv_engine_loop_overhead() {
        let Some(_dev) = gpu_or_skip() else { return };
        let mut seed = 0x1111_2222_3333_4444_u64;
        // hc_down_inject shape: 260x8192 Q8_0 (split-K path)
        let w = Buffer::upload(&make_matrix(refcpu::Q8_0, 260, 8192, &mut seed)).unwrap();
        let x = random_f32s(8192, &mut seed);
        let xbuf = Buffer::alloc(8192 * 4).unwrap();
        let ybuf = Buffer::alloc(260 * 4).unwrap();
        let mut xpin = Pinned::alloc(8192 * 4).unwrap();
        let mut ypin = Pinned::alloc(260 * 4).unwrap();
        xpin.store(&f32s_to_bytes(&x)).unwrap();
        let _hb = crate::heartbeat::start(25);
        for &gap_us in &[0usize, 100, 300] {
            for _ in 0..3 {
                xbuf.copy_from_pinned(&xpin, 8192 * 4).unwrap();
                unsafe { gemv(w.ptr(), 8, 260, 8192, xbuf.ptr() as *const f32, ybuf.ptr() as *mut f32) }.unwrap();
                ybuf.download_to_pinned(&mut ypin, 260 * 4).unwrap();
            }
            let n = 100;
            let t0 = std::time::Instant::now();
            for _ in 0..n {
                if gap_us > 0 {
                    let g0 = std::time::Instant::now();
                    while g0.elapsed().as_micros() < gap_us as u128 {
                        std::hint::spin_loop();
                    }
                }
                xbuf.copy_from_pinned(&xpin, 8192 * 4).unwrap();
                unsafe { gemv(w.ptr(), 8, 260, 8192, xbuf.ptr() as *const f32, ybuf.ptr() as *mut f32) }.unwrap();
                ybuf.download_to_pinned(&mut ypin, 260 * 4).unwrap();
            }
            let per = t0.elapsed().as_secs_f64() / n as f64;
            println!("[eng] gap {gap_us:>4}us: full round trip = {:.3}ms", per * 1e3);
        }
        // Kernel-only back-to-back for comparison.
        let t0 = std::time::Instant::now();
        for _ in 0..200 {
            unsafe { gemv(w.ptr(), 8, 260, 8192, xbuf.ptr() as *const f32, ybuf.ptr() as *mut f32) }.unwrap();
        }
        Device::synchronize().unwrap();
        println!("[eng] kernel-only back-to-back = {:.3}ms", t0.elapsed().as_secs_f64() / 200.0 * 1e3);
    }

    /// Cost of one device SSM step (4 kernels) back-to-back vs with a
    /// pinned H2D/D2H round trip around it, heartbeat on.
    #[test]
    #[ignore]
    fn ssm_step_overhead() {
        let Some(_dev) = gpu_or_skip() else { return };
        let (channels, d_inner, d_state, n_k, n_v, k) = (8192usize, 4096usize, 128usize, 16usize, 32usize, 4usize);
        let input = Buffer::alloc((channels + d_inner + 2 * n_v) * 4).unwrap();
        let conv_state = Buffer::alloc((k - 1) * channels * 4).unwrap();
        let state = Buffer::alloc(n_v * d_state * d_state * 4).unwrap();
        let conv_w = Buffer::alloc(channels * k * 4).unwrap();
        let norm_w = Buffer::alloc(d_state * 4).unwrap();
        let dt = Buffer::alloc(2 * n_v * 4).unwrap();
        let conv_out = Buffer::alloc(channels * 4).unwrap();
        let normed = Buffer::alloc(d_inner * 4).unwrap();
        let mut pin = Pinned::alloc((channels + d_inner + 2 * n_v) * 4).unwrap();
        let mut out_pin = Pinned::alloc(d_inner * 4).unwrap();
        pin.store(&vec![0u8; (channels + d_inner + 2 * n_v) * 4]).unwrap();
        let _hb = crate::heartbeat::start(25);
        let run = |input: &Buffer, cs: &Buffer, st: &Buffer, cw: &Buffer, nw: &Buffer, d: &Buffer, co: &Buffer, nm: &Buffer| unsafe {
            ssm_step(
                input.ptr().cast::<f32>(),
                input.ptr().cast::<f32>().add(channels),
                input.ptr().cast::<f32>().add(channels + d_inner),
                cs.ptr().cast::<f32>(), st.ptr().cast::<f32>(),
                cw.ptr().cast::<f32>(), nw.ptr().cast::<f32>(), d.ptr().cast::<f32>(),
                co.ptr().cast::<f32>(), nm.ptr().cast::<f32>(),
                channels, d_inner, d_state, n_k, n_v, k, 1e-5, 1.0 / (d_state as f32).sqrt(),
            )
        };
        for _ in 0..5 { run(&input, &conv_state, &state, &conv_w, &norm_w, &dt, &conv_out, &normed).unwrap(); }
        Device::synchronize().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..200 { run(&input, &conv_state, &state, &conv_w, &norm_w, &dt, &conv_out, &normed).unwrap(); }
        Device::synchronize().unwrap();
        println!("[ssm] kernels-only back-to-back = {:.3}ms", t0.elapsed().as_secs_f64() / 200.0 * 1e3);
        let t0 = std::time::Instant::now();
        for _ in 0..200 {
            input.copy_from_pinned(&pin, (channels + d_inner + 2 * n_v) * 4).unwrap();
            run(&input, &conv_state, &state, &conv_w, &norm_w, &dt, &conv_out, &normed).unwrap();
            normed.download_to_pinned(&mut out_pin, d_inner * 4).unwrap();
        }
        Device::synchronize().unwrap();
        println!("[ssm] full round trip = {:.3}ms", t0.elapsed().as_secs_f64() / 200.0 * 1e3);
    }

    /// Does a background heartbeat kernel (tiny GEMV every `period_us` on the
    /// default queue) prevent the ~50µs wake-up penalty seen after idle gaps?
    /// Main thread: 200µs CPU gap + one real GEMV, measured per iteration.
    #[test]
    #[ignore]
    fn gemv_heartbeat_keeps_gpu_awake() {
        let Some(_dev) = gpu_or_skip() else { return };
        let mut seed = 0x3333_2222_1111_0000_u64;
        // real workload: 2048x4096 Q8_0 (the ssm_out shape, ~30µs kernel)
        let w = Buffer::upload(&make_matrix(refcpu::Q8_0, 2048, 4096, &mut seed)).unwrap();
        let x = random_f32s(4096, &mut seed);
        let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
        let ybuf = Buffer::alloc(2048 * 4).unwrap();
        // heartbeat workload: 1x32 Q8_0 (~2µs kernel)
        let w_hb = Buffer::upload(&make_matrix(refcpu::Q8_0, 1, 32, &mut seed)).unwrap();
        let x_hb = random_f32s(32, &mut seed);
        let xbuf_hb = Buffer::upload(&f32s_to_bytes(&x_hb)).unwrap();
        let ybuf_hb = Buffer::alloc(4).unwrap();

        for &period_us in &[0usize, 10, 25, 50, 100] {
            let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
            let hb = if period_us > 0 {
                // Pointers cross the thread boundary as usize (Send); they are
                // only ever used by this one thread pair, never dereferenced
                // on the sending side after the channel hand-off.
                let (tx, rx) = std::sync::mpsc::channel::<(usize, usize, usize)>();
                tx.send((w_hb.ptr() as usize, xbuf_hb.ptr() as usize, ybuf_hb.ptr() as usize))
                    .unwrap();
                let stop2 = stop.clone();
                Some(std::thread::spawn(move || {
                    let (wp, xp, yp) = rx.recv().unwrap();
                    let wp = wp as *mut std::ffi::c_void;
                    let xp = xp as *const f32;
                    let yp = yp as *mut f32;
                    let next = std::time::Instant::now();
                    let mut i = 0u64;
                    while !stop2.load(std::sync::atomic::Ordering::Relaxed) {
                        unsafe { gemv(wp, 8, 1, 32, xp, yp) }.unwrap();
                        i += 1;
                        let target = std::time::Duration::from_micros(period_us as u64 * i);
                        let elapsed = next.elapsed();
                        if elapsed < target {
                            std::thread::sleep(target - elapsed);
                        }
                    }
                }))
            } else {
                None
            };

            // warmup
            for _ in 0..3 {
                unsafe { gemv(w.ptr(), 8, 2048, 4096, xbuf.ptr() as *const f32, ybuf.ptr() as *mut f32) }.unwrap();
            }
            Device::synchronize().unwrap();
            let n = 100;
            let t0 = std::time::Instant::now();
            for _ in 0..n {
                // 200µs CPU gap (GPU idles), then one real GEMV + sync
                let g0 = std::time::Instant::now();
                while g0.elapsed().as_micros() < 200 {
                    std::hint::spin_loop();
                }
                unsafe { gemv(w.ptr(), 8, 2048, 4096, xbuf.ptr() as *const f32, ybuf.ptr() as *mut f32) }.unwrap();
                Device::synchronize().unwrap();
            }
            let per = (t0.elapsed().as_secs_f64() - 0.0002 * n as f64) / n as f64;
            stop.store(true, std::sync::atomic::Ordering::Relaxed);
            if let Some(h) = hb {
                h.join().unwrap();
            }
            println!(
                "[hb] heartbeat period {period_us:>3}us: launch+exec after 200us gap = {:.3}ms (no-heartbeat baseline 0.281ms, kernel alone 0.030ms)",
                per * 1e3
            );
        }
    }

    #[test]
    #[ignore]
    fn embed_matches_cpu_reference() {
        let Some(_dev) = gpu_or_skip() else { return };
        let cols = 512usize;
        let mut seed = 0xAAAA_5555_1234_5678_u64;
        let rb = refcpu::row_bytes(refcpu::Q4_K, cols).unwrap();
        let bytes = make_matrix(refcpu::Q4_K, 8, cols, &mut seed);
        let token = 5u32;

        let expected = refcpu::dequant_row(refcpu::Q4_K, &bytes[token as usize * rb..(token as usize + 1) * rb], cols);

        let tbuf = Buffer::upload(&bytes).unwrap();
        let obuf = Buffer::alloc(cols * 4).unwrap();
        let tokbuf = Buffer::upload(&token.to_ne_bytes()).unwrap();
        unsafe { embed(tbuf.ptr(), refcpu::Q4_K, tokbuf.ptr().cast(), cols, obuf.ptr().cast()) }.unwrap();
        Device::synchronize().unwrap();
        let got = bytes_to_f32s(&obuf.download().unwrap());
        for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!((g - e).abs() < 2e-3 * e.abs().max(1.0), "embed col {i}: {g} vs {e}");
        }
    }

    #[test]
    #[ignore]
    fn rmsnorm_rope_swiglu_sanity() {
        let Some(_dev) = gpu_or_skip() else { return };
        let n = 256usize;
        let mut seed = 0x1234_5678_9ABC_DEF0_u64;
        let x = random_f32s(n, &mut seed);
        let w: Vec<f32> = (0..n).map(|i| 1.0 + i as f32 * 0.001).collect();

        // rmsnorm: y = x * rsqrt(mean(x^2)+eps) * w
        let mean_sq = x.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let scale = 1.0 / (mean_sq + 1e-6).sqrt();
        let expected: Vec<f32> = x.iter().zip(&w).map(|(v, wi)| v * scale * wi).collect();

        let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
        let wbuf = Buffer::upload(&f32s_to_bytes(&w)).unwrap();
        let ybuf = Buffer::alloc(n * 4).unwrap();
        unsafe {
            rmsnorm(xbuf.ptr().cast(), wbuf.ptr().cast(), ybuf.ptr().cast(), 1, n, n, n, 1e-6)
        }
        .unwrap();
        Device::synchronize().unwrap();
        let got = bytes_to_f32s(&ybuf.download().unwrap());
        for i in 0..n {
            assert!(
                (got[i] - expected[i]).abs() < 1e-4,
                "rmsnorm {i}: {} vs {}",
                got[i], expected[i]
            );
        }

        // rmsnorm_add: y = (x + addend) * rsqrt(mean((x+addend)^2)+eps) * w
        let a = random_f32s(n, &mut seed);
        let summed: Vec<f32> = x.iter().zip(&a).map(|(v, av)| v + av).collect();
        let mean_sq = summed.iter().map(|v| v * v).sum::<f32>() / n as f32;
        let scale = 1.0 / (mean_sq + 1e-6).sqrt();
        let expected: Vec<f32> = summed.iter().zip(&w).map(|(v, wi)| v * scale * wi).collect();
        let abuf = Buffer::upload(&f32s_to_bytes(&a)).unwrap();
        unsafe {
            rmsnorm_add(
                xbuf.ptr().cast(),
                abuf.ptr().cast(),
                wbuf.ptr().cast(),
                ybuf.ptr().cast(),
                1,
                n,
                n,
                n,
                1e-6,
            )
        }
        .unwrap();
        Device::synchronize().unwrap();
        let got = bytes_to_f32s(&ybuf.download().unwrap());
        for i in 0..n {
            assert!(
                (got[i] - expected[i]).abs() < 1e-4,
                "rmsnorm_add {i}: {} vs {}",
                got[i], expected[i]
            );
        }
        // The fused add folds the residual into `x` in place.
        let got_x = bytes_to_f32s(&xbuf.download().unwrap());
        for i in 0..n {
            assert!(
                (got_x[i] - summed[i]).abs() < 1e-5,
                "rmsnorm_add stream {i}: {} vs {}",
                got_x[i], summed[i]
            );
        }

        // swiglu: out = silu(gate)*up
        let gate: Vec<f32> = random_f32s(n, &mut seed);
        let up: Vec<f32> = random_f32s(n, &mut seed);
        let gbuf = Buffer::upload(&f32s_to_bytes(&gate)).unwrap();
        let ubuf = Buffer::upload(&f32s_to_bytes(&up)).unwrap();
        let obuf = Buffer::alloc(n * 4).unwrap();
        unsafe { swiglu(gbuf.ptr().cast(), ubuf.ptr().cast(), obuf.ptr().cast(), n) }.unwrap();
        Device::synchronize().unwrap();
        let got = bytes_to_f32s(&obuf.download().unwrap());
        for i in 0..n {
            let e = gate[i] / (1.0 + (-gate[i]).exp()) * up[i];
            assert!((got[i] - e).abs() < 1e-4 * e.abs().max(1.0), "swiglu {i}");
        }

        // rope: position 0 → identity (freq = 0, cos=1, sin=0)
        let r = random_f32s(4 * 128, &mut seed);
        let expect0 = r.clone();
        let rbuf = Buffer::upload(&f32s_to_bytes(&r)).unwrap();
        let pbuf = pos_buf(0);
        unsafe { rope(rbuf.ptr().cast::<f32>(), 4, 128, pbuf.ptr().cast(), 5e6) }.unwrap();
        Device::synchronize().unwrap();
        let got = bytes_to_f32s(&rbuf.download().unwrap());
        for i in 0..r.len() {
            assert!((got[i] - expect0[i]).abs() < 1e-5, "rope pos0 {i}");
        }
    }

    #[test]
    #[ignore]
    fn attention_online_softmax() {
        let Some(_dev) = gpu_or_skip() else { return };
        // 2 q-heads sharing 1 kv-head, head_dim 8, seq len 5.
        let (nq, nkv, hd, seq) = (2usize, 1usize, 8usize, 5usize);
        let mut seed = 0xDEAD_BEEF_CAFE_1234_u64;
        let q: Vec<f32> = random_f32s(nq * hd, &mut seed);
        let k_cache: Vec<f32> = random_f32s(seq * nkv * hd, &mut seed);
        let v_cache: Vec<f32> = random_f32s(seq * nkv * hd, &mut seed);

        // CPU reference: full softmax attention per head.
        let scale = 1.0 / (hd as f32).sqrt();
        let mut expected = vec![0f32; nq * hd];
        for h in 0..nq {
            let hkv = h / (nq / nkv);
            let mut scores = Vec::with_capacity(seq);
            for j in 0..seq {
                let s: f32 = (0..hd)
                    .map(|t| q[h * hd + t] * k_cache[j * nkv * hd + hkv * hd + t])
                    .sum::<f32>()
                    * scale;
                scores.push(s);
            }
            let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
            let l: f32 = exps.iter().sum();
            for t in 0..hd {
                let mut acc = 0.0;
                for j in 0..seq {
                    acc += exps[j] / l * v_cache[j * nkv * hd + hkv * hd + t];
                }
                expected[h * hd + t] = acc;
            }
        }

        let qbuf = Buffer::upload(&f32s_to_bytes(&q)).unwrap();
        let kbuf = Buffer::upload(&f32s_to_bytes(&k_cache)).unwrap();
        let vbuf = Buffer::upload(&f32s_to_bytes(&v_cache)).unwrap();
        let obuf = Buffer::alloc(nq * hd * 4).unwrap();
        let pbuf = Buffer::alloc(MAX_ATTN_SPLITS * nq * hd * 4).unwrap();
        let mbuf = Buffer::alloc(MAX_ATTN_SPLITS * nq * 2 * 4).unwrap();
        let posb = pos_buf(seq - 1);
        unsafe {
            attn(
                qbuf.ptr().cast(), kbuf.ptr().cast(), vbuf.ptr().cast(), obuf.ptr().cast(),
                pbuf.ptr().cast(), mbuf.ptr().cast(),
                nq, nkv, hd, posb.ptr().cast(), scale, nkv * hd, seq - 1,
            )
        }
        .unwrap();
        Device::synchronize().unwrap();
        let got = bytes_to_f32s(&obuf.download().unwrap());
        for i in 0..nq * hd {
            assert!(
                (got[i] - expected[i]).abs() < 1e-4 * expected[i].abs().max(1.0),
                "attn {i}: {} vs {}",
                got[i], expected[i]
            );
        }
    }

    #[test]
    #[ignore]
    fn attention_split_k_long_context() {
        let Some(_dev) = gpu_or_skip() else { return };
        // 300 positions (split-K path), head_dim 128, GQA 4:1.
        let (nq, nkv, hd, seq) = (8usize, 2usize, 128usize, 300usize);
        let mut seed = 0xB16B_00B5_CAFE_1234_u64;
        let q: Vec<f32> = random_f32s(nq * hd, &mut seed);
        let k_cache: Vec<f32> = random_f32s(seq * nkv * hd, &mut seed);
        let v_cache: Vec<f32> = random_f32s(seq * nkv * hd, &mut seed);
        let scale = 1.0 / (hd as f32).sqrt();
        let mut expected = vec![0f32; nq * hd];
        for h in 0..nq {
            let hkv = h / (nq / nkv);
            let scores: Vec<f32> = (0..seq)
                .map(|j| {
                    (0..hd)
                        .map(|t| q[h * hd + t] * k_cache[j * nkv * hd + hkv * hd + t])
                        .sum::<f32>()
                        * scale
                })
                .collect();
            let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exps: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
            let l: f32 = exps.iter().sum();
            for t in 0..hd {
                let mut acc = 0.0;
                for j in 0..seq {
                    acc += exps[j] / l * v_cache[j * nkv * hd + hkv * hd + t];
                }
                expected[h * hd + t] = acc;
            }
        }
        let qbuf = Buffer::upload(&f32s_to_bytes(&q)).unwrap();
        let kbuf = Buffer::upload(&f32s_to_bytes(&k_cache)).unwrap();
        let vbuf = Buffer::upload(&f32s_to_bytes(&v_cache)).unwrap();
        let obuf = Buffer::alloc(nq * hd * 4).unwrap();
        let pbuf = Buffer::alloc(MAX_ATTN_SPLITS * nq * hd * 4).unwrap();
        let mbuf = Buffer::alloc(MAX_ATTN_SPLITS * nq * 2 * 4).unwrap();
        let posb = pos_buf(seq - 1);
        unsafe {
            attn(
                qbuf.ptr().cast(), kbuf.ptr().cast(), vbuf.ptr().cast(), obuf.ptr().cast(),
                pbuf.ptr().cast(), mbuf.ptr().cast(),
                nq, nkv, hd, posb.ptr().cast(), scale, nkv * hd, seq - 1,
            )
        }
        .unwrap();
        Device::synchronize().unwrap();
        let got = bytes_to_f32s(&obuf.download().unwrap());
        for i in 0..nq * hd {
            assert!(
                (got[i] - expected[i]).abs() < 1e-4 * expected[i].abs().max(1.0),
                "attn split-k {i}: {} vs {}",
                got[i], expected[i]
            );
        }
    }

    #[test]
    #[ignore]
    fn attention_split_k_capped_tiles() {
        let Some(_dev) = gpu_or_skip() else { return };
        // Qwen3 geometry at lengths past the 32-tile cap (empty trailing
        // tiles appear from seq 513 on): output must stay finite/correct.
        for seq in [513usize, 520, 600, 1000, 4096] {
            let (nq, nkv, hd) = (32usize, 8usize, 128usize);
            let mut seed = 0xB16B_00B5_CAFE_1234_u64.wrapping_add(seq as u64);
            let q: Vec<f32> = random_f32s(nq * hd, &mut seed);
            let k_cache: Vec<f32> = random_f32s(seq * nkv * hd, &mut seed);
            let v_cache: Vec<f32> = random_f32s(seq * nkv * hd, &mut seed);
            let scale = 1.0 / (hd as f32).sqrt();
            let mut expected = vec![0f32; nq * hd];
            for h in 0..nq {
                let hkv = h / (nq / nkv);
                let scores: Vec<f32> = (0..seq)
                    .map(|j| {
                        (0..hd)
                            .map(|t| q[h * hd + t] * k_cache[j * nkv * hd + hkv * hd + t])
                            .sum::<f32>()
                            * scale
                    })
                    .collect();
                let m = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let exps: Vec<f32> = scores.iter().map(|s| (s - m).exp()).collect();
                let l: f32 = exps.iter().sum();
                for t in 0..hd {
                    let mut acc = 0.0;
                    for j in 0..seq {
                        acc += exps[j] / l * v_cache[j * nkv * hd + hkv * hd + t];
                    }
                    expected[h * hd + t] = acc;
                }
            }
            let qbuf = Buffer::upload(&f32s_to_bytes(&q)).unwrap();
            let kbuf = Buffer::upload(&f32s_to_bytes(&k_cache)).unwrap();
            let vbuf = Buffer::upload(&f32s_to_bytes(&v_cache)).unwrap();
            let obuf = Buffer::alloc(nq * hd * 4).unwrap();
            let pbuf = Buffer::alloc(MAX_ATTN_SPLITS * nq * hd * 4).unwrap();
            let mbuf = Buffer::alloc(MAX_ATTN_SPLITS * nq * 2 * 4).unwrap();
            let posb = pos_buf(seq - 1);
            unsafe {
                attn(
                    qbuf.ptr().cast(), kbuf.ptr().cast(), vbuf.ptr().cast(), obuf.ptr().cast(),
                    pbuf.ptr().cast(), mbuf.ptr().cast(),
                    nq, nkv, hd, posb.ptr().cast(), scale, nkv * hd, seq - 1,
                )
            }
            .unwrap();
            Device::synchronize().unwrap();
            let got = bytes_to_f32s(&obuf.download().unwrap());
            for i in 0..nq * hd {
                assert!(
                    got[i].is_finite() && (got[i] - expected[i]).abs() < 1e-4 * expected[i].abs().max(1.0),
                    "attn capped seq={seq} {i}: {} vs {}",
                    got[i], expected[i]
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn gemm_matches_cpu_reference() {
        let Some(_dev) = gpu_or_skip() else { return };
        let (rows, cols, n_tokens) = (64usize, 512usize, 8usize);
        let mut seed = 0x0123_4567_89AB_CDEF_u64;
        let xs: Vec<Vec<f32>> = (0..n_tokens).map(|_| random_f32s(cols, &mut seed)).collect();
        for dtype in [
            refcpu::F32, refcpu::F16, refcpu::BF16,
            refcpu::Q4_0, refcpu::Q8_0, refcpu::Q4_K, refcpu::Q6_K,
            refcpu::IQ4_NL, refcpu::Q5_K,
        ] {
            let bytes = make_matrix(dtype, rows, cols, &mut seed);
            let mut x_flat = Vec::with_capacity(n_tokens * cols);
            for x in &xs {
                x_flat.extend_from_slice(x);
            }
            let wbuf = Buffer::upload(&bytes).unwrap();
            let xbuf = Buffer::upload(&f32s_to_bytes(&x_flat)).unwrap();
            let ybuf = Buffer::alloc(n_tokens * rows * 4).unwrap();
            unsafe {
                gemm(wbuf.ptr(), dtype, rows, cols, xbuf.ptr().cast(), ybuf.ptr().cast(), n_tokens)
            }
            .unwrap();
            Device::synchronize().unwrap();
            let got = bytes_to_f32s(&ybuf.download().unwrap());
            for (t, x) in xs.iter().enumerate() {
                let expected = refcpu::gemv(&bytes, dtype, rows, cols, x);
                for (i, (g, e)) in got[t * rows..(t + 1) * rows]
                    .iter()
                    .zip(expected.iter())
                    .enumerate()
                {
                    if !e.is_finite() {
                        continue;
                    }
                    let scale = e.abs().max(1.0);
                    assert!(
                        (g - e).abs() < 2e-3 * scale,
                        "dtype {dtype} token {t} output {i}: gpu {g} vs cpu {e}"
                    );
                }
            }
        }
    }

    /// T-038: token-tiled GEMM (BT=16) must be bit-identical to the
    /// B=8 pow2 kernels on the same inputs (same dequant, same FMA
    /// order per token, same shuffle reduce), and within CPU rounding.
    #[test]
    #[ignore]
    fn gemm_tiled_matches_cpu_reference() {
        let Some(_dev) = gpu_or_skip() else { return };
        let (rows, cols) = (64usize, 512usize);
        let mut seed = 0x7038_4567_89AB_CDEF_u64;
        for dtype in [refcpu::Q4_K, refcpu::Q6_K, refcpu::Q8_0, refcpu::Q5_K] {
            for n_tokens in [16usize, 32, 64, 128] {
                let xs: Vec<Vec<f32>> = (0..n_tokens).map(|_| random_f32s(cols, &mut seed)).collect();
                let bytes = make_matrix(dtype, rows, cols, &mut seed);
                let mut x_flat = Vec::with_capacity(n_tokens * cols);
                for x in &xs {
                    x_flat.extend_from_slice(x);
                }
                let wbuf = Buffer::upload(&bytes).unwrap();
                let xbuf = Buffer::upload(&f32s_to_bytes(&x_flat)).unwrap();
                let y_tile = Buffer::alloc(n_tokens * rows * 4).unwrap();
                unsafe {
                    gemm(wbuf.ptr(), dtype, rows, cols, xbuf.ptr().cast(), y_tile.ptr().cast(), n_tokens)
                }
                .unwrap();
                // Reference: same inputs through B=8 pow2 launches.
                let y_pow2 = Buffer::alloc(n_tokens * rows * 4).unwrap();
                for off in (0..n_tokens).step_by(8) {
                    unsafe {
                        gemm(
                            wbuf.ptr(), dtype, rows, cols,
                            xbuf.ptr().cast::<f32>().add(off * cols),
                            y_pow2.ptr().cast::<f32>().add(off * rows),
                            8,
                        )
                    }
                    .unwrap();
                }
                Device::synchronize().unwrap();
                let got = bytes_to_f32s(&y_tile.download().unwrap());
                let want = bytes_to_f32s(&y_pow2.download().unwrap());
                assert_eq!(got, want, "dtype {dtype} n={n_tokens}: tiled != pow2");
                // CPU sanity (RMS, as in the gemm_fast test).
                let mut se = 0.0f64;
                let mut sr = 0.0f64;
                for (t, x) in xs.iter().enumerate() {
                    let expected = refcpu::gemv(&bytes, dtype, rows, cols, x);
                    for (g, e) in got[t * rows..(t + 1) * rows].iter().zip(expected.iter()) {
                        se += ((*g - *e) as f64).powi(2);
                        sr += (*e as f64).powi(2);
                    }
                }
                let n_out = (n_tokens * rows) as f64;
                assert!(
                    (se / n_out).sqrt() < 0.02 * (1.0 + (sr / n_out).sqrt()),
                    "dtype {dtype} n={n_tokens}: rms error vs cpu ref too large"
                );
            }
        }
    }

    /// T-047: tiled WMMA GEMM (32x16 and 16x32) must match the CPU
    /// reference within fp16 rounding, like the 16x16 kernel.
    #[test]
    #[ignore]
    fn gemm_wmma_tile_matches_cpu_reference() {
        let Some(_dev) = gpu_or_skip() else { return };
        let (rows, cols) = (64usize, 512usize);
        let mut seed = 0x7047_4567_89AB_CDEF_u64;
        for dtype in [refcpu::Q4_K, refcpu::Q6_K, refcpu::Q8_0, refcpu::Q5_K] {
            for (tm, tn) in [(2i32, 1i32), (1, 2), (2, 2)] {
                let n_tokens = 32usize;
                let xs: Vec<Vec<f32>> = (0..n_tokens).map(|_| random_f32s(cols, &mut seed)).collect();
                let bytes = make_matrix(dtype, rows, cols, &mut seed);
                let mut x_flat = Vec::with_capacity(n_tokens * cols);
                for x in &xs {
                    x_flat.extend_from_slice(x);
                }
                let wbuf = Buffer::upload(&bytes).unwrap();
                let xbuf = Buffer::upload(&f32s_to_bytes(&x_flat)).unwrap();
                let ybuf = Buffer::alloc(n_tokens * rows * 4).unwrap();
                unsafe {
                    gemm_wmma_tile(wbuf.ptr(), dtype, rows, cols, xbuf.ptr().cast(), ybuf.ptr().cast(), n_tokens, tm, tn)
                }
                .unwrap();
                Device::synchronize().unwrap();
                let got = bytes_to_f32s(&ybuf.download().unwrap());
                let mut se = 0.0f64;
                let mut sr = 0.0f64;
                for (t, x) in xs.iter().enumerate() {
                    let expected = refcpu::gemv(&bytes, dtype, rows, cols, x);
                    for (g, e) in got[t * rows..(t + 1) * rows].iter().zip(expected.iter()) {
                        se += ((*g - *e) as f64).powi(2);
                        sr += (*e as f64).powi(2);
                    }
                }
                let n_out = (n_tokens * rows) as f64;
                assert!(
                    (se / n_out).sqrt() < 0.02 * (1.0 + (sr / n_out).sqrt()),
                    "dtype {dtype} tile {tm}x{tn}: rms error vs cpu ref too large"
                );
            }
        }
    }

    /// T-039: FP16 WMMA GEMM must match the CPU reference within fp16
    /// rounding at chunk sizes 16/32 on the fast-path dtypes.
    #[test]
    #[ignore]
    fn gemm_wmma_matches_cpu_reference() {
        let Some(_dev) = gpu_or_skip() else { return };
        let (rows, cols) = (64usize, 512usize);
        let mut seed = 0x7039_4567_89AB_CDEF_u64;
        for dtype in [refcpu::Q4_K, refcpu::Q6_K, refcpu::Q8_0, refcpu::Q5_K] {
            for n_tokens in [16usize, 32] {
                let xs: Vec<Vec<f32>> = (0..n_tokens).map(|_| random_f32s(cols, &mut seed)).collect();
                let bytes = make_matrix(dtype, rows, cols, &mut seed);
                let mut x_flat = Vec::with_capacity(n_tokens * cols);
                for x in &xs {
                    x_flat.extend_from_slice(x);
                }
                let wbuf = Buffer::upload(&bytes).unwrap();
                let xbuf = Buffer::upload(&f32s_to_bytes(&x_flat)).unwrap();
                let ybuf = Buffer::alloc(n_tokens * rows * 4).unwrap();
                unsafe {
                    gemm_wmma(wbuf.ptr(), dtype, rows, cols, xbuf.ptr().cast(), ybuf.ptr().cast(), n_tokens)
                }
                .unwrap();
                Device::synchronize().unwrap();
                let got = bytes_to_f32s(&ybuf.download().unwrap());
                let mut se = 0.0f64;
                let mut sr = 0.0f64;
                for (t, x) in xs.iter().enumerate() {
                    let expected = refcpu::gemv(&bytes, dtype, rows, cols, x);
                    for (g, e) in got[t * rows..(t + 1) * rows].iter().zip(expected.iter()) {
                        se += ((*g - *e) as f64).powi(2);
                        sr += (*e as f64).powi(2);
                    }
                }
                let n_out = (n_tokens * rows) as f64;
                assert!(
                    (se / n_out).sqrt() < 0.02 * (1.0 + (sr / n_out).sqrt()),
                    "dtype {dtype} n={n_tokens}: rms error vs cpu ref too large"
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn gemv_mmvq_matches_cpu_reference() {
        let Some(_dev) = gpu_or_skip() else { return };
        // MMVQ quantizes the activation to int8, so results differ from the
        // fp32 reference by quantization noise: check relative error.
        let rows = 4096usize;
        let cols = 512usize;
        let mut seed = 0x0123_4567_89AB_CDEF_u64;
        let x = random_f32s(cols, &mut seed);
        for dtype in [refcpu::Q4_K, refcpu::Q6_K, refcpu::Q8_0] {
            let bytes = make_matrix(dtype, rows, cols, &mut seed);
            let expected = refcpu::gemv(&bytes, dtype, rows, cols, &x);
            let wbuf = Buffer::upload(&bytes).unwrap();
            let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
            let ybuf = Buffer::alloc(rows * 4).unwrap();
            unsafe { gemv_mmvq(wbuf.ptr(), dtype, rows, cols, xbuf.ptr().cast(), ybuf.ptr().cast()) }
                .unwrap();
            Device::synchronize().unwrap();
            let got = bytes_to_f32s(&ybuf.download().unwrap());
            // Int8 activation quantization adds noise proportional to the
            // output magnitude, so check the RMS relative error (a per-row
            // worst-case ratio is meaningless for near-zero outputs).
            let (mut se, mut sr) = (0f64, 0f64);
            let mut n = 0usize;
            for (g, e) in got.iter().zip(expected.iter()) {
                if !e.is_finite() {
                    continue;
                }
                se += (*g - *e) as f64 * (*g - *e) as f64;
                sr += *e as f64 * *e as f64;
                n += 1;
            }
            let rms_err = (se / n as f64).sqrt();
            let rms_ref = (sr / n as f64).sqrt();
            assert!(
                rms_err < 0.02 * (1.0 + rms_ref),
                "dtype {dtype}: rms error {rms_err} vs rms reference {rms_ref} (int8 activation quant)"
            );
        }
    }

    /// T-037: the DPP/permlane butterfly must be bit-identical to the
    /// __shfl_xor_sync tree on every changed kernel and real decode shape
    /// (same partner lanes, same add order). Calls the C launchers directly
    /// with an explicit use_dpp — the Rust wrappers read the env once.
    #[test]
    #[ignore]
    fn t037_dpp_butterfly_bit_identical() {
        let Some(_dev) = gpu_or_skip() else { return };
        let mut seed = 0x7037_0001_0002_0003_u64;
        // Real Qwen3-4B decode shapes: (dtype, rows, cols)
        let shapes = [
            (refcpu::Q4_K, 9728usize, 2560usize), // gate/up
            (refcpu::Q6_K, 2560, 9728),           // down
            (refcpu::Q4_K, 2560, 4096),           // o-proj (short rows)
            (refcpu::Q4_K, 4096, 2560),           // q
            (refcpu::Q6_K, 1024, 2560),           // v (short rows)
            (refcpu::Q8_0, 9728, 2560),           // Q8_0 path
        ];
        for (dtype, rows, cols) in shapes {
            let x = random_f32s(cols, &mut seed);
            let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
            let qx = Buffer::alloc(cols).unwrap();
            let xs = Buffer::alloc(cols / 32 * 4).unwrap();
            unsafe { quantize_x8(xbuf.ptr().cast(), qx.ptr().cast(), xs.ptr().cast(), cols) }
                .unwrap();
            let bytes = make_matrix(dtype, rows, cols, &mut seed);
            let wbuf = Buffer::upload(&bytes).unwrap();
            let y_shfl = Buffer::alloc(rows * 4).unwrap();
            let y_dpp = Buffer::alloc(rows * 4).unwrap();
            unsafe {
                tezllm_gemv_mmvq_preq(
                    wbuf.ptr(), dtype, rows as i32, cols as i32, qx.ptr().cast(),
                    xs.ptr().cast(), y_shfl.ptr().cast(), current_stream(), 0,
                );
                tezllm_gemv_mmvq_preq(
                    wbuf.ptr(), dtype, rows as i32, cols as i32, qx.ptr().cast(),
                    xs.ptr().cast(), y_dpp.ptr().cast(), current_stream(), 1,
                );
            }
            Device::synchronize().unwrap();
            let b_shfl = y_shfl.download().unwrap();
            let b_dpp = y_dpp.download().unwrap();
            assert_eq!(
                b_shfl, b_dpp,
                "dtype {dtype} {rows}x{cols}: DPP butterfly differs from shfl tree"
            );
            // Sanity: the DPP output still matches the CPU reference within
            // the int8-activation-quantization noise (as the shfl path does).
            let expected = refcpu::gemv(&bytes, dtype, rows, cols, &x);
            let got = bytes_to_f32s(&b_dpp);
            let (mut se, mut sr) = (0f64, 0f64);
            let mut n = 0usize;
            for (g, e) in got.iter().zip(expected.iter()) {
                if !e.is_finite() {
                    continue;
                }
                se += (*g - *e) as f64 * (*g - *e) as f64;
                sr += *e as f64 * *e as f64;
                n += 1;
            }
            let rms_err = (se / n as f64).sqrt();
            let rms_ref = (sr / n as f64).sqrt();
            assert!(
                rms_err < 0.02 * (1.0 + rms_ref),
                "dtype {dtype} {rows}x{cols}: rms error {rms_err} vs {rms_ref}"
            );
        }
    }

    /// T-037: group kernel variants — mixed vs both mode specializations,
    /// and DPP vs shfl inside the group kernel. All must be bit-identical:
    /// the row bodies do not depend on the launch structure or the butterfly
    /// instruction mix.
    #[test]
    #[ignore]
    fn t037_group_variants_bit_identical() {
        let Some(_dev) = gpu_or_skip() else { return };
        let mut seed = 0x7037_000A_0002_0003_u64;
        // qkv-like group: q Q4_K 4096 + k Q4_K 1024 + v Q6_K 1024, cols 2560.
        let cols = 2560usize;
        let specs: Vec<(i32, usize)> =
            vec![(refcpu::Q4_K, 4096), (refcpu::Q4_K, 1024), (refcpu::Q6_K, 1024)];
        let x = random_f32s(cols, &mut seed);
        let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
        let qx = Buffer::alloc(cols).unwrap();
        let xs = Buffer::alloc(cols / 32 * 4).unwrap();
        unsafe { quantize_x8(xbuf.ptr().cast(), qx.ptr().cast(), xs.ptr().cast(), cols) }.unwrap();
        let mut wbufs = Vec::new();
        let mut ybufs: Vec<(Buffer, Buffer, Buffer, Buffer)> = Vec::new();
        let mut cum = vec![0i32];
        for (dtype, rows) in &specs {
            let bytes = make_matrix(*dtype, *rows, cols, &mut seed);
            let wb = Buffer::upload(&bytes).unwrap();
            wbufs.push((wb, bytes));
            ybufs.push((
                Buffer::alloc(rows * 4).unwrap(),
                Buffer::alloc(rows * 4).unwrap(),
                Buffer::alloc(rows * 4).unwrap(),
                Buffer::alloc(rows * 4).unwrap(),
            ));
            cum.push(cum.last().unwrap() + *rows as i32);
        }
        let total = *cum.last().unwrap() as usize;
        // Launch helper: build descs writing into `ys`, upload, launch.
        let run = |ys: &[*mut f32], fixed_mode: i32, use_dpp: i32| {
            let mut descs: Vec<MmvqGroupDesc> = Vec::new();
            for i in 0..specs.len() {
                let (dtype, rows) = specs[i];
                descs.push(MmvqGroupDesc {
                    w: wbufs[i].0.ptr() as *const std::ffi::c_void,
                    y: ys[i],
                    row_bytes: refcpu::row_bytes(dtype, cols).unwrap() as i64,
                    rows: rows as i32,
                    cols: cols as i32,
                    mode: if dtype == refcpu::Q4_K { 0 } else { 1 },
                    n_blocks: (cols / 256) as i32,
                });
            }
            let desc_bytes = unsafe {
                std::slice::from_raw_parts(
                    descs.as_ptr().cast::<u8>(),
                    std::mem::size_of::<MmvqGroupDesc>() * descs.len(),
                )
            };
            let desc_buf = Buffer::alloc(desc_bytes.len()).unwrap();
            let cum_buf = Buffer::alloc(cum.len() * 4).unwrap();
            unsafe {
                memcpy_h2d(
                    desc_buf.ptr(),
                    desc_bytes.as_ptr().cast(),
                    desc_bytes.len(),
                )
                .unwrap();
                memcpy_h2d(cum_buf.ptr(), cum.as_ptr().cast(), cum.len() * 4).unwrap();
                tezllm_gemv_mmvq_group(
                    desc_buf.ptr().cast(),
                    cum_buf.ptr().cast(),
                    specs.len() as i32,
                    total as i32,
                    qx.ptr().cast(),
                    xs.ptr().cast(),
                    cols as i32,
                    current_stream(),
                    use_dpp,
                    fixed_mode,
                );
            }
        };
        // A: mixed, shfl (baseline).  B: mixed, DPP.
        let ys_a: Vec<*mut f32> = ybufs.iter().map(|b| b.0.ptr().cast()).collect();
        let ys_b: Vec<*mut f32> = ybufs.iter().map(|b| b.1.ptr().cast()).collect();
        run(&ys_a, -1, 0);
        run(&ys_b, -1, 1);
        Device::synchronize().unwrap();
        for i in 0..specs.len() {
            let (a, b) = (ybufs[i].0.download().unwrap(), ybufs[i].1.download().unwrap());
            assert_eq!(a, b, "spec {i}: mixed shfl vs mixed DPP differ");
        }
        // C: split — [q,k] via the Q4_K-specialized kernel, [v] via a
        // Q6_K-specialized launch; DPP on. Must reproduce A row-for-row.
        let mut cum_qk = vec![0i32, specs[0].1 as i32];
        cum_qk.push(cum_qk[1] + specs[1].1 as i32);
        // `idx` selects which specs form this run (the engine splits a
        // mixed group into contiguous same-dtype runs).
        let run_two = |mode_fixed: i32, idx: &[usize], cum_v: &Vec<i32>, ys: &[*mut f32],
                       use_dpp: i32| {
            let mut descs: Vec<MmvqGroupDesc> = Vec::new();
            for (o, &i) in idx.iter().enumerate() {
                let (dtype, rows) = specs[i];
                descs.push(MmvqGroupDesc {
                    w: wbufs[i].0.ptr() as *const std::ffi::c_void,
                    y: ys[o],
                    row_bytes: refcpu::row_bytes(dtype, cols).unwrap() as i64,
                    rows: rows as i32,
                    cols: cols as i32,
                    mode: if dtype == refcpu::Q4_K { 0 } else { 1 },
                    n_blocks: (cols / 256) as i32,
                });
            }
            let desc_bytes = unsafe {
                std::slice::from_raw_parts(
                    descs.as_ptr().cast::<u8>(),
                    std::mem::size_of::<MmvqGroupDesc>() * descs.len(),
                )
            };
            let desc_buf = Buffer::alloc(desc_bytes.len()).unwrap();
            let cum_buf = Buffer::alloc(cum_v.len() * 4).unwrap();
            unsafe {
                memcpy_h2d(desc_buf.ptr(), desc_bytes.as_ptr().cast(), desc_bytes.len()).unwrap();
                memcpy_h2d(cum_buf.ptr(), cum_v.as_ptr().cast(), cum_v.len() * 4).unwrap();
                tezllm_gemv_mmvq_group(
                    desc_buf.ptr().cast(),
                    cum_buf.ptr().cast(),
                    idx.len() as i32,
                    *cum_v.last().unwrap() as i32,
                    qx.ptr().cast(),
                    xs.ptr().cast(),
                    cols as i32,
                    current_stream(),
                    use_dpp,
                    mode_fixed,
                );
            }
        };
        let ys_c: Vec<*mut f32> = ybufs.iter().map(|b| b.2.ptr().cast()).collect();
        // [q, k] as one Q4_K-specialized group ...
        run_two(0, &[0, 1], &cum_qk, &ys_c, 1);
        // ... and [v] as a Q6_K-specialized single-desc group.
        let cum_v = vec![0i32, specs[2].1 as i32];
        let ys_v: Vec<*mut f32> = vec![ys_c[2]];
        run_two(1, &[2], &cum_v, &ys_v, 1);
        Device::synchronize().unwrap();
        for i in 0..specs.len() {
            let (a, c) = (ybufs[i].0.download().unwrap(), ybufs[i].2.download().unwrap());
            assert_eq!(a, c, "spec {i}: mixed baseline vs specialized split differ");
        }
    }

    #[test]
    #[ignore]
    fn gemv_mmvq_bandwidth_shapes() {
        let Some(_dev) = gpu_or_skip() else { return };
        let mut seed = 0xBEEF_1234_CAFE_5678_u64;
        // Real Qwen3-4B decode shapes: (dtype, rows, cols, label)
        let shapes = [
            (refcpu::Q4_K, 9728usize, 2560usize, "gate Q4_K"),
            (refcpu::Q6_K, 9728, 2560, "gate-as-Q6_K"),
            (refcpu::Q4_K, 4096, 2560, "q Q4_K"),
            (refcpu::Q4_K, 1024, 2560, "k Q4_K"),
            (refcpu::Q6_K, 1024, 2560, "v Q6_K"),
            (refcpu::Q4_K, 2560, 4096, "o Q4_K"),
            (refcpu::Q6_K, 2560, 9728, "down Q6_K"),
            (refcpu::Q6_K, 151936, 2560, "lm_head Q6_K"),
            // Q8_0 shapes (no Q8_0 tensors in the Qwen3-4B Q4_K_M file;
            // these cover other quant files): gate-sized and down-sized.
            (refcpu::Q8_0, 9728, 2560, "gate-as-Q8_0"),
            (refcpu::Q8_0, 2560, 9728, "down-as-Q8_0"),
        ];
        for (dtype, rows, cols, label) in shapes {
            let x = random_f32s(cols, &mut seed);
            let xbuf = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
            let bytes = make_matrix(dtype, rows, cols, &mut seed);
            let wbuf = Buffer::upload(&bytes).unwrap();
            let ybuf = Buffer::alloc(rows * 4).unwrap();
            let nbytes = rows * refcpu::row_bytes(dtype, cols).unwrap();
            let time_n = |f: &dyn Fn()| {
                for _ in 0..3 {
                    f();
                }
                Device::synchronize().unwrap();
                let t0 = std::time::Instant::now();
                for _ in 0..10 {
                    f();
                }
                Device::synchronize().unwrap();
                t0.elapsed().as_secs_f64() / 10.0
            };
            let t_plain = time_n(&|| unsafe {
                gemv(wbuf.ptr(), dtype, rows, cols, xbuf.ptr().cast(), ybuf.ptr().cast()).unwrap()
            });
            let t_mmvq = time_n(&|| unsafe {
                gemv_mmvq(wbuf.ptr(), dtype, rows, cols, xbuf.ptr().cast(), ybuf.ptr().cast())
                    .unwrap()
            });
            // Cold-DRAM estimate: cycle 4 distinct matrices (total > L2) so
            // each launch reads from DRAM, like the engine's per-layer weights.
            let mut cold_bufs = Vec::new();
            for _ in 0..4 {
                let b = make_matrix(dtype, rows, cols, &mut seed);
                cold_bufs.push(Buffer::upload(&b).unwrap());
            }
            let ci = std::cell::Cell::new(0usize);
            // 30 iterations, rotating through 4 matrices; print per-iter times
            // for the first shape only to spot first-touch effects.
            let mut cold_times = Vec::new();
            for _ in 0..3 {
                unsafe {
                    gemv_mmvq(cold_bufs[ci.get() % 4].ptr(), dtype, rows, cols, xbuf.ptr().cast(), ybuf.ptr().cast()).unwrap()
                }
                ci.set(ci.get() + 1);
            }
            Device::synchronize().unwrap();
            for _ in 0..30 {
                let t0 = std::time::Instant::now();
                unsafe {
                    gemv_mmvq(cold_bufs[ci.get() % 4].ptr(), dtype, rows, cols, xbuf.ptr().cast(), ybuf.ptr().cast()).unwrap()
                }
                ci.set(ci.get() + 1);
                Device::synchronize().unwrap();
                cold_times.push(t0.elapsed().as_secs_f64());
            }
            // Async cold: enqueue 30 rotations back-to-back (no sync
            // between launches, so GPU clocks stay boosted) and time the
            // batch. Matrices total > L2, so most reads miss.
            for _ in 0..3 {
                unsafe {
                    gemv_mmvq(cold_bufs[ci.get() % 4].ptr(), dtype, rows, cols, xbuf.ptr().cast(), ybuf.ptr().cast()).unwrap()
                }
                ci.set(ci.get() + 1);
            }
            Device::synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..30 {
                unsafe {
                    gemv_mmvq(cold_bufs[ci.get() % 4].ptr(), dtype, rows, cols, xbuf.ptr().cast(), ybuf.ptr().cast()).unwrap()
                }
                ci.set(ci.get() + 1);
            }
            Device::synchronize().unwrap();
            let t_cold_async = t0.elapsed().as_secs_f64() / 30.0;
            let t_cold = cold_times.iter().sum::<f64>() / cold_times.len() as f64;
            if label.contains("o Q4_K") {
                eprintln!("[cold per-iter] {label}: {:?}", cold_times.iter().map(|t| format!("{:.1}", t * 1e6)).collect::<Vec<_>>());
            }
            println!(
                "[bw] {label} {rows}x{cols}: plain {:.3}ms {:.0} GB/s | mmvq {:.3}ms {:.0} GB/s | cold {:.3}ms {:.0} GB/s | cold_async {:.3}ms {:.0} GB/s",
                t_plain * 1e3, nbytes as f64 / t_plain / 1e9,
                t_mmvq * 1e3, nbytes as f64 / t_mmvq / 1e9,
                t_cold * 1e3, nbytes as f64 / t_cold / 1e9,
                t_cold_async * 1e3, nbytes as f64 / t_cold_async / 1e9
            );
        }
    }

    #[test]
    #[ignore]
    fn launch_overhead_probe() {
        let Some(_dev) = gpu_or_skip() else { return };
        let buf = Buffer::alloc(256 * 4).unwrap();
        let p = buf.ptr().cast::<f32>();
        // Async launch throughput: enqueue 2000 tiny kernels, then sync once.
        let t0 = std::time::Instant::now();
        for _ in 0..2000 {
            unsafe { add(p, p, p, 256) }.unwrap();
        }
        let enqueue = t0.elapsed();
        Device::synchronize().unwrap();
        let total = t0.elapsed();
        // Sync-per-launch throughput.
        let t1 = std::time::Instant::now();
        for _ in 0..200 {
            unsafe { add(p, p, p, 256) }.unwrap();
            Device::synchronize().unwrap();
        }
        let synced = t1.elapsed();
        eprintln!(
            "launch probe: enqueue {:.2} us/launch, total {:.2} us/launch, sync-per-launch {:.2} us/launch",
            enqueue.as_secs_f64() * 1e6 / 2000.0,
            total.as_secs_f64() * 1e6 / 2000.0,
            synced.as_secs_f64() * 1e6 / 200.0
        );
    }

    #[test]
    #[ignore]
    fn attention_timing_qwen3_geom() {
        let Some(_dev) = gpu_or_skip() else { return };
        // Qwen3-4B geometry: 32 q-heads, 8 kv-heads, head_dim 128.
        let (nq, nkv, hd) = (32usize, 8usize, 128usize);
        let seq = 4096usize;
        let mut seed = 0x1234_5678_9ABC_DEF0_u64;
        let q: Vec<f32> = random_f32s(nq * hd, &mut seed);
        let k_cache: Vec<f32> = random_f32s(seq * nkv * hd, &mut seed);
        let v_cache: Vec<f32> = random_f32s(seq * nkv * hd, &mut seed);
        let qbuf = Buffer::upload(&f32s_to_bytes(&q)).unwrap();
        // 8 distinct KV buffer pairs, cycled, so the timed launches read
        // from DRAM (the whole set is ~134 MiB, far beyond L2) — matching
        // the engine, where each layer has its own cache.
        let mut kbufs = Vec::new();
        let mut vbufs = Vec::new();
        for _ in 0..8 {
            kbufs.push(Buffer::upload(&f32s_to_bytes(&k_cache)).unwrap());
            vbufs.push(Buffer::upload(&f32s_to_bytes(&v_cache)).unwrap());
        }
        let obuf = Buffer::alloc(nq * hd * 4).unwrap();
        let pbuf = Buffer::alloc(MAX_ATTN_SPLITS * nq * hd * 4).unwrap();
        let mbuf = Buffer::alloc(MAX_ATTN_SPLITS * nq * 2 * 4).unwrap();
        let scale = 1.0 / (hd as f32).sqrt();
        for pos in [0usize, 32, 100, 300, 600, 900, 1500, 3000, 4095] {
            for i in 0..8 {
                unsafe {
                    let posb = pos_buf(pos);
                    attn(
                        qbuf.ptr().cast(), kbufs[i].ptr().cast(), vbufs[i].ptr().cast(),
                        obuf.ptr().cast(), pbuf.ptr().cast(), mbuf.ptr().cast(),
                        nq, nkv, hd, posb.ptr().cast(), scale, nkv * hd, pos,
                    )
                }
                .unwrap();
            }
            Device::synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for i in 0..8 {
                unsafe {
                    let posb = pos_buf(pos);
                    attn(
                        qbuf.ptr().cast(), kbufs[i].ptr().cast(), vbufs[i].ptr().cast(),
                        obuf.ptr().cast(), pbuf.ptr().cast(), mbuf.ptr().cast(),
                        nq, nkv, hd, posb.ptr().cast(), scale, nkv * hd, pos,
                    )
                }
                .unwrap();
            }
            Device::synchronize().unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / 8.0;
            // KV bytes read per call: (pos+1) * nkv * hd * 2 (k+v) * 4B.
            let gb = (pos + 1) as f64 * nkv as f64 * hd as f64 * 8.0 / 1e9 / (ms / 1000.0);
            eprintln!("[attn-timing] pos {pos:5}  {ms:.3} ms  {gb:.1} GB/s");
        }
    }

    // -----------------------------------------------------------------------
    // T-032: bit-exactness tests for the device-resident decode kernels.
    // -----------------------------------------------------------------------

    /// `dev_expf_glibc` must agree bit-for-bit with host glibc expf over the
    /// full adversarial input space: dense sweep, randoms, every threshold
    /// neighborhood and the specials.
    #[test]
    #[ignore]
    fn dev_expf_bit_exact_vs_host() {
        let Some(_dev) = gpu_or_skip() else { return };
        let mut xs: Vec<f32> = Vec::new();
        // Dense sweep of the meaningful range.
        let mut v = -110.0f32;
        while v <= 92.0 {
            xs.push(v);
            v += 1e-3;
        }
        // Randoms across a wider range.
        let mut seed = 0x51edu64;
        for _ in 0..500_000 {
            xs.push((xorshift(&mut seed) as f64 / u64::MAX as f64 * 220.0 - 120.0) as f32);
        }
        // Threshold neighborhoods (float spacing around each boundary).
        let thresholds = [
            f32::from_bits(0x42b00000), // top12(88.0)
            88.0f32,
            -88.0f32,
            f32::from_bits(0x42b1ffff),
            f32::from_bits(0x42b00001),
            6.2347425e1f32,   // 0x1.62e42ep6 overflow boundary
            -6.2347420e1f32,  // -0x1.9fe368p6 underflow boundary
            -103.99999f32,
            -104.0f32,
            0.0f32,
            -0.0f32,
        ];
        for &t in &thresholds {
            for k in -8..=8 {
                xs.push(f32::from_bits(t.to_bits().wrapping_add(k as u32)));
            }
        }
        // Specials.
        xs.push(f32::INFINITY);
        xs.push(f32::NEG_INFINITY);
        xs.push(f32::NAN);

        let n = xs.len();
        let xb = f32s_to_bytes(&xs);
        let xbuf = Buffer::upload(&xb).unwrap();
        let ob = Buffer::alloc(n * 4).unwrap();
        unsafe { dev_expf(xbuf.ptr().cast(), ob.ptr().cast(), n) }.unwrap();
        Device::synchronize().unwrap();
        let got = bytes_to_f32s(&ob.download().unwrap());

        let mut diffs = 0usize;
        let mut first = None;
        for i in 0..n {
            if got[i].to_bits() != xs[i].exp().to_bits() {
                diffs += 1;
                if first.is_none() {
                    first = Some((xs[i], xs[i].exp(), got[i]));
                }
            }
        }
        assert!(
            diffs == 0,
            "dev_expf_glibc differs from host expf on {diffs} of {n} inputs; first: {first:?}"
        );
        eprintln!("dev_expf_glibc: bit-exact on {n} inputs");
    }

    /// `hc_combine` must agree bit-for-bit with the host residual loop it
    /// replaces: `w = 2 * sigmoid(inject[c])`, `res += block_out * w` with no
    /// FMA contraction.
    #[test]
    #[ignore]
    fn hc_combine_bit_exact_vs_host() {
        let Some(_dev) = gpu_or_skip() else { return };
        let e = 2048usize;
        let hc = 4usize;
        let mut seed = 0x7331u64;
        let res0 = random_f32s(hc * e, &mut seed);
        let block_out = random_f32s(e, &mut seed);
        let inject = random_f32s(hc, &mut seed);
        // Extend the inject range to near-zero (sigmoid saturation corners).
        let mut inject2 = inject.clone();
        for v in inject2.iter_mut() {
            *v *= 40.0;
        }

        // Host oracle (mirrors the replaced host loop exactly).
        let host = |res: &[f32], out: &[f32]| -> Vec<f32> {
            let mut r = res.to_vec();
            for c in 0..hc {
                let x = inject2[c];
                let w = 2.0 * (1.0f32 / (1.0f32 + (-x).exp()));
                for d in 0..e {
                    r[c * e + d] += out[d] * w;
                }
            }
            r
        };
        let want = host(&res0, &block_out);

        let run = |res_in: &[f32]| -> Vec<f32> {
            let rb = Buffer::upload(&f32s_to_bytes(res_in)).unwrap();
            let bb = Buffer::upload(&f32s_to_bytes(&block_out)).unwrap();
            let ib = Buffer::upload(&f32s_to_bytes(&inject2)).unwrap();
            unsafe { hc_combine(rb.ptr().cast(), bb.ptr().cast(), ib.ptr().cast(), e, hc) }
                .unwrap();
            Device::synchronize().unwrap();
            bytes_to_f32s(&rb.download().unwrap())
        };
        let got = run(&res0);
        let got2 = run(&res0);

        for i in 0..hc * e {
            assert_eq!(got[i].to_bits(), want[i].to_bits(), "hc_combine mismatch at {i}");
        }
        assert_eq!(got2, got, "hc_combine not deterministic across launches");
        eprintln!("hc_combine: bit-exact vs host on {} elements", hc * e);
    }

    /// T-035: the fused single-launch HC mixer (`hc_mix_fused`) must be
    /// bit-for-bit identical to the six-launch chain it replaces
    /// (hc_rmsnorm -> splitk down gemv + reduce -> hc_inject ->
    /// gemv_q8_0_silu -> hc_gated_mean) on the real Qwen4 shapes: trunk
    /// down [260, 8192] with inject split, head down [256, 8192] without,
    /// up [8192, 256], e=2048, hc=4, n_lo=256. T-036 hoists the up GEMV's
    /// silu activation into the fused down reduce, so the lo_inject
    /// comparison uses hc_lo_kernel (the oracle for silu(v * inv_hc)) for
    /// rows < up_cols. Also runs the fused launch twice on one control
    /// buffer to prove the kernel's counter reset.
    #[test]
    #[ignore]
    fn hc_mix_fused_bit_exact_vs_per_launch() {
        let Some(_dev) = gpu_or_skip() else { return };
        let e = 2048usize;
        let hc = 4usize;
        let n_lo = 256usize;
        let eps = 1e-5f32;
        let inv_hc = 1.0 / hc as f32;
        let up_rows = 8192usize;
        let up_cols = n_lo;
        let down_cols = hc * e;
        let mut seed = 0x7c035u64;

        for &(down_rows, want_inject) in &[(260usize, true), (256usize, false)] {
            // launch_splitk's choice for this shape (rows < 2048):
            // (320+rows-1)/rows clamped to [2, 8] -> 2 for both 260 and 256.
            let splits = 2usize;

            let x = random_f32s(hc * e, &mut seed);
            let norm_w = random_f32s(hc * e, &mut seed);
            let down_w = make_matrix(refcpu::Q8_0, down_rows, down_cols, &mut seed);
            let up_w = make_matrix(refcpu::Q8_0, up_rows, up_cols, &mut seed);
            let x_b = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
            let nw_b = Buffer::upload(&f32s_to_bytes(&norm_w)).unwrap();
            let dw_b = Buffer::upload(&down_w).unwrap();
            let uw_b = Buffer::upload(&up_w).unwrap();

            // --- Per-launch chain (exactly what DevHc::run_chain ran before
            // T-035: gemv dispatches Q8_0 [260/256, 8192] to splitk). ---
            let xn1 = Buffer::alloc(hc * e * 4).unwrap();
            let lo1 = Buffer::alloc(down_rows * 4).unwrap();
            let inj1 = Buffer::alloc(hc * 4).unwrap();
            let gate1 = Buffer::alloc(up_rows * 4).unwrap();
            let mix1 = Buffer::alloc(e * 4).unwrap();
            inj1.memset_zero().unwrap();
            unsafe {
                hc_rmsnorm(
                    x_b.ptr().cast(), nw_b.ptr().cast(), xn1.ptr().cast(), e, hc, eps,
                )
                .unwrap();
                gemv(dw_b.ptr(), refcpu::Q8_0, down_rows, down_cols, xn1.ptr().cast(), lo1.ptr().cast())
                    .unwrap();
                if want_inject {
                    hc_inject(lo1.ptr().cast(), inj1.ptr().cast(), n_lo, hc, inv_hc).unwrap();
                }
                gemv_q8_0_silu(uw_b.ptr(), up_rows, up_cols, lo1.ptr().cast(), gate1.ptr().cast(), inv_hc)
                    .unwrap();
                hc_gated_mean(xn1.ptr().cast(), gate1.ptr().cast(), mix1.ptr().cast(), e, hc, inv_hc)
                    .unwrap();
            }
            Device::synchronize().unwrap();

            // --- Fused single launch, twice on one control buffer (the
            // kernel must self-reset the counters for the second launch). ---
            let xn2 = Buffer::alloc(hc * e * 4).unwrap();
            let lo2 = Buffer::alloc(down_rows * 4).unwrap();
            let inj2 = Buffer::alloc(hc * 4).unwrap();
            let gate2 = Buffer::alloc(up_rows * 4).unwrap();
            let mix2 = Buffer::alloc(e * 4).unwrap();
            let ctl = Buffer::alloc(32).unwrap();
            ctl.memset_zero().unwrap();
            // Zero both inject buffers: with want_inject=false neither path
            // writes inject, so the comparison then proves the fused kernel
            // leaves it untouched.
            inj2.memset_zero().unwrap();
            for _ in 0..2 {
                unsafe {
                    hc_mix_fused(
                        x_b.ptr().cast(), nw_b.ptr().cast(), xn2.ptr().cast(),
                        dw_b.ptr(), down_rows, down_cols, splits,
                        lo2.ptr().cast(), inj2.ptr().cast(),
                        n_lo, want_inject,
                        uw_b.ptr(), up_rows, up_cols, inv_hc,
                        gate2.ptr().cast(), mix2.ptr().cast(),
                        e, hc, eps, inv_hc,
                        ctl.ptr(), 160,
                    )
                    .unwrap();
                }
                Device::synchronize().unwrap();
            }

            // --- Bit-exact comparison of every output. ---
            let dl = |b: &Buffer, n: usize| bytes_to_f32s(&b.download_partial(n * 4).unwrap());
            let cmp = |a: &[f32], b: &[f32], what: &str| {
                assert_eq!(a.len(), b.len(), "{what}: length mismatch");
                for i in 0..a.len() {
                    assert_eq!(
                        a[i].to_bits(), b[i].to_bits(),
                        "{what}: mismatch at {i} (per-launch {:?} vs fused {:?})",
                        a[i], b[i]
                    );
                }
            };
            let tag = format!("down {down_rows}x{down_cols}");
            cmp(&dl(&xn1, hc * e), &dl(&xn2, hc * e), &format!("{tag} xn"));
            // T-036: the fused kernel hoists the up GEMV's silu activation
            // into the phase-1 reduce, so lo2[0..up_cols] holds
            // silu(lo1[0..up_cols] * inv_hc) — hc_lo_kernel is the oracle
            // for that exact expression — while rows >= up_cols keep the raw
            // down output, like the chain's lo buffer.
            let lo_act = Buffer::alloc(n_lo * 4).unwrap();
            unsafe {
                hc_lo(lo1.ptr().cast(), lo_act.ptr().cast(), inj1.ptr().cast(), n_lo, 0, inv_hc)
                    .unwrap();
            }
            Device::synchronize().unwrap();
            let l1 = dl(&lo1, down_rows);
            let l2 = dl(&lo2, down_rows);
            let la = dl(&lo_act, n_lo);
            for i in 0..down_rows {
                let want = if i < up_cols { la[i] } else { l1[i] };
                assert_eq!(
                    l2[i].to_bits(), want.to_bits(),
                    "{tag} lo_inject: mismatch at {i} (expected {:?}, fused {:?})",
                    want, l2[i]
                );
            }
            cmp(&dl(&inj1, hc), &dl(&inj2, hc), &format!("{tag} inject"));
            cmp(&dl(&gate1, up_rows), &dl(&gate2, up_rows), &format!("{tag} gate"));
            cmp(&dl(&mix1, e), &dl(&mix2, e), &format!("{tag} mixed"));
            eprintln!(
                "hc_mix_fused: bit-exact vs per-launch chain (down {down_rows}x{down_cols}, inject={want_inject})"
            );
        }
    }

    /// `moe_router` must agree bit-for-bit with the host router path it
    /// replaces: softmax (index-order sum, fdiv), top-k with ties to the
    /// lower index, weight clamp/fdiv in slot order, the sequential shared
    /// gate, and the exact gemv_multi descriptors the host builds.
    #[test]
    #[ignore]
    fn moe_router_bit_exact_vs_host() {
        let Some(_dev) = gpu_or_skip() else { return };
        let n_expert = 256usize;
        let n_used = 8usize;
        let ff = 512usize;
        let e = 2048usize;
        let n_slots = n_used + 1;
        let n_gu = 2 * n_used + 2;
        let n_dn = n_used + 1;
        let n_desc = n_gu + n_dn;

        // Weight geometry mirrors the real tensors: gate/up are Q4_K [ff, e]
        // (rows=ff, cols=e), down is Q5_K [e, ff] (rows=e, cols=ff), the shared
        // expert is Q8_0. row_bytes / n_blocks use the same formulas as the
        // host gemv_batch path (n_blocks = cols/256 for K-quants with
        // cols%256==0, else 0).
        let rb_ge = refcpu::row_bytes(refcpu::Q4_K, e).unwrap();
        let rb_de = refcpu::row_bytes(refcpu::Q5_K, ff).unwrap();
        let rb_shg = refcpu::row_bytes(refcpu::Q8_0, e).unwrap();
        let rb_shd = refcpu::row_bytes(refcpu::Q8_0, ff).unwrap();
        let mode_ge = 5i32; // Q4_K
        let mode_de = 8i32; // Q5_K
        let mode_sh = 4i32; // Q8_0
        let nb_ge = (e / 256) as i32;  // gate/up cols = e = 2048 -> 8
        let nb_de = (ff / 256) as i32; // down cols = ff = 512 (512%256==0) -> 2

        // Expert tensors are only dereferenced by pointer arithmetic here, so
        // one small backing buffer per weight stands in for the 3D layout.
        let mut seed = 0x4a2bu64;
        let mut logits = random_f32s(n_expert, &mut seed);
        // Inject exact ties to exercise the tie-break (lower index wins).
        logits[37] = logits[199];
        logits[199] = logits[37].max(logits[199]);
        let x = random_f32s(e, &mut seed);
        let shexp_gate = random_f32s(e, &mut seed);

        // --- host oracle ---
        let probs: Vec<f32> = {
            let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut out: Vec<f32> = logits.iter().map(|&v| (v - mx).exp()).collect();
            let mut s = 0.0f32;
            for p in out.iter() {
                s += *p;
            }
            for p in out.iter_mut() {
                *p /= s;
            }
            out
        };
        let mut order: Vec<usize> = (0..n_expert).collect();
        order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap());
        let top: Vec<usize> = order[..n_used].to_vec();
        let mut wsum = 0.0f32;
        for &t in &top {
            wsum += probs[t];
        }
        let wsum_c = if wsum > 6.103515625e-5 { wsum } else { 6.103515625e-5 };
        let mut wgt_host = vec![0.0f32; n_slots];
        for (s, &t) in top.iter().enumerate() {
            wgt_host[s] = probs[t] / wsum_c;
        }
        let mut acc = 0.0f32;
        for i in 0..e {
            acc += shexp_gate[i] * x[i];
        }
        wgt_host[n_used] = 1.0 / (1.0 + (-acc).exp());

        let mut gu_cum_host = vec![0i32; n_gu + 1];
        for g in 1..=n_gu {
            gu_cum_host[g] = g as i32 * ff as i32;
        }
        let mut dn_cum_host = vec![0i32; n_dn + 1];
        for g in 1..=n_dn {
            dn_cum_host[g] = g as i32 * e as i32;
        }

        // --- device run ---
        let lb = Buffer::upload(&f32s_to_bytes(&logits)).unwrap();
        let xb = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
        let gb = Buffer::upload(&f32s_to_bytes(&shexp_gate)).unwrap();
        // Weight stand-ins: distinct pointers, real size not needed.
        let wgate = Buffer::alloc(64).unwrap();
        let wup = Buffer::alloc(64).unwrap();
        let wdown = Buffer::alloc(64).unwrap();
        let wshg = Buffer::alloc(64).unwrap();
        let wshu = Buffer::alloc(64).unwrap();
        let wshd = Buffer::alloc(64).unwrap();
        let guyb = Buffer::alloc(n_gu * ff * 4).unwrap();
        let dnyb = Buffer::alloc(n_dn * e * 4).unwrap();
        let actb = Buffer::alloc(n_used * ff * 4).unwrap();
        let idsb = Buffer::alloc(n_used * 4).unwrap();
        let wgtb = Buffer::alloc(n_slots * 4).unwrap();
        let descsb = Buffer::alloc(n_desc * std::mem::size_of::<GemvMultiDesc>()).unwrap();
        let gucumb = Buffer::alloc((n_gu + 1) * 4).unwrap();
        let dncumb = Buffer::alloc((n_dn + 1) * 4).unwrap();

        unsafe {
            moe_router(
                lb.ptr().cast(),
                xb.ptr().cast(),
                gb.ptr().cast(),
                wgate.ptr(),
                wup.ptr(),
                wdown.ptr(),
                wshg.ptr(),
                wshu.ptr(),
                wshd.ptr(),
                guyb.ptr().cast(),
                dnyb.ptr().cast(),
                actb.ptr().cast(),
                idsb.ptr().cast(),
                wgtb.ptr().cast(),
                descsb.ptr().cast(),
                gucumb.ptr().cast(),
                dncumb.ptr().cast(),
                n_expert,
                n_used,
                ff,
                e,
                rb_ge,
                rb_de,
                rb_shg,
                rb_shd,
                mode_ge,
                nb_ge,
                mode_de,
                nb_de,
                mode_sh,
            )
        }
        .unwrap();
        Device::synchronize().unwrap();

        let ids = bytes_to_i32s(&idsb.download().unwrap(), n_used);
        let top_i: Vec<i32> = top.iter().map(|&x| x as i32).collect();
        assert_eq!(ids, top_i, "top-k ids differ (tie-break or order)");
        let wgt = bytes_to_f32s(&wgtb.download().unwrap());
        for s in 0..n_slots {
            assert_eq!(
                wgt[s].to_bits(),
                wgt_host[s].to_bits(),
                "gate weight {s} differs: {:?} vs {:?}",
                wgt[s],
                wgt_host[s]
            );
        }
        assert_eq!(
            bytes_to_i32s(&gucumb.download().unwrap(), n_gu + 1),
            gu_cum_host,
            "gu row cum differs"
        );
        assert_eq!(
            bytes_to_i32s(&dncumb.download().unwrap(), n_dn + 1),
            dn_cum_host,
            "dn row cum differs"
        );

        // Descriptors: compare field-by-field against the host-built values.
        let descs = bytes_to_descs(&descsb.download().unwrap(), n_desc);
        for gi in 0..n_gu {
            let slot = gi / 2;
            let is_up = gi % 2 == 1;
            let d = &descs[gi];
            assert_eq!(d.rows as usize, ff, "gu rows");
            assert_eq!(d.cols as usize, e, "gu cols");
            assert_eq!(d.x as usize, xb.ptr() as usize, "gu x ptr");
            assert_eq!(
                d.y as usize,
                (guyb.ptr() as usize) + gi * ff * 4,
                "gu y ptr at group {gi}"
            );
            if slot < n_used {
                assert_eq!(d.row_bytes as usize, rb_ge, "gu expert row_bytes");
                assert_eq!(d.mode, mode_ge, "gu expert mode");
                assert_eq!(d.n_blocks, nb_ge, "gu expert n_blocks");
                let base = if is_up { wup.ptr() } else { wgate.ptr() };
                // Host offset is r0 * row_bytes with r0 = e_id * ff (rows per
                // expert), mirroring GemvReq { r0: e_id * ff, .. }.
                let want = (base as usize) + top[slot] * ff * rb_ge;
                assert_eq!(d.w as usize, want, "gu w base group {gi}");
            } else {
                let base = if is_up { wshu.ptr() } else { wshg.ptr() };
                assert_eq!(d.w as usize, base as usize, "gu shared w base group {gi}");
                assert_eq!(d.row_bytes as usize, rb_shg, "gu shared row_bytes");
                assert_eq!(d.mode, mode_sh, "gu shared mode");
                assert_eq!(d.n_blocks, 0, "gu shared n_blocks");
            }
        }
        for g in 0..n_dn {
            let d = &descs[n_gu + g];
            assert_eq!(d.rows as usize, e, "dn rows");
            assert_eq!(d.cols as usize, ff, "dn cols");
            assert_eq!(d.row_bytes as usize, if g < n_used { rb_de } else { rb_shd }, "dn row_bytes");
            assert_eq!(d.mode, if g < n_used { mode_de } else { mode_sh }, "dn mode");
            assert_eq!(d.n_blocks, if g < n_used { nb_de } else { 0 }, "dn n_blocks");
            assert_eq!(
                d.x as usize,
                (actb.ptr() as usize) + g * ff * 4,
                "dn x ptr group {g}"
            );
            assert_eq!(
                d.y as usize,
                (dnyb.ptr() as usize) + g * e * 4,
                "dn y ptr group {g}"
            );
            if g < n_used {
                // Host offset is r0 * row_bytes with r0 = e_id * e (rows per
                // expert), mirroring GemvReq { r0: e_id * e, .. }.
                let want = (wdown.ptr() as usize) + top[g] * e * rb_de;
                assert_eq!(d.w as usize, want, "dn w base group {g}");
            } else {
                assert_eq!(d.w as usize, wshd.ptr() as usize, "dn shared w base");
            }
        }
        eprintln!("moe_router: bit-exact vs host (ids, weights, cums, {n_desc} descs)");
    }

    /// T-033 diagnosis: time `moe_router_kernel` standalone (deep queue,
    /// back-to-back launches, event pairs) and bisect its serial sections via
    /// the runtime knobs: `e` scales the shared-gate left fold (2048 adds),
    /// `n_used` the top-k slot loop, `n_expert` the softmax sum. If the
    /// isolated "real" config matches the in-sequence ~34 us, the kernel
    /// itself is slow; if it is far lower, the in-context span is dominated
    /// by launch/queue overhead and the fix is elsewhere.
    #[test]
    #[ignore]
    fn moe_router_kernel_iso_timing() {
        let Some(_dev) = gpu_or_skip() else { return };
        let ff = 512usize;

        let mut seed = 0x4a2bu64;
        let logits = random_f32s(256, &mut seed);
        let x = random_f32s(2048, &mut seed);
        let shexp_gate = random_f32s(2048, &mut seed);

        let lb = Buffer::upload(&f32s_to_bytes(&logits)).unwrap();
        let xb = Buffer::upload(&f32s_to_bytes(&x)).unwrap();
        let gb = Buffer::upload(&f32s_to_bytes(&shexp_gate)).unwrap();
        // Weight stand-ins: the kernel only does pointer arithmetic on them.
        let wgate = Buffer::alloc(64).unwrap();
        let wup = Buffer::alloc(64).unwrap();
        let wdown = Buffer::alloc(64).unwrap();
        let wshg = Buffer::alloc(64).unwrap();
        let wshu = Buffer::alloc(64).unwrap();
        let wshd = Buffer::alloc(64).unwrap();
        let guyb = Buffer::alloc(18 * ff * 4).unwrap();
        let dnyb = Buffer::alloc(9 * 2048 * 4).unwrap();
        let actb = Buffer::alloc(8 * ff * 4).unwrap();
        let idsb = Buffer::alloc(8 * 4).unwrap();
        let wgtb = Buffer::alloc(9 * 4).unwrap();
        let descsb = Buffer::alloc(27 * std::mem::size_of::<GemvMultiDesc>()).unwrap();
        let gucumb = Buffer::alloc(19 * 4).unwrap();
        let dncumb = Buffer::alloc(10 * 4).unwrap();

        let rb_ge = refcpu::row_bytes(refcpu::Q4_K, 2048).unwrap();
        let rb_de = refcpu::row_bytes(refcpu::Q5_K, ff).unwrap();
        let rb_shg = refcpu::row_bytes(refcpu::Q8_0, 2048).unwrap();
        let rb_shd = refcpu::row_bytes(refcpu::Q8_0, ff).unwrap();

        let measure = |name: &str, n_expert: usize, n_used: usize, e: usize| {
            let iters = 2000usize;
            // Warmup.
            for _ in 0..10 {
                unsafe {
                    moe_router(
                        lb.ptr().cast(), xb.ptr().cast(), gb.ptr().cast(),
                        wgate.ptr(), wup.ptr(), wdown.ptr(), wshg.ptr(), wshu.ptr(), wshd.ptr(),
                        guyb.ptr().cast(), dnyb.ptr().cast(), actb.ptr().cast(),
                        idsb.ptr().cast(), wgtb.ptr().cast(), descsb.ptr().cast(),
                        gucumb.ptr().cast(), dncumb.ptr().cast(),
                        n_expert, n_used, ff, e,
                        rb_ge, rb_de, rb_shg, rb_shd,
                        5, 8, 8, 2, 4,
                    ).unwrap();
                }
            }
            Device::synchronize().unwrap();
            let starts: Vec<Event> = (0..iters).map(|_| Event::new().unwrap()).collect();
            let ends: Vec<Event> = (0..iters).map(|_| Event::new().unwrap()).collect();
            let t0 = std::time::Instant::now();
            for i in 0..iters {
                starts[i].record().unwrap();
                unsafe {
                    moe_router(
                        lb.ptr().cast(), xb.ptr().cast(), gb.ptr().cast(),
                        wgate.ptr(), wup.ptr(), wdown.ptr(), wshg.ptr(), wshu.ptr(), wshd.ptr(),
                        guyb.ptr().cast(), dnyb.ptr().cast(), actb.ptr().cast(),
                        idsb.ptr().cast(), wgtb.ptr().cast(), descsb.ptr().cast(),
                        gucumb.ptr().cast(), dncumb.ptr().cast(),
                        n_expert, n_used, ff, e,
                        rb_ge, rb_de, rb_shg, rb_shd,
                        5, 8, 8, 2, 4,
                    ).unwrap();
                }
                ends[i].record().unwrap();
            }
            Device::synchronize().unwrap();
            let wall = t0.elapsed().as_secs_f64();
            let mut el: Vec<f32> = (0..iters)
                .map(|i| ends[i].elapsed_ms_since(&starts[i]).unwrap())
                .collect();
            el.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let mean = el.iter().sum::<f32>() / iters as f32;
            eprintln!(
                "  {name:<28} mean={mean:>6.1} us  p50={:.1}  p90={:.1}  max={:.1}  wall/launch={:.1} us",
                el[el.len() / 2] * 1e3,
                el[(el.len() as f32 * 0.9) as usize] * 1e3,
                el[el.len() - 1] * 1e3,
                wall * 1e6 / iters as f64,
            );
        };

        eprintln!("moe_router_kernel isolated (grid 1 x block 256):");
        measure("real (256,8,ff512,e2048)", 256, 8, 2048);
        measure("e=256 (fold 256 adds)", 256, 8, 256);
        measure("e=64  (fold 64 adds)", 256, 8, 64);
        measure("e=1   (fold ~none)", 256, 8, 1);
        measure("used=1 (topk 1 slot)", 256, 1, 2048);
        measure("nexp=16 (sum 16 adds)", 16, 8, 2048);
        measure("min (1,1,e1)", 1, 1, 1);

        // Calibration floor: a trivial 1-thread kernel launch through the same
        // event-pair path (launch overhead in a deep queue).
        let outb = Buffer::alloc(4).unwrap();
        let iters = 2000usize;
        for _ in 0..10 {
            unsafe { dev_expf(xb.ptr().cast(), outb.ptr().cast(), 1) }.unwrap();
        }
        Device::synchronize().unwrap();
        let starts: Vec<Event> = (0..iters).map(|_| Event::new().unwrap()).collect();
        let ends: Vec<Event> = (0..iters).map(|_| Event::new().unwrap()).collect();
        for i in 0..iters {
            starts[i].record().unwrap();
            unsafe { dev_expf(xb.ptr().cast(), outb.ptr().cast(), 1) }.unwrap();
            ends[i].record().unwrap();
        }
        Device::synchronize().unwrap();
        let el: Vec<f32> = (0..iters)
            .map(|i| ends[i].elapsed_ms_since(&starts[i]).unwrap())
            .collect();
        let mean = el.iter().sum::<f32>() / iters as f32;
        eprintln!("  {:<28} mean={:.1} us  (1-thread dev_expf floor)", "floor (dev_expf n=1)", mean * 1e3);
    }

    fn bytes_to_i32s(b: &[u8], n: usize) -> Vec<i32> {
        let mut out = vec![0i32; n];
        for i in 0..n {
            out[i] = i32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap());
        }
        out
    }

    fn bytes_to_descs(b: &[u8], n: usize) -> Vec<GemvMultiDesc> {
        let sz = std::mem::size_of::<GemvMultiDesc>();
        (0..n)
            .map(|i| unsafe { std::ptr::read_unaligned(b[i * sz..].as_ptr().cast::<GemvMultiDesc>()) })
            .collect()
    }

}
