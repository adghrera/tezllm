//! Qwen4-35B (`qwen4exp`) weights, kept host-resident in their on-disk
//! (quantized) layout for the CPU reference forward pass.
//!
//! Mirrors [`crate::cpu`]'s `HostTensor`: quantized bytes + a `refcpu::gemv`
//! that dequantizes on the fly. 3-D expert tensors (`ffn_{gate,up,down}_exps`)
//! are stored as the equivalent 2-D matrix (leading dims collapsed into rows),
//! which is exactly their contiguous byte layout.

use std::cell::RefCell;
use std::ffi::c_void;

use tezllm_gguf::{GGUFType, GgufFile};
use tezllm_hip::{gemv_mode_of, GemvMultiDesc, GemvMultiDescQ, refcpu, Buffer};

use crate::weights::hip_dtype;
use crate::{CoreError, Result};

// --- optional GEMV profiling (TEZLLM_PROFILE=1) -----------------------------
// Accumulates wall time spent inside the GPU GEMV paths (single + batched),
// so a driver can subtract it from the total forward time to get the
// host-side (CPU logic + allocations) share. The env var is checked once;
// the counters are relaxed atomics. Zero overhead in normal runs beyond one
// OnceLock deref per GEMV call.
static PROFILE_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static PROFILE_SINGLE_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROFILE_BATCH_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROFILE_SINGLE_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static PROFILE_BATCH_CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// Per-component GEMV attribution: forward.rs tags the current phase
// (SSM / attn / MoE / hyper-conn / PLE / head) and every GEMV call adds its
// time to the tagged component's bucket.
pub const PROFILE_COMP_NONE: u32 = 0;
pub const PROFILE_COMP_SSM: u32 = 1;
pub const PROFILE_COMP_ATTN: u32 = 2;
pub const PROFILE_COMP_MOE: u32 = 3;
pub const PROFILE_COMP_HC: u32 = 4;
pub const PROFILE_COMP_PLE: u32 = 5;
pub const PROFILE_COMP_HEAD: u32 = 6;
pub const PROFILE_N_COMP: usize = 7;

pub const PROFILE_COMP_NAMES: [&str; PROFILE_N_COMP] =
    ["none", "ssm", "attn", "moe", "hc", "ple", "head"];

static PROFILE_COMP_NS: [std::sync::atomic::AtomicU64; PROFILE_N_COMP] =
    [const { std::sync::atomic::AtomicU64::new(0) }; PROFILE_N_COMP];
static PROFILE_COMP_CALLS: [std::sync::atomic::AtomicU64; PROFILE_N_COMP] =
    [const { std::sync::atomic::AtomicU64::new(0) }; PROFILE_N_COMP];
/// Weight bytes read per component (rows × row_bytes), for implied bandwidth.
static PROFILE_COMP_BYTES: [std::sync::atomic::AtomicU64; PROFILE_N_COMP] =
    [const { std::sync::atomic::AtomicU64::new(0) }; PROFILE_N_COMP];

thread_local! {
    static PROFILE_COMPONENT: std::cell::Cell<u32> = const { std::cell::Cell::new(PROFILE_COMP_NONE) };
}

/// Per-call-type log (TEZLLM_PROFILE_CALLS=1, implies TEZLLM_PROFILE): every
/// GEMV call's time/bytes are aggregated by (component, single/batch, rows,
/// dtype/group-count) and dumped by [`profile_dump_calls`], so a driver can
/// see which call shapes dominate and at what effective bandwidth.
static PROFILE_CALLS_LOG_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
static PROFILE_CALL_LOG: std::sync::Mutex<Option<std::collections::HashMap<(u32, u8, u32, i32, u32), (u64, u64, u64)>>> =
    std::sync::Mutex::new(None);

fn profile_calls_log_on() -> bool {
    *PROFILE_CALLS_LOG_ON.get_or_init(|| std::env::var_os("TEZLLM_PROFILE_CALLS").is_some())
}

/// kind: 0 = single, 1 = batch. value: (count, ns, bytes).
fn profile_log_call(kind: u8, rows: u32, dtype: i32, groups: u32, ns: u64, bytes: u64) {
    if !profile_calls_log_on() {
        return;
    }
    let comp = profile_component_now();
    let mut guard = PROFILE_CALL_LOG.lock().unwrap();
    let map = guard.get_or_insert_with(std::collections::HashMap::new);
    let entry = map.entry((comp, kind, rows, dtype, groups)).or_insert((0, 0, 0));
    entry.0 += 1;
    entry.1 += ns;
    entry.2 += bytes;
}

/// Dump the per-call-type log, slowest first. Meaningful only when
/// `TEZLLM_PROFILE_CALLS` was set.
pub fn profile_dump_calls() -> String {
    let guard = PROFILE_CALL_LOG.lock().unwrap();
    let Some(map) = guard.as_ref() else {
        return "  (no call log: set TEZLLM_PROFILE_CALLS=1)\n".to_string();
    };
    let mut rows: Vec<(&_, &(u64, u64, u64))> = map.iter().collect();
    rows.sort_by_key(|&(_, &(c, _, _))| std::cmp::Reverse(c));
    let mut out = String::from("  comp kind  rows  dtype grp   count    total_ms     avg_us   bytes/call   GB/s\n");
    for (&(comp, kind, rows_n, dtype, groups), &(count, ns, bytes)) in rows.iter() {
        let comp_name = weights_comp_name(comp);
        let gbs = if ns > 0 { (bytes as f64 / 1e9) / (ns as f64 / 1e9) } else { 0.0 };
        out.push_str(&format!(
            "  {comp_name:<5} {} {rows_n:>6} {dtype:>5} {groups:>3} {count:>7} {:>10.1} {:>9.1} {:>12.0} {:>7.0}\n",
            if kind == 0 { 'S' } else { 'B' },
            ns as f64 / 1e6,
            ns as f64 / count as f64 / 1e3,
            bytes as f64 / count as f64,
            gbs
        ));
    }
    out
}

fn weights_comp_name(id: u32) -> &'static str {
    PROFILE_COMP_NAMES.get(id as usize).copied().unwrap_or("?")
}

fn profile_on() -> bool {
    *PROFILE_ON.get_or_init(|| {
        std::env::var_os("TEZLLM_PROFILE").is_some() || std::env::var_os("TEZLLM_PROFILE_CALLS").is_some()
    })
}

/// Whether GEMV profiling is enabled (`TEZLLM_PROFILE` set).
pub fn profile_enabled() -> bool {
    profile_on()
}

/// Tag subsequent GEMV calls with component `id` until the next call. No-op
/// unless `TEZLLM_PROFILE` is set.
pub fn profile_set_component(id: u32) {
    if profile_on() {
        PROFILE_COMPONENT.with(|c| c.set(id));
    }
}

fn profile_component_now() -> u32 {
    PROFILE_COMPONENT.with(|c| c.get())
}

fn profile_accum_component(ns: u64, bytes: u64) {
    let id = profile_component_now() as usize;
    if id < PROFILE_N_COMP {
        PROFILE_COMP_NS[id].fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
        PROFILE_COMP_CALLS[id].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        PROFILE_COMP_BYTES[id].fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
    }
}

/// Reset the GEMV profiling counters (call right before the phase to measure).
pub fn profile_reset() {
    use std::sync::atomic::Ordering::Relaxed;
    PROFILE_SINGLE_NS.store(0, Relaxed);
    PROFILE_BATCH_NS.store(0, Relaxed);
    PROFILE_SINGLE_CALLS.store(0, Relaxed);
    PROFILE_BATCH_CALLS.store(0, Relaxed);
    for i in 0..PROFILE_N_COMP {
        PROFILE_COMP_NS[i].store(0, Relaxed);
        PROFILE_COMP_CALLS[i].store(0, Relaxed);
        PROFILE_COMP_BYTES[i].store(0, Relaxed);
    }
    *PROFILE_CALL_LOG.lock().unwrap() = None;
}

/// Total GEMV time accumulated since the last [`profile_reset`], in seconds.
pub fn profile_gemv_secs() -> f64 {
    use std::sync::atomic::Ordering::Relaxed;
    (PROFILE_SINGLE_NS.load(Relaxed) + PROFILE_BATCH_NS.load(Relaxed)) as f64 / 1e9
}

/// GEMV time, call count and weight bytes for one component
/// (see `PROFILE_COMP_NAMES`).
pub fn profile_component_stats(id: u32) -> (f64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (
        PROFILE_COMP_NS[id as usize].load(Relaxed) as f64 / 1e9,
        PROFILE_COMP_CALLS[id as usize].load(Relaxed),
        PROFILE_COMP_BYTES[id as usize].load(Relaxed),
    )
}

/// One-line GEMV profiling report (meaningful only when `TEZLLM_PROFILE` was set).
pub fn profile_report() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let single = PROFILE_SINGLE_NS.load(Relaxed) as f64 / 1e9;
    let batch = PROFILE_BATCH_NS.load(Relaxed) as f64 / 1e9;
    let sc = PROFILE_SINGLE_CALLS.load(Relaxed);
    let bc = PROFILE_BATCH_CALLS.load(Relaxed);
    format!(
        "gemv: single {single:.3}s / {sc} calls, batch {batch:.3}s / {bc} calls, total {:.3}s",
        single + batch
    )
}

/// Device-resident backing for a [`HostTensor`]: the quantized weight matrix
/// plus per-launch scratch input/output buffers. Present only when the tensor
/// is driven by the HIP GEMV kernels; `HostTensor::gpu == None` keeps the pure
/// CPU (`refcpu`) path bit-identical to before.
pub struct GpuTensor {
    /// Quantized weights, `rows*cols` in on-disk layout (device memory).
    /// When `row_pitch > 0` the rows were repacked at that byte stride
    /// (T-033 padded upload) instead of the native `refcpu::row_bytes`.
    pub w: Buffer,
    /// T-033: on-device row stride in bytes; 0 = native layout.
    pub row_pitch: usize,
    /// Scratch input vector, `cols` floats.
    pub x: Buffer,
    /// Scratch output vector, `rows` floats.
    pub y: Buffer,
    /// Pinned staging for the input upload (`cols` floats).
    pub x_pin: RefCell<tezllm_hip::Pinned>,
    /// Pinned staging for the output download (`rows` floats).
    pub y_pin: RefCell<tezllm_hip::Pinned>,
    /// Batched-GEMM scratch: up to `MAX_GEMM_TOKENS` inputs/outputs.
    pub xb: Buffer,
    pub yb: Buffer,
    pub xb_pin: RefCell<tezllm_hip::Pinned>,
    pub yb_pin: RefCell<tezllm_hip::Pinned>,
    /// Fast-GEMM (T-021) scratch: int8-quantized `xb` rows + per-32 scales.
    pub qx: Buffer,
    pub qxs: Buffer,
}

pub(crate) fn f32_slice_to_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub(crate) fn bytes_to_f32_slice(b: &[u8]) -> Vec<f32> {
    b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
}

/// Whether the fast sudot4 GEMM/GEMV path (T-021) applies: the
/// `TEZLLM_QWEN4_GEMM_FAST=1` env flag (default off) plus a dtype/shape
/// the fast kernels cover. Q4_K/Q6_K only: the Q8_0 warp kernels are
/// already at the DRAM roofline and the staged variant does not beat
/// them (see `docs/BENCHMARKS.md`). `cols` must be a multiple of 256.
/// Qwen4-only: the Qwen3 engine never calls these helpers.
pub(crate) fn gemm_fast_enabled(dtype: i32, cols: usize) -> bool {
    std::env::var("TEZLLM_QWEN4_GEMM_FAST").is_ok()
        && matches!(dtype, 12 | 14)
        && cols % 256 == 0
}

/// T-033: repack the F32 MoE router rows at a +512 B pitch to dodge
/// memory-partition camping (default ON; `TEZLLM_QWEN4_ROUTER_PAD=0`
/// disables). See [`HostTensor::upload_gpu_padded`].
pub(crate) fn router_pad_enabled() -> bool {
    std::env::var("TEZLLM_QWEN4_ROUTER_PAD").map(|v| v != "0").unwrap_or(true)
}

/// A 2-D weight tensor resident in host memory, kept in its on-disk
/// (quantized) layout. Row `o` occupies `bytes[o*rb .. (o+1)*rb]` with
/// `rb = refcpu::row_bytes(dtype, cols)`.
pub struct HostTensor {
    pub bytes: Vec<u8>,
    pub dtype: i32,
    pub rows: usize,
    pub cols: usize,
    /// Optional device backing; when `Some`, [`HostTensor::gemv`] /
    /// [`HostTensor::gemv_rows`] run the HIP GEMV kernels instead of `refcpu`.
    pub gpu: Option<GpuTensor>,
}

impl HostTensor {
    fn dtype_of(_f: &GgufFile, name: &str, t_dtype: GGUFType) -> Result<i32> {
        hip_dtype(t_dtype).ok_or_else(|| CoreError::UnsupportedDtype {
            name: name.to_string(),
            dtype: t_dtype as u32,
        })
    }

    /// Load a 1-D or 2-D tensor as-is.
    pub fn load(f: &GgufFile, name: &str) -> Result<Self> {
        let t = f.require_tensor(name)?;
        let bytes = f.tensor_data(t)?.to_vec();
        let (rows, cols) = t.rows_cols()?;
        let dtype = Self::dtype_of(f, name, t.dtype)?;
        Ok(Self { bytes, dtype, rows: rows as usize, cols: cols as usize, gpu: None })
    }

    /// Load a 3-D tensor `[e, a, b]` as the 2-D matrix `[e*a, b]` (its
    /// contiguous byte layout). Used for the per-expert weights, where expert
    /// `e` occupies rows `[e*a, (e+1)*a)`.
    pub fn load_3d(f: &GgufFile, name: &str) -> Result<Self> {
        let t = f.require_tensor(name)?;
        let bytes = f.tensor_data(t)?.to_vec();
        let dtype = Self::dtype_of(f, name, t.dtype)?;
        if t.shape.len() != 3 {
            return Err(CoreError::Config(format!(
                "`{name}`: expected a 3-D tensor, got {} dims",
                t.shape.len()
            )));
        }
        let e = t.shape[0] as usize;
        let a = t.shape[1] as usize;
        let b = t.shape[2] as usize;
        Ok(Self { bytes, dtype, rows: e * a, cols: b, gpu: None })
    }

    /// `y = W·x` (one token). Parallel across output rows. Uses the HIP GEMV
    /// kernels when this tensor has device backing, else the CPU `refcpu` path.
    pub fn gemv(&self, x: &[f32]) -> Vec<f32> {
        match &self.gpu {
            Some(g) => self.gpu_gemv(g, 0, self.rows, x),
            None => gemv_parallel(&self.bytes, self.dtype, self.rows, self.cols, x),
        }
    }

    /// The `rows` slice `[r0, r1)` of this matrix as one GEMV (for one expert's
    /// block of rows). `x` must have `cols` elements.
    pub fn gemv_rows(&self, r0: usize, r1: usize, x: &[f32]) -> Vec<f32> {
        match &self.gpu {
            Some(g) => self.gpu_gemv(g, r0, r1, x),
            None => {
                let rb = refcpu::row_bytes(self.dtype, self.cols).expect("row_bytes");
                gemv_parallel(&self.bytes[r0 * rb..r1 * rb], self.dtype, r1 - r0, self.cols, x)
            }
        }
    }

    /// GPU GEMV over rows `[r0, r1)` of this tensor's device matrix: copy `x`
    /// into the scratch input, launch the kernel over the row slice, then copy
    /// the `r1-r0` outputs back. The weight base is offset by `r0*rb` so the
    /// kernel's per-row addressing matches a standalone `[r1-r0, cols]` matrix.
    ///
    /// No explicit `Device::synchronize()`: both copies are synchronous
    /// `hipMemcpy` on the default stream, so the H2D copy is ordered before the
    /// kernel and the D2H copy after it — a pipeline drain per launch (~1400
    /// launches/token) would cost more than the kernels themselves.
    fn gpu_gemv(&self, g: &GpuTensor, r0: usize, r1: usize, x: &[f32]) -> Vec<f32> {
        if !profile_on() {
            return self.gpu_gemv_inner(g, r0, r1, x);
        }
        let t0 = std::time::Instant::now();
        let out = self.gpu_gemv_inner(g, r0, r1, x);
        let ns = t0.elapsed().as_nanos() as u64;
        PROFILE_SINGLE_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
        PROFILE_SINGLE_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let rb = refcpu::row_bytes(self.dtype, self.cols).unwrap_or(0) as u64;
        let bytes = (r1 - r0) as u64 * rb;
        profile_accum_component(ns, bytes);
        profile_log_call(0, (r1 - r0) as u32, self.dtype, 0, ns, bytes);
        out
    }

    fn gpu_gemv_inner(&self, g: &GpuTensor, r0: usize, r1: usize, x: &[f32]) -> Vec<f32> {
        let rows = r1 - r0;
        let stride = self.dev_row_stride(g);
        // Stage through pinned memory: memcpy host->pinned, then a direct DMA
        // copy. Pageable hipMemcpy pays a driver staging copy per call.
        g.x_pin.borrow_mut().store(&f32_slice_to_bytes(x)).expect("gpu gemv: stage x");
        g.x.copy_from_pinned(&g.x_pin.borrow(), x.len() * 4).expect("gpu gemv: upload x");
        let w_base = unsafe { (g.w.ptr() as *mut u8).add(r0 * stride) } as *const c_void;
        if g.row_pitch > 0 {
            // T-033 padded-pitch tensor (router): pitch-aware GEMV.
            unsafe {
                tezllm_hip::gemv_pitch(
                    w_base, self.dtype, rows, self.cols,
                    g.x.ptr().cast::<f32>(), g.y.ptr().cast::<f32>(), stride,
                )
            }
            .expect("gpu gemv: launch (padded)");
        } else if gemm_fast_enabled(self.dtype, self.cols) {
            // Fast sudot4 path (T-021) via the B=1 GEMM kernel; fall back
            // to the plain GEMV on any error.
            let fast = unsafe {
                tezllm_hip::gemm_fast(
                    w_base, self.dtype, rows, self.cols,
                    g.x.ptr().cast::<f32>(), g.y.ptr().cast::<f32>(), 1,
                    g.qx.ptr().cast::<i8>(), g.qxs.ptr().cast::<f32>(),
                )
            };
            if fast.is_err() {
                unsafe {
                    tezllm_hip::gemv(
                        w_base, self.dtype, rows, self.cols,
                        g.x.ptr().cast::<f32>(), g.y.ptr().cast::<f32>(),
                    )
                }
                .expect("gpu gemv: launch");
            }
        } else {
            unsafe {
                tezllm_hip::gemv(
                    w_base, self.dtype, rows, self.cols,
                    g.x.ptr().cast::<f32>(), g.y.ptr().cast::<f32>(),
                )
            }
            .expect("gpu gemv: launch");
        }
        g.y.download_to_pinned(&mut g.y_pin.borrow_mut(), rows * 4).expect("gpu gemv: download y");
        bytes_to_f32_slice(&g.y_pin.borrow().take(rows * 4))
    }

    /// `y = W·x` where `x` is already a device buffer (no H2D upload); the
    /// result is downloaded. Used to chain a GEMV straight off a device
    /// producer (e.g. the SSM step's normed output).
    pub fn gemv_from_device(&self, x_dev: *const f32) -> Result<Vec<f32>> {
        let g = self.gpu.as_ref().ok_or_else(|| {
            CoreError::Config("gemv_from_device: tensor has no device backing".into())
        })?;
        if g.row_pitch > 0 {
            // T-033 padded-pitch tensor (router): pitch-aware GEMV.
            unsafe {
                tezllm_hip::gemv_pitch(
                    g.w.ptr(),
                    self.dtype,
                    self.rows,
                    self.cols,
                    x_dev,
                    g.y.ptr().cast::<f32>(),
                    g.row_pitch,
                )
            }
            .expect("gpu gemv_from_device: launch (padded)");
            g.y.download_to_pinned(&mut g.y_pin.borrow_mut(), self.rows * 4)
                .expect("gpu gemv_from_device: download y");
            return Ok(bytes_to_f32_slice(&g.y_pin.borrow().take(self.rows * 4)));
        }
        let rb = refcpu::row_bytes(self.dtype, self.cols).expect("row_bytes");
        if gemm_fast_enabled(self.dtype, self.cols) {
            // Fast sudot4 path (T-021) via the B=1 GEMM kernel; fall back
            // to the plain GEMV on any error.
            let fast = unsafe {
                tezllm_hip::gemm_fast(
                    g.w.ptr(),
                    self.dtype,
                    self.rows,
                    self.cols,
                    x_dev,
                    g.y.ptr().cast::<f32>(),
                    1,
                    g.qx.ptr().cast::<i8>(),
                    g.qxs.ptr().cast::<f32>(),
                )
            };
            if fast.is_err() {
                unsafe {
                    tezllm_hip::gemv(
                        g.w.ptr(),
                        self.dtype,
                        self.rows,
                        self.cols,
                        x_dev,
                        g.y.ptr().cast::<f32>(),
                    )
                }
                .expect("gpu gemv_from_device: launch");
            }
        } else {
            unsafe {
                tezllm_hip::gemv(
                    g.w.ptr(),
                    self.dtype,
                    self.rows,
                    self.cols,
                    x_dev,
                    g.y.ptr().cast::<f32>(),
                )
            }
            .expect("gpu gemv_from_device: launch");
        }
        g.y.download_to_pinned(&mut g.y_pin.borrow_mut(), self.rows * 4)
            .expect("gpu gemv_from_device: download y");
        Ok(bytes_to_f32_slice(&g.y_pin.borrow().take(self.rows * 4)))
    }

    /// T-032: `y = W·x` where both `x` and `y` are device buffers — no host
    /// round trip. Mirrors [`Self::gpu_gemv_inner`]'s kernel selection exactly
    /// (same `gemm_fast` check with plain-GEMV fallback) over the full row
    /// range, so the bits match the host-input path for identical input
    /// values. `y_dev` is the caller's device buffer (`rows` floats).
    pub fn gemv_dev_to_dev(&self, x_dev: *const f32, y_dev: *mut f32) -> Result<()> {
        let g = self.gpu.as_ref().ok_or_else(|| {
            CoreError::Config("gemv_dev_to_dev: tensor has no device backing".into())
        })?;
        let rows = self.rows;
        if g.row_pitch > 0 {
            // T-033 padded-pitch tensor (router): pitch-aware GEMV. The
            // gemm_fast path does not take a pitch; F32 is never fast-
            // eligible anyway, so this is the only branch that matters.
            return unsafe {
                tezllm_hip::gemv_pitch(
                    g.w.ptr(), self.dtype, rows, self.cols, x_dev, y_dev, g.row_pitch,
                )
            }
            .map_err(CoreError::Hip);
        }
        if gemm_fast_enabled(self.dtype, self.cols) {
            // Fast sudot4 path (T-021) via the B=1 GEMM kernel; fall back
            // to the plain GEMV on any error.
            let fast = unsafe {
                tezllm_hip::gemm_fast(
                    g.w.ptr(),
                    self.dtype,
                    rows,
                    self.cols,
                    x_dev,
                    y_dev,
                    1,
                    g.qx.ptr().cast::<i8>(),
                    g.qxs.ptr().cast::<f32>(),
                )
            };
            if fast.is_ok() {
                return Ok(());
            }
        }
        unsafe { tezllm_hip::gemv(g.w.ptr(), self.dtype, rows, self.cols, x_dev, y_dev) }
            .map_err(CoreError::Hip)
    }

    /// Upload this tensor's weights to the device and allocate the scratch
    /// input/output buffers. After this, [`Self::gemv`] / [`Self::gemv_rows`]
    /// run the HIP GEMV kernels instead of the CPU path.
    pub fn upload_gpu(&mut self) -> Result<()> {
        let g = Self::gpu_tensor_from(&self.bytes, self.rows, self.cols, 0)?;
        self.gpu = Some(g);
        Ok(())
    }

    /// T-033: upload with a padded device row pitch (`row_pitch` >= native
    /// `row_bytes`). Row `r` is copied to `dst[r*row_pitch .. r*row_pitch +
    /// rb]`; gap bytes are zero. Device-side GEMV entry points then address
    /// rows at the padded pitch; values and reduction order are unchanged,
    /// so outputs are bit-identical to [`Self::upload_gpu`]. Used for the F32
    /// MoE router, whose native 8192 B rows land exactly on memory-partition
    /// boundaries (cold-pool 81 GB/s vs ~160 GB/s with a +512 B pitch).
    pub fn upload_gpu_padded(&mut self, row_pitch: usize) -> Result<()> {
        let rb = refcpu::row_bytes(self.dtype, self.cols).expect("row_bytes");
        if row_pitch < rb {
            return Err(CoreError::Config(format!(
                "upload_gpu_padded: pitch {row_pitch} < row_bytes {rb}"
            )));
        }
        let mut bytes = vec![0u8; self.rows * row_pitch];
        for r in 0..self.rows {
            bytes[r * row_pitch..r * row_pitch + rb]
                .copy_from_slice(&self.bytes[r * rb..(r + 1) * rb]);
        }
        let g = Self::gpu_tensor_from(&bytes, self.rows, self.cols, row_pitch)?;
        self.gpu = Some(g);
        Ok(())
    }

    fn gpu_tensor_from(bytes: &[u8], rows: usize, cols: usize, row_pitch: usize) -> Result<GpuTensor> {
        let w = Buffer::upload(bytes)?;
        let x = Buffer::alloc(cols * 4)?;
        let y = Buffer::alloc(rows * 4)?;
        let x_pin = RefCell::new(tezllm_hip::Pinned::alloc(cols * 4)?);
        let y_pin = RefCell::new(tezllm_hip::Pinned::alloc(rows * 4)?);
        let xb = Buffer::alloc(MAX_GEMM_TOKENS * cols * 4)?;
        let yb = Buffer::alloc(MAX_GEMM_TOKENS * rows * 4)?;
        let xb_pin = RefCell::new(tezllm_hip::Pinned::alloc(MAX_GEMM_TOKENS * cols * 4)?);
        let yb_pin = RefCell::new(tezllm_hip::Pinned::alloc(MAX_GEMM_TOKENS * rows * 4)?);
        let qx = Buffer::alloc(MAX_GEMM_TOKENS * cols)?;
        let qxs = Buffer::alloc(MAX_GEMM_TOKENS * cols / 32 * 4)?;
        Ok(GpuTensor { w, row_pitch, x, y, x_pin, y_pin, xb, yb, xb_pin, yb_pin, qx, qxs })
    }

    /// Device row stride for `g`: the padded pitch when uploaded padded
    /// (T-033), else the native `row_bytes`.
    fn dev_row_stride(&self, g: &GpuTensor) -> usize {
        if g.row_pitch > 0 {
            g.row_pitch
        } else {
            refcpu::row_bytes(self.dtype, self.cols).expect("row_bytes")
        }
    }

    /// GEMM over rows `[r0, r1)` with one input per token: returns
    /// `xs.len()` output vectors (each `r1 - r0` floats). The token count
    /// is padded to the kernel's power-of-two sizes (1, 2, 4, 8) by
    /// repeating the last input; padded outputs are dropped. On the CPU
    /// path this is just `gemv_rows` per input.
    pub fn gemm_rows(&self, r0: usize, r1: usize, xs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        let Some(g) = self.gpu.as_ref() else {
            return xs.iter().map(|x| Ok(self.gemv_rows(r0, r1, x))).collect();
        };
        let rows = r1 - r0;
        let n = xs.len();
        assert!((1..=MAX_GEMM_TOKENS).contains(&n), "gemm_rows: {n} tokens");
        if g.row_pitch > 0 {
            // T-033 padded-pitch tensor (router): no batched padded GEMM —
            // one pitch-aware GEMV per token. Only the host-prefill fallback
            // (TEZLLM_DEV_RES=0) reaches this with the router.
            let mut out = Vec::with_capacity(n);
            for x in xs.iter() {
                out.push(self.gpu_gemv_inner(g, r0, r1, x));
            }
            return Ok(out);
        }
        let padded = n.next_power_of_two();
        let rb = refcpu::row_bytes(self.dtype, self.cols).expect("row_bytes");
        let mut flat: Vec<f32> = Vec::with_capacity(padded * self.cols);
        for x in xs.iter().chain(std::iter::repeat(&xs[n - 1]).take(padded - n)) {
            flat.extend_from_slice(x);
        }
        g.xb_pin.borrow_mut().store(&f32_slice_to_bytes(&flat))?;
        g.xb.copy_from_pinned(&g.xb_pin.borrow(), flat.len() * 4)?;
        let w_base = unsafe { (g.w.ptr() as *mut u8).add(r0 * rb) } as *const c_void;
        if gemm_fast_enabled(self.dtype, self.cols) && (padded == 1 || self.dtype == 14) {
            // Fast sudot4 path (T-021): Q4_K only at B == 1 (its direct
            // int8 loads win single-token, lose batched — the plain warp
            // GEMM reads x from L2 just as cheaply); Q6_K at every B
            // (staged kernel wins async-cold at B=1/4/8). Fall back to
            // the plain GEMM on any error so a kernel regression can
            // never corrupt output.
            let fast = unsafe {
                tezllm_hip::gemm_fast(
                    w_base, self.dtype, rows, self.cols,
                    g.xb.ptr().cast::<f32>(), g.yb.ptr().cast::<f32>(), padded,
                    g.qx.ptr().cast::<i8>(), g.qxs.ptr().cast::<f32>(),
                )
            };
            if fast.is_err() {
                unsafe {
                    tezllm_hip::gemm(w_base, self.dtype, rows, self.cols, g.xb.ptr().cast::<f32>(), g.yb.ptr().cast::<f32>(), padded)
                }?;
            }
        } else {
            unsafe {
                tezllm_hip::gemm(w_base, self.dtype, rows, self.cols, g.xb.ptr().cast::<f32>(), g.yb.ptr().cast::<f32>(), padded)
            }?;
        }
        g.yb.download_to_pinned(&mut g.yb_pin.borrow_mut(), padded * rows * 4)?;
        let all = bytes_to_f32_slice(&g.yb_pin.borrow().take(padded * rows * 4));
        Ok((0..n).map(|t| all[t * rows..(t + 1) * rows].to_vec()).collect())
    }

    /// Dequantize a single row to fp32 (embedding gather).
    pub fn row(&self, r: usize) -> Result<Vec<f32>> {
        let rb = refcpu::row_bytes(self.dtype, self.cols).expect("row_bytes");
        if (r + 1) * rb > self.bytes.len() {
            return Err(CoreError::Config(format!("row {r} out of bounds")));
        }
        Ok(refcpu::dequant_row(self.dtype, &self.bytes[r * rb..(r + 1) * rb], self.cols))
    }
}

/// Row-parallel GEMV over quantized weights (same scheme as [`crate::cpu`]).
fn gemv_parallel(w: &[u8], dtype: i32, rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    let rb = refcpu::row_bytes(dtype, cols).expect("row_bytes for a loaded dtype");
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows)
        .min(32);
    if nthreads <= 1 || rows <= 64 {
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

/// Load a small tensor (norm / bias / vector) and dequantize it to flat fp32.
pub fn load_f32(f: &GgufFile, name: &str) -> Result<Vec<f32>> {
    let t = f.require_tensor(name)?;
    let bytes = f.tensor_data(t)?;
    let (rows, cols) = t.rows_cols()?;
    let dtype = hip_dtype(t.dtype).ok_or_else(|| CoreError::UnsupportedDtype {
        name: name.to_string(),
        dtype: t.dtype as u32,
    })?;
    let (rows, cols) = (rows as usize, cols as usize);
    let rb = refcpu::row_bytes(dtype, cols).expect("row_bytes");
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        out.extend_from_slice(&refcpu::dequant_row(dtype, &bytes[r * rb..(r + 1) * rb], cols));
    }
    Ok(out)
}

/// Per-transformer-block weights, CPU layout. `None` for tensors that only
/// exist on one layer type (SSM vs full-attn) or on the PLE layer.
pub struct Q4Layer {
    // --- hyper-connections ---
    pub hc_attn_norm: Vec<f32>,
    pub hc_attn_up: HostTensor,
    pub hc_attn_down_inject: HostTensor,
    pub hc_ffn_norm: Vec<f32>,
    pub hc_ffn_up: HostTensor,
    pub hc_ffn_down_inject: HostTensor,
    // --- MoE router + experts ---
    pub ffn_gate_inp: HostTensor,
    pub ffn_gate_inp_shexp: Vec<f32>,
    pub ffn_gate_exps: HostTensor,
    pub ffn_up_exps: HostTensor,
    pub ffn_down_exps: HostTensor,
    pub ffn_gate_shexp: HostTensor,
    pub ffn_up_shexp: HostTensor,
    pub ffn_down_shexp: HostTensor,
    // --- SSM (gated-delta) ---
    pub attn_qkv_gate: Option<HostTensor>,
    pub ssm_beta_alpha: Option<HostTensor>,
    pub ssm_conv1d: Option<Vec<f32>>,
    pub ssm_a: Option<Vec<f32>>,
    pub ssm_dt_bias: Option<Vec<f32>>,
    pub ssm_norm: Option<Vec<f32>>,
    pub ssm_out: Option<HostTensor>,
    // --- full attention ---
    pub attn_q: Option<HostTensor>,
    pub attn_k: Option<HostTensor>,
    pub attn_v: Option<HostTensor>,
    pub attn_q_norm: Option<Vec<f32>>,
    pub attn_k_norm: Option<Vec<f32>>,
    pub attn_output: Option<HostTensor>,
    // --- PLE (only the PLE layer) ---
    pub ple_key: Option<HostTensor>,
    pub ple_value: Option<HostTensor>,
    pub ple_norm_key: Option<Vec<f32>>,
    pub ple_norm_query: Option<Vec<f32>>,
    pub ple_norm_conv: Option<Vec<f32>>,
    pub ple_conv1d: Option<Vec<f32>>,
}

impl Q4Layer {
    fn load(f: &GgufFile, i: usize) -> Result<Self> {
        let m = |s: &str| HostTensor::load(f, &format!("blk.{i}.{s}"));
        let m3 = |s: &str| HostTensor::load_3d(f, &format!("blk.{i}.{s}"));
        let v = |s: &str| load_f32(f, &format!("blk.{i}.{s}"));
        let opt = |s: &str, load: fn(&GgufFile, &str) -> Result<HostTensor>| {
            if f.tensor(&format!("blk.{i}.{s}")).is_some() {
                load(f, &format!("blk.{i}.{s}")).ok()
            } else {
                None
            }
        };
        let opt_v = |s: &str| {
            if f.tensor(&format!("blk.{i}.{s}")).is_some() {
                load_f32(f, &format!("blk.{i}.{s}")).ok()
            } else {
                None
            }
        };
        Ok(Self {
            hc_attn_norm: v("hc_attn_norm.weight")?,
            hc_attn_up: m("hc_attn_up.weight")?,
            hc_attn_down_inject: m("hc_attn_down_inject.weight")?,
            hc_ffn_norm: v("hc_ffn_norm.weight")?,
            hc_ffn_up: m("hc_ffn_up.weight")?,
            hc_ffn_down_inject: m("hc_ffn_down_inject.weight")?,
            ffn_gate_inp: m("ffn_gate_inp.weight")?,
            ffn_gate_inp_shexp: v("ffn_gate_inp_shexp.weight")?,
            ffn_gate_exps: m3("ffn_gate_exps.weight")?,
            ffn_up_exps: m3("ffn_up_exps.weight")?,
            ffn_down_exps: m3("ffn_down_exps.weight")?,
            ffn_gate_shexp: m("ffn_gate_shexp.weight")?,
            ffn_up_shexp: m("ffn_up_shexp.weight")?,
            ffn_down_shexp: m("ffn_down_shexp.weight")?,
            attn_qkv_gate: opt("attn_qkv_gate.weight", HostTensor::load),
            ssm_beta_alpha: opt("ssm_beta_alpha.weight", HostTensor::load),
            ssm_conv1d: opt_v("ssm_conv1d.weight"),
            ssm_a: opt_v("ssm_a"),
            ssm_dt_bias: opt_v("ssm_dt.bias"),
            ssm_norm: opt_v("ssm_norm.weight"),
            ssm_out: opt("ssm_out.weight", HostTensor::load),
            attn_q: opt("attn_q.weight", HostTensor::load),
            attn_k: opt("attn_k.weight", HostTensor::load),
            attn_v: opt("attn_v.weight", HostTensor::load),
            attn_q_norm: opt_v("attn_q_norm.weight"),
            attn_k_norm: opt_v("attn_k_norm.weight"),
            attn_output: opt("attn_output.weight", HostTensor::load),
            ple_key: opt("ple_key.weight", HostTensor::load),
            ple_value: opt("ple_value.weight", HostTensor::load),
            ple_norm_key: opt_v("ple_norm_key.weight"),
            ple_norm_query: opt_v("ple_norm_query.weight"),
            ple_norm_conv: opt_v("ple_norm_conv.weight"),
            ple_conv1d: opt_v("ple_conv1d.weight"),
        })
    }

    /// Upload every matrix tensor of this layer to the device so its GEMVs run
    /// on the GPU. Norm / bias vectors (`Vec<f32>`) stay host-resident: they are
    /// consumed by host elementwise math, not GEMVs.
    pub fn upload_gpu(&mut self) -> Result<()> {
        self.hc_attn_up.upload_gpu()?;
        self.hc_attn_down_inject.upload_gpu()?;
        self.hc_ffn_up.upload_gpu()?;
        self.hc_ffn_down_inject.upload_gpu()?;
        if router_pad_enabled()
            && self.ffn_gate_inp.dtype == refcpu::F32
            && self.ffn_gate_inp.cols * 4 == 8192
        {
            // T-033: the F32 router rows are exactly 8192 B — a multiple of
            // every memory-partition size — so all 256 rows camp on the same
            // partitions (cold-pool 81 GB/s). Repack at a +512 B pitch
            // (gufo: +97% on 8 KiB rows). Bit-identical outputs.
            self.ffn_gate_inp.upload_gpu_padded(8704)?;
        } else {
            self.ffn_gate_inp.upload_gpu()?;
        }
        self.ffn_gate_exps.upload_gpu()?;
        self.ffn_up_exps.upload_gpu()?;
        self.ffn_down_exps.upload_gpu()?;
        self.ffn_gate_shexp.upload_gpu()?;
        self.ffn_up_shexp.upload_gpu()?;
        self.ffn_down_shexp.upload_gpu()?;
        let up = |o: &mut Option<HostTensor>| -> Result<()> {
            if let Some(t) = o {
                t.upload_gpu()?;
            }
            Ok(())
        };
        up(&mut self.attn_qkv_gate)?;
        up(&mut self.ssm_beta_alpha)?;
        up(&mut self.ssm_out)?;
        up(&mut self.attn_q)?;
        up(&mut self.attn_k)?;
        up(&mut self.attn_v)?;
        up(&mut self.attn_output)?;
        up(&mut self.ple_key)?;
        up(&mut self.ple_value)?;
        Ok(())
    }
}

/// The final head: an `hc_mix` (output norm) + the output projection.
pub struct Q4Head {
    pub hc_norm: Vec<f32>,
    pub hc_up: HostTensor,
    pub hc_down: HostTensor,
    pub output: HostTensor,
}

impl Q4Head {
    /// Upload the head's matrix tensors to the device (`hc_norm` stays on host).
    pub fn upload_gpu(&mut self) -> Result<()> {
        self.hc_up.upload_gpu()?;
        self.hc_down.upload_gpu()?;
        self.output.upload_gpu()?;
        Ok(())
    }
}

/// The MTP (nextn) head of the last block (`blk.<n_layer-1>.nextn.*`): an
/// `eh_proj` mixing the current token's embedding with the trunk's hc
/// residual state, plus its own head mixer. Loaded only when MTP
/// speculative decoding is enabled (`TEZLLM_QWEN4_MTP=1`).
pub struct Q4Nextn {
    pub eh_proj: HostTensor,
    pub enorm: Vec<f32>,
    pub hnorm: Vec<f32>,
    pub hc_head_norm: Vec<f32>,
    pub hc_head_down: HostTensor,
    pub hc_head_up: HostTensor,
}

impl Q4Nextn {
    fn load(f: &GgufFile, i: usize) -> Result<Self> {
        let m = |s: &str| HostTensor::load(f, &format!("blk.{i}.nextn.{s}"));
        let v = |s: &str| load_f32(f, &format!("blk.{i}.nextn.{s}"));
        Ok(Self {
            eh_proj: m("eh_proj.weight")?,
            enorm: v("enorm.weight")?,
            hnorm: v("hnorm.weight")?,
            hc_head_norm: v("hc_head_norm.weight")?,
            hc_head_down: m("hc_head_down.weight")?,
            hc_head_up: m("hc_head_up.weight")?,
        })
    }

    pub fn upload_gpu(&mut self) -> Result<()> {
        self.eh_proj.upload_gpu()?;
        self.hc_head_down.upload_gpu()?;
        self.hc_head_up.upload_gpu()?;
        Ok(())
    }
}

/// Persistent device buffers for [`Qwen4Weights::gemv_batch`], allocated once
/// on first use and reused across every batch (contents overwritten per call).
struct BatchBufs {
    /// Concatenated (deduplicated) batch inputs, `MAX_BATCH_X` floats.
    xbuf: Buffer,
    /// Fast-path (T-021) int8 quantization of the deduped inputs.
    qxbuf: Buffer,
    qxsbuf: Buffer,
    /// Batch outputs, `MAX_BATCH_Y` floats.
    ybuf: Buffer,
    /// Per-group descriptors, `MAX_BATCH_GROUPS` entries.
    descs: Buffer,
    /// Row prefix-sum, `MAX_BATCH_GROUPS + 1` i32s.
    row_cum: Buffer,
    /// Pinned staging for uploads/downloads (see `GpuTensor` pins).
    x_pin: tezllm_hip::Pinned,
    y_pin: tezllm_hip::Pinned,
    desc_pin: tezllm_hip::Pinned,
    cum_pin: tezllm_hip::Pinned,
    /// Uploaded descriptor/prefix-sum pairs, keyed by a hash of their bytes.
    /// Batch shapes repeat every token (same tensors, inputs and output
    /// buffers), so re-uploading descriptors per call wastes ~2 pinned
    /// copies per batch; cached entries skip straight to the launch.
    desc_cache: std::collections::HashMap<u64, (Buffer, Buffer)>,
}

/// Batched verification forwards at most this many tokens per GEMM call
/// (the kernel's power-of-two sizes); `forward_batch` chunks above it.
pub const MAX_GEMM_TOKENS: usize = 8;

/// `gemv_batch` limits, sized for one layer's batched verification
/// (all positions' expert groups in a single launch).
// MoE at batch 8 needs 8 positions * (2*8 experts + 2 shared) = 144
// gate/up groups and 72 * 2048 = 147456 down rows, so the caps must
// cover B=8, not just B=4.
const MAX_BATCH_GROUPS: usize = 256;
const MAX_BATCH_X: usize = 65536; // 256 KiB
const MAX_BATCH_Y: usize = 262144; // 1 MiB

/// One GEMV in a batch: rows `[r0, r1)` of a tensor, driven by one input.
pub struct GemvReq<'a> {
    pub t: &'a HostTensor,
    pub r0: usize,
    pub r1: usize,
}

impl<'a> GemvReq<'a> {
    /// A whole tensor (rows `0..t.rows`).
    pub fn full(t: &'a HostTensor) -> Self {
        Self { t, r0: 0, r1: t.rows }
    }
}

/// Batch input source for [`Qwen4Weights::gemv_batch_impl`]: host slices
/// (uploaded once) or already-device pointers.
enum BatchInputs<'a> {
    Host(&'a [&'a [f32]]),
    Device(&'a [*const f32]),
}

impl BatchInputs<'_> {
    fn len(&self) -> usize {
        match self {
            BatchInputs::Host(xs) => xs.len(),
            BatchInputs::Device(x) => x.len(),
        }
    }
}

/// All Qwen4 weights in host memory.
pub struct Qwen4Weights {
    pub token_embd: HostTensor,
    pub per_layer_token_embd: HostTensor,
    pub head: Q4Head,
    /// Trunk layers (blk.0 .. blk.n_trunk-1). The MTP block (last) is skipped.
    pub layers: Vec<Q4Layer>,
    /// The MTP draft block (last layer) + its nextn head, loaded only when
    /// MTP speculative decoding is enabled (`TEZLLM_QWEN4_MTP=1`).
    pub nextn_layer: Option<Q4Layer>,
    pub nextn: Option<Q4Nextn>,
    /// Persistent device buffers for batched GEMVs, allocated on first use
    /// (GPU path only). Interior mutability so [`Self::gemv_batch`] stays `&self`.
    batch: RefCell<Option<BatchBufs>>,
    /// GPU keep-awake heartbeat (GPU path only; see `tezllm_hip::heartbeat`).
    /// Stops and joins on drop. `TEZLLM_HEARTBEAT=0` disables.
    pub heartbeat: Option<tezllm_hip::heartbeat::Heartbeat>,
}

impl Qwen4Weights {
    pub fn load(f: &GgufFile, n_trunk: usize) -> Result<Self> {
        let mut layers = Vec::with_capacity(n_trunk);
        for i in 0..n_trunk {
            layers.push(Q4Layer::load(f, i)?);
        }
        let head = Q4Head {
            hc_norm: load_f32(f, "output_hc_norm.weight")?,
            hc_up: HostTensor::load(f, "output_hc_up.weight")?,
            hc_down: HostTensor::load(f, "output_hc_down.weight")?,
            output: HostTensor::load(f, "output.weight")?,
        };
        // The MTP draft block loads only when speculative decoding is on;
        // the default path never touches it (and never pays for it).
        let (nextn_layer, nextn) = if std::env::var("TEZLLM_QWEN4_MTP").is_ok() {
            (
                Some(Q4Layer::load(f, n_trunk)?),
                Some(Q4Nextn::load(f, n_trunk)?),
            )
        } else {
            (None, None)
        };
        Ok(Self {
            token_embd: HostTensor::load(f, "token_embd.weight")?,
            per_layer_token_embd: HostTensor::load(f, "per_layer_token_embd.weight")?,
            head,
            layers,
            nextn_layer,
            nextn,
            batch: RefCell::new(None),
            heartbeat: None,
        })
    }

    /// Load all weights, then upload every **matrix** tensor to the device so
    /// the forward pass's GEMVs run on the GPU. The two embedding tables stay
    /// host-resident (they are gathered row-by-row via [`HostTensor::row`], not
    /// consumed by GEMVs). The returned weights' `gemv` / `gemv_rows` dispatch
    /// to the HIP kernels; norms / biases / conv weights stay on the host.
    pub fn load_gpu(f: &GgufFile, n_trunk: usize) -> Result<Self> {
        let mut w = Self::load(f, n_trunk)?;
        for layer in w.layers.iter_mut() {
            layer.upload_gpu()?;
        }
        if let Some(layer) = w.nextn_layer.as_mut() {
            layer.upload_gpu()?;
        }
        if let Some(nextn) = w.nextn.as_mut() {
            nextn.upload_gpu()?;
        }
        w.head.upload_gpu()?;
        // Keep the device awake between the many short GEMVs of a token: the
        // post-idle launch penalty (~50-90µs) otherwise dominates the hybrid
        // path. TEZLLM_HEARTBEAT=0 disables.
        w.heartbeat = tezllm_hip::heartbeat::start(tezllm_hip::heartbeat::DEFAULT_PERIOD_US);
        Ok(w)
    }

    /// Total host-resident bytes occupied by all weights (quantized matrices
    /// plus the f32 norm/bias vectors), for logging / memory checks. Device
    /// backing (when present) duplicates the matrices, so this counts the
    /// on-disk layout once.
    pub fn total_bytes(&self) -> usize {
        fn ht(t: &HostTensor) -> usize {
            t.bytes.len()
        }
        fn f32v(v: &Vec<f32>) -> usize {
            v.len() * 4
        }
        fn opt_ht(t: &Option<HostTensor>) -> usize {
            t.as_ref().map_or(0, ht)
        }
        fn opt_f32v(v: &Option<Vec<f32>>) -> usize {
            v.as_ref().map_or(0, f32v)
        }
        let mut n = ht(&self.token_embd) + ht(&self.per_layer_token_embd);
        n += f32v(&self.head.hc_norm)
            + ht(&self.head.hc_up)
            + ht(&self.head.hc_down)
            + ht(&self.head.output);
        for l in &self.layers {
            n += f32v(&l.hc_attn_norm)
                + ht(&l.hc_attn_up)
                + ht(&l.hc_attn_down_inject)
                + f32v(&l.hc_ffn_norm)
                + ht(&l.hc_ffn_up)
                + ht(&l.hc_ffn_down_inject)
                + ht(&l.ffn_gate_inp)
                + f32v(&l.ffn_gate_inp_shexp)
                + ht(&l.ffn_gate_exps)
                + ht(&l.ffn_up_exps)
                + ht(&l.ffn_down_exps)
                + ht(&l.ffn_gate_shexp)
                + ht(&l.ffn_up_shexp)
                + ht(&l.ffn_down_shexp)
                + opt_ht(&l.attn_qkv_gate)
                + opt_ht(&l.ssm_beta_alpha)
                + opt_f32v(&l.ssm_conv1d)
                + opt_f32v(&l.ssm_a)
                + opt_f32v(&l.ssm_dt_bias)
                + opt_f32v(&l.ssm_norm)
                + opt_ht(&l.ssm_out)
                + opt_ht(&l.attn_q)
                + opt_ht(&l.attn_k)
                + opt_ht(&l.attn_v)
                + opt_f32v(&l.attn_q_norm)
                + opt_f32v(&l.attn_k_norm)
                + opt_ht(&l.attn_output)
                + opt_ht(&l.ple_key)
                + opt_ht(&l.ple_value)
                + opt_f32v(&l.ple_norm_key)
                + opt_f32v(&l.ple_norm_query)
                + opt_f32v(&l.ple_norm_conv)
                + opt_f32v(&l.ple_conv1d);
        }
        n
    }

    /// Run a batch of independent GEMVs. `reqs[i]` is a row-slice of a tensor;
    /// `xs[i]` is that group's input (exactly `reqs[i].t.cols` floats). Groups
    /// may have **different dtypes and different inputs** — the GPU path issues
    /// a single [`tezllm_hip::gemv_multi`] launch (one warp per output row,
    /// per-row dtype dispatch), collapsing up to ~20 same-level GEMVs into one
    /// host↔device round trip. The CPU path (any tensor lacks device backing)
    /// runs individual [`HostTensor::gemv_rows`] calls — bit-identical to
    /// calling them one at a time, so the reference forward is unchanged.
    ///
    /// Groups sharing the same input buffer (the common case: every GEMV of one
    /// forward level reads the same activation) upload it once.
    pub fn gemv_batch(&self, reqs: &[GemvReq], xs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        if !profile_on() {
            return self.gemv_batch_inner(reqs, xs);
        }
        let t0 = std::time::Instant::now();
        let out = self.gemv_batch_inner(reqs, xs);
        let ns = t0.elapsed().as_nanos() as u64;
        PROFILE_BATCH_NS.fetch_add(ns, std::sync::atomic::Ordering::Relaxed);
        PROFILE_BATCH_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let bytes: u64 = reqs
            .iter()
            .map(|r| {
                (r.r1 - r.r0) as u64
                    * refcpu::row_bytes(r.t.dtype, r.t.cols).unwrap_or(0) as u64
            })
            .sum();
        profile_accum_component(ns, bytes);
        let total_rows: u32 = reqs.iter().map(|r| (r.r1 - r.r0) as u32).sum();
        profile_log_call(1, total_rows, reqs[0].t.dtype, reqs.len() as u32, ns, bytes);
        out
    }

    fn gemv_batch_inner(&self, reqs: &[GemvReq], xs: &[&[f32]]) -> Result<Vec<Vec<f32>>> {
        self.gemv_batch_impl(reqs, BatchInputs::Host(xs), None)
    }

    /// Run a batch, leaving outputs in the caller-provided device buffer
    /// `y_dev` (row-major, `total_rows` floats) without downloading. Used to
    /// chain device-side epilogues (e.g. MoE SwiGLU) between batches.
    pub fn gemv_batch_to_device(
        &self,
        reqs: &[GemvReq],
        xs: &[&[f32]],
        y_dev: *mut f32,
    ) -> Result<()> {
        self.gemv_batch_impl(reqs, BatchInputs::Host(xs), Some(y_dev))?;
        Ok(())
    }

    /// Run a batch whose inputs are already device buffers, leaving outputs
    /// in the caller-provided device buffer `y_dev` (no download).
    pub fn gemv_batch_to_device_from_device(
        &self,
        reqs: &[GemvReq],
        x_dev: &[*const f32],
        y_dev: *mut f32,
    ) -> Result<()> {
        self.gemv_batch_impl(reqs, BatchInputs::Device(x_dev), Some(y_dev))?;
        Ok(())
    }

    /// Run a batch whose inputs are already device buffers (`x_dev[i]` is
    /// `reqs[i]`'s input vector), downloading outputs to host Vecs.
    pub fn gemv_batch_from_device(
        &self,
        reqs: &[GemvReq],
        x_dev: &[*const f32],
    ) -> Result<Vec<Vec<f32>>> {
        self.gemv_batch_impl(reqs, BatchInputs::Device(x_dev), None)
    }

    fn gemv_batch_impl(
        &self,
        reqs: &[GemvReq],
        inputs: BatchInputs<'_>,
        y_dev_out: Option<*mut f32>,
    ) -> Result<Vec<Vec<f32>>> {
        let n = reqs.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        // CPU fallback: any group without device backing → individual calls
        // (host inputs only; device inputs imply device backing).
        if let BatchInputs::Host(xs) = &inputs {
            if reqs.iter().any(|r| r.t.gpu.is_none()) {
                return reqs
                    .iter()
                    .zip(xs.iter())
                    .map(|(r, x)| Ok(r.t.gemv_rows(r.r0, r.r1, x)))
                    .collect();
            }
            if n == 1 {
                return Ok(vec![reqs[0].t.gemv_rows(reqs[0].r0, reqs[0].r1, xs[0])]);
            }
            for (r, x) in reqs.iter().zip(xs.iter()) {
                assert_eq!(x.len(), r.t.cols, "batch input length must equal tensor cols");
            }
        }
        assert_eq!(inputs.len(), n, "one input per request");

        let total_rows: usize = reqs.iter().map(|r| r.r1 - r.r0).sum();
        assert!(n <= MAX_BATCH_GROUPS, "batch of {n} exceeds {MAX_BATCH_GROUPS}");
        assert!(total_rows <= MAX_BATCH_Y, "batch of {total_rows} rows exceeds {MAX_BATCH_Y}");

        // Host inputs: concatenate, deduplicating groups that share one
        // buffer. The stored offset is the group's *start* byte offset
        // (recorded before the copy extends the buffer), so every group
        // sharing a buffer points at the same copy of the input.
        // Device inputs: use the pointers directly, no upload.
        let mut x_bytes: Vec<u8> = Vec::new();
        let mut x_off = vec![0usize; n];
        let mut x_dev_ptrs: Vec<*const f32> = Vec::new();
        let mut n_unique = 0usize;
        let mut uniq_idx = vec![0usize; n];
        let mut unique_dev: Vec<*const f32> = Vec::new();
        match &inputs {
            BatchInputs::Host(xs) => {
                let mut seen: Vec<(*const f32, usize)> = Vec::new();
                for (gi, x) in xs.iter().enumerate() {
                    let ptr = x.as_ptr();
                    match seen.iter().position(|&(p, _)| p == ptr) {
                        Some(ui) => {
                            x_off[gi] = seen[ui].1;
                            uniq_idx[gi] = ui;
                        }
                        None => {
                            let off = x_bytes.len();
                            x_off[gi] = off;
                            uniq_idx[gi] = seen.len();
                            seen.push((ptr, off));
                            x_bytes.extend_from_slice(&f32_slice_to_bytes(x));
                        }
                    }
                }
                n_unique = seen.len();
                assert!(x_bytes.len() / 4 <= MAX_BATCH_X, "batch input exceeds {MAX_BATCH_X} floats");
            }
            BatchInputs::Device(x) => {
                x_dev_ptrs = x.to_vec();
                for (gi, &ptr) in x.iter().enumerate() {
                    match unique_dev.iter().position(|&p| p == ptr) {
                        Some(ui) => uniq_idx[gi] = ui,
                        None => {
                            uniq_idx[gi] = unique_dev.len();
                            unique_dev.push(ptr);
                        }
                    }
                }
                n_unique = unique_dev.len();
                assert!(n_unique * reqs[0].t.cols <= MAX_BATCH_X, "batch input exceeds {MAX_BATCH_X} floats");
            }
        }

        // Lazy-allocate the persistent buffers.
        let mut state = self.batch.borrow_mut();
        if state.is_none() {
            *state = Some(BatchBufs {
                xbuf: Buffer::alloc(MAX_BATCH_X * 4)?,
                qxbuf: Buffer::alloc(MAX_BATCH_X)?,
                qxsbuf: Buffer::alloc(MAX_BATCH_X / 32 * 4)?,
                ybuf: Buffer::alloc(MAX_BATCH_Y * 4)?,
                descs: Buffer::alloc(MAX_BATCH_GROUPS * std::mem::size_of::<GemvMultiDesc>())?,
                row_cum: Buffer::alloc((MAX_BATCH_GROUPS + 1) * 4)?,
                x_pin: tezllm_hip::Pinned::alloc(MAX_BATCH_X * 4)?,
                y_pin: tezllm_hip::Pinned::alloc(MAX_BATCH_Y * 4)?,
                desc_pin: tezllm_hip::Pinned::alloc(
                    MAX_BATCH_GROUPS * std::mem::size_of::<GemvMultiDesc>(),
                )?,
                cum_pin: tezllm_hip::Pinned::alloc((MAX_BATCH_GROUPS + 1) * 4)?,
                desc_cache: std::collections::HashMap::new(),
            });
        }
        let bufs = state.as_mut().unwrap();

        // Fast path (T-021): homogeneous-cols Q4_K/Q6_K/Q8_0 batches
        // quantize the deduplicated inputs once and run the sudot4
        // kernel. Host inputs upload via pinned memory; device inputs
        // stage into xbuf first. On any error, fall through to the
        // plain path.
        // The staged batched kernel wins on small-row groups (MoE
        // expert slices) but loses on large-row ones (qkvz/attn
        // projections), so cap the fast path at 1024 rows per group.
        let fast_ok = std::env::var("TEZLLM_QWEN4_GEMM_FAST").is_ok()
            && !reqs.is_empty()
            && reqs.iter().all(|r| matches!(r.t.dtype, 12 | 14 | 8) && r.t.cols % 256 == 0)
            && reqs.iter().all(|r| r.r1 - r.r0 <= 1024)
            && reqs.iter().all(|r| r.t.cols == reqs[0].t.cols);
        if fast_ok {
            let cols = reqs[0].t.cols;
            let staged = match &inputs {
                BatchInputs::Host(_) => {
                    bufs.x_pin.store(&x_bytes)?;
                    bufs.xbuf.copy_from_pinned(&bufs.x_pin, x_bytes.len())?;
                    Ok(())
                }
                BatchInputs::Device(_) => {
                    let mut ok = Ok(());
                    for (ui, &ptr) in unique_dev.iter().enumerate() {
                        let dst = unsafe { (bufs.xbuf.ptr() as *mut f32).add(ui * cols) };
                        if let Err(e) = unsafe { tezllm_hip::copy(ptr, dst, cols) } {
                            ok = Err(e);
                            break;
                        }
                    }
                    ok
                }
            };
            let quant = if staged.is_ok() {
                unsafe {
                    tezllm_hip::quantize_x8_rows(
                        bufs.xbuf.ptr().cast::<f32>(),
                        bufs.qxbuf.ptr().cast::<i8>(),
                        bufs.qxsbuf.ptr().cast::<f32>(),
                        n_unique,
                        cols,
                    )
                }
            } else {
                staged
            };
            if quant.is_ok() {
                let mut qdescs: Vec<GemvMultiDescQ> = Vec::with_capacity(n);
                let mut row_cum: Vec<i32> = Vec::with_capacity(n + 1);
                row_cum.push(0);
                for (gi, r) in reqs.iter().enumerate() {
                    let t = r.t;
                    let gpu = t.gpu.as_ref().unwrap();
                    let rb = refcpu::row_bytes(t.dtype, t.cols).expect("row_bytes");
                    let mode = gemv_mode_of(t.dtype).unwrap();
                    let rows = (r.r1 - r.r0) as i32;
                    let w_dev = unsafe { (gpu.w.ptr() as *mut u8).add(r.r0 * rb) } as *const c_void;
                    let uniq = uniq_idx[gi];
                    let qx_dev = unsafe { (bufs.qxbuf.ptr() as *const i8).add(uniq * cols) };
                    let xs_dev = unsafe { (bufs.qxsbuf.ptr() as *const f32).add(uniq * (cols / 32)) };
                    let y_base = y_dev_out.unwrap_or(bufs.ybuf.ptr().cast::<f32>());
                    let y_dev = unsafe { y_base.add(*row_cum.last().unwrap() as usize) };
                    qdescs.push(GemvMultiDescQ {
                        w: w_dev,
                        qx: qx_dev,
                        xs: xs_dev,
                        y: y_dev,
                        row_bytes: rb as i64,
                        rows,
                        cols: t.cols as i32,
                        mode,
                        n_blocks: if t.cols % 256 == 0 && matches!(t.dtype, 12 | 13 | 14) {
                            (t.cols / 256) as i32
                        } else {
                            0
                        },
                    });
                    row_cum.push(*row_cum.last().unwrap() + rows);
                }
                let qdesc_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(
                        qdescs.as_ptr() as *const u8,
                        qdescs.len() * std::mem::size_of::<GemvMultiDescQ>(),
                    )
                };
                let cum_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(row_cum.as_ptr() as *const u8, row_cum.len() * 4)
                };
                bufs.desc_pin.store(qdesc_bytes)?;
                bufs.descs.copy_from_pinned(&bufs.desc_pin, qdesc_bytes.len())?;
                bufs.cum_pin.store(cum_bytes)?;
                bufs.row_cum.copy_from_pinned(&bufs.cum_pin, cum_bytes.len())?;
                let launch = unsafe {
                    tezllm_hip::gemv_multi_fast(
                        bufs.descs.ptr() as *const GemvMultiDescQ,
                        bufs.row_cum.ptr() as *const i32,
                        n,
                        total_rows,
                    )
                };
                if launch.is_ok() {
                    if y_dev_out.is_some() {
                        return Ok(Vec::new());
                    }
                    bufs.ybuf.download_to_pinned(&mut bufs.y_pin, total_rows * 4)?;
                    let y_all = bytes_to_f32_slice(&bufs.y_pin.take(total_rows * 4));
                    let mut out: Vec<Vec<f32>> = Vec::with_capacity(n);
                    let mut off = 0;
                    for r in reqs.iter() {
                        let rows = r.r1 - r.r0;
                        out.push(y_all[off..off + rows].to_vec());
                        off += rows;
                    }
                    return Ok(out);
                }
            }
            // Fall through to the plain path on any fast-path error.
        }

        // Build descriptors + row prefix-sum (host side; pointers are device).
        let mut descs: Vec<GemvMultiDesc> = Vec::with_capacity(n);
        let mut row_cum: Vec<i32> = Vec::with_capacity(n + 1);
        row_cum.push(0);
        for (gi, r) in reqs.iter().enumerate() {
            let t = r.t;
            let gpu = t.gpu.as_ref().unwrap();
            let rb = refcpu::row_bytes(t.dtype, t.cols).expect("row_bytes");
            let mode = gemv_mode_of(t.dtype)
                .ok_or_else(|| CoreError::Config(format!("gemv_batch: unsupported dtype {}", t.dtype)))?;
            let rows = (r.r1 - r.r0) as i32;
            let w_dev = unsafe { (gpu.w.ptr() as *mut u8).add(r.r0 * rb) } as *const c_void;
            let x_dev = if x_dev_ptrs.is_empty() {
                unsafe { (bufs.xbuf.ptr() as *const f32).add(x_off[gi] / 4) }
            } else {
                x_dev_ptrs[gi]
            };
            let y_base = y_dev_out.unwrap_or(bufs.ybuf.ptr().cast::<f32>());
            let y_dev = unsafe { y_base.add(*row_cum.last().unwrap() as usize) };
            descs.push(GemvMultiDesc {
                w: w_dev,
                x: x_dev,
                y: y_dev,
                row_bytes: rb as i64,
                rows,
                cols: t.cols as i32,
                mode,
                n_blocks: if t.cols % 256 == 0 && matches!(t.dtype, 12 | 13 | 14) {
                    (t.cols / 256) as i32
                } else {
                    0
                },
            });
            // row_cum is the PREFIX SUM of rows: row_cum[g] = first row of
            // group g, row_cum[g+1] = one past the last row of group g. The
            // kernel locates a warp's group via `while (row_cum[g+1] <= warp)`,
            // which requires it to be monotonically increasing. (Pushing the
            // per-group count instead makes the scan run away past the last
            // group and read garbage descriptors → illegal memory access.)
            row_cum.push(*row_cum.last().unwrap() + rows);
        }

        // Upload x + descriptors + row_cum, launch, download outputs. Both
        // copies are synchronous hipMemcpy on the default stream, so the H2D
        // copies order before the kernel and the D2H copy after it — no
        // explicit synchronize needed. Stage via pinned memory (see above).
        if !x_bytes.is_empty() {
            bufs.x_pin.store(&x_bytes)?;
            bufs.xbuf.copy_from_pinned(&bufs.x_pin, x_bytes.len())?;
        }
        let desc_bytes: &[u8] = unsafe {
            std::slice::from_raw_parts(
                descs.as_ptr() as *const u8,
                descs.len() * std::mem::size_of::<GemvMultiDesc>(),
            )
        };
        let cum_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(row_cum.as_ptr() as *const u8, row_cum.len() * 4) };
        // Cache uploaded descriptors: identical batch shapes recur every
        // token, so a hit skips both pinned uploads.
        use std::hash::Hasher as _;
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        std::hash::Hash::hash_slice(desc_bytes, &mut hasher);
        std::hash::Hash::hash_slice(cum_bytes, &mut hasher);
        let cache_key = hasher.finish();
        let (desc_ptr, cum_ptr) = match bufs.desc_cache.get(&cache_key) {
            Some((d, c)) => (d.ptr(), c.ptr()),
            None => {
                let d = Buffer::alloc(desc_bytes.len())?;
                let c = Buffer::alloc(cum_bytes.len())?;
                bufs.desc_pin.store(desc_bytes)?;
                d.copy_from_pinned(&bufs.desc_pin, desc_bytes.len())?;
                bufs.cum_pin.store(cum_bytes)?;
                c.copy_from_pinned(&bufs.cum_pin, cum_bytes.len())?;
                bufs.desc_cache.insert(cache_key, (d, c));
                let (d, c) = bufs.desc_cache.get(&cache_key).unwrap();
                (d.ptr(), c.ptr())
            }
        };

        let debug = std::env::var_os("TEZLLM_DEBUG_BATCH").is_some();
        if debug {
            eprintln!("[gemv_batch] n={n} total_rows={total_rows} x_bytes={}", x_bytes.len());
            for (gi, r) in reqs.iter().enumerate() {
                eprintln!(
                    "  g{gi}: dtype={} rows={} cols={} x_off={} mode={} nblk={}",
                    r.t.dtype,
                    r.r1 - r.r0,
                    r.t.cols,
                    x_off[gi],
                    descs[gi].mode,
                    descs[gi].n_blocks,
                );
            }
        }

        let launch = unsafe {
            tezllm_hip::gemv_multi(
                desc_ptr as *const GemvMultiDesc,
                cum_ptr as *const i32,
                n,
                total_rows,
            )
        };
        if let Err(e) = launch {
            if debug {
                eprintln!("[gemv_batch] LAUNCH FAILED n={n} total_rows={total_rows}: {e:?}");
            }
            return Err(CoreError::Hip(e));
        }
        if debug {
            eprintln!("[gemv_batch] done n={n} total_rows={total_rows}");
        }
        if y_dev_out.is_some() {
            // Outputs left in the caller's device buffer; nothing to split.
            return Ok(Vec::new());
        }
        bufs.ybuf.download_to_pinned(&mut bufs.y_pin, total_rows * 4)?;
        let y_all = bytes_to_f32_slice(&bufs.y_pin.take(total_rows * 4));

        // Split the flat output into one Vec per group.
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(n);
        let mut off = 0;
        for r in reqs.iter() {
            let rows = r.r1 - r.r0;
            out.push(y_all[off..off + rows].to_vec());
            off += rows;
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tezllm_hip::Device;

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

    fn rand_unit(seed: &mut u64) -> f32 {
        (xorshift(seed) >> 40) as f32 / (1u32 << 24) as f32 - 1.0
    }

    /// rows×cols F32 matrix as little-endian f32 bytes.
    fn f32_matrix(rows: usize, cols: usize, seed: &mut u64) -> Vec<u8> {
        let mut out = Vec::with_capacity(rows * cols * 4);
        for _ in 0..rows * cols {
            out.extend_from_slice(&rand_unit(seed).to_le_bytes());
        }
        out
    }

    fn dummy_tensor() -> HostTensor {
        HostTensor { bytes: vec![], dtype: 0, rows: 0, cols: 0, gpu: None }
    }

    /// Regression test for [`Qwen4Weights::gemv_batch`]'s row prefix-sum. The
    /// batch must build a *monotonically increasing* `row_cum` (each group's
    /// start row). Two groups with **different** row counts is the shape that
    /// triggered the original bug: pushing each group's row *count* instead of
    /// the running total produced `[0, R0, R1]` (non-monotonic when R1 < R0),
    /// so the kernel's group scan `while (row_cum[g+1] <= warp)` ran away past
    /// the last group and read garbage descriptors → illegal memory access.
    /// Uses F32 (no quantization needed) and checks the batched outputs match
    /// the CPU reference.
    #[test]
    #[ignore]
    fn gemv_batch_uneven_groups_match_cpu() {
        let Some(_dev) = gpu_or_skip() else { return };

        // A weights instance whose only used field (the batch buffers) is empty.
        let w = Qwen4Weights {
            token_embd: dummy_tensor(),
            per_layer_token_embd: dummy_tensor(),
            head: Q4Head {
                hc_norm: vec![],
                hc_up: dummy_tensor(),
                hc_down: dummy_tensor(),
                output: dummy_tensor(),
            },
            layers: vec![],
            nextn_layer: None,
            nextn: None,
            batch: RefCell::new(None),
            heartbeat: None,
        };

        let cols = 64usize;
        let group_rows = [256usize, 64usize]; // uneven — the regression shape
        let mut seed = 0x9E37_79B9_7F4A_7C15_u64;
        let x: Vec<f32> = (0..cols).map(|_| rand_unit(&mut seed)).collect();

        let mut tensors: Vec<HostTensor> = Vec::new();
        let mut expected: Vec<Vec<f32>> = Vec::new();
        for &rows in group_rows.iter() {
            let bytes = f32_matrix(rows, cols, &mut seed);
            // CPU reference (gpu == None → refcpu).
            expected.push(
                HostTensor { bytes: bytes.clone(), dtype: 0, rows, cols, gpu: None }.gemv(&x),
            );
            // GPU-backed tensor for the batch (gemv_batch reads only `gpu.w`).
            let mut gpu_t = HostTensor { bytes, dtype: 0, rows, cols, gpu: None };
            gpu_t.gpu = Some(GpuTensor {
                w: Buffer::upload(&gpu_t.bytes).unwrap(),
                row_pitch: 0, // native layout (no T-033 padding in this test)
                x: Buffer::alloc(cols * 4).unwrap(),
                y: Buffer::alloc(rows * 4).unwrap(),
                x_pin: RefCell::new(tezllm_hip::Pinned::alloc(cols * 4).unwrap()),
                y_pin: RefCell::new(tezllm_hip::Pinned::alloc(rows * 4).unwrap()),
                xb: Buffer::alloc(MAX_GEMM_TOKENS * cols * 4).unwrap(),
                yb: Buffer::alloc(MAX_GEMM_TOKENS * rows * 4).unwrap(),
                xb_pin: RefCell::new(tezllm_hip::Pinned::alloc(MAX_GEMM_TOKENS * cols * 4).unwrap()),
                yb_pin: RefCell::new(tezllm_hip::Pinned::alloc(MAX_GEMM_TOKENS * rows * 4).unwrap()),
                qx: Buffer::alloc(MAX_GEMM_TOKENS * cols).unwrap(),
                qxs: Buffer::alloc(MAX_GEMM_TOKENS * cols / 32 * 4).unwrap(),
            });
            tensors.push(gpu_t);
        }

        let reqs: Vec<GemvReq> = tensors.iter().map(|t| GemvReq::full(t)).collect();
        let xs: Vec<&[f32]> = vec![x.as_slice(); tensors.len()];
        let out = w.gemv_batch(&reqs, &xs).expect("gemv_batch");

        assert_eq!(out.len(), expected.len());
        for (gi, (got, exp)) in out.iter().zip(expected.iter()).enumerate() {
            assert_eq!(got.len(), exp.len(), "group {gi} output length");
            for (i, (g, e)) in got.iter().zip(exp.iter()).enumerate() {
                let scale = e.abs().max(1.0);
                assert!(
                    (g - e).abs() < 1e-3 * scale,
                    "group {gi} row {i}: gpu {g} vs cpu {e}"
                );
            }
        }
    }
}