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

/// Check a kernel return code; optionally synchronize (TEZLLM_SYNC=1).
fn finish(code: i32) -> Result<()> {
    check(code)?;
    if SYNC_EVERY_CALL.load(Ordering::Relaxed) {
        Device::synchronize()?;
    }
    Ok(())
}

static SYNC_EVERY_CALL: AtomicBool = AtomicBool::new(false);

fn init_sync_flag() {
    // Called lazily via a wrapper so we read the env exactly once.
    static ONCE: AtomicBool = AtomicBool::new(false);
    if !ONCE.swap(true, Ordering::SeqCst) {
        let sync = std::env::var("TEZLLM_SYNC").map(|v| v == "1" || v.eq_ignore_ascii_case("true")).unwrap_or(false);
        SYNC_EVERY_CALL.store(sync, Ordering::Relaxed);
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
    fn hipDeviceSynchronize() -> i32;
    fn hipGetErrorString(err: i32) -> *const c_char;
}

// ---------------------------------------------------------------------------
// kernel entry points (libtezllm_kernels.a)
// ---------------------------------------------------------------------------

extern "C" {
    fn tezllm_gemv(
        w: *const c_void, dtype: i32, rows: i32, cols: i32, x: *const f32, y: *mut f32,
    ) -> i32;
    fn tezllm_embed(
        table: *const c_void, dtype: i32, token: i32, cols: i32, out: *mut f32,
    ) -> i32;
    fn tezllm_rmsnorm(
        x: *const f32, w: *const f32, y: *mut f32,
        n_rows: i32, n_cols: i32, x_stride: i64, y_stride: i64, eps: f32,
    ) -> i32;
    fn tezllm_add(a: *const f32, b: *const f32, c: *mut f32, n: i32) -> i32;
    fn tezllm_swiglu(gate: *const f32, up: *const f32, out: *mut f32, n: i32) -> i32;
    fn tezllm_rope(x: *mut f32, n_heads: i32, head_dim: i32, pos: i32, theta: f32) -> i32;
    fn tezllm_cache_write(
        cache: *mut f32, src: *const f32, pos: i32, n: i32, row_stride: i64,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn tezllm_attn(
        q: *const f32, k_cache: *const f32, v_cache: *const f32, out: *mut f32,
        n_heads_q: i32, n_heads_kv: i32, head_dim: i32, pos: i32, scale: f32,
        kv_row_stride: i64,
    ) -> i32;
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

    pub fn ptr(&self) -> *mut c_void {
        self.ptr
    }

    pub fn size(&self) -> usize {
        self.size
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
    finish(tezllm_gemv(w, dtype, rows as i32, cols as i32, x, y))
}

/// out[0..cols) = dequant(table[token, :]).
pub unsafe fn embed(
    table: *const c_void, dtype: i32, token: u32, cols: usize, out: *mut f32,
) -> Result<()> {
    finish(tezllm_embed(table, dtype, token as i32, cols as i32, out))
}

/// Per-row RMSNorm: y[r,:] = x[r,:]·rsqrt(mean(x[r,:]²)+eps)·w.
/// `x_stride`/`y_stride` in floats between rows. In-place (x==y) is safe.
#[allow(clippy::too_many_arguments)]
pub unsafe fn rmsnorm(
    x: *const f32, w: *const f32, y: *mut f32,
    n_rows: usize, n_cols: usize, x_stride: usize, y_stride: usize, eps: f32,
) -> Result<()> {
    finish(tezllm_rmsnorm(
        x, w, y, n_rows as i32, n_cols as i32, x_stride as i64, y_stride as i64, eps,
    ))
}

/// c = a + b (may alias).
pub unsafe fn add(a: *const f32, b: *const f32, c: *mut f32, n: usize) -> Result<()> {
    finish(tezllm_add(a, b, c, n as i32))
}

/// out = silu(gate)·up.
pub unsafe fn swiglu(gate: *const f32, up: *const f32, out: *mut f32, n: usize) -> Result<()> {
    finish(tezllm_swiglu(gate, up, out, n as i32))
}

/// NeoX-style RoPE in place over `n_heads` rows of `head_dim` at position `pos`.
/// `theta` is the rope base (e.g. 5e6 for Qwen3); inv_freq_i = theta^(-2i/head_dim).
pub unsafe fn rope(
    x: *mut f32, n_heads: usize, head_dim: usize, pos: usize, theta: f32,
) -> Result<()> {
    finish(tezllm_rope(x, n_heads as i32, head_dim as i32, pos as i32, theta))
}

/// cache[pos, 0..n) = src (row_stride floats between positions).
pub unsafe fn cache_write(
    cache: *mut f32, src: *const f32, pos: usize, n: usize, row_stride: usize,
) -> Result<()> {
    finish(tezllm_cache_write(cache, src, pos as i32, n as i32, row_stride as i64))
}

/// Causal single-query attention with online softmax over the KV cache.
#[allow(clippy::too_many_arguments)]
pub unsafe fn attn(
    q: *const f32, k_cache: *const f32, v_cache: *const f32, out: *mut f32,
    n_heads_q: usize, n_heads_kv: usize, head_dim: usize, pos: usize, scale: f32,
    kv_row_stride: usize,
) -> Result<()> {
    finish(tezllm_attn(
        q, k_cache, v_cache, out,
        n_heads_q as i32, n_heads_kv as i32, head_dim as i32, pos as i32, scale,
        kv_row_stride as i64,
    ))
}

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

    fn random_f32s(n: usize, seed: &mut u64) -> Vec<f32> {
        (0..n)
            .map(|_| (xorshift(seed) >> 40) as f32 / (1u32 << 24) as f32 - 1.0)
            .collect()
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
        unsafe { embed(tbuf.ptr(), refcpu::Q4_K, token, cols, obuf.ptr().cast()) }.unwrap();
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
        unsafe { rope(rbuf.ptr().cast::<f32>(), 4, 128, 0, 5e6) }.unwrap();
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
        unsafe {
            attn(
                qbuf.ptr().cast(), kbuf.ptr().cast(), vbuf.ptr().cast(), obuf.ptr().cast(),
                nq, nkv, hd, seq - 1, scale, nkv * hd,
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
}
