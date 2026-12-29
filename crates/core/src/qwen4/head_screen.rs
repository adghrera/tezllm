//! T-034: screened greedy output head for Qwen4 (port of T-029).
//!
//! The lm_head GEMV (248320x2048 Q6_K, ~417 MB of weights read per token)
//! is the single biggest GEMV in Qwen4 decode. Under greedy decoding most
//! of its rows cannot win: a 2-bit dithered sketch of the weight matrix
//! (per-32-block scale code + transposed 2-bit codes, gufo's `head_sketch`
//! design) bounds every row's logit, and only rows whose bound reaches the
//! best nominee's exact logit get an exact dot. The committed `hs_*` HIP
//! kernels (T-029) are shape-generic and Q6_K-specific, so they are reused
//! unchanged; this module adds the Qwen4 plumbing: sketch build at load,
//! per-token pipeline over the device-resident head-mixer output (T-032),
//! and the greedy-only gating the engine applies.
//!
//! Numerics: bound, threshold and exact pass all live in MMVQ semantics
//! (`mmvq_q6k_row` over the int8-quantized x), so the screened argmax is
//! the full-head MMVQ argmax by construction — the overflow fallback runs
//! [`tezllm_hip::gemv_mmvq_preq`] over the same quantized x, the same row
//! function the exact pass uses. The default (unscreened) head is the
//! warp kernel over f32 x; with the flag on, greedy decode therefore runs
//! head-in-MMVQ end to end (validated byte-identical on the reference
//! prompts; sampling and MTP/lookup keep the full head untouched).

use tezllm_hip::{Buffer, Device};

use crate::qwen4::weights::bytes_to_f32_slice;
use crate::{CoreError, Result};

/// T-034 screened greedy head for Qwen4 — **default ON**.
///
/// Every acceptance criterion passed cleanly (3×96-token greedy references
/// byte-identical with the screen live, Qwen3 untouched, all tests green,
/// Qwen4 bench 42.7 best tok/s ≥ 40.5, chat sampling path unchanged), so the
/// screened head is the default decode path. Kill switch:
/// `TEZLLM_QWEN4_HEAD_SCREEN=0` falls back to the full-head warp GEMV; any
/// other value (or unset) keeps the screen on. Qwen3's `TEZLLM_HEAD_SCREEN`
/// is separate and untouched.
///
/// Note on semantics: with the screen on, greedy decode runs the head in MMVQ
/// end to end (int8-quantized x). The screened argmax is *by construction* the
/// full-MMVQ-head argmax; screened-ON vs the default warp-kernel head is an
/// empirical identity, gated by the reference prompts (no token divergence
/// observed) and the Qwen4-shape consistency GPU test. Sampling, MTP and
/// prompt-lookup never take the screened path (the engine's `screen_ok` gate).
pub fn qwen4_head_screen_enabled() -> bool {
    static ONCE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ONCE.get_or_init(|| match std::env::var("TEZLLM_QWEN4_HEAD_SCREEN") {
        // Kill switch: an explicit "0" disables the screened head.
        Ok(v) => v != "0",
        // Default ON.
        Err(_) => true,
    })
}

/// Device state for the screened output head (T-034). Mirrors T-029's
/// `HeadScreen` (crates/core/src/engine.rs) for the Qwen4 head: same
/// sketch layout, same kernel pipeline, plus the per-token quantized-x
/// buffers (the Qwen4 head-mixer output never leaves the device, so the
/// quantization runs there too).
pub struct Q4HeadScreen {
    sketch: Buffer, // [rows * (cols/4 + cols/32)] 2-bit dithered sketch
    u: Buffer,      // [rows] upper bounds
    best: Buffer,   // [ceil(rows/16)] nomination words
    prep: Buffer,   // [3 * cols/32] per-token dot coefficients
    scalars: Buffer, // [4] threshold, n0, count, overflow
    list: Buffer,   // [CAP] candidate rows
    out_rows: Buffer, // [CAP+1] exact-pass row ids
    out_vals: Buffer, // [CAP+1] exact-pass logits
    qx: Buffer,     // [cols] quantized head-mixer output (int8)
    xs: Buffer,     // [cols/32] per-32 max-abs scales
    pub base: u32,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    n_best: usize,
}

/// Candidate cap; on overflow the token falls back to the full head.
pub const Q4_HEAD_SCREEN_CAP: usize = 4096;

/// Outcome of one screened token: the greedy winner (exact MMVQ logit), or
/// [`ScreenResult::Fallback`] when the candidate list overflows (or an
/// impossible count arrives) — the caller then runs the full MMVQ head and
/// takes its argmax, so the token stays exact either way.
pub enum ScreenResult {
    Winner(i32),
    Fallback,
}

impl Q4HeadScreen {
    /// Build the sketch of a Q6_K matrix (one-time, at load).
    pub fn build_q6k(
        w: *const std::ffi::c_void,
        rows: usize,
        cols: usize,
        row_bytes: usize,
    ) -> Result<Self> {
        // Zeroed: the range kernel seeds an atomicMax from this word.
        let peak = Buffer::upload(&[0u8; 4])?;
        unsafe {
            tezllm_hip::hs_range_q6k(w, rows, cols, row_bytes, peak.ptr().cast())?;
        }
        Device::synchronize()?;
        let peak_bits =
            u32::from_ne_bytes(peak.download()?[0..4].try_into().unwrap());
        // gufo's base math: round the peak up to a scale step, then keep
        // 255 steps of head-room in a u8 scale code.
        const STEP: u32 = 1 << 18;
        let top = peak_bits.div_ceil(STEP) * STEP;
        if top >= 0x7F80_0000 || top < 0x3000_0000 || top < 255 * STEP {
            return Err(CoreError::Config("qwen4 head screen: peak out of range".into()));
        }
        let base = top - 255 * STEP;
        let sketch = Buffer::alloc(rows * (cols / 4 + cols / 32))?;
        unsafe {
            tezllm_hip::hs_encode_q6k(w, rows, cols, row_bytes, base, sketch.ptr())?;
        }
        Device::synchronize()?;
        Ok(Self {
            u: Buffer::alloc(rows * 4)?,
            best: Buffer::alloc(rows.div_ceil(16) * 8)?,
            prep: Buffer::alloc(3 * (cols / 32) * 4)?,
            scalars: Buffer::upload(&[0u8; 16])?,
            list: Buffer::alloc(Q4_HEAD_SCREEN_CAP * 4)?,
            out_rows: Buffer::alloc((Q4_HEAD_SCREEN_CAP + 1) * 4)?,
            out_vals: Buffer::alloc((Q4_HEAD_SCREEN_CAP + 1) * 4)?,
            qx: Buffer::alloc(cols)?,
            xs: Buffer::alloc(cols / 32 * 4)?,
            base,
            rows,
            cols,
            row_bytes,
            n_best: rows.div_ceil(16),
            sketch,
        })
    }

    /// Device pointer of this screen's quantized x (int8), for the overflow
    /// fallback's [`tezllm_hip::gemv_mmvq_preq`].
    pub fn qx_ptr(&self) -> *const i8 {
        self.qx.ptr().cast()
    }

    /// Device pointer of this screen's per-32 x scales.
    pub fn xs_ptr(&self) -> *const f32 {
        self.xs.ptr().cast()
    }

    /// One screened decode step. `w` is the device Q6_K weight matrix and
    /// `head_out_dev` the device head-mixer output (`cols` floats): quantize
    /// it on the device, bound every row from the sketch, compute exact MMVQ
    /// logits only for rows that can still win, and return the greedy winner
    /// (sampler tie-break: lowest row index on equal logits). One device
    /// round trip per token. `TEZLLM_HS_DEBUG=1` prints per-stage timings
    /// and the candidate count / overflow flag.
    pub fn run(
        &self,
        w: *const std::ffi::c_void,
        head_out_dev: *const f32,
    ) -> Result<ScreenResult> {
        let dbg = std::env::var("TEZLLM_HS_DEBUG").is_ok();
        let mut t = std::time::Instant::now();
        let mark = |label: &str, t: &mut std::time::Instant, tot: &mut f64| {
            let e = t.elapsed().as_secs_f64();
            *tot += e;
            if dbg {
                eprintln!("[hs:{label}] {:+.3} ms", e * 1e3);
            }
            *t = std::time::Instant::now();
        };
        let (mut t_scan, mut t_cand, mut t_exact, mut t_host) = (0f64, 0f64, 0f64, 0f64);
        unsafe {
            tezllm_hip::quantize_x8(
                head_out_dev,
                self.qx.ptr().cast(),
                self.xs.ptr().cast(),
                self.cols,
            )?;
            tezllm_hip::hs_prep(
                self.qx.ptr().cast(),
                self.xs.ptr().cast(),
                self.prep.ptr().cast(),
                self.cols,
            )?;
            tezllm_hip::hs_scan(
                self.sketch.ptr(),
                self.base,
                self.qx.ptr().cast(),
                self.prep.ptr().cast(),
                self.u.ptr().cast(),
                self.best.ptr().cast::<u64>(),
                self.rows,
                self.cols,
            )?;
            tezllm_hip::hs_clear(self.scalars.ptr().cast())?;
            tezllm_hip::hs_threshold(
                self.best.ptr().cast::<u64>(),
                self.n_best,
                w,
                self.qx.ptr().cast(),
                self.xs.ptr().cast(),
                self.cols,
                self.row_bytes,
                self.scalars.ptr().cast(),
            )?;
            tezllm_hip::hs_candidates(
                self.u.ptr().cast(),
                self.scalars.ptr().cast(),
                self.rows,
                self.list.ptr().cast(),
                Q4_HEAD_SCREEN_CAP,
            )?;
            // Fixed-grid exact pass (sentinel entries past the list), so
            // the whole token needs a single device round trip.
            tezllm_hip::hs_exact(
                w,
                self.list.ptr().cast::<std::ffi::c_int>(),
                self.scalars.ptr().cast(),
                self.qx.ptr().cast(),
                self.xs.ptr().cast(),
                self.cols,
                self.row_bytes,
                Q4_HEAD_SCREEN_CAP + 1,
                self.out_rows.ptr().cast(),
                self.out_vals.ptr().cast(),
            )?;
            mark("scan", &mut t, &mut t_scan);
        }
        Device::synchronize()?;
        let sc = self.scalars.download()?;
        mark("cand", &mut t, &mut t_cand);
        let sci: [i32; 4] = core::array::from_fn(|i| {
            i32::from_ne_bytes(sc[i * 4..i * 4 + 4].try_into().unwrap())
        });
        let count = sci[2] as usize;
        if dbg {
            eprintln!("[hs] count {count} overflow {}", sci[3]);
        }
        if sci[3] != 0 || count == 0 || count > Q4_HEAD_SCREEN_CAP {
            // Overflow (or an impossible count): this token pays the full
            // head once. Rare by the dither bound; exactness is preserved.
            return Ok(ScreenResult::Fallback);
        }
        let rows_b = self.out_rows.download()?;
        let vals_b = self.out_vals.download()?;
        mark("exact", &mut t, &mut t_exact);
        let ids: &[i32] = unsafe {
            std::slice::from_raw_parts(rows_b.as_ptr().cast::<i32>(), count + 1)
        };
        let vals = bytes_to_f32_slice(&vals_b)[..count + 1].to_vec();
        // Sampler tie-break: first (lowest) index wins on equal logits.
        let mut best = ids[0];
        let mut bestv = vals[0];
        for (&r, &v) in ids.iter().zip(vals.iter()).skip(1) {
            if v > bestv || (v == bestv && r < best) {
                bestv = v;
                best = r;
            }
        }
        mark("host", &mut t, &mut t_host);
        if dbg {
            eprintln!(
                "[hs] total scan {t_scan:.3} cand {t_cand:.3} exact {t_exact:.3} host {t_host:.3} ms"
            );
        }
        Ok(ScreenResult::Winner(best))
    }
}