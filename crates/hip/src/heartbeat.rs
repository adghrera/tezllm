//! GPU keep-awake heartbeat for the hybrid (host-logic + device-GEMV) path.
//!
//! gfx1151 + ROCm pay a ~50-90µs latency on the first GPU operation after the
//! device idles for more than ~50µs (clock ramp / queue wake). The hybrid
//! forward issues ~360 short GEMVs per token with host-side logic between
//! every one, so the GPU idles most of the time and **every** call pays that
//! penalty — measured at ~30% of token time on Qwen4-35B (see
//! `gemv_launch_after_idle_gap` / `gemv_heartbeat_keeps_gpu_awake` in the
//! tezllm-hip test suite).
//!
//! Launching a tiny kernel every ~25µs from a background thread keeps the
//! device awake: the post-idle penalty drops from ~65-90µs to ~17-20µs, at a
//! cost of one ~2µs single-warp GEMV per period (negligible against 40 CUs).
//!
//! The heartbeat queue-serializes with the main thread's launches (same
//! default queue); the HIP runtime is thread-safe for this. It never touches
//! model state — only its own private 1x32 Q8_0 buffers.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::{gemv, Buffer};

/// A running keep-awake heartbeat. Stops (signals + joins) on drop.
pub struct Heartbeat {
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    // Keep the tiny buffers alive for the thread's lifetime.
    _w: Buffer,
    _x: Buffer,
    _y: Buffer,
}

impl Drop for Heartbeat {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Default heartbeat period (µs). 10-50µs all measured equivalent; 25 is the
/// middle of the flat region.
pub const DEFAULT_PERIOD_US: u64 = 25;

/// Start the heartbeat: launch a 1x32 Q8_0 GEMV every `period_us` microseconds
/// on the default queue. The device must already be initialized (any GEMV
/// caller has). `TEZLLM_HEARTBEAT` overrides the period; `0` disables.
/// Returns `None` when disabled or the thread could not spawn.
pub fn start(period_us: u64) -> Option<Heartbeat> {
    let period = match std::env::var("TEZLLM_HEARTBEAT") {
        Ok(v) => v.parse::<u64>().unwrap_or(period_us),
        Err(_) => period_us,
    };
    if period == 0 {
        return None;
    }
    // One Q8_0 block (32 values): fp16 d + 32 i8 = 34 B. All-zero weights:
    // the kernel result is irrelevant — only the launch matters.
    let w = Buffer::upload(&[0u8; 34]).ok()?;
    let x = Buffer::alloc(32 * 4).ok()?;
    let y = Buffer::alloc(4).ok()?;
    let (wp, xp, yp) = (w.ptr() as usize, x.ptr() as usize, y.ptr() as usize);
    let stop = Arc::new(AtomicBool::new(false));
    let stop2 = stop.clone();
    let handle = std::thread::Builder::new()
        .name("tezllm-heartbeat".to_string())
        .spawn(move || {
            // Raw pointers cross the thread boundary as usize (Send); they are
            // only used by this thread, which outlives nothing that frees them
            // (the Heartbeat struct keeps the Buffers alive until after join).
            let wp = wp as *mut std::ffi::c_void;
            let xp = xp as *const f32;
            let yp = yp as *mut f32;
            let next = Instant::now();
            let mut i = 0u64;
            while !stop2.load(Ordering::Relaxed) {
                // dtype 8 = Q8_0 (GGUF code); 1 row x 32 cols. Errors ignored:
                // a failing heartbeat must not kill inference (the main thread
                // sees the same error state through its own `finish()` calls).
                unsafe {
                    let _ = gemv(wp, 8, 1, 32, xp, yp);
                }
                i += 1;
                // Busy-wait (not sleep): sleep granularity on Linux is tens of
                // µs, which would let the GPU idle long enough to pay the
                // wake penalty the heartbeat exists to prevent.
                let target = Duration::from_micros(period.saturating_mul(i));
                while next.elapsed() < target {
                    std::hint::spin_loop();
                }
            }
        })
        .ok()?;
    Some(Heartbeat {
        stop,
        handle: Some(handle),
        _w: w,
        _x: x,
        _y: y,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heartbeat_disabled_returns_none() {
        // No device needed: period 0 short-circuits before any allocation.
        std::env::set_var("TEZLLM_HEARTBEAT", "0");
        assert!(start(25).is_none());
        std::env::remove_var("TEZLLM_HEARTBEAT");
    }
}