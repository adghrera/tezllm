//! T-033: in-sequence per-kernel GPU timing via hip event pairs.
//!
//! `TEZLLM_T033_STATS=1` enables a zero-sync recording path: `begin`/`end`
//! bracket each decode launch site with a pre-created hip event pair
//! (recording is an async GPU timestamp write — no host/GPU round trip
//! during generation). `report()`, called after generation, synchronizes
//! the pool and dumps per-slot n / sum / mean / p50 / p90 / max plus
//! per-token ms. The first [`WARMUP_TOKENS`] decode steps are skipped
//! (first-step jitter) and [`COLLECT_TOKENS`] steps are recorded.
//!
//! Slot counts are hardcoded for Qwen4-35B-A3B (41 trunk layers: 30 SSM +
//! 11 full-attn; 2 hc mixers per layer + 1 head mixer; PLE and head once
//! per token). Pools carry a small margin; a slot whose pool runs out
//! simply stops recording. When the env var is unset every entry point is
//! one atomic load.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, Once, OnceLock};

use tezllm_hip::Event;

// Slot ids.
pub const S_ROUTER_GEMV: usize = 0;
pub const S_ROUTER_KERN: usize = 1;
pub const S_GU: usize = 2;
pub const S_SWIGLU: usize = 3;
pub const S_DN: usize = 4;
pub const S_MOE_REDUCE: usize = 5;
pub const S_SSM_QKVZ: usize = 6;
pub const S_SSM_STEP: usize = 7;
pub const S_SSM_OUT: usize = 8;
pub const S_HC_DOWN: usize = 9;
pub const S_HC_UP: usize = 10;
pub const S_HC_COMBINE: usize = 11;
pub const S_ATTN_QKV: usize = 12;
pub const S_ATTN_OUT: usize = 13;
pub const S_HEAD: usize = 14;
pub const S_PLE: usize = 15;
pub const S_TOKEN: usize = 16;
/// T-035: the single-launch fused HC mixer (rmsnorm+down+up+mean in one
/// launch). Only recorded when TEZLLM_QWEN4_HC_FUSED is on; when it is, the
/// hc down/up slots stay empty (the work has no separate launches anymore).
pub const S_HC_FUSED: usize = 17;
pub const N_SLOTS: usize = 18;

pub const NAMES: [&str; N_SLOTS] = [
    "moe router_gemv",
    "moe router_kern",
    "moe gu_batch",
    "moe swiglu",
    "moe dn_batch",
    "moe reduce",
    "ssm qkvz+ba",
    "ssm step",
    "ssm ssm_out",
    "hc down",
    "hc up",
    "hc combine",
    "attn qkv",
    "attn wo",
    "head output",
    "ple (round trip)",
    "TOKEN step",
    "hc fused (1 launch)",
];

/// Launch sites per decode step (83 hc chains: 41*2 mixers + head; pool
/// margin on the hc slots since the head mixer adds one).
const PER_TOKEN: [usize; N_SLOTS] = [41, 41, 41, 41, 41, 41, 30, 30, 30, 88, 88, 82, 11, 11, 1, 1, 1, 88];

const WARMUP_TOKENS: usize = 4;
const COLLECT_TOKENS: usize = 16;

static ENABLED: AtomicBool = AtomicBool::new(false);
static INIT: Once = Once::new();
static COLLECTOR: OnceLock<Mutex<Collector>> = OnceLock::new();

struct Collector {
    token: usize,
    collecting: bool,
    done: bool,
    started: [usize; N_SLOTS],
    paired: [usize; N_SLOTS],
    pending: [bool; N_SLOTS],
    pools: Vec<Vec<(Event, Event)>>,
}

fn init_collector() {
    let on = std::env::var("TEZLLM_T033_STATS").ok().as_deref() == Some("1");
    ENABLED.store(on, Ordering::Relaxed);
    if !on {
        return;
    }
    let pools = (0..N_SLOTS)
        .map(|s| {
            (0..COLLECT_TOKENS * PER_TOKEN[s])
                .map(|_| (Event::new().expect("event create"), Event::new().expect("event create")))
                .collect()
        })
        .collect();
    COLLECTOR
        .set(Mutex::new(Collector {
            token: 0,
            collecting: false,
            done: false,
            started: [0; N_SLOTS],
            paired: [0; N_SLOTS],
            pending: [false; N_SLOTS],
            pools,
        }))
        .ok();
}

/// Call once per decode step, at the top of the device-resident forward.
pub fn new_token() {
    INIT.call_once(init_collector);
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let mut c = COLLECTOR.get().unwrap().lock().unwrap();
    if c.done {
        return;
    }
    c.token += 1;
    if c.token > WARMUP_TOKENS {
        if c.token <= WARMUP_TOKENS + COLLECT_TOKENS {
            c.collecting = true;
        } else {
            c.collecting = false;
            c.done = true;
        }
    }
}

/// Reset the token counter (call when the real decode loop starts, so the
/// collection window lands on decode tokens rather than token-at-a-time
/// prefill — the GPU kernel work is identical, but this keeps the report
/// comparable with decode-phase measurements).
pub fn mark_decode_start() {
    INIT.call_once(init_collector);
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let mut c = COLLECTOR.get().unwrap().lock().unwrap();
    c.token = 0;
    c.collecting = false;
    c.done = false;
    // Discard anything recorded before the reset (token-at-a-time prefill).
    c.started = [0; N_SLOTS];
    c.paired = [0; N_SLOTS];
    c.pending = [false; N_SLOTS];
}

/// Record a start event for `slot` (no-op unless collecting).
#[inline]
pub fn begin(slot: usize) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let mut c = COLLECTOR.get().unwrap().lock().unwrap();
    if !c.collecting {
        return;
    }
    let i = c.started[slot];
    if i >= c.pools[slot].len() || c.pending[slot] {
        return;
    }
    if c.pools[slot][i].0.record().is_err() {
        return;
    }
    c.started[slot] = i + 1;
    c.pending[slot] = true;
}

/// Record the matching end event for `slot`.
#[inline]
pub fn end(slot: usize) {
    if !ENABLED.load(Ordering::Relaxed) {
        return;
    }
    let mut c = COLLECTOR.get().unwrap().lock().unwrap();
    if !c.pending[slot] {
        return;
    }
    c.pending[slot] = false;
    let i = c.started[slot] - 1;
    if c.pools[slot][i].1.record().is_err() {
        return;
    }
    c.paired[slot] = c.paired[slot].max(i + 1);
}

/// Synchronize the pool and dump per-slot statistics. Call after generation.
pub fn report() {
    INIT.call_once(init_collector);
    if !ENABLED.load(Ordering::Relaxed) {
        eprintln!("[t033] stats disabled (set TEZLLM_T033_STATS=1)");
        return;
    }
    let c = COLLECTOR.get().unwrap().lock().unwrap();
    let ntok = c.token.saturating_sub(WARMUP_TOKENS).min(COLLECT_TOKENS);
    eprintln!(
        "[t033] in-sequence GPU kernel time, tokens {}..{} ({} collected):",
        WARMUP_TOKENS + 1,
        WARMUP_TOKENS + ntok,
        ntok
    );
    let mut kernel_ms = 0.0f64;
    let mut token_ms = 0.0f64;
    for s in 0..N_SLOTS {
        let n = c.paired[s];
        if n == 0 {
            continue;
        }
        let mut el: Vec<f32> = Vec::with_capacity(n);
        for i in 0..n {
            let (st, en) = &c.pools[s][i];
            if en.synchronize().is_err() {
                continue;
            }
            if let Ok(ms) = en.elapsed_ms_since(st) {
                el.push(ms);
            }
        }
        el.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let sum: f32 = el.iter().sum();
        let q = |p: f32| el[((el.len() - 1) as f32 * p) as usize];
        eprintln!(
            "{:<16} n={:<5} sum={:>7.2} ms/tok  mean={:>7.1} us  p50={:>7.1}  p90={:>7.1}  max={:>7.1}",
            NAMES[s],
            n,
            sum as f64 / ntok as f64,
            sum * 1000.0 / el.len() as f32,
            q(0.5) * 1000.0,
            q(0.9) * 1000.0,
            el[el.len() - 1] * 1000.0
        );
        if s == S_TOKEN {
            token_ms = sum as f64 / ntok as f64;
        } else {
            kernel_ms += sum as f64 / ntok as f64;
        }
    }
    eprintln!(
        "[t033] instrumented kernels {kernel_ms:.2} ms/tok | token wall {token_ms:.2} ms/tok | uninstrumented+gaps {:.2} ms/tok",
        token_ms - kernel_ms
    );
}