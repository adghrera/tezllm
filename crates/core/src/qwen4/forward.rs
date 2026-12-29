//! Qwen4-35B (`qwen4exp`) CPU reference forward pass.
//!
//! A direct, correct-by-construction port of llama.cpp's `qwen4exp.cpp` graph,
//! validated stage-by-stage against the oracle dumps (`/tmp/opencode/q4_dumps`).
//!
//! Layout conventions (chosen to match ggml's column-major dumps byte-for-byte):
//! - A per-token activation of logical shape `[dim, ...]` is a flat `Vec<f32>`
//!   with the *last* logical dim contiguous (ggml `ne0` fastest). For a 2-D
//!   `[dim, 1]` that is just `[dim]`. For a 3-D `[dim, heads]` it is
//!   `[heads][dim]` (head-major). Multi-token tensors concatenate tokens in
//!   order, which is exactly ggml's column-major layout for `[dim, n_tokens]`.
//! - The hyper-connection residual `res_hc` is `[n_embd, hc]` per token, stored
//!   stream-major: stream `c` occupies `[c*n_embd, (c+1)*n_embd)`.
//!
//! Processing is strictly sequential (one token at a time); causal attention,
//! the SSM recurrence and the convolutions all reduce to this, so a single pass
//! over a prompt is identical to llama.cpp's batched prefill.

use std::collections::HashMap;

use tezllm_hip::{Buffer, GemvMultiDesc, Pinned};

use crate::qwen4::head_screen::{Q4HeadScreen, ScreenResult};
use crate::qwen4::weights::{
    self, bytes_to_f32_slice, f32_slice_to_bytes, GemvReq, HostTensor, Q4Layer, Qwen4Weights,
};
use crate::qwen4::stats;
use crate::qwen4_config::Qwen4Config;
use crate::{CoreError, Result};

// ---------------------------------------------------------------------------
// per-phase wall-time profiling (TEZLLM_PROFILE)
// ---------------------------------------------------------------------------
// Wraps each forward phase (SSM / attn / MoE / hyper-conn / PLE / head) with a
// wall-time counter and tags the GEMV profiler with the same component, so a
// driver can report per-phase total, GEMV and CPU-only time. Disabled (zero
// cost beyond one OnceLock deref per phase) unless TEZLLM_PROFILE is set.

static FWD_PHASE_NS: [std::sync::atomic::AtomicU64; weights::PROFILE_N_COMP] =
    [const { std::sync::atomic::AtomicU64::new(0) }; weights::PROFILE_N_COMP];

struct PhaseTimer(Option<std::time::Instant>, u32);

impl PhaseTimer {
    #[inline]
    fn start(id: u32) -> Self {
        weights::profile_set_component(id);
        if weights::profile_enabled() {
            PhaseTimer(Some(std::time::Instant::now()), id)
        } else {
            PhaseTimer(None, id)
        }
    }
}

impl Drop for PhaseTimer {
    fn drop(&mut self) {
        if let (Some(t0), true) = (self.0.as_ref(), weights::profile_enabled()) {
            FWD_PHASE_NS[self.1 as usize]
                .fetch_add(t0.elapsed().as_nanos() as u64, std::sync::atomic::Ordering::Relaxed);
        }
    }
}

/// Reset the per-phase wall-time counters (call alongside
/// [`weights::profile_reset`]).
pub fn profile_reset_phases() {
    use std::sync::atomic::Ordering::Relaxed;
    for c in FWD_PHASE_NS.iter() {
        c.store(0, Relaxed);
    }
}

/// Per-phase profiling report: total / gemv / cpu-only seconds per component
/// (meaningful only when `TEZLLM_PROFILE` was set).
pub fn profile_phase_report() -> String {
    use std::sync::atomic::Ordering::Relaxed;
    let mut out = String::new();
    for (id, name) in weights::PROFILE_COMP_NAMES.iter().enumerate() {
        if id == weights::PROFILE_COMP_NONE as usize {
            continue;
        }
        let wall = FWD_PHASE_NS[id].load(Relaxed) as f64 / 1e9;
        let (gemv, calls, bytes) = weights::profile_component_stats(id as u32);
        let gbs = if gemv > 0.0 { (bytes as f64 / 1e9) / gemv } else { 0.0 };
        out.push_str(&format!(
            "\n  {name:<5} wall {wall:.3}s | gemv {gemv:.3}s ({:.0}%) / {calls} calls / {:.2}GB ({gbs:.0} GB/s) | cpu-only {:.3}s",
            if wall > 0.0 { 100.0 * gemv / wall } else { 0.0 },
            bytes as f64 / 1e9,
            wall - gemv
        ));
    }
    out
}

// ---------------------------------------------------------------------------
// math helpers
// ---------------------------------------------------------------------------

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
fn softplus(x: f32) -> f32 {
    // ggml_softplus: log1p(exp(x)) with the x>20 passthrough
    if x > 20.0 {
        x
    } else {
        (1.0f32 + x.exp()).ln()
    }
}

/// RMSNorm over the whole slice (one "stream" / head), ggml_rms_norm: the sum
/// of squares accumulates in f64 (ggml_float), then `x * rsqrt(mean + eps)`.
fn rms_norm(x: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    let mut sum = 0.0f64;
    for &v in x {
        sum += (v * v) as f64;
    }
    let mean = sum / n as f64;
    let scale = 1.0f32 / (((mean + eps as f64) as f32).sqrt());
    x.iter().map(|&v| v * scale).collect()
}

/// In-place RMSNorm over `n`-sized blocks (one per head / stream).
fn rms_norm_blocks(x: &mut [f32], n: usize, eps: f32) {
    for block in x.chunks_mut(n) {
        let mut sum = 0.0f64;
        for &v in block.iter() {
            sum += (v * v) as f64;
        }
        let mean = sum / n as f64;
        let scale = 1.0f32 / (((mean + eps as f64) as f32).sqrt());
        for v in block.iter_mut() {
            *v *= scale;
        }
    }
}

fn softmax(x: &[f32]) -> Vec<f32> {
    let max = x.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut out: Vec<f32> = x.iter().map(|&v| (v - max).exp()).collect();
    let sum: f32 = out.iter().sum();
    for v in out.iter_mut() {
        *v /= sum;
    }
    out
}

// ---------------------------------------------------------------------------
// dump sink (oracle comparison)
// ---------------------------------------------------------------------------

/// Collects named per-token activation blocks for comparison against the
/// oracle dumps. Each `dump` appends one token's flat block; the accumulated
/// Vec is the full token-major tensor (matches ggml column-major bytes).
#[derive(Default)]
pub struct DumpSink {
    pub data: HashMap<String, Vec<f32>>,
}

impl DumpSink {
    pub fn new() -> Self {
        Self::default()
    }
    #[inline]
    pub fn dump(&mut self, name: &str, block: &[f32]) {
        self.data.entry(name.to_string()).or_default().extend_from_slice(block);
    }
}

// ---------------------------------------------------------------------------
// decode state
// ---------------------------------------------------------------------------

/// Recurrent / cache state carried across tokens.
pub struct Qwen4State {
    pub max_seq: usize,
    /// KV cache, one `[max_seq][kv_dim]` per full-attn layer (K then V stored
    /// separately). Indexed by full-attn slot.
    pub k_cache: Vec<Vec<f32>>,
    pub v_cache: Vec<Vec<f32>>,
    /// GDN state, one `[n_v_heads * head_dim * head_dim]` (transposed M) per
    /// SSM layer.
    pub ssm_state: Vec<Vec<f32>>,
    /// Conv1d history, one `[(d_conv-1) * conv_channels]` per SSM layer.
    pub conv_state: Vec<Vec<f32>>,
    /// PLE dilated-conv history `[(K-1)*dil * hc_dim]` (single PLE layer).
    pub ple_conv_state: Vec<f32>,
    /// Every token processed so far (oldest first); the PLE n-gram hash reads
    /// the last `n_gram-1` predecessors from it.
    pub ple_tokens: Vec<i32>,
    /// Number of tokens processed so far (== next position).
    pub n_tok: usize,
}

/// The MTP draft block's own KV cache (one full-attn layer, layer
/// `n_trunk`). Positions mirror the main sequence: `draft.n_tok` counts
/// tokens consumed by the draft, and cache entry `p` holds the K/V of the
/// token at main position `p`. Reset/truncated alongside the main state
/// whenever the draft diverges from it.
pub struct NextnState {
    pub k_cache: Vec<f32>,
    pub v_cache: Vec<f32>,
    pub n_tok: usize,
}

impl NextnState {
    pub fn new(cfg: &Qwen4Config, max_seq: usize) -> Self {
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        Self {
            k_cache: vec![0.0; max_seq * kv_dim],
            v_cache: vec![0.0; max_seq * kv_dim],
            n_tok: 0,
        }
    }

    /// Drop all draft entries at positions `>= keep` (after a rejected
    /// draft token, only the accepted prefix stays valid).
    pub fn truncate(&mut self, keep: usize) {
        self.n_tok = keep.min(self.n_tok);
    }
}

/// Snapshot of the recurrent state that a batched forward advances but a
/// position-indexed KV cache does not need (KV entries beyond the current
/// position are simply overwritten on re-forward). Used to roll back a
/// batched MTP verification to the accepted prefix on rejection.
pub struct RecurrentSnapshot {
    pub ssm_state: Vec<Vec<f32>>,
    pub conv_state: Vec<Vec<f32>>,
    pub ple_conv_state: Vec<f32>,
    pub ple_tokens: Vec<i32>,
    pub n_tok: usize,
    /// Device SSM state per layer `(conv_state, state)`, when the device
    /// SSM path is active; `None` on the host path (host state above is
    /// the whole story then).
    pub dev_ssm: Option<Vec<(Vec<u8>, Vec<u8>)>>,
}

impl Qwen4State {
    pub fn new(cfg: &Qwen4Config, max_seq: usize, n_trunk: usize) -> Self {
        let kv_dim = cfg.n_head_kv * cfg.head_dim;
        // The MTP block (last of `n_layer`) is skipped, so count the layer types
        // over the trunk only.
        let n_full = (0..n_trunk).filter(|&i| cfg.is_full_attn(i)).count();
        let n_ssm = n_trunk - n_full;
        let ssm_state_len = cfg.ssm_dt_rank * cfg.ssm_state * cfg.ssm_state;
        let conv_channels = cfg.ssm_state * cfg.ssm_groups * 2 + cfg.ssm_state * cfg.ssm_dt_rank;
        Self {
            max_seq,
            k_cache: vec![vec![0.0; max_seq * kv_dim]; n_full],
            v_cache: vec![vec![0.0; max_seq * kv_dim]; n_full],
            ssm_state: vec![vec![0.0; ssm_state_len]; n_ssm],
            conv_state: vec![vec![0.0; (cfg.ssm_conv_kernel - 1) * conv_channels]; n_ssm],
            ple_conv_state: vec![0.0; (cfg.ple_conv_kernel - 1) * cfg.ple_ngram * cfg.hc_count * cfg.n_embd],
            ple_tokens: Vec::new(),
            n_tok: 0,
        }
    }
}

// ---------------------------------------------------------------------------
// parallel SSM section (worker-pool job)
// ---------------------------------------------------------------------------

/// One token's parallelizable SSM section: per-head L2-norm of q/k, the
/// gated-delta recurrence and the gated RMSNorm — see
/// [`Qwen4Forward::ssm_layer`].
///
/// # Safety invariants (why the `Sync` impl below is sound)
///
/// [`Pool::run`](crate::pool::Pool::run) calls [`SsmParJob::run`]
/// concurrently from all participants. Every mutable buffer is partitioned
/// by the same strided mapping "worker `w` handles items `w, w+n, w+2n, …`":
///
/// - `q`/`k` (phase 1): disjoint `d_state`-sized chunks; the `bar_l2`
///   barrier orders phase 2 (which only reads them) after phase 1.
/// - `state`/`out` (phase 2): disjoint `d_state²` state blocks and
///   `d_state` output slices — one per v-head.
/// - `out`/`normed` (phase 3): the same head→worker mapping as phase 2
///   (phases 2+3 are fused per head), so each worker reads the `out` slice
///   it wrote itself and writes a disjoint `normed` slice — no cross-worker
///   access at all.
/// - `v`, `z`, `ssm_norm`, `gate`, `beta` are read-only.
///
/// Raw pointers are never shared across a barrier or between workers: each
/// use derives a short-lived slice for the calling worker's own items only.
struct SsmParJob<'a> {
    /// `[n_k_heads * d_state]` — L2-normalized in place (phase 1).
    q: *mut f32,
    /// `[n_k_heads * d_state]` — L2-normalized in place (phase 1).
    k: *mut f32,
    /// `[d_inner]` conv-output values (read-only).
    v: &'a [f32],
    /// `[d_inner]` gate projection (read-only, phase 3).
    z: &'a [f32],
    /// `[d_state]` norm weights (read-only, phase 3).
    ssm_norm: &'a [f32],
    /// `[n_v_heads]` (read-only).
    gate: &'a [f32],
    /// `[n_v_heads]` (read-only).
    beta: &'a [f32],
    /// `[n_v_heads * d_state²]` recurrent state — see invariants above.
    state: *mut f32,
    /// `[d_inner]` recurrence output — see invariants above.
    out: *mut f32,
    /// `[d_inner]` gated-norm output — see invariants above.
    normed: *mut f32,
    d_state: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    rms_eps: f32,
    scale: f32,
    /// Phase barrier: phase 2 must not read q/k until phase 1 has normalized
    /// every chunk. Single use (the job is constructed fresh per layer).
    bar_l2: std::sync::atomic::AtomicUsize,
}

// SAFETY: the phase-wise disjointness above ensures no two workers ever
// touch the same memory concurrently; `bar_l2` orders the only phase
// transition (q/k chunk writes in phase 1 → reads in phase 2). The
// immutable references are `Sync`; the raw pointers follow the same strided
// partition, and each worker only ever derives slices for its own items.
unsafe impl Sync for SsmParJob<'_> {}

impl SsmParJob<'_> {
    /// Run this worker's share (`w` of `n` participants):
    /// 1. L2-normalize the q/k heads (2·`n_k_heads` chunks),
    /// 2. then, fused per v-head: the gated-delta recurrence and its gated
    ///    RMSNorm (same worker does both, so `out` needs no second barrier).
    fn run(&self, w: usize, n: usize) {
        let ds = self.d_state;

        // Phase 1: L2-normalize q and k per head: x / sqrt(sum(x^2) + eps).
        let n_chunks = 2 * self.n_k_heads;
        for c in (w..n_chunks).step_by(n) {
            let blk: &mut [f32] = if c < self.n_k_heads {
                // SAFETY: disjoint `d_state` chunk; see struct invariants.
                unsafe { std::slice::from_raw_parts_mut(self.q.add(c * ds), ds) }
            } else {
                let c2 = c - self.n_k_heads;
                // SAFETY: as above.
                unsafe { std::slice::from_raw_parts_mut(self.k.add(c2 * ds), ds) }
            };
            let mut ss = 0.0f32;
            for &val in blk.iter() {
                ss += val * val;
            }
            let inv = 1.0 / (ss + self.rms_eps).sqrt();
            for val in blk.iter_mut() {
                *val *= inv;
            }
        }
        // Order phase 2 after phase 1 (heads read q/k chunks that another
        // worker may have normalized).
        self.bar_l2.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        while self.bar_l2.load(std::sync::atomic::Ordering::Acquire) < n {
            std::hint::spin_loop();
        }

        // Phases 2+3, fused per head (same worker: recurrence → gated norm).
        for hv in (w..self.n_v_heads).step_by(n) {
            self.rec_head(hv);
            self.norm_head(hv);
        }
    }

    /// Gated-delta recurrence for v-head `hv` — bit-identical to the serial
    /// loop it replaces (same op order, f32 throughout).
    fn rec_head(&self, hv: usize) {
        let ds = self.d_state;
        let qk_head = hv % self.n_k_heads; // q/k head for this v-head
        // SAFETY: disjoint per-head slices; see struct invariants. The
        // slices live only for this call.
        let q_h: &[f32] =
            unsafe { std::slice::from_raw_parts(self.q.add(qk_head * ds), ds) };
        let k_h: &[f32] =
            unsafe { std::slice::from_raw_parts(self.k.add(qk_head * ds), ds) };
        let v_h = &self.v[hv * ds..(hv + 1) * ds];
        let block: &mut [f32] = unsafe {
            std::slice::from_raw_parts_mut(self.state.add(hv * ds * ds), ds * ds)
        };
        let g = self.gate[hv].exp();
        // state *= exp(gate)
        for val in block.iter_mut() {
            *val *= g;
        }
        // delta[j] = (v[j] - dot(block[j,:], k)) * beta
        let mut delta = [0.0f32; 256]; // capacity asserted at construction
        for j in 0..ds {
            let mut sum = 0.0f32;
            for i in 0..ds {
                sum += block[j * ds + i] * k_h[i];
            }
            delta[j] = (v_h[j] - sum) * self.beta[hv];
        }
        // block[j,:] += delta[j] * k  and  out[j] = dot(block[j,:], q) * scale
        let out_h: &mut [f32] =
            unsafe { std::slice::from_raw_parts_mut(self.out.add(hv * ds), ds) };
        for j in 0..ds {
            let mut dot = 0.0f32;
            for i in 0..ds {
                block[j * ds + i] += delta[j] * k_h[i];
                dot += block[j * ds + i] * q_h[i];
            }
            out_h[j] = dot * self.scale;
        }
    }

    /// Gated RMSNorm for v-head `hv`: `rms_norm(out) * ssm_norm * sigmoid(z)`
    /// — bit-identical to the serial `rms_norm` + scaling it replaces (f64
    /// accumulation, same order of multiplies).
    fn norm_head(&self, hv: usize) {
        let ds = self.d_state;
        // SAFETY: this worker wrote `out[hv]` itself in `rec_head`; the
        // slice is read-only here.
        let out_h: &[f32] =
            unsafe { std::slice::from_raw_parts(self.out.add(hv * ds), ds) };
        let mut sum = 0.0f64;
        for &v in out_h {
            sum += (v * v) as f64;
        }
        let mean = sum / ds as f64;
        let scale = 1.0f32 / (((mean + self.rms_eps as f64) as f32).sqrt());
        // SAFETY: disjoint per-head slice; see struct invariants.
        let normed_h: &mut [f32] =
            unsafe { std::slice::from_raw_parts_mut(self.normed.add(hv * ds), ds) };
        for d in 0..ds {
            normed_h[d] =
                out_h[d] * scale * self.ssm_norm[d] * sigmoid(self.z[hv * ds + d]);
        }
    }
}

// ---------------------------------------------------------------------------
// device-resident SSM step (GPU path)
// ---------------------------------------------------------------------------

/// Per-SSM-layer device state for [`tezllm_hip::ssm_step`]: the conv history
/// and gated-delta recurrent state live on the device (zeroed at sequence
/// start), plus the layer's small f32 weights (`conv1d`, `ssm_norm`, and the
/// packed `dt` = `[dt_bias | a]`).
struct DevSsmLayer {
    conv_state: Buffer,
    state: Buffer,
    conv_w: Buffer,
    norm_w: Buffer,
    dt: Buffer,
}

/// Shared scratch + per-layer state for device SSM steps. The host
/// `Qwen4State` conv/ssm slots are left untouched on the GPU path; the
/// device state is reset whenever a fresh sequence starts (`pos == 0`).
/// `TEZLLM_DEV_SSM=0` falls back to the host `SsmParJob` path.
struct DevSsm {
    layers: Vec<DevSsmLayer>,
    input: Buffer,
    conv_out: Buffer,
    normed: Buffer,
    in_pin: Pinned,
    out_pin: Pinned,
    channels: usize,
    d_inner: usize,
    d_state: usize,
    n_k_heads: usize,
    n_v_heads: usize,
    k: usize,
    eps: f32,
    scale: f32,
}

impl DevSsm {
    fn reset(&self) -> Result<()> {
        for l in &self.layers {
            l.conv_state.memset_zero()?;
            l.state.memset_zero()?;
        }
        Ok(())
    }

    /// Run one SSM step for `slot`: `qkvz` is the `[channels + d_inner]`
    /// qkv-gate GEMV output and `ba` the `[2*n_v_heads]` beta/alpha output.
    /// Returns the gated-norm output `[d_inner]` on the device (no download),
    /// so the following `ssm_out` GEMV can read it directly.
    fn step_ptr(&mut self, slot: usize, qkvz: &[f32], ba: &[f32]) -> Result<*const f32> {
        let mut bytes = f32_slice_to_bytes(qkvz);
        bytes.extend_from_slice(&f32_slice_to_bytes(ba));
        self.in_pin.store(&bytes)?;
        self.input.copy_from_pinned(&self.in_pin, bytes.len())?;
        let l = &self.layers[slot];
        let input_ptr = self.input.ptr().cast::<f32>();
        let z_ptr = unsafe { input_ptr.add(self.channels) };
        let ba_ptr = unsafe { input_ptr.add(self.channels + self.d_inner) };
        unsafe {
            tezllm_hip::ssm_step(
                input_ptr,
                z_ptr,
                ba_ptr,
                l.conv_state.ptr().cast::<f32>(),
                l.state.ptr().cast::<f32>(),
                l.conv_w.ptr().cast::<f32>(),
                l.norm_w.ptr().cast::<f32>(),
                l.dt.ptr().cast::<f32>(),
                self.conv_out.ptr().cast::<f32>(),
                self.normed.ptr().cast::<f32>(),
                self.channels,
                self.d_inner,
                self.d_state,
                self.n_k_heads,
                self.n_v_heads,
                self.k,
                self.eps,
                self.scale,
            )
        }?;
        Ok(self.normed.ptr().cast::<f32>())
    }

    /// T-032: run one SSM step when `self.input` is already filled on device
    /// (the qkvz/ba gemv_multi writes `[qkv | z | ba]` straight into it). No
    /// upload; returns the gated-norm output `[d_inner]` device pointer.
    fn step_ptr_from_device(&mut self, slot: usize) -> Result<*const f32> {
        let l = &self.layers[slot];
        let input_ptr = self.input.ptr().cast::<f32>();
        let z_ptr = unsafe { input_ptr.add(self.channels) };
        let ba_ptr = unsafe { input_ptr.add(self.channels + self.d_inner) };
        unsafe {
            tezllm_hip::ssm_step(
                input_ptr,
                z_ptr,
                ba_ptr,
                l.conv_state.ptr().cast::<f32>(),
                l.state.ptr().cast::<f32>(),
                l.conv_w.ptr().cast::<f32>(),
                l.norm_w.ptr().cast::<f32>(),
                l.dt.ptr().cast::<f32>(),
                self.conv_out.ptr().cast::<f32>(),
                self.normed.ptr().cast::<f32>(),
                self.channels,
                self.d_inner,
                self.d_state,
                self.n_k_heads,
                self.n_v_heads,
                self.k,
                self.eps,
                self.scale,
            )
        }?;
        Ok(self.normed.ptr().cast::<f32>())
    }

    /// Run one SSM step and download the gated-norm output `[d_inner]`.
    fn step(&mut self, slot: usize, qkvz: &[f32], ba: &[f32]) -> Result<Vec<f32>> {
        self.step_ptr(slot, qkvz, ba)?;
        self.normed.download_to_pinned(&mut self.out_pin, self.d_inner * 4)?;
        Ok(bytes_to_f32_slice(&self.out_pin.take(self.d_inner * 4)))
    }

    /// Download every layer's recurrent (conv + state) buffers.
    fn snapshot(&self) -> Result<Vec<(Vec<u8>, Vec<u8>)>> {
        self.layers
            .iter()
            .map(|l| Ok((l.conv_state.download()?, l.state.download()?)))
            .collect()
    }

    /// Upload a [`Self::snapshot`] back into the device buffers.
    fn restore(&self, snap: &[(Vec<u8>, Vec<u8>)]) -> Result<()> {
        for (l, (conv, state)) in self.layers.iter().zip(snap) {
            l.conv_state.copy_from_host(conv)?;
            l.state.copy_from_host(state)?;
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// device-resident hyper-connection mixer (GPU path)
// ---------------------------------------------------------------------------

/// T-035: the single-launch fused HC mixer (`TEZLLM_QWEN4_HC_FUSED=1` opts
/// in; the per-launch chain stays the default until the task's perf bar is
/// met — see the T-035 note in docs/TASKS.md. `=0` forces the chain back.)
static HC_FUSED_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

fn hc_fused_enabled() -> bool {
    *HC_FUSED_ON.get_or_init(|| {
        std::env::var("TEZLLM_QWEN4_HC_FUSED")
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

/// T-035: block count of the fused mixer launch. The phases are work-stealing
/// take loops, so any grid is correct; this sizes the dominant up-GEMV phase
/// (~1024 8-warp tiles) with a few blocks per CU on the 40-CU gfx1151.
const HC_FUSED_GRID: usize = 160;

/// T-035: the split-K split count `launch_splitk` would choose for a down
/// shape, or `None` when the plain GEMV path handles it instead or the fused
/// kernel's tile guards do not qualify. Mirrors `launch_splitk` exactly so
/// the fused kernel chunks and reduces in the same order; on top of that the
/// 8-warp tile must hold whole rows and the split count must divide the tile.
fn hc_fused_down_splits(rows: usize, cols: usize) -> Option<usize> {
    if (cols & 127) != 0 {
        return None;
    }
    let n_chunks = cols >> 7;
    if n_chunks < 2 {
        return None;
    }
    let splits = if rows >= 65536 {
        2
    } else if rows > 2048 {
        return None;
    } else {
        (320 + rows - 1) / rows
    };
    if splits < 2 {
        return None;
    }
    let splits = splits.min(8).min(n_chunks);
    if splits < 2 || !matches!(splits, 2 | 4 | 8) || (rows * splits) % 8 != 0 {
        return None;
    }
    Some(splits)
}

/// Scratch + norm weights for the device `hc_mix`: one H2D upload of
/// `res_hc`, then rmsnorm → down GEMV → lo split → up GEMV → gated mean all
/// on device, one D2H download. `TEZLLM_DEV_HC=0` falls back to the host
/// version.
struct DevHc {
    /// Per trunk layer: (attn norm, ffn norm) device buffers.
    norms: Vec<(Buffer, Buffer)>,
    /// MTP draft layer (`blk.<n_trunk>`, present only with MTP on):
    /// (attn norm, ffn norm) device buffers.
    nextn_norms: Option<(Buffer, Buffer)>,
    /// MTP draft head norm device buffer (present only with MTP on).
    nextn_head_norm: Option<Buffer>,
    head_norm: Buffer,
    res: Buffer,
    xn: Buffer,
    lo_inject: Buffer,
    lo: Buffer,
    inject: Buffer,
    gate: Buffer,
    mixed: Buffer,
    /// Fast-GEMM (T-021) int8 quantization scratch for the down/up inputs
    /// (sized for the larger input, `hc * e`).
    qx: Buffer,
    qxs: Buffer,
    /// T-035: zeroed 32-byte control counters for the fused mixer launch
    /// (the kernel resets them for the next launch).
    ctl: Buffer,
    in_pin: Pinned,
    out_pin: Pinned,
    inject_pin: Pinned,
    e: usize,
    hc: usize,
    n_lo: usize,
    eps: f32,
}

impl DevHc {
    /// T-035: split count for the fused single-launch mixer on this
    /// (down, up) shape pair, or `None` when the shape does not qualify —
    /// the caller then runs the per-launch chain unchanged. Q8_0 only; the
    /// down shape must qualify for `launch_splitk` with a tile-divisible
    /// split count, the up shape must be whole 8-warp tiles, and the up
    /// input vector (`up.cols`) must fit the down output (`lo_inject`).
    fn fused_mixer_splits(&self, down: &HostTensor, up: &HostTensor) -> Option<usize> {
        if down.dtype != tezllm_hip::refcpu::Q8_0 || up.dtype != tezllm_hip::refcpu::Q8_0 {
            return None;
        }
        if (up.cols & 127) != 0 || (up.rows & 7) != 0 || (self.e & 255) != 0 {
            return None;
        }
        if up.cols > down.rows {
            return None;
        }
        hc_fused_down_splits(down.rows, down.cols)
    }

    /// Kernel chain only (no upload/download): grouped RMSNorm -> down GEMV
    /// -> up GEMV -> gated mean, all on device. Shared by [`Self::run`] (host
    /// round trip) and [`Self::run_from_device`] (device-resident); identical
    /// kernels and scratch buffers give identical bits.
    ///
    /// T-035: when the shape qualifies and `TEZLLM_QWEN4_HC_FUSED=1` opts
    /// in, the whole chain runs as ONE fused launch
    /// ([`hc_mix_fused`](tezllm_hip::hc_mix_fused)) instead of the six
    /// per-launch kernels; bits are identical either way.
    #[allow(clippy::too_many_arguments)]
    fn run_chain(
        &mut self,
        res_dev: *const f32,
        norm_ptr: *const f32,
        down: &HostTensor,
        up: &HostTensor,
        want_inject: bool,
    ) -> Result<()> {
        // T-035: fused single-launch mixer (opt-in: TEZLLM_QWEN4_HC_FUSED=1).
        if hc_fused_enabled() {
            if let Some(splits) = self.fused_mixer_splits(down, up) {
                let dg = down.gpu.as_ref().unwrap();
                let ug = up.gpu.as_ref().unwrap();
                let inv_hc = 1.0 / self.hc as f32;
                stats::begin(stats::S_HC_FUSED);
                unsafe {
                    tezllm_hip::hc_mix_fused(
                        res_dev,
                        norm_ptr,
                        self.xn.ptr().cast::<f32>(),
                        dg.w.ptr(),
                        down.rows,
                        down.cols,
                        splits,
                        self.lo_inject.ptr().cast::<f32>(),
                        self.inject.ptr().cast::<f32>(),
                        self.n_lo,
                        want_inject,
                        ug.w.ptr(),
                        up.rows,
                        up.cols,
                        inv_hc,
                        self.gate.ptr().cast::<f32>(),
                        self.mixed.ptr().cast::<f32>(),
                        self.e,
                        self.hc,
                        self.eps,
                        inv_hc,
                        self.ctl.ptr(),
                        HC_FUSED_GRID,
                    )?;
                }
                stats::end(stats::S_HC_FUSED);
                return Ok(());
            }
        }
        unsafe {
            tezllm_hip::hc_rmsnorm(
                res_dev,
                norm_ptr,
                self.xn.ptr().cast::<f32>(),
                self.e,
                self.hc,
                self.eps,
            )?;
            stats::begin(stats::S_HC_DOWN);
            let dg = down.gpu.as_ref().unwrap();
            let down_fast = weights::gemm_fast_enabled(down.dtype, down.cols);
            if down_fast {
                // Fast sudot4 path (T-021); fall back to plain gemv.
                let fast = tezllm_hip::gemm_fast(
                    dg.w.ptr(),
                    down.dtype,
                    down.rows,
                    down.cols,
                    self.xn.ptr().cast::<f32>(),
                    self.lo_inject.ptr().cast::<f32>(),
                    1,
                    self.qx.ptr().cast::<i8>(),
                    self.qxs.ptr().cast::<f32>(),
                );
                if fast.is_err() {
                    tezllm_hip::gemv(
                        dg.w.ptr(),
                        down.dtype,
                        down.rows,
                        down.cols,
                        self.xn.ptr().cast::<f32>(),
                        self.lo_inject.ptr().cast::<f32>(),
                    )?;
                }
            } else {
                tezllm_hip::gemv(
                    dg.w.ptr(),
                    down.dtype,
                    down.rows,
                    down.cols,
                    self.xn.ptr().cast::<f32>(),
                    self.lo_inject.ptr().cast::<f32>(),
                )?;
            }
            stats::end(stats::S_HC_DOWN);
            stats::begin(stats::S_HC_UP);
            let up_fast = weights::gemm_fast_enabled(up.dtype, up.cols);
            if up_fast {
                // Fast sudot4 path (T-021): materialize lo first, then
                // quantize and run the B=1 GEMM kernel.
                tezllm_hip::hc_lo(
                    self.lo_inject.ptr().cast::<f32>(),
                    self.lo.ptr().cast::<f32>(),
                    self.inject.ptr().cast::<f32>(),
                    self.n_lo,
                    if want_inject { self.hc } else { 0 },
                    1.0 / self.hc as f32,
                )?;
                let ug = up.gpu.as_ref().unwrap();
                let fast = tezllm_hip::gemm_fast(
                    ug.w.ptr(),
                    up.dtype,
                    up.rows,
                    up.cols,
                    self.lo.ptr().cast::<f32>(),
                    self.gate.ptr().cast::<f32>(),
                    1,
                    self.qx.ptr().cast::<i8>(),
                    self.qxs.ptr().cast::<f32>(),
                );
                if fast.is_err() {
                    tezllm_hip::gemv(
                        ug.w.ptr(),
                        up.dtype,
                        up.rows,
                        up.cols,
                        self.lo.ptr().cast::<f32>(),
                        self.gate.ptr().cast::<f32>(),
                    )?;
                }
            } else if up.dtype == tezllm_hip::refcpu::Q8_0 && up.cols % 128 == 0 {
                // Fused: the up GEMV applies silu(inv_hc * lo_inject) itself,
                // skipping the lo materialization round trip.
                if want_inject {
                    tezllm_hip::hc_inject(
                        self.lo_inject.ptr().cast::<f32>(),
                        self.inject.ptr().cast::<f32>(),
                        self.n_lo,
                        self.hc,
                        1.0 / self.hc as f32,
                    )?;
                }
                let ug = up.gpu.as_ref().unwrap();
                tezllm_hip::gemv_q8_0_silu(
                    ug.w.ptr(),
                    up.rows,
                    up.cols,
                    self.lo_inject.ptr().cast::<f32>(),
                    self.gate.ptr().cast::<f32>(),
                    1.0 / self.hc as f32,
                )?;
            } else {
                tezllm_hip::hc_lo(
                    self.lo_inject.ptr().cast::<f32>(),
                    self.lo.ptr().cast::<f32>(),
                    self.inject.ptr().cast::<f32>(),
                    self.n_lo,
                    if want_inject { self.hc } else { 0 },
                    1.0 / self.hc as f32,
                )?;
                let ug = up.gpu.as_ref().unwrap();
                tezllm_hip::gemv(
                    ug.w.ptr(),
                    up.dtype,
                    up.rows,
                    up.cols,
                    self.lo.ptr().cast::<f32>(),
                    self.gate.ptr().cast::<f32>(),
                )?;
            }
            stats::end(stats::S_HC_UP);
            tezllm_hip::hc_gated_mean(
                self.xn.ptr().cast::<f32>(),
                self.gate.ptr().cast::<f32>(),
                self.mixed.ptr().cast::<f32>(),
                self.e,
                self.hc,
                1.0 / self.hc as f32,
            )?;
        }
        Ok(())
    }

    /// Run one `hc_mix` (or head mixer when `want_inject` is false) on device
    /// with a host round trip: upload `res_hc`, run [`Self::run_chain`], then
    /// download `mixed` (+ `inject`). `norm_ptr` is the device norm buffer for
    /// this mixer; `down`/`up` are GPU-backed tensors. Returns `(mixed,
    /// inject)`; `inject` is empty for the head mixer.
    fn run(
        &mut self,
        res_hc: &[f32],
        norm_ptr: *const f32,
        down: &HostTensor,
        up: &HostTensor,
        want_inject: bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        self.in_pin.store(&f32_slice_to_bytes(res_hc))?;
        self.res.copy_from_pinned(&self.in_pin, res_hc.len() * 4)?;
        self.run_chain(self.res.ptr().cast::<f32>(), norm_ptr, down, up, want_inject)?;
        self.mixed.download_to_pinned(&mut self.out_pin, self.e * 4)?;
        let mixed = bytes_to_f32_slice(&self.out_pin.take(self.e * 4));
        let inject = if want_inject {
            self.inject.download_to_pinned(&mut self.inject_pin, self.hc * 4)?;
            bytes_to_f32_slice(&self.inject_pin.take(self.hc * 4))
        } else {
            Vec::new()
        };
        Ok((mixed, inject))
    }

    /// T-032: run one `hc_mix` fully device-resident. `res_dev` is the
    /// persistent `[hc*e]` residual (already on device, kept current by the
    /// device `hc_combine`). The kernel chain is identical to [`Self::run`],
    /// but `mixed` and `inject` stay on device and are returned as pointers
    /// (no download); `inject` is null for the head mixer.
    fn run_from_device(
        &mut self,
        res_dev: *const f32,
        norm_ptr: *const f32,
        down: &HostTensor,
        up: &HostTensor,
        want_inject: bool,
    ) -> Result<(*const f32, *const f32)> {
        self.run_chain(res_dev, norm_ptr, down, up, want_inject)?;
        Ok((
            self.mixed.ptr().cast::<f32>(),
            if want_inject {
                self.inject.ptr().cast::<f32>()
            } else {
                std::ptr::null()
            },
        ))
    }
}

/// Device scratch for the MoE epilogue: gate/up outputs stay on device,
/// SwiGLU runs per pair, the down batch reads the activations directly and
/// the weighted sum over experts runs on device too (one D2H of [n_embd]
/// per layer). `TEZLLM_DEV_MOE=0` falls back to the host activation path.
struct DevMoe {
    /// gate/up outputs, `(2*n_used + 2) * expert_ffn` floats.
    gu: Buffer,
    /// SwiGLU activations, `(n_used + 1) * expert_ffn` floats.
    act: Buffer,
    /// down outputs, `(n_used + 1) * n_embd` floats.
    dn: Buffer,
    /// weighted-sum output, `n_embd` floats.
    out: Buffer,
    /// reduction weights (expert weights + shared gate), `n_used + 1` floats.
    wgt: Buffer,
    wgt_pin: Pinned,
    out_pin: Pinned,
    // --- T-032 device-resident router outputs (built by `moe_router_kernel`) ---
    /// Per-trunk-layer shared-expert gate rows `ffn_gate_inp_shexp` `[e]`,
    /// uploaded once; layer `il` lives at offset `il * e`.
    shexp_gates: Buffer,
    /// top-k expert ids `[n_used]` (device), written by the router kernel.
    ids: Buffer,
    /// `gemv_multi` descriptors for the gu batch `(2*n_used + 2)` then the dn
    /// batch `(n_used + 1)`, written by the router kernel.
    descs: Buffer,
    /// row prefix sums for the gu batch `[n_gu + 1]` (device).
    gu_cum: Buffer,
    /// row prefix sums for the dn batch `[n_dn + 1]` (device).
    dn_cum: Buffer,
    /// router logits `[n_expert]` (device): `ffn_gate_inp @ ffn_in`, the
    /// router kernel's input.
    router_logits: Buffer,
}

// ---------------------------------------------------------------------------
// T-032: device-resident decode orchestration
// ---------------------------------------------------------------------------

/// Persistent device state for the fully device-resident decode step
/// ([`Qwen4Forward::forward_token_dev_res`]): the residual stream never
/// leaves the device between mixers, so the only host↔device traffic per
/// token is one initial residual upload, the PLE round trip, one qkv
/// download + one attn_out upload per full-attention layer, and the final
/// logits + residual downloads. Active only when the SSM/HC/MoE device
/// paths are all present and `TEZLLM_DEV_RES` is not `0`.
struct DevRes {
    /// Persistent residual `[hc*e]` (stream-major) — the decode-time source
    /// of truth for `res_hc`, kept current by the device `hc_combine`.
    res: Buffer,
    /// Download/upload scratch for `res` (PLE round trip + final handoff).
    res_pin: Pinned,
    /// Shared attention qkv output `[q_full + 2*kv_dim]` floats (one buffer,
    /// reused by every full-attention layer; consumed within the layer).
    qkv: Buffer,
    /// Download scratch for the qkv slice the host attention needs.
    qkv_pin: Pinned,
    /// H2D scratch for the host-computed attention output `[n_head*head_dim]`.
    attn_in: Buffer,
    attn_in_pin: Pinned,
    /// Shared block output `[e]` (ssm_out / wo target) feeding `hc_combine`.
    blk_out: Buffer,
    /// Head logits `[vocab]` (device) + download scratch.
    logits: Buffer,
    logits_pin: Pinned,
}

/// Parallel GQA attention job: worker `w` handles heads `w, w+n, …`, each
/// writing only its own `attn_out` row with the serial loop's accumulation
/// order — bit-identical to the serial version.
struct AttnJob {
    q: *const f32,
    k: *const f32,
    v: *const f32,
    out: *mut f32,
    n_head: usize,
    head_dim: usize,
    kv_dim: usize,
    group: usize,
    pos: usize,
    kq_scale: f32,
}

// SAFETY: heads are partitioned by worker; each worker only reads its own
// q row and writes its own attn_out row (k/v caches are read-only here).
unsafe impl Sync for AttnJob {}

impl AttnJob {
    /// Run this worker's share (`w` of `n` participants).
    fn run(&self, w: usize, n: usize) {
        let mut h = w;
        while h < self.n_head {
            let hk = h / self.group;
            // scores over positions 0..=pos
            let mut scores = Vec::with_capacity(self.pos + 1);
            let mut max_s = f32::NEG_INFINITY;
            for p in 0..=self.pos {
                let mut dot = 0.0f32;
                for d in 0..self.head_dim {
                    dot += unsafe { *self.q.add(h * self.head_dim + d) }
                        * unsafe { *self.k.add(p * self.kv_dim + hk * self.head_dim + d) };
                }
                dot *= self.kq_scale;
                scores.push(dot);
                if dot > max_s {
                    max_s = dot;
                }
            }
            // Softmax weights once per position (p-outer/d-inner keeps the
            // same per-d accumulation order as the serial loop).
            let mut weights = Vec::with_capacity(self.pos + 1);
            let mut sum_exp = 0.0f32;
            for &s in scores.iter() {
                let ew = (s - max_s).exp();
                sum_exp += ew;
                weights.push(ew);
            }
            for wgt in weights.iter_mut() {
                *wgt /= sum_exp;
            }
            // weighted sum of v into this head's row (zeroed; += in p order)
            let out_row = unsafe {
                std::slice::from_raw_parts_mut(self.out.add(h * self.head_dim), self.head_dim)
            };
            for p in 0..=self.pos {
                let wgt = weights[p];
                let v_base = p * self.kv_dim + hk * self.head_dim;
                for d in 0..self.head_dim {
                    out_row[d] += wgt * unsafe { *self.v.add(v_base + d) };
                }
            }
            h += n;
        }
    }
}

// ---------------------------------------------------------------------------
// the forward runner
// ---------------------------------------------------------------------------

pub struct Qwen4Forward {
    pub w: Qwen4Weights,
    pub cfg: Qwen4Config,
    /// Number of trunk layers (excludes the MTP block).
    pub n_trunk: usize,
    rope_cos: Vec<Vec<f32>>,
    rope_sin: Vec<Vec<f32>>,
    // layer → cache slot (usize::MAX == not used)
    pub kv_slot: Vec<usize>,
    ssm_slot: Vec<usize>,
    is_ple: Vec<bool>,
    /// Persistent worker pool for the per-token host-side recurrences (SSM
    /// gated-delta). Created at model load; joins on drop.
    pool: crate::pool::Pool,
    /// Device-resident SSM step state (GPU path only; `None` on the CPU path
    /// or when `TEZLLM_DEV_SSM=0`).
    dev_ssm: std::cell::RefCell<Option<DevSsm>>,
    /// Device-resident `hc_mix` scratch (GPU path only; `None` on the CPU
    /// path or when `TEZLLM_DEV_HC=0`).
    dev_hc: std::cell::RefCell<Option<DevHc>>,
    /// Device scratch for the MoE gate/up → SwiGLU → down chain (GPU path
    /// only; `None` on the CPU path or when `TEZLLM_DEV_MOE=0`).
    dev_moe: std::cell::RefCell<Option<DevMoe>>,
    /// T-032: device-resident decode orchestration (GPU path only; `None`
    /// when any of the SSM/HC/MoE device paths is unavailable or
    /// `TEZLLM_DEV_RES=0`).
    dev_res: std::cell::RefCell<Option<DevRes>>,
    /// T-034: screened greedy output head, built at load when
    /// `TEZLLM_QWEN4_HEAD_SCREEN=1`, the lm_head is a device-resident Q6_K
    /// matrix and the device-resident decode path is live. `None` otherwise;
    /// decode then uses the full-head GEMV.
    pub head_screen: Option<Q4HeadScreen>,
}

/// Head selection for [`Qwen4Forward::forward_dev_res`]: the full head
/// (logits + residual download, as every pre-existing path does) or the
/// T-034 screened greedy head (token only, no full-vocab traffic).
enum HeadMode {
    Full,
    Screened,
}

/// Result of one device-resident decode step: either the full head's
/// `(logits, res)` pair or the screened head's greedy token.
enum HeadOutcome {
    Full { logits: Vec<f32>, res: Vec<f32> },
    Token(i32),
}

impl Qwen4Forward {
    pub fn new(mut w: Qwen4Weights, cfg: Qwen4Config, n_trunk: usize) -> Result<Self> {
        // M-RoPE (text): all position components equal, so it reduces to a
        // standard RoPE with theta_P = pos * freq_base^(-2P/n_dims), applied
        // NEOX-style to pairs (P, P + n_dims/2) within the first n_dims dims.
        let n_dims = cfg.rope_dim;
        let n_pairs = n_dims / 2;
        let theta_scale = (cfg.rope_theta.powf(-2.0 / n_dims as f32)) as f32;
        let mut rope_cos = Vec::new();
        let mut rope_sin = Vec::new();
        for pos in 0..4096usize {
            let mut cos = vec![0.0f32; n_pairs];
            let mut sin = vec![0.0f32; n_pairs];
            // freq for pair p is theta_scale^p, so the angle is pos * theta_scale^p
            let mut theta = pos as f32;
            for p in 0..n_pairs {
                cos[p] = theta.cos();
                sin[p] = theta.sin();
                theta *= theta_scale;
            }
            rope_cos.push(cos);
            rope_sin.push(sin);
        }

        let mut kv_slot = vec![usize::MAX; n_trunk];
        let mut ssm_slot = vec![usize::MAX; n_trunk];
        let mut is_ple = vec![false; n_trunk];
        let mut nkv = 0;
        let mut nssm = 0;
        for il in 0..n_trunk {
            // Validate that each layer carries the tensors its block type needs,
            // so a malformed/partial GGUF fails here with a clear message rather
            // than panicking on an `unwrap` deep inside the forward pass. The
            // required set mirrors exactly what `ssm_layer` / `attn_layer` /
            // `ple` dereference.
            let l = &w.layers[il];
            let block_kind = if cfg.is_full_attn(il) { "full-attn" } else { "SSM" };
            let need = |present: bool, what: &str| -> Result<()> {
                if !present {
                    return Err(CoreError::Config(format!(
                        "blk.{il} ({block_kind}) is missing {what}"
                    )));
                }
                Ok(())
            };
            if cfg.is_full_attn(il) {
                need(l.attn_q.is_some(), "attn_q.weight")?;
                need(l.attn_k.is_some(), "attn_k.weight")?;
                need(l.attn_v.is_some(), "attn_v.weight")?;
                need(l.attn_output.is_some(), "attn_output.weight")?;
                kv_slot[il] = nkv;
                nkv += 1;
            } else {
                need(l.attn_qkv_gate.is_some(), "attn_qkv_gate.weight")?;
                need(l.ssm_beta_alpha.is_some(), "ssm_beta_alpha.weight")?;
                need(l.ssm_conv1d.is_some(), "ssm_conv1d.weight")?;
                need(l.ssm_a.is_some(), "ssm_a")?;
                need(l.ssm_dt_bias.is_some(), "ssm_dt.bias")?;
                need(l.ssm_norm.is_some(), "ssm_norm.weight")?;
                need(l.ssm_out.is_some(), "ssm_out.weight")?;
                ssm_slot[il] = nssm;
                nssm += 1;
            }
            if cfg.ple_layers.contains(&(il as i32)) {
                need(l.ple_key.is_some(), "ple_key.weight")?;
                need(l.ple_value.is_some(), "ple_value.weight")?;
                need(l.ple_norm_key.is_some(), "ple_norm_key.weight")?;
                need(l.ple_norm_query.is_some(), "ple_norm_query.weight")?;
                need(l.ple_norm_conv.is_some(), "ple_norm_conv.weight")?;
                need(l.ple_conv1d.is_some(), "ple_conv1d.weight")?;
                is_ple[il] = true;
            }
        }

        // Device-resident SSM state, only when the SSM GEMVs are GPU-backed
        // (so the qkv/ba outputs land on the device path) and not disabled.
        let dev_ssm = if nssm > 0
            && std::env::var("TEZLLM_DEV_SSM").map(|v| v != "0").unwrap_or(true)
            && w.layers
                .iter()
                .find(|l| l.attn_qkv_gate.is_some())
                .and_then(|l| l.attn_qkv_gate.as_ref())
                .map_or(false, |t| t.gpu.is_some())
        {
            let d_state = cfg.ssm_state;
            let n_k_heads = cfg.ssm_groups;
            let n_v_heads = cfg.ssm_dt_rank;
            let d_inner = n_v_heads * d_state;
            let channels = d_state * n_k_heads * 2 + d_inner;
            let k = cfg.ssm_conv_kernel;
            let mut layers = Vec::with_capacity(nssm);
            for (il, l) in w.layers.iter().enumerate() {
                if ssm_slot[il] == usize::MAX {
                    continue;
                }
                let mut dt_packed = l.ssm_dt_bias.as_ref().unwrap().clone();
                dt_packed.extend_from_slice(l.ssm_a.as_ref().unwrap());
                layers.push(DevSsmLayer {
                    conv_state: Buffer::alloc((k - 1) * channels * 4)?,
                    state: Buffer::alloc(n_v_heads * d_state * d_state * 4)?,
                    conv_w: Buffer::upload(&f32_slice_to_bytes(l.ssm_conv1d.as_ref().unwrap()))?,
                    norm_w: Buffer::upload(&f32_slice_to_bytes(l.ssm_norm.as_ref().unwrap()))?,
                    dt: Buffer::upload(&f32_slice_to_bytes(&dt_packed))?,
                });
            }
            let in_len = channels + d_inner + 2 * n_v_heads;
            Some(DevSsm {
                layers,
                input: Buffer::alloc(in_len * 4)?,
                conv_out: Buffer::alloc(channels * 4)?,
                normed: Buffer::alloc(d_inner * 4)?,
                in_pin: Pinned::alloc(in_len * 4)?,
                out_pin: Pinned::alloc(d_inner * 4)?,
                channels,
                d_inner,
                d_state,
                n_k_heads,
                n_v_heads,
                k,
                eps: cfg.rms_eps,
                scale: 1.0 / (d_state as f32).sqrt(),
            })
        } else {
            None
        };

        let dev_hc = if std::env::var("TEZLLM_DEV_HC").map(|v| v != "0").unwrap_or(true)
            && w.layers
                .first()
                .and_then(|l| l.hc_attn_down_inject.gpu.as_ref())
                .is_some()
        {
            let e = cfg.n_embd;
            let hc = cfg.hc_count;
            let n_lo = cfg.hc_low_rank;
            let mut norms = Vec::with_capacity(n_trunk);
            for l in w.layers.iter() {
                norms.push((
                    Buffer::upload(&f32_slice_to_bytes(&l.hc_attn_norm))?,
                    Buffer::upload(&f32_slice_to_bytes(&l.hc_ffn_norm))?,
                ));
            }
            // MTP draft norms, uploaded only when the draft block is
            // loaded (TEZLLM_QWEN4_MTP=1); without them the draft falls
            // back to the host hc_mix path exactly as before.
            let (nextn_norms, nextn_head_norm) = match (&w.nextn_layer, &w.nextn) {
                (Some(layer), Some(nextn))
                    if layer.hc_attn_down_inject.gpu.is_some() =>
                {
                    (
                        Some((
                            Buffer::upload(&f32_slice_to_bytes(&layer.hc_attn_norm))?,
                            Buffer::upload(&f32_slice_to_bytes(&layer.hc_ffn_norm))?,
                        )),
                        Some(Buffer::upload(&f32_slice_to_bytes(&nextn.hc_head_norm))?),
                    )
                }
                _ => (None, None),
            };
            Some(DevHc {
                norms,
                nextn_norms,
                nextn_head_norm,
                head_norm: Buffer::upload(&f32_slice_to_bytes(&w.head.hc_norm))?,
                res: Buffer::alloc(hc * e * 4)?,
                xn: Buffer::alloc(hc * e * 4)?,
                lo_inject: Buffer::alloc((n_lo + hc) * 4)?,
                lo: Buffer::alloc(n_lo * 4)?,
                inject: Buffer::alloc(hc * 4)?,
                gate: Buffer::alloc(hc * e * 4)?,
                mixed: Buffer::alloc(e * 4)?,
                qx: Buffer::alloc(hc * e)?,
                qxs: Buffer::alloc(hc * e / 32 * 4)?,
                ctl: {
                    let b = Buffer::alloc(32)?;
                    b.memset_zero()?;
                    b
                },
                in_pin: Pinned::alloc(hc * e * 4)?,
                out_pin: Pinned::alloc(e * 4)?,
                inject_pin: Pinned::alloc(hc * 4)?,
                e,
                hc,
                n_lo,
                eps: cfg.rms_eps,
            })
        } else {
            None
        };

        let dev_moe = if std::env::var("TEZLLM_DEV_MOE").map(|v| v != "0").unwrap_or(true)
            && w.layers.first().map_or(false, |l| l.ffn_gate_exps.gpu.is_some())
        {
            let ff = cfg.expert_ffn;
            let n_used = cfg.expert_used;
            let e = cfg.n_embd;
            // Shared-expert gate rows for every trunk layer, uploaded once
            // (the router kernel reads layer `il` at offset `il * e`).
            let mut shexp = vec![0.0f32; n_trunk * e];
            for (i, l) in w.layers.iter().enumerate().take(n_trunk) {
                shexp[i * e..(i + 1) * e].copy_from_slice(&l.ffn_gate_inp_shexp);
            }
            let n_gu = 2 * n_used + 2;
            let n_dn = n_used + 1;
            Some(DevMoe {
                gu: Buffer::alloc((2 * n_used + 2) * ff * 4)?,
                act: Buffer::alloc((n_used + 1) * ff * 4)?,
                dn: Buffer::alloc((n_used + 1) * e * 4)?,
                out: Buffer::alloc(e * 4)?,
                wgt: Buffer::alloc((n_used + 1) * 4)?,
                wgt_pin: Pinned::alloc((n_used + 1) * 4)?,
                out_pin: Pinned::alloc(e * 4)?,
                shexp_gates: Buffer::upload(&f32_slice_to_bytes(&shexp))?,
                ids: Buffer::alloc(n_used * 4)?,
                descs: Buffer::alloc((n_gu + n_dn) * std::mem::size_of::<GemvMultiDesc>())?,
                gu_cum: Buffer::alloc((n_gu + 1) * 4)?,
                dn_cum: Buffer::alloc((n_dn + 1) * 4)?,
                router_logits: Buffer::alloc(cfg.expert_count * 4)?,
            })
        } else {
            None
        };

        // T-032: device-resident decode orchestration — only when all three
        // device paths are present (the orchestration chains their kernels)
        // and not disabled.
        let dev_res = if dev_ssm.is_some() && dev_hc.is_some() && dev_moe.is_some()
            && std::env::var("TEZLLM_DEV_RES").map(|v| v != "0").unwrap_or(true)
        {
            let e = cfg.n_embd;
            let hc = cfg.hc_count;
            let q_full = cfg.n_head * 2 * cfg.head_dim;
            let kv_dim = cfg.n_head_kv * cfg.head_dim;
            Some(DevRes {
                res: Buffer::alloc(hc * e * 4)?,
                res_pin: Pinned::alloc(hc * e * 4)?,
                qkv: Buffer::alloc((q_full + 2 * kv_dim) * 4)?,
                qkv_pin: Pinned::alloc((q_full + 2 * kv_dim) * 4)?,
                attn_in: Buffer::alloc(cfg.n_head * cfg.head_dim * 4)?,
                attn_in_pin: Pinned::alloc(cfg.n_head * cfg.head_dim * 4)?,
                blk_out: Buffer::alloc(e * 4)?,
                logits: Buffer::alloc(cfg.vocab_size * 4)?,
                logits_pin: Pinned::alloc(cfg.vocab_size * 4)?,
            })
        } else {
            None
        };

        // T-032: the keep-awake heartbeat exists for the hybrid path, where
        // the GPU idles between host-driven GEMVs and pays a post-idle wake
        // penalty on every launch. The device-resident orchestration keeps
        // the device busy with back-to-back kernels instead, and the
        // heartbeat's ~1 launch per 25µs then queue-serializes against
        // decode — measured ~2.7ms/token of wasted GPU time on Qwen4-35B
        // (heartbeat-off decode is faster). Stop it whenever the device path
        // is active; `TEZLLM_HEARTBEAT` still controls the fallback path.
        if dev_res.is_some() {
            drop(w.heartbeat.take());
        }

        // T-034: screened greedy head — one-time sketch build at load, only
        // when the flag is set, the lm_head is a device-resident Q6_K matrix
        // (the hs_* kernels are Q6_K-specific) and the device-resident decode
        // path is live (the screened step quantizes the head-mixer output on
        // the device). ~143 MB (136 MiB) of device memory for Qwen4-35B's head.
        let head_screen = if dev_res.is_some()
            && crate::qwen4::head_screen::qwen4_head_screen_enabled()
            && w.head.output.gpu.is_some()
            && w.head.output.dtype == 14 // Q6_K
            && w.head.output.cols % 256 == 0
        {
            let t = &w.head.output;
            let g = t.gpu.as_ref().unwrap();
            if g.row_pitch > 0 {
                return Err(CoreError::Config(
                    "qwen4 head screen: padded row pitch unsupported".into(),
                ));
            }
            let rb = g.w.size() / t.rows;
            let t_build = std::time::Instant::now();
            let hs = Q4HeadScreen::build_q6k(g.w.ptr(), t.rows, t.cols, rb)?;
            eprintln!(
                "[q4-head-screen] sketch built in {:.0} ms ({:.1} MB device, {}x{} Q6_K)",
                t_build.elapsed().as_secs_f64() * 1e3,
                (t.rows * (t.cols / 4 + t.cols / 32)) as f64 / 1e6,
                t.rows,
                t.cols,
            );
            Some(hs)
        } else {
            None
        };

        Ok(Self {
            w,
            cfg,
            n_trunk,
            rope_cos,
            rope_sin,
            kv_slot,
            ssm_slot,
            is_ple,
            pool: crate::pool::Pool::new(),
            dev_ssm: std::cell::RefCell::new(dev_ssm),
            dev_hc: std::cell::RefCell::new(dev_hc),
            dev_moe: std::cell::RefCell::new(dev_moe),
            dev_res: std::cell::RefCell::new(dev_res),
            head_screen,
        })
    }

    /// T-032: the device-resident decode path is live (the screened head
    /// T-034 chains onto it).
    pub fn dev_res_active(&self) -> bool {
        self.dev_res.borrow().is_some()
    }

    /// Apply RoPE to the first `rope_dim` dims of one head's `head_dim` vector.
    fn rope(&self, x: &mut [f32], pos: usize) {
        let n_pairs = self.cfg.rope_dim / 2;
        let cos = &self.rope_cos[pos];
        let sin = &self.rope_sin[pos];
        let half = n_pairs; // NEOX offset
        for p in 0..n_pairs {
            let x0 = x[p];
            let x1 = x[p + half];
            x[p] = x0 * cos[p] - x1 * sin[p];
            x[p + half] = x0 * sin[p] + x1 * cos[p];
        }
    }

    // --- hyper-connections -------------------------------------------------

    /// `hc_mix`: grouped-RMSNorm the `[n_embd, hc]` residual, project to the
    /// low-rank gate, and collapse the streams by their gated mean.
    /// Returns `(mixed [n_embd], inject [hc])`.
    fn hc_mix(
        &self,
        il: usize,
        is_attn: bool,
        res_hc: &[f32],
        w_norm: &[f32],
        w_up: &HostTensor,
        w_down_inject: &HostTensor,
    ) -> (Vec<f32>, Vec<f32>) {
        // GPU path: the whole mixer on device (one round trip).
        if self.dev_hc.borrow().is_some() {
            let norm_ptr = {
                let dh = self.dev_hc.borrow();
                let dh = dh.as_ref().unwrap();
                if is_attn {
                    dh.norms[il].0.ptr().cast::<f32>()
                } else {
                    dh.norms[il].1.ptr().cast::<f32>()
                }
            };
            let mut dh = self.dev_hc.borrow_mut();
            return dh
                .as_mut()
                .unwrap()
                .run(res_hc, norm_ptr, w_down_inject, w_up, true)
                .expect("hc_mix device");
        }
        self.hc_mix_host(res_hc, w_norm, w_up, w_down_inject)
    }

    /// Host-only `hc_mix` (grouped RMSNorm + low-rank gate + inject split).
    /// The device path in [`Self::hc_mix`] is indexed by trunk layer, so the
    /// MTP draft block (which has no device mixer entry) uses this directly.
    fn hc_mix_host(
        &self,
        res_hc: &[f32],
        w_norm: &[f32],
        w_up: &HostTensor,
        w_down_inject: &HostTensor,
    ) -> (Vec<f32>, Vec<f32>) {
        let e = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        // grouped RMSNorm: per stream (n_embd dims), then * w_norm [hc*e].
        let mut xn = res_hc.to_vec();
        rms_norm_blocks(&mut xn, e, self.cfg.rms_eps);
        for i in 0..xn.len() {
            xn[i] *= w_norm[i];
        }
        // xn is now [hc*e] stream-major (stream c at c*e).
        // lo_inject = w_down_inject [hc_low_rank + hc, hc*e] @ xn, scaled 1/hc.
        let lo_inject = w_down_inject.gemv(&xn);
        let inv_hc = 1.0 / hc as f32;
        let n_lo = self.cfg.hc_low_rank;
        // lo = first n_lo rows (silu), inject = last hc rows.
        let mut lo: Vec<f32> = lo_inject[..n_lo].iter().map(|&v| silu(v * inv_hc)).collect();
        let inject: Vec<f32> = lo_inject[n_lo..].iter().map(|&v| v * inv_hc).collect();
        // gate = w_up [hc*e, n_lo] @ lo
        let _ = &mut lo;
        let gate = w_up.gemv(&lo);
        // mixed = mean_c(xn * sigmoid(gate)), both stream-major [hc, e].
        let mut mixed = vec![0.0f32; e];
        for c in 0..hc {
            for d in 0..e {
                let g = sigmoid(gate[c * e + d]);
                mixed[d] += xn[c * e + d] * g;
            }
        }
        for v in mixed.iter_mut() {
            *v *= inv_hc;
        }
        (mixed, inject)
    }

    /// `hc_combine`: `res[c] += block_out * 2*sigmoid(inject[c])`.
    fn hc_combine(&self, res_hc: &mut [f32], block_out: &[f32], inject: &[f32]) {
        let e = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        for c in 0..hc {
            let w = 2.0 * sigmoid(inject[c]);
            for d in 0..e {
                res_hc[c * e + d] += block_out[d] * w;
            }
        }
    }

    /// Head `hc_mix`: like [`Self::hc_mix`] but with a plain `w_down` (no
    /// inject split) and no inject output. Used for the final mixer only.
    fn hc_mix_head(&self, res_hc: &[f32], w_norm: &[f32], w_down: &HostTensor, w_up: &HostTensor) -> Vec<f32> {
        if self.dev_hc.borrow().is_some() {
            let norm_ptr = {
                let dh = self.dev_hc.borrow();
                dh.as_ref().unwrap().head_norm.ptr().cast::<f32>()
            };
            let mut dh = self.dev_hc.borrow_mut();
            let (mixed, _) = dh
                .as_mut()
                .unwrap()
                .run(res_hc, norm_ptr, w_down, w_up, false)
                .expect("hc_mix_head device");
            return mixed;
        }
        self.hc_mix_head_host(res_hc, w_norm, w_down, w_up)
    }

    /// MTP draft `hc_mix`: device path when the draft layer's norms were
    /// uploaded into `DevHc` (MTP on + `TEZLLM_DEV_HC` not disabled),
    /// host path otherwise. One round trip instead of two GEMV round
    /// trips per mixer.
    fn hc_mix_nextn(
        &self,
        is_attn: bool,
        res_hc: &[f32],
        w_norm: &[f32],
        w_up: &HostTensor,
        w_down_inject: &HostTensor,
    ) -> (Vec<f32>, Vec<f32>) {
        if self.dev_hc.borrow().as_ref().and_then(|dh| dh.nextn_norms.as_ref()).is_some() {
            let norm_ptr = {
                let dh = self.dev_hc.borrow();
                let dh = dh.as_ref().unwrap();
                let norms = dh.nextn_norms.as_ref().unwrap();
                if is_attn { norms.0.ptr().cast::<f32>() } else { norms.1.ptr().cast::<f32>() }
            };
            let mut dh = self.dev_hc.borrow_mut();
            return dh
                .as_mut()
                .unwrap()
                .run(res_hc, norm_ptr, w_down_inject, w_up, true)
                .expect("hc_mix_nextn device");
        }
        self.hc_mix_host(res_hc, w_norm, w_up, w_down_inject)
    }

    /// MTP draft head mixer: device path when the draft head norm was
    /// uploaded into `DevHc`, host path otherwise.
    fn hc_mix_nextn_head(
        &self,
        res_hc: &[f32],
        w_norm: &[f32],
        w_down: &HostTensor,
        w_up: &HostTensor,
    ) -> Vec<f32> {
        if self.dev_hc.borrow().as_ref().and_then(|dh| dh.nextn_head_norm.as_ref()).is_some() {
            let norm_ptr = {
                let dh = self.dev_hc.borrow();
                dh.as_ref().unwrap().nextn_head_norm.as_ref().unwrap().ptr().cast::<f32>()
            };
            let mut dh = self.dev_hc.borrow_mut();
            let (mixed, _) = dh
                .as_mut()
                .unwrap()
                .run(res_hc, norm_ptr, w_down, w_up, false)
                .expect("hc_mix_nextn_head device");
            return mixed;
        }
        self.hc_mix_head_host(res_hc, w_norm, w_down, w_up)
    }

    /// Host-only head mixer (the device path above uses the trunk head's
    /// device-resident norm, so the MTP draft head — whose norm lives in
    /// the host `nextn` weights — uses this directly).
    fn hc_mix_head_host(
        &self,
        res_hc: &[f32],
        w_norm: &[f32],
        w_down: &HostTensor,
        w_up: &HostTensor,
    ) -> Vec<f32> {
        let e = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        let mut xn = res_hc.to_vec();
        rms_norm_blocks(&mut xn, e, self.cfg.rms_eps);
        for i in 0..xn.len() {
            xn[i] *= w_norm[i];
        }
        let inv_hc = 1.0 / hc as f32;
        // lo = silu((w_down @ xn) / hc); w_down is [hc_low_rank, hc*e]
        let lo_raw = w_down.gemv(&xn);
        let lo: Vec<f32> = lo_raw.iter().map(|&v| silu(v * inv_hc)).collect();
        let gate = w_up.gemv(&lo);
        let mut mixed = vec![0.0f32; e];
        for c in 0..hc {
            for d in 0..e {
                mixed[d] += xn[c * e + d] * sigmoid(gate[c * e + d]);
            }
        }
        for v in mixed.iter_mut() {
            *v *= inv_hc;
        }
        mixed
    }

    /// Batched `hc_mix` over several positions (the inputs are independent
    /// per position, so the down/up GEMVs batch across them). Returns
    /// `(mixed, inject)` per position, in order.
    fn hc_mix_batch(
        &self,
        res_hcs: &[Vec<f32>],
        w_norm: &[f32],
        w_up: &HostTensor,
        w_down_inject: &HostTensor,
    ) -> Result<(Vec<Vec<f32>>, Vec<Vec<f32>>)> {
        let e = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        let mut xns: Vec<Vec<f32>> = Vec::with_capacity(res_hcs.len());
        for res_hc in res_hcs {
            let mut xn = res_hc.clone();
            rms_norm_blocks(&mut xn, e, self.cfg.rms_eps);
            for i in 0..xn.len() {
                xn[i] *= w_norm[i];
            }
            xns.push(xn);
        }
        let inv_hc = 1.0 / hc as f32;
        let n_lo = self.cfg.hc_low_rank;
        let lo_injects = w_down_inject.gemm_rows(0, w_down_inject.rows, &xns.iter().map(|x| x.as_slice()).collect::<Vec<_>>())?;
        let mut los: Vec<Vec<f32>> = Vec::with_capacity(res_hcs.len());
        let mut injects: Vec<Vec<f32>> = Vec::with_capacity(res_hcs.len());
        for lo_inject in &lo_injects {
            los.push(lo_inject[..n_lo].iter().map(|&v| silu(v * inv_hc)).collect());
            injects.push(lo_inject[n_lo..].iter().map(|&v| v * inv_hc).collect());
        }
        let gates = w_up.gemm_rows(0, w_up.rows, &los.iter().map(|x| x.as_slice()).collect::<Vec<_>>())?;
        let mut mixeds = Vec::with_capacity(res_hcs.len());
        for (xn, gate) in xns.iter().zip(&gates) {
            let mut mixed = vec![0.0f32; e];
            for c in 0..hc {
                for d in 0..e {
                    mixed[d] += xn[c * e + d] * sigmoid(gate[c * e + d]);
                }
            }
            for v in mixed.iter_mut() {
                *v *= inv_hc;
            }
            mixeds.push(mixed);
        }
        Ok((mixeds, injects))
    }

    /// Batched head mixer (down/up GEMMs across positions).
    fn hc_mix_head_batch(&self, res_hcs: &[Vec<f32>], w_norm: &[f32], w_down: &HostTensor, w_up: &HostTensor) -> Result<Vec<Vec<f32>>> {
        let e = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        let mut xns: Vec<Vec<f32>> = Vec::with_capacity(res_hcs.len());
        for res_hc in res_hcs {
            let mut xn = res_hc.clone();
            rms_norm_blocks(&mut xn, e, self.cfg.rms_eps);
            for i in 0..xn.len() {
                xn[i] *= w_norm[i];
            }
            xns.push(xn);
        }
        let inv_hc = 1.0 / hc as f32;
        let lo_raws = w_down.gemm_rows(0, w_down.rows, &xns.iter().map(|x| x.as_slice()).collect::<Vec<_>>())?;
        let los: Vec<Vec<f32>> = lo_raws.iter().map(|lo_raw| lo_raw.iter().map(|&v| silu(v * inv_hc)).collect()).collect();
        let gates = w_up.gemm_rows(0, w_up.rows, &los.iter().map(|x| x.as_slice()).collect::<Vec<_>>())?;
        let mut mixeds = Vec::with_capacity(res_hcs.len());
        for (xn, gate) in xns.iter().zip(&gates) {
            let mut mixed = vec![0.0f32; e];
            for c in 0..hc {
                for d in 0..e {
                    mixed[d] += xn[c * e + d] * sigmoid(gate[c * e + d]);
                }
            }
            for v in mixed.iter_mut() {
                *v *= inv_hc;
            }
            mixeds.push(mixed);
        }
        Ok(mixeds)
    }

    // --- SSM (gated-delta) layer --------------------------------------------

    /// One gated-delta (linear-attention) block. `x` is the mixed [n_embd].
    /// Updates the per-layer conv + recurrent state in `state`.
    fn ssm_layer(&mut self, il: usize, x: &[f32], state: &mut Qwen4State, _dump: &mut DumpSink) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let layer = &self.w.layers[il];
        let slot = self.ssm_slot[il];

        let d_state = cfg.ssm_state; // 128
        let n_k_heads = cfg.ssm_groups; // 16
        let n_v_heads = cfg.ssm_dt_rank; // 32
        let d_inner = n_v_heads * d_state; // 4096
        let conv_channels = d_state * n_k_heads * 2 + d_inner; // 8192

        // qkvz = attn_qkv_gate @ x and ba = ssm_beta_alpha @ x share the input
        // x → one batched launch (both Q8_0; the multi-kernel dispatches per row).
        let qkvz_t = layer.attn_qkv_gate.as_ref().unwrap();
        let ba_t = layer.ssm_beta_alpha.as_ref().unwrap();
        let batched = self
            .w
            .gemv_batch(&[GemvReq::full(qkvz_t), GemvReq::full(ba_t)], &[x, x])?;
        let qkvz = &batched[0];
        let ba = &batched[1];

        // GPU path: conv + recurrence + gated norm on device, state resident.
        // The normed output stays on device and feeds ssm_out directly.
        if self.dev_ssm.borrow().is_some() {
            let x_dev = {
                let mut dev = self.dev_ssm.borrow_mut();
                dev.as_mut().unwrap().step_ptr(slot, qkvz, ba)?
            };
            return layer.ssm_out.as_ref().unwrap().gemv_from_device(x_dev);
        }

        let qkv_mixed = &qkvz[..conv_channels]; // 8192
        let z = &qkvz[conv_channels..]; // 4096

        // beta / alpha from ssm_beta_alpha [64, 2048]
        let mut beta = vec![0.0f32; n_v_heads];
        let mut gate = vec![0.0f32; n_v_heads];
        for j in 0..n_v_heads {
            beta[j] = sigmoid(ba[j]);
            let alpha_biased = ba[n_v_heads + j] + layer.ssm_dt_bias.as_ref().unwrap()[j];
            let a_softplus = softplus(alpha_biased);
            gate[j] = a_softplus * layer.ssm_a.as_ref().unwrap()[j];
        }

        // depthwise causal conv (kernel K) over the conv state + current qkv
        let k = cfg.ssm_conv_kernel;
        let conv_w = layer.ssm_conv1d.as_ref().unwrap(); // flat [conv_channels * k], GGUF order [ch*k + kk]
        let conv_state = &mut state.conv_state[slot];
        let mut conv_out = vec![0.0f32; conv_channels];
        for ch in 0..conv_channels {
            // window: conv_state[0..k-1] then current qkv_mixed[ch]
            let mut sum = 0.0f32;
            for i0 in 0..k {
                let xv = if i0 < k - 1 {
                    conv_state[i0 * conv_channels + ch]
                } else {
                    qkv_mixed[ch]
                };
                // w[i0, ch] = conv_w[ch * k + i0]
                sum += xv * conv_w[ch * k + i0];
            }
            conv_out[ch] = silu(sum);
        }
        // shift the conv state left (drop oldest slot), append the current qkv
        for i in 0..k - 2 {
            conv_state.copy_within((i + 1) * conv_channels..(i + 2) * conv_channels, i * conv_channels);
        }
        for ch in 0..conv_channels {
            conv_state[(k - 2) * conv_channels + ch] = qkv_mixed[ch];
        }

        // split conv output into q / k / v heads
        // q: channels [0, d_state*n_k_heads), k: [...], v: [2*d_state*n_k_heads, ...)
        let q_len = d_state * n_k_heads; // 2048
        let mut q = vec![0.0f32; q_len];
        let mut kk = vec![0.0f32; q_len];
        let mut v = vec![0.0f32; d_inner];
        q.copy_from_slice(&conv_out[..q_len]);
        kk.copy_from_slice(&conv_out[q_len..2 * q_len]);
        v.copy_from_slice(&conv_out[2 * q_len..]);

        // L2-normalize q and k per head, run the gated-delta recurrence and
        // apply the gated RMSNorm — all parallel across v-heads on the worker
        // pool. Every phase maps heads/chunks to workers with the same
        // stride, so each head's state block and output slice is private to
        // one worker, and the per-head arithmetic is exactly the serial
        // loop's — results are bit-identical to the single-threaded path.
        let ssm_state_slot: &mut [f32] = &mut state.ssm_state[slot];
        let scale = 1.0 / (d_state as f32).sqrt();
        let mut gdn_out = vec![0.0f32; d_inner];
        let mut normed = vec![0.0f32; d_inner];
        let ssm_norm = layer.ssm_norm.as_ref().unwrap();
        assert!(d_state <= 256, "ssm d_state {d_state} exceeds stack delta capacity");
        let job = SsmParJob {
            q: q.as_mut_ptr(),
            k: kk.as_mut_ptr(),
            v: &v,
            z,
            ssm_norm: &ssm_norm[..],
            gate: &gate,
            beta: &beta,
            state: ssm_state_slot.as_mut_ptr(),
            out: gdn_out.as_mut_ptr(),
            normed: normed.as_mut_ptr(),
            d_state,
            n_k_heads,
            n_v_heads,
            rms_eps: cfg.rms_eps,
            scale,
            bar_l2: std::sync::atomic::AtomicUsize::new(0),
        };
        self.pool.run(|w, n| job.run(w, n));

        // ssm_out @ normed → block_out [n_embd]
        Ok(layer.ssm_out.as_ref().unwrap().gemv(&normed))
    }

    /// Batched SSM step for several positions: projections via GEMM, then
    /// the conv/recurrence stepped sequentially per position (the state
    /// carries across positions), then the output GEMM batched.
    fn ssm_batch(&self, il: usize, xs: &[Vec<f32>], state: &mut Qwen4State, dump: &mut DumpSink) -> Result<Vec<Vec<f32>>> {
        let cfg = &self.cfg;
        let layer = &self.w.layers[il];
        let slot = self.ssm_slot[il];
        let qkvz_t = layer.attn_qkv_gate.as_ref().unwrap();
        let ba_t = layer.ssm_beta_alpha.as_ref().unwrap();
        let qkvzs = qkvz_t.gemm_rows(0, qkvz_t.rows, &xs.iter().map(|x| x.as_slice()).collect::<Vec<_>>())?;
        let bas = ba_t.gemm_rows(0, ba_t.rows, &xs.iter().map(|x| x.as_slice()).collect::<Vec<_>>())?;
        let mut normeds: Vec<Vec<f32>> = Vec::with_capacity(xs.len());
        for (qkvz, ba) in qkvzs.iter().zip(&bas) {
            if self.dev_ssm.borrow().is_some() {
                let mut dev = self.dev_ssm.borrow_mut();
                normeds.push(dev.as_mut().unwrap().step(slot, qkvz, ba)?);
            } else {
                normeds.push(self.ssm_step_host(il, slot, qkvz, ba, state, dump)?);
            }
        }
        let out_t = layer.ssm_out.as_ref().unwrap();
        out_t.gemm_rows(0, out_t.rows, &normeds.iter().map(|x| x.as_slice()).collect::<Vec<_>>())
    }

    /// One host SSM step (conv + gated-delta recurrence + gated norm) for
    /// precomputed `qkvz`/`ba` projections; returns the normed output.
    /// Mirrors the host branch of [`Self::ssm_layer`] exactly.
    fn ssm_step_host(&self, il: usize, slot: usize, qkvz: &[f32], ba: &[f32], state: &mut Qwen4State, _dump: &mut DumpSink) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let layer = &self.w.layers[il];
        let d_state = cfg.ssm_state;
        let n_k_heads = cfg.ssm_groups;
        let n_v_heads = cfg.ssm_dt_rank;
        let d_inner = n_v_heads * d_state;
        let conv_channels = d_state * n_k_heads * 2 + d_inner;
        let qkv_mixed = &qkvz[..conv_channels];
        let z = &qkvz[conv_channels..];
        let mut beta = vec![0.0f32; n_v_heads];
        let mut gate = vec![0.0f32; n_v_heads];
        for j in 0..n_v_heads {
            beta[j] = sigmoid(ba[j]);
            let alpha_biased = ba[n_v_heads + j] + layer.ssm_dt_bias.as_ref().unwrap()[j];
            gate[j] = softplus(alpha_biased) * layer.ssm_a.as_ref().unwrap()[j];
        }
        let k = cfg.ssm_conv_kernel;
        let conv_w = layer.ssm_conv1d.as_ref().unwrap();
        let conv_state = &mut state.conv_state[slot];
        let mut conv_out = vec![0.0f32; conv_channels];
        for ch in 0..conv_channels {
            let mut sum = 0.0f32;
            for i0 in 0..k {
                let xv = if i0 < k - 1 {
                    conv_state[i0 * conv_channels + ch]
                } else {
                    qkv_mixed[ch]
                };
                sum += xv * conv_w[ch * k + i0];
            }
            conv_out[ch] = silu(sum);
        }
        for i in 0..k - 2 {
            conv_state.copy_within((i + 1) * conv_channels..(i + 2) * conv_channels, i * conv_channels);
        }
        for ch in 0..conv_channels {
            conv_state[(k - 2) * conv_channels + ch] = qkv_mixed[ch];
        }
        let q_len = d_state * n_k_heads;
        let mut q = vec![0.0f32; q_len];
        let mut kk = vec![0.0f32; q_len];
        let mut v = vec![0.0f32; d_inner];
        q.copy_from_slice(&conv_out[..q_len]);
        kk.copy_from_slice(&conv_out[q_len..2 * q_len]);
        v.copy_from_slice(&conv_out[2 * q_len..]);
        let ssm_state_slot: &mut [f32] = &mut state.ssm_state[slot];
        let scale = 1.0 / (d_state as f32).sqrt();
        let mut gdn_out = vec![0.0f32; d_inner];
        let mut normed = vec![0.0f32; d_inner];
        let ssm_norm = layer.ssm_norm.as_ref().unwrap();
        assert!(d_state <= 256, "ssm d_state {d_state} exceeds stack delta capacity");
        let job = SsmParJob {
            q: q.as_mut_ptr(),
            k: kk.as_mut_ptr(),
            v: &v,
            z,
            ssm_norm: &ssm_norm[..],
            gate: &gate,
            beta: &beta,
            state: ssm_state_slot.as_mut_ptr(),
            out: gdn_out.as_mut_ptr(),
            normed: normed.as_mut_ptr(),
            d_state,
            n_k_heads,
            n_v_heads,
            rms_eps: cfg.rms_eps,
            scale,
            bar_l2: std::sync::atomic::AtomicUsize::new(0),
        };
        self.pool.run(|w, n| job.run(w, n));
        Ok(normed)
    }

    // --- full-attention layer ------------------------------------------------

    /// One full-attention block (GQA + causal + RoPE + per-head sigmoid gate).
    pub fn attn_layer(&self, il: usize, x: &[f32], state: &mut Qwen4State, pos: usize, dump: &mut DumpSink) -> Result<Vec<f32>> {
        let slot = self.kv_slot[il];
        self.attn_layer_cache(il, &self.w.layers[il], x, &mut state.k_cache[slot], &mut state.v_cache[slot], pos, dump)
    }

    /// Attention for one layer over explicit K/V cache buffers (the trunk
    /// passes its per-layer slot; the MTP draft passes its own cache).
    pub fn attn_layer_cache(
        &self,
        il: usize,
        layer: &Q4Layer,
        x: &[f32],
        k_cache: &mut Vec<f32>,
        v_cache: &mut Vec<f32>,
        pos: usize,
        dump: &mut DumpSink,
    ) -> Result<Vec<f32>> {
        // q (gated: 2*head_dim per head), k, v all share the input x → one
        // batched launch (all Q8_0).
        let q_t = layer.attn_q.as_ref().unwrap();
        let k_t = layer.attn_k.as_ref().unwrap();
        let v_t = layer.attn_v.as_ref().unwrap();
        let qkv = self
            .w
            .gemv_batch(&[GemvReq::full(q_t), GemvReq::full(k_t), GemvReq::full(v_t)], &[x, x, x])?;
        let q_full = &qkv[0]; // [n_head * 2 * head_dim]
        let k_cur = &qkv[1]; // [kv_dim]
        let v_cur = &qkv[2]; // [kv_dim]

        let attn_out =
            self.attn_core(il, layer, q_full, k_cur, v_cur, k_cache, v_cache, pos, dump);
        let wo = layer.attn_output.as_ref().unwrap().gemv(&attn_out);
        dump.dump(&format!("{il}.wo_out"), &wo);
        Ok(wo)
    }

    /// Host-side attention math shared by [`Self::attn_layer_cache`] and the
    /// T-032 device path: per-head q/k norms, RoPE, KV-cache write, parallel
    /// causal attention and the sigmoid gate. Takes the projected q/k/v
    /// (host slices) and returns the gated attention output
    /// `[n_head * head_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn attn_core(
        &self,
        il: usize,
        layer: &Q4Layer,
        q_full: &[f32],
        k_cur: &[f32],
        v_cur: &[f32],
        k_cache: &mut Vec<f32>,
        v_cache: &mut Vec<f32>,
        pos: usize,
        dump: &mut DumpSink,
    ) -> Vec<f32> {
        let cfg = &self.cfg;
        let n_head = cfg.n_head; // 16
        let n_head_kv = cfg.n_head_kv; // 2
        let head_dim = cfg.head_dim; // 256
        let kv_dim = n_head_kv * head_dim;

        // per-head q norm (rms over head_dim) on the query half; gate is the
        // second half. The norm weight is shared across heads ([head_dim]).
        let q_norm_w = layer.attn_q_norm.as_ref();
        let mut q = vec![0.0f32; n_head * head_dim];
        let mut gate = vec![0.0f32; n_head * head_dim];
        for h in 0..n_head {
            let mut q_h = rms_norm(&q_full[h * 2 * head_dim..h * 2 * head_dim + head_dim], cfg.rms_eps);
            if let Some(w) = q_norm_w {
                for d in 0..head_dim {
                    q_h[d] *= w[d];
                }
            }
            q[h * head_dim..(h + 1) * head_dim].copy_from_slice(&q_h);
            gate[h * head_dim..(h + 1) * head_dim]
                .copy_from_slice(&q_full[h * 2 * head_dim + head_dim..h * 2 * head_dim + 2 * head_dim]);
        }
        // per-kv-head k norm (+ shared norm weight)
        let k_norm_w = layer.attn_k_norm.as_ref();
        let mut k_normed = vec![0.0f32; kv_dim];
        for hk in 0..n_head_kv {
            let mut k_h = rms_norm(&k_cur[hk * head_dim..(hk + 1) * head_dim], cfg.rms_eps);
            if let Some(w) = k_norm_w {
                for d in 0..head_dim {
                    k_h[d] *= w[d];
                }
            }
            k_normed[hk * head_dim..(hk + 1) * head_dim].copy_from_slice(&k_h);
        }

        dump.dump(&format!("{il}.q_normed"), &q);
        dump.dump(&format!("{il}.k_normed"), &k_normed);

        // RoPE on q and k (first rope_dim dims, NEOX-style)
        for h in 0..n_head {
            self.rope(&mut q[h * head_dim..(h + 1) * head_dim], pos);
        }
        for hk in 0..n_head_kv {
            self.rope(&mut k_normed[hk * head_dim..(hk + 1) * head_dim], pos);
        }

        dump.dump(&format!("{il}.q_rope"), &q);
        dump.dump(&format!("{il}.k_rope"), &k_normed);
        dump.dump(&format!("{il}.v"), &v_cur);

        // store k/v in the cache
        k_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k_normed);
        v_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v_cur);

        // Causal GQA attention: q head h uses kv head h / (n_head / n_head_kv).
        // Heads are independent (each writes only its own attn_out row, with
        // the same per-d accumulation order as the serial loop), so they run
        // across the worker pool — bit-identical to serial.
        let group = n_head / n_head_kv;
        let kq_scale = 1.0 / (head_dim as f32).sqrt();
        let mut attn_out = vec![0.0f32; n_head * head_dim];
        {
            // Job struct (like SsmParJob): each worker touches only its own
            // heads' rows, so sharing the raw pointers is safe.
            let job = AttnJob {
                q: q.as_ptr(),
                k: k_cache.as_ptr(),
                v: v_cache.as_ptr(),
                out: attn_out.as_mut_ptr(),
                n_head,
                head_dim,
                kv_dim,
                group,
                pos,
                kq_scale,
            };
            self.pool.run(|w, total| job.run(w, total));
        }

        // per-head sigmoid gate, then wo projection
        dump.dump(&format!("{il}.attn_pregate"), &attn_out);
        for i in 0..attn_out.len() {
            attn_out[i] *= sigmoid(gate[i]);
        }
        dump.dump(&format!("{il}.attn_gated"), &attn_out);
        attn_out
    }

    /// Batched full-attention block: q/k/v projections via GEMM, then
    /// per-position norm/RoPE/KV-write/attention in position order (so
    /// each position attends over the earlier positions of the batch),
    /// then the output GEMM batched.
    fn attn_batch(&self, il: usize, xs: &[Vec<f32>], state: &mut Qwen4State, base_pos: usize, dump: &mut DumpSink) -> Result<Vec<Vec<f32>>> {
        let cfg = &self.cfg;
        let layer = &self.w.layers[il];
        let slot = self.kv_slot[il];
        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let head_dim = cfg.head_dim;
        let kv_dim = n_head_kv * head_dim;
        let q_t = layer.attn_q.as_ref().unwrap();
        let k_t = layer.attn_k.as_ref().unwrap();
        let v_t = layer.attn_v.as_ref().unwrap();
        let qs = q_t.gemm_rows(0, q_t.rows, &xs.iter().map(|x| x.as_slice()).collect::<Vec<_>>())?;
        let ks = k_t.gemm_rows(0, k_t.rows, &xs.iter().map(|x| x.as_slice()).collect::<Vec<_>>())?;
        let vs = v_t.gemm_rows(0, v_t.rows, &xs.iter().map(|x| x.as_slice()).collect::<Vec<_>>())?;
        let q_norm_w = layer.attn_q_norm.as_ref();
        let k_norm_w = layer.attn_k_norm.as_ref();
        let group = n_head / n_head_kv;
        let kq_scale = 1.0 / (head_dim as f32).sqrt();
        let mut gateds: Vec<Vec<f32>> = Vec::with_capacity(xs.len());
        for (qi, ((q_full, k_cur), v_cur)) in qs.iter().zip(&ks).zip(&vs).enumerate() {
            let pos = base_pos + qi;
            let mut q = vec![0.0f32; n_head * head_dim];
            let mut gate = vec![0.0f32; n_head * head_dim];
            for h in 0..n_head {
                let mut q_h = rms_norm(&q_full[h * 2 * head_dim..h * 2 * head_dim + head_dim], cfg.rms_eps);
                if let Some(w) = q_norm_w {
                    for d in 0..head_dim {
                        q_h[d] *= w[d];
                    }
                }
                q[h * head_dim..(h + 1) * head_dim].copy_from_slice(&q_h);
                gate[h * head_dim..(h + 1) * head_dim]
                    .copy_from_slice(&q_full[h * 2 * head_dim + head_dim..h * 2 * head_dim + 2 * head_dim]);
            }
            let mut k_normed = vec![0.0f32; kv_dim];
            for hk in 0..n_head_kv {
                let mut k_h = rms_norm(&k_cur[hk * head_dim..(hk + 1) * head_dim], cfg.rms_eps);
                if let Some(w) = k_norm_w {
                    for d in 0..head_dim {
                        k_h[d] *= w[d];
                    }
                }
                k_normed[hk * head_dim..(hk + 1) * head_dim].copy_from_slice(&k_h);
            }
            for h in 0..n_head {
                self.rope(&mut q[h * head_dim..(h + 1) * head_dim], pos);
            }
            for hk in 0..n_head_kv {
                self.rope(&mut k_normed[hk * head_dim..(hk + 1) * head_dim], pos);
            }
            state.k_cache[slot][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k_normed);
            state.v_cache[slot][pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(v_cur);
            let mut attn_out = vec![0.0f32; n_head * head_dim];
            {
                let job = AttnJob {
                    q: q.as_ptr(),
                    k: state.k_cache[slot].as_ptr(),
                    v: state.v_cache[slot].as_ptr(),
                    out: attn_out.as_mut_ptr(),
                    n_head,
                    head_dim,
                    kv_dim,
                    group,
                    pos,
                    kq_scale,
                };
                self.pool.run(|w, total| job.run(w, total));
            }
            for i in 0..attn_out.len() {
                attn_out[i] *= sigmoid(gate[i]);
            }
            gateds.push(attn_out);
            let _ = qi;
            let _ = dump;
        }
        let wo = layer.attn_output.as_ref().unwrap();
        wo.gemm_rows(0, wo.rows, &gateds.iter().map(|x| x.as_slice()).collect::<Vec<_>>())
    }

    // --- MoE FFN -------------------------------------------------------------

    /// The MoE + shared-expert FFN for one token. `x` is the mixed [n_embd].
    pub fn moe_ffn(&self, il: usize, x: &[f32], dump: &mut DumpSink) -> Result<Vec<f32>> {
        self.moe_ffn_layer(il, &self.w.layers[il], x, dump)
    }

    /// [`Self::moe_ffn`] over an explicit layer (the MTP draft block).
    pub fn moe_ffn_layer(&self, il: usize, layer: &Q4Layer, x: &[f32], dump: &mut DumpSink) -> Result<Vec<f32>> {
        let cfg = &self.cfg;
        let n_expert = cfg.expert_count; // 256
        let n_used = cfg.expert_used; // 8
        let e = cfg.n_embd;

        // router logits = ffn_gate_inp @ x, softmax, top-8
        let logits = layer.ffn_gate_inp.gemv(x); // [256]
        let probs = softmax(&logits);
        dump.dump(&format!("{il}.moe_probs"), &probs);
        // top-8 indices (descending prob, ties by lower index)
        let mut order: Vec<usize> = (0..n_expert).collect();
        order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal));
        let top: Vec<usize> = order[..n_used].to_vec();
        let mut weights: Vec<f32> = top.iter().map(|&e_id| probs[e_id]).collect();
        // norm_w: divide by the clamped sum
        let wsum: f32 = weights.iter().sum();
        let wsum_clamped = wsum.max(6.103515625e-5);
        for wgt in weights.iter_mut() {
            *wgt /= wsum_clamped;
        }
        dump.dump(&format!("{il}.moe_topk"), &top.iter().map(|&x| x as f32).collect::<Vec<f32>>());
        dump.dump(&format!("{il}.moe_weights"), &weights);

        // Batch every expert gate/up GEMV: 8 experts × (gate, up) + shared
        // (gate, up) = 18 groups, all consuming the same input x → one launch.
        let gate_experts = &layer.ffn_gate_exps;
        let up_experts = &layer.ffn_up_exps;
        let down_experts = &layer.ffn_down_exps;
        let ff = cfg.expert_ffn; // 512
        let mut gu_reqs: Vec<GemvReq> = Vec::with_capacity(2 * n_used + 2);
        for &e_id in top.iter() {
            gu_reqs.push(GemvReq { t: gate_experts, r0: e_id * ff, r1: (e_id + 1) * ff });
            gu_reqs.push(GemvReq { t: up_experts, r0: e_id * ff, r1: (e_id + 1) * ff });
        }
        gu_reqs.push(GemvReq::full(&layer.ffn_gate_shexp));
        gu_reqs.push(GemvReq::full(&layer.ffn_up_shexp));
        let gu_xs: Vec<&[f32]> = std::iter::repeat(x).take(gu_reqs.len()).collect();
        // GPU path: gate/up outputs stay on device, SwiGLU runs on device,
        // and the down batch reads the activations directly.
        if self.dev_moe.borrow().is_some() {
            let (gu_ptr, act_ptr, dn_ptr, out_ptr) = {
                let dm = self.dev_moe.borrow();
                let dm = dm.as_ref().unwrap();
                (
                    dm.gu.ptr().cast::<f32>(),
                    dm.act.ptr().cast::<f32>(),
                    dm.dn.ptr().cast::<f32>(),
                    dm.out.ptr().cast::<f32>(),
                )
            };
            self.w.gemv_batch_to_device(&gu_reqs, &gu_xs, gu_ptr)?;
            unsafe { tezllm_hip::swiglu_multi(gu_ptr, act_ptr, n_used + 1, ff)?; }
            let mut dn_reqs: Vec<GemvReq> = Vec::with_capacity(n_used + 1);
            for &e_id in top.iter() {
                dn_reqs.push(GemvReq { t: down_experts, r0: e_id * e, r1: (e_id + 1) * e });
            }
            dn_reqs.push(GemvReq::full(&layer.ffn_down_shexp));
            let x_dev: Vec<*const f32> = (0..n_used + 1)
                .map(|slot| unsafe { act_ptr.add(slot * ff) } as *const f32)
                .collect();
            self.w.gemv_batch_to_device_from_device(&dn_reqs, &x_dev, dn_ptr)?;
            // Weighted sum (experts + shared gate) on device; one D2H of [e].
            let shared_gate = sigmoid(dot(&layer.ffn_gate_inp_shexp, x));
            dump.dump(&format!("{il}.shared_gate"), &[shared_gate]);
            let mut w_arr: Vec<f32> = weights.clone();
            w_arr.push(shared_gate);
            {
                let mut dm = self.dev_moe.borrow_mut();
                let dm = dm.as_mut().unwrap();
                dm.wgt_pin.store(&f32_slice_to_bytes(&w_arr))?;
                dm.wgt.copy_from_pinned(&dm.wgt_pin, w_arr.len() * 4)?;
                unsafe {
                    tezllm_hip::moe_reduce(
                        dn_ptr,
                        dm.wgt.ptr().cast::<f32>(),
                        out_ptr,
                        n_used + 1,
                        e,
                    )?;
                }
                dm.out.download_to_pinned(&mut dm.out_pin, e * 4)?;
                return Ok(bytes_to_f32_slice(&dm.out_pin.take(e * 4)));
            }
        }
        let gu = self.w.gemv_batch(&gu_reqs, &gu_xs)?;

        // per-expert activation: silu(gate) * up (8 experts, then shared last).
        let mut acts: Vec<Vec<f32>> = Vec::with_capacity(n_used + 1);
        for slot in 0..n_used {
            let g = &gu[2 * slot];
            let u = &gu[2 * slot + 1];
            acts.push(g.iter().zip(u.iter()).map(|(&gi, &ui)| silu(gi) * ui).collect());
        }
        acts.push(
            gu[2 * n_used]
                .iter()
                .zip(gu[2 * n_used + 1].iter())
                .map(|(&gi, &ui)| silu(gi) * ui)
                .collect(),
        );

        // Batch every down GEMV: 8 experts × down + shared down = 9 groups,
        // each consuming its own activation → one launch (per-group inputs).
        let mut dn_reqs: Vec<GemvReq> = Vec::with_capacity(n_used + 1);
        for slot in 0..n_used {
            let e_id = top[slot];
            dn_reqs.push(GemvReq { t: down_experts, r0: e_id * e, r1: (e_id + 1) * e });
        }
        dn_reqs.push(GemvReq::full(&layer.ffn_down_shexp));
        let dn_xs: Vec<&[f32]> = acts.iter().map(|a| a.as_slice()).collect();
        let downs = self.w.gemv_batch(&dn_reqs, &dn_xs)?;

        // weighted accumulate over the selected experts.
        let mut moe_out = vec![0.0f32; e];
        for slot in 0..n_used {
            let wgt = weights[slot];
            let down = &downs[slot];
            for i in 0..e {
                moe_out[i] += wgt * down[i];
            }
        }

        // shared expert: down_shexp @ sact, gated by sigmoid(ffn_gate_inp_shexp @ x)
        let shared_gate = sigmoid(dot(&layer.ffn_gate_inp_shexp, x));
        dump.dump(&format!("{il}.shared_gate"), &[shared_gate]);
        let shared = &downs[n_used];
        for i in 0..e {
            moe_out[i] += shared[i] * shared_gate;
        }
        Ok(moe_out)
    }

    /// Batched MoE FFN: router via GEMM, then every position's expert
    /// gate/up and down GEMVs in one `gemv_batch` launch each (all
    /// positions share the kernel; per-position weighted sums on host).
    fn moe_batch(&self, il: usize, xs: &[Vec<f32>], dump: &mut DumpSink) -> Result<Vec<Vec<f32>>> {
        let cfg = &self.cfg;
        let layer = &self.w.layers[il];
        let n_expert = cfg.expert_count;
        let n_used = cfg.expert_used;
        let e = cfg.n_embd;
        let ff = cfg.expert_ffn;
        let router = layer.ffn_gate_inp.gemm_rows(0, layer.ffn_gate_inp.rows, &xs.iter().map(|x| x.as_slice()).collect::<Vec<_>>())?;
        let mut tops: Vec<Vec<usize>> = Vec::with_capacity(xs.len());
        let mut weight_sets: Vec<Vec<f32>> = Vec::with_capacity(xs.len());
        for logits in &router {
            let probs = softmax(logits);
            let mut order: Vec<usize> = (0..n_expert).collect();
            order.sort_by(|&a, &b| probs[b].partial_cmp(&probs[a]).unwrap_or(std::cmp::Ordering::Equal));
            let top: Vec<usize> = order[..n_used].to_vec();
            let mut weights: Vec<f32> = top.iter().map(|&e_id| probs[e_id]).collect();
            let wsum: f32 = weights.iter().sum();
            let wsum_clamped = wsum.max(6.103515625e-5);
            for wgt in weights.iter_mut() {
                *wgt /= wsum_clamped;
            }
            tops.push(top);
            weight_sets.push(weights);
        }
        // gate/up for every position's experts + shared experts: one launch.
        let mut gu_reqs: Vec<GemvReq> = Vec::with_capacity(xs.len() * (2 * n_used + 2));
        let mut gu_xs: Vec<&[f32]> = Vec::with_capacity(gu_reqs.capacity());
        for (pi, top) in tops.iter().enumerate() {
            for &e_id in top {
                gu_reqs.push(GemvReq { t: &layer.ffn_gate_exps, r0: e_id * ff, r1: (e_id + 1) * ff });
                gu_reqs.push(GemvReq { t: &layer.ffn_up_exps, r0: e_id * ff, r1: (e_id + 1) * ff });
            }
            gu_reqs.push(GemvReq::full(&layer.ffn_gate_shexp));
            gu_reqs.push(GemvReq::full(&layer.ffn_up_shexp));
            for _ in 0..(2 * n_used + 2) {
                gu_xs.push(xs[pi].as_slice());
            }
        }
        let gu = self.w.gemv_batch(&gu_reqs, &gu_xs)?;
        let mut acts_per_pos: Vec<Vec<Vec<f32>>> = Vec::with_capacity(xs.len());
        for pi in 0..xs.len() {
            let base = pi * (2 * n_used + 2);
            let mut acts: Vec<Vec<f32>> = Vec::with_capacity(n_used + 1);
            for slot in 0..n_used {
                let g = &gu[base + 2 * slot];
                let u = &gu[base + 2 * slot + 1];
                acts.push(g.iter().zip(u.iter()).map(|(&gi, &ui)| silu(gi) * ui).collect());
            }
            acts.push(
                gu[base + 2 * n_used]
                    .iter()
                    .zip(gu[base + 2 * n_used + 1].iter())
                    .map(|(&gi, &ui)| silu(gi) * ui)
                    .collect(),
            );
            acts_per_pos.push(acts);
        }
        // down for every position's experts + shared: one launch.
        let mut dn_reqs: Vec<GemvReq> = Vec::with_capacity(xs.len() * (n_used + 1));
        let mut dn_xs: Vec<&[f32]> = Vec::with_capacity(dn_reqs.capacity());
        for (pi, top) in tops.iter().enumerate() {
            for &e_id in top {
                dn_reqs.push(GemvReq { t: &layer.ffn_down_exps, r0: e_id * e, r1: (e_id + 1) * e });
            }
            dn_reqs.push(GemvReq::full(&layer.ffn_down_shexp));
            for act in &acts_per_pos[pi] {
                dn_xs.push(act.as_slice());
            }
        }
        let downs = self.w.gemv_batch(&dn_reqs, &dn_xs)?;
        let mut outs: Vec<Vec<f32>> = Vec::with_capacity(xs.len());
        for (pi, x) in xs.iter().enumerate() {
            let base = pi * (n_used + 1);
            let mut moe_out = vec![0.0f32; e];
            for slot in 0..n_used {
                let wgt = weight_sets[pi][slot];
                let down = &downs[base + slot];
                for i in 0..e {
                    moe_out[i] += wgt * down[i];
                }
            }
            let shared_gate = sigmoid(dot(&layer.ffn_gate_inp_shexp, x));
            let shared = &downs[base + n_used];
            for i in 0..e {
                moe_out[i] += shared[i] * shared_gate;
            }
            outs.push(moe_out);
        }
        let _ = dump;
        Ok(outs)
    }

    // --- PLE (layer 1) -------------------------------------------------------

    /// The per-layer (PLE) embedding injection. Modifies `res_hc` in place and
    /// updates the PLE conv + token-window state.
    fn ple(&mut self, il: usize, res_hc: &mut [f32], token: usize, state: &mut Qwen4State, dump: &mut DumpSink) -> Result<()> {
        let cfg = &self.cfg;
        let layer = &self.w.layers[il];
        let e = cfg.n_embd; // 2048
        let hc = cfg.hc_count; // 4
        let hc_dim = e * hc; // 8192
        let n_heads = (cfg.ple_ngram - 1) * cfg.ple_heads_per_ngram; // 16
        let per_gram = cfg.ple_heads_per_ngram; // 8
        let n_gram = cfg.ple_ngram; // 3
        let ple_dim = cfg.embedding_len_per_layer_input; // 128

        // --- n-gram hash → gather rows ---
        // Full history: the reference's KV cells are committed by apply_ubatch
        // before set_input, so a token sees its predecessors within the batch
        // (and all earlier batches). The window is cut at EOS / missing tokens.
        let eos = cfg.ple_eos_token_id as i32;
        let null_tok: i32 = -1;
        let mut ctx = vec![eos; n_gram];
        ctx[0] = token as i32;
        let ci = state.ple_tokens.len() - 1;
        let mut cut = false;
        for s in 1..n_gram {
            let idx = ci as isize - s as isize;
            let t = if cut { null_tok } else { if idx >= 0 { state.ple_tokens[idx as usize] } else { null_tok } };
            cut = cut || t < 0 || t == eos;
            ctx[s] = if cut { eos } else { t };
        }
        let mut rows = vec![0i64; n_heads];
        for n in 2..=n_gram {
            let mut mixed = (ctx[0] as u64).wrapping_mul(cfg.ple_layer_multipliers[0]);
            for j in 1..n {
                mixed ^= (ctx[j] as u64).wrapping_mul(cfg.ple_layer_multipliers[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let h_i = base + g;
                let row = mixed % cfg.ple_head_vocab_sizes[h_i] + cfg.ple_head_offsets[h_i];
                rows[h_i] = row as i64;
            }
        }
        // gather emb [n_heads * ple_dim], head-major
        let mut emb = vec![0.0f32; n_heads * ple_dim];
        for (h, &row) in rows.iter().enumerate() {
            let r = self.w.per_layer_token_embd.row(row as usize)?;
            emb[h * ple_dim..(h + 1) * ple_dim].copy_from_slice(&r);
        }

        // --- key / value projections (share emb → one batched launch) ---
        let key_t = layer.ple_key.as_ref().unwrap();
        let value_t = layer.ple_value.as_ref().unwrap();
        let kv = self
            .w
            .gemv_batch(&[GemvReq::full(key_t), GemvReq::full(value_t)], &[&emb, &emb])?;
        let key = &kv[0]; // [hc_dim]
        let value = &kv[1]; // [e]
        dump.dump(&format!("{il}.ple_key_proj"), key);
        dump.dump(&format!("{il}.ple_value_proj"), value);

        // grouped norms (per stream, * norm weight)
        let grouped = |x: &[f32], w: &[f32]| -> Vec<f32> {
            let mut t = x.to_vec();
            rms_norm_blocks(&mut t, e, cfg.rms_eps);
            for i in 0..t.len() {
                t[i] *= w[i];
            }
            t
        };
        let key_n = grouped(key, layer.ple_norm_key.as_ref().unwrap());
        let query = grouped(res_hc, layer.ple_norm_query.as_ref().unwrap());
        dump.dump(&format!("{il}.ple_key_norm"), &key_n);
        dump.dump(&format!("{il}.ple_query_norm"), &query);

        // per-stream score, signed-sqrt gate
        let mut gate = vec![0.0f32; hc];
        for c in 0..hc {
            let mut s = 0.0f32;
            for d in 0..e {
                s += key_n[c * e + d] * query[c * e + d];
            }
            s /= (e as f32).sqrt();
            let mag = s.abs().max(1e-6).sqrt();
            let signed = if s > 0.0 { mag } else if s < 0.0 { -mag } else { 0.0 };
            gate[c] = sigmoid(signed);
        }

        // gated value broadcast across streams
        let mut gated = vec![0.0f32; hc_dim];
        for c in 0..hc {
            for d in 0..e {
                gated[c * e + d] = value[d] * gate[c];
            }
        }
        dump.dump(&format!("{il}.ple_gated_value"), &gated);

        // dilated depthwise causal conv over the normalized gated value
        let kern = cfg.ple_conv_kernel;
        let dil = cfg.ple_ngram; // dilation == n-gram size
        let hist = (kern - 1) * dil;
        let conv_w = layer.ple_conv1d.as_ref().unwrap(); // flat [hc_dim * kern], GGUF [ch*kern + kk]
        let ple_conv_state = &mut state.ple_conv_state;
        let mut conv_in = vec![0.0f32; hc_dim];
        // normalized = grouped_norm(gated, ple_norm_conv)
        {
            let mut t = gated.clone();
            rms_norm_blocks(&mut t, e, cfg.rms_eps);
            let w = layer.ple_norm_conv.as_ref().unwrap();
            for i in 0..t.len() {
                t[i] *= w[i];
            }
            conv_in = t;
        }
        let mut conv_out = vec![0.0f32; hc_dim];
        for c in 0..hc_dim {
            let mut sum = 0.0f32;
            for kk in 0..kern {
                // position: current (offset 0) then -dil, -2dil, ... within the state
                let back = (kern - 1 - kk) * dil; // how many positions back
                let xv = if back == 0 {
                    conv_in[c]
                } else {
                    // state holds `hist` positions, oldest-first; position (t-back)
                    // lives at index hist - back, always in range for back <= hist.
                    ple_conv_state[(hist - back) * hc_dim + c]
                };
                // w[kk, c] = conv_w[c * kern + kk]
                sum += xv * conv_w[c * kern + kk];
            }
            conv_out[c] = silu(sum);
        }
        dump.dump(&format!("{il}.ple_conv_out"), &conv_out);
        // shift the PLE conv state (drop oldest position, append conv_in)
        for p in 0..hist - 1 {
            ple_conv_state.copy_within((p + 1) * hc_dim..(p + 2) * hc_dim, p * hc_dim);
        }
        ple_conv_state[(hist - 1) * hc_dim..hist * hc_dim].copy_from_slice(&conv_in);

        // res_hc += gated + conv_out
        for i in 0..hc_dim {
            res_hc[i] += gated[i] + conv_out[i];
        }
        Ok(())
    }

    // --- orchestrator --------------------------------------------------------

    /// Snapshot the recurrent state (host + device SSM) for rollback.
    pub fn snapshot_recurrent(&self, state: &Qwen4State) -> Result<RecurrentSnapshot> {
        let dev_ssm = match self.dev_ssm.borrow().as_ref() {
            Some(d) => Some(d.snapshot()?),
            None => None,
        };
        Ok(RecurrentSnapshot {
            ssm_state: state.ssm_state.clone(),
            conv_state: state.conv_state.clone(),
            ple_conv_state: state.ple_conv_state.clone(),
            ple_tokens: state.ple_tokens.clone(),
            n_tok: state.n_tok,
            dev_ssm,
        })
    }

    /// Restore a [`Self::snapshot_recurrent`] snapshot. KV cache entries
    /// are position-indexed and need no restore (re-forward overwrites
    /// them); `n_tok` is restored so attention reads only committed
    /// positions.
    pub fn restore_recurrent(&self, state: &mut Qwen4State, snap: &RecurrentSnapshot) -> Result<()> {
        state.ssm_state = snap.ssm_state.clone();
        state.conv_state = snap.conv_state.clone();
        state.ple_conv_state = snap.ple_conv_state.clone();
        state.ple_tokens = snap.ple_tokens.clone();
        state.n_tok = snap.n_tok;
        if let Some(dev_snap) = &snap.dev_ssm {
            if let Some(d) = self.dev_ssm.borrow().as_ref() {
                d.restore(dev_snap)?;
            }
        }
        Ok(())
    }

    /// Run one token through the whole model. Returns the logits.
    pub fn forward_token(&mut self, token: usize, state: &mut Qwen4State, dump: &mut DumpSink) -> Result<Vec<f32>> {
        Ok(self.forward_token_h(token, state, dump)?.0)
    }

    /// Like [`Self::forward_token`], but also returns the trunk's hc
    /// residual state `res_hc` after the last trunk layer — the `h_nextn`
    /// input for the MTP draft block.
    pub fn forward_token_h(
        &mut self,
        token: usize,
        state: &mut Qwen4State,
        dump: &mut DumpSink,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        // T-032: fully device-resident decode when all device paths are live
        // (and not disabled with TEZLLM_DEV_RES=0).
        if self.dev_res.borrow().is_some() {
            return self.forward_token_dev_res(token, state, dump);
        }
        let e = self.cfg.n_embd;
        let hc = self.cfg.hc_count;

        // embedding → hc identical streams
        let emb = self.w.token_embd.row(token)?;
        let mut res_hc = vec![0.0f32; hc * e];
        for c in 0..hc {
            res_hc[c * e..(c + 1) * e].copy_from_slice(&emb);
        }
        // PLE token window: the current token lands at the last index
        state.ple_tokens.push(token as i32);

        dump.dump("tok_embd", &emb);
        dump.dump("hc_init", &res_hc);

        // Position within the sequence is constant across all layers of a token.
        let pos = state.n_tok;
        // A fresh sequence (pos 0) resets the device-resident SSM state;
        // the host state was reset alongside it by the caller.
        if pos == 0 {
            if let Some(d) = self.dev_ssm.borrow().as_ref() {
                d.reset()?;
            }
        }
        for il in 0..self.n_trunk {
            if self.is_ple[il] {
                {
                    let _t = PhaseTimer::start(weights::PROFILE_COMP_PLE);
                    self.ple(il, &mut res_hc, token, state, dump)?;
                }
                dump.dump(&format!("{il}.ple_out"), &res_hc);
            }
            // Scope each immutable borrow of the layer so it ends before the
            // mutable block call below.
            let (attn_in, inject_a) = {
                let _t = PhaseTimer::start(weights::PROFILE_COMP_HC);
                let layer = &self.w.layers[il];
                self.hc_mix(il, true, &res_hc, &layer.hc_attn_norm, &layer.hc_attn_up, &layer.hc_attn_down_inject)
            };
            dump.dump(&format!("{il}.attn_in"), &attn_in);

            let block_out = if self.cfg.is_full_attn(il) {
                let _t = PhaseTimer::start(weights::PROFILE_COMP_ATTN);
                self.attn_layer(il, &attn_in, state, pos, dump)?
            } else {
                let _t = PhaseTimer::start(weights::PROFILE_COMP_SSM);
                self.ssm_layer(il, &attn_in, state, dump)?
            };
            dump.dump(&format!("{il}.block_out"), &block_out);

            {
                let _t = PhaseTimer::start(weights::PROFILE_COMP_HC);
                self.hc_combine(&mut res_hc, &block_out, &inject_a);
            }
            dump.dump(&format!("{il}.hc_mid"), &res_hc);

            let (ffn_in, inject_f) = {
                let _t = PhaseTimer::start(weights::PROFILE_COMP_HC);
                let layer = &self.w.layers[il];
                self.hc_mix(il, false, &res_hc, &layer.hc_ffn_norm, &layer.hc_ffn_up, &layer.hc_ffn_down_inject)
            };
            dump.dump(&format!("{il}.ffn_in"), &ffn_in);

            let ffn_out = {
                let _t = PhaseTimer::start(weights::PROFILE_COMP_MOE);
                self.moe_ffn(il, &ffn_in, dump)?
            };
            dump.dump(&format!("{il}.ffn_out"), &ffn_out);

            {
                let _t = PhaseTimer::start(weights::PROFILE_COMP_HC);
                self.hc_combine(&mut res_hc, &ffn_out, &inject_f);
            }
            dump.dump(&format!("{il}.l_last"), &res_hc);
        }
        state.n_tok += 1;

        // head mixer + output projection
        let head_out = {
            let _t = PhaseTimer::start(weights::PROFILE_COMP_HEAD);
            let head = &self.w.head;
            self.hc_mix_head(&res_hc, &head.hc_norm, &head.hc_down, &head.hc_up)
        };
        dump.dump("head_mix_out", &head_out);
        let logits = {
            let _t = PhaseTimer::start(weights::PROFILE_COMP_HEAD);
            self.w.head.output.gemv(&head_out)
        };
        dump.dump("logits", &logits);
        Ok((logits, res_hc))
    }

    /// T-032: fully device-resident decode step. Same math as
    /// [`Self::forward_token_h`] — identical kernels in identical order, so
    /// greedy output is bit-identical — but `res_hc` never leaves the device
    /// between mixers. Per-token host↔device traffic: one residual upload,
    /// the PLE round trip, one qkv download + one attn_out upload per
    /// full-attention layer, and the final logits + residual downloads
    /// (~27 syncs/token vs ~160 on the round-trip path). Per-layer dumps are
    /// dropped on this path (they would each cost a download); use
    /// `TEZLLM_DEV_RES=0` for the dump-complete round-trip path.
    fn forward_token_dev_res(
        &mut self,
        token: usize,
        state: &mut Qwen4State,
        dump: &mut DumpSink,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        match self.forward_dev_res(token, state, dump, HeadMode::Full)? {
            HeadOutcome::Full { logits, res } => Ok((logits, res)),
            HeadOutcome::Token(_) => unreachable!("full head mode returns logits"),
        }
    }

    /// T-034: one device-resident decode step whose head is the screened
    /// greedy argmax: the head-mixer output is quantized on the device,
    /// every lm_head row is bounded from the 2-bit sketch and only possible
    /// winners get an exact logit — no full-vocab GEMV, no ~1 MB logits
    /// download. Returns the next token directly. Greedy-only; the engine's
    /// gate decides when to call this. Without a sketch (flag off) or off
    /// the device path, falls back to the full head + host argmax, so the
    /// token is exact either way.
    pub fn forward_token_screened(
        &mut self,
        token: usize,
        state: &mut Qwen4State,
    ) -> Result<i32> {
        if self.dev_res.borrow().is_none() || self.head_screen.is_none() {
            let mut dump = DumpSink::new();
            let (logits, _) = self.forward_token_h(token, state, &mut dump)?;
            let mut best = 0usize;
            let mut bestv = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > bestv {
                    bestv = v;
                    best = i;
                }
            }
            return Ok(best as i32);
        }
        let mut dump = DumpSink::new();
        match self.forward_dev_res(token, state, &mut dump, HeadMode::Screened)? {
            HeadOutcome::Token(t) => Ok(t),
            HeadOutcome::Full { .. } => unreachable!("screened head mode returns a token"),
        }
    }

    /// T-034: regenerate the full-head logits of the most recent forward
    /// from its resident head-mixer output ([`DevHc::mixed`], written by the
    /// head mixer — the last device op of a forward — and untouched until
    /// the next forward). Runs the same warp-kernel GEMV the full-head path
    /// uses, so the result is bit-identical to that path's logits for the
    /// same token. The chat path's `decode_until_stop` calls this at the end
    /// of a screened turn: it forwards every accepted token (so the
    /// recurrent state matches `fed`) but must still return the last
    /// token's raw logits to seed the next turn, which a screened forward
    /// does not produce. Costs one full-head GEMV per turn.
    pub fn regenerate_head_logits(&mut self) -> Result<Vec<f32>> {
        let head_out_dev = {
            let dh = self.dev_hc.borrow();
            dh.as_ref().unwrap().mixed.ptr().cast::<f32>()
        };
        let logits_dev = {
            let dr = self.dev_res.borrow();
            dr.as_ref().unwrap().logits.ptr().cast::<f32>()
        };
        self.w.head.output.gemv_dev_to_dev(head_out_dev, logits_dev)?;
        let mut dr = self.dev_res.borrow_mut();
        let dr = dr.as_mut().unwrap();
        let head = &self.w.head.output;
        dr.logits
            .download_to_pinned(&mut dr.logits_pin, head.rows * 4)?;
        Ok(bytes_to_f32_slice(&dr.logits_pin.take(head.rows * 4)))
    }

    /// The device-resident decode step, parameterized by head selection
    /// ([`HeadMode`]). Everything up to and including the head mixer is
    /// identical between modes; only the output projection differs (full
    /// GEMV + downloads vs the T-034 screened argmax).
    fn forward_dev_res(
        &mut self,
        token: usize,
        state: &mut Qwen4State,
        dump: &mut DumpSink,
        head_mode: HeadMode,
    ) -> Result<HeadOutcome> {
        let e = self.cfg.n_embd;
        let hc = self.cfg.hc_count;
        stats::new_token();
        stats::begin(stats::S_TOKEN);

        // embedding → hc identical streams (host; uploaded once below)
        let emb = self.w.token_embd.row(token)?;
        let mut res_hc = vec![0.0f32; hc * e];
        for c in 0..hc {
            res_hc[c * e..(c + 1) * e].copy_from_slice(&emb);
        }
        // PLE token window: the current token lands at the last index
        state.ple_tokens.push(token as i32);

        dump.dump("tok_embd", &emb);
        dump.dump("hc_init", &res_hc);

        let pos = state.n_tok;
        // A fresh sequence (pos 0) resets the device-resident SSM state.
        if pos == 0 {
            if let Some(d) = self.dev_ssm.borrow().as_ref() {
                d.reset()?;
            }
        }

        // Upload the initial residual; `res` is the source of truth from here.
        {
            let mut dr = self.dev_res.borrow_mut();
            let dr = dr.as_mut().unwrap();
            dr.res_pin.store(&f32_slice_to_bytes(&res_hc))?;
            dr.res.copy_from_pinned(&dr.res_pin, hc * e * 4)?;
        }
        let res_dev = {
            let dr = self.dev_res.borrow();
            dr.as_ref().unwrap().res.ptr().cast::<f32>()
        };

        for il in 0..self.n_trunk {
            // PLE runs on host over the residual: one round trip around it.
            if self.is_ple[il] {
                let _t = PhaseTimer::start(weights::PROFILE_COMP_PLE);
                stats::begin(stats::S_PLE);
                {
                    let mut dr = self.dev_res.borrow_mut();
                    let dr = dr.as_mut().unwrap();
                    dr.res.download_to_pinned(&mut dr.res_pin, hc * e * 4)?;
                }
                let mut res_host = {
                    let dr = self.dev_res.borrow();
                    bytes_to_f32_slice(&dr.as_ref().unwrap().res_pin.take(hc * e * 4))
                };
                self.ple(il, &mut res_host, token, state, dump)?;
                dump.dump(&format!("{il}.ple_out"), &res_host);
                {
                    let mut dr = self.dev_res.borrow_mut();
                    let dr = dr.as_mut().unwrap();
                    dr.res_pin.store(&f32_slice_to_bytes(&res_host))?;
                    dr.res.copy_from_pinned(&dr.res_pin, hc * e * 4)?;
                }
                stats::end(stats::S_PLE);
            }

            // --- attn mixer on device: rmsnorm → down → lo → up → gated mean
            let (mixed_dev, inject_a_dev) = {
                let _t = PhaseTimer::start(weights::PROFILE_COMP_HC);
                let layer = &self.w.layers[il];
                let norm_ptr = {
                    let dh = self.dev_hc.borrow();
                    dh.as_ref().unwrap().norms[il].0.ptr().cast::<f32>()
                };
                let mut dh = self.dev_hc.borrow_mut();
                let r = dh.as_mut()
                    .unwrap()
                    .run_from_device(
                        res_dev,
                        norm_ptr,
                        &layer.hc_attn_down_inject,
                        &layer.hc_attn_up,
                        true,
                    )?;
                r
            };

            // --- block: SSM recurrence or attention, device-in/device-out
            let blk_out_dev = if self.cfg.is_full_attn(il) {
                let _t = PhaseTimer::start(weights::PROFILE_COMP_ATTN);
                let r = self.attn_block_dev(il, mixed_dev, state, pos, dump)?;
                r
            } else {
                let _t = PhaseTimer::start(weights::PROFILE_COMP_SSM);
                let r = self.ssm_block_dev(il, mixed_dev)?;
                r
            };

            // --- hc_combine: res += block_out * 2*sigmoid(inject), on device
            {
                let _t = PhaseTimer::start(weights::PROFILE_COMP_HC);
                stats::begin(stats::S_HC_COMBINE);
                unsafe {
                    tezllm_hip::hc_combine(res_dev as *mut f32, blk_out_dev, inject_a_dev, e, hc)?;
                }
                stats::end(stats::S_HC_COMBINE);
            }

            // --- ffn mixer on device
            let (ffn_in_dev, inject_f_dev) = {
                let _t = PhaseTimer::start(weights::PROFILE_COMP_HC);
                let layer = &self.w.layers[il];
                let norm_ptr = {
                    let dh = self.dev_hc.borrow();
                    dh.as_ref().unwrap().norms[il].1.ptr().cast::<f32>()
                };
                let mut dh = self.dev_hc.borrow_mut();
                let r = dh.as_mut()
                    .unwrap()
                    .run_from_device(
                        res_dev,
                        norm_ptr,
                        &layer.hc_ffn_down_inject,
                        &layer.hc_ffn_up,
                        true,
                    )?;
                r
            };

            // --- MoE on device: router gemv → router kernel → gu/dn batches
            {
                let _t = PhaseTimer::start(weights::PROFILE_COMP_MOE);
                self.moe_block_dev(il, ffn_in_dev)?;
            }

            // --- hc_combine for the FFN branch (MoE output is DevMoe.out)
            {
                let _t = PhaseTimer::start(weights::PROFILE_COMP_HC);
                let moe_out_dev = {
                    let dm = self.dev_moe.borrow();
                    dm.as_ref().unwrap().out.ptr().cast::<f32>()
                };
                stats::begin(stats::S_HC_COMBINE);
                unsafe {
                    tezllm_hip::hc_combine(res_dev as *mut f32, moe_out_dev, inject_f_dev, e, hc)?;
                }
                stats::end(stats::S_HC_COMBINE);
            }
        }
        state.n_tok += 1;

        // --- head: mixer + output projection, on device
        let head_out_dev = {
            let _t = PhaseTimer::start(weights::PROFILE_COMP_HEAD);
            let head = &self.w.head;
            let norm_ptr = {
                let dh = self.dev_hc.borrow();
                dh.as_ref().unwrap().head_norm.ptr().cast::<f32>()
            };
            let mut dh = self.dev_hc.borrow_mut();
            dh.as_mut()
                .unwrap()
                .run_from_device(res_dev, norm_ptr, &head.hc_down, &head.hc_up, false)?
                .0
        };
        match head_mode {
            HeadMode::Full => {
                {
                    let _t = PhaseTimer::start(weights::PROFILE_COMP_HEAD);
                    let logits_dev = {
                        let dr = self.dev_res.borrow();
                        dr.as_ref().unwrap().logits.ptr().cast::<f32>()
                    };
                    stats::begin(stats::S_HEAD);
                    self.w.head.output.gemv_dev_to_dev(head_out_dev, logits_dev)?;
                    stats::end(stats::S_HEAD);
                }

                // Final downloads: logits (sampler) + residual (MTP draft handoff).
                let (logits, res_out) = {
                    let mut dr = self.dev_res.borrow_mut();
                    let dr = dr.as_mut().unwrap();
                    dr.logits.download_to_pinned(&mut dr.logits_pin, self.cfg.vocab_size * 4)?;
                    let logits = bytes_to_f32_slice(&dr.logits_pin.take(self.cfg.vocab_size * 4));
                    dr.res.download_to_pinned(&mut dr.res_pin, hc * e * 4)?;
                    let res_out = bytes_to_f32_slice(&dr.res_pin.take(hc * e * 4));
                    (logits, res_out)
                };
                stats::end(stats::S_TOKEN);
                Ok(HeadOutcome::Full {
                    logits,
                    res: res_out,
                })
            }
            HeadMode::Screened => {
                // T-034: screened greedy head. Quantize the mixer output on
                // the device, bound every row from the sketch, exact logits
                // only for possible winners — one small round trip instead of
                // the full-vocab GEMV + ~1 MB logits download. The S_HEAD
                // event pair brackets the whole step (scan + sync + host
                // argmax), so T-033 stats report its wall cost.
                let _t = PhaseTimer::start(weights::PROFILE_COMP_HEAD);
                let hs = self
                    .head_screen
                    .as_ref()
                    .expect("screened head without sketch");
                let head = &self.w.head.output;
                let w_ptr = head.gpu.as_ref().unwrap().w.ptr();
                let logits_dev = {
                    let dr = self.dev_res.borrow();
                    dr.as_ref().unwrap().logits.ptr().cast::<f32>()
                };
                stats::begin(stats::S_HEAD);
                let tok = match hs.run(w_ptr, head_out_dev)? {
                    ScreenResult::Winner(t) => t,
                    ScreenResult::Fallback => {
                        // Candidate overflow (rare): the full MMVQ head over
                        // the same quantized x — the same row function the
                        // exact pass uses, so the token stays exact and the
                        // whole step keeps MMVQ head semantics.
                        unsafe {
                            tezllm_hip::gemv_mmvq_preq(
                                w_ptr,
                                head.dtype,
                                head.rows,
                                head.cols,
                                hs.qx_ptr(),
                                hs.xs_ptr(),
                                logits_dev,
                            )?;
                        }
                        let mut dr = self.dev_res.borrow_mut();
                        let dr = dr.as_mut().unwrap();
                        dr.logits
                            .download_to_pinned(&mut dr.logits_pin, head.rows * 4)?;
                        let logits = bytes_to_f32_slice(&dr.logits_pin.take(head.rows * 4));
                        // Sampler tie-break: first (lowest) index wins.
                        let mut best = 0usize;
                        let mut bestv = f32::NEG_INFINITY;
                        for (i, &v) in logits.iter().enumerate() {
                            if v > bestv {
                                bestv = v;
                                best = i;
                            }
                        }
                        best as i32
                    }
                };
                stats::end(stats::S_HEAD);
                stats::end(stats::S_TOKEN);
                Ok(HeadOutcome::Token(tok))
            }
        }
    }

    /// T-032: SSM block, fully on device: qkvz/ba batched GEMV straight into
    /// the SSM input buffer, conv + recurrence + gated norm on the resident
    /// state, then `ssm_out` into the shared block-output buffer. Returns the
    /// device pointer of that buffer (`[e]` floats).
    fn ssm_block_dev(&mut self, il: usize, x_dev: *const f32) -> Result<*const f32> {
        let layer = &self.w.layers[il];
        let slot = self.ssm_slot[il];

        // qkvz + ba in one device-in/device-out batched launch into the SSM
        // input buffer (`[qkv | z | ba]` layout, as `step_ptr_from_device`
        // expects). Descriptors are constant per layer → desc-cache hit.
        {
            let qkvz_t = layer.attn_qkv_gate.as_ref().unwrap();
            let ba_t = layer.ssm_beta_alpha.as_ref().unwrap();
            let input_dev = {
                let ds = self.dev_ssm.borrow();
                ds.as_ref().unwrap().input.ptr().cast::<f32>()
            };
            stats::begin(stats::S_SSM_QKVZ);
            self.w.gemv_batch_to_device_from_device(
                &[GemvReq::full(qkvz_t), GemvReq::full(ba_t)],
                &[x_dev, x_dev],
                input_dev,
            )?;
            stats::end(stats::S_SSM_QKVZ);
        }

        // conv + recurrence + gated norm on the resident state; the normed
        // output feeds ssm_out directly.
        let normed_dev = {
            let mut ds = self.dev_ssm.borrow_mut();
            stats::begin(stats::S_SSM_STEP);
            let r = ds.as_mut().unwrap().step_ptr_from_device(slot)?;
            stats::end(stats::S_SSM_STEP);
            r
        };

        let blk_dev = {
            let dr = self.dev_res.borrow();
            dr.as_ref().unwrap().blk_out.ptr().cast::<f32>()
        };
        stats::begin(stats::S_SSM_OUT);
        layer.ssm_out.as_ref().unwrap().gemv_dev_to_dev(normed_dev, blk_dev)?;
        stats::end(stats::S_SSM_OUT);
        let out = {
            let dr = self.dev_res.borrow();
            dr.as_ref().unwrap().blk_out.ptr().cast::<f32>()
        };
        Ok(out)
    }

    /// T-032: full-attention block. qkv projection on device, the
    /// norm/RoPE/KV-write/attention/gate math on host (it reads the host KV
    /// caches and runs on the worker pool — [`Self::attn_core`]), then the wo
    /// projection on device. One qkv download + one attn_out upload per
    /// layer. Returns the device pointer of the shared block-output buffer.
    fn attn_block_dev(
        &mut self,
        il: usize,
        x_dev: *const f32,
        state: &mut Qwen4State,
        pos: usize,
        dump: &mut DumpSink,
    ) -> Result<*const f32> {
        let cfg = &self.cfg;
        let layer = &self.w.layers[il];
        let slot = self.kv_slot[il];

        let n_head = cfg.n_head;
        let n_head_kv = cfg.n_head_kv;
        let head_dim = cfg.head_dim;
        let kv_dim = n_head_kv * head_dim;
        let q_full = n_head * 2 * head_dim;

        // q/k/v projection: device-in/device-out into the shared qkv buffer.
        {
            let q_t = layer.attn_q.as_ref().unwrap();
            let k_t = layer.attn_k.as_ref().unwrap();
            let v_t = layer.attn_v.as_ref().unwrap();
            let qkv_dev = {
                let dr = self.dev_res.borrow();
                dr.as_ref().unwrap().qkv.ptr().cast::<f32>()
            };
            stats::begin(stats::S_ATTN_QKV);
            self.w.gemv_batch_to_device_from_device(
                &[GemvReq::full(q_t), GemvReq::full(k_t), GemvReq::full(v_t)],
                &[x_dev, x_dev, x_dev],
                qkv_dev,
            )?;
            stats::end(stats::S_ATTN_QKV);
        }

        // Download the qkv slice (36 KiB) and run the exact host attention
        // math over it.
        let mut attn_out = vec![0.0f32; n_head * head_dim];
        {
            let mut dr = self.dev_res.borrow_mut();
            let dr = dr.as_mut().unwrap();
            dr.qkv
                .download_to_pinned(&mut dr.qkv_pin, (q_full + 2 * kv_dim) * 4)?;
            let qkv = bytes_to_f32_slice(&dr.qkv_pin.take((q_full + 2 * kv_dim) * 4));
            attn_out = self.attn_core(
                il,
                layer,
                &qkv[..q_full],
                &qkv[q_full..q_full + kv_dim],
                &qkv[q_full + kv_dim..],
                &mut state.k_cache[slot],
                &mut state.v_cache[slot],
                pos,
                dump,
            );
        }

        // Upload the gated attention output and project on device.
        let wo_in_dev = {
            let mut dr = self.dev_res.borrow_mut();
            let dr = dr.as_mut().unwrap();
            dr.attn_in_pin.store(&f32_slice_to_bytes(&attn_out))?;
            dr.attn_in
                .copy_from_pinned(&dr.attn_in_pin, attn_out.len() * 4)?;
            dr.attn_in.ptr().cast::<f32>()
        };
        let blk_dev = {
            let dr = self.dev_res.borrow();
            dr.as_ref().unwrap().blk_out.ptr().cast::<f32>()
        };
        stats::begin(stats::S_ATTN_OUT);
        layer.attn_output.as_ref().unwrap().gemv_dev_to_dev(wo_in_dev, blk_dev)?;
        stats::end(stats::S_ATTN_OUT);
        let out = {
            let dr = self.dev_res.borrow();
            dr.as_ref().unwrap().blk_out.ptr().cast::<f32>()
        };
        Ok(out)
    }

    /// T-032: MoE FFN, fully on device: router GEMV → router kernel
    /// (softmax + top-k + gate scaling + shared gate + the gu/dn
    /// `gemv_multi` descriptors) → gate/up batch → SwiGLU → down batch →
    /// weighted reduce into the shared `out` buffer. The host never sees the
    /// expert logits or the expert weights' descriptors.
    fn moe_block_dev(&self, il: usize, x_dev: *const f32) -> Result<()> {
        let cfg = &self.cfg;
        let layer = &self.w.layers[il];
        let n_expert = cfg.expert_count;
        let n_used = cfg.expert_used;
        let e = cfg.n_embd;
        let ff = cfg.expert_ffn;

        // Router logits on device: ffn_gate_inp (F32) @ ffn_in.
        {
            let logits_dev = {
                let dm = self.dev_moe.borrow();
                dm.as_ref().unwrap().router_logits.ptr().cast::<f32>()
            };
            stats::begin(stats::S_ROUTER_GEMV);
            layer.ffn_gate_inp.gemv_dev_to_dev(x_dev, logits_dev)?;
            stats::end(stats::S_ROUTER_GEMV);
        }

        // One launch: softmax + top-k + gate scaling + shared gate + the
        // gu/dn descriptors (bit-exact vs the host router math, see the
        // `moe_router_bit_exact_vs_host` GPU test).
        {
            let dm = self.dev_moe.borrow();
            let dm = dm.as_ref().unwrap();
            let ge = layer.ffn_gate_exps.gpu.as_ref().unwrap();
            let ue = layer.ffn_up_exps.gpu.as_ref().unwrap();
            let de = layer.ffn_down_exps.gpu.as_ref().unwrap();
            let shg = layer.ffn_gate_shexp.gpu.as_ref().unwrap();
            let shu = layer.ffn_up_shexp.gpu.as_ref().unwrap();
            let shd = layer.ffn_down_shexp.gpu.as_ref().unwrap();
            let rb = |t: &HostTensor| tezllm_hip::refcpu::row_bytes(t.dtype, t.cols).expect("row_bytes");
            let mode = |dt: i32| tezllm_hip::gemv_mode_of(dt).expect("gemv mode");
            stats::begin(stats::S_ROUTER_KERN);
            unsafe {
                tezllm_hip::moe_router(
                    dm.router_logits.ptr().cast::<f32>(),
                    x_dev,
                    dm.shexp_gates.ptr().cast::<f32>().add(il * e),
                    ge.w.ptr(),
                    ue.w.ptr(),
                    de.w.ptr(),
                    shg.w.ptr(),
                    shu.w.ptr(),
                    shd.w.ptr(),
                    dm.gu.ptr().cast::<f32>(),
                    dm.dn.ptr().cast::<f32>(),
                    dm.act.ptr().cast::<f32>(),
                    dm.ids.ptr().cast::<i32>(),
                    dm.wgt.ptr().cast::<f32>(),
                    dm.descs.ptr().cast::<GemvMultiDesc>(),
                    dm.gu_cum.ptr().cast::<i32>(),
                    dm.dn_cum.ptr().cast::<i32>(),
                    n_expert,
                    n_used,
                    ff,
                    e,
                    rb(&layer.ffn_gate_exps),
                    rb(&layer.ffn_down_exps),
                    rb(&layer.ffn_gate_shexp),
                    rb(&layer.ffn_down_shexp),
                    mode(layer.ffn_gate_exps.dtype),
                    (layer.ffn_gate_exps.cols / 256) as i32,
                    mode(layer.ffn_down_exps.dtype),
                    (layer.ffn_down_exps.cols / 256) as i32,
                    mode(layer.ffn_gate_shexp.dtype),
                )?;
            }
            stats::end(stats::S_ROUTER_KERN);
        }

        // gate/up batch (device-built descs) → SwiGLU → down batch → reduce.
        {
            let dm = self.dev_moe.borrow();
            let dm = dm.as_ref().unwrap();
            let n_gu = 2 * n_used + 2;
            let n_dn = n_used + 1;
            let descs = dm.descs.ptr().cast::<GemvMultiDesc>();
            stats::begin(stats::S_GU);
            unsafe {
                tezllm_hip::gemv_multi(
                    descs,
                    dm.gu_cum.ptr().cast::<i32>(),
                    n_gu,
                    n_gu * ff,
                )?;
            }
            stats::end(stats::S_GU);
            stats::begin(stats::S_SWIGLU);
            unsafe {
                tezllm_hip::swiglu_multi(
                    dm.gu.ptr().cast::<f32>(),
                    dm.act.ptr().cast::<f32>(),
                    n_used + 1,
                    ff,
                )?;
            }
            stats::end(stats::S_SWIGLU);
            stats::begin(stats::S_DN);
            unsafe {
                tezllm_hip::gemv_multi(
                    descs.add(n_gu),
                    dm.dn_cum.ptr().cast::<i32>(),
                    n_dn,
                    n_dn * e,
                )?;
            }
            stats::end(stats::S_DN);
            stats::begin(stats::S_MOE_REDUCE);
            unsafe {
                tezllm_hip::moe_reduce(
                    dm.dn.ptr().cast::<f32>(),
                    dm.wgt.ptr().cast::<f32>(),
                    dm.out.ptr().cast::<f32>(),
                    n_used + 1,
                    e,
                )?;
            }
            stats::end(stats::S_MOE_REDUCE);
        }
        Ok(())
    }

    /// Forward several tokens through the trunk in one batched pass.
    /// GEMVs batch across positions (GEMM / batched expert launches);
    /// recurrent state (KV cache, SSM, conv, PLE) is stepped in position
    /// order, so the result is bit-close to forwarding each token
    /// separately. Used to verify MTP drafts in one pass instead of one
    /// trunk forward per draft. Returns `(logits, res_hc)` per token.
    pub fn forward_batch(
        &mut self,
        tokens: &[i32],
        state: &mut Qwen4State,
        dump: &mut DumpSink,
    ) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        let mut out: Vec<(Vec<f32>, Vec<f32>)> = Vec::with_capacity(tokens.len());
        for chunk in tokens.chunks(8) {
            let base_pos = state.n_tok;
            if base_pos == 0 {
                if let Some(d) = self.dev_ssm.borrow().as_ref() {
                    d.reset()?;
                }
            }
            let e = self.cfg.n_embd;
            let hc = self.cfg.hc_count;
            let mut res_hcs: Vec<Vec<f32>> = Vec::with_capacity(chunk.len());
            for &tok in chunk {
                let emb = self.w.token_embd.row(tok as usize)?;
                let mut res_hc = vec![0.0f32; hc * e];
                for c in 0..hc {
                    res_hc[c * e..(c + 1) * e].copy_from_slice(&emb);
                }
                res_hcs.push(res_hc);
            }
            let mut ple_pushed = false;
            for il in 0..self.n_trunk {
                if self.is_ple[il] {
                    for (pi, &tok) in chunk.iter().enumerate() {
                        if !ple_pushed {
                            state.ple_tokens.push(tok);
                        }
                        self.ple(il, &mut res_hcs[pi], tok as usize, state, dump)?;
                    }
                    ple_pushed = true;
                }
                let layer = &self.w.layers[il];
                let (attn_ins, inject_as) =
                    self.hc_mix_batch(&res_hcs, &layer.hc_attn_norm, &layer.hc_attn_up, &layer.hc_attn_down_inject)?;
                let block_outs = if self.cfg.is_full_attn(il) {
                    self.attn_batch(il, &attn_ins, state, base_pos, dump)?
                } else {
                    self.ssm_batch(il, &attn_ins, state, dump)?
                };
                for ((res_hc, block_out), inject_a) in res_hcs.iter_mut().zip(&block_outs).zip(&inject_as) {
                    self.hc_combine(res_hc, block_out, inject_a);
                }
                let layer = &self.w.layers[il];
                let (ffn_ins, inject_fs) =
                    self.hc_mix_batch(&res_hcs, &layer.hc_ffn_norm, &layer.hc_ffn_up, &layer.hc_ffn_down_inject)?;
                let ffn_outs = self.moe_batch(il, &ffn_ins, dump)?;
                for ((res_hc, ffn_out), inject_f) in res_hcs.iter_mut().zip(&ffn_outs).zip(&inject_fs) {
                    self.hc_combine(res_hc, ffn_out, inject_f);
                }
            }
            state.n_tok += chunk.len();
            let head = &self.w.head;
            let head_outs = self.hc_mix_head_batch(&res_hcs, &head.hc_norm, &head.hc_down, &head.hc_up)?;
            let logits = head.output.gemm_rows(0, head.output.rows, &head_outs.iter().map(|x| x.as_slice()).collect::<Vec<_>>())?;
            for (logits, res_hc) in logits.into_iter().zip(res_hcs) {
                out.push((logits, res_hc));
            }
        }
        Ok(out)
    }

    // --- MTP (nextn) draft block ---------------------------------------------

    /// Run one MTP draft step: predict the next token from `token`'s
    /// embedding and the trunk's hc residual state `h` (the `h_nextn`
    /// input). Returns the draft logits and the draft block's own hc
    /// residual state (the `h_nextn` input for the next draft step).
    ///
    /// The draft block is layer `n_trunk` (full attention + MoE) plus the
    /// `nextn.*` head tensors; it keeps its own KV cache in `draft`
    /// (mirroring the main sequence's positions), exactly like llama.cpp's
    /// separate draft context.
    pub fn forward_nextn(
        &self,
        token: usize,
        h: &[f32],
        draft: &mut NextnState,
        pos: usize,
        dump: &mut DumpSink,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let t_stage = std::time::Instant::now();
        let timing = std::env::var("TEZLLM_NEXTN_TIMING").is_ok();
        let cfg = &self.cfg;
        let e = cfg.n_embd;
        let hc = cfg.hc_count;
        let nextn = self.w.nextn.as_ref().ok_or(CoreError::MissingNextn)?;
        let layer = self.w.nextn_layer.as_ref().ok_or(CoreError::MissingNextn)?;
        let il = self.n_trunk;

        // eh_proj input: per-stream hnorm(h) and enorm(tok_embd) repeated
        // across streams, concatenated per stream as [emb, h].
        let emb = self.w.token_embd.row(token)?;
        let mut h_normed = h.to_vec();
        rms_norm_blocks(&mut h_normed, e, cfg.rms_eps);
        for i in 0..h_normed.len() {
            h_normed[i] *= nextn.hnorm[i];
        }
        let mut e_normed = rms_norm(&emb, cfg.rms_eps);
        for (v, &w) in e_normed.iter_mut().zip(nextn.enorm.iter()) {
            *v *= w;
        }
        // Per-stream eh input [2e]: [e_normed, h_normed_c]; eh_proj [e, 2e].
        // All streams share the same weight, so one batched GEMM launch
        // instead of `hc` separate GEMV round trips.
        let mut eh_ins: Vec<Vec<f32>> = Vec::with_capacity(hc);
        for c in 0..hc {
            let mut eh_in = Vec::with_capacity(2 * e);
            eh_in.extend_from_slice(&e_normed);
            eh_in.extend_from_slice(&h_normed[c * e..(c + 1) * e]);
            eh_ins.push(eh_in);
        }
        let outs = nextn
            .eh_proj
            .gemm_rows(0, nextn.eh_proj.rows, &eh_ins.iter().map(|x| x.as_slice()).collect::<Vec<_>>())?;
        let mut res_hc = vec![0.0f32; hc * e];
        for (c, out) in outs.iter().enumerate() {
            res_hc[c * e..(c + 1) * e].copy_from_slice(out);
        }
        dump.dump("nextn.eh_proj", &res_hc);
        if timing {
            eprintln!("[nextn] eh_proj {:.2}ms", t_stage.elapsed().as_secs_f64() * 1000.0);
        }
        let t_stage = std::time::Instant::now();

        // One full layer: attn then MoE, with hc mixing (device path
        // when the draft norms are resident, host path otherwise).
        let (attn_in, inject_a) = self.hc_mix_nextn(
            true,
            &res_hc,
            &layer.hc_attn_norm,
            &layer.hc_attn_up,
            &layer.hc_attn_down_inject,
        );
        let block_out = self.attn_layer_cache(
            il,
            layer,
            &attn_in,
            &mut draft.k_cache,
            &mut draft.v_cache,
            pos,
            dump,
        )?;
        self.hc_combine(&mut res_hc, &block_out, &inject_a);
        if timing {
            eprintln!("[nextn] attn {:.2}ms", t_stage.elapsed().as_secs_f64() * 1000.0);
        }
        let t_stage = std::time::Instant::now();

        let (ffn_in, inject_f) = self.hc_mix_nextn(
            false,
            &res_hc,
            &layer.hc_ffn_norm,
            &layer.hc_ffn_up,
            &layer.hc_ffn_down_inject,
        );
        let ffn_out = self.moe_ffn_layer(il, layer, &ffn_in, dump)?;
        self.hc_combine(&mut res_hc, &ffn_out, &inject_f);
        draft.n_tok = pos + 1;
        if timing {
            eprintln!("[nextn] ffn {:.2}ms", t_stage.elapsed().as_secs_f64() * 1000.0);
        }
        let t_stage = std::time::Instant::now();

        // Head mixer + output projection, on the nextn head weights.
        let head_out = self.hc_mix_nextn_head(
            &res_hc,
            &nextn.hc_head_norm,
            &nextn.hc_head_down,
            &nextn.hc_head_up,
        );
        let logits = self.w.head.output.gemv(&head_out);
        if timing {
            eprintln!("[nextn] head {:.2}ms", t_stage.elapsed().as_secs_f64() * 1000.0);
        }
        Ok((logits, res_hc))
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
}