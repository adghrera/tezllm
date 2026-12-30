# tezllm performance research — T-037 + solid ROCm/HIP ideas

> **Research only. No kernel edits, no commit.** Written incrementally
> (header first, sections filled as evidence arrives) so partial work
> survives a failure. Baseline to beat: `docs/PERF-BASELINE.md`
> (2026-12-30, WIP tree incl. uncommitted T-037 work preserved).
>
> **Baseline (best config `--gemv-mmvq --fuse-qk --head-screen`,
> Qwen3-4B Q4_K_M, gfx1151 Radeon 8060S):** decode **56.4–57.3 tok/s
> best** (55.4–56.9 mean), prefill 53.5–63.3 tok/s, forward 99.9% of
> decode (17.8 ms/tok), **~140–143 GB/s effective vs ~250 GB/s
> roofline**, 621 kernels/token, one sync+D2H/token. Oracle:
> llama.cpp **71.6 tok/s** on the same hardware (gap ~14–15 tok/s
> on this measurement; T-037 target: reproducible ≥ +2%, stretch
> +4% → ~62–63). Qwen4-35B-A3B decode is ~42 tok/s best (head-screen
> on) per `docs/BENCHMARKS.md`/T-034.
>
> **Do-not-retry (T-037, measured neutral/negative on this tree):**
> T-016 HIP graphs (host enqueues ahead), T-019 K-split MMVQ,
> T-026 descriptor MMVQ group (in best-config-adjacent flags),
> T-027 2-warp Q4_K, T-028 persistent GEMV, T-030 weight read-ahead
> (flag-off, slower in A/B). Also landed/flagged: T-029/T-034 screened
> head, T-031 dynamic split-K attn, T-025 fused QK front-end,
> T-032 device-resident Qwen4 decode, T-035/T-036 HC fusion (opt-in).
> Ideas below are filtered against this list — re-proposing them
> without genuinely new conditions is a rejection, not a finding.

## Contents

1. [Gufo — what it is, evidence](#1-gufo--what-it-is-evidence)
2. [tezllm applicability audit (current tree)](#2-tezllm-applicability-audit-current-tree)
3. [Internet survey: ROCm/HIP inference speed (2024–2026)](#3-internet-survey-rocmhip-inference-speed-20242026)
4. [Ranked applicability table](#4-ranked-applicability-table)
5. [Top solid ideas (5–8)](#5-top-solid-ideas-58)
6. [Rejected hype / not applicable](#6-rejected-hype--not-applicable)
7. [Sources](#7-sources)

---

## 1. Gufo — what it is, evidence

Local evidence first (§1.1), then web (§1.2).

### 1.1 Local filesystem search (2026-12-30)

Commands run (shell, this session):

```bash
find ~ -maxdepth 5 -iname '*gufo*' 2>/dev/null
find ~/git -maxdepth 4 -iname '*gufo*' 2>/dev/null
ls -la ~/git
git -C /home/u/git/gufo log --oneline -15; git -C /home/u/git/gufo remote -v
```

**Result: a real, local clone exists — gufo is not a rumour.**

| Fact | Evidence |
|---|---|
| Path | `/home/u/git/gufo` (sibling of `/home/u/git/tezllm`; `~/git` also contains `llmctl`, `aitrader2`, `healthtracker`, … — no other `*gufo*` repo) |
| Remote | `https://github.com/gufo-org/gufo.git` (fetch + push) |
| Version / HEAD | `version.txt` = `0.45.0`; HEAD `79e01bbc` “fix(cache): keep a queued prompt checkpoint … (#2649)” (clean tree, `main...origin/main`) |
| Size | 4,703 files; C++ (CMake) + Rust CLI, HIP kernels, NPU (XDNA) code |
| Identity (its `README.md`) | “**Gufo: The Open Source AMD Ryzen AI engine** … inference engine for AMD Ryzen AI machines with unified memory: Strix Halo, Gorgon Halo, Strix Point and Gorgon Point, from 32 GiB to 192 GiB … single binary with kernels tuned for RDNA 3.5 … OpenAI-compatible APIs … Linux and Windows.” MIT licence. Docs: `https://gufo.blog/docs`; HF org `gufo-org`. |
| Models it ships (README table) | Qwen4 35B-A3B (Medium MoE, 36–40 GiB), Qwen3.8 27B, Qwen3.8 Flash-Next, NemoChonk 95B-A7B, DeepSeek V4.1 Flash, plus embedding/rerank/ASR/TTS/image/video/music — i.e. **the same Qwen3/Qwen4 family tezllm targets**, on the same `gfx1151`/`gfx1150` hardware. |
| Design notes (README “Principles”) | Unified memory, per-model kernels, “quality before speed” (token-by-token quality reports vs an independent reference; speculative greedy output must be byte-identical), real workloads (concurrent requests, long conversations). |

So gufo is a credible, directly comparable neighbour: same GPU family,
same GGUF/Qwen models, but a much larger C++ engine with a serving
layer tezllm mostly lacks. Transfer is about **kernel/runtime tricks**,
not about copying its architecture. Its own docs credit
`llama.cpp`, Strix-Halo llama.cpp forks, vLLM, hipEngine and `ds4`
(`docs/reference-projects.md`, local) — treat gufo as a *curated
secondary source* for RDNA 3.5, to be cross-checked against primaries.

*Local technical evidence (gufo docs/skills, read 2026-12-30):*
`docs/cache.md`, `docs/speculative.md`, `docs/benchmarks.md`,
`docs/internal/performance.md`, and the agent skill
`.agents/skills/optimize-kernel/{SKILL.md,tricks/*.md}` (gemv-and-decode,
wmma-and-prefill, attention-and-indexer, memory-and-mall, moe-and-recurrent,
speculative-serving-tp, rdna35-hardware, numerics-and-measurement).
These encode measured RDNA 3.5 numbers (DRAM roof 240–247 GB/s on
gfx1151; FP16 WMMA ~55 TFLOPS burst, INT8 WMMA *not* faster; 32 MiB
MALL; VGPR cliffs at 96/120/144/192/240; launch gap 1.8–4.1 µs).
Full extraction in §1.3 / §3.1 below, cross-checked against primaries in §3.

### 1.2 Web: gufo on GitHub / docs

Confirmed independently of the local clone (websearch, 2026-12-30):

- **https://github.com/gufo-org/gufo** — “The open-source AI engine for AMD
  Ryzen AI: Strix Halo, Gorgon Halo, Strix Point and Gorgon Point, 32 to
  192 GiB … kernels tuned for RDNA 3.5 … OpenAI-compatible APIs”, MIT,
  homepage https://gufo.blog, created 2026-08-11, ~1,850 stars at search
  time. The web README is identical in substance to the local clone's.
- **https://gufo.blog/** and **https://github.com/gufo-org/gufo/blob/main/docs/README.md**
  — same identity, model classes (dense vs MoE), `gfx1151`/`gfx1150`
  machines. `gufo-org` org: 11 public repos (incl. `toolboxes`,
  `gufo-extension`).
- **Qwen4 35B-A3B in gufo** (local `docs/models/qwen4-35b-a3b.md`,
  corroborated by the web model list): Q4 (37 GB disk) / Q8 (63 GB,
  ~half Q4 speed), DFlash2 drafter default, MTP optional; measured
  2026-12-07 on Strix Halo, short chat answers, aggregate tok/s:
  1 user 125 (MTP) / 135 (DFlash2), 8 users 220 / 242; prefill
  ~3,300 tok/s (Q4). That is **~2.3× tezllm's Qwen4 decode and ~50×
  its prefill** — but gufo's numbers are for a *batched serving
  engine with a separate draft model and WMMA prefill*, not a
  single-token decode loop; do not read them as “tezllm is 2× slow
  at the same thing”. They do prove headroom exists on identical
  hardware for both phases.
- **Reference projects** (local `docs/reference-projects.md`):
  llama.cpp, three Strix-Halo llama.cpp forks, vLLM (continuous
  batching / paged scheduling), hipEngine (torch-free HIP + native
  speculative cycles), ds4 (MoE scheduling, DSpark), audio.cpp.
  Gufo is therefore a *derivative curator*: any “gufo trick” worth
  porting should be checked against its upstream where possible.

### 1.3 What gufo actually does that could transfer (local, pre-web)

Extracted 2026-12-30 from the local clone (file:line given; all
claims cross-checked against primaries in §3 where possible):

- **Prefix-checkpoint cache (RAM + disk tiers), not a prefix
  string cache.** `docs/cache.md:26–43`: state is kept at
  *checkpoints* (positions in a conversation); a new request
  restores the deepest checkpoint that is an exact prefix of
  its prompt and prefills only the suffix. Checkpoints are
  captured into host RAM (disk tier when idle, §cache.md:69–74),
  with LRU ranking and content-addressed ids. tezllm chat
  sessions only re-prefill the suffix of the *same* session;
  there is no cross-request checkpoint restore. This is a
  serving-phase idea (prefill, not decode): §5 idea 7, bundled
  with continuous batching.
- **Speculative decoding is method-per-model, genre-gated.**
  `docs/speculative.md:31–38,69–74`: DFlash2 (separate drafter
  file) is the default; MTP (the model's own head, separate
  file) wins for most greedy new-text requests; DSpark also
  exists. On Qwen4 35B-A3B “MTP overtakes DFlash2” for long
  answers (line 94). tezllm has neither drafter file format;
  see §3.8 for why that matters.
- **Measurement discipline is the most transferable thing.**
  `docs/internal/performance.md`: every kernel change is
  measured with VGPR/LDS/occupancy/scratch tracked, speculative
  changes require token-parity vs autoregressive on a shared
  corpus, and VGPR cliffs are checked per kernel
  (`rdna35-hardware.md:10`: cliffs at 96/120/144/192/240 on
  gfx1151; crossing 192→193 halves occupancy; DRAM roof
  240–247 GB/s; tuned decode GEMVs reach 85–98% of it,
  210–239 GB/s — vs tezllm's 140–143). tezllm has no
  equivalent resource audit; §5 idea 1 includes one.
- **Kernel tricks, distilled** (`.agents/skills/optimize-kernel/tricks/`):
  DPP `row_xmask` + `v_permlanex16` reductions instead of
  `__shfl_xor`/`ds_bpermute` (`gemv-and-decode.md`); force-inline
  per-format dequant (+1.2–1.6% AR); scale-folded FP16 WMMA
  beats INT8 WMMA for quantized prefill (`wmma-and-prefill.md`,
  §3.3); GQA shared-KV blocks cut KV traffic 16× on GQA-16 and
  CU-aligned split counts matter (`attention-and-indexer.md`,
  §3.4); MALL-aware prefetch (1–2 MiB of the next projection,
  turned *off* at ctx ≥8192, `memory-and-mall.md:24–28`);
  row-pitch padding (+64/+128 B, +69–97% on specific gathers,
  `memory-and-mall.md:36–38`) — small, measurable, and
  untested in tezllm's kernels.

---

## 2. tezllm applicability audit (current tree)

From `crates/hip/kernels/tezllm_kernels.hip` (5,173 lines),
`crates/hip/src/lib.rs` (5,759), `crates/core/src/{engine.rs,qwen4/*}`,
`crates/server/src/*`, `docs/{TASKS,BENCHMARKS,PERF-BASELINE}.md`.

### 2.1 What already exists (do not duplicate)

- **Decode GEMV:** scalar `gemv_kernel` (shared-mem scale cache) →
  warp-per-row `gemv_q4k/q6k/q8_0_warp_kernel` → **MMVQ** family
  (`quantize_x8_mmvq_kernel`, `gemv_*_mmvq_kernel`, `gemv_mmvq_group_kernel`,
  `gemv_q4k_mmvq_persistent_kernel`, 2-warp variant) using
  `__builtin_amdgcn_sudot4` (`v_dot4_i32_i8`). WIP (uncommitted):
  DPP `row_xmask`/`v_permlanex16` butterfly (`mmvq_dpp_*`,
  `mmvq_bfly2`, flag `use_dpp`) + `TEZLLM_T037_GROUP_SPEC` group
  specialisation — **already the T-037 direction, in flight**.
- **Prefill GEMM:** `gemm_q4k/q6k/q8_0_fast_kernel` (templated `B` rows,
  sudot4, L2/LDS staging) + `gemm_*_warp_kernel`; Qwen3 `step_batch`
  (MAX_BATCH=8 chunks) and Qwen4 `forward_batch` (chunks of 8).
  **No WMMA, no hipBLASLt/rocBLAS** (grep: zero hits) — prefill is
  sudot4 VALU, not tensor-core WMMA.
- **Attention:** split-K `attn_partial_kernel` (+fp16 variant) +
  `attn_combine_kernel`, online softmax, dynamic `n_tiles` from live
  pos (T-031); fused `qk_norm_rope_cache_kernel` (T-025). No flash
  attention / WMMA attention / paged KV — KV is a dense per-layer
  `[n_layer, max_seq, n_kv, head_dim]` buffer (fp32, fp16 opt-in,
  `crates/core/src/kv_cache.rs`).
- **Fusion already done:** `rmsnorm_add`, `swiglu_multi`, fused QK
  front-end, Qwen4 `hc_mix_fused_kernel` (485→81 launches/token,
  opt-in), device-side `moe_router_kernel`, `gemv_multi` (one launch
  for many GEMVs), screened head `hs_*` (T-029/T-034).
- **Launch-overhead machinery:** HIP graph capture for one decode
  step (`TEZLLM_HIP_GRAPHS`, measured neutral, T-016); `readahead`
  side-stream kernel (measured negative, T-030); `TEZLLM_SYNC=1`
  debug sync only. Default: async launches on legacy stream,
  **1 sync+D2H per token** (PERF-BASELINE §5.4).
- **Serving:** `crates/server` = tokio + `Arc<Mutex<Engine>>` —
  **serialised requests, no continuous batching** (T-014 open, Low).
  `crates/core/src/pool.rs` = small CPU worker pool for SSM/attention
  host work (Qwen4). Chat sessions keep a prefix cache (re-prefill
  only the suffix) but **no KV checkpoint/restore tiers** (contrast
  gufo `docs/cache.md`).
- **Speculative:** Qwen3 n-gram draft (T-013, `TEZLLM_SPEC_DECODE`,
  roughly neutral); Qwen4 MTP (`TEZLLM_QWEN4_MTP`, still slower than
  plain decode ~20 vs ~30 tok/s pre-T-032) + prompt-lookup
  (T-023, roughly neutral). No DFlash2/MTP-head *draft model* files,
  no tree verification.
- **Build:** `crates/hip/build.rs` = `hipcc -O3 --offload-arch=gfx1151,gfx1201`
  (default), no `-ffast-math` flag visible, no WMMA intrinsics,
  no per-kernel resource checks (contrast gufo
  `tools/ci/check-kernel-resources.py`).

### 2.2 Bottleneck shape (from PERF-BASELINE §6)

Decode is **memory-bound in practice but kernel-limited**: 140–143 GB/s
effective vs ~240–250 roofline, forward 99.9% of token time. Prefill
at default flags is just per-token decode (so prefill tok/s tracks
decode); `--prefill-gemm` chunks of 8 help (~3× per README) but still
use sudot4, not WMMA. Long-context attention is the second-order
cost (grows with pos; negligible at bench depths <128).

*Mapping of external ideas to concrete files/kernels: §4.*

---

## 3. Internet survey: ROCm/HIP inference speed (2024–2026)

One websearch at a time (2026-12-30). Each sub-section: claim →
primary source (URL) → tezllm relevance.

### 3.1 Gufo Q4_K / GEMV ISA tricks (DPP, inline dequant, VGPR, wave64)

Local primary evidence: gufo
`.agents/skills/optimize-kernel/tricks/gemv-and-decode.md`,
`rdna35-hardware.md`, `wmma-and-prefill.md` (URLs in §7; the web
search returned the same `gemv-and-decode.md` verbatim). Independent
web corroboration found for the same mechanisms in llama.cpp forks:

- **DPP reductions instead of `__shfl_xor`/`ds_bpermute`.**
  Gufo: “DPP `row_xmask` + `v_permlanex16` replacing `__shfl_xor`
  (avoids `ds_bpermute` LDS round trip)”. Independent: halo-box
  `strix-llama.cpp` PR #18 / #106 — “warp_reduce_sum compiled to 5
  dependent `ds_bpermute` round trips per reduction … use
  `v_permlanex16` + DPP `row_xmask` with the same xor-16/8/4/2/1
  pairing, so results are bit-identical”, GDN kernel 5029→2350 µs
  (H32 T2048) and PP2048 +9–11%. TensorFold PR #1667 repeats the
  pattern (12 `ds_bpermute`/step → 2, −38% kernel). **Status in
  tezllm: already in WIP** (`mmvq_dpp_x16/x8/x4/x2/x1`,
  `mmvq_bfly2`, `use_dpp` flag, `TEZLLM_T037_GROUP_SPEC`) — this is
  the T-037 lever, not a new idea. Remaining question is only
  whether the flag flips default-on after A/B (see §5, idea 1).
- **Force-inline per-format dequant; avoid VGPR cliffs.**
  Gufo: force-inlining `QuantWarpBlockDot` (no runtime sub-block
  switch) +1.2–1.6% AR; VGPR cliffs at 96/120/144/192/240 on
  gfx1151 (crossing 192→193 halves occupancy). tezllm already
  force-inlines `mmvq_*_row_range` and pins FMA order; the WIP
  comment records the same 118→73 VGPR inlining win. New angle:
  audit *all* MMVQ kernels with a resource check (gufo
  `tools/ci/check-kernel-resources.py` pattern) — tezllm has no
  equivalent (`crates/hip/build.rs` just compiles).
- **Q4_K wide-load `vec_dot` + x4 activation layout.**
  AMD-Ecosystem/llama.cpp PR #84 (mgehre-amd): RADV-style
  `vec_dot` + `block_q8_1_x4` — one 16-byte `qs` chunk/thread,
  128-bit weight + activation loads — −4.4% kernel (292.5→279.5 µs
  on the FFN gate/up shape), end-to-end decode +1.15% only.
  Caution in that PR: x4 layout alone (without wide `vec_dot`) is
  −6.6%; `sched_group_barrier` is load-bearing for the 4× unroll
  (−10.4% without it). tezllm's MMVQ already uses `sudot4` with
  staged `qx` in LDS; porting the *layout* (not just the idea) is
  an M-effort experiment, not a copy-paste.
- **Wave64 for batched Q4.** Gufo: “Wave64 Q4 4-token row-first
  FMA schedule: faster than Wave32 on batched Q4 gate/up”.
  llama.cpp PR #84: wave64 worth a further +1.6% on mat-vec, but
  `-mwavefrontsize64` is a per-TU flag flipping all kernels in the
  file — needs a separate translation unit for one kernel. tezllm
  compiles one monolithic `tezllm_kernels.hip`; splitting it is
  build work before any wave64 win. **Rank low** (§4).
- **Multi-row weight sharing (M=2–8).** Gufo: reading weights once
  for 2–8 rows amortises DRAM almost linearly (until VGPR spill /
  L1/L2 activation thrash); LDS activation staging (`sx`) at
  M=3–8; masked 16-row padded passes for 9–15 rows. tezllm already
  has `gemm_*_fast_kernel<B>` (B≤8, sudot4) for prefill and
  `gemv_multi` for independent rows — the *unexplored* part is
  M=2–8 **decode** batching across speculative/verification rows
  and across concurrent requests (see §3.7/§3.8), not the GEMM
  itself.
- **INT8/FP16 WMMA crossover at M≥9–16** (gufo `wmma-and-prefill.md`):
  FP16 WMMA ~55 TFLOPS burst ≈ INT8 WMMA on RDNA 3.5 (no 2×);
  scale-folded FP16 WMMA beats INT8 WMMA for quantized prefill
  (+8–32% kernel). This is the prefill lever (§3.3), not decode.

### 3.2 llama.cpp ROCm optimizations

Primary sources (upstream `ggml-org/llama.cpp` + Strix-Halo forks,
2026). The oracle tezllm is chasing is a *tuned* llama.cpp ROCm build,
not vanilla:

- **MMQ tile/VGPR tuning for gfx1151.** Issue #21284 / PR #21344:
  `mmq_x 128→48, mmq_y 128→64, nwarps 8→4` for RDNA 3.5: MoE
  prefill +27–30% (pp512/pp2048 on Qwen3.6-35B-A3B Q4_K_M), but
  dense 27B −4 to −7% — tile choice must be gated on MoE-ness /
  shape, not applied unconditionally. tezllm equivalent:
  `gemm_*_fast_kernel<B>` uses one warp/row and a fixed staging
  width (8 superblocks Q6_K, 16 chunks Q8_0) — the same
  VGPR/occupancy cliff logic, currently hand-tuned per dtype
  rather than shape-gated. Transferable lesson: **measure per
  shape class, don't global-tune** (§4, idea 4).
- **MMVQ Q8_1 activation caching + partitioned waves, WMMA flash
  attention, quantized-KV FA** (PR #27233, “ROCm/HIP: optimize
  Strix Halo inference”): decode extensions for Q4/Q5/Q6/Q8/MXFP4,
  Q6_K VDR=2 kernel. tezllm already caches `qx/xs` in LDS for
  MMVQ and has fp16 KV; quantized KV (Q8_0) is the untested step
  (§3.4).
- **RDNA 3.5 flash attention** (`fattn-rdna35`, halo-box PR #172):
  D=256 FA 15–17→32–33 TFLOPS; prefill +38% at depth 0 to +93%
  at 128k, decode +10–32% vs master ROCm (part of the decode gain
  is a different HIP runtime + graphs — attribution is mixed in
  that PR, so quote it carefully). `GGML_HIP_ROCWMMA_FATTN=ON`
  (rocWMMA) is the known-good flag in Discussion #20856, but
  Issue #24437 reports −41% prefill regression at long context
  with it on gfx1151 — flash attention on RDNA is real but
  fragile; a native WMMA FA is an L-effort project (§3.4), not a
  flag flip.
- **HIP graphs off by default on RDNA 3.5** (same PR #172:
  “no HIP graphs on RDNA3.5 by default”). Independent confirmation
  of tezllm's T-016 neutral result. Do not re-litigate graphs for
  decode; graphs may still help *thin* loops (drafters) per gufo
  §3.6.
- **Strix-Halo Lab summary** (pwilkin.github.io/strix-halo):
  mainline now has RDNA3 MMA FA, independently tunable RDNA3.5
  MMQ configs (#26199/#26284), routed-MoE MMQ N-tiles (#28552),
  gfx1201 FA tuning (#28102), iGPU-aware loading (#26081/#28326).
  Vulkan is moving at least as fast — relevant only as a
  *reference implementation* for kernel shapes, not as a tezllm
  target (task: HIP only).

### 3.3 rocBLAS / hipBLASLt for prefill

- **hipBLASLt is a real but *dense* baseline, not a drop-in for
  GGUF K-quants.** AMD ROCm blog “FP16 GEMM Optimization on RDNA”
  (2026-10-16, ROCm 10): hipBLASLt on gfx1151 = **39.07 TFLOPS**
  (M=N=K=8192, FP16, 63–70% of the 59.4 TFLOPS peak); a hand-written
  WMMA kernel lands within a few % either side of it, and on the
  transformer-like wide shape (8192×28672×8192) hipBLASLt is
  38.28 vs 41.23 TFLOPS hand-written. Gufo's measured position is
  the same: native handwritten WMMA beats hipBLASLt on *quantized*
  inputs (30–39 vs 19–26 TFLOPS) and fused epilogues; hipBLASLt is
  enough for plain BF16/FP16 encoders. **Implication for tezllm:**
  prefill today is sudot4 VALU (`gemm_*_fast_kernel`), which is
  well below WMMA either way — but calling hipBLASLt would require
  dequantising GGUF weights to FP16/BF16 first (memory + upload
  cost, and the dequant would happen *every* prefill unless cached),
  which destroys the point for Q4_K_M. The credible path is a
  **native scale-folded FP16 WMMA GEMM reading Q4_K/Q6_K/Q8_0
  directly** (gufo `wmma-and-prefill.md`: fold block scales into
  F16 B weights, accumulate straight into `acc`; +8–32% kernel,
  +9–13% prefill) — L effort, high risk, but the only WMMA idea
  that respects the GGUF format. See §5 idea 3.
- **hipBLASLt W4A16 on gfx1151 exists** (ROCm/rocm-libraries
  #16447, AITER #8119): int4 weights + fp16/bf16 activations,
  1.26–1.33× over vLLM's hybrid kernel on 139 profiled GEMMs,
  84.9% of roofline at prefill M=16–4096. **But the layout is
  GPTQ/AWQ/compressed-tensors, not GGUF Q4_K** (256-value
  super-blocks with 6-bit scales/min). Using it would mean
  repacking every weight at load into a foreign layout (extra
  memory, one-time cost, and a new source of correctness bugs)
  *and* giving up GGUF fidelity. Rank: investigate only if a
  native WMMA GEMM stalls; do not plan around it. rocBLAS proper
  (not Lt) is worse for this purpose: legacy `hipblasGemmEx` falls
  back to ~4–5 TFLOPS VALU paths on RDNA 3.5 per gufo — reject.
- **Small-M reality check** (arXiv 2612.13120, vla-hip): at
  T ≤ 64 rows a GEMM is memory-bound (ridge ~200 ops/byte);
  vendor GEMMs leave the GPU idle there. tezllm's prefill chunks
  are M=8 (padded) — **below the WMMA crossover**. Any WMMA
  prefill work must first raise chunk size (M≥32–128) or it will
  lose to the current sudot4 kernels. Prefill chunking is
  therefore a prerequisite, not an afterthought (§3.7, §5).

### 3.4 Flash attention / paged KV / split-K

- **tezllm already has the right skeleton.** Its
  `attn_partial_kernel` + `attn_combine_kernel` (online softmax,
  dynamic `n_tiles` from live pos, T-031) *is* split-K attention;
  fp16 KV halves the traffic (`TEZLLM_KV_FP16`). What it lacks
  vs the state of the art is (a) WMMA for the QK/AV inner loops
  and (b) GQA-packed KV reads (one KV byte per query-head group,
  not per head). vLLM's new `ROCM_RDNA_ATTN` backend
  (PR #63383, gfx1151-only, opt-in) does exactly both: decode
  M=1–8 with GQA-packed WMMA + split-KV in-kernel merge
  (7.15× geomean over Triton, 1.61× over segmented attention,
  median 87% of roofline), prefill M≥9 FlashAttention-2 on WMMA
  (8.63× / 2.75×). Gufo's `attention-and-indexer.md` says the
  same in kernel terms: GQA shared-KV blocks cut KV traffic 16×
  on GQA-16; CU-aligned split counts matter (16 partitions beat
  25 by 1.7× — wave quantisation).
- **Paged KV is a serving feature, not a single-sequence speed
  feature.** Paging pays when many sequences share one pool
  (vLLM, continuous batching). tezllm's dense per-layer KV is
  fine for one sequence at a time and simpler to keep correct;
  paging only becomes necessary *with* continuous batching
  (§3.7). Do not build a page table for its own sake.
- **Quantized KV (Q8_0) is the cheap middle step.** vLLM's
  RDNA backend deliberately excludes quantized KV (Triton runs
  those), while llama.cpp's `fattn-rdna35` reads quantized KV
  directly for small batches. Gufo's fp16-KV decode path is the
  halfway house tezllm already has. Q8_0 KV would halve fp16's
  traffic again at long context, at the cost of dequant ALU in
  the attention inner loop — measure before committing; at
  bench depths (<128) it is worth nothing.
- **Honest negative to internalise:** a fused GQA flash-decode
  kernel *regressed* decode 24.5→21.2 tok/s in one independent
  ROCm study (batch=1 launches only 8 blocks on 40 CUs — severe
  under-occupancy). Split-K / GQA-packing is what fixes the
  occupancy, not fusion alone. tezllm's split-K already does
  this; a WMMA rewrite must preserve the split counts or it
  will regress the same way.
- **Verdict:** WMMA + GQA-packed decode attention is a solid
  *long-context* idea (M, high confidence at depth ≥4k, ~zero
  at depth <128) — §5 idea 5. A full prefill flash-attention
  rewrite is L/high-risk and only pays once prefill chunks are
  large (§3.3 prerequisite). Paged KV alone: reject (§6).

### 3.5 Fused kernels (RMSNorm+QKV, RoPE, SwiGLU, MLP gate/up)

- **tezllm already fuses the obvious ones** (T-025 QK norm+RoPE+cache,
  `rmsnorm_add`, `swiglu_multi`, `gemv_multi`/`gemv_mmvq_group` for
  QKV/gate-up, Qwen4 `hc_mix_fused`). The remaining fusion surface,
  from the web evidence:
- **Fuse the activation quantize into the producer norm.**
  llama.cpp PR #34122 (merged 2026-12-14, CUDA-only as of the PR,
  HIP-tested +2–8% decode by a commenter on gfx1100): the RMSNorm
  kernel writes q8_1 rows directly, deleting the separate
  `quantize_q8_1` launches (145→48, 311→120 per token on the
  reported models). tezllm's MMVQ path still pays a separate
  `quantize_x8` launch per GEMV (PERF-BASELINE §5.2: 2 kernels per
  MMVQ GEMV, 4 for the QKV triple). Fusing `quantize_x8` into
  `rmsnorm`/`rmsnorm_add` (or into the fused QK front-end) is the
  same idea in HIP, bit-exact if the scale math is preserved
  (llama.cpp proves identical bits). **This is the strongest
  remaining fusion idea** — §5 idea 2. Gufo's equivalent rule:
  “separate `k_quant` activation launch at M=1: hundreds of
  launches/token (−3% decode); fuse into producer or quantize
  inline” (`gemv-and-decode.md`).
- **Gate/up + SwiGLU in one launch.** hipfire's Gemma-4 stack
  (fused gate+up into one kernel + separate SwiGLU) gives +1.0–1.2%
  and +1.1% respectively, +8.3% for the whole fusion+graph stack —
  but the author is explicit: “the 70–75 tok/s target is NOT
  reachable via fusion/graph alone — it would require reading
  ~40% fewer weight bytes/token”. tezllm has `gemv_q8_0_silu_warp_kernel`
  and `swiglu_multi`; the Q4_K gate/up fusion is exactly what
  T-026 tried (descriptor MMVQ group, neutral) and the WIP
  `TEZLLM_T037_GROUP_SPEC` revisits. Do not re-propose it without
  the quantize-fusion above changing the launch economics.
- **RMSNorm+QKV in one launch (FlashNorm-style).** Folding γ into
  the projection weights and deferring the divide is a real
  technique in design docs, but it changes weight layout and
  numerics; tezllm's separate Q/K/V GEMVs share one `quantize_x8`
  already (best config), so the marginal gain is small. Reject
  as a standalone idea (§6); keep as a sub-step of idea 2.
- **Independent confirmation that fusion is launch-count work, not
  magic:** one ROCm study went 2312→~836 launches/token by fusion
  (+75% decode) from a much worse starting point than tezllm's
  621/token. tezllm's remaining ~621 launches are mostly *weight*
  GEMVs, which cannot fuse away without changing the dataflow
  (persistent kernels, §3.6).

### 3.6 HIP graphs / persistent kernels / launch overhead

- **Per-kernel floor is real but small: ~2.75–3.1 µs.** ROCm
  rocm-systems Issue #15922 (gfx1100, dependent kernel chain):
  stream 3.11 µs/kernel, HIP graph replay 2.75 µs/kernel — graphs
  do *not* remove the per-node dispatch floor; only fusion does
  (decode unchanged 71.0 vs 70.3 tok/s with graphs on). This
  matches tezllm's T-016 (neutral) and llama.cpp's RDNA 3.5
  “graphs off by default”. At 621 kernels/token, the floor is
  ~1.7 ms/token of *potential* overlap loss — but the host
  enqueues ahead, so most of it is already hidden; the true
  cost is the single sync+D2H drain per token, not launches.
- **Persistent kernels replace gaps with barriers of similar
  cost.** Independent rdna3-decode-floor study: grouping experts
  into one launch/stage cut a matvec token 9.0→3.7 ms; after
  that, gaps were only 0.23–0.35 ms of it, and a persistent
  kernel was 4% *slower* than a graph (2% faster with the PCIe
  link kept awake). tezllm's T-028 persistent GEMV was likewise
  neutral/slower. **Persistent whole-layer kernels are not a
  solid idea on this hardware** — they trade a measured 2–3 µs
  dispatch for a grid-sync barrier of the same order, and they
  forbid the per-shape tuning that wins elsewhere. Reject (§6).
- **A graph *instantiation* bug worth knowing, not a graph
  strategy.** Gufo PR #1935 documents a ROCm 10.1/10.2 CLR defect:
  `hipGraphInstantiate` dirties the null stream, slowing every
  later eager launch +6.3% (32.2→34.3 ms/token) until the fix
  (`hipStreamQuery(nullptr)` after instantiate). tezllm's graph
  path (`crates/hip/src/lib.rs` `graph_instantiate`) does not
  do this query. If graphs are ever re-enabled, add the one-liner
  and use non-blocking streams — cheap insurance, S effort.
  (rocminfo/ROCm here is 7.1, so the bug may not even apply;
  verify before claiming it.)
- **Where graphs *do* help (gufo):** thin loops — drafters
  (DFlash2 propose), TTS talker/predictor — where the graph is
  ≤1% of a slow step otherwise. tezllm has no such thin loop in
  its decode path; its draft paths (MTP/lookup) are already
  batched `forward_batch` calls. No graph work is warranted
  until a drafter exists (§3.8).

### 3.7 Batching / continuous batching / prefill chunking

- **Continuous batching is the serving-phase multiplier, not a
  single-stream one.** PagedAttention/vLLM (arXiv 2309.06180:
  2–4× throughput at same latency vs FasterTransformer/Orca) and
  vLLM V1 chunked prefill (docs.vllm.ai: decode-prioritised
  scheduling, prefill chunked into the `max_num_batched_tokens`
  budget, mixing compute-bound prefill with memory-bound decode)
  only pay when *multiple requests* are in flight. tezllm's
  `crates/server` serialises through `Arc<Mutex<Engine>>`, so
  aggregate throughput = single-stream tok/s. The gufo Qwen4
  numbers in §1.2 (8 users 220–242 tok/s vs 1 user 125–135) are
  this effect, not a faster kernel. **For T-037 (single-stream
  56→62 tok/s) continuous batching is out of scope; for the
  server it is the largest remaining lever (L, §5 idea 7).**
- **The cheap, T-037-adjacent part is prefill chunking alone.**
  tezllm already chunks prefill at M=8 (`step_batch` /
  `forward_batch`, `--prefill-gemm`), but §3.3 shows M=8 is below
  the WMMA crossover (T≤64 memory-bound) and the sudot4 GEMM's
  fixed staging width is hand-tuned per dtype. Raising the chunk
  to M=32–128 (with the M=2–8 multi-row weight-sharing from
  §3.1 as the stepping stone) is what makes *both* a faster
  sudot4 GEMM and any future WMMA GEMM possible. It is also the
  prerequisite for chunked prefill *within one request*
  (long prompts without stalling decode). S–M effort, medium
  confidence, prefill-only: §5 idea 4.
- **Batched decode M=2–8 is a distinct, untested shape.**
  vLLM `ROCM_RDNA_ATTN` batched decode (M≤8, GQA-packed,
  split-KV) is 4.1× over Triton / 1.49× over segmented attention
  on gfx1151 — but that is attention-only; the weight GEMVs for
  M=2–8 rows are the §3.1 multi-row problem. tezllm has
  `gemm_*_fast_kernel<B≤8>` for prefill rows but no decode path
  that reads a weight row once for 2–8 *decode* rows (e.g.
  speculative verification rows). That is the bridge between
  batching and speculative decoding (§3.8) and the only batching
  idea that helps single-stream latency.
- **Caution from the field:** independent gfx1151 benchmarks
  (Qwen3.8-27B, vLLM vs llama.cpp) show the crossover at
  concurrency 4–8 and warn that HIP multi-slot output can be
  silently corrupted while tok/s looks good — any tezllm
  batching work must verify output identity per slot, not just
  throughput (gufo's “quality before speed” rule, §1.1).

### 3.8 Speculative decoding (MTP, draft models, prompt lookup)

- **The win is genre-conditional, and that is the whole story.**
  DFlash (block-diffusion drafter, single transformer block
  trained on target hidden states) on gfx1151: code τ≈9.8–13.2,
  4.4–4.7× over autoregressive; prose τ≈1.2–1.7, 0.79–1.13× —
  a net *loss* on high-entropy text (hipfire.dev/docs/dflash).
  Native MTP has higher first-token acceptance than DFlash in
  every workload tested (59–90% vs 59–80%, DMTP arXiv
  2611.37561), but is serial; DMTP (MTP first token + DFlash
  block) beats both, +17–24% serving throughput, +35% accepted
  length on long context. **Implication:** speculative decoding
  is not a uniform decode accelerator. For tezllm's T-037
  prompts (mixed prose/code) a drafter only wins if it is
  genre-gated (auto on for code, off for prose) — exactly what
  hipfire and gufo do. A “speculative on, always” flag would
  regress the smoke/science prompts.
- **tezllm already has the two cheap variants, both roughly
  neutral:** Qwen3 n-gram (T-013) and prompt-lookup (T-023,
  min-match tuned), plus Qwen4 MTP (still slower than plain
  decode pre-T-032, §2.1). The literature's prompt-lookup
  guidance matches gufo's local rule: min matches 12 (greedy) /
  24 (sampled), max 7 — below that, verification cost eats the
  gain. These are tuned, not broken; do not re-tune them as a
  “new idea” (§6).
- **What tezllm lacks is a trained drafter.** DFlash/DMTP need
  a separate drafter weight file trained per target family
  (drafter ≠ target distribution is a 17% τ loss, hipfire's
  Qwen 3.5 vs 3.6 case). No such file exists for Qwen3-4B in
  tezllm's GGUF set, and training one is outside this engine's
  scope. The feasible, smaller step is **MTP-head verification
  with multi-row (M=2–8) verification GEMVs** (§3.7): verify
  the MTP's few draft tokens in one batched forward instead of
  serially, reusing the multi-row weight-sharing work. That
  makes MTP at least not-slower, and is the only speculative
  idea that is both implementable here and not genre-blind.
  Full DFlash: reject for T-037 (L, needs drafter training);
  revisit only with a published Qwen3-4B drafter (§5 idea 6,
  conditional).

### 3.9 FP8 / INT8 / quantization

- **FP8 has no tensor-unit advantage on gfx1151 — do not
  chase it.** The hardware has no FP8 WMMA path: a custom
  FP8 GEMV on Strix Halo reaches only ~9.24 tok/s on a 24B
  model (within ~15% of the ~256 GB/s bandwidth ceiling, but
  the ceiling itself is the point — FP8 is 1 byte/param vs
  Q4_K_M's ~0.5, so it is *slower* than the GGUF it would
  replace). hipBLASLt's W4A16 (§3.3) is the only FP8-adjacent
  path with real numbers, and it needs a foreign weight
  layout. **Reject FP8 for tezllm** (§6). The same logic
  kills NVFP4: no FP4 hardware, software emulation
  materialises BF16 every forward (~0.4 tok/s in the field
  report); a fused dequant GEMV recovers it to ~7 tok/s but
  still below a Q4_K_M load of the same model.
- **INT8 WMMA ≈ FP16 WMMA on RDNA 3.5 (no 2×).** Gufo
  `wmma-and-prefill.md` (web, verbatim): INT8 WMMA
  56.9–59.7 TOPS vs FP16 WMMA 55.1–57.6 TFLOPS — the same
  peak class (hipEngine ROOFLINE: both 59.39). INT8's
  per-block F32 scale FMAs serialize with WMMA and cap real
  throughput at ~24–39 TOPS, below scale-folded FP16 WMMA
  (29–30 → 38.6–39.5 TFLOPS, +8–32%). So the quantization
  lever on RDNA is *scale-folding into FP16*, not INT8 WMMA
  (§3.3, §5 idea 3). INT8 as a *decode* format (W8A8, Q8_0)
  is already what tezllm's `gemv_q8_0` / fp16 KV paths do;
  there is no Q8_0 → INT8-WMMA decode win at M=1 (WMMA needs
  rows; §3.4 negative).
- **Lower than Q4_K_M is not free.** Q3_K / IQ4_NL halve
  weight bytes again but need quant-aware handling and the
  quality hit is real for a 4B model; tezllm already supports
  Q4_K/Q6_K/Q8_0 and the baseline is Q4_K_M. A Q3_K decode
  kernel is a genuine (S–M) experiment — ~+30–40% decode
  *if* bandwidth-bound — but only worth it with a quality
  check against the greedy references (PERF-BASELINE §3).
  Rank below the fusion/WMMA ideas; do not plan the T-037
  target around it (§4).

### 3.10 Decode memory tactics (MALL/L2, prefetch, non-temporal)

- **MALL (32 MiB) cannot hold the weights — it is a trap for
  microbenchmarks, a tool for KV.** hipEngine ROOFLINE
  gfx1151: a 35B-A3B Q4_K_M token streams ~1.6 GB of weights
  against a 32 MiB MALL; a 4–13 MB weight buffer looped
  in-place reports 400–820 GB/s (above the ~256 GB/s DRAM
  peak) because it lives in MALL. Any tezllm kernel bandwidth
  claim must cycle a pool >2× MALL (≥64 MB) or it measures
  cache, not DRAM. The silicon-atlas probe confirms the
  mechanism: cached 16 MiB reads run ~987 GB/s at 98.8% MALL
  hit; the same buffer with `__builtin_nontemporal_load`
  drops to 0.5% hit / ~216 GB/s DRAM. **Methodology rule for
  §5 work: pool-size check before believing any GB/s number.**
- **Non-temporal weight loads: +14% in isolation, flat e2e —
  already a dead end in the field, do not re-litigate.**
  hipEngine measured `__builtin_nontemporal_load` (no
  L2/MALL allocation) at +14–16% cold-DRAM bandwidth at
  rows==1, bit-identical — then wired into the real decode
  dispatch: e2e 18.17 → 18.3 ms/token, flat-to-worse,
  because interleaved decode already leaves some dense
  weights MALL-resident. At rows>1 it regresses to 0.68×
  (rows reuse the same weight via cache). gufo's PR #1431
  (DLC expert reads, keep prefetched weights in MALL) is
  the opposite, MoE-specific bet. **Verdict: reject
  blanket non-temporal for tezllm decode; the only
  cache-hint idea worth an A/B is `dlc`-only (not `slc`)
  on single-row weight reads, and only after the
  pool-size methodology check.** tezllm's T-030 readahead
  was the side-stream version of this and measured
  negative — same family, same verdict.
- **What actually uses the cache: row amortization.**
  Reading each weight once and applying it to many rows in
  registers (block verification B+1 rows/pass, MTP chaining,
  multi-row GEMM §3.7) is the reliable MALL/cache win — it
  is a dataflow change, not a hint. Scalar `s_prefetch_data`
  lookahead (2 wavefronts) is reported in Go prototypes but
  with no e2e HIP evidence; rank it below the dataflow
  ideas and only as a micro-experiment inside an MMVQ
  kernel that already passes the pool-size check.

---

## 4. Ranked applicability table

Ranked by expected value for T-037 first (single-stream Qwen3-4B
decode, then prefill), then by serving value. Impact is decode
unless marked prefill/serving. “In WIP” = already in the uncommitted
tree — the work is A/B and default-flip, not invention.

| # | Idea | Impact (decode / prefill) | Confidence | Effort | Risk | tezllm target | Status |
|---|---|---|---|---|---|---|---|
| 1 | DPP `row_xmask`/`v_permlanex16` MMVQ reductions → default-on, with VGPR/LDS resource audit of all MMVQ kernels | +2–4% decode (T-037 stretch) | High (independently measured, §3.1) | S | Low (bit-identical pairing) | `crates/hip/kernels/tezllm_kernels.hip` `mmvq_dpp_*`, `mmvq_bfly2`; `crates/hip/build.rs` resource check | **In WIP** (`use_dpp`, `TEZLLM_T037_GROUP_SPEC`) |
| 2 | Fuse `quantize_x8` into producer norm / fused QK front-end | +2–8% decode (fewer launches: 2→1 per MMVQ GEMV) | High (llama.cpp merged, bit-exact, §3.5) | M | Med (scale-math parity) | `quantize_x8_mmvq_kernel` → `rmsnorm`/`qk_norm_rope_cache_kernel` | New |
| 3 | Native scale-folded FP16 WMMA GEMM reading Q4_K/Q6_K/Q8_0 directly | Prefill +9–13% (kernel +8–32%); ~0 decode | Med-High (gufo measured, §3.3) | L | High (WMMA numerics, VGPR) | New kernel in `tezllm_kernels.hip`; replaces `gemm_*_fast_kernel` at M≥32 | New |
| 4 | Raise prefill chunk M=8 → 32–128, shape-gated GEMM tuning | Prefill ~2–3× at long prompts; prerequisite for #3 | Med-High (§3.3, §3.7) | M | Med (occupancy cliffs) | `crates/core/src/engine.rs` `step_batch`, Qwen4 `forward_batch` | New (partial: chunk=8 exists) |
| 5 | WMMA + GQA-packed split-K decode attention (preserve split counts) | Long-context decode +10–32%; ~0 at depth <128 | High at depth ≥4k, Low at bench depth (§3.4) | M | Med (under-occupancy if splits wrong) | `attn_partial_kernel` + `attn_combine_kernel` | New |
| 6 | Multi-row (M=2–8) verification GEMVs for MTP (one weight read, many draft rows) | Decode +5–15% on MTP-friendly prompts; genre-gated | Med (§3.7, §3.8) | M | Med (correctness per slot) | `gemm_*_fast_kernel<B>` decode path; Qwen4 `engine.rs` MTP loop | New |
| 7 | Continuous batching + prefix-checkpoint cache (RAM/disk tiers) | Serving aggregate 2–4×; single-stream ~0 | High (vLLM/gufo, §3.7, §1.3) | L | High (scheduler, KV paging) | `crates/server` (replace `Arc<Mutex<Engine>>`); `crates/core/src/kv_cache.rs` | New (T-014 open) |
| 8 | Row-pitch padding (+64/+128 B) + `dlc`-only A/B on single-row MMVQ reads | 0–5% decode (shape-specific, §3.10) | Low-Med (gufo field numbers, untested here) | S | Low (flag-gated) | `tezllm_kernels.hip` MMVQ load paths | New |
| 9 | Q8_0 quantized KV | Long-context decode ~+5% (halves fp16 KV traffic) | Med (§3.4) | M | Med (dequant ALU) | `crates/core/src/kv_cache.rs`, `attn_*` kernels | New |
| 10 | Q3_K / IQ4_NL decode kernels | Decode +30–40% *if* bandwidth-bound, quality hit | Low-Med (§3.9) | S–M | Med-High (quality) | New `gemv_*_q3k` kernels | New |
| 11 | Wave64 batched Q4 (separate TU) | Decode +1.6% batched | Med (§3.1) | M (build split first) | Med | Split `tezllm_kernels.hip` | New |
| 12 | hipBLASLt W4A16 (foreign layout) | Prefill only, if #3 stalls | Low (§3.3) | L | High (layout, fidelity) | `crates/hip/build.rs` + load-time repack | Investigate-only |

*Not ranked (rejected, §6): HIP graphs for decode, persistent
whole-layer kernels, blanket non-temporal loads, FP8/NVFP4, INT8
WMMA for prefill, paged KV alone, RMSNorm+QKV one-launch,
full DFlash without a drafter file, QKV gate/up fusion without
#2 changing launch economics.*

## 5. Top solid ideas (5–8)

Ordered as a work plan: 1–2 close T-037, 3–4 fix prefill, 5–6 are
the next decode gains, 7 is the serving jump, 8 is cheap insurance.
Every idea states its acceptance test against `docs/PERF-BASELINE.md`
(best config `--gemv-mmvq --fuse-qk --head-screen`, greedy
references in §3 of that file). No idea below re-proposes a
do-not-retry task.

### 1. Finish the DPP MMVQ work in flight (decode, S) — do first

The uncommitted WIP already implements DPP `row_xmask` +
`v_permlanex16` butterfly reductions (`mmvq_dpp_x16/x8/x4/x2/x1`,
`mmvq_bfly2`, `use_dpp`, `TEZLLM_T037_GROUP_SPEC`) in
`crates/hip/kernels/tezllm_kernels.hip`. The remaining work is
measurement, not invention: A/B `use_dpp` on/off across the
PERF-BASELINE §3 greedy references and the §4 best-config runs,
require bit-identical greedy outputs (the xor pairing is
order-preserving, §3.1), then flip the flag default-on only if
the gain is reproducible (≥+2% decode, T-037's bar). In parallel,
add gufo's resource-audit pattern (`tools/ci/check-kernel-resources.py`):
parse hipcc resource usage for every MMVQ kernel and fail the
build on a VGPR cliff crossing (96/120/144/192/240) or silent
scratch spill. This is the only idea that is both already
implemented and independently corroborated (halo-box: −53%
GDN kernel, PP2048 +9–11%).

### 2. Fuse activation quantize into the producer norm (decode, M)

Delete the separate `quantize_x8` launch per MMVQ GEMV (2 kernels
per MMVQ GEMV, 4 for the QKV triple, PERF-BASELINE §5.2) by writing
q8_1 rows directly from `rmsnorm`/`rmsnorm_add` or the fused QK
front-end (`qk_norm_rope_cache_kernel`, T-025). llama.cpp PR
#34122 proves the pattern is bit-exact and worth +2–8% decode
(145→48 launches/token on their models). Acceptance: identical
greedy token streams on all PERF-BASELINE §3 references, then
A/B on the best config. This also changes the launch economics
that made T-026 (gate/up fusion) neutral — revisit that only
after this lands.

### 3. Native scale-folded FP16 WMMA prefill GEMM (prefill, L)

Write a WMMA GEMM that reads Q4_K/Q6_K/Q8_0 weights directly and
folds block scales into FP16 B weights, accumulating straight
into `acc` (gufo `wmma-and-prefill.md`: +8–32% kernel, +9–13%
prefill; INT8 WMMA is *not* faster on RDNA 3.5). Do **not** call
hipBLASLt: it needs dequantised FP16/BF16 weights (memory +
upload every prefill unless cached), and hipBLASLt W4A16 needs a
foreign GPTQ/AWQ layout (§3.3). This is only viable after idea 4
raises the chunk size above the WMMA crossover (M≥32–128; at
M=8 the sudot4 kernels win). Gate on the greedy references and
on a ≥64 MB weight-pool bandwidth check (§3.10 methodology).

### 4. Raise prefill chunk size and shape-gate the GEMM (prefill, M)

`step_batch` / `forward_batch` chunk at M=8 (padded) with a fixed
staging width per dtype. Sweep M=16/32/64/128 with per-shape
tile/VGPR tuning (llama.cpp PR #21344: MoE +27–30% with
`mmq_x 128→48`, dense −4–7% — gate on shape class, don't
global-tune). This alone should multiply long-prompt prefill
tok/s several-fold and is the prerequisite for idea 3. Acceptance:
prefill tok/s at 512/2048-token prompts vs PERF-BASELINE §4,
with decode unchanged.

### 5. WMMA + GQA-packed split-K decode attention (long context, M)

Rewrite `attn_partial_kernel`/`attn_combine_kernel` to read KV
once per query-head group (GQA-packed) with WMMA inner loops,
preserving the dynamic split-K counts (T-031). vLLM's
`ROCM_RDNA_ATTN` does exactly this on gfx1151 (decode 7.15× over
Triton, median 87% of roofline); gufo's GQA shared-KV blocks cut
KV traffic 16× on GQA-16. Expect ~zero at bench depths (<128)
and +10–32% at depth ≥4k. The known trap is under-occupancy
(8 blocks on 40 CUs regressed decode 24.5→21.2 tok/s in the
field) — split counts are the fix, not fusion alone. Acceptance:
long-context greedy references at 4k/8k depth, split-count sweep
recorded.

### 6. Multi-row verification for MTP (decode, M, genre-gated)

Verify MTP's draft tokens in one batched forward (M=2–8 rows,
one weight read per row set — §3.1 multi-row weight sharing)
instead of serially. This makes tezllm's existing Qwen4 MTP
(§2.1, currently slower than plain decode) at least not-slower,
and is the only speculative idea implementable without a
trained drafter. Genre-gate it (code wins, prose can lose,
§3.8) and require token-parity vs plain decode on the greedy
references. Full DFlash/DMTP stays conditional on a published
Qwen3-4B drafter file — do not train one for T-037.

### 7. Continuous batching + prefix-checkpoint cache (serving, L)

Replace `crates/server`'s `Arc<Mutex<Engine>>` serialisation with
a continuous-batching scheduler (decode-prioritised, chunked
prefill into a token budget, vLLM V1 pattern §3.7), and add
gufo-style prefix checkpoints (RAM + disk tiers, deepest exact
prefix restore, §1.3) so repeated prompts skip prefill. Aggregate
throughput 2–4×, single-stream unchanged. This is T-014 and the
largest remaining lever — but it is a serving project, not a
T-037 one; sequence it after ideas 1–4. Paged KV becomes
necessary only here (with the scheduler), not before.

### 8. Cheap A/Bs: row-pitch padding and `dlc`-only hints (decode, S)

Two flag-gated experiments inside the existing MMVQ kernels:
(a) row-pitch padding (+64/+128 B on gathered rows, gufo
`memory-and-mall.md`: +69–97% on specific gathers, ~2% at 2k
tokens — measure, don't assume); (b) `dlc`-only (not `slc`)
cache modifier on single-row weight reads (§3.10: `slc` bypasses
GL2 and MALL; `dlc` alone keeps GL2 reuse). Both need the
≥64 MB pool-size check before any GB/s claim is believed.
Expected 0–5%; do these only after ideas 1–2, in spare cycles.

## 6. Rejected hype / not applicable

Each rejection has a reason; “revisit” only where new conditions
would genuinely change the answer.

| Rejected | Reason |
|---|---|
| HIP graphs for decode | **Measured neutral on this tree** (T-016: host enqueues ahead). Independent: graphs keep a ~2.75 µs/kernel dispatch floor (§3.6), llama.cpp keeps RDNA 3.5 graphs off by default. Revisit only for a thin drafter loop that does not exist yet. |
| Persistent whole-layer GEMV | **Measured neutral/slower** (T-028). Field evidence: persistent kernel 4% slower than a graph; grid-sync barrier ≈ dispatch cost it replaces (§3.6). |
| Blanket non-temporal weight loads | **Measured flat e2e** (+14% cold-DRAM in isolation, 18.17→18.3 ms/token wired in, §3.10); 0.68× at rows>1. tezllm's T-030 readahead was the side-stream version — also negative. Only `dlc`-only single-row A/B survives, as idea 8. |
| K-split MMVQ, 2-warp Q4_K, descriptor MMVQ group | **Measured neutral/negative** (T-019, T-027, T-026). Do not re-propose without idea 2 changing launch economics. |
| FP8 / NVFP4 weights | **Wrong hardware assumption.** No FP8/FP4 tensor units on gfx1151; FP8 is 1 byte/param vs Q4_K_M's ~0.5, so it is slower than the format it replaces (§3.9). |
| INT8 WMMA for prefill | **No 2× on RDNA 3.5.** INT8 WMMA peak = FP16 WMMA peak (59.39 TOPS/TFLOPS); per-block F32 scale FMAs cap real throughput below scale-folded FP16 WMMA (§3.3, §3.9). |
| hipBLASLt / rocBLAS as prefill drop-in | **Wrong format.** Needs dequantised dense weights (hipBLASLt) or a foreign GPTQ/AWQ layout (W4A16); rocBLAS proper falls back to ~4–5 TFLOPS VALU on RDNA 3.5 (§3.3). Investigate W4A16 only if idea 3 stalls. |
| Paged KV alone | **Wrong phase.** Paging pays with many concurrent sequences (vLLM); tezllm's dense per-layer KV is fine single-stream (§3.4). Build it with idea 7, not before. |
| RMSNorm+QKV in one launch (FlashNorm-style) | **Marginal.** Changes weight layout/numerics; tezllm's Q/K/V GEMVs already share one quantize launch in the best config (§3.5). Sub-step of idea 2 only. |
| Gate/up + SwiGLU in one launch | **Already tried** (T-026, neutral). Field evidence: +1.0–1.2% for the fusion alone; “not reachable via fusion/graph alone” (§3.5). Revisit only after idea 2. |
| Full DFlash / DMTP drafter | **Needs a trained drafter file** per target family (17% τ loss on mismatch, §3.8); none exists for Qwen3-4B in tezllm's GGUF set. Conditional on a published drafter; idea 6 is the implementable alternative. |
| Prompt-lookup / n-gram re-tuning | **Already tuned, roughly neutral** (T-013, T-023; gufo min-match 12 greedy / 24 sampled matches current settings, §3.8). Not a new idea. |
| Wave64 as a global flag | **Build constraint.** `-mwavefrontsize64` flips every kernel in a TU; tezllm compiles one monolithic file (§3.1). Rank 11 — only with a TU split, for +1.6% batched. |
| “Vulkan is faster” | **Out of scope.** Vulkan moves fast as a reference for kernel shapes (§3.2), but this task is HIP-only; no tezllm target runs on Vulkan. |
| MALL-resident weight caching | **Impossible at model scale.** 32 MiB MALL vs ~2.4 GB (Qwen3-4B) / ~1.6 GB-per-token (Qwen4) weight streams (§3.10). Row amortization (ideas 4, 6) is the real cache win. |

## 7. Sources

Only sources actually consulted. Local gufo paths are in the
clone at `/home/u/git/gufo` (remote `https://github.com/gufo-org/gufo.git`,
version 0.45.0, HEAD `79e01bbc`); web URLs as returned by websearch
2026-12-30. No invented citations.

**Local — gufo clone**

- `README.md` (identity, model table, principles)
- `docs/cache.md`, `docs/speculative.md`, `docs/benchmarks.md`,
  `docs/reference-projects.md`, `docs/internal/performance.md`
- `docs/models/qwen4-35b-a3b.md` (Q4/Q8, DFlash2/MTP, tok/s)
- `.agents/skills/optimize-kernel/SKILL.md` and
  `tricks/{gemv-and-decode,wmma-and-prefill,attention-and-indexer,memory-and-mall,moe-and-recurrent,speculative-serving-tp,rdna35-hardware,numerics-and-measurement}.md`
- `tools/ci/check-kernel-resources.py` (referenced pattern)

**Local — tezllm**

- `docs/PERF-BASELINE.md`, `docs/TASKS.md`, `docs/COMPLETED-00000.md`,
  `docs/BENCHMARKS.md`, `README.md`
- `crates/hip/kernels/tezllm_kernels.hip`, `crates/hip/src/lib.rs`,
  `crates/hip/build.rs`, `crates/core/src/engine.rs`,
  `crates/core/src/qwen4/{forward,engine}.rs`,
  `crates/core/src/kv_cache.rs`, `crates/server/src/*`

**Web — gufo / RDNA 3.5 kernel tricks**

- https://github.com/gufo-org/gufo
- https://gufo.blog/
- https://github.com/gufo-org/gufo/blob/main/.agents/skills/optimize-kernel/tricks/wmma-and-prefill.md
- https://github.com/gufo-org/gufo/blob/main/.agents/skills/optimize-kernel/tricks/rdna35-hardware.md
- https://github.com/gufo-org/gufo/pull/1431 (MALL/DLC expert reads)
- https://github.com/ashhart/TensorFold/pull/1667 (DPP reductions)
- https://github.com/ggml-org/llama.cpp/pull/21344 (gfx1151 MMQ tile tuning)
- https://github.com/ggml-org/llama.cpp/pull/27233 (Strix Halo ROCm/HIP)
- https://github.com/ggml-org/llama.cpp/pull/34122 (fused RMSNorm quantize)
- https://github.com/ggml-org/llama.cpp/pull/32224 (few-row MMQ WMMA)
- https://github.com/ggml-org/llama.cpp/pull/84 (via AMD-Ecosystem/llama.cpp, vec_dot + x4 layout)

**Web — libraries, attention, batching**

- https://rocm.blogs.amd.com/software-tools-optimization/rdna-fp16-gemm/README.html (hipBLASLt on gfx1151)
- https://github.com/vllm-project/vllm/pull/63383 (`ROCM_RDNA_ATTN`, gfx1151)
- https://github.com/vllm-project/vllm/pull/67344 (16-token KV blocks, +16–52%)
- https://docs.vllm.ai/en/v0.15.1/configuration/optimization/ (chunked prefill)
- https://arxiv.org/abs/2309.06180 (PagedAttention / vLLM)
- https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/ROOFLINE-gfx1151.md (peaks, MALL, non-temporal)
- https://github.com/scientist42-lab/strix-halo-silicon-atlas (MALL hit rates, `dlc` vs `slc`)

**Web — speculative decoding, quantization, launch overhead**

- http://hipfire.dev/docs/dflash/ (genre-conditional τ, gfx1151 table)
- https://arxiv.org/abs/2611.37561 (DMTP: MTP + DFlash)
- https://arxiv.org/abs/2602.06036 (DFlash)
- https://arxiv.org/abs/2601.11580 (speculative decoding survey)
- https://github.com/leonyurko/vllm-fp8-strix-halo-kernel-support (FP8 on gfx1151, no FP8 units)
- https://github.com/ROCm/rocm-systems/issues/15922 (per-kernel dispatch floor, graphs)
- https://arxiv.org/abs/2612.13120 (small-M GEMM memory-bound, vla-hip)

*Gaps / failures: no websearch retry was needed beyond the one
simpler-query retry rule; every section above cites at least one
source actually returned. Claims marked “gufo local” rest on the
clone files, not on the web versions of the same pages.*