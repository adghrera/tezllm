# tezllm performance research 2 — fresh survey, post T-037..T-041

> **Research only. No code edits, no commit.** Written incrementally
> (header first, sections filled as evidence arrives) so partial work
> survives a provider failure. This is a *fresh* survey, not a rewrite
> of `docs/PERF-RESEARCH.md`; where that file already covered a topic
> it is cited, and only genuinely new evidence is added here.
>
> **Current state to beat (HEAD `6037bb1`, 2027-01-01):**
> Qwen3-4B Q4_K_M, gfx1151 Radeon 8060S (40 CU, ~120 GiB unified),
> best config `--device gpu --gemv-mmvq --fuse-qk --head-screen`:
> decode **~57–60 tok/s** (DPP MMVQ default-on, +2.9% mean, T-037);
> prefill `--prefill-gemm` chunk 32 + FP16 WMMA default-on
> (**+51% @512, +41% @2048**, T-038/T-039: ~214 / ~185 tok/s).
> Forward is 99.9% of decode time; effective decode bandwidth
> ~140–143 GB/s vs ~240–250 GB/s roofline (PERF-BASELINE §6).
>
> **Already tried — do NOT re-propose as new:**
> DPP MMVQ (+2.9%, default-on); fuse-quantize into producer norm
> (−1.1%, reverted, T-037 §2 — 8-warp fused kernel vs 80-warp
> standalone; T-043 retries with ~80 warps); prefill chunk 32
> (+4.6% @2048, default); FP16 WMMA prefill (+51%/+41%, default-on,
> T-039); WMMA GQA attention (neutral, one greedy flip, reverted,
> T-040); MTP multi-row verification (2× slower, reverted, T-041).
> Do-not-retry: T-016 HIP graphs, T-019, T-026–T-028, T-030.
> Rejected in PERF-RESEARCH §6: FP8, blanket non-temporal, paged KV
> alone, persistent kernels, INT8 WMMA for prefill, hipBLASLt as a
> GGUF drop-in, RMSNorm+QKV one-launch, full DFlash without a
> drafter file.
>
> **Open tasks this feeds:** T-042 (continuous batching +
> prefix-checkpoint cache, P4/Medium) and T-043 (cheap MMVQ A/Bs,
> quantize retry with ~80 warps, kernel resource audit, P4/Low).
>
> **Evidence standard:** primary sources preferred (llama.cpp,
> ROCm docs/blog, vLLM, SGLang, papers, GitHub PRs/issues).
> Every claim is tagged **[gfx1151-proven]** (measured on RDNA 3.5 /
> gfx11xx), **[AMD-other]** (other AMD arch), **[NVIDIA-only]**
> (no AMD evidence found — do not assume transfer), or **[theory]**
> (paper / no implementation measured). One websearch at a time.

## Contents

1. [Applicability audit — current tree](#1-applicability-audit--current-tree)
2. [ROCm / RDNA4 (gfx11xx) what changed since late 2024–2025](#2-rocm--rdna4-gfx11xx-what-changed-since-late-20242025)
3. [Speculative decoding beyond MTP](#3-speculative-decoding-beyond-mtp)
4. [KV cache: compression, eviction, prefix caching](#4-kv-cache-compression-eviction-prefix-caching)
5. [Serving: continuous batching / chunked prefill / radix prefix cache (T-042)](#5-serving-continuous-batching--chunked-prefill--radix-prefix-cache-t-042)
6. [Other decode / prefill ideas: fusion, launch reduction, host, sampling, tokenizer](#6-other-decode--prefill-ideas-fusion-launch-reduction-host-sampling-tokenizer)
7. [Ranked table](#7-ranked-table)
8. [Top 6–8 NEW solid ideas](#8-top-68-new-solid-ideas)
9. [Explicitly rejected, with reasons](#9-explicitly-rejected-with-reasons)
10. [Sources](#10-sources)

---

## 1. Applicability audit — current tree

From `git log` (HEAD `6037bb1`), `docs/PERF-RESULTS.md` §1–§7, and
grep of `crates/hip/kernels/tezllm_kernels.hip`, `crates/hip/src/lib.rs`,
`crates/core/src/engine.rs` (2027-01-01). Only the deltas vs
PERF-RESEARCH §2 matter here.

| Area | Current state | Consequence for new ideas |
|---|---|---|
| Decode GEMV | MMVQ (sudot4 `v_dot4_i32_i8`) + DPP `mmvq_dpp_*`/`mmvq_bfly2`, **default-on** (kill switch `TEZLLM_T037_DPP=0`). VGPR 69–78, 0 scratch on all MMVQ kernels (PERF-RESULTS §1 audit). `quantize_x8` still a **separate launch** per GEMV (fuse attempt reverted, §2). | Any decode idea must beat DPP-on, not shfl. Fuse-quantize retry is T-043(b) only, with ~80 warps — not a new idea. |
| Prefill GEMM | **FP16 WMMA `gemm_wmma_kernel<MODE>` default-on** (`TEZLLM_PREFILL_WMMA`), one wave32 per 16×16 tile, `__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`, direct Q4_K/Q6_K/Q8_0/Q5_K/IQ4_NL dequant via `wmma_b_frag`, scale-folded. Chunk default **32** (`TEZLLM_PREFILL_CHUNK`, token-tiled warp GEMM fallback). gfx1201: **scalar fallback** (no wave32 WMMA builtin there). | PERF-RESEARCH §5 idea 3 (native WMMA prefill) is **done** — do not re-propose. Remaining prefill headroom is tile/occupancy/chunk tuning and attention, not "add WMMA". |
| Attention | Split-K `attn_partial_kernel` + `attn_combine_kernel`, dynamic `n_tiles` (T-031), fp16 KV opt-in (`TEZLLM_KV_FP16`). WMMA+GQA-packed version **reverted** (T-040: neutral at 3.5k prompt, one greedy flip, split-fp16 slower). | PERF-RESEARCH §5 idea 5 is **tried and failed on this tree** — a new attention idea needs a genuinely different mechanism (e.g. quantized KV, different numerics), not a WMMA retry. |
| Speculative | Qwen3 n-gram + prompt-lookup (roughly neutral); Qwen4 MTP flag-gated, slower than plain. Multi-row verification **reverted** (T-041: 2× slower — MoE expert GEMVs are per-row, `forward_batch` shares ~nothing). | Draft-model-free methods (§3) that avoid a second full forward are the only speculative shape not already failed. |
| Serving | `crates/server`: `Arc<Mutex<Engine>>`, serialised. Chat: suffix re-prefill only. No continuous batching, no checkpoint tiers. | T-042 is exactly this gap; §5 scopes it. |
| Build | `hipcc -O3 --offload-arch=gfx1151,gfx1201`, one monolithic `tezllm_kernels.hip`. No resource-audit CI (T-043(c)). | Wave64 / per-kernel flags still need a TU split first. |

*Audit complete. §2–§6 below are fresh evidence; §7–§9 synthesise.*

## 2. ROCm / RDNA4 (gfx11xx) what changed since late 2024–2025

*In progress — one search at a time.*

### 2.1 RDNA4 (gfx1200/gfx1201) WMMA is wave64, not wave32

- AMD ROCm Optimization Guide, "RDNA4 dense WMMA builtins"
  (`rocm-handbook.amd.com/.../rdna4-dense-wmma-builtins.html`):
  `WmmaRdna4F16Policy`/`WmmaRdna4F16TrPolicy` require
  `gfx1200`/`gfx1201`, guarded by `#if defined(__gfx1200__) ||
  defined(__gfx1201__)`. **[AMD-other]** — this is the RDNA4 path,
  distinct from tezllm's gfx1151 wave32 WMMA builtin
  (`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`).
- hipfire "RDNA & WMMA" (`hipfire.dev/learn/rdna-wmma`): RDNA4
  keeps the wave32 WMMA shape / 16×16×16 tile **and** adds FP8
  inputs; gfx1201 has 1536 VGPRs per SIMD. **[AMD-other]** —
  corroborates that FP8 WMMA exists on RDNA4 but says nothing
  about gfx1151 (RDNA 3.5), where PERF-RESEARCH §3.9 already
  established there is no FP8 tensor path. Do not transfer RDNA4
  FP8 claims to gfx1151.
- GPUOpen "WMMA guide for AMD RDNA 4 GPUs — part 1"
  (`gpuopen.com/learn/wmma-guide-amd-rdna-4-gpus-part-1/`): GEMM
  fusion on RDNA4. **[AMD-other]**

*Implication so far:* tezllm builds for both `gfx1151` and
`gfx1201` from one file; its WMMA kernel already falls back to
scalar on gfx1201 (T-039). A real RDNA4 WMMA path would need the
wave64 builtins / separate TU — relevant only if tezllm targets
RDNA4 hardware, not the 8060S baseline. Rank low for T-042/T-043.

### 2.2 llama.cpp on gfx1151 (the oracle, 2026)

- ROCm docs, "llama.cpp inference on ROCm"
  (`rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/llamacpp.html`):
  the canonical setup for consumer/APU ROCm. **[gfx1151-proven]**
  as documentation, not a speed claim.
- llama.cpp issue #34242, "wider MMVQ block for few-row mat-vec on
  RDNA3.5" (gfx1151, ROCm 10.2.0, alternating tg128 vs master):
  few-row (M>1) MMVQ is a live upstream tuning axis — directly
  relevant to verification batches (§3) and to tezllm's `gemm_*`
  B-row path. **[gfx1151-proven]** (issue reports measurements;
  no merged fix yet at search time).
- llama.cpp PR #27233 (Strix Halo ROCm/HIP, already in
  PERF-RESEARCH §3.2) plus PR #21344 MMQ tile tuning (+24–30%
  MoE prefill, dense −4–7%): shape-gating lesson already
  transferred. A 2026 community test of #21344
  (`sleepingrobots.com/dreams/pr21344-moe-kernels-strix-halo/`):
  +24% MoE prefill, but combining it with MTP regressed — tile
  changes interact with speculative paths. **[gfx1151-proven]**
- Strix-Halo forks (e.g. `ryugyosoft/prism-llama.cpp-rocm-gfx1151`,
  HF README): several RDNA3.5 paths are "slow or disabled" in
  upstream and fixed in forks. **[gfx1151-proven]** as a warning:
  upstream llama.cpp ≠ tuned oracle; tezllm comparisons must name
  the build.

### 2.3 Cache / memory: MALL, dlc/slc, unified memory

- AMD docs, Strix Halo system optimization
  (`rocm.docs.amd.com/en/docs-7.2.0/how-to/system-optimization/strixhalo.html`):
  gfx1151 memory via GPUVM per-process virtual addresses.
  **[gfx1151-proven]** (AMD primary).
- TheRock discussion #10979 (gfx1151, ROCm 10.2): `dlc` is
  hit-on-hit / no-allocate-on-miss for MALL; `hipcc` emits
  `slc dlc` for `__builtin_nontemporal_load`. **[gfx1151-proven]**
  — this refines T-043(a): a `dlc`-only hint is *not* the same as
  non-temporal; it keeps hit-on-hit MALL reuse while avoiding
  miss allocation. The distinction matters for the A/B design.
- hipEngine RDNA3 tuning guide (`shisa-ai/hipEngine`): wave32,
  2 MiB L2, 32 MiB L3/MALL, 256 GB/s LPDDR5X roof, ~221 GB/s
  optimistic. **[gfx1151-proven]** — consistent with
  PERF-BASELINE §6 (~240–250 roofline, tezllm at 140–143).
- `Cold-Serve-Labs/optifer` `amd_rdna35_uma.md`: gfx1151 = 40 CU /
  20 WGP, wave32 native, 64 KiB LDS/WGP. **[gfx1151-proven]**
  (secondary, consistent with `rocminfo` in PERF-BASELINE §1).
- A new gfx1151 engine (`BrickPhilosopher/agnos-mythic`) claims
  242 GB/s BF16 GEMV on gfx1151 — **[gfx1151-proven]** as a claim
  by its author (unverified here; BF16 dense, not Q4_K_M, so not
  directly comparable to tezllm's 140–143 GB/s effective on
  quantized weights).

*No new MALL-resident-weight idea survives §2.3:* 32 MiB MALL vs
2.4 GB Qwen3-4B weights — the only cache win remains row
amortisation (read a weight once for many rows), already the
basis of WMMA prefill and the failed MTP multi-row attempt.

## 3. Speculative decoding beyond MTP

### 3.1 EAGLE-3 / EAGLE-3.1 — trained drafter, Instinct/NVIDIA evidence only

- AMD ROCm blog, EAGLE3 on MI350X/MI355X with AMD Quark
  (`rocm.blogs.amd.com/.../eagle3-speculative-decoding/`): vLLM
  ROCm, TP=8, `num_speculative_tokens=3`. **[AMD-other]**
  (Instinct, not gfx1151).
- AMD Quark training blog: EAGLE3.1 drafters trained from
  scratch on MI350X; SPEED-Bench acceptance length 2.77 across
  11 domains, 1K–32K context. **[AMD-other]**
- ROCm docs, ATOM EAGLE 3.1: up to 2× acceptance length on
  long-context production workloads, 2.03× per-user. **[AMD-other]**
- Drivenets blog: unified ROCm kernel, draft-tree +78%, drafting
  time −40% on Instinct. **[AMD-other]**
- Hugging Face blog (NVIDIA): k=6, 40% acceptance, 2.4 accepted
  per step. **[NVIDIA-only]**

*Verdict:* EAGLE-3 is real and production-grade **on Instinct
with vLLM + a trained per-model drafter**. No gfx1151 evidence
found. For tezllm (single-stream, GGUF, no drafter file, no
training pipeline) it is the same rejection as DFlash in
PERF-RESEARCH §6, with one new nuance: EAGLE-3 drafters are
now routinely *published* per model on Hugging Face — if a
Qwen3-4B EAGLE-3 drafter existed in GGUF, the barrier would be
format conversion, not training. Check that before rejecting
outright (§8 idea 7 is conditional on exactly this).

### 3.2 Draft-model-free: suffix decoding, STAND, n-gram — the only new shape

- **SuffixDecoding** (NeurIPS 2025 Spotlight,
  `suffix-decoding.github.io`): up to 5.3×, 2.8× faster than
  EAGLE-2/3, 1.9× faster than model-free baselines. **[theory]**
  for the paper; implementation evidence below.
- vLLM SuffixDecoding docs + Model Runner V2 blog
  (2026-11-30, `vllm.ai/blog/2026-11-30-suffix-decoding-mrv2`):
  GPU suffix speculator, adaptive verification (per-slot
  acceptance learned online by draft source / match length /
  position, Laplace smoothing, halved every 1024 steps).
  Snowflake/Arctic Inference: 1.96×–3.12× end-to-end.
  CMU blog (OpenHands / SWE-Bench): 1.8–4.5× over vanilla,
  1.3–3× over PLD. Reddit/H100 report: 2.4× at 16 clients,
  **26% slower at 256** before adaptive verification.
  **[NVIDIA-only]** — all measured on H100-class GPUs, in
  vLLM, at concurrency. **No gfx1151 evidence found.**
- **STAND** (arXiv 2506.04708): model-free stochastic adaptive
  n-gram drafting. **[theory]** — no AMD implementation found.
- **n-gram / prompt-lookup (PLD):** `dspark-local-bench`
  (batch-size-1, consumer GPUs incl. ROCm): n-gram lookup
  "does almost nothing on these prompts (1.02×)". **[gfx1151-proven]**
  for the negative — consistent with tezllm's T-013/T-023
  neutral results. AMD's UltraQuant blog (MI355X) plans to
  sweep "drafter-free methods such as n-gram or suffix lookup"
  alongside MTP/DSpark/DFlash2 — i.e. AMD itself treats them as
  open, not settled. **[AMD-other]**

*When do draft-model-free methods win?* The evidence converges
on **repetition**: code editing, agentic loops, self-reflection,
long repeated spans (vLLM docs: "high repetition, such as
code-editing, agentic loops"). On general prose / one-shot
chat they are neutral-to-negative (1.02× n-gram; DFlash prose
τ≈1.2–1.7 in PERF-RESEARCH §3.8). tezllm's greedy references
are mostly prose — suffix decoding would need a genre/repetition
gate and a *history* (generated tokens, not just prompt) to
find matches, which PLD already does weakly.

*Applicability:* suffix decoding's GPU speculator + adaptive
verification is a *serving* design (vLLM MRV2, async
scheduling). A single-stream tezllm version would be a CPU
suffix-automaton over the generated history + verification
batch (the part T-041 showed shares little weight for MoE,
but Qwen3 dense is different — dense rows *do* share weights
in `gemm_*` B-row kernels). This is a **new, testable idea**
(§8), with the caveat that all speed numbers are NVIDIA-only
and the win is repetition-conditional.

### 3.3 DSpark / DFlash2 on gfx1151 — drafter-file methods, mixed evidence

- `juraj-jumic/dspark-local-bench` (batch-size-1, llama.cpp,
  ROCm): "DSpark is the fastest method on both backends.
  ROCm with DSpark is the fastest setup overall, at 133 tok/s,
  2.25× plain decoding" (model/prompt not fully specified in
  the excerpt). **[gfx1151-proven]** as a claim, single-user.
- Lucebox blog "ROCm beats Vulkan on Strix Halo": with a
  DSpark drafter, ROCm 41.9 tok/s at 8K, 38.0 at 123K prompt,
  28–47% faster than Vulkan on the same Strix Halo. **[gfx1151-proven]**
- `antirez/ds4` issue #597: DSpark on gfx1151 ROCm enters the
  path every cycle but **never proposes a token**
  (`proposed=0`). **[gfx1151-proven]** negative — DSpark
  correctness on ROCm is fragile, not just speed.
- `YanissAmz/strix-halo-llm-serving`: external DSpark drafter
  +54.4% (15.57→24.04 tok/s, DeepSeek-V4-Flash-Vision).
  **[gfx1151-proven]**
- `paoai-strix-engine` notes: "Speculative decoding lives at
  batch 3–8" — every method verifies several drafted tokens
  in one batch. **[gfx1151-proven]** as field experience.

*Verdict:* DSpark/DFlash2 can win on gfx1151 **when a drafter
file exists and the ROCm path actually emits drafts**. Both
conditions fail for tezllm today (no drafter GGUFs for
Qwen3-4B, and T-041 already showed multi-row verification is
not free). This is §8 idea 7, conditional — not a plan.

## 4. KV cache: compression, eviction, prefix caching

### 4.1 Quantization: KIVI (2-bit) is NVIDIA/ theory for tezllm

- KIVI (ICML 2024, arXiv 2402.02750): keys per-channel,
  values per-token, 2-bit, tuning-free; ~2.6× lower peak
  serving memory, up to 5× larger attention error in some
  configurations (paper's own caveat). **[theory]** —
  implementations are PyTorch/CUDA (KIVI repo, VeloxQuant-MLX).
  **No gfx1151 evidence found.**
- A 2026 KV-optimisation benchmark (arXiv 2607.05399) treats
  KIVI as a memory lever for *long-context serving*, not a
  single-stream decode lever. **[theory]**

*Applicability:* tezllm already has fp16 KV (`TEZLLM_KV_FP16`,
2× over fp32). Going to Q8_0 (another 2×) or KIVI 2-bit
(8× over fp16) only pays when KV traffic dominates — i.e.
long context (≥4k–8k), where PERF-BASELINE §6 already says
attention is second-order. But §4.2 shows the gfx1151 trap:
quantized KV without a native flash-attention tile kernel
falls back to a slow vector path. KIVI in tezllm would mean
writing a dequantising attention kernel — L effort, quality
risk, NVIDIA-only evidence. **Reject KIVI as a near-term
idea; keep Q8_0 KV as a conditional (§8) only if paired with
a native tile kernel.**

### 4.2 The gfx1151 quantized-KV trap (important, new)

- `justinappler/llama.cpp-strix-halo` `kv-cache.md`:
  `cache-type-k=q8_0, cache-type-v=q4_0` **collapses
  prompt-processing throughput by an order of magnitude at
  long context vs f16/f16** on Strix Halo. **[gfx1151-proven]**
- llama.cpp issue #30790 / PR #30792 (ROCm 7.2.4, gfx1151):
  with `-ctk q8_0 -ctv q8_0 -fa on`, bs=1 decode falls back
  to the vector (VEC) attention path, not the tile kernel;
  the native q8_0 FA tile kernel is **CUDA-only** (PR #30792
  title). **[gfx1151-proven]**
- Independent config guides: Q4_0 KV up to 92% slower than
  FP16 at 64K; q8_0 "only quantization worth running" on
  NVIDIA DGX Spark (2× compression, <5% speed hit). **[NVIDIA-only]**
  for the positive; the negative is cross-platform.
- Counter-example: `halo-box/strix-llama.cpp` PR #276 (QSA
  sparse attention + first-class quantized KV): ROCm q8_0
  564.7→997.9 tok/s at 32K (+76.7%), 382.8→982.9 at 64K
  (+156.8%). **[gfx1151-proven]** — but that is *sparse*
  attention (skipping most KV), not dense quantized KV. It
  proves quantized KV can win on gfx1151 **only when paired
  with a kernel that actually reads it in tiles**.

*Implication:* PERF-RESEARCH §4 idea 9 (Q8_0 KV) was ranked
"~+5% long-context". The new evidence says: without a native
tile kernel it is a **regression**, not +5%. Any tezllm Q8_0
KV work must first land a tile-kernel attention reader
(§8 idea 4), or be rejected.

### 4.3 Eviction: StreamingLLM / H2O / SnapKV — serving-scale, risky single-stream

- StreamingLLM (attention sinks), H2O (heavy-hitter oracle),
  SnapKV (positional clustering): all reduce KV memory /
  attention cost at the price of **evicting tokens that may
  be needed later**. **[theory]** / NVIDIA serving evidence;
  no gfx1151 evidence found.
- A 2025 eviction study (Qwen2.5-0.5B, perplexity + needle
  retrieval): H2O lowest PPL at every budget, but at B=1024
  retrieves 2/6 passkeys vs 4/6 for sink-aware — "it evicts
  a needle before any query has attended to it". **[theory]**
  — the failure mode is intrinsic, not implementation.
- 2026 adaptive-filtering paper (arXiv 2607.13205): H2O's
  accumulated-attention-mass ranking has structural-role
  bias; eviction is "the dominant lever for memory and
  latency in long-context inference" — for *serving*.

*Applicability:* tezllm's KV is dense, per-layer, allocated
once for `max_seq` — eviction saves nothing until `max_seq`
is the binding constraint (very long contexts, or many
concurrent sequences). For single-stream Qwen3-4B at 120 GiB
unified, KV memory is not binding at any plausible context
(KV for 32K ≈ 36 layers × 32K × 8 heads × 128 × 2 (fp16) × 2
(K+V) ≈ 4.7 GiB — small vs 120 GiB). Eviction would only buy
speed at long context, at quality risk, and needs an
attention-mass tracker tezllm does not have. **Reject for
single-stream; revisit only inside T-042 continuous batching,
where KV *is* the shared scarce resource.**

### 4.4 Prefix caching (single-stream)

Distinct from §5's serving radix cache: for one sequence,
prefix caching = "don't re-prefill what you already
generated". tezllm chat already re-prefills only the suffix
of the same session (PERF-RESEARCH §2.1). The remaining
single-stream win is **prompt-side**: if a new prompt shares
a long prefix with a previous one (system prompt, few-shot
block), restore the KV for the shared prefix instead of
re-prefilling. Gufo's checkpoint design (RAM+disk tiers,
deepest exact prefix, content-addressed) is the reference
(§5.2). For a hand-written engine this is *simpler* than a
radix tree: one cached KV snapshot per prompt hash, one
`max_seq` buffer. Quality risk: none (exact token match).
Cost: one extra KV buffer (~5 GiB at 32K fp16) — affordable
on 120 GiB. **This is a genuinely new, cheap idea (§8).**

## 5. Serving: continuous batching / chunked prefill / radix prefix cache (T-042)

### 5.1 What vLLM V1 actually does (primary sources)

- vLLM V1 blog (2025-01-27, `vllm.ai/blog/2025-01-27-v1-alpha-release`):
  chunked prefill seamlessly, fixed token budget, scheduler
  decides how many tokens per step. **[theory]** for the
  design; the implementation is the evidence.
- Red Hat / vLLM V1 summary: "removes the traditional
  distinction between prefill and decode phases by treating
  prompt tokens and generated tokens uniformly". Scheduler
  runs once per decode iteration, not per request.
- vLLM scheduler docs: decode-prioritised — "schedule as
  many decoding [requests] … then fill remaining budget
  with prefill". `max_num_batched_tokens` is the budget.
- "Inside vLLM" (2025-09-05): chunked prefill via
  `long_prefill_token_threshold`; anatomy of the scheduler.
- 2026 scheduler write-ups converge on one invariant:
  each step, hand out tokens so computed count catches up
  with known count; a request inside its prompt is
  prefilling, past it is decoding — the scheduler does not
  care which. **[theory]**

*For T-042 this is the spec, not inspiration:* a minimal
scheduler needs (1) one token budget per forward,
(2) decode-first ordering, (3) prefill chunks capped by the
remaining budget, (4) per-request state = computed vs known
token count. tezllm's WMMA prefill already handles chunk 32
well; chunked prefill into a budget is a *scheduling* change
on top of `step_batch`, not a kernel change. The hard part
is not the scheduler — it is the KV layout (§5.3).

### 5.2 Radix-tree prefix cache: SGLang vs vLLM APC

- SGLang RadixAttention: radix (compressed prefix) tree,
  edges hold multi-token spans, mapped to physical KV slots;
  LRU eviction; `match_prefix` finds the longest cached
  prefix, only the divergent suffix is prefilled. Reported
  >90% hit rates in favourable workloads (late 2025). KVFlow
  (arXiv 2507.07400): hierarchical radix approaches up to
  1.83× over baseline. **[NVIDIA-only]** for the speed
  numbers (SGLang's evidence base is NVIDIA); the *data
  structure* is hardware-agnostic. **[theory]** for transfer.
- vLLM Automatic Prefix Caching: logical KV blocks hashed by
  content (every token before the block), global hash table
  to physical blocks, refcounts, LRU evict at refcount 0.
  Only the longest run of *full* blocks at the prompt start
  is reused; a one-token difference recomputes. **[theory]**
  (design docs); vLLM runs on ROCm, but no gfx1151-specific
  APC speed numbers were found.

*Which shape fits tezllm?* A radix tree buys sharing across
*diverging* prefixes (shared system prompt + different
questions). A hash table buys sharing only at block
boundaries from position 0. For T-042's minimal scheduler,
the radix tree is the better long-term shape but the
larger build; the hash-table / single-snapshot version
(§4.4) is the S-effort stepping stone. Either way, the
cache is only worth building *after* continuous batching
exists — a prefix cache for one request at a time is §4.4,
not §5.

### 5.3 The real T-042 cost: KV layout, not scheduling

tezllm's KV is dense per-layer `[n_layer, max_seq, n_kv,
head_dim]` for **one** sequence. Continuous batching needs
either (a) one dense KV per concurrent sequence (simple,
memory = n_seq × max_seq — fine for 2–4 sequences on
120 GiB, bad for 32), or (b) a paged/blocked pool shared
across sequences (vLLM/SGLang shape, L effort, the reason
PERF-RESEARCH §6 rejected "paged KV alone" — it is only
justified *here*, with the scheduler). **Recommendation:**
T-042 should start with (a) — per-sequence dense KV, decode-
prioritised budget scheduler, chunked prefill via existing
WMMA `step_batch` — and prove aggregate throughput 2×+
before any page table. The multi-row GEMV problem (§3.2:
"speculative decoding lives at batch 3–8") is the same
problem in a different guise: batching pays only if weights
are read once for many rows, which tezllm's `gemm_*` B-row
kernels already do for prefill but not for decode.

*Caution:* field reports of HIP multi-slot output silently
corrupted while tok/s looks good (PERF-RESEARCH §3.7).
T-042 acceptance must check per-slot token identity, not
just aggregate tok/s.

## 6. Other decode / prefill ideas: fusion, launch reduction, host, sampling, tokenizer

### 6.1 Host-side: pinned staging + batched small copies (new, S)

- A llama.cpp RDNA field report (issue #434): small
  host↔device copies cost 40–70 µs each; a copy kernel
  through a pinned alias gives +9% decode. Measured:
  16 KiB D2H into pinned host memory 20.6 µs vs pageable
  31.9 µs; 16 copies batched into pinned slots behind one
  sync = 5.0 µs each. **[gfx1151-proven]** (author's
  Strix Halo measurements, Windows HIP — transferable
  mechanism, not a library feature).
- llama.cpp PR #25863: avoid direct ROCm host compute on
  integrated GPUs; pinned buffers remain available.
  **[gfx1151-proven]** (guard, not a speed feature).
- tezllm today: 8 B `[token, pos]` blocking `hipMemcpy`
  per `step()` (PERF-BASELINE §5.4), 1 sync + D2H per
  token. The 8 B copy is already negligible; the *pattern*
  (blocking copy + sync drain) is what costs. **New idea:**
  pin the scalar staging buffer and batch the per-token
  H2D into the next launch's stream (async, no blocking),
  keeping the single sync only for the D2H. Expected gain
  is small (host is not 99.9% — forward is), but it is
  S-effort and composes with §6.2. Do not expect +9%:
  that report's baseline had many small copies per token,
  tezllm has one.

### 6.2 Sampling on device: top-k straight from logits (new, M, sampled decoding only)

- unsloth/llama.cpp PR #588: keep small-decode logits rows
  on device, read only top-k back — avoids the full-vocab
  D2H + host wait ("70 µs per cycle on PCIe 5 x16, several
  times more on PCIe 4 / x8"). **[theory]** for HIP
  transfer (unsloth's numbers are PCIe; tezllm is unified
  memory, so the D2H cost is lower — but the *sync* cost
  is identical).
- llama.cpp PR #32458: skip `llama_token_data` conversion
  when top_k is first — "save quite a bit of overhead per
  token". **[theory]**
- ROCm/hip-ep releases: TopK with K>256 now sorts on GPU
  (Qwen3.8-27B, gfx1151). **[gfx1151-proven]** for MoE
  routing top-k, not for lm_head sampling.
- tezllm: greedy already uses the screened head (32,792 B
  D2H vs 607,744 B full head — 18.5× less, PERF-BASELINE
  §5.4) and sampling is 0.00 ms/tok in the greedy baseline.
  **So this idea only matters for non-greedy sampling**
  (temperature/top-k/top-p), where host sort dominates.
  A device top-k kernel + small D2H would make sampled
  decoding as cheap as greedy. Ranked below decode-kernel
  work because it does not move the greedy baseline at all.

### 6.3 Fusion: what is left after T-037–T-041

- Fuse-quantize into producer norm: **tried, reverted**
  (−1.1%). T-043(b) retries with ~80 warps. Not new.
- Gate/up + SwiGLU: tried (T-026, neutral). Not new.
- ROCm/hip-ep (gfx1151): fused RMSNorm / SwiGLU / GQA flash
  decode / dp4a GEMV for Qwen3.8-27B. **[gfx1151-proven]**
  — but tezllm already fuses rmsnorm_add, swiglu_multi,
  fused QK front-end, hc_mix_fused (Qwen4). The remaining
  fusion surface on gfx1151 evidence is MoE expert fusion
  (gate+up+down in one grouped kernel) — Qwen4-only, and
  T-041 showed per-row expert routing breaks batching.
  Rank: Qwen4-only, M, conditional on a grouped-expert
  kernel that shares weights across rows (§5.3).
- **No new fusion idea for dense Qwen3 decode survives:**
  the launches left are weight GEMVs, which fuse only by
  changing dataflow (persistent — rejected, T-028).

### 6.4 Prefill: WMMA tile tuning, not new WMMA

WMMA prefill is landed (T-039). Remaining prefill levers
from the evidence: (a) tile size / LDS staging sweep for
`gemm_wmma_kernel` (16×16 wave32 tile is the RDNA3
minimum; larger tiles need multiple WMMA accumulators —
VGPR cliff risk, cf. T-038 B=16/32 spill concern);
(b) chunk >32 for WMMA (T-038 showed flat 32–128 for
sudot4, but WMMA crossover may differ — unmeasured);
(c) flash-attention for prefill (see §9: rejected —
T-040's decode attention WMMA was neutral, prefill FA
needs the same tile-kernel work). All are tuning, not new
mechanisms. Ranked in §7 as one M-effort sweep.

### 6.5 Tokenizer: serving-only, not decode

- BlockBPE (arXiv 2507.11941): parallel GPU BPE,
  replaces CPU regex pre-tokenisation. **[theory]** /
  GPU evidence is not gfx1151-specific.
- fastokens / Gigatoken: Rust BPE, 9.1× / up to 989× vs
  Hugging Face tokenizers, 24.53 GB/s with parallelism.
  **[theory]** for tezllm's Qwen split regex — tezllm's
  tokenizer is already hand-rolled Rust (NFC → added-token
  split → Qwen split regex → merge, AGENTS.md), and
  encode is per-prompt, not per-token (PERF-BASELINE §5.4).
- **Verdict:** tokenizer work only matters for TTFT under
  concurrent load (T-042). Single-stream, tokenization is
  <1% of wall time. Reject as a standalone idea; revisit
  only if T-042's scheduler makes encode the bottleneck.

## 7. Ranked table

Ranked by expected value for the *next* work after
T-037–T-041, single-stream Qwen3-4B first, then Qwen4 /
serving. "New" = not in PERF-RESEARCH §5 and not tried in
T-037–T-041. Impact is decode unless marked prefill /
serving / sampled.

| # | Idea | Impact | Confidence | Effort | Risk | tezllm target | Status |
|---|---|---|---|---|---|---|---|
| 1 | Single-snapshot prefix-KV restore (exact token match, one extra KV buffer) | Prefill: shared prefix skipped entirely (e.g. 1.5k-token system prompt ≈ 1.5k tokens saved); decode 0 | High (exact match, §4.4) | S | Low | `crates/core/src/kv_cache.rs`, chat session in `crates/core/src/engine.rs` | **New** |
| 2 | Suffix decoding, single-stream: CPU suffix-automaton over generated history + dense verification batch, repetition-gated | Decode: up to 2–5× on repetitive/code/agentic text (NVIDIA evidence); ~0–negative on prose | Med-Low (NVIDIA-only, §3.2) | M | Med (genre gate, per-slot parity) | `crates/core/src/engine.rs` `step_batch` / `gemm_*` B-row; new speculator module | **New** |
| 3 | Pinned staging + async batched small H2D (drop blocking `hipMemcpy` per step) | Decode 0–2% (host not the bottleneck, §6.1) | Med | S | Low | `crates/hip/src/lib.rs` `memcpy_h2d` / scalar upload | **New** |
| 4 | Device top-k sampling (keep logits on device, D2H only top-k) | Sampled decode: removes full-vocab D2H + host sort; greedy 0 | High (for sampled, §6.2) | M | Low-Med | `crates/core/src/sampler.rs`, `hs_*` kernels in `tezllm_kernels.hip` | **New** |
| 5 | WMMA prefill tile/chunk sweep (larger tiles, chunk 32→64/128 for WMMA only) | Prefill +5–15% if a larger tile fits VGPR budget (§6.4) | Med | M | Med (VGPR cliffs) | `gemm_wmma_kernel` in `tezllm_kernels.hip`; `TEZLLM_PREFILL_CHUNK` | **New** (tuning of landed WMMA) |
| 6 | Tile-kernel attention reader for Q8_0 KV (native, not VEC fallback) | Long-context decode: enables Q8_0 KV (2× over fp16); ~0 at <128 depth | Med (gfx1151 trap, §4.2) | L | High | `attn_partial_kernel` + `crates/core/src/kv_cache.rs` | **New** (prerequisite for Q8_0 KV) |
| 7 | Published-drafter speculative (DSpark/DFlash2/EAGLE-3) — **check existence first** | Decode: 1.5–2.25× on gfx1151 *if* a Qwen3-4B GGUF drafter exists and emits drafts (§3.3) | Med (conditional) | L | High (format, fragility) | New drafter loader + verification batch | **Conditional** |
| 8 | Qwen4 grouped MoE expert fusion (gate+up+down, one grouped kernel, weight-shared rows) | Qwen4 decode: unknown, likely +5–15% if rows share weights (§6.3) | Low-Med | M–L | Med-High | `crates/core/src/qwen4/*`, MoE GEMV kernels | **New** (Qwen4 only) |
| 9 | T-042 phased: decode-prioritised budget scheduler, per-sequence dense KV (no page table) | Serving aggregate 2–4×; single-stream 0 (§5.3) | High (vLLM V1 pattern) | L | High (scheduler, parity) | `crates/server`, `crates/core/src/engine.rs` | Planned (T-042) — new *phasing*, not new idea |
| 10 | T-042 phase 2: radix-tree prefix cache (multi-sequence) | Serving: shared prefixes across requests, up to 1.83× (§5.2) | Med (NVIDIA evidence) | L | High | `crates/core/src/kv_cache.rs` | Planned (T-042) |
| 11 | T-043(a/b/c) as written: dlc-only A/B, ~80-warp quantize retry, resource audit | Decode 0–3% (§2.3, PERF-RESULTS §2) | Low-Med | S–M | Low | MMVQ kernels, `crates/hip/build.rs` | Planned (T-043) |

*Not ranked (rejected, §9): KIVI 2-bit KV, eviction
single-stream, Q4_0 KV, FP8/NVFP4 (incl. RDNA4 transfer),
NPU prefill, tokenizer standalone, wave64 global flag,
hipBLASLt W4A16, persistent kernels, HIP graphs for decode,
prefill flash attention, MALL-resident weights.*

## 8. Top 6–8 NEW solid ideas

Ordered as a work plan. Each states its acceptance test
against `docs/PERF-BASELINE.md` / `docs/PERF-RESULTS.md`
(best config, greedy references, alternating A/B).

### 1. Single-snapshot prefix-KV restore (prefill, S) — do first

Cache one KV snapshot (fp16, `max_seq` buffer) keyed by
the exact token sequence of a prompt prefix. On a new
prompt, restore the deepest cached prefix that matches
token-for-token and prefill only the suffix. Gufo's
checkpoint design proves the shape; for one sequence it
needs no radix tree, no refcounts, no page table — one
hash → one buffer. Acceptance: byte-identical greedy
output vs full prefill on all 5 PERF-BASELINE §3
references with a shared 1.5k-token prefix; prefill
tok/s on the suffix only. This is the cheapest prefill
win available and it is exact — no quality risk.

### 2. Suffix decoding, single-stream (decode, M, repetition-gated)

A CPU suffix-automaton (or suffix array) over the
*generated* history (not just the prompt, unlike PLD),
proposing draft continuations that a dense verification
batch (`gemm_*` B-row, chunk 32 WMMA where applicable)
checks in one forward. Gate on repetition: auto-on for
code / agentic / repeated spans, off for one-shot prose
(the 1.02× n-gram and DFlash prose results, §3.2). This
is the only speculative shape that needs no drafter file
and no second model — and the only one whose failure mode
(T-041's MoE per-row experts) does not apply to dense
Qwen3. Acceptance: token-parity vs plain decode on all
greedy references, then alternating A/B on a repetitive
corpus (code editing, repeated boilerplate) and a prose
corpus — require a win on the first, no regression on
the second. **All speed evidence is NVIDIA-only; treat
this as an experiment, not a promise.**

### 3. Pinned staging + async small copies (decode, S)

Pin the `[token, pos]` scalar staging buffer, make the
H2D async on the launch stream, and remove the blocking
`hipMemcpy` from the per-step path (§6.1). Keep the one
sync+D2H per token for sampling. Acceptance: greedy
byte-identical, decode A/B ≥+1% or revert (T-043 gate).
Expected gain is small — this is hygiene, not a lever.

### 4. Device top-k sampling (sampled decode, M)

Keep lm_head logits on device; a HIP kernel computes
top-k / top-p and D2Hs only the candidate set (reusing
the screened-head `hs_*` machinery). Removes the
607,744 B full-vocab D2H + host sort for sampled
decoding (§6.2). Acceptance: sampled token streams
statistically identical (same seed, same distribution
checks) vs host sampling; sampled decode tok/s within
2% of greedy. Greedy baseline unchanged — this idea
only matters for non-greedy users.

### 5. WMMA prefill tile/chunk sweep (prefill, M)

Sweep `gemm_wmma_kernel` tile sizes (16×16 → 32×16,
16×32, 32×32 with multiple WMMA accumulators) and WMMA
chunk 32→64/128, measuring VGPR/scratch per tile
(T-043(c) audit as guardrail). T-038's flat chunk sweep
was for sudot4; WMMA's crossover may sit higher.
Acceptance: prefill tok/s at 512/2048 vs T-039's
214/185 tok/s, decode unchanged, greedy byte-identical.
Bounded: if no tile beats 16×16, keep it and close.

### 6. Tile-kernel Q8_0 KV (long-context decode, L, conditional)

Only if long-context decode (≥4k) is a goal: write a
native tile-kernel attention reader that dequantises
Q8_0 KV in tiles, halving fp16 KV traffic (§4.2). Do
**not** flip `cache-type` flags first — on gfx1151 that
is a regression via the VEC fallback. Acceptance:
long-context greedy at 4k/8k byte-identical vs fp16 KV,
decode A/B at depth ≥4k. Until this lands, Q8_0 KV is
rejected (§9).

### 7. Published-drafter speculative — check existence first (decode, L, conditional)

Search Hugging Face / llama.cpp for a Qwen3-4B DSpark /
DFlash2 / EAGLE-3 drafter in GGUF. If none exists, stop —
do not train one. If one exists, load it flag-gated,
genre-gate it (code on, prose off), and require
token-parity + alternating A/B vs plain decode on gfx1151
(the ds4 issue #597 "never proposes" failure must be
ruled out by draft-count stats, not assumed away).
Acceptance: ≥+15% on code, no regression on prose.

### 8. Qwen4 grouped MoE expert fusion (Qwen4 decode, M–L)

Fuse gate+up+down for the top-8 experts into one grouped
kernel that reads each expert weight once for all rows
in the batch (§6.3, §5.3). T-041 showed per-row routing
breaks naive batching; a grouped kernel that sorts rows
by expert first is the fix. Qwen4-only; do not let it
block Qwen3 work. Acceptance: Qwen4 greedy byte-identical
vs T-035 refs, decode A/B vs plain Qwen4.

## 9. Explicitly rejected, with reasons

| Rejected | Reason |
|---|---|
| KIVI 2-bit KV | NVIDIA/PyTorch evidence only; dequantising attention kernel is L effort + quality risk; KV memory is not binding single-stream at 120 GiB (§4.1). |
| KV eviction (StreamingLLM/H2O/SnapKV) single-stream | Evicts needles before they are attended (2/6 vs 4/6 passkeys, §4.3); saves nothing until `max_seq` binds. Revisit only inside T-042. |
| Q4_0 / Q8_0 KV by flag flip | **gfx1151-proven regression**: order-of-magnitude prefill collapse, VEC fallback (§4.2). Needs idea 6 first. |
| FP8 / NVFP4 (incl. RDNA4 FP8 WMMA) | No FP8 tensor path on gfx1151; RDNA4 FP8 WMMA does not transfer (§2.1). FP8 is 1 byte/param vs Q4_K_M ~0.5. |
| NPU (XDNA2) prefill | Different hardware path (gufo-laguna +28% prefill); tezllm is HIP-only. Out of scope. |
| Tokenizer / GPU BPE standalone | Per-prompt, <1% single-stream (§6.5). Only matters under T-042 load. |
| Wave64 as global flag | `-mwavefrontsize64` flips every kernel in a TU; monolithic `tezllm_kernels.hip` (§2.1). TU split first for +1.6% batched. |
| hipBLASLt W4A16 / rocBLAS | Foreign GPTQ/AWQ layout, dequant cost; WMMA prefill already landed natively (T-039). |
| Persistent kernels / HIP graphs (decode) | T-028 / T-016 measured neutral/slower; dispatch floor ~2.75 µs/kernel (§6, PERF-RESEARCH §3.6). |
| Prefill flash attention | T-040 decode WMMA attention was neutral + one greedy flip; prefill FA needs the same tile-kernel work, L/high-risk. |
| MALL-resident weights | 32 MiB MALL vs 2.4 GB weights (§2.3). Row amortisation is the only cache win. |
| EAGLE-3 / DSpark unconditionally | Trained drafter required; Instinct/NVIDIA evidence only for EAGLE-3; gfx1151 DSpark can emit zero drafts (§3.1, §3.3). Conditional on idea 7's existence check. |
| n-gram / PLD re-tuning | 1.02× on batch-1 consumer GPUs (§3.2); T-013/T-023 already neutral. Suffix decoding (idea 2) is the distinct successor. |
| Paged KV alone | Wrong phase; justified only with T-042 scheduler (§5.3). |
| Blanket non-temporal loads | Flat e2e (+14% isolated, 18.17→18.3 ms/token wired in, PERF-RESEARCH §3.10). Only `dlc`-only A/B survives, as T-043(a). |

## 10. Sources

Only sources actually consulted (one websearch at a time,
2027-01-01). Tagged in the text as **[gfx1151-proven]**,
**[AMD-other]**, **[NVIDIA-only]**, or **[theory]**.

**Local — tezllm**

- `docs/PERF-BASELINE.md`, `docs/PERF-RESEARCH.md`,
  `docs/PERF-RESULTS.md` (T-037–T-041), `docs/TASKS.md`
  (T-042, T-043), `AGENTS.md`
- `crates/hip/kernels/tezllm_kernels.hip` (WMMA, MMVQ),
  `crates/hip/src/lib.rs`, `crates/core/src/engine.rs`
  (grep 2027-01-01, HEAD `6037bb1`)

**Web — ROCm / RDNA4 / gfx1151**

- https://rocm-handbook.amd.com/projects/amd-rocm-optimization-guide/en/latest/compiler-builtins/rdna/rdna4-dense-wmma-builtins.html
- https://hipfire.dev/learn/rdna-wmma
- https://gpuopen.com/learn/wmma-guide-amd-rdna-4-gpus-part-1/
- https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/inference/llamacpp.html
- https://github.com/ggml-org/llama.cpp/issues/34242
- https://github.com/ggml-org/llama.cpp/pull/27233
- https://sleepingrobots.com/dreams/pr21344-moe-kernels-strix-halo/
- https://huggingface.co/ryugyosoft/prism-llama.cpp-rocm-gfx1151
- https://rocm.docs.amd.com/en/docs-7.2.0/how-to/system-optimization/strixhalo.html
- https://github.com/ROCm/TheRock/discussions/10979
- https://github.com/shisa-ai/hipEngine/blob/main/docs/RDNA3-TUNING-GUIDE.md
- https://github.com/Cold-Serve-Labs/optifer/blob/main/hardware/amd_rdna35_uma.md
- https://github.com/BrickPhilosopher/agnos-mythic

**Web — speculative decoding**

- https://rocm.blogs.amd.com/artificial-intelligence/eagle3-speculative-decoding/README.html
- https://rocm.blogs.amd.com/artificial-intelligence/eagle3-training/README.html
- https://rocm.docs.amd.com/projects/atom/en/latest/eagle3_speculative_decoding.html
- https://drivenets.com/blog/faster-speculative-decoding-on-amd-instinct-gpus/
- https://suffix-decoding.github.io/
- https://vllm.ai/blog/2026-11-30-suffix-decoding-mrv2
- https://docs.vllm.ai/en/latest/features/speculative_decoding/suffix/
- https://www.snowflake.com/en/blog/engineering/suffixdecoding-arctic-inference-vllm/
- https://arxiv.org/html/2506.04708v1 (STAND)
- https://github.com/juraj-jumic/dspark-local-bench
- https://lucebox.com/blog/rocm-beats-vulkan-strix-halo
- https://github.com/antirez/ds4/issues/597
- https://github.com/YanissAmz/strix-halo-llm-serving
- https://github.com/guevae2/paoai-strix-engine

**Web — KV cache**

- https://arxiv.org/abs/2402.02750 (KIVI)
- https://github.com/jy-yuan/KIVI
- https://arxiv.org/html/2607.05399v1 (KV benchmark)
- https://arxiv.org/html/2607.13205v1 (adaptive eviction)
- https://github.com/justinappler/llama.cpp-strix-halo/blob/master/strix-halo/kv-cache.md
- https://github.com/ggml-org/llama.cpp/issues/30790
- https://github.com/ggml-org/llama.cpp/pull/30792
- https://github.com/halo-box/strix-llama.cpp/pull/276

**Web — serving**

- https://vllm.ai/blog/2025-01-27-v1-alpha-release
- https://vllm.ai/blog/2025-09-05-anatomy-of-vllm
- https://docs.vllm.ai/en/latest/features/speculative_decoding/suffix/
- https://docs.vllm.ai/en/latest/design/prefix_caching/
- https://github.com/sgl-project/sglang/issues/7736

**Web — host / sampling / tokenizer / fusion**

- https://github.com/ggml-org/llama.cpp/issues/434 (pinned copies)
- https://github.com/ggml-org/llama.cpp/pull/25863
- https://github.com/unslothai/llama.cpp/pull/588 (device top-k)
- https://github.com/ggml-org/llama.cpp/pull/32458
- https://arxiv.org/html/2507.11941v1 (BlockBPE)
- https://github.com/ROCm/hip-ep/releases

*Gaps: no gfx1151 evidence was found for EAGLE-3, suffix
decoding, KIVI, or KV eviction — these are marked
[NVIDIA-only] / [AMD-other] / [theory] above, not assumed
to transfer. DSpark gfx1151 numbers are single-author
claims, cross-checked against the ds4 zero-draft failure.*