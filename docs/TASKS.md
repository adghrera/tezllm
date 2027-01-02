# tezllm — Task Tracker

Pending tasks and future work for **tezllm**.

**How this file works.** Each task is a block with a stable ID (`T-nnn`, never reused), a
**priority** (High / Medium / Low), the date it was **added**, a one-line **summary**, and a
detailed **description**. Tasks are grouped by priority, highest first. When a task is finished,
**move its block out of this file** into the active `docs/COMPLETED-nnnnn.md` archive (adding a
`Completed:` date). The first archive is `COMPLETED-00000.md`; each holds up to ~30 tasks, then you
roll to the next number. The full rules and the agent workflow live in
[`AGENTS.md`](../AGENTS.md).

Unless told otherwise, work the highest-priority incomplete task first.

---

## Medium priority

### T-008 · Glimmer 1.5 vision support

- **Priority:** Medium
- **Phase:** P2 (vision)
- **Added:** 2026-12-26
- **Summary:** Add image+text (multimodal) input for Glimmer 1.5.
- **Description:** Implement the P2 vision milestone: a vision encoder, image preprocessing, and
  multimodal prompt handling through the forward pass and chat template. Requires extending the
  config/weights layers for the vision tower and the chat renderer for image tokens.

### T-009 · Qwen4-35B support + multi-part validation

- **Priority:** Medium
- **Phase:** P3 (Qwen4)
- **Added:** 2026-12-26
- **Summary:** Support Qwen4-35B and validate the split-model loading path end to end.
- **Description:** Implement the P3 milestone: load and run Qwen4-35B (split across two GGUF parts)
  and validate tensor offset resolution, memory layout, and generation at scale. Check the model
  against a reference at the gates. The 24.7 GB + 11.5 GB parts are already downloaded under
  `models/`.
- **Note (2026-12-26):** *Multi-part validation done; model support remaining.* Added
  `crates/gguf/tests/multi_part.rs`: a synthetic two-part GGUF test that verifies part assignment,
  per-part data-section offsets (exact bytes, catches offset/`data_start` mix-ups), and metadata
  merging — CI-friendly (no model needed). Probed the real parts: part 1 has 911 tensors, part 2
  has one 20.48B-element `per_layer_token_embd.weight` (dtype 20). Latent bug found: dtype 20 is
  mapped to IQ4_NL with `block_size=256`/`block_bytes=18`, but the part-2 tensor needs
  `block_size=32` (~4.5 bpw), so its size is underestimated 8×. Full support still requires a
  `qwen4exp` forward pass (41 blocks, 256-expert MoE w/ 8 active, SSM layers, sparse-attention
  indexer, hyper-connections, nextn, PLE) — a new model family, out of scope for this run.
- **Note (2026-12-26, kernel campaign):** *Foundations landed; full port plan below.* Done this
  run: IQ4_NL block-size fix verified end-to-end (total tensor bytes 24.12 → **33.74 GiB ≈ file
  size**; all 912 tensors addressable, zero size errors — `9f7788e`); refcpu IQ4_NL + Q5_K
  dequant added and verified by hand-computed unit tests + real-data sanity on the actual file
  (`eaa9fe9`, `crates/core/examples/qwen4_dequant_check`) — the quant layer now covers every
  dtype Qwen4 uses; full 912-tensor architecture mapped; **llama.cpp CPU oracle established**
  (26.2 tok/s gen, greedy reference continuation) — the ROCm build compiles/runs but does not
  offload to this iGPU (0% GPU use; llama.cpp APU gap), so CPU is the correctness reference.
  Feasibility: ~1.8 GB active weights/token ⇒ 100 tok/s needs ~170–180 GB/s effective vs the
  240–246 GB/s measured roofline ⇒ **physically plausible** with the port + remaining kernel work.

  **Port plan (phased; each phase lands with tests + oracle comparison before the next):**

  - **A. Config + weights.** Parse `qwen4exp` hparams (block_count 41, embedding_length 2048,
    head_count 16 / kv 2, key/value_length 256, rope dim 64 freq 1e7 + 4 dimension_sections
    → M-RoPE, expert_count 256 / used 8 / ffn 512, shared_ffn 512, ssm inner 4096 / state 128 /
    groups 16 / time_step_rank 32 / conv_kernel 4, hyper_connection count 4 / low_rank 256,
    indexer head_count 4 / key_length 128 / top_k 2048, ple.layers 1 / ngram 3, nextn 1,
    vocab 248320). Handle 3-D expert tensors `[256, rows, cols]` and the per-block tensor map.
  - **B. SSM layers (30 of 41).** Gated-delta linear attention: conv1d(k=4) → dt projection
    (rank 32) → beta/alpha gating → recurrent state update per head (head_k_dim = head_v_dim =
    128; 16 K-groups, 32 V-heads; state [K,V] per head kept in VRAM, per-layer) → output norm +
    out-proj to 2048. New kernels: depthwise conv1d, SSM scan (stateful, the novel piece).
  - **C. Full-attn layers (11 of 41, interval 4).** Lightning indexer: `index_k_proj`/`index_q_proj`
    (head_count 4, key_length 128), pooled-K block cache, top-k 2048 selection, masked MHA over
    the selected subset. New kernels: indexer scoring + top-k; reuse the existing attention kernel
    with a selection mask. M-RoPE (4 position sections).
  - **D. Hyperconnections.** 4×2048 residual streams; per-layer low-rank (256) mixing projections;
    SSM layers' `attn_qkv_gate` [12288,2048] Q8_0 provides the gating. Mostly GEMV + elementwise.
  - **E. MoE.** Router → top-8 of 256 experts (Q4_K gate/up + Q5_K down) + shared Q8_0 expert.
    New kernel: grouped/expert-dispatch GEMV (gather selected experts, scatter-add outputs).
    IQ4_NL + Q5_K GPU GEMV kernels needed (dequant exists in refcpu only).
  - **F. PLE.** 11.5 GiB IQ4_NL `per_layer_token_embd` table (160,003,584 × 128), ngram-3 conv;
    feeds the per-layer input. IQ4_NL GEMV/lookup kernel needed.
  - **G. MTP (optional, last).** `nextn.*` 1-predict-layer head (eh_proj, hnorm/enorm); skippable
    for first correct generation.
  - **H. Validation.** Per-component vs llama.cpp oracle (CPU build), then E2E greedy comparison
    on "The capital of France is"; tolerance gate 2e-3 rel; E2E smoke stability.

  **Remaining kernel work (prereqs, partly done by T-011 campaign):** IQ4_NL/Q5_K GPU GEMV
  (dequant landed in refcpu), conv1d, SSM scan, indexer top-k, MoE dispatch, hyperconn mixing;
  then fused launches + HIP graphs to reach ~100 tok/s (feasibility: see BENCHMARKS.md).
  Estimated multi-day effort; the GGUF + quant + oracle foundations are in place.
- **Note (2026-12-27):** *Port foundation advanced — Phase A config + ingest done, Qwen4 quant
  kernel path complete; forward pass (B–H) remains.* Three verified additions this run:
  1. **`Qwen4Config`** (`crates/core/src/qwen4_config.rs`, `332dd4f`): parses the full
     `qwen4exp.*` hyperparameter set (41 layers — 11 full-attn at `[3,7,…,39,40]` + 30 SSM, gated
     attention with a 2× q-projection, 256-expert MoE, SSM/hyperconn/indexer/PLE/MTP dims, M-RoPE,
     vocab 248320). Validated on the real model (ignored unit test + `qwen4_probe` example).
  2. **Full weight ingest** (`crates/core/examples/qwen4_load.rs`, `436d4b3`): uploads **all 912
     tensors** to the device and checks every size is exact — **33.740 GiB resident, 0
     mismatches**; `per_layer_token_embd` == 11,520,258,048 B. Completes the "memory layout at
     scale" + offset-resolution half of T-009 for every tensor; the whole model fits the device
     (120 GiB). Also mapped IQ4_NL/Q5_K in the production `hip_dtype`.
  3. **IQ4_NL + Q5_K GPU GEMV/embed kernels** (`tezllm_kernels.hip`, `3000100`): the two dtypes
     that existed only in refcpu are now in the GPU kernels (`dequant_at` ⇒ gemv + embed; IQ4_NL
     lattice in a `__constant__` table; Q5_K mirrors refcpu, bit-exact vs ggml
     `get_scale_min_k4`). Verified 3 ways: synthetic tolerance test (both dtypes), real-data
     refcpu sanity, and a **direct real-file GPU-vs-refcpu GEMV** (`qwen4_dequant_check`:
     token_embd IQ4_NL worst rel err 2.83e-7, ffn_down_exps Q5_K 3.28e-7). The Qwen4 quant path
     (dequant + GEMV + embed) is now complete for every dtype the model uses.

  **Status vs the port plan:** Phase A is half-done — config ✓, weight ingest ✓, but the
  per-layer `Qwen4Weights` layout (3-D expert tensors `[256,rows,cols]`, per-block tensor map) is
  still needed. The IQ4_NL/Q5_K kernel prereq for Phase E (MoE) and F (PLE) is done. Remaining:
  Phase A weights layout, then B–H (the forward pass: SSM scan, lightning indexer, hyperconn,
  MoE dispatch, PLE, MTP, oracle validation) — the multi-day core. 74 workspace tests + 4/4
  `tezllm-hip --ignored` + the qwen4 config ignored test all pass; everything pushed to `main`.
- **Note (2026-12-27, part 2):** *CPU reference forward pass COMPLETE and oracle-validated;
  engine integration + GPU port remain.* `crates/core/src/qwen4/{weights,forward}.rs` implement
  the full trunk (40 layers; `nextn` MTP layer 40 skipped): embedding → 4-stream hyperconn
  residual, PLE n-gram injection (layer 1), hyperconn mixing, gated-delta SSM (conv1d k=4,
  dt-rank-32, 128×128 per-head state), full attention (shared-weight per-head RMS-norm, NEOX
  RoPE dim 64 θ=1e7, GQA 16/2, per-head sigmoid gate), MoE (top-8/256 softmax router,
  clamped-sum weights, shared expert w/ sigmoid gate), head mixer + projection. QSA top-k
  deferred (top_k 2048 > prompt ⇒ dense). Validated against a llama.cpp oracle with 1111
  intermediate dumps (`qwen4_dump`): E2E top-1 **"Paris"** correct (logit 17.10 vs 17.32),
  `tok_embd`/`hc_init` exact, PLE ≈1.0, all residuals ≥0.995, logits cos 0.9945; **attention
  isolation ≥0.9998 all stages** (`examples/q4_attn_iso`), **MoE isolation 100% routing
  1600/1600 + ffn_out ≥0.9995** (`examples/q4_moe_iso`); greedy 14-token generation coherent
  with KV/SSM/PLE state carry-over (`examples/q4_generate`). Worst E2E dump 0.938 (`ffn_out`) =
  routing-chaos amplification of f32 noise, proven non-structural by the isolation tests. Two
  oracle artifacts found+fixed llama.cpp-side (dumper never set batch positions ⇒ RoPE was a
  no-op; `moe_topk` dump is a truncated view — compare via `moe_probs`). Harnesses:
  `examples/q4_verify.rs`. 74 workspace tests + 4/4 GPU `--ignored` pass. **Remaining:** engine
  integration (CLI/chat/server for `qwen4exp`), then the GPU port (SSM scan, conv1d, hyperconn
  ops, MoE dispatch, PLE gather, fused attention) toward 100 tok/s — see BENCHMARKS.md.

- **Note (2026-12-27, part 3):** *First end-to-end **GPU** path for Qwen4 - 13x the CPU baseline.*
   1. **GPU-vs-CPU GEMV microbenchmark** (`examples/q4_gpu_gemv`): 60-1240x on every dtype;
      Q6_K (lm_head) at 175 GB/s ~ roofline, but **Q8_0** (the model's largest per-token cost:
      `attn_qkv_gate` x 30 SSM layers ~ 800 MB/token) only ~100 GB/s - the generic kernel was
      unoptimized for it.
   2. **Q8_0 warp-per-row GEMV kernel** (`e336a1c`): 34-B blocks loaded as uint16 pairs, warp/row
      + shuffle butterfly, **3-3.8x on every Q8_0 shape** (attn_qkv_gate 102->388 GB/s), cos
      1.000000 vs refcpu.
   3. **Hybrid GPU forward** (`bf3f9f4`): `HostTensor` gains optional device backing
      (`gpu: Option<GpuTensor>`); `Qwen4Weights::load_gpu` uploads every matrix tensor; `gemv`/
      `gemv_rows` dispatch to the HIP kernels while all oracle-validated host logic (SSM,
      attention, hyperconn, MoE routing, PLE) is unchanged. New `hip` primitives
      `Buffer::copy_from_host` + `download_partial`. **10.7 tok/s vs 0.8 tok/s CPU (13x)**;
      decoded tokens identical to CPU, prefill top-1 #11751 "Paris" (oracle), 16-tok run
      coherent, upload 9.4 s. CPU path bit-identical (`gpu == None`); 74 tests + 4/4 GPU pass.
   **Remaining:** kill the ~1400 per-token GEMV round trips (redundant per-launch sync; batch
   GEMVs sharing an input into one launch), then move non-GEMV ops on-device - the path to the
   ~170-180 GB/s that 100 tok/s needs. Engine integration (CLI/chat) still pending.
- **Note (2026-12-27, part 4):** *Multi-GEMV batching landed — hybrid GPU 10.7 → 13.3–13.4 tok/s;
   the launch-structure chapter is closed, the on-device port is the remaining path to 100 tok/s.*
   Dropped the redundant per-launch `Device::synchronize()` in `gpu_gemv` (the next synchronous
   `hipMemcpy` already orders the kernel; ~9% win) and added a **multi-GEMV kernel**
   (`gemv_multi_warp_kernel` + `GemvMultiDesc` + a row prefix-sum) that runs several independent
   GEMV groups in one launch — the verified single-kernel fast paths (Q8_0/Q4_K/Q6_K warp-per-row)
   duplicated in, generic warp-per-row dequant for the rest. New `Qwen4Weights::gemv_batch`
   (persistent buffers, shared-x dedup, `TEZLLM_DEBUG_BATCH`-gated debug) + `forward.rs` batch every
   independent group (SSM qkvz+ba, attn q/k/v, MoE gu+downs, PLE key+value); the router, 4 hc GEMVs,
   block-out, head stay singles. **13.3–13.4 tok/s (64-tok steady, best/mean of 3)**, decode tokens
   identical to the CPU oracle, prefill top-1 "Paris". First integration faulted (HIP 700, illegal
   access): `row_cum` built as per-group counts instead of a prefix sum → the kernel's group scan ran
   away past the last group → garbage descriptors; fixed, isolated via `examples/q4_batch_probe`,
   locked in by `gemv_batch_uneven_groups_match_cpu` (reintroducing the bug reproduces the fault).
   **Bottleneck now proven structural:** 13.3 tok/s ⇒ ~24 GB/s effective (~10% of the 240 GB/s
   roofline) while an isolated Q8_0 GEMV hits 388 GB/s — the GPU idles ~85–90% of each token on
   host↔device round trips + CPU-side SSM/attention/MoE/hyperconn/PLE. **Remaining for 100 tok/s:
   the full on-device port** (SSM scan, conv1d, indexer/attn, MoE dispatch, hyperconn, PLE, HIP
   graphs) — the multi-day core; engine integration (CLI/chat) also pending. 74 workspace tests +
   7/7 `tezllm-hip --ignored` + the new regression test + 2 e2e (Qwen3-4B) all pass.
- **Note (2026-12-27, part 5):** *Decode hot-path campaign — 14.6–14.8 → **18.7–18.9 tok/s**,
   every step bit-identical; feasibility revised (100 tok/s not reachable on this box).* After
   batching, profiling (`TEZLLM_PROFILE` per-phase + `TEZLLM_PROFILE_CALLS` per-call-type,
   `14cfb0f`, plus diagnostic ignored GPU tests) located the cost: serial SSM recurrence (~4–6
   GFLOP/s) and MoE **Q5_K downs at 30–34 GB/s** (the only K-quant without a warp fast path).
   Landed: **(a)** a persistent worker pool (`crates/core/src/pool.rs` — threads created once,
   caller is worker 0, condvar + short-interval poll because pure spinning steals the APU's shared
   power budget from the GPU: 15.6 → 6.4 tok/s) running the SSM per-head L2-norm → gated-delta
   recurrence → gated RMSNorm in parallel (head-partitioned, bit-identical); ssm cpu-only 15.7 →
   6.2 ms/token; + a 25 µs GPU keep-awake heartbeat (`crates/hip/src/heartbeat.rs`) → 16.4–16.5.
   **(b)** a Q5_K warp fast path in `gemv_multi_warp_kernel` (`d2c375a`; ql at blk+48, 5th bit from
   qh, unsigned 0..31, all products fp32-exact) → MoE gemv 46 → 77 GB/s → **18.7–18.9 tok/s**.
   Also `cd82d58` (attention softmax weights once/position, 13.3 → 14.6–14.8). **Findings:** the 4
   hyperconn GEMVs/layer are a **dependency chain** (up needs lo from down_inject; attn→block→ffn
   serial) ⇒ **not batchable**; their 29 GB/s is occupancy ([260,8192] → 33 warp-blocks), fixable
   only by split-K. Measured per-token GEMV traffic is **~3.07 GB** (not the analytical ~1.8) ⇒ 100
   tok/s needs ~307 GB/s > the 240–246 GB/s roofline ⇒ **not physically reachable**; honest ceiling
   ~55–72 tok/s. **Remaining:** split-K for the occupancy-bound singles (hc, ssm_out), on-device
   non-GEMV ops (SSM conv1d/scan, attention, MoE dispatch, PLE), engine integration (CLI/chat).
   Verified: full workspace suite, 13/13 `tezllm-hip --ignored` (Q5_K fast path vs refcpu), 2/2 core
   e2e, 5×64-token decode bit-identical. See `docs/BENCHMARKS.md` "Decode hot-path campaign".

- **Note (2026-12-27, part 7):** *Performance round 2 — 18.9 → **24.1 tok/s** (64-tok greedy,
   GPU), decode text identical throughout.* Pinned staging buffers (page-locked DMA instead of
   pageable staging copies); split-K GEMV (deterministic partial+reduce, for occupancy-bound
   small-row shapes) + 2-accumulator ILP unroll of the warp kernels; device-resident SSM step
   (conv1d + L2-norm + warp-per-row gated-delta recurrence + gated RMSNorm, state on device,
   25 µs/step isolated vs 298 µs for the first row-per-thread version); device `hc_mix`
   (rmsnorm → down → lo → up → gated mean in one round trip); device-side MoE SwiGLU epilogue
   via `gemv_batch_to_device`/`gemv_batch_from_device`. Kill switches: `TEZLLM_DEV_SSM=0`,
   `TEZLLM_DEV_HC=0`, `TEZLLM_DEV_MOE=0`. **Remaining toward 50 tok/s:** per-launch host overhead
   (~15-20 µs × ~200 launches/token) is now the dominant cost — HIP graphs / a persistent
   kernel would attack it; MoE (76 GB/s) and hc (~45 GB/s) GEMV efficiency; MTP speculative
   decoding from `blk.40.nextn` (draft + batched verification, llama.cpp reports ~1.7-2x) is the
   multiplier needed to reach 50 tok/s. See `docs/BENCHMARKS.md`.

- **Note (2026-12-27, part 6):** *CLI integration landed.* `Qwen4Engine` +
  `Qwen4ChatSession` (`crates/core/src/qwen4/engine.rs`) wrap the hybrid forward with the
  standard `GenParams` sampling loop (state reset + full re-prefill per `generate` call, since
  the Qwen4 state is recurrent); the CLI detects `general.architecture == qwen4exp` and
  dispatches `run` / `--chat` / `bench` to it, with `auto` GPU→CPU fallback. Chat needed a
  Jinja fix: generation-block markers in the Qwen4 template are stripped (inner content kept)
  before minijinja parses. Verified: `--device gpu`/`auto`/`cpu` and `--chat` all answer
  coherently (~19 tok/s decode, GPU), `tezllm bench` works, Qwen3 CLI unchanged, workspace
  tests + new ignored GPU smoke test pass. **Remaining:** server integration for Qwen4,
  split-K, on-device non-GEMV ops.

- **Note (2026-12-27, part 8):** *Chat slowdown fixed.* Qwen4 chat now reuses the recurrent
  state across turns (only the new suffix is forwarded; full reset on re-encoding divergence),
  and replies are split at `</think>` into `Message::reasoning` + content so re-rendering
  reproduces the fed tokens. Prefill per turn drops from 29→233 tokens to a steady 19
  (~0.72 s). Qwen3's GPU attention was also split-K rewritten (warp-per-tile, warp-shuffle
  reductions, deterministic combine) — decode now holds 40.6 → 36.3 tok/s over five turns
  instead of 38.3 → 17.7. See `docs/BENCHMARKS.md` "Chat slowdown".

---

## Low priority

### T-011 · Kernel performance tuning + baseline benchmark

- **Priority:** Low
- **Phase:** P4 (tuning)
- **Added:** 2026-12-26
- **Summary:** Profile and optimize the HIP kernels and forward pass.
- **Description:** The P0 build is correctness-first (~6.8 tok/s decode on Qwen3-4B Q4_K_M). First
  establish a baseline benchmark (tokens/sec, prefill time, memory traffic), then attack the
  bottlenecks: GEMV occupancy, attention, and memory movement. This is the P4 milestone.
- **Note (2026-12-26):** *Baseline + profiling + first optimization done; further tuning remaining.*
  Shipped `tezllm bench` (prefill/decode tok/s + effective bandwidth, `--json`); baseline recorded
  in `docs/BENCHMARKS.md`: **GPU decode 8.0 tok/s / prefill 8.6–8.9 tok/s / ~20–22 GB/s; CPU
  0.7 / 0.8 tok/s.** Profiled the bottleneck: decode is **compute-bound on per-element
  dequantization** (~64 GFLOP/s, ~8% of the memory roofline); Q6_K (lm_head 319 MB + 36× ffn_down
  734 MB) is 29% of per-token traffic, Q4_K 71%; prefill is not fused (≈ decode tok/s).
  **Landed optimization 1** (roadmap item 1): `gemv_kernel` now caches per-256-block scale
  *products* (Q4_K `A=d·s`, `B=dmin·m`; Q6_K `P=d·sc`) in dynamic shared memory instead of
  recomputing fp16 conversions + scale bits per element — **bit-identical** (float `*` is
  left-associative), **~1.9× faster**: decode 8.0→**14.9 tok/s**, prefill 8.6→**17 tok/s**,
  ~20→**37 GB/s**. Verified: 4/4 `tezllm-hip --ignored` GPU tests (gemv vs `refcpu`, all dtypes),
  56 workspace tests, CI check, GPU+CPU generation smoke tests. **Remaining** (roadmap items 2–5
  in `docs/BENCHMARKS.md`): fused/batched prefill (biggest structural win; also T-013/T-014's
  prerequisite), flash-attention tiling, vectorized loads, GEMV reduction.
- **Note (2026-12-26, part 2):** *Vectorization + reduction campaign done; 17.1 → 45 tok/s.*
  From the 17.1 tok/s interim baseline (`fd9374b`): **opt 2** vectorized Q4_K/Q6_K loads (uint32
  = 8 values; uint16 ql/qh pairs for the 210 B-aligned Q6_K; float4/float2 activations) →
  **32.1 tok/s** (`fc4cdf6`); **opt 3** wave-shuffle block reduction (8 barriers → 1, via
  `__builtin_amdgcn_wavefrontsize()`; `wave_block_sum2` for the attention per-position loop);
  **opt 4** warp-per-row GEMV (one warp/row, 8 rows/block, no smem/barriers/setup — scales
  recomputed per lane from broadcast header loads; 32-lane shuffle butterfly) →
  **44.7–45.6 tok/s best / 109–114 GB/s effective** (raw streaming roofline measured at
  240–246 GB/s; in-sequence GEMV ~130 GB/s). Dispatch: Q4_K always warp-per-row; Q6_K warp when
  n_blocks ≤ 16 (lm_head 1.4×; ffn_down nb=38 keeps the block-per-row kernel). Dead block-per-row
  Q4_K kernel removed. All within the 2e-3 tolerance gate (~1 ulp accumulation-order differences;
  verified vs an exact double reference to ~1e-6 rel). Verified: 71 workspace tests, 4/4
  `tezllm-hip --ignored`, E2E smoke unchanged. Full numbers + analysis in `docs/BENCHMARKS.md`
  (incl. the Qwen4-35B-A3B projection: ~55–75 tok/s at current efficiency, 100+ needs the
  remaining items). **Remaining** (roadmap items 2–3, 6–7): fused/batched prefill (biggest
  structural win; also T-013/T-014's prerequisite), flash-attention tiling, fused multi-pointer
  GEMV launches (q/k/v + gate/up; the main in-sequence L2/launch-overhead win), HIP graphs.
- **Note (2026-12-26, part 3):** *Fused QKV + gate/up GEMVs landed (opt 5, roadmap item 6);
  45 → 46 tok/s.* `attn_q/k/v` and `ffn_gate/up` are same-dtype, same-cols row-major matrices —
  concatenated into one device buffer at load time (`WeightTensor::upload_concat`) and run as a
  single GEMV each (rows independent ⇒ per-row bit-identical). Launches/step **687 → 579**.
  Decode **46.0 tok/s best / 45.3 mean, peak 114.5 GB/s**; prefill-32 49.1. Verified: 75
  workspace tests, 4/4 `tezllm-hip --ignored`, E2E smoke "Paris." unchanged (`a94f21d`).
  **Remaining** (roadmap items 2–3, 7): fused/batched prefill, flash-attention tiling, HIP graphs
  (579 launches → 1 replay; the path from ~130 GB/s in-sequence to the 240 GB/s roofline).
- **Note (2026-12-27, part 4):** *Fusion regression fixed: Qwen3 GPU load restored.* The fused
  QKV/gate-up load (`upload_concat`) assumed all fused tensors share a dtype, but the actual
  Qwen3-4B Q4_K_M file has `attn_q`/`attn_k` Q4_K and `attn_v` Q6_K (gate/up happen to both be
  Q4_K). GPU load therefore failed with `cannot fuse 'blk.0.attn_v.weight': dtype/cols differ`,
  and the default `auto` silently fell back to CPU. Removed the fusion: `LayerWeights` now keeps
  `attn_q/k/v` and `ffn_gate/up` as separate uploads, each with its own GEMV into the same
  scratch offsets (rows are independent ⇒ identical results). Verified: `--device gpu` and the
  default `auto` both load on GPU and produce `The capital of France is Paris.` (bit-identical to
  CPU), full workspace tests pass, and `tezllm-hip --ignored` passes (one heartbeat timing test
  is flaky under parallel load, passes alone). Cost: 4 extra launches/layer vs the fused path;
  re-fusing only same-dtype pairs (e.g. q+k) is a possible follow-up.

### T-012 · Radeon AI PRO R9700 (gfx1201) support

- **Priority:** Low
- **Phase:** P4 (R9700)
- **Added:** 2026-12-26
- **Summary:** Build and validate on the R9700 (gfx1201).
- **Description:** Add and validate support for the Radeon AI PRO R9700. Build for `gfx1201`, run
  the kernel test suite and end-to-end generation on that hardware, and fix any arch-specific
  issues. The build already targets `gfx1151,gfx1201` by default.

### T-013 · Speculative decoding

- **Priority:** Low
- **Added:** 2026-12-26
- **Summary:** Increase throughput without changing output quality.
- **Description:** Implement speculative decoding (draft model, or n-gram/lookahead decoding) to
  speed up generation. A future optimization; requires a draft source and verification logic in
  the decode loop. Qwen4 has a built-in draft layer (`blk.40.nextn`, MTP); verification needs
  batched prefill (T-015).
- **Feature flag:** `TEZLLM_SPEC_DECODE=1` env var (plus `--draft-tokens N`); **default off**.
  Greedy verification must reproduce the non-speculative output exactly.
- **Note (2026-12-27):** *Landed (Qwen3, n-gram draft).* `draft_ngram` proposes up to 2
  tokens from repeated context suffixes; the first is checked against the incoming logits
  before any batched work, then the draft is verified with one `forward_batch_logits` GEMM
  pass (batched lm_head). Output is bit-identical to greedy (`spec_decode_matches_greedy`).
  Honest result: on Qwen3's varied greedy output, drafts rarely accept beyond the first
  token, so decode is ~47.0 vs 45.6 tok/s (96-token capital list) — a wash. The win needs a
  real draft model (Qwen4 MTP, `blk.40.nextn`) or higher-acceptance drafts; keep the flag
  off by default.

### T-015 · Batched prefill (GEMM) for Qwen3

- **Priority:** High
- **Phase:** P4 (tuning)
- **Added:** 2026-12-27
- **Summary:** Process prompt chunks as a GEMM (weight read once per chunk) instead of per-token GEMVs.
- **Description:** Prefill currently forwards the prompt one token at a time, so prefill tok/s
  tracks decode tok/s (~45–55 tok/s). A batched prefill forwards chunks of 8 tokens through
  the model with GEMM kernels (warp-per-row, B accumulators — the weight block is dequantized
  once and reused across the chunk), while attention/norm/residual stay per-token. This is the
  biggest remaining structural win and the prerequisite for batched speculative-decode
  verification (T-013) and continuous batching (T-014).
- **Feature flag:** `TEZLLM_PREFILL_GEMM=1` env var or `--prefill-gemm` CLI flag; **default
  off**. Qwen3 GPU backend only — the Qwen4 path is untouched, so disabling the flag restores
  the exact per-token behaviour on every model. Prefill chunks are padded to 8 rows (only real
  tokens write KV / run attention); correctness is checked against the per-token path.
- **Note (2026-12-27):** *Landed.* Warp-per-row GEMM kernels (Q4_K/Q6_K/Q8_0 fast paths,
  generic fallback) + `GpuBackend::step_batch` + chunked prefill in `generate_streamed`.
  Prefill 51 → 153 tok/s (128) and 49 → 145 tok/s (512); output identical to the per-token
  path. **Remaining:** larger chunks (B=16/32) and batched attention for prefill; Qwen4
  prefill still uses the per-token path.

### T-017 · fp16 KV cache

- **Priority:** Medium
- **Phase:** P4 (tuning)
- **Added:** 2026-12-27
- **Summary:** Store K/V in fp16 instead of fp32 to halve attention memory traffic.
- **Description:** Attention is the only decode cost that grows with context; Qwen3 chat decode
  still drifts 43.9 → 38.3 tok/s over 15 turns. fp16 KV halves the KV bytes read per token
  (cache write converts, attention kernels read half2), flattening long-context decode. Watch
  the per-head QK-norm/softmax precision: keep scores/accumulation in fp32.
- **Feature flag:** `TEZLLM_KV_FP16=1` env var; **default off**. All attention kernels must
  keep an fp32 path; the flag selects the cache dtype at allocation time.
- **Note (2026-12-27):** *Landed (Qwen3 only).* fp16 cache-write + fp16 split-K/block
  attention kernels (scores/accumulation in fp32); flag or `--kv-fp16` selects the dtype
  at allocation. Greedy output is identical to fp32 (`kv_fp16_matches_fp32`). Honest
  measurement: at ≤2048 tokens it is roughly neutral (prefill 46.2 vs 47.8 tok/s at 2048;
  decode 45.6 vs 44.4 at 512) — GEMV dominates until much longer contexts. The real win
  is memory: KV at ctx 8192 drops 2.4 GB → 1.2 GB.

### T-021 · Qwen4 GEMV/GEMM kernel bandwidth (unblock batched MTP)

- **Priority:** High
- **Phase:** P4 (tuning)
- **Added:** 2026-12-28
- **Summary:** Raise Qwen4 `gemv`/`gemv_multi`/`gemm` kernels from ~100–145 GB/s
  toward the 240 GB/s roofline; this is what makes batched MTP verification
  (T-020) and plain decode actually faster.
- **Description:** Profiled 2026-12-28: per-layer `forward_batch` phases run
  at only ~100–145 GB/s (block/GEMM ~103 GB/s, MoE `gemv_multi` ~60–85 GB/s),
  vs the 240 GB/s DRAM roofline. Plain decode is 34 ms/token (~90 GB/s
  effective) and the k=4 batched trunk forward is 85 ms — with drafts and
  rejection re-forwards, MTP cannot beat plain until the kernels speed up.
  The Qwen3 MMVQ work (T-019) already proved shared-memory x staging +
  `sudot4` dots reach ~190–232 GB/s on this GPU. Apply the same ideas to
  the Qwen4 kernels (`gemm_q4k/q6k/q8_0_warp_kernel`, `gemv_multi_warp_kernel`,
  generic `gemm_kernel`): stage quantized x once per block in shared memory,
  vectorized weight loads, keep the warp-per-row layout (the 1-row/block
  layout was slower on Qwen3). Cover Qwen4's dtypes (Q4_K, Q6_K, Q8_0, Q5_K,
  F16/BF16) — Q4_K/Q6_K first. A benchmark harness (async-cold, back-to-back
  launches) should compare per-shape bandwidth before/after, as with T-019.
- **Feature flag:** `TEZLLM_QWEN4_GEMM_FAST=1` env var; **default off**.
  Qwen4-only dispatch: the plain `gemv`/`gemm` paths stay untouched, so
  disabling the flag restores the exact current behaviour. Do not gate
  correctness on the flag — the fast kernels must match the reference
  (CPU `refcpu`) within GEMM rounding, verified by the existing hip tests.
- **Landed 2026-12-28 (neutral-to-negative end-to-end, kept behind the
  flag):** shared-staged `sudot4` kernels `gemm_q4k/q6k/q8_0_fast_kernel`
  (B=1/2/4/8), `gemv_multi_fast_kernel` (Q4_K/Q6_K/Q8_0, constant-vector
  bias dots), `quantize_x8_rows_kernel`, wired into `gemm_rows` (B=1
  only), `gpu_gemv`, `gemv_from_device`, `DevHc`, and `gemv_batch` with
  per-error fallback to the plain kernels. Correctness: hip tests
  `gemm_fast_matches_cpu_reference`, `gemv_multi_fast_matches_cpu_reference`,
  `gemm_fast_b_consistency`, `gemv_multi_fast_vs_gemm_fast_b1` (RMS
  error vs `refcpu`); greedy output coherent with the flag on.
  Async-cold (4-matrix rotation) bandwidth: fast wins at B=1 on several
  shapes (Q4_K 4096×2048: 198 vs 187 GB/s; Q6_K 2048×2048: 196 vs 133;
  Q8_0 512×2048: 152 vs 91) and loses at B≥2 (Q4_K 4096×2048 B=8: 61 vs
  101) and on Q6_K 2048×512 (95 vs 106). End-to-end Qwen4 decode was
  initially 27.8–28.0 tok/s with the flag vs 29.5 without.
- **Update 2026-12-28 (B≥2 GEMM tiling attempt, Q6_K lifted):** the
  Q4_K/Q6_K/Q8_0 fast GEMM kernels were rewritten with 2048-col tiles,
  no `sqsum` pass (constant-vector bias dots), dual accumulators.
  Async-cold: Q6_K 2048×2048 now wins at every B (219/128/77 vs
  125/110/45 GB/s), so `gemm_rows` uses the fast path for Q6_K at
  all B. Q4_K fast still loses at B≥2 (76 vs 98 GB/s at B=8): the
  compiled kernels are instruction-equivalent (4 `v_dot4` + 4 FMAs
  per token per superblock vs the plain kernel's 8 FMAs; x is
  L2-resident either way), so `sudot4` cannot beat the plain warp
  GEMM batched — Q4_K stays B=1-only. Q4_K B=1 now uses direct L2
  int8 loads (no staging): 218 vs 210 GB/s. MTP k=4 with the flag
  on is 19.0 tok/s vs 30.3 plain (draft forwards dominate); MTP
  stays slower than plain.
- **Update 2026-12-28 (block-cooperative staging, flag now wins):**
  `gemv_multi_fast_kernel` now stages the quantized input once per
  block when all warps share it (the common MoE/qkv case), with a
  block-uniform staging decision so inactive warps in a partial block
  stage too (a per-warp decision left part of the shared tile
  uninitialized — caught by a rows=37 debug test). Per-warp staging
  remains the fallback for mixed-input blocks, and `gemv_batch` fast
  dispatch is row-capped at 1024 rows/group. Async-cold
  `gemv_multi`: Q4_K 512×2048 87 vs 49 GB/s, Q6_K 2048×512 96 vs 48,
  Q8_0 512×2048 181 vs 75 (plain numbers vary run-to-run; large shapes
  Q4_K 4096×2048 still lose, 192 vs 221). End-to-end Qwen4 decode is
  now 30.1–30.2 tok/s with the flag vs 28.6–29.1 without (repeated
  runs). What remains: a B≥2 GEMM tiling that does not re-stage per
  token (fast still loses at B≥2), split-K for small-row shapes, and
  re-measuring T-020 MTP with the flag on.

### T-018 · Qwen4 sparse lightning-indexer attention

- **Priority:** Low
- **Phase:** P4 (tuning)
- **Added:** 2026-12-27
- **Summary:** Use the lightning indexer (top-k 2048) instead of dense attention for Qwen4.
- **Description:** The current Qwen4 forward does dense attention on all full-attention layers
  (top-k 2048 deferred, since it exceeds short prompts). Implement indexer scoring + top-k
  gather so long-context Qwen4 attention only touches the selected positions.
- **Feature flag:** `TEZLLM_QWEN4_SPARSE_ATTN=1` env var; **default off** (dense path kept).

### T-019 · MMVQ-style int8 GEMV (match llama.cpp decode)

- **Priority:** High
- **Added:** 2026-12-27
- **Summary:** Rewrite the decode GEMV as an 8-warp K-split int8 kernel to close the 47 → 71 tok/s gap vs llama.cpp on Qwen3-4B.
- **Description:** Measured diagnosis (2026-12-27): decode GEMV saturates at ~110–150 GB/s
  vs the 240 GB/s DRAM roofline regardless of dot formulation. Tried and reverted: 8-warp
  per-row float kernel (28 tok/s), sudot4 (`v_dot4_i32_i8`) with per-32 int8 activation
  quantization (42.1 vs 42.6 tok/s median — neutral), pair/unroll-4 load pipelining in the
  float Q4_K/Q6_K/Q8_0 helpers (neutral, unroll-4 spills). llama.cpp's MMVQ differs
  structurally: 1 row/block, 8 warps split K, activation pre-quantized to q8_1 (1 byte/value,
  4× less x traffic through L1/L2), `vec_dot` with the `& 0x0F0F0F0F` nibble trick and
  `dp4a` for both dot and sum, multiple superblocks in flight per thread. A proper port
  (not another tweak) is needed: quantize x once per GEMV, 8 warps/block K-split with
  shared-memory partials, sudot4 dots for Q4_K/Q6_K/Q8_0, and a benchmark harness that
  compares per-shape bandwidth against the 240 GB/s roofline before/after.
- **Feature flag:** `TEZLLM_GEMV_MMVQ=1` env var; **default off** until it beats the
  warp-per-row path on every major shape (Q4_K/Q6_K/Q8_0, large and small rows).
- **Note (2026-12-27):** *Landed for Q4_K + Q6_K* (warp-per-row, 512-thread blocks,
  shared-memory x staging, pipelined pair loop, sudot4 dots; bias via shared-memory
  byte sums; shared quantization across q/k/v and gate/up groups). Q8_0 still
  pending.
- **Update 2026-12-28 (K-split tried and reverted):** a llama.cpp-style
  K-split Q4_K kernel (1 row/block, 8 warps split K round-robin,
  shared-memory partials) measured 86–131 GB/s async-cold vs
  97–269 GB/s for the warp-per-row kernel on the same shapes. One
  row per block stages the full x for a single row of work, so the
  staging cost is amortized 16× worse than warp-per-row. Reverted
  cleanly; the warp-per-row design stands. Closing the remaining
  gap to llama.cpp (53.5 vs 71.6 tok/s) is not a GEMV-layout problem
  on this hardware — per-shape async-cold bandwidth already matches
  llama.cpp's effective ~178 GB/s.
- **Update 2026-12-28 (Q8_0 landed):** `gemv_q8_0_mmvq_kernel` (128-value
  chunks, signed int8 weights dotted directly, no bias term, no shared
  byte-sum staging), dispatched for `cols % 128 == 0` in `gemv()` and
  `gemv_mmvq_group`. Correctness verified by `gemv_mmvq_matches_cpu_reference`
  (RMS vs `refcpu`); async-cold bandwidth 212–215 GB/s on gate/down
  shapes (near the 240 roofline). The Qwen3-4B Q4_K_M file has no Q8_0
  tensors, so Qwen3 decode is unchanged (53.5 vs 46.6 tok/s with the
  flag); Q8_0 coverage matters for Q8_0 GGUF files. The remaining T-019
  item is the llama.cpp-style K-split rewrite (8 warps/block,
  shared-memory partials). Measured async-cold (back-to-back, clocks boosted): gate Q4_K 185 GB/s,
  down Q6_K 203, lm_head Q6_K 232 (roofline ~240); 96-token decode 52–55 tok/s
  with `--gemv-mmvq` vs 42–47 baseline. Short of the 60 tok/s bar: Q4_K gate/up
  caps ~190 GB/s (tried block 128–1024, quad unroll, branchless scales, shuffle
  broadcast, 2-rows-per-warp interleaved loads — all neutral/regressed); the
  remaining gap is GEMV DRAM bandwidth, not launch overhead (HIP graphs, T-016,
  are neutral). A true llama.cpp-style K-split (8 warps/block, shared-memory
  partials) remains untried but is a rewrite, not a tweak.

### T-020 · Qwen4 MTP speculative decoding (blk.40.nextn)

- **Priority:** High
- **Phase:** P4 (tuning)
- **Added:** 2026-12-28
- **Summary:** Draft with the built-in MTP block (one layer) and verify with the
  trunk, to multiply Qwen4 decode (24–26 tok/s) toward its ~55–72 tok/s ceiling.
- **Description:** The nextn block (`blk.40.*` + `nextn.eh_proj/enorm/hnorm/
  hc_head_*`) predicts the next token from the trunk's hc residual state plus
  the current token's embedding, then runs one full-attn + MoE layer. Mirror
  llama.cpp's separate-draft-context design: the draft keeps its own KV cache,
  seeded during prefill (one nextn forward per prompt token, using the trunk's
  `h_nextn`), then chains on its own `h_nextn` output. Verification forwards
  drafted tokens through the trunk and accepts the matching prefix; on a
  mismatch the trunk's argmax is the correction, and the draft cache is
  truncated to the accepted prefix and reseeded from the correction token.
  Greedy-only first (speculative acceptance is exact under greedy sampling;
  sampling needs residual-distribution handling). The draft state must never
  diverge from the main state: after every round, `state.n_tok` counts exactly
  the accepted tokens, and the chat invariant (`state_len == fed.len()`) is
  preserved.
- **Feature flag:** `TEZLLM_QWEN4_MTP=1` env var (plus `--mtp` CLI flag) and
  `--draft-tokens N` (default 4); **default off**. Qwen4-only: the nextn
  weights load only when the flag is set, and the non-spec path is untouched,
  so disabling the flag restores the exact per-token behaviour.
- **Landed (2026-12-28):** draft block (`Q4Nextn` + `forward_nextn` +
  `NextnState`), `mtp_decode` verification (shared by `generate_streamed`
  and `Qwen4ChatSession`), CLI `--mtp`. Output verified identical to plain
  greedy; acceptance 57% at k=4, 72% at k=1. **But per-token verification
  cannot beat the baseline**: it forwards every token through the trunk
  exactly once (same count as plain decode) plus ~4.7 ms draft forwards —
  decode is 18.7–25.1 tok/s vs 29.8 plain.
- **Update 2026-12-28 (draft default k=2, B=8 batch caps fixed, draft
  hc on device):** `--draft-tokens` was `Option`-less, so `--draft-tokens 2`
  was silently treated as "unset" and forced to 4. The flag is now
  `Option<usize>`; explicit values (including 2) win. Measured k sweep
  (32 tokens, fast flag on): k=1 16.1, k=2 20.3, k=3 17.5, k=4 19.0,
  k=6 12.1, k=8 10.7 tok/s vs 30.1 plain — k=2 is best (acceptance
  74% vs 57% at k=4), so the MTP default is now 2. k=8 previously
  panicked: `MAX_BATCH_GROUPS` 128 / `MAX_BATCH_Y` 131072 are exceeded
  by MoE at B=8 (144 gate/up groups, 147456 down rows); caps raised to
  256 / 262144 with strided descriptor staging in both `gemv_multi`
  kernels. Draft `hc_mix` now uses the device `DevHc` path when the
  draft norms are resident (host fallback otherwise); measured neutral
  (draft attn/ffn ~0.46/0.40 ms, head 2.3 ms dominates). MTP still
  loses to plain; the draft head GEMV (~2.3 ms of ~3.5 ms) is the
  remaining draft cost.
- **Update 2026-12-28 (MoE shapes measured):** new `gemv_multi_moe_shape_bandwidth`
  hip test (real shapes, async-cold): gate/up 18x512 Q4_K cols 2048 shared
  input plain 232 vs fast 181 GB/s; down 9x2048 Q5_K cols 512 plain 169,
  Q6_K plain 144 vs fast 111. Plain `gemv_multi` already wins every MoE
  shape; the fast path only helps small batches. Qwen4 decode is
  serialization-bound by per-layer D2H round trips (~160 syncs/token),
  not MoE kernel bandwidth, so `TEZLLM_QWEN4_GEMM_FAST` stays ~30 tok/s
  either way. Device-resident `res_hc` (hc_combine on device) is the
  structural next step.
- **Batched verification (2026-12-28):** `forward_batch` forwards k tokens
  in one pass (GEMM projections + one `gemv_batch` per MoE stage across
  positions; recurrent state stepped position-by-position), and
  `mtp_decode` verifies each draft chain with one batched pass, rolling
  back via a recurrent-state snapshot on rejection. `forward_batch`
  matches `forward_token_h` to 1e-5; MTP output is identical to plain.
  The trunk batch scales well (k=1: 40 ms, k=2: 54 ms, k=4: 85 ms,
  k=8: 116 ms — 69 tok/s at k=8), but end-to-end MTP still loses:
  17.4–19.4 tok/s vs 28.3 plain. Draft forwards (~4.3 ms each) plus
  rejection re-forwards eat the batch gain, and the Qwen4 GEMV/GEMM
  kernels run at only ~100–145 GB/s (vs the 240 GB/s roofline), so even
  a perfect-acceptance k=4 round costs 85 ms for 4 tokens. Beating plain
  needs faster Qwen4 GEMV/GEMM kernels (see T-021) — then batched
  verification should land 40–50 tok/s. Draft `eh_proj` is now one
  batched GEMM (0.68 → 0.29 ms per draft).

### T-014 · Continuous batching for serving throughput

- **Priority:** Low
- **Added:** 2026-12-26
- **Summary:** Serve many concurrent requests efficiently.
- **Description:** Implement continuous/dynamic batching in the serving layer (T-001/T-004) so many
  concurrent requests share batches, improving throughput under load. A future serving
  optimization. Needs batched prefill (T-015) to amortize weight reads across requests.
- **Feature flag:** `TEZLLM_BATCH=1` env var; **default off**. Single-request latency paths must
  be unaffected when disabled.
### T-022 · Batched prefill for Qwen4

- **Priority:** High
- **Phase:** P4 (tuning)
- **Added:** 2026-12-28
- **Summary:** Forward Qwen4 prompt/suffix chunks of 8 tokens with GEMM instead of per-token GEMVs.
- **Description:** Qwen4 prefill used the per-token path (~30 tok/s, tracking decode). Reuse
  `forward_batch` (already used for MTP verification) for prefill in `generate_streamed`,
  `generate_streamed_mtp` (draft cache still seeded per token from each batched `h_nextn`) and
  `Qwen4ChatSession` suffix forwarding. Recurrent state is stepped in position order, so results
  match per-token forwarding within GEMM rounding. Gufo reaches ~3,500 tok/s prefill with WMMA
  GEMMs; chunk 8 is the max of the current warp-per-row GEMM templates, so this is a first step.
- **Feature flag:** `TEZLLM_QWEN4_PREFILL_BATCH=1` env var or `--qwen4-prefill-batch` CLI
  flag; **default off**. Qwen4 only; disabling restores the exact per-token path.
- **Note (2026-12-28):** *Landed.* `bench` prefill 29-30 -> 50-51 tok/s at 32 and 128 tokens
  (1.7x); MTP prefill 27 -> 40 tok/s. Decode unchanged (~30 tok/s). **Remaining:** GEMM
  templates for B=16/32 (warp-per-row or WMMA) to go further.

### T-023 · Qwen4 prompt-lookup draft (gufo-style copied-text draft)

- **Priority:** High
- **Phase:** P4 (tuning)
- **Added:** 2026-12-28
- **Summary:** Draft Qwen4 decode from copies of earlier text, verified in one batched pass.
- **Description:** Gufo verifies up to 64 copied tokens per step on top of its drafter. Qwen4
  has no cheap draft: the nextn block costs ~3.5 ms per token. A prompt-lookup draft (n-gram
  suffix match against prompt + generated tokens, as in Qwen3 T-013) costs no forward at all
  and is verified with the existing `forward_batch` + snapshot/rollback machinery. Expected to
  win on repetitive text (code, quotes, lists) and lose on novel prose, where it falls back to
  one plain token.
- **Feature flag:** `TEZLLM_QWEN4_LOOKUP=1` env var or `--lookup` CLI flag; **default off**.
  `TEZLLM_LOOKUP_TOKENS` caps the draft length (default 8). Greedy only; Qwen4 only.
- **Note (2026-12-28):** *Landed (flag off).* `lookup_decode` reuses `forward_batch`
  + snapshot/rollback; draft requires a >=4-token match. Measured: capital prompt
  94% acceptance, 29.8 vs 28.5 plain; cities prompt 31-44% acceptance, 22.6-25.9
  vs 28.4 plain (drafts wasted when the model writes meta-commentary instead of
  repeating). Neutral-to-negative on prose; keep off unless the text repeats.

### T-024 · Adaptive MTP draft length

- **Priority:** Medium
- **Phase:** P4 (tuning)
- **Added:** 2026-12-28
- **Summary:** Grow/shrink the MTP draft chain by recent acceptance instead of a fixed k.
- **Description:** Gufo's DFlash2 adapts its draft length (up to 7). Fixed-k MTP sweeps show
  k=2 best on a short prompt (74% acceptance) and k=4+ collapsing; the optimum moves with the
  text. Track the last rounds' acceptance in `mtp_decode`: grow k when a round is fully
  accepted, shrink when nothing is accepted, cap at `TEZLLM_DRAFT_TOKENS`.
- **Feature flag:** `TEZLLM_MTP_ADAPTIVE=1` env var; **default off**. With it off, `mtp_decode`
  uses the fixed `TEZLLM_DRAFT_TOKENS` exactly as before.
- **Note (2026-12-28):** *Landed (flag off).* Starts at min(cap, 2), grows on fully
  accepted rounds, shrinks on zero-acceptance rounds. Capital prompt: adaptive
  cap 4 = 19.1, cap 8 = 20.1 vs fixed k=2 19.7; repetitive prompt: adaptive cap 4
  = 22.7 vs fixed k=4 18.0, k=2 20.6. Helps when the text is hot, neutral
  otherwise. Still slower than plain decode (~30 tok/s).

### T-025 · Fuse Qwen3 attention front-end (norm + RoPE + cache write)

- **Priority:** High
- **Phase:** P4 (tuning)
- **Added:** 2026-12-28
- **Summary:** One kernel replaces q/k RMSNorm, RoPE, and KV-cache writes in Qwen3 decode.
- **Description:** `step()` currently launches 6 small kernels per layer (2 rmsnorm, 2 rope,
  2 cache_write) before attention. Fuse them into one `qk_norm_rope_cache` kernel: one
  block per head handles one q head, its k head, and its v head (v needs only a cache
  copy), computing the RMS mean-square reduction in shared memory, rotating pairs in
  place, and writing k/v to the per-layer cache at `pos_ptr`. Saves ~180 launches/token.
  Keep the separate kernels as fallback; the fused path must be bit-identical in the
  norm/rope math (same eps, same rotation pairing) and greedy output must be identical.
- **Feature flag:** `TEZLLM_FUSE_QK=1` env var (plus `--fuse-qk` CLI flag); **default
  off**. Qwen3-only; disabling restores the exact current launch sequence.
- **Landed 2026-12-28:** `qk_norm_rope_cache`/`_fp16` kernels + FFI + engine
  dispatch + `--fuse-qk`. Hip test `qk_norm_rope_cache_matches_separate`
  passes. Decode 64 tokens: 57.7 vs 55.2 tok/s with `--gemv-mmvq` (flag on
  vs off); fp16 KV also correct.

### T-026 · Single multi-dtype MMVQ launch per QKV / gate-up group

- **Priority:** High
- **Phase:** P4 (tuning)
- **Added:** 2026-12-28
- **Summary:** One descriptor-based MMVQ launch per QKV and gate/up group instead of one per tensor.
- **Description:** `gemv_mmvq_group` shares one activation quantization but launches one
  GEMV per tensor (3 for QKV, 2 for gate/up) because mixed-quant files give different
  dtypes. Generalize to a descriptor-based group kernel (pattern of `gemv_multi_fast`):
  one launch per group, `x` staged once per block in shared memory, warps branch on
  per-group dtype (Q4_K/Q6_K share the `sudot4` path; Q8_0 included where it fits).
  Descriptor uploads are cached by hash (they repeat every token). Saves ~108
  launches/token. Per-error fallback to the current per-tensor launches.
- **Feature flag:** `TEZLLM_GEMV_GROUP=1` env var (plus `--gemv-group` CLI flag);
  **default off**. Qwen3-only; disabling restores the exact current behaviour.
- **Landed 2026-12-28 (neutral):** descriptor-based `gemv_mmvq_group_kernel`
  (Q4_K/Q6_K via shared `mmvq_q4k_row`/`mmvq_q6k_row` device functions),
  FFI, engine dispatch with a descriptor-upload cache, `--gemv-group`.
  Hip test `gemv_mmvq_group_bandwidth` passes correctness and measures
  240 vs 237 GB/s (group vs per-tensor) on the QKV shape. End-to-end
  64-token decode is within noise of the per-tensor path (53–55 tok/s
  both ways), so it stays off by default; the launch reduction alone is
  not the wall.

### T-027 · Q4_K gate/up MMVQ with 2 warps per row

- **Priority:** High
- **Phase:** P4 (tuning)
- **Added:** 2026-12-28
- **Summary:** Split K across a warp pair to lift Q4_K gate/up past ~190 GB/s.
- **Description:** Q4_K gate/up is instruction-bound at ~190 GB/s async-cold; block
  sizes, unrolls, and the 1-row/block K-split (86–131 GB/s) were all neutral or worse.
  Try the middle ground: 2 warps cooperate on one row (K split in half), 8 rows/block
  (256 threads), pair reduction via shared memory, x staged once per block. Measure
  gate async-cold first; keep only if >210 GB/s and end-to-end decode improves.
  Register pressure must stay under the spill threshold that killed the unroll-4 variant.
- **Feature flag:** `TEZLLM_MMVQ_2WARP=1` env var; **default off**. Qwen3-only;
  disabling restores the warp-per-row kernel.
- **Landed 2026-12-28 (neutral):** `gemv_q4k_mmvq_2warp_kernel` (warp pair
  splits superblocks, shared-memory pair reduction), FFI, engine dispatch
  behind `TEZLLM_MMVQ_2WARP=1`. Hip test passes (gate 302 vs 259 GB/s on
  a hot buffer — above roofline, so L2-inflated). End-to-end 64-token
  decode: 56.4 with 2warp+mmvq+fuse-qk vs 56.3 mmvq+fuse-qk. The pair
  split does not lift Q4_K gate/up end-to-end; kept behind the flag.

### T-031 · Dynamic split-K attention tiles (gufo "live spans" rule)

- **Priority:** Medium
- **Phase:** P4 (tuning)
- **Added:** 2026-12-28
- **Summary:** Size the split-K attention grid from the live context instead of
  a fixed 32 tiles per head; short positions stop launching mostly-idle warps.
- **Landed 2026-12-28 (-0.7 ms/token at bench depths):** the split-K kernels
  now take `n_tiles` (chunk still derives from the device-side pos, so ANY
  tile count covers the live span — a captured HIP graph stays correct at
  every position, only occupancy changes). `hip::attn` takes a `pos_hint`
  and picks `ceil((pos+1)/16)` capped at 32. Attention per call (probe,
  sync-inclusive): pos 32 0.046 -> 0.023 ms, pos 100 0.044 -> 0.028,
  pos 300 0.048 -> 0.036, pos 600+ unchanged (32 tiles apply anyway).
  Bit-level note: the tile partition changes the combine's summation
  order, so near-tie greedy tokens can flip (one token in the 96-token
  story probe); mathematically identical, validated against the CPU
  reference across tile counts by the hip attention tests.

### T-030 · Weight read-ahead on a second stream (gufo-inspired)

- **Priority:** High
- **Phase:** P4 (tuning)
- **Added:** 2026-12-28
- **Summary:** Warm the next big weight into L2 while latency-bound kernels run,
  on a side HIP stream, as gufo does (+2.4-3.0% AR decode there).
- **Description:** tezllm's decode reads ~64 MB/layer of weights but takes ~507
  us/layer, i.e. only ~53% of the DRAM roofline; the idle windows are the
  latency-bound elementwise kernels (norms, fused front-end, attention at short
  context, swiglu) plus launch gaps. gufo's retained fix launches a "read-ahead"
  kernel on a second stream that touches one word per 64-byte cache line (one
  load in flight per thread, ~6 blocks, ~12 MiB chunks) so DRAM starts streaming
  the next weight while the current compute runs. Transfer: right after the QKV
  group of layer `l`, prefetch a slice of layer `l`'s gate+up weights (the
  biggest per-layer read, 28 MB) on a side stream, overlapping attention +
  o-proj + rmsnorm. Slice size tunable (`TEZLLM_READAHEAD_MB`, default 12;
  gufo found 12 MiB best of 4/8/12 with a 32 MB L2). Prefetch kernels only read
  weights and write a dummy scratch, so no synchronization with the main stream
  is needed; correctness is unaffected (read-read overlap). Do NOT prefetch
  beside bandwidth-bound kernels (gufo rejected that: contention).
- **Feature flag:** `TEZLLM_READAHEAD=1` env var (plus `--readahead` CLI flag);
  **default off**. Qwen3-only. `TEZLLM_READAHEAD_MB` sizes the slice.
- **Landed 2026-12-28 (negative, kept flag-off):** `readahead_kernel` (one
  word per 64-byte line, one load in flight per thread, 6 blocks) +
  non-blocking side stream + `--readahead`. First attempt used a blocking
  stream and serialized the whole pipeline behind the prefetch (44 vs 52
  tok/s); with `hipStreamNonBlocking` the interference went away but no
  size won: interleaved A/B, 64-token decode, baseline 54.7/50.8/49.0 vs
  read-ahead 51.3/48.5/49.2 (4 MiB; 1/2/6/8/12 MiB all level or slower).
  Unlike gufo, whose sparse-attention layers give long DRAM-idle windows,
  tezllm's per-layer idle time is fragmented across ~10 short kernel
  boundaries, and the prefetch mostly contends with the bandwidth-bound
  QKV/o GEMVs. Rejected for Qwen3 decode; code kept behind the flag.

### T-029 · Screened greedy output head (gufo-inspired sketch)

- **Priority:** Medium
- **Phase:** P4 (tuning)
- **Added:** 2026-12-28
- **Summary:** Bound every lm_head logit row from a 2-bit dithered sketch
  (2.25 bits/value) and compute exact logits only for rows that can still win
  greedy selection.
- **Description:** The Q6_K lm_head (151936x2560, 319 MB) is the single biggest
  GEMV of the token (~1.3 ms). gufo's screened head (head_sketch.hpp) stores a
  per-32-value-block scale plus 2-bit dithered codes: c = floor(1.5(w/s + 1) +
  u_j) with a fixed per-column dither u_j, so a row's sketch error is a sum of
  independent sub-Gaussian terms; z = 8.3256 gives a slack bound that fails with
  probability <= 2^-50 per row. Greedy top-1: scan the sketch (S_r, slack_r),
  Lmax = max lower bound; candidates = rows with upper bound >= Lmax; compute
  exact logits only for candidates (the true argmax is provably among them);
  argmax. gufo: greedy head 1,244 -> 653 us, AR +2.9-6.9% end-to-end. tezllm:
  sketch scan ~109 MB (~0.55 ms) vs 319 MB full (~1.3 ms), saving ~0.6 ms/token
  (~3%). Greedy-only, no penalties/logprobs; falls back to the full GEMV
  otherwise. Sketch built at load time behind the flag (~109 MB extra VRAM).
- **Feature flag:** `TEZLLM_HEAD_SCREEN=1` env var (plus `--head-screen` CLI
  flag); **default off**. Qwen3-only, greedy path only.
- **Landed 2026-12-28 (+0.4-0.5 ms/token):** gufo's head_sketch design
  ported: transposed 2-bit codes (word j/16, bits 8*(j%4)+2*((j%16)/4))
  so the scan extracts one bit-plane per shift and dots it with the
  quantized x via `sudot4` (unsigned/signed); u8 log-scale codes (steps
  of 2^18 float bits, base = global peak - 255 steps, zeroed peak buffer
  for the atomicMax — a recycled-allocation bug caught by the test
  suite); per-token prep/scan/threshold/candidates/exact kernels with a
  single device round trip (fixed-grid exact pass with sentinel
  entries). Greedy-only (no penalties/logprobs), falls back to the full
  head on candidate overflow (cap 4096). Real-data candidate counts
  43-6834 of 151936 rows; exact-pass values are bit-identical to the
  full GEMV (same `mmvq_q6k_row`), so greedy output is identical
  (96-token diff clean). Alternating A/B forward time (32 tokens):
  screened wins every pair (542.7/576.9/610.2 vs 569.8/592.0/612.5 ms).
  Hip test `head_screen_matches_full_argmax` passes standalone and in
  the suite. Sketch build adds ~0.1-3 s at load (one-time, flag-gated).

### T-033 · Qwen4 decode GEMV bandwidth gap (moe/ssm/hc phases)

- **Priority:** High
- **Phase:** P4 (tuning)
- **Added:** 2026-12-29
- **Summary:** Close the Qwen4-35B-A3B decode bandwidth gap: in-sequence GEMV runs at
  ~89-150 GB/s vs the 240 GB/s roofline (standalone async-cold hits 169-247 GB/s on the
  same shapes), costing ~27 ms/token; target >= 42 tok/s best (stretch 45+).
- **Description:** After T-032 made decode fully device-resident (29.8 -> 37.6 best /
  37.2 mean tok/s), the remaining ~27 ms/token is GEMV bandwidth time well below the
  hardware roofline. Per-phase attribution (ms/token): moe 10.41, ssm 6.97, hc 4.83,
  attn 2.60, head 2.54, ple 0.66, combine 0.63. In-sequence GEMV bandwidth measured in
  the decode stream: MoE gate/up ~122 GB/s, MoE down ~89 GB/s, SSM ~150 GB/s, while
  standalone async-cold tests hit 169-247 GB/s (gate/up 18x512 Q4_K cols 2048 standalone
  232; down 9x2048 Q5_K cols 512 standalone 169, Q6_K 175). Diagnose first: for the
  dominant kernel in each big phase (moe gu/dn, ssm, hc = Q8_0 attn_qkv_gate [12288,2048]
  x 30 SSM layers ~755 MB/token) measure (a) standalone async-cold bandwidth on the exact
  shape, (b) in-sequence bandwidth from phase timers, attribute the delta (launch
  tail/occupancy, L2 interference, dequant ALU pressure/VGPR spills, clocks), then apply
  gufo techniques (DPP row_xmask + v_permlanex16 reductions, force-inline per-format
  dequant, wave64 batched Q4/Q5 for narrow-cols shapes, producer-written Q8_1
  activations). Scope: GEMV/GEMM kernel bandwidth for moe/ssm/hc decode phases
  (kernels, FFI, weights.rs selection). Out of scope: HIP graph capture, screened Qwen4
  head, device attention/KV, Qwen3 kernel work, MTP. Numerics: reduction order may
  change, but greedy output must stay identical on the captured reference prompt set
  (report any divergence with margins); refcpu dequant stays exact.
- **Feature flags:** `TEZLLM_QWEN4_*` env flags following the existing pattern;
  default-on for what wins, kill switches preserved.
- **Acceptance:** greedy identical on captured reference set + Qwen3 smoke "Paris." with
  `--gemv-mmvq`; `cargo test --workspace` + `tezllm-hip --ignored` green (serially if
  needed); Qwen3 bench 59.0-61.5 best unchanged; Qwen4 bench >= 42 best tok/s with
  TEZLLM_PHASES=1 before/after breakdown.
- **Progress 2026-12-29 (partial — >=42 bar NOT met, best 38.3 / mean 38.0):**
  - **Landed + verified (router, the win):** (1) F32 router rows repacked at a +512 B
    pitch behind `TEZLLM_QWEN4_ROUTER_PAD` (default-on) — in-seq router_gemv 1.23 ->
    0.76 ms/tok (harness A/B: PAD=0 reproduces baseline 30.1 us exactly, PAD=1 -> 19.3 us;
    bench delta inside noise, harness is the reliable A/B). (2) `moe_router_kernel`
    rewritten bit-exactly: rank-counting topk (pure VALU, no shuffles — the old
    `__shfl_xor_sync` topk lowered to ds_bpermute + convergence scaffolding, ~5.6 us),
    depth-4 pipelined gate fold, wave-separated fold/rank fork (fold alone on thread 192,
    experts 192-255 ranked by threads 0-63 — a divergent if/else SERIALIZES within a
    wave64, so forking across waves is the fix). In-seq router_kern 1.41 -> 0.96 ms/tok
    (34.7 -> ~25 us/launch). `moe_router_bit_exact_vs_host` clean with injected ties;
    greedy byte-identical. Net router ~-0.9 ms/tok; bench 35.2/34.9 (T-032 final) ->
    38.3/38.0.
  - **Diagnosed + RULED OUT (the main remaining prize was not what it looked like):**
    MoE down (Q5_K, 96-100 GB/s in-seq) is NOT dequant-ALU bound and NOT butterfly bound.
    Same-shape controls (`gemv_multi_moe_shape_bandwidth`): Q5_K at gu's 8-blocks/row
    shape hits 256.6 GB/s (BEATS Q4_K's 233.9), while both dtypes collapse to ~150-168 at
    dn's 2-blocks/row shape. ISA shows the compiler already if-converts the `j0<4` scale
    branch to v_cndmask (no divergence cost). A no-butterfly build moved dn only
    167.6 -> 190.4 (+14%). So dn's gap is the 2-blocks/row STRUCTURE (per-row fixed
    overhead + limited ILP), fixable only by 2-rows-per-warp interleaving — risky (VGPR
    95 sits at the 96 cliff; +~8 VGPR would drop occupancy 5->4 waves/SIMD) for ~-0.4 ms.
    Not attempted.
  - **Remaining gap is structural / out of scope:** fresh attribution (ms/tok):
    qkvz+ba 4.32, gu 3.46, dn 2.85, head 2.37, hc down/up 2.02/2.00, ssm_out 1.55,
    attn qkv/wo 1.16/0.53, router 0.76/0.96, small kernels (ssm step/swiglu/reduce/
    hc combine/ple) 3.87, gaps 3.87 (instrumented 24.89, wall 28.76). qkvz/gu/head/
    ssm_out/attn are all AT the DVFS-adjusted cold ceiling (~0.85x). The only in-scope
    GEMV levers left: dn row-batching (~-0.4 ms, risky) and hc launch-floor (81 hc_up +
    81 hc_down launches/token at ~5 us floor each — needs batching into gemv_multi or
    fusion, which is orchestration, not kernel bandwidth). Realizing BOTH in-scope levers
    fully reaches only ~40 tok/s; the >=42 bar needs the ~594-launches/token floor + small
    -kernel overhead attacked (fusion / HIP-graph territory, explicitly out of scope). This
    matches T-032's "~41 tok/s ceiling" estimate.
  - **Tooling landed:** `crates/core/src/qwen4/stats.rs` event-pair harness
    (`TEZLLM_T033_STATS=1`), `q4_shapes.rs` shape probe, cold-pool/scatter/pollution/mixed
    bandwidth tests + moe-shape attribution controls in `tezllm-hip`. Greedy refs: the
    exactly-reproducible one is the 543-byte smoke ("The capital of France is", `--temp 0`);
    the CLI defaults to temp 0.6 / top_k 20, so ANY greedy check MUST pass `--temp 0`.

### T-028 · Persistent Qwen3 decode layer kernel

- **Priority:** Medium
- **Phase:** P4 (tuning)
- **Added:** 2026-12-28
- **Summary:** One cooperative kernel per layer with grid sync between stages, if T-025..T-027 land ~60 but not 71.6 tok/s.
- **Description:** HIP graphs measured neutral (host enqueues ahead), so only a
  persistent kernel removes the remaining kernel boundaries. Probe cooperative-launch
  support (`hipLaunchCooperativeKernel`) on gfx1151 first; if unavailable, fall back
  to a persistent GEMV kernel (block loops over rows, x staged once per block). The
  full per-layer kernel loops norm → QKV → attention → output → gate/up → down with
  grid.sync() between stages. High risk; do only after T-025..T-027 are measured.
- **Feature flag:** `TEZLLM_PERSISTENT=1` env var; **default off**. Qwen3-only.
- **Landed 2026-12-28 (fallback neutral):** cooperative-launch API
  (`hipLaunchCooperativeKernel`) exists in the installed HIP 7.1, but a
  full per-layer cooperative kernel was not built. The fallback
  persistent GEMV (`gemv_q4k_mmvq_persistent_kernel`: one block stages
  x once, then loops over rows) landed behind `TEZLLM_PERSISTENT=1`.
  Decode 47.9 vs ~55 tok/s (flag off) — staging amortization was not
  the bottleneck. Full cooperative layer kernel remains open.

### T-035 · Fuse the Qwen4 hyper-connection chain (fewer launches, better HC GEMVs)

- **Priority:** High
- **Phase:** P4 (tuning)
- **Added:** 2026-12-29
- **Summary:** Collapse the per-block HC chain (rmsnorm → down GEMV → lo/inject →
  up GEMV → gated mean, ×81 mixers/token) into as few launches as the dataflow
  allows and/or make the HC GEMVs efficient at their real shapes; target hc phase
  4.83 → ≤ 2.5 ms/tok → Qwen4 bench ≥ 44.5 best (stretch 46+).
- **Description:** The HC phase is ~4.83 ms/token across ~162 tiny GEMV launches
  (81 hc_up + 81 hc_down: 80 trunk mixers — 2 per block × 40 blocks — plus the head
  mixer) plus their surrounding small kernels (rmsnorm/inject/gated_mean/combine).
  Shapes: down_inject Q8_0 [260, 8192] (2.26 MB), up Q8_0 [8192, 256] (2.23 MB) ⇒
  ~364 MB of HC weights/token (~1.5 ms at the 240 GB/s roofline, so the GEMVs run
  ~2.5x below roofline and the launch gaps add ~0.3-0.8 ms). gufo (same hardware)
  runs a one-launch 4×2048 HC mixer inside a captured graph and reports fused
  multi-phase single-grid mixers worth +3.6-4.6%. Dependencies are sacred: res_hc
  updates, inject/mixed ordering and hc_combine placement (T-032) must not change —
  only how the work is launched. Numerics: reduction order may change (T-019/T-033
  precedent) BUT greedy output must be byte-identical on the captured reference set
  with screening ON and OFF; any divergence = investigate, report margins, do not
  ship silently. Dequant stays exact vs refcpu.
- **Feature flag:** `TEZLLM_QWEN4_HC_FUSED` env var following the T-032/T-034
  pattern; default ON if all acceptance criteria pass cleanly, kill switch preserved.
- **Acceptance:** greedy byte-identical on the captured reference set (screening ON
  and OFF); Qwen3 untouched ("Paris." + bench 59.0-61.5 best); `cargo test
  --workspace` + `tezllm-hip -- --ignored` green; new fused kernels GPU-tested vs
  the existing per-launch path on real Qwen4 shapes; Qwen4 bench ≥ 44.5 best with
  `TEZLLM_PHASES=1` hc-phase before/after; launch-count evidence (before/after,
  diagnostics removed before commit).
- **Progress (2026-12-29) — PARTIAL, left open:** the fusion half is done and
  fully validated; the perf bar is not met, so the flag ships opt-in
  (`TEZLLM_QWEN4_HC_FUSED=1`; default stays the per-launch chain per the
  default-ON rule above). Built: `hc_mix_fused_kernel` — one launch per mixer
  (485 → 81 launches/token, captured via a temporary kernel-side counter test
  that asserted 80×6+5 vs 81 and was removed before commit), 4 work-stealing
  phases in one 160×256 grid (gufo counter idiom, no co-residency needed),
  every phase repeating its replaced kernel verbatim. Tuning: publishing phase
  completion once per block instead of per tile (the barrier consumes the
  running total; release timing is set by the last tile either way) cut the
  fused kernel 60.5 → 55.6 µs/mixer (p50 55.3, n=1296). Validated: greedy
  byte-identical on all 8 captured refs (screening ON+OFF × fused/kill-switch);
  `hc_mix_fused_bit_exact_vs_per_launch` on real shapes (trunk 260×8192 inject
  + head 256×8192 no-inject, launched twice on one ctl buffer); workspace +
  `tezllm-hip --ignored` green; Qwen3 untouched ("Paris."; 60.4 best
  mid-session in the 59.0-61.5 band, and a same-window old-vs-new A/B is
  identical — HEAD 58.1/57.5 vs T-035 57.7/57.7 best — so the final-binary
  window's 57.5-58.6 reads are machine drift, not the change). Final
  stripped binary revalidated: workspace + ignored suite + greedy ×8 refs
  in all three flag modes (fused/default/kill-switch) all green. Measured
  (clean window, flash_serve absent): stats-harness token wall 26.90 vs 27.71
  ms/tok per-launch (−2.9%, alternating F/P/F/P, reproducible); hc phase
  5.04 ms/tok instrumented (fused 4.50 + combine 0.54) vs the ≤2.5 target;
  64-tok bench parity-within-noise (balanced 8-run A/B means 40.7 vs 40.75;
  session drift on identical code is ±3-6%, today's best 42.3 per-launch /
  41.9 fused vs the 44.5 target — see docs/BENCHMARKS.md "T-035 (partial)").
  Why the bar misses: the HC GEMVs themselves run ~90 GB/s (4.5 MB/mixer in
  55.6 µs) — latency-bound at their shapes, consistent with T-033's cold-
  ceiling finding — and fusion removes the launch floor/gaps (~0.8-1.2
  ms/tok at harness level) but not GEMV time; the CLI decode path's pipelining
  already hides most of the per-launch gap, so the −2.9% harness win does not
  fully transfer to the bench. Remaining work (new lever, not launch
  orchestration): make the HC GEMVs efficient at their real shapes — split
  count / vector width / occupancy; any split change moves the reduce order,
  so greedy identity must be re-verified against the same reference set
  before the default flips. (T-036 pursued this lever to its conclusion: the
  GEMVs are at the bandwidth floor for this design and the bar is
  unreachable for any shippable kernel — see the T-036 note below; the fused
  path stays opt-in.)

### T-036 · HC GEMV efficiency at real shapes (finish T-035: flip fused default)

- **Priority:** High
- **Phase:** P4 (tuning)
- **Added:** 2026-12-29
- **Summary:** Make the Qwen4 hyper-connection GEMVs (trunk down [260, 8192]
  Q8_0 + up [8192, 256] Q8_0, per mixer ~4.5 MB) efficient at their real
  shapes — split count / vector width / occupancy / work distribution inside
  `hc_mix_fused_kernel` and the per-launch kernels — target hc phase
  5.04 → ≤ 3.5 ms/tok and a reproducible ≥ 3% token-wall gain, then flip
  `TEZLLM_QWEN4_HC_FUSED` default ON and close T-035+T-036 together.
- **Description:** T-035 fused the HC chain into one launch per mixer (485 →
  81 launches/token, bit-exact) but the HC phase is still ~5.04 ms/token
  (fused 4.50 + combine 0.54) because the GEMVs themselves run ~90 GB/s
  (4.5 MB/mixer in 55.6 µs) — latency-bound at 256-260 output rows against
  40 CUs. Diagnose first (standalone async-cold bandwidth at the real shapes
  vs in-fused effective rate; grid-too-small vs VGPR occupancy cliffs
  96/120/144/192/240 vs vector-width stalls vs phase serialization), then
  tune: split counts, vector width, occupancy, work distribution. Changes
  must land in BOTH the fused kernel and the per-launch kernels (the
  kill-switch path stays correct and benefits). Numerics: split/reduction
  order changes are allowed (T-019/T-033 precedent) BUT greedy output must be
  byte-identical on the full reference set (/tmp/opencode/t035_refs, RUNBOOK)
  in every shipping mode (fused default / opt-in / kill-switch × screening
  ON/OFF); any divergence = find the flipped logit + margin, report, do not
  ship silently. Dequant stays exact vs refcpu.
- **Acceptance:** (1) hc phase ≤ 3.5 ms/tok on the fused path (phase/stats
  evidence, alternating A/B); (2) reproducible token-wall gain ≥ 3% vs the
  per-launch default path (same-window alternation, ≥ 3 pairs); (3) greedy
  byte-identical on the full reference set in all modes; (4) workspace +
  `tezllm-hip -- --ignored` tests green (hc_mix_fused_bit_exact_vs_per_launch
  kept, extended if shapes/splits change); (5) Qwen3 untouched ("Paris." +
  bench 57.5-61.5 best); (6) bench sanity ≥ 44.5 best in a good window
  (stretch, not a hard gate if 1-2 are reproducibly met); (7) if all pass:
  flip `TEZLLM_QWEN4_HC_FUSED` default ON and archive T-035+T-036; otherwise
  ship what won with honest notes (T-033/T-035 precedent).
- **Progress (2026-12-29) — PARTIAL, left open; default stays OFF:** two
  bit-exact kernel wins landed (shared by the fused and per-launch paths),
  but gates 1-2 are mathematically unreachable for any shippable kernel —
  analysis below; per acceptance rule 7 the fused path ships opt-in and both
  tasks stay open. Landed (both bit-exact vs per-launch on trunk 260x8192 +
  head 256x8192; FMA order pinned): (stage 1) combined uint32 payload load
  (`q8_load_payload4`) + 2-pair software-pipelined load-ahead in
  `q8_warp_row_acc_range`/`_silu` — fused regs 87→72, no-split down warp
  +57% standalone; (stage 2) silu hoist — the fused P1 reduce epilogue
  stores `silu(v * inv)` into `lo_inject`, P2 runs plain
  `q8_warp_row_acc` — fused regs 72→52;
  `hc_mix_fused_bit_exact_vs_per_launch` extended for the hoisted silu
  (hc_lo_kernel as oracle). Validated: workspace + `tezllm-hip --ignored`
  green (46/46 serial); greedy 24/24 byte-identical vs the T-035 refs
  (default/fused/kill-switch × screening ON/OFF × 4 prompts). Measured
  (stats harness, contested window — `flash_serve` resident): hc 5.04 →
  4.58 ms/tok (fused 4.04 @ ~50 µs/mix mean + combine 0.54); token wall
  26.50 vs per-launch 27.03 ms/tok (−1.97%, 1 clean pair — gate 2's ≥3% not
  reproducibly met). All T-036 diagnostic scaffolding (probe test, diag
  FFI, grid/splits env overrides) removed before commit. Why the bar
  misses (clean-window standalone probes, cold roofline ~187 GB/s):
  (a) the fused kernel is at its bandwidth floor — P1 down GEMV = 180 GB/s
  (96% of roofline); the take protocol costs only ~5 µs of a 36.6 µs launch
  (skip-ALL residual 11.7 µs = publishes + spin-waits + launch); phase
  marginals P0 4.6 / P1 12.6 / P2 9.3 / P3 ~0 µs. (b) Gate 1 needs fused
  ≤ 36.5 µs/mix in production (3.5 ms = fused×81 + combine 0.54); the best
  work-stealing config (splits 4, grid 160) is 38.8 µs standalone — above
  the bar with a ZERO production gap, and production is strictly worse
  (90-105 GB/s in-prod vs 108-135 standalone; 81 small launches vs one big
  head launch at 124 GB/s). (c) Static-stride assignment (33-36 µs — the
  only variant that fits under 36.5) deadlocks whenever grid > effective
  co-residency: 48.5 s hang → device reset → HIP 719; with `flash_serve`
  co-residency is in [160, 240) vs the theoretical 320. Work-stealing is
  deadlock-free at ANY grid by design (resident blocks claim all items) and
  that guarantee is preserved — static is unshippable as a default.
  (d) Combine-fusion is impossible: `hc_combine` consumes the attention/SSM/
  MoE block output (the block runs between mixer and combine). (e) Config
  sweep (splits {2,4} × grid {80,160}) found no production winner; splits=4
  deprioritized (refs captured at 2 — both paths would move together).
  Remaining levers are out of scope: smaller HC weight bytes (K-quant/
  AF4-class compression halves the 4.5 MB/mixer — the only way past the
  bandwidth floor) or HIP graph capture (excluded by the task).

### T-044 · Suffix decoding, single-stream (repetition-gated)

- **Priority:** Medium
- **Phase:** P4 (decode)
- **Added:** 2027-01-01
- **Summary:** CPU suffix-automaton over generated history proposing drafts, dense verification batch; repetition-gated.
- **Description:** PERF-RESEARCH-2 §8 idea 2. Draft continuations from the generated history (not just the prompt), verify in one batched forward (Qwen3 dense, chunk 32 WMMA where applicable). Auto-on for code/agentic/repeated spans, off for one-shot prose. Flag-gated `TEZLLM_SUFFIX` (default off). Acceptance: token-parity vs plain decode on all greedy references; alternating A/B on a repetitive corpus (win required) and a prose corpus (no regression). NVIDIA-only evidence — experiment, not a promise.

### T-045 · Pinned staging + async small copies

- **Priority:** Low
- **Phase:** P4 (decode hygiene)
- **Added:** 2027-01-01
- **Summary:** Pin the [token, pos] scalar staging buffer, async H2D on the launch stream, remove the blocking hipMemcpy from the per-step path.
- **Description:** PERF-RESEARCH-2 §8 idea 3. Keep the one sync+D2H per token for sampling. Flag-gated `TEZLLM_PINNED` (default off). Acceptance: greedy byte-identical, decode A/B ≥+1% or revert (T-043 gate). Hygiene, not a lever.

### T-046 · Device top-k sampling (sampled decode)

- **Priority:** Medium
- **Phase:** P4 (sampling)
- **Added:** 2027-01-01
- **Summary:** Keep lm_head logits on device; HIP kernel computes top-k/top-p, D2H only the candidate set.
- **Description:** PERF-RESEARCH-2 §8 idea 4. Reuse the screened-head `hs_*` machinery where possible; removes the full-vocab D2H + host sort for sampled decoding. Sampled decode only; greedy baseline unchanged. Flag-gated `TEZLLM_DEVICE_TOPK` (default off). Acceptance: same-seed sampled streams statistically identical vs host sampling; sampled decode tok/s within 2% of greedy.

### T-047 · WMMA prefill tile/chunk sweep

- **Priority:** Medium
- **Phase:** P4 (prefill)
- **Added:** 2027-01-01
- **Summary:** Sweep `gemm_wmma_kernel` tile sizes (16×16 → 32×16, 16×32, 32×32) and WMMA chunk 32→64/128.
- **Description:** PERF-RESEARCH-2 §8 idea 5. Measure VGPR/scratch per tile with `scripts/audit_kernels.sh` (T-043 guardrail). T-038's flat chunk sweep was for sudot4; WMMA's crossover may sit higher. Acceptance: prefill tok/s at 512/2048 vs T-039's 214/185 tok/s, decode unchanged, greedy byte-identical. Bounded: if no tile beats 16×16, keep it and close.

### T-048 · Tile-kernel Q8_0 KV (long-context decode)

- **Priority:** Low
- **Phase:** P4 (long context)
- **Added:** 2027-01-01
- **Summary:** Native tile-kernel attention reader dequantising Q8_0 KV in tiles, halving fp16 KV traffic.
- **Description:** PERF-RESEARCH-2 §8 idea 6. Do NOT flip cache-type flags first — on gfx1151 that is a regression via the VEC fallback. Flag-gated (default off). Acceptance: long-context greedy at 4k/8k byte-identical vs fp16 KV, decode A/B at depth ≥4k.

### T-049 · Published-drafter speculative (existence check first)

- **Priority:** Low
- **Phase:** P4 (decode, conditional)
- **Added:** 2027-01-01
- **Summary:** Check whether a published Qwen3-4B DSpark/DFlash2/EAGLE-3 drafter in GGUF exists; if none, stop and document.
- **Description:** PERF-RESEARCH-2 §8 idea 7. Search Hugging Face / llama.cpp first. Do not train a drafter. If one exists: load flag-gated, genre-gate (code on, prose off), require token-parity + alternating A/B vs plain decode, draft-count stats to rule out the zero-draft failure. Acceptance: ≥+15% on code, no regression on prose.

### T-050 · Qwen4 grouped MoE expert fusion

- **Priority:** Medium
- **Phase:** P4 (Qwen4 decode)
- **Added:** 2027-01-01
- **Summary:** Fuse gate+up+down for the top-8 experts into one grouped kernel reading each expert weight once for all rows.
- **Description:** PERF-RESEARCH-2 §8 idea 8. Sort rows by expert first (T-041 showed per-row routing breaks naive batching). Qwen4-only; do not block Qwen3 work. Flag-gated (default off). Acceptance: Qwen4 greedy byte-identical vs T-035 refs, decode A/B vs plain Qwen4.
