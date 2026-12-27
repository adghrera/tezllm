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
- **Note (2026-12-26):** *Baseline benchmark + profiling done; tuning remaining.* Shipped
  `tezllm bench` (prefill/decode tok/s + effective bandwidth, `--json`) and recorded the baseline
  in `docs/BENCHMARKS.md`: **GPU decode 8.0 tok/s / prefill 8.6–8.9 tok/s / ~20–22 GB/s; CPU
  0.7 / 0.8 tok/s.** Profiled the bottleneck: decode is **compute-bound on per-element
  dequantization** (~64 GFLOP/s, ~8% of the memory roofline — neither DRAM nor FLOPs saturated);
  Q6_K (lm_head 319 MB + 36× ffn_down 734 MB) is 29% of per-token traffic, Q4_K 71%; prefill is
  not fused (≈ decode tok/s). Remaining work = the optimization roadmap in `docs/BENCHMARKS.md`
  (shared-memory block dequant → fused/batched prefill → flash-attention tiling → vectorized
  loads). No kernel code changed yet.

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
  the decode loop.

### T-014 · Continuous batching for serving throughput

- **Priority:** Low
- **Added:** 2026-12-26
- **Summary:** Serve many concurrent requests efficiently.
- **Description:** Implement continuous/dynamic batching in the serving layer (T-001/T-004) so many
  concurrent requests share batches, improving throughput under load. A future serving
  optimization.