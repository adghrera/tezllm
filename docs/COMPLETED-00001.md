# Completed tasks (archive 1)

### T-044 · Suffix decoding, single-stream (repetition-gated)

- **Priority:** Medium
- **Phase:** P4 (decode)
- **Added:** 2027-01-01
- **Summary:** CPU suffix-automaton over generated history proposing drafts, dense verification batch; repetition-gated.
- **Description:** PERF-RESEARCH-2 §8 idea 2. Draft continuations from the generated history (not just the prompt), verify in one batched forward (Qwen3 dense, chunk 32 WMMA where applicable). Auto-on for code/agentic/repeated spans, off for one-shot prose. Flag-gated `TEZLLM_SUFFIX` (default off). Acceptance: token-parity vs plain decode on all greedy references; alternating A/B on a repetitive corpus (win required) and a prose corpus (no regression). NVIDIA-only evidence — experiment, not a promise.

- **Completed:** 2027-01-01
- **Done as:** suffix draft (longest repeated suffix, ≥2 occurrences) + verification via existing `spec_round_with`; token-parity held, but A/B showed no win (repetitive −2.3%, prose −0.5%, code +0.9%) — reverted.

### T-045 · Pinned staging + async small copies

- **Priority:** Low
- **Phase:** P4 (decode hygiene)
- **Added:** 2027-01-01
- **Summary:** Pin the [token, pos] scalar staging buffer, async H2D on the launch stream, remove the blocking hipMemcpy from the per-step path.
- **Description:** PERF-RESEARCH-2 §8 idea 3. Keep the one sync+D2H per token for sampling. Flag-gated `TEZLLM_PINNED` (default off). Acceptance: greedy byte-identical, decode A/B ≥+1% or revert (T-043 gate). Hygiene, not a lever.

- **Completed:** 2027-01-01
- **Done as:** pinned + async scalar upload tried; racy without double-buffering (greedy diverged, fixed only with `TEZLLM_SYNC=1`) and −1.0% mean in A/B — reverted.

### T-046 · Device top-k sampling (sampled decode)

- **Priority:** Medium
- **Phase:** P4 (sampling)
- **Added:** 2027-01-01
- **Summary:** Keep lm_head logits on device; HIP kernel computes top-k/top-p, D2H only the candidate set.
- **Description:** PERF-RESEARCH-2 §8 idea 4. Reuse the screened-head `hs_*` machinery where possible; removes the full-vocab D2H + host sort for sampled decoding. Sampled decode only; greedy baseline unchanged. Flag-gated `TEZLLM_DEVICE_TOPK` (default off). Acceptance: same-seed sampled streams statistically identical vs host sampling; sampled decode tok/s within 2% of greedy.

- **Completed:** 2027-01-01
- **Done as:** device top-k kernel (1024-thread, k<=64) + `forward_topk` + candidate sampler; same-seed text identical (correct) but sampled decode slower (−6.7% mean vs host top-k) — reverted.

### T-047 · WMMA prefill tile/chunk sweep

- **Priority:** Medium
- **Phase:** P4 (prefill)
- **Added:** 2027-01-01
- **Summary:** Sweep `gemm_wmma_kernel` tile sizes (16×16 → 32×16, 16×32, 32×32) and WMMA chunk 32→64/128.
- **Description:** PERF-RESEARCH-2 §8 idea 5. Measure VGPR/scratch per tile with `scripts/audit_kernels.sh` (T-043 guardrail). T-038's flat chunk sweep was for sudot4; WMMA's crossover may sit higher. Acceptance: prefill tok/s at 512/2048 vs T-039's 214/185 tok/s, decode unchanged, greedy byte-identical. Bounded: if no tile beats 16×16, keep it and close.

- **Completed:** 2027-01-01
- **Done as:** tiled WMMA kernel (TM/TN 1|2); 32x16 shipped as default via `TEZLLM_PREFILL_TILE` (kill switch `16`): +21.3% @512 / +17.9% @2048 alternating A/B, greedy identical on 5 prompts, chunk sweep flat (32 kept).

### T-048 · Tile-kernel Q8_0 KV (long-context decode)

- **Priority:** Low
- **Phase:** P4 (long context)
- **Added:** 2027-01-01
- **Summary:** Native tile-kernel attention reader dequantising Q8_0 KV in tiles, halving fp16 KV traffic.
- **Description:** PERF-RESEARCH-2 §8 idea 6. Do NOT flip cache-type flags first — on gfx1151 that is a regression via the VEC fallback. Flag-gated (default off). Acceptance: long-context greedy at 4k/8k byte-identical vs fp16 KV, decode A/B at depth ≥4k.

- **Completed:** 2027-01-01
- **Done as:** Q8_0 KV write + tile attention implemented and correct (GPU test max err 9e-5, long-context text identical vs fp16) but decode at ~4.2k context was −18% vs fp16 (dequant-on-read cost) — reverted.

### T-049 · Published-drafter speculative (existence check first)

- **Priority:** Low
- **Phase:** P4 (decode, conditional)
- **Added:** 2027-01-01
- **Summary:** Check whether a published Qwen3-4B DSpark/DFlash2/EAGLE-3 drafter in GGUF exists; if none, stop and document.
- **Description:** PERF-RESEARCH-2 §8 idea 7. Search Hugging Face / llama.cpp first. Do not train a drafter. If one exists: load flag-gated, genre-gate (code on, prose off), require token-parity + alternating A/B vs plain decode, draft-count stats to rule out the zero-draft failure. Acceptance: ≥+15% on code, no regression on prose.

- **Completed:** 2027-01-01
- **Done as:** existence check only. Published Qwen3-4B EAGLE-3 drafters exist (safetensors), but no ready GGUF drafter was found (HF API: 0 GGUF files in top 20 repos); converting + EAGLE-3 support in tezllm is a new subsystem, out of scope. Documented, not implemented.

### T-050 · Qwen4 grouped MoE expert fusion

- **Priority:** Medium
- **Phase:** P4 (Qwen4 decode)
- **Added:** 2027-01-01
- **Summary:** Fuse gate+up+down for the top-8 experts into one grouped kernel reading each expert weight once for all rows.
- **Description:** PERF-RESEARCH-2 §8 idea 8. Sort rows by expert first (T-041 showed per-row routing breaks naive batching). Qwen4-only; do not block Qwen3 work. Flag-gated (default off). Acceptance: Qwen4 greedy byte-identical vs T-035 refs, decode A/B vs plain Qwen4.

- **Completed:** 2027-01-01
- **Done as:** analyzed, not implemented. `moe_batch` already issues one `gemv_batch` launch for all positions' gate/up; grouped-by-expert fusion only shares weight reads when many rows select the same expert (~8 rows x 8 experts -> ~0.25 rows/expert), and T-041 measured no weight-sharing gain from multi-row forwards. No live Qwen4 caller has batch >= 32. Documented, not shipped.
