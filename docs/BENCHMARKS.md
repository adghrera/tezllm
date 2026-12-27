# tezllm benchmarks — baseline + GEMV optimization (T-011)

This is the **performance record** for the P4 milestone (T-011). It records the baseline
throughput and memory traffic of the correctness-first engine, profiles where the time and bytes
go, and tracks the optimization roadmap. **Four optimizations have landed — shared-memory scale
cache (~1.9×), vectorized loads (17.1 → 32.1 tok/s), wave-shuffle reduction, and warp-per-row
GEMV (→ 44.7–45.6 tok/s, 2.65× vs the 17.1 tok/s interim baseline; ~111 GB/s effective, raw
roofline 240–246 GB/s).** The baseline numbers are kept as the reference point: **measure against
them, don't regress them.**

## How to run

```bash
# GPU (the default fast path)
cargo run --release -p tezllm-cli -- bench models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
    --device gpu --max-tokens 64 --iters 3 --prefill-lens 32,128

# CPU (pure-Rust fallback; much slower — use small values)
cargo run --release -p tezllm-cli -- bench models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
    --device cpu --max-tokens 8 --iters 1 --prefill-lens 16
```

`tezllm bench` measures three things (all reported per run):

- **prefill tok/s** — prompt tokens processed per second.
- **decode tok/s** — generated tokens per second (greedy; the stop list is empty so each run
  generates exactly `--max-tokens` for a stable measurement).
- **effective bandwidth (GB/s)** — `weight_bytes × tokens / seconds`, i.e. how close the loop
  runs to the device memory roofline. Decode reads every weight once per token, so this
  approximates the memory traffic.

`--json` emits a machine-readable report (for recording/compare runs).

## Test setup

| | |
|---|---|
| Model | `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` (2.32 GiB weights) |
| GPU | AMD Radeon 8060S (Strix Halo, `gfx1151`), 32-core CPU host |
| Backend | HIP kernels (`--device gpu`) / pure-Rust `refcpu` (`--device cpu`) |
| Sampling | greedy (temperature 0, top-k 1), deterministic |

## Baseline numbers

### GPU (`--device gpu`)

| phase | tokens | time | throughput | effective BW |
|---|---|---|---|---|
| prefill | 32 | 3.60 s | **8.9 tok/s** | 22.1 GB/s |
| prefill | 128 | 14.90 s | **8.6 tok/s** | 21.4 GB/s |
| decode (best of 3) | 64 | 8.01 s | **8.0 tok/s** | 19.9 GB/s |
| decode (mean of 3) | 64 | — | **8.0 tok/s** | — |
| load | — | 0.5 s | — | — |

### CPU (`--device cpu`)

| phase | tokens | time | throughput | effective BW |
|---|---|---|---|---|
| prefill | 16 | 19.05 s | **0.8 tok/s** | 2.1 GB/s |
| decode | 8 | 12.03 s | **0.7 tok/s** | 1.7 GB/s |
| load | — | 0.4 s | — | — |

The CPU path is ~11× slower than GPU on decode, as expected for the scalar `refcpu` golden
reference (it recomputes Q4_K block scales per element — see T-007's notes). It exists for
portability/correctness, not speed.

## Optimization 1: shared-memory scale-cache GEMV — LANDED

**What changed.** `gemv_kernel` previously recomputed each Q4_K/Q6_K block's `d`/`dmin`/scales
(two software fp16→fp32 conversions + bit-extraction) for *every* element. It now computes the
per-block scale **products** once per 256-value block into dynamic shared memory:

- Q4_K: `A[j] = d·s_j`, `B[j] = dmin·m_j` → element value = `A[j]·nib − B[j]`
- Q6_K: `P[t] = d·sc[t]` → element value = `P[t]·q`

Float `*` is left-associative, so `(d·s)·nib` is exactly the original `d·s·nib` — the result is
**bit-identical** to the old `dequant_at` path (only the scale math is hoisted). Other dtypes
(F32/F16/BF16/Q4_0/Q8_0) are unchanged.

**Result (Qwen3-4B Q4_K_M, GPU, same bench params as the baseline):**

| phase | baseline | optimized | speedup |
|---|---|---|---|
| decode (best of 3) | 8.0 tok/s / 19.9 GB/s | **14.9 tok/s / 37.1 GB/s** | **1.86×** |
| decode (mean of 3) | 8.0 tok/s | 14.7 tok/s | 1.84× |
| prefill 32 | 8.9 tok/s / 22.1 GB/s | **17.3 tok/s / 43.0 GB/s** | **1.94×** |
| prefill 128 | 8.6 tok/s / 21.4 GB/s | **16.7 tok/s / 41.7 GB/s** | **1.94×** |

**Verification.** `cargo test -p tezllm-hip -- --ignored` (4/4 pass, incl. `gemv_matches_cpu_reference`
across all 7 dtypes vs the CPU reference), the full workspace suite (56 pass), the CI check
(`TEZLLM_KERNELS=0 cargo check --workspace --all-targets`), and the GPU + CPU generation smoke
tests ("The capital of France is" → "Paris", chat → "Tokyo") all pass.

Effective bandwidth roughly doubled (~20 → ~37 GB/s) but is still ~15% of the ~250 GB/s memory
roofline, so decode remains compute/latency-bound — the remaining roadmap items below still apply.

## Interim baseline: 17.1 tok/s (commit `fd9374b`)

After the T-016…T-025 feature work, the measured starting point for the kernel campaign was:
**decode 17.0–17.1 tok/s** (58.4–58.8 ms/token; `TEZLLM_PHASES=1` shows forward = 100% of token
time, sample = 0.08 ms), **prefill 18.6–18.9 tok/s**. Profiling at this point:

- Per-shape GEMV microbench: only 47–82 GB/s; a full decode step sim (`step_sim`, a replica of
  the 687-kernel launch sequence) reproduced the engine exactly (58.5 ms vs 58.8 ms), with GEMVs
  = 57.0 ms of it (97%). In-sequence GEMVs ran ~1.5× slower than isolated (L2/MALL thrash between
  shapes, not thermal: sustained ≈ short).
- Launch overhead was *not* the bottleneck: 687 null launches = 1.19 ms total.
- **Raw DRAM streaming roofline on this box: 240–246 GB/s** (pure `uint4` grid-stride read, 64 MB
  – 1 GB buffers). Everything below is measured against that.

## Optimization 2: vectorized K-quant loads — LANDED (commit `fc4cdf6`)

`gemv_kernel` loaded 1 byte/thread/iter (~80 KB in flight → latency-bound). New
`gemv_q4k_kernel`/`gemv_q6k_kernel` (256 threads, 1 block/row): Q4_K loads a `uint32` (8 values:
4 low + 4 high nibbles of one 32 B group) with `float4` activation loads; Q6_K loads `uint16`
ql/qh pairs (210 B blocks are only 2 B-aligned) with `float2` activations. Same dequant math and
shared-memory scale cache; ~1 ulp accumulation-order difference (tolerance gate is 2e-3 rel).

| phase | 17.1 baseline | opt 2 | speedup |
|---|---|---|---|
| decode (best of 2) | 17.1 tok/s / 42.7 GB/s | **32.2 tok/s / 80.3 GB/s** | **1.89×** |
| prefill 32 | 18.9 tok/s | **35.5 tok/s / 88.4 GB/s** | **1.88×** |

Isolated per-shape GEMV: 47–82 → 116–184 GB/s (small buffers cache-inflated; in-sequence ≈ 100).

## Optimizations 3 + 4: wave-shuffle reduction + warp-per-row GEMV — LANDED

**Opt 3 — wave-shuffle block reduction.** The final `block_sum<256>` cost 8 `__syncthreads` per
row (~25% of a 14 MB GEMV: probe 0.106 → 0.076 ms without it). Replaced with an intra-wave
butterfly shuffle + one barrier (`wave_block_sum`, wave-agnostic via
`__builtin_amdgcn_wavefrontsize()`; `wave_block_sum2` adds the second barrier for loops — the
attention per-position loop). Full-step sim: 31.6 → 29.3 ms.

**Opt 4 — warp-per-row GEMV.** The remaining per-row cost was the *block* structure itself:
scale-cache setup pass + barrier + reduction + launch, amortized over a single row (lm_head:
151 936 tiny 2.1 KB rows at ~98 GB/s). New `gemv_q4k_warp_kernel`/`gemv_q6k_warp_kernel`: one
warp per output row (8 rows per 256-thread block), **no shared memory, no `__syncthreads`, no
setup pass** — per-superblock scales are recomputed per lane from broadcast header loads; final
reduction is a 32-lane shuffle butterfly (offsets 16..1 — correct under wave32 *and* wave64).

Dispatch: Q4_K always warp-per-row (1.7–2.3× on every shape); Q6_K warp when `n_blocks ≤ 16`
(lm_head: 1.4×; ffn_down at nb=38 still prefers the block-per-row kernel). The dead block-per-row
Q4_K kernel was removed. Correctness: warp vs block-per-row vs an exact double reference agree to
~1e-6 rel (the probe's apparent 8e-3 "FAIL" was cancellation on near-zero outputs, denominator-
floored — both kernels are within fp32 rounding of exact).

**Result (engine bench, `--max-tokens 32 --iters 3 --prefill-lens 32`; run variance ±1 tok/s):**

| phase | 17.1 baseline | opt 2 | opt 3+4 | total |
|---|---|---|---|---|
| decode best | 17.1 tok/s | 32.2 | **44.7–45.6 tok/s** | **2.65×** |
| decode mean | 17.1 | 32.1 | 44.3–44.7 | 2.6× |
| decode peak BW | 42.7 GB/s | 80.3 | **109–114 GB/s** | 2.6× |
| prefill 32 | 18.9 tok/s | 35.5 | **48.1 tok/s / 119.8 GB/s** | 2.5× |
| full-step sim | 58.5 ms | 31.6 | **22.8 ms** | 2.57× |

In-sequence GEMV now runs ~130 GB/s (step_sim gemv-only 19.1 ms / 2.49 GB) — 54% of the 240 GB/s
raw roofline; the rest is L2 thrash between shapes + residual per-kernel overhead.

**Verification for opts 3+4:** 71 workspace tests; 4/4 `tezllm-hip --ignored` tolerance tests
(both warp paths exercised: cols=512 → nb=2); E2E smoke "The capital of France is" → "Paris."
unchanged; engine bench re-run 3× (44.7/45.1/45.6 best-of-3).

## Qwen4-35B-A3B status (the 100 tok/s target)

The literal target model **Qwen4-35B-A3B-UD-Q4_K_XL** (2-part GGUF, 36.2 GB) is on disk but the
engine cannot run it: arch `qwen4exp` (41 blocks, 256-expert MoE w/ 8 active, SSM/delta-net
layers, sparse-attention indexer, hyperconnections, PLE) has no forward pass — that is **T-009**
(a multi-day port; llama.cpp reference is 1876 lines). What this campaign establishes: the
per-token cost of such a model is ~1.7–2.5 GB of active weights (≈3 B active params × ~0.56 B/
param). At the *current* in-sequence efficiency (~111–130 GB/s) that projects to **~55–75 tok/s**;
at the 240 GB/s roofline, ~120–140 tok/s. So 100 tok/s post-port requires roughly halving the
remaining GEMV inefficiency (fused launches / better L2 behavior — see roadmap) — the kernels
built here are the direct prerequisite.

## Where the bytes go (Qwen3-4B Q4_K_M)

Per decode token the engine reads essentially all weights once (~2.49 GB). Breakdown by dtype:

| dtype | tensors | bytes | share |
|---|---|---|---|
| Q4_K | 216 | 1.765 GB | 71% |
| Q6_K | 37 | 0.725 GB | 29% |
| F32 (norms) | 145 | ~1 MB | ~0% |

The largest single tensors:

| tensor | dtype | size | role |
|---|---|---|---|
| `token_embd.weight` | Q6_K | **319 MB** | tied lm_head — full-vocab GEMV every token |
| `blk.N.ffn_down.weight` × 36 | Q6_K | 20.4 MB each (734 MB) | FFN down-projection |
| `blk.N.ffn_{gate,up}.weight` × 36 | Q4_K | — | FFN gate/up (bulk of the Q4_K traffic) |
| `blk.N.attn_{q,k,v,o}.weight` × 36 | Q4_K | — | attention projections |

So **Q6_K is 29% of every token's memory traffic** (lm_head + all FFN-down), and Q6_K also has
the most expensive dequantization path (6-bit, interleaved `ql`/`qh`, per-group scales).

## Bottleneck analysis

1. **Decode is compute-bound on dequantization, not DRAM-bound.** Decode moves ~2.49 GB/token
   but only does ~8 GFLOP/token (≈ 202 MFLOP/layer × 36 + lm_head). At 8 tok/s that is
   ~64 GFLOP/s and ~20 GB/s of weight traffic — both *far* below the hardware roofs (the
   Radeon 8060S is a 256-bit LPDDR5X part, i.e. a theoretical ~250 GB/s class, and RDNA3.5
   fp32 is multi-TFLOP/s). Neither memory nor FLOPs are saturated: the cost is the **scalar,
   branchy per-element dequantization** inside `gemv_kernel` (`dequant_at` recomputes Q4_K/Q6_K
   block scales and fp16→fp32 conversions for *every* element, and the reductions are
   wave-agnostic shared-memory trees).

2. **Prefill is not fused.** Prefill tok/s (8.6–8.9) ≈ decode tok/s (8.0), because prefill is
   a loop of single-token forward passes (`Engine::generate` forwards the prompt one token at
   a time), not a batched matmul. A real prefill (GEMM over the whole prompt) would be
   dramatically faster — this is the single biggest structural win available.

3. **Attention is O(pos) with heavy synchronization.** `attn_kernel` runs one block per query
   head and does a `block_sum<256>` (8 `__syncthreads`) *per cached position*, and re-reads the
   same KV for each of the `n_heads_q/n_heads_kv` query heads that share it (GQA). Negligible
   at the benchmark's short contexts, but it grows with context length and is wasted bandwidth
   under GQA.

## Optimization roadmap (ranked by impact)

1. ~~**Shared-memory block dequant for Q4_K/Q6_K GEMV** (attacks bottleneck 1).~~ **DONE** —
   see "Optimization 1" above: per-block scale products cached in shared memory, bit-identical,
   ~1.9× decode/prefill speedup. (Implemented as scale-*product* hoisting rather than a full
   dequant-to-shared-memory pass, which keeps the dot-product accumulation order — and thus the
   result — bit-identical.)
2. **Fused/batched prefill** (attacks bottleneck 2). Process the whole prompt as a GEMM
   (matrix-matrix) rather than per-token GEMV. Large prefill/TTFT win; the biggest remaining
   structural win (also the prerequisite for T-013/T-014).
3. **Flash-attention tiling** (attacks bottleneck 3). Tile the KV loop, keep the online-softmax
   state in registers, share KV across GQA heads, and cut the per-position `__syncthreads`.
   Helps long contexts. (Opt 3 already cut the per-position reduction from 8 barriers to 2.)
4. ~~**Vectorized loads** for coalesced weight/activation reads.~~ **DONE** — opt 2 (uint32/
   uint16 weight loads + float4/float2 activations) and opt 4 (warp-per-row).
5. ~~**GEMV reduction** — wave-aware warp-shuffle pre-reduce.~~ **DONE** — opt 3
   (`wave_block_sum`: shuffle butterfly + 1 barrier, wave-agnostic).
6. **Fused multi-pointer GEMV launches** (new, after the warp-per-row campaign): q/k/v and
   gate/up GEMVs are independent — one launch over concatenated row ranges (row-independent ⇒
   per-row bit-identical) cuts 108 launches/step and improves L2 locality between adjacent
   shapes. The main remaining in-sequence inefficiency (130 vs 240 GB/s raw) is L2 thrash +
   per-kernel overhead; this attacks both.
7. **HIP graphs** (new): 687 launches/step → 1 replay, with device-side token/pos indirection
   for the per-step-varying parameters. ~1 ms/token of launch overhead.

Each step must keep the `refcpu` golden reference within the 2e-3 tolerance gate (the vectorized
and warp-per-row kernels change accumulation order by ~1 ulp — accepted) and pass the E2E smoke
tests ("The capital of France is" → "Paris"; chat → "Tokyo") plus `cargo test --workspace`.

## Status

- [x] Baseline benchmark harness (`tezllm bench`) — **done**.
- [x] Baseline numbers recorded (GPU + CPU) — **done**.
- [x] Bottleneck profiling (bytes + FLOPs) — **done**; raw roofline 240–246 GB/s measured.
- [x] Roadmap item 1: shared-memory scale-cache GEMV — **done** (~1.9×, bit-identical, verified).
- [x] Roadmap item 4: vectorized loads — **done** (opt 2: 17.1 → 32.1 tok/s).
- [x] Roadmap item 5: wave-shuffle GEMV reduction — **done** (opt 3).
- [x] Warp-per-row GEMV (opt 4) — **done** (decode 44.7–45.6 tok/s, 2.65× vs the 17.1 baseline).
- [ ] Roadmap items 2–3: fused/batched prefill, flash-attention tiling — **remaining**.
- [ ] Roadmap items 6–7: fused multi-pointer launches, HIP graphs — **remaining** (the path from
  ~130 GB/s in-sequence to the 240 GB/s roofline).