# tezllm benchmarks — baseline + GEMV optimization (T-011)

This is the **performance record** for the P4 milestone (T-011). It records the baseline
throughput and memory traffic of the correctness-first engine, profiles where the time and bytes
go, and tracks the optimization roadmap. **Five optimizations have landed — shared-memory scale
cache (~1.9×), vectorized loads (17.1 → 32.1 tok/s), wave-shuffle reduction, warp-per-row GEMV,
and fused QKV/gate-up launches (→ 46.0 tok/s best-of-3, 2.7× vs the 17.1 tok/s interim baseline;
~115 GB/s peak effective, raw roofline 240–246 GB/s).** The baseline numbers are kept as the
reference point: **measure against them, don't regress them.**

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

## Optimization 5: fused QKV + gate/up GEMVs — LANDED (commit `a94f21d`)

Roadmap item 6. `attn_q/attn_k/attn_v` and `ffn_gate/ffn_up` are same-dtype, same-cols row-major
matrices, so they are **concatenated into one device buffer at load time**
(`WeightTensor::upload_concat`) and run as a single GEMV each. Rows are independent, so per-row
results are **bit-identical** to the separate GEMVs — only the launch count and L2 locality change.
`GpuBackend` keeps one `qkv` buffer (q|k|v as pointer offsets) and one `gu` buffer (gate|up).

Launches per decode step: **687 → 579** (3 fewer per layer × 36).

| phase | opt 3+4 (44.7–45.6) | opt 5 | total vs 17.1 |
|---|---|---|---|
| decode best | 44.7–45.6 tok/s | **46.0 tok/s** | **2.7×** |
| decode mean | 44.3–44.7 | 45.3 | 2.65× |
| decode peak BW | 109–114 GB/s | **114.5 GB/s** | 2.7× |
| prefill 32 | 48.1 tok/s | **49.1 tok/s** | 2.6× |

**Verification:** 75 workspace tests; 4/4 `tezllm-hip --ignored` tolerance tests; E2E smoke
"Paris." unchanged; 3× bench re-runs (46.0/45.x best-of-3).

The fused launch recovers ~1–2 tok/s (launch overhead + better L2 adjacency), but the bigger prize
is structural: it removes 108 launches/step and is the template for the HIP-graph work (item 7).
In-sequence GEMV efficiency is still ~130 GB/s vs the 240 GB/s raw roofline — the remaining gap is
L2/MALL thrash between shapes and per-kernel overhead.

## Qwen4-35B-A3B status (the 100 tok/s target)

The literal target model **Qwen4-35B-A3B-UD-Q4_K_XL** (2-part GGUF, 36.2 GB) is on disk. The arch
`qwen4exp` (41 blocks: 30 SSM + 11 full-attn, 256-expert MoE w/ 8 active + shared,
hyperconnections, lightning-indexer sparse attention, PLE, MTP) is llama.cpp's 1876-line reference;
the port is **T-009**. As of 2026-12-27 the **CPU reference forward pass is complete and
oracle-validated** (below); the GPU port and engine integration remain. This campaign established
the foundations and the feasibility answer:

### What landed for Qwen4 (this campaign)

- **GGUF layer: fully verified.** Multi-part open + offset resolution (T-009 multi_part test),
  IQ4_NL block-size fix (`9f7788e`: 32-value block, not 256 — verified against ggml `QK4_NL=32`
  and file-size arithmetic: total tensor bytes now **33.74 GiB ≈ file size**, was 24.12; all 912
  tensors addressable, zero size errors, incl. the 11.5 GiB `per_layer_token_embd`).
- **Quant layer: complete.** refcpu now dequantizes every dtype Qwen4 uses — IQ4_NL, Q5_K, Q4_K,
  Q6_K, Q8_0, F16, BF16, F32 (`eaa9fe9`). IQ4_NL/Q5_K verified by hand-computed unit tests from
  the ggml source *and* real-data sanity (token_embd, per_layer_token_embd, ffn_down_exps,
  ffn_gate_exps, attn_qkv_gate from the actual file: all finite, no NaN, sensible ranges —
  `crates/core/examples/qwen4_dequant_check`).
- **Architecture mapped** (full 912-tensor inventory in `/tmp/opencode/qwen4_tensors.txt`):
  41 blocks = 30 SSM + 11 full-attn (`full_attention_interval=4`); per-block MoE 256 experts
  (Q4_K gate/up + Q5_K down) + shared Q8_0 expert; SSM layers carry `attn_qkv_gate` [12288,2048]
  Q8_0 (hyperconnection mixing); attn layers carry `indexer.*` (lightning indexer, top_k 2048);
  hyperconnections 4×2048 streams, low_rank 256; PLE (ngram 3) on the 11.5 GiB IQ4_NL table;
  MTP `nextn.*` (1 predict layer). Vocab 248320, context 1M, M-RoPE (rope dim 64, 4 sections).

### CPU reference forward pass — LANDED and oracle-validated (2026-12-27)

The full `qwen4exp` forward pass now runs in tezllm on CPU (refcpu dequant GEMV), trunk = 40
layers (blk.0–39; the `nextn` MTP layer 40 is skipped — separate speculative-decoding graph).
`crates/core/src/qwen4/weights.rs` maps all per-block tensors (3-D expert stacks, hyperconn
projections, PLE table); `forward.rs` implements every component: token embedding → 4-stream
hyper-connection residual, PLE n-gram injection (layer 1), hyperconn mixing, gated-delta SSM
(conv1d k=4 → dt-rank-32 → beta/alpha → per-head 128×128 state), full attention (per-head
RMS-norm w/ shared weight, NEOX RoPE dim 64 θ=1e7 — M-RoPE reduces to standard for text, GQA
16/2, per-head sigmoid gate), MoE (softmax router → top-8 of 256, clamped-sum weights, shared
expert w/ sigmoid gate), head mixer + output projection. QSA top-k deferred (top_k 2048 >
prompt ⇒ dense). **No extra weight scaling** (`expert_weights_scale` absent); plain
`silu(gate)*up`.

**Validation methodology** — llama.cpp oracle with per-tensor intermediate dumps
(`qwen4_dump`, 1111 tensors dumped for the 5-token prompt "The capital of France is"):

- **End-to-end** (`examples/q4_verify`): next-token = **#11751 "Paris"** (oracle top-1, logit
  17.10 vs 17.32); `tok_embd`/`hc_init` exact (max_abs=0); all PLE dumps cos≈1.0; every layer
  residual `l_last` ≥ 0.995; logits cos 0.9945. Worst dump 0.938 (`ffn_out`) — top-8 routing
  chaos amplifying f32 accumulation-order noise, not a structural bug (below).
- **Attention isolation** (`examples/q4_attn_iso`): oracle's own `attn_in` + KV fed into tezllm's
  attention ⇒ **all 10 full-attn layers, every stage ≥ 0.9998** (q/k norm, rope, v, scores,
  gate, wo). Attention math proven correct independent of upstream noise.
- **MoE isolation** (`examples/q4_moe_iso`): oracle's own `ffn_in` fed into tezllm's MoE ⇒
  **ffn_out ≥ 0.9995, probs/weights cos = 1.000000, top-8 routing 1600/1600 exact + set
  (40 layers × 5 tokens × 8)**, shared gate ≤ 6e-8. MoE math proven correct.
- **Decode path** (`examples/q4_generate`): greedy 14-token generation coherent ("…Paris. The
  capital of France is not London"); KV cache/SSM/PLE state carry-over across steps verified.
- 74 workspace tests + 4/4 GPU `--ignored` pass; no regressions.

**Two oracle artifacts found and fixed on the llama.cpp side** (tezllm was right in both cases):

1. The dumper never set batch positions (`llama_batch_ext` defaults pos=0, caller must set it),
   so RoPE was a byte-identity no-op in the original dumps. Fixed the dumper
   (`llama_batch_ext_set_pos`); regenerated dumps. Tezllm's NEOX rope then matched at ≥0.9999.
2. The `moe_topk` dump is a **truncated view**: the dumper memcpy's contiguous bytes of a
   `[8,5]` view into the `[256,5]` argsort buffer (1024-byte token stride), so it only holds
   tok0's top-40 ranks. Comparison harnesses derive the reference top-8 from the complete
   `moe_probs` dump instead.

**Remaining for T-009:** engine integration (CLI/chat/server path for `qwen4exp`), then the GPU
port (SSM scan, conv1d, hyperconn ops, MoE dispatch, PLE gather, fused attention) — the 100 tok/s
path. CPU reference baseline: **~0.8 tok/s** (1.2 s/token, 32 threads), which is the correctness
floor, not a performance target.

### Qwen4 GPU port — first end-to-end path LANDED (2026-12-27)

**GPU-vs-CPU GEMV microbenchmark** (`examples/q4_gpu_gemv`, real Qwen4 weight shapes): the GPU
GEMV is **60–1240× faster than the single-thread CPU path** on every dtype the model uses
(cos = 1.000000 everywhere). Two findings shaped the port:

- **Q6_K** (lm_head `output.weight`, [248320, 2048]) streams at **175 GB/s** — essentially the
  DRAM roofline; the existing warp-per-row Q6_K kernel is the efficiency reference.
- **Q8_0** was the unoptimized outlier: the generic block-per-row kernel managed only ~100 GB/s
  (vs Q6_K's 175). Q8_0 is Qwen4's *single largest per-token cost* — `attn_qkv_gate`
  [12288, 2048] × 30 SSM layers ≈ 800 MB/token.

**Q8_0 warp-per-row GEMV kernel** (`gemv_q8_0_warp_kernel`, `e336a1c`): Q8_0 blocks are 34 B
(fp16 scale + 32 int8) so quantized bytes are only 2-byte aligned — loaded as uint16 pairs like
the Q6_K path; warp-per-row with 8 rows/block, shuffle butterfly reduction; falls back to the
generic kernel when `cols % 128 != 0`. **3–3.8× faster on every Q8_0 shape**: attn_qkv_gate
102 → **388 GB/s**, ssm_out 106 → 320, attn_q 110 → 371, attn_output 105 → 325 (L2-resident
repeats; the DRAM-bound numbers are lower). Correctness unchanged (cos 1.000000, max|Δ| ~5e-6).

**Hybrid GPU forward** (`bf3f9f4`): the verified CPU forward pass only touches matrix multiplies
through `HostTensor::gemv`/`gemv_rows`, so the first GPU milestone moves *just the GEMVs* to the
device and keeps the oracle-validated host logic (SSM recurrence, attention, hyperconnections,
MoE routing, PLE) unchanged. `HostTensor` grows an optional `gpu: Option<GpuTensor>` (device
weights + scratch in/out buffers); `Qwen4Weights::load_gpu` uploads every matrix tensor (norms,
biases, conv weights and the two embedding tables stay host-resident — embeddings are gathered
row-by-row, not GEMV'd). New `hip` primitives: `Buffer::copy_from_host` (per-launch scratch
writes without a `hipMalloc` each) and `Buffer::download_partial` (one expert's GEMV rows out of
a large per-expert matrix, avoiding a multi-MB copy per launch).

**Results on gfx1151 (Radeon 8060S, Qwen4-35B-A3B-UD-Q4_K_XL, greedy):**

| Path | tok/s | Speedup | Output |
|---|---|---|---|
| CPU refcpu (32 threads) | 0.8 | 1× | "Paris. The capital of" |
| **GPU GEMV hybrid** | **10.7** (10.5 @16 tok) | **13×** | identical tokens; 16-tok run coherent |

Decode tokens match the CPU baseline **exactly**; prefill top-1 = #11751 "Paris" (oracle-matched);
one-time upload 9.4 s (23.5 GB of matrices). 74 workspace tests + 4/4 GPU `--ignored` pass; the
CPU path is bit-identical (`gpu == None` ⇒ `refcpu`, verified by re-running `q4_generate`).

**What's left on the path to the roofline:** ~1400 GEMV launches/token, each a host↔device round
trip (upload x → launch → download y) with an explicit `Device::synchronize()` per call — at
10.7 tok/s that's ~93 ms/token ≈ 1400 × ~65 µs of pure round-trip/launch overhead, while the
weights themselves would stream in ~8–10 ms at roofline. Next: drop the redundant sync (the
following synchronous `hipMemcpy` already orders the kernel), then batch GEMVs that share an
input vector into single launches (grouped/multi-GEMV kernel), then move the non-GEMV ops to the
device. The Q8_0/Q6_K/Q4_K kernels are already at 175–388 GB/s — the bandwidth is there; the
launch structure is the bottleneck.

### Multi-GEMV batching + sync removal — LANDED (2026-12-27)

Both launch-structure fixes flagged above landed. **(1) Sync removal:** `gpu_gemv` no longer calls
`Device::synchronize()` after every launch — the *next* operation is a synchronous `hipMemcpy` on
the default stream, which already orders the kernel, so the per-launch sync was pure overhead
(~9% win). **(2) Multi-GEMV batching:** a new `gemv_multi_warp_kernel` runs several *independent*
GEMV groups in one launch. Each group is a `GemvMultiDesc` (weight/input/output pointers, row
count, dtype mode, K-quant block count); a per-group **row prefix-sum** (`row_cum`) lets each warp
find its group (`while (row_cum[g+1] <= warp) ++g`). The kernel keeps the verified single-kernel
fast paths (Q8_0/Q4_K/Q6_K warp-per-row — loop bodies *duplicated* in, so the shipped single
kernels are untouched) and falls back to a generic warp-per-row dequant for the rest (Q5_K, BF16,
…). `Qwen4Weights::gemv_batch` manages persistent device buffers, dedups groups that share an
input (x uploaded once), and is env-gated (`TEZLLM_DEBUG_BATCH`); the CPU path stays bit-identical
(`gpu == None`).

`forward.rs` batches every truly independent group: SSM `qkvz`+`ba` (share x), full-attn `q/k/v`
(share x), MoE `gu` (16×Q4_K experts + 2×Q8_0 shared, share x, mixed dtype), MoE `downs`
(8×Q5_K + 1×Q8_0, per-group x, mixed dtype), PLE `key`+`value` (share emb). The router, the 4
hyper-connection GEMVs, block-out, and the head stay sequential singles (they depend on prior
results). Of the ~1400 per-token GEMV launches the independent ones now run as batches.

**Results (gfx1151, 64-token greedy, best/mean of 3):**

| Path | tok/s | vs prior |
|---|---|---|
| GPU hybrid (`bf3f9f4`) | 10.7 | — |
| + sync removal | 11.5 | 1.07× |
| **+ multi-GEMV batching** | **13.3–13.4** | **~1.25× vs hybrid** |

Decode tokens are **identical to the CPU oracle**; prefill top-1 = #11751 "Paris". The batching
gain is real but well below the ~34 tok/s the launch-count projection suggested — because launch
overhead was never the dominant cost. At 13.3 tok/s the engine moves ~1.8 GB/token in ~75 ms ⇒
**~24 GB/s effective, ~10% of the 240 GB/s roofline**, while a single Q8_0 GEMV in isolation runs
at 388 GB/s. The GPU idles ~85–90% of each token: the bottleneck is the **host↔device round trip
per layer component + the CPU-side SSM/attention/MoE/hyperconn/PLE logic**, not the kernels. The
only way past it is the full on-device port.

**A bug batching surfaced + a regression test:** first integration faulted (illegal memory access,
HIP error 700). Root cause: `row_cum` was built as per-group row *counts* (`[0,12288,64]`) instead
of a prefix sum — the kernel's group scan then ran away past the last group and read garbage
descriptors. Fixed to push the running cumulative total. Isolated with a new `examples/q4_batch_probe`
(real layer-0 tensors: single vs manual-multi vs `gemv_batch`); locked in by
`gemv_batch_uneven_groups_match_cpu` (verified: reintroducing the bug reproduces the fault).

### Decode hot-path campaign: profiling → parallel SSM → Q5_K fast path (2026-12-27)

After batching the bottleneck had shifted from launches to **CPU-side recurrence + a few slow
dtype paths**. This campaign profiled, then attacked the measured hot spots. Every step is
**bit-identical** end-to-end (decode text unchanged: "The capital of France is Paris. …").

**Profiling instrumentation** (`14cfb0f`, env-gated, silent in normal runs). `TEZLLM_PROFILE`
prints a per-phase report (wall / GEMV / CPU-only per SSM·attn·MoE·hyperconn·PLE·head);
`TEZLLM_PROFILE_CALLS` adds a per-call-type table (component · kind · rows · dtype · groups ·
avg µs · GB/s). Diagnostic (ignored) GPU tests measured: CPU load does *not* slow the GEMVs
(367–372 GB/s at 0–16 spin threads); a **fixed ~45–55 µs GPU wake penalty** after any idle gap
≥ 50 µs (not proportional to kernel duration); a tiny-kernel heartbeat removes most of it.

**The first profile (32 tok, 15.2 tok/s, 65.4 ms/token)** put the time in: ssm 26.3 ms (gemv 10.6
+ **cpu-only 15.7**), moe 19.0 (gemv 18.2), hc 11.3 (gemv 9.8), attn 5.5, head 2.7, ple 0.7. The
per-call table showed **MoE Q5_K down-projections at 30–34 GB/s** — the only K-quant without a
warp fast path — and the SSM recurrence running serially at ~4–6 GFLOP/s.

**(a) Persistent worker pool + parallel SSM** (`bb3efc6`). New `crates/core/src/pool.rs`: threads
created once at model load (per-call `thread::scope` costs 25–50 µs × 30 dispatches/token), the
calling thread is worker 0, condvar handshake with a **short-interval poll** (pure spinning steals
shared-power budget from the GPU on this APU — measured 15.6 → 6.4 tok/s; pure condvar pays
~100–300 µs wake latency). `ssm_layer`'s per-head L2-norm → gated-delta recurrence (32 v-heads ×
128×128 state) → gated RMSNorm now run in parallel across v-heads; every buffer is partitioned by
head with the same strided mapping, so each head's state block is private to one worker and the
arithmetic is exactly the serial loop's (**bit-identical**). ssm cpu-only **15.7 → 6.2 ms/token**.
Also landed: a 1×32 Q8_0 **heartbeat** kernel every 25 µs (`crates/hip/src/heartbeat.rs`,
`TEZLLM_HEARTBEAT=0` disables) to cut the wake penalty for the GEMVs that follow CPU-only sections
(~0.2 tok/s — small, but cheap). **14.6–14.8 → 16.4–16.5 tok/s.**

**(b) Q5_K warp fast path** (`d2c375a`). `q5k_warp_row_acc` mirrors the Q4_K loop (identical
12-byte scale unpack) with Q5_K's two differences: `ql` at `blk+48`, and a 5th bit from
`qh[l]` bit `(2g + sub-block parity)` making the quant **unsigned 0..31**. Every product stays
exact in fp32 (d·s: 17 bits, ·q: 22 bits), so the fmas round exactly once — same per-element values
as `dequant_at`; only accumulation order differs (the relaxation the Q4_K/Q6_K fast paths already
make). Host now sets `n_blocks` for dtype 13. **MoE gemv 46 → 77 GB/s** (0.62 → 0.37 s/32 tok).

| Step | tok/s (64-tok greedy, mean of 3–5) |
|---|---|
| multi-GEMV batching (`f49a678`) | 13.3–13.4 |
| + attention softmax fix (`cd82d58`) | 14.6–14.8 |
| + profiling/diagnostics (`14cfb0f`) | (measurement only) |
| + parallel SSM + heartbeat (`bb3efc6`) | 16.4–16.5 |
| **+ Q5_K warp fast path (`d2c375a`)** | **18.7–18.9** |

**Verification:** full workspace suite, 13/13 `tezllm-hip --ignored` (incl.
`gemv_multi_matches_cpu_reference` now exercising the Q5_K fast path vs refcpu, and
`gemv_batch_uneven_groups_match_cpu`), 2/2 core `--ignored` e2e (raw "Paris" + chat "Tokyo"),
and 5×64-token decode all bit-identical.

**Remaining hot spots (measured, per token at 18.8 tok/s ≈ 53 ms):** MoE gemv ~11 ms (batches at
65–100 GB/s), ssm gemv ~10.5 ms (single `ssm_out` [2048,4096] Q8_0 at 60 GB/s — occupancy-bound),
**hc gemv ~10 ms (160 single Q8_0 calls at 29–47 GB/s)**, ssm cpu-only ~6 ms (conv1d + state
shift + pool dispatch). The hc GEMVs are a **dependency chain** (`up.gemv` needs `lo` from
`down_inject.gemv`; attn → block → ffn is strictly serial), so they **cannot be batched** — the
earlier "batch hc's 4 GEMVs" idea is ruled out. Their 29 GB/s is **occupancy** (w_down_inject is
[260, 8192] → only 33 warp-blocks on 40 CUs); the fix is **split-K** (partition cols across blocks
+ reduce), a larger kernel change with reduction-order implications — future work, not landed here.
Attention CPU parallelization (16 independent heads × 10 layers) is only ~2–3 ms/token and pool
dispatch overhead (~50 µs × 10) eats most of it — marginal, deferred.

### Feasibility: is 100 tok/s physically possible on this box? (revised — measured)

The earlier analytical estimate (~1.7–1.8 GB/token, from ~3 B active params × ~0.56 B/param)
**undercounted**. The per-call profiler measures the real per-token GEMV weight traffic at
**~3.07 GB/token** — head full-vocab logits 0.42 + SSM 1.07 (30 × qkvz 26.9 MB + ssm_out 8.9 MB) +
MoE 0.89 + hyperconn 0.36 + attn 0.29 + PLE 0.04. Against the measured **240–246 GB/s** streaming
roofline, **100 tok/s would need ~307 GB/s — above the roofline, so it is not physically reachable
on this box** at this quant mix. The realistic ceiling at ~90% roofline (~220 GB/s) is **~72
tok/s**, and only with near-roofline GEMV efficiency on *every* shape (the occupancy-bound single
GEMVs — split-K — plus the on-device non-GEMV ops). At the current ~58 GB/s effective (3.07 GB /
53 ms) there is large headroom, but it is bounded by those small-GEMV occupancy limits and the
CPU-side recurrence, not by one fix. **Verdict: the honest target for Qwen4-35B-A3B-UD-Q4_K_XL on
gfx1151 is ~55–72 tok/s with the full on-device port; 100 tok/s needs less per-token traffic
(top-k head, lower-quant experts), not just faster kernels.** The kernels built here (vectorized /
warp / fused GEMV, full quant coverage, Q5_K fast path) are the direct prerequisite.

### Correctness oracle: llama.cpp

- **CPU build: working.** Qwen4-35B runs (32 threads): prompt 64.9 t/s, generation **26.2 t/s**
  (greedy, "The capital of France is" → the model's thinking-model continuation). This is the
  correctness reference for the port (per-component + E2E comparison).
- **ROCm build: compiles and runs, but GPU offload is 0%.** Built with `GGML_HIP=ON`,
  `AMDGPU_TARGETS=gfx1151`; qwen4exp generation 27.8–42.4 t/s but `rocm-smi` shows **GPU use 0%**
  throughout — ggml-hip does not offload to this Strix Halo iGPU (a known llama.cpp APU
  integration gap, not a hardware limit: tezllm drives the same GPU at 115–130 GB/s on Qwen3).
  So there is **no GPU oracle** on this box; the CPU build is the reference, and its ~26–42 t/s
  (≈65 GB/s effective) is consistent with the analytical estimate above.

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
6. ~~**Fused multi-pointer GEMV launches** (new, after the warp-per-row campaign): q/k/v and
   gate/up GEMVs are independent — one launch over concatenated row ranges (row-independent ⇒
   per-row bit-identical) cuts 108 launches/step and improves L2 locality between adjacent
   shapes.~~ **DONE** — opt 5 (commit `a94f21d`): load-time weight concatenation, 687 → 579
   launches/step, 46.0 tok/s best-of-3. The remaining in-sequence inefficiency (~130 vs 240 GB/s
   raw) is L2 thrash + per-kernel overhead; item 7 attacks both.
7. **HIP graphs** (new): 579 launches/step → 1 replay, with device-side token/pos indirection
   for the per-step-varying parameters. ~1 ms/token of launch overhead.

Each step must keep the `refcpu` golden reference within the 2e-3 tolerance gate (the vectorized
and warp-per-row kernels change accumulation order by ~1 ulp — accepted) and pass the E2E smoke
tests ("The capital of France is" → "Paris"; chat → "Tokyo") plus `cargo test --workspace`.

## Chat slowdown with growing context

Measured with `tezllm-cli run … --chat --max-tokens 128 --temp 0` and five
story prompts (Qwen3) / capital prompts (Qwen4, `--max-tokens 32`):

| | Before | After |
|---|---|---|
| Qwen3 decode tok/s, turns 1→5 | 38.3 → 17.7 | 40.6 → 36.3 |
| Qwen3 prefill tok/s, turns 1→5 | 52.5 → 18.9 | 52.7 → 39.8 |
| Qwen4 prefill tokens/turn | 29 → 233 (1.0 → 8.8 s) | 29 → 19 (1.0 → 0.72 s) |
| Qwen4 decode tok/s, turns 1→5 | 27.0 → 25.6 | 27.0 → 25.7 |

Qwen3: `attn_kernel` did a full-block `wave_block_sum2` reduction
(two `__syncthreads`) for every cache position, so attention cost grew
linearly per token. The replacement splits the position range into up to
16 tiles, one warp per (head, tile), lanes striding over `head_dim` with
warp-shuffle reductions and an online-softmax partial per tile; a second
warp-per-head kernel merges the partials in tile order. Correctness is
covered by `attention_online_softmax` (short path) and the new
`attention_split_k_long_context` (300 positions, head_dim 128, GQA 4:1).

Qwen4: `Qwen4ChatSession` reset and re-prefilled the whole conversation
each turn. It now tracks the fed token stream and forwards only the new
suffix (full reset only on re-encoding divergence), forwarding every
generated token so the recurrent state stays in sync. The think/answer
split matters: the template renders assistant turns as
`<think>{reasoning}</think>{content}`, so storing the reply as plain
content inserted a `</think>` the model never generated and broke the
prefix match; `Message::reasoning` preserves the split.

## Chat slowdown, round 2 (empty-tile NaN + two-pass attention)

The split-K fix above still drifted (47.2 → 35.4 tok/s over 15 "hello"
turns) and, past ~520 context tokens, produced all-NaN logits: the tile
count was capped at 32 while `chunk` was computed from the uncapped count,
so the last tile overshot the context and got a negative `npos`; the odd
tail branch then indexed `scores[-8]` and poisoned the partial. Fixed by
recomputing the tile count from `chunk` (no empty tiles) plus a kernel-side
guard that publishes a neutral partial for any empty tile. A grouped-by-KV-head
variant (one warp per KV head scoring all query heads) was tried and
reverted: fewer warps lost more latency hiding than the 4× fewer K/V loads
saved (~134 vs ~194 GB/s counted-once at pos 4095). The partial kernel was
also switched to a two-pass form (scores in shared memory, one `expf` per
position, `float4` K/V loads, two positions per iteration).

Fifteen-turn "hello" chat (default sampling) now runs 43.9 → 38.3 tok/s
decode with no NaN/crash (previously 47.2 → 35.4 and a sampler panic at
turn 11). The sampler also no longer panics on NaN logits: NaNs are demoted
to `-inf` and comparisons use `total_cmp`. Regression coverage:
`attention_split_k_capped_tiles` (seq 513–4096, Qwen3 geometry).

## Batched prefill (GEMM, T-015)

`TEZLLM_PREFILL_GEMM=1` / `--prefill-gemm` (default off, Qwen3 GPU only)
forwards the prompt in chunks of 8 with GEMM kernels: warp-per-row with B
accumulators, so each dequantized weight is reused across the chunk
(weight traffic ÷8). Norms, rope, KV writes, attention and SwiGLU stay
per-token; chunks are padded to 8 rows (padding never writes KV). Prefill
jumps 51 → 153 tok/s at 128 tokens and 49 → 145 tok/s at 512 tokens
(bench, `--max-tokens 8`, Qwen3-4B Q4_K_M); decode is unchanged. The
batched path reproduces per-token generation exactly (ignored test
`batched_prefill_matches_single_token`, plus `gemm_matches_cpu_reference`
in tezllm-hip for all 9 dtypes).

## GEMV warp kernels + speculative decoding (T-013)

The warp-per-row GEMV kernels now share the dual-accumulator range helpers
(2 independent accumulators, unrolled by 2 superblocks) instead of a single
serial FMA chain, and split-K also covers lm_head-scale rows (vocab, 2
splits). Decode improves ~44.5 → 47 tok/s on Qwen3-4B Q4_K_M (96-token
capital list, greedy). `TEZLLM_PROFILE=1` prints per-kernel-call durations
for tuning. Speculative decoding (T-013) is implemented as described in
`docs/TASKS.md`: flag-gated, output-identical, but a wash on Qwen3's varied
output — the draft model (Qwen4 MTP) is the real lever.

## fp16 KV cache (T-017)

`TEZLLM_KV_FP16=1` / `--kv-fp16` (default off, Qwen3 only) stores K/V as
fp16 with dedicated cache-write and attention kernels (fp32 scores and
accumulation). Output-identical to the fp32 cache; roughly neutral speed at
≤2048 tokens (GEMV dominates), halves KV memory (2.4 GB → 1.2 GB at ctx
8192).

## Why llama.cpp is faster (diagnosis, 2026-12-27)

Same Qwen3-4B Q4_K_M file on the same GPU: llama.cpp 71.6 tok/s decode vs
tezllm ~42–47 tok/s. Decode is ~86% GEMV, and every GEMV variant measured
saturates at ~110–150 GB/s against the 240 GB/s DRAM roofline — the gap is
effective bandwidth, not launch overhead (TEZLLM_SYNC=1 costs only ~15%) or
dot arithmetic: tried and reverted were an 8-warp-per-row float kernel
(28 tok/s), a sudot4 (`v_dot4_i32_i8`) kernel with per-32 int8 activation
quantization (median 42.1 vs 42.6 tok/s for the float path), and load
pipelining in the float Q4_K/Q6_K/Q8_0 helpers (neutral; unroll-4 spills).
llama.cpp's MMVQ differs structurally: 1 row/block, 8 warps split K,
activation pre-quantized to q8_1 (1 byte/value — 4× less x traffic through
L1/L2), and `vec_dot` using the `& 0x0F0F0F0F` nibble trick with `dp4a` for
both the dot and the sum. Closing the gap needs a proper MMVQ-style kernel
(T-019, flag-gated), not another tweak to the warp-per-row kernels.

## Status

- [x] Baseline benchmark harness (`tezllm bench`) — **done**.
- [x] Baseline numbers recorded (GPU + CPU) — **done**.
- [x] Bottleneck profiling (bytes + FLOPs) — **done**; raw roofline 240–246 GB/s measured.
- [x] Roadmap item 1: shared-memory scale-cache GEMV — **done** (~1.9×, bit-identical, verified).
- [x] Roadmap item 4: vectorized loads — **done** (opt 2: 17.1 → 32.1 tok/s).
- [x] Roadmap item 5: wave-shuffle GEMV reduction — **done** (opt 3).
- [x] Warp-per-row GEMV (opt 4) — **done** (decode 44.7–45.6 tok/s, 2.65× vs the 17.1 baseline).
- [x] Roadmap item 6: fused multi-pointer launches — **done** (opt 5: 46.0 tok/s, 579 launches/step).
- [ ] Roadmap items 2–3: fused/batched prefill, flash-attention tiling — **remaining**.
- [ ] Roadmap item 7: HIP graphs — **remaining** (the path from ~130 GB/s in-sequence to the
  240 GB/s roofline).
- [x] Qwen4-35B feasibility answer — **revised (measured)**: ~3.07 GB/token (per-call profiler), so
  100 tok/s needs ~307 GB/s vs the 240-246 GB/s roofline — **not reachable** at this quant mix;
  honest ceiling ~55-72 tok/s (on-device port + split-K small-GEMV work, or less per-token
  traffic). CPU oracle (llama.cpp) established at 26.2 tok/s; ROCm build runs but does not
  offload to this iGPU (0% GPU use — llama.cpp APU gap, not hardware). See "Qwen4-35B-A3B status".
- [x] Qwen4 Q8_0 warp-per-row GEMV — **done** (`e336a1c`): 3–3.8× on every Q8_0 shape
  (attn_qkv_gate 102 → 388 GB/s), the model's largest per-token cost.
- [x] Qwen4 first end-to-end GPU path — **done** (`bf3f9f4`): hybrid GEMV-on-device forward,
  **10.7 tok/s = 13× the 0.8 tok/s CPU baseline**, tokens identical to CPU, oracle-matched
  prefill top-1. Per-GEMV round-trip elimination (sync + batching) since LANDED — see
  "Multi-GEMV batching" above; on-device non-GEMV ops remain, toward the 170–180 GB/s 100 tok/s needs.
- [x] Qwen4 multi-GEMV batching + sync removal — **done** (2026-12-27): 10.7 → **13.3–13.4 tok/s**
  (64-tok steady, best/mean of 3), decode tokens identical to CPU, prefill top-1 "Paris". ~24 GB/s
  effective (~10% of roofline) while an isolated Q8_0 GEMV hits 388 GB/s ⇒ the GPU idles ~85–90% of
  each token; the bottleneck is the host↔device round trip + CPU-side logic, not the kernels.
  Remaining for 100 tok/s: full on-device port + engine integration.
- [x] Qwen4 decode hot-path campaign — **done** (2026-12-27): profiling (`TEZLLM_PROFILE`/
   `_CALLS`) → persistent worker pool + parallel SSM recurrence (`bb3efc6`) → Q5_K warp fast path
   (`d2c375a`). 14.6–14.8 → **18.7–18.9 tok/s** (64-tok greedy), every step bit-identical, MoE
   gemv 46 → 77 GB/s, ssm cpu-only 15.7 → 6.2 ms/token. See "Decode hot-path campaign" above.
- [ ] Qwen4 remaining: split-K for the occupancy-bound single GEMVs (hc 29 GB/s, ssm_out 60 GB/s)
   and the on-device non-GEMV ops (SSM conv1d/scan, attention, MoE dispatch, PLE) — the path from
   ~58 GB/s effective toward the ~72 tok/s ceiling. hc GEMVs are a dependency chain (not batchable).
- [x] Chat slowdown with context — **done** (2026-12-27): two causes. (1) Qwen3 GPU
  attention was one 256-thread block per head with a `__syncthreads` reduction per
  cache position, so decode fell 38.3 → 17.7 tok/s over five 128-token turns; replaced
  with split-K warp attention (one warp per head/tile, warp-shuffle reductions, a
  deterministic combine kernel; the block kernel remains for `pos ≤ 32`) — decode now
  holds **40.6 → 36.3 tok/s** over the same five turns, prefill 52.7 → 39.8 tok/s.
  (2) Qwen4 chat re-prefilled the whole conversation every turn (prefill 29 → 233
  tokens, 1.0 → 8.8 s); `Qwen4ChatSession` now keeps the recurrent state across turns
  and forwards only the new suffix (19 tokens, ~0.72 s per turn, decode steady at
  ~26 tok/s), splitting replies at `</think>` so re-rendering reproduces the fed
  tokens exactly. See "Chat slowdown" below.
- [x] Qwen4 performance campaign round 2 — **done** (2026-12-27): pinned staging buffers →
   split-K GEMV (deterministic two-phase partial+reduce, occupancy-bound small rows) + 2-accumulator
   ILP unroll of the warp kernels → device-resident SSM step (warp-per-row gated-delta recurrence,
   25 µs/step isolated) → device `hc_mix` (one round trip per mixer) → device-side MoE SwiGLU
   epilogue (`gemv_batch_to_device`/`gemv_batch_from_device`). 18.9 → **24.1 tok/s** (64-tok greedy,
   Qwen4-35B-A3B-UD-Q4_K_XL GPU), decode text identical at every step. Per-phase profile (32 tok):
   ssm 10.6 ms, moe 12.2 ms, hc 8.0 ms, attn 4.8 ms, head 2.8 ms per token. Remaining gap to 50
   tok/s is launch/round-trip overhead (each launch ~15-20 µs host-side) plus MoE/hc GEMV
   efficiency (76 / ~45 GB/s effective); MTP speculative decoding from `blk.40.nextn` is the
   multiplier needed to close it. `TEZLLM_DEV_SSM=0` / `TEZLLM_DEV_HC=0` / `TEZLLM_DEV_MOE=0`
   fall back to the host paths for A/B.

## 2026-12-27 — MMVQ Q4_K/Q6_K + HIP graphs (T-019, T-016)

Qwen3-4B Q4_K_M, `--gemv-mmvq` (Q4_K/Q6_K MMVQ, shared quantization):
96-token greedy decode 52–55 tok/s (baseline 42–47); `--hip-graphs` 51–53 tok/s
(neutral — host enqueues ahead of the GPU; GEMV bandwidth is the wall).
Per-shape async-cold bandwidth (back-to-back launches, clocks boosted;
`gemv_mmvq_bandwidth_shapes`): gate Q4_K 9728×2560 185 GB/s, q 202, down Q6_K
203, lm_head Q6_K 232 (roofline ~240–246). Q4_K gate/up ~190 GB/s is the
remaining gap; tried block 128–1024, quad-superblock unroll, branchless scale
decoding, shuffle header broadcast, `__ldcs` — all neutral or regressed.
Residual adds fused into RMSNorm (`rmsnorm_add`) on the decode path.

## 2026-12-28 — RMSNorm residual fusion fix (Qwen3 chat gibberish)

The `rmsnorm_add` fusion landed in db32f73 computed `(x + addend)` into the
norm output but never folded the addend back into the residual stream, so
from layer 1 on, every pre-norm saw the bare embedding instead of the
accumulated stream — coherent-looking stats, gibberish text (chat printed
blank/whitespace; plain prompt produced "France does not have a capital
city"). `rmsnorm_kernel` now folds `x + addend` back into `x` in place
(plain `rmsnorm` passes a null addend, so its `x` stays read-only), with a
unit test asserting the in-place stream update. Verified: "The capital of
France is Paris.", chat answers correctly, 96-token decode 53–54 tok/s
with `--gemv-mmvq`. All workspace + GPU test suites pass.

## 2026-12-28 — 2-rows-per-warp MMVQ experiment (T-019): neutral, reverted

Warp computing two rows with both rows' loads issued before either computes:
gate Q4_K async-cold 194 vs 187 GB/s (within noise), 96-token decode 53.7–54.0
vs 52.3–54.6 tok/s. Q4_K gate/up is instruction/latency-bound at ~190 GB/s in
this layout, not outstanding-load-bound. Kernel reverted; remaining untried
direction for Qwen3 GEMV is a full K-split rewrite (8 warps/block).

## 2026-12-28 — Qwen4 MTP draft (T-020): correct, draft quality good, per-token verification slower

`blk.40.nextn` draft block implemented (`Q4Nextn`, `forward_nextn`, own KV
cache, `mtp_decode` shared by `generate` and chat). Greedy output identical
to plain. Acceptance: 72% at k=1, 57% at k=4, 26% at k=8. Draft forward
~4.7 ms (head 2.8 ms incl. the 319 MB output GEMV, eh_proj 0.9 ms, attn
0.5 ms, ffn 0.5 ms) vs trunk ~34 ms. Per-token verification forwards every
token through the trunk once — same count as plain decode — plus the draft
overhead, so decode is 18.7–25.1 tok/s vs 29.8 plain at every k. Speedup
requires batched verification (GEMVs batched across the k drafted positions,
recurrent state stepped per position) — the next step for T-020.

## 2026-12-28 — Qwen4 batched verification (T-020): correct and scaling, still slower than plain

`forward_batch` forwards k tokens in one pass (GEMM projections, one
`gemv_batch` per MoE stage; recurrent state stepped per position) and
`mtp_decode` verifies each draft chain with one batched pass, rolling back
via a recurrent-state snapshot on rejection. Verified against
`forward_token_h` to 1e-5 (`q4_batch_verify` example); MTP output identical
to plain. Trunk batch scaling: k=1 40 ms, k=2 54 ms, k=4 85 ms, k=8
116 ms (69 tok/s at k=8). End-to-end decode, however, is still 17.4–19.4
tok/s (k=2–4) vs 28.3 plain: draft forwards (~4.3 ms each after batching
`eh_proj` 0.68 → 0.29 ms) plus rejection re-forwards eat the batch gain.
Per-layer profile shows the Qwen4 GEMV/GEMM kernels at only ~100–145 GB/s
(block ~103 GB/s, MoE `gemv_multi` ~60–85 GB/s) vs the 240 GB/s roofline,
so even perfect acceptance at k=4 costs 85 ms/round. Next lever is the
Qwen4 kernel bandwidth itself (new task T-021, `TEZLLM_QWEN4_GEMM_FAST`,
default off); batched verification then has room to beat plain.

## 2026-12-28 — T-021 fast sudot4 kernels: per-shape wins at B=1, end-to-end neutral

Implemented the T-019 MMVQ recipe for Qwen4: `gemm_q4k/q6k/q8_0_fast_kernel`
(warp-per-row, shared-staged int8 x, `sudot4` dots, B=1/2/4/8),
`gemv_multi_fast_kernel` (per-warp staging, constant-vector bias dots),
and `quantize_x8_rows_kernel`, wired behind `TEZLLM_QWEN4_GEMM_FAST=1`
(default off) into `gemm_rows` (B=1 only), single `gemv`/`gemv_from_device`,
`DevHc`, and `gemv_batch`, with per-error fallback to the plain kernels.
Correctness verified by new hip tests (RMS vs `refcpu`); greedy output
coherent with the flag on.

Async-cold bandwidth (4-matrix rotation, back-to-back launches, sync
once): fast wins at B=1 on several shapes — Q4_K 4096×2048 198 vs 187
GB/s, Q6_K 2048×2048 196 vs 133, Q8_0 512×2048 152 vs 91 — and loses
at B≥2 (Q4_K 4096×2048 B=8: 61 vs 101) and on Q6_K 2048×512 (95 vs
106). End-to-end Qwen4 decode is 27.8–28.0 tok/s with the flag vs 29.5
without: the per-warp staging and extra quantize launches eat the
per-shape wins on cold DRAM. The plain warp kernels are already near
the roofline on large shapes (Q8_0 2048×512: 212 GB/s).

Follow-up (same day): `gemv_multi_fast_kernel` now stages the
quantized input once per block when all warps share it, with a
block-uniform staging decision (inactive warps in a partial block
stage too — a per-warp decision left part of the shared tile
uninitialized, caught by a rows=37 debug test). `gemv_batch` fast
dispatch is row-capped at 1024 rows/group. Async-cold `gemv_multi`:
Q4_K 512×2048 87 vs 49 GB/s, Q6_K 2048×512 96 vs 48, Q8_0 512×2048
181 vs 75 (plain numbers vary run-to-run; large shapes Q4_K
4096×2048 still lose, 192 vs 221). End-to-end Qwen4 decode is now
30.1–30.2 tok/s with the flag vs 28.6–29.1 without (repeated runs).
Still open: a B≥2 GEMM tiling that does not re-stage per token, and
re-measuring T-020 MTP with the flag on.

Follow-up (same day): fast GEMM kernels rewritten with 2048-col
tiles, no `sqsum` pass (constant-vector bias dots), dual
accumulators. Q6_K 2048×2048 now wins at every B (219/128/77 vs
125/110/45 GB/s), so `gemm_rows` uses the fast path for Q6_K at all
B; Q4_K B=1 switched to direct L2 int8 loads (218 vs 210 GB/s).
Q4_K fast still loses at B≥2 (76 vs 98 GB/s at B=8): disassembly
shows the fast kernel is instruction-equivalent to the plain warp
GEMM (4 `v_dot4` + 4 FMAs per token per superblock vs 8 FMAs; x is
L2-resident either way), so `sudot4` cannot beat the plain kernel
batched — Q4_K stays B=1-only. MTP k=4 with the flag on is 19.0
tok/s vs 30.3 plain; draft forwards dominate. T-021 stays open;
the remaining lever for MTP is cheaper drafts, not GEMM kernels.

## 2026-12-28 — T-019 Q8_0 MMVQ landed

`gemv_q8_0_mmvq_kernel` (128-value chunks, signed int8 weights dotted
directly via `sudot4`, no bias term, no shared byte-sum staging),
dispatched for `cols % 128 == 0` behind `TEZLLM_GEMV_MMVQ=1` /
`--gemv-mmvq` (default off). Correctness verified by
`gemv_mmvq_matches_cpu_reference` (RMS vs `refcpu`); async-cold
bandwidth 212–215 GB/s on gate/down shapes (near the 240 roofline).
The Qwen3-4B Q4_K_M file has no Q8_0 tensors, so Qwen3 decode is
unchanged (53.5 vs 46.6 tok/s with the flag); Q8_0 coverage matters
for Q8_0 GGUF files. The remaining T-019 item is the llama.cpp-style
K-split rewrite (8 warps/block, shared-memory partials).

## 2026-12-28 — T-019 K-split tried and reverted

A llama.cpp-style K-split Q4_K MMVQ kernel (1 row/block, 8 warps
split K round-robin, shared-memory partials) measured 86–131 GB/s
async-cold vs 97–269 GB/s for the warp-per-row kernel on the same
shapes (gate Q4_K 86 vs 183, q 97 vs 240, o 131 vs 269). One row
per block stages the full x for a single row of work, so staging
amortization is 16× worse than warp-per-row (16 rows/block). The
warp-per-row design stands; per-shape async-cold bandwidth already
matches llama.cpp's effective ~178 GB/s, so the remaining decode
gap (53.5 vs 71.6 tok/s) is not a GEMV-layout problem on this
hardware.

## 2026-12-28 — T-020 draft sweep, B=8 batch caps, draft hc on device

Fixed `--draft-tokens` (was `usize` default 2, so `--draft-tokens 2`
was indistinguishable from unset and forced to 4; now `Option<usize>`).
k sweep, 32 tokens, `TEZLLM_QWEN4_GEMM_FAST=1`: k=1 16.1, k=2 20.3,
k=3 17.5, k=4 19.0, k=6 12.1, k=8 10.7 tok/s vs 30.1 plain. k=2 wins
(74% acceptance vs 57% at k=4); MTP default draft length is now 2.
k=8 previously panicked (`MAX_BATCH_GROUPS` 128 / `MAX_BATCH_Y`
131072 exceeded by MoE at B=8: 144 gate/up groups, 147456 down rows);
caps raised to 256 / 262144 with strided descriptor staging in both
`gemv_multi` kernels. Draft `hc_mix` now uses the device `DevHc` path
(host fallback otherwise); neutral (head GEMV ~2.3 ms of ~3.5 ms per
draft dominates). New CLI flag `--qwen4-gemm-fast` for
`TEZLLM_QWEN4_GEMM_FAST=1` (was env-only); README documents all CLI
and runtime flags.

## 2026-12-28 — T-022 Qwen4 batched prefill

`TEZLLM_QWEN4_PREFILL_BATCH=1` / `--qwen4-prefill-batch` (default off):
`bench` prefill 32 tok 30.3 -> 50.8 tok/s, 128 tok 29.1 -> 49.6 tok/s
(1.7x); `run` 27-tok prompt 30.8 -> 52.7 tok/s. MTP prefill 27 -> 40
tok/s (draft seeding still per token). Decode unchanged (~30 tok/s).
Gufo reference: ~3,500 tok/s prefill on the same hardware — the gap is
GEMM width (chunk 8 vs WMMA), not prefill structure.

## 2026-12-28 — T-023 prompt-lookup + T-024 adaptive MTP (flags off)

Prompt-lookup (`TEZLLM_QWEN4_LOOKUP=1`, >=4-token match, default draft
8): capital prompt 94% acceptance, 29.8 vs 28.5 plain; cities prompt
31-44% acceptance, 22.6-25.9 vs 28.4 plain. Adaptive MTP
(`TEZLLM_MTP_ADAPTIVE=1`): repetitive prompt cap 4 = 22.7 vs fixed
k=4 18.0 / k=2 20.6; capital prompt cap 4 = 19.1, cap 8 = 20.1 vs
fixed k=2 19.7. Both stay off by default; neither beats plain Qwen4
decode (~30 tok/s).

## 2026-12-28 — MoE-shape kernel bandwidth (plain wins)

New `gemv_multi_moe_shape_bandwidth` hip test, async-cold, real Qwen4
shapes: gate/up 18x512 Q4_K cols 2048 (shared input) plain 232 vs
fast 181 GB/s; down 9x2048 Q5_K cols 512 plain 169; Q6_K down plain
144 vs fast 111. Plain `gemv_multi` wins every MoE shape. Per-phase
profile: MoE wall ~12 ms/token vs ~4.4 ms of kernel time at these
rates — decode is serialization-bound by per-layer D2H round trips,
not kernel bandwidth.


## 2026-12-28 — T-025 fused QK front-end

`qk_norm_rope_cache` (fp32 + fp16 variants) replaces 6 launches/layer
(2 rmsnorm + 2 rope + 2 cache_write) with 1, behind `--fuse-qk` /
`TEZLLM_FUSE_QK=1`, default off. Hip test vs separate launches passes.
Qwen3-4B, `--gemv-mmvq`: 64-token decode 57.7 vs 55.2 tok/s (flag on vs
off). First measurable win from launch reduction; Phase 2 (T-026) next.


## 2026-12-28 — T-026 single MMVQ launch per group (neutral)

Descriptor-based `gemv_mmvq_group_kernel` (Q4_K/Q6_K, shared device row
functions), behind `--gemv-group` / `TEZLLM_GEMV_GROUP=1`, default off.
Hip test: correctness vs per-tensor preq passes; QKV async-cold 240 vs
237 GB/s. End-to-end 64-token decode within noise of per-tensor (53–55
tok/s both ways). Launch reduction alone is not the wall; T-027 next.


## 2026-12-28 — T-027 2 warps per row for Q4_K (neutral)

`gemv_q4k_mmvq_2warp_kernel`, behind `TEZLLM_MMVQ_2WARP=1`, default off.
Hip test passes; isolated gate 302 vs 259 GB/s is L2-inflated (same
buffer, above the 240 roofline). End-to-end 64-token decode 56.4 vs
56.3 tok/s (with --gemv-mmvq --fuse-qk). No end-to-end gain; T-028
(persistent kernel) is the remaining lever.


## 2026-12-28 — T-028 persistent GEMV fallback (neutral)

Cooperative-launch API exists (HIP 7.1), but the full per-layer
cooperative kernel was not built. The fallback persistent Q4_K GEMV
(one block stages x once, loops over rows) landed behind
`TEZLLM_PERSISTENT=1`: decode 47.9 vs ~55 tok/s flag off. Staging
amortization was not the bottleneck. Campaign result: fuse-qk is the
only end-to-end win (+2.5 tok/s); group/2warp/persistent are neutral
and stay flag-off.


## 2026-12-28 — T-030 weight read-ahead (negative)

gufo-inspired read-ahead (one word per 64-byte line, non-blocking side
stream) behind `--readahead` / `TEZLLM_READAHEAD=1`, default off. A
blocking stream serialized the pipeline behind the prefetch (44 tok/s);
non-blocking fixed that but no slice size beat the baseline in
interleaved runs (54.7/50.8/49.0 vs 51.3/48.5/49.2 at 4 MiB; 1-12 MiB
all level or slower). tezllm's idle DRAM windows are fragmented across
~10 kernel boundaries per layer and the prefetch contends with the
bandwidth-bound QKV/o GEMVs. Keep off; T-029 (sketch-screened head,
which reduces bytes instead of overlapping them) is the better fit.


## 2026-12-28 — T-029 screened greedy head (gufo sketch)

2-bit dithered sketch of the Q6_K lm_head (151936x2560, 109.4 MB vs
319 MB full) behind `--head-screen` / `TEZLLM_HEAD_SCREEN=1`, default
off, greedy only. Scan = transposed codes + sudot4 bit-planes (gufo's
head_sketch.hpp design); threshold from the best-nominated row's exact
MMVQ logit; exact pass only for rows whose upper bound reaches it
(43-6834 of 151936 rows on real prompts; cap 4096 with full-head
fallback). Single device round trip per token; exact values are
bit-identical to the full GEMV, so greedy text is unchanged (96-token
diff clean; chat answers correct).

Alternating A/B (TEZLLM_PHASES forward time, 32 tokens, one pair per
line, machine drifting ~10% during the session):
  screened 542.7 / 576.9 / 610.2 ms  vs baseline 569.8 / 592.0 / 612.5
  screened 539.4 / 568.1 / 577.8 / 590.5 vs baseline 561.8 / 575.6 / 593.6 / 591.6
Screened wins every pair; mean ~12 ms/32 tok ~= 0.4-0.5 ms/token
(~+1.5 tok/s at 55). The full path costs ~1.5 ms/token (lm_head GEMV
~1.37 + 607 KB D2H + host argmax); the screened path ~0.9 (scan
~0.55-0.6 ms for 109 MB + threshold/candidates/exact + one sync).
Earlier scalar-extraction scan measured ~1.6-1.8 ms (load-port bound
on 389M byte loads) and was NET SLOWER than the full head — the dp4a
bit-plane form is what makes it pay.


## 2026-12-28 — T-031 dynamic split-K attention tiles

The split-K attention grid was fixed at 32 tiles/head even at
position 40, launching 1024 mostly-idle blocks per layer (~39 us/layer
at pos 100, ~1.4 ms/token of mostly fixed cost at bench depths).
`n_tiles` is now a kernel parameter (chunk derives from the
device-side pos, so any count covers the live span and captured HIP
graphs stay correct); the host picks `ceil((pos+1)/16)` up to 32.
Attention per call: pos 32 0.046->0.023 ms, pos 100 0.044->0.028,
pos 300 0.048->0.036, pos 600/1500/3000/4095 unchanged. Estimated
-0.7 ms/token in the 64-token decode regime. The changed tile
partition reorders the combine sum, so near-tie greedy tokens can
flip (one token in the 96-token probe differs); hip attention tests
validate against the CPU reference at all tile counts.

Screened-head cost (hip probe, real 151936x2560 lm_head shape, 20
back-to-back launches): full-head GEMV 1.369 ms vs screened pipeline
0.815 ms (scan 0.758 + threshold/candidates/exact ~0.06) — a 0.55 ms
GPU saving plus the smaller D2H (607 KB -> ~50 KB) and host argmax
(151936 -> ~2k entries). End-to-end A/B at this effect size is
drift-dominated (within-pair thermal drift ~0.4-0.5 ms/token), so the
probe numbers are the record. `bench` 32-token decode with
`--gemv-mmvq --fuse-qk --head-screen`: 56.4 tok/s.

## 2026-12-29 — T-032 Qwen4 device-resident decode

`res_hc` now stays on the device for the whole decode step: one residual
upload at token start, the PLE round trip (layer 1), one qkv download +
attn_out upload per full-attn layer (the KV cache is host-resident, so
attention math stays host — extracted as `attn_core`, shared with the
round-trip path so the bits cannot diverge), and the final logits +
residual downloads. ~27 syncs/token vs ~160. New bit-exact kernels:
`hc_combine_kernel` (res += block_out * 2*sigmoid(inject)) and a fused
one-launch `moe_router_kernel` — softmax, top-8 of 256, clamped-sum
weights, shared-gate sigmoid, and the gu/dn `gemv_multi` descriptors —
so the host never sees expert logits; `dev_expf_glibc` (constant-table
expf, bit-exact vs glibc on 702k adversarial inputs) backs both. The
hybrid-path keep-awake heartbeat (~1 launch/25 us, ~1360/token) is now
dropped whenever the device path is active — it queue-serialized against
decode for ~2.7 ms/token.

First cut was SLOWER than baseline (27.0 vs 30.6 best, heartbeat on):
GPU-timeline span == wall (event-pair timers, 640-deep pool) proved the
step GPU-bound, and per-phase attribution put 17.7 ms/token in MoE —
`moe_router_kernel` alone was 179 us/launch (stage bisect: 173 us in the
serial top-k scan + serial shared-gate dot). Rewritten bit-exactly:
top-k as a parallel lexicographic-max reduction over (prob desc, index
asc) — a total order, so any tree reproduces the serial tie-break — and
the dot's products parallelized into shared memory with the exact left
fold kept on thread 0: 179 -> 21.8 us/launch, `moe_router_bit_exact_vs_host`
still clean (ids/tie-break, weights, cums, all 27 descriptors).

Qwen4-35B-A3B, 64-token greedy decode, best/mean of 3 (heartbeat gating
on by default now):
  baseline (round-trip path)   29.8 / 29.6
  device path, pre-fix         27.0 / 26.9   (heartbeat on; 29.2 with it off)
  device path, final           35.2 / 34.9   (+18%)
Post-fix GPU phase attribution (ms/token, TEZLLM_T032_STATS during
diagnosis; span ~= wall, so all of it is kernel time):
  ssm 6.97 | moe 10.41 (gu 3.54, dn 2.94, router_gemv 1.23,
  router_kern 1.41, swiglu 0.24, reduce 0.29) | hc 4.83 (82 mixers,
  ~6 launches each) | attn 2.60 | head 2.54 | ple 0.66 | combine 0.63
Honest gap: the >=45 bar is not met. The remaining token is dominated by
bandwidth-bound GEMVs (gu ~122, dn ~89, ssm_out/qkvz ~150 GB/s in
sequence) and the hc chain's launch count — kernel-bandwidth work
(T-021 territory), not orchestration; the ~41 tok/s ceiling estimate
from the phase budget holds. Correctness: greedy byte-identical on 3
prompts (96 tokens, temp 0) and on all 4 kill-switch configs
(TEZLLM_DEV_RES/MOE/HC/SSM=0 -> round-trip path, identical text);
38/38 hip --ignored GPU tests pass serially (gemv/gemv_mmvq tolerance
tests flake under parallel load, pass alone — pre-existing). Qwen3-4B
unchanged: 59.9 best with --gemv-mmvq --fuse-qk --head-screen,
"The capital of France is Paris."

## 2026-12-29 — T-033 Qwen4 decode GEMV bandwidth gap (partial)

Target was >= 42 best tok/s; landed the router fixes and a full attribution, but the bar
is structural and NOT met: **best 38.3 / mean 38.0** (from T-032's 35.2 / 34.9). Within
the +-1.5 bench noise of the 37.2 / 36.4 seen mid-work; this run was cool.

**Router (the win, ~-0.9 ms/tok).** Two bit-exact-or-padded changes to the MoE router
path. (1) `TEZLLM_QWEN4_ROUTER_PAD` (default-on): F32 router rows repacked at a +512 B
pitch (`tezllm_gemv_pitch` / hip `gemv_pitch` / pitch-aware weights.rs entry points).
In-seq router_gemv 1.23 -> 0.76 ms/tok; the harness A/B is causal (PAD=0 reproduces the
30.1 us baseline exactly, PAD=1 -> 19.3 us), though the bench delta is inside noise.
(2) `moe_router_kernel` rewritten: the old topk's `__shfl_xor_sync` lowers to
ds_bpermute + convergence scaffolding on gfx1151 (~5.6 us); replaced with rank-counting
(`rank(t) = #{f : p_f > p_t || (p_f == p_t && f < t)}` over an LDS-broadcast prob — pure
VALU, no shuffles/barriers, bit-exact by construction incl. ties), a depth-4 pipelined
gate fold, and a wave-separated fold/rank fork (a divergent if/else SERIALIZES within a
wave64, so the fold runs alone on thread 192 and experts 192-255 are ranked by threads
0-63 as a second scan). In-seq router_kern 1.41 -> 0.96 ms/tok (34.7 -> ~25 us/launch;
standalone real p50 25.1 -> 18.0). `moe_router_bit_exact_vs_host` clean with injected
ties.

**Attribution — the headline gap was not what it looked like.** MoE down (Q5_K, ~96-100
GB/s in-seq) is NOT dequant-ALU bound. Same-shape controls added to
`gemv_multi_moe_shape_bandwidth`: Q5_K at gu's 8-blocks/row shape reaches 256.6 GB/s
(beating Q4_K's 233.9), while both dtypes collapse to ~150-168 at dn's 2-blocks/row
shape. The ISA shows the `j0<4` scale branch already if-converted to v_cndmask (no
divergence), and a no-butterfly build moved dn only 167.6 -> 190.4 (+14%). So dn's gap is
the 2-blocks/row STRUCTURE — per-row fixed overhead + limited ILP — attackable only by
2-rows-per-warp interleaving, which is risky (VGPR 95 sits at the 96 cliff; ~+8 VGPR would
drop occupancy 5 -> 4 waves/SIMD) for ~-0.4 ms. Not attempted.

Fresh attribution (ms/tok, `TEZLLM_T033_STATS=1`, instrumented 24.89 / wall 28.76 / gaps
3.87): qkvz+ba 4.32 | gu 3.46 | dn 2.85 | head 2.37 | hc down 2.02 / up 2.00 | ssm_out
1.55 | attn qkv 1.16 / wo 0.53 | router_gemv 0.76 / kern 0.96 | ssm step 1.16 | swiglu
0.25 | reduce 0.29 | hc combine 0.54 | ple 0.67. qkvz/gu/head/ssm_out/attn are all AT the
DVFS-adjusted cold ceiling (~0.85x of the cold-pool rate; the uniform in-seq/cold ratio
is clock scaling + a ~5 us per-launch frontend floor). The only in-scope GEMV levers left
are dn row-batching (~-0.4 ms, risky) and the hc launch floor (81 hc_up + 81 hc_down
launches/token, ~5 us floor each — needs batching/fusion, i.e. orchestration). Realizing
BOTH reaches only ~40 tok/s; >= 42 needs the ~594-launches/token floor + small-kernel
overhead attacked (fusion / HIP-graph, out of scope) — consistent with T-032's ~41 tok/s
ceiling estimate.

Correctness: greedy byte-identical (543-byte smoke, `--temp 0` — note the CLI defaults to
temp 0.6 / top_k 20, so every greedy check must pass `--temp 0`); `cargo test --workspace`
green; `tezllm-hip --ignored` 43/43 pass serially (gemv correctness, router bit-exact,
hc_combine/dev_expf bit-exact, all bandwidth tests). Qwen3-4B unchanged: 60.5 best with
`--gemv-mmvq --fuse-qk --head-screen` (59.0-61.5 band), "The capital of France is Paris."

## 2026-12-29 — T-034 Qwen4 screened greedy head (port of T-029)

2-bit dithered sketch of the Qwen4 lm_head (248320x2048 Q6_K, 1680 B/row;
143 MB sketch vs 417 MB full) behind `--qwen4-head-screen` /
`TEZLLM_QWEN4_HEAD_SCREEN`, **default ON** (kill switch `=0`), greedy only.
Reuses the T-029 `hs_*` kernels unchanged; a new `qwen4/head_screen.rs`
(`Q4HeadScreen`) adds the Qwen4 plumbing on the T-032 device-resident path:
quantize the head-mixer output on device (`quantize_x8`), bound every row from
the sketch, exact MMVQ logits only for rows that can still win, one small
round trip per token; overflow (cap 4096) falls back to a full
`gemv_mmvq_preq` over the same quantized x. Bound/threshold/exact all run
through `mmvq_q6k_row`, so the screened argmax is the full-MMVQ-head argmax by
construction (screened-ON vs the default warp-kernel head is the empirical
identity the reference gate checks).

Sketch build at load: **63-65 ms, 143 MB** device-resident. Head phase (T-033
`S_HEAD`, q4_gpu_generate, 16 collected tokens): **2.44 → 1.10 ms/tok**; token
wall **29.14 → 27.19 ms/tok** (the screened step also skips the ~1 MB logits
download). Real-prompt candidate counts **3-636 of 248320** rows (zero overflow
at cap 4096); the scan dominates (~1.1 ms reading the 143 MB sketch).

Qwen4-35B-A3B decode bench (64 tok x 3 iters, prefill 128, GPU): baseline
(full-head warp GEMV) **36.2-36.4 best / ~36.2 mean**; screened **42.0-42.7
best / 41-42 mean sustained** (+16-18%, peak ~1520 GB/s effective). The first
post-idle run reads ~40.4 while clocks ramp. This machine runs ~6% below the
mission's reference GPU state (baseline 36.3 vs the 38.8 reference), so the
relative win is the robust number; 42+ clears the stretch bar.

Correctness: 3x96 greedy tokens **byte-identical** with the screen live (smoke
"The capital of France is" 27-tok prefill; bat-and-ball CRT 63 tok;
Diocletian East/West Rome 142 tok) — the screen genuinely runs on the chat path
(`decode_until_stop` screens every forward and regenerates the turn's tail
logits from the resident head-mixer output via the same warp GEMV the
unscreened path uses, so the next-turn seed is exact). Sampling / MTP /
prompt-lookup bypass the screen (`screen_ok` gate). `cargo test --workspace`
green; `tezllm-hip --ignored` **45/45** serial, incl. two new Qwen4-shape tests
(cost + consistency: screened argmax == full-MMVQ argmax on 4 inputs at
248320x2048 with the cap lifted to the row count). Qwen3-4B unchanged: "The
capital of France is Paris." with `--gemv-mmvq --head-screen`, bench **59.4
best** (59.0-61.5 band).

## 2026-12-29 — T-035 Qwen4 fused hyper-connection mixer (partial)

The per-launch HC chain cost 485 launches/token (80 trunk mixers x 6: rmsnorm,
down split-K main+reduce, inject, up silu GEMV, gated mean; + the head mixer x
5). T-035 collapses each mixer into ONE launch (`hc_mix_fused_kernel`, 485 ->
81): four work-stealing phases — rmsnorm, down split-K GEMV + shared-memory
reduce + inject split, up silu GEMV, gated mean — in a single 160x256 grid
with the gufo-style counter protocol (take loops via `atomicAdd`, done-count
barriers, last block out resets; no co-residency needed). Every phase repeats
the kernel it replaces verbatim (lane mappings, chunk ranges, reduce
butterfly), so the fused path is bit-exact by construction. Host guards
mirror `launch_splitk` exactly (Q8_0, splits in {2,4,8}, tile-fit rules);
shapes that do not qualify fall back to the chain. Opt-in behind
`TEZLLM_QWEN4_HC_FUSED=1` (default stays the chain until the perf bar below
is met; `=0` forces it back).

Tuning that mattered: phase completion was published per tile (a
`__threadfence` + atomic each) — the dominant protocol cost. The phase-3
barrier only consumes the running total and its release is set by the last
tile either way, so publish once per block instead: fused kernel **60.5 ->
55.6 us/mixer** (p50 55.3, p90 57.2, n=1296; 4.50 ms/tok).

Measurements (2026-12-29, clean window — flash_serve absent, MemAvailable
118 GB; sclk 602 idle -> 1609 boost):

- Stats harness (`TEZLLM_T033_STATS=1`, 32 tok, alternating F/P/F/P, same
  binary): token wall **26.90 vs 27.71 ms/tok per-launch (-2.9%)**,
  reproducible. hc slots: fused 4.50 + combine 0.54 ms/tok vs per-launch
  down 2.03 + up 2.03 + combine 0.53 plus ~1.2 ms/tok of rmsnorm/inject/mean
  kernel time and launch gaps (uninstrumented+gaps 3.57 -> 2.37).
- 64-tok bench (`TEZLLM_PHASES=1`): parity within noise. Balanced 8-run A/B
  means 40.7 (per-launch) vs 40.75 (fused); sustained 128x4 pairs read
  41.3/41.4 vs 40.6/40.7; identical code swung 39.3-42.3 across the session
  (DVFS drift exceeds the effect). Today's best: 42.3 per-launch, 41.9 fused.
- Qwen3-4B unchanged: "The capital of France is Paris."; **60.4 best** with
  `--gemv-mmvq --fuse-qk --head-screen` mid-session (59.0-61.5 band). The
  final-binary revalidation read 57.5-58.6 best in a later window ~3-4%
  slower; a same-window old-vs-new A/B is identical (HEAD 58.1/57.5 vs
  T-035 57.7/57.7 best), so the band miss is machine drift, not the change
  (cf. the T-034 machine-state note).

Why the task bars (hc phase <= 2.5 ms/tok, bench >= 44.5 best) are NOT met:
the HC GEMVs themselves run ~90 GB/s (4.5 MB/mixer in 55.6 us) — latency-bound
at their shapes, consistent with T-033's cold-ceiling finding — and fusion
removes the launch floor/gaps (~0.8-1.2 ms/tok at harness level) but not GEMV
time. The CLI decode path's pipelining already hides most of the per-launch
gap, so the -2.9% harness win does not fully transfer to the bench. The
remaining lever is GEMV efficiency at the real shapes (split count / vector
width / occupancy) — a separate exercise, since split changes move the reduce
order and greedy identity must be re-verified. T-035 stays open with that
note; the fused path is bit-exact and ready to default-on once the bar moves.

Correctness: greedy byte-identical on all 8 captured refs (smoke/CRT/coding/
Rome x screening ON/OFF) with the fused path live AND with the kill switch;
`hc_mix_fused_bit_exact_vs_per_launch` on real Qwen4 shapes (trunk 260x8192
inject + head 256x8192 no-inject, two launches on one ctl buffer to prove the
counter reset); `cargo test --workspace` green; `tezllm-hip --ignored` green
serially. Launch-count evidence (485 vs 81) captured via a temporary
kernel-side counter + asserting test, removed before commit.

## 2026-12-29 — T-036 Qwen4 HC GEMV efficiency at real shapes (partial)

T-035 left the fused mixer at ~55.6 us/mixer (~90 GB/s effective, latency-
bound) with the HC phase at 5.04 ms/tok. T-036 diagnosed the gap at the real
shapes (trunk down [260, 8192] + up [8192, 256] Q8_0, 4.5 MB/mixer) with
standalone async-cold probes and landed two bit-exact kernel wins shared by
the fused and per-launch paths:

- **Stage 1 — pipelined payload loads:** a Q8_0 lane-chunk payload is 2x
  uint16; combine them into one uint32 load (`q8_load_payload4`) and
  software-pipeline the chunk loop 2 pairs deep (load-ahead for the next pair
  while dequanting the current), FMA order pinned. Fused regs 87 -> 72;
  no-split down warp +57% standalone.
- **Stage 2 — silu hoist:** the fused P1 (down) reduce epilogue already holds
  `v * inv`; store `silu(v * inv)` into `lo_inject[0..up_cols)` there so P2
  (up GEMV) runs the plain `q8_warp_row_acc` with no activation branch. Fused
  regs 72 -> 52.

Both bit-exact vs the per-launch chain on trunk 260x8192 (inject) and head
256x8192 (no-inject); `hc_mix_fused_bit_exact_vs_per_launch` extended (the
`hc_lo` kernel as the silu oracle).

Measurements (2026-12-29, contested window — flash_serve resident, ~4/6 model
loads OOM; absolutes unreliable, p50/alternating only):

- Stats harness: hc 5.04 -> **4.58 ms/tok** (fused 4.04 @ ~50 us/mix mean +
  combine 0.54); token wall **26.50 vs 27.03 ms/tok per-launch (-1.97%, 1
  clean pair)** — gate 2's >= 3% not reproducibly met.
- Clean-window standalone probes (roofline cold ~187-192 GB/s): work-stealing
  fused best s4g160 **38.8 us/mix**, s2g160 41.3; static-stride s2g80 33.2,
  s2g160 36.4. P1 down GEMV = 180 GB/s (96% of the cold roofline). Pure take
  protocol ~5 us of a 36.6 us launch (skip-ALL residual 11.7 us); phase
  marginals P0 4.6 / P1 12.6 / P2 9.3 / P3 ~0 us. In-prod HC GEMV 90-105 GB/s
  vs 108-135 standalone; the one big head launch hits 124 GB/s.

Why the bars (hc <= 3.5 ms/tok, wall >= 3%) are NOT met — gate 1 needs fused
<= 36.5 us/mix in production (3.5 ms = fused x 81 + combine 0.54):

- The best work-stealing config is 38.8 us standalone — above the bar with a
  ZERO production gap, and production is strictly worse than standalone.
- Static-stride assignment (33-36 us, the only variant that fits) deadlocks
  whenever grid > effective co-residency: 48.5 s hang -> device reset -> HIP
  719. With flash_serve co-residency is in [160, 240) vs the theoretical 320;
  grid=160 never crashes, 240/320 crash deterministically even as the first
  launch. Work-stealing is deadlock-free at ANY grid by design (resident
  blocks claim all items) — that guarantee is preserved; static is
  unshippable as a default.
- Combine-fusion is impossible: `hc_combine` consumes the attention/SSM/MoE
  block output (the block runs between mixer and combine).
- Config sweep (splits {2,4} x grid {80,160}) found no production winner.

The kernel is at its bandwidth floor for this design: the only way past it is
smaller HC weight bytes (K-quant/AF4-class compression halves the 4.5 MB/
mixer) — a new lever, out of T-036's scope. T-035+T-036 stay open; the fused
path remains opt-in (`TEZLLM_QWEN4_HC_FUSED=1`), default stays the chain.

Correctness: greedy 24/24 byte-identical vs the T-035 refs (default/fused/
kill-switch x screening ON/OFF x 4 prompts); `cargo test --workspace` green;
`tezllm-hip --ignored` 46/46 serial; Qwen3 "Paris." smoke green. All T-036
diagnostic scaffolding (probe test, diag FFI, grid/splits env overrides)
removed before commit.
