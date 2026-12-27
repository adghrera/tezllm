# tezllm benchmarks — baseline + GEMV optimization (T-011)

This is the **performance record** for the P4 milestone (T-011). It records the baseline
throughput and memory traffic of the correctness-first engine, profiles where the time and bytes
go, and tracks the optimization roadmap. **Roadmap item 1 (shared-memory scale-cache GEMV) has
landed: a bit-identical ~1.9× speedup** — see "Optimization 1" below. The baseline numbers are
kept as the reference point: **measure against them, don't regress them.**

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
   Helps long contexts.
4. **Vectorized loads** (`int4`/`float4`) for coalesced weight/activation reads, once (2)–(3)
   land. (Less urgent now: the K-quant byte reads are already warp-coalesced, and post-(1) the
   bottleneck is shared-memory/compute, not DRAM.)
5. **GEMV reduction** — `block_sum<128>` costs 7 `__syncthreads` per row; a warp-shuffle pre-reduce
   (wave-aware) could cut it, but trades against the deliberate wave-agnostic design.

Each step must keep the `refcpu` golden reference bit-exact and pass the E2E smoke tests
(`crates/core/tests/e2e_generation.rs`: "The capital of France is" → "Paris", chat → "Tokyo")
plus `cargo test --workspace`.

## Status

- [x] Baseline benchmark harness (`tezllm bench`) — **done**.
- [x] Baseline numbers recorded (GPU + CPU) — **done**.
- [x] Bottleneck profiling (bytes + FLOPs) — **done**.
- [x] Roadmap item 1: shared-memory scale-cache GEMV — **done** (~1.9×, bit-identical, verified).
- [ ] Roadmap items 2–5: fused/batched prefill, flash-attention tiling, vectorized loads, GEMV
  reduction — **remaining** (the open-ended P4 tuning; item 2 is the biggest structural win).