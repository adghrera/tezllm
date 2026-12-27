# tezllm benchmarks — baseline (T-011)

This is the **baseline benchmark** for the P4 performance milestone (T-011). It records
throughput and memory traffic for the current correctness-first engine, profiles where the
time and bytes go, and lays out the optimization roadmap. The numbers below are the reference
point for any future kernel work: **measure against these, don't regress them.**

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

1. **Shared-memory block dequant for Q4_K/Q6_K GEMV** (attacks bottleneck 1). Dequantize each
   quant block into shared memory once (computing `d`/`dmin`/scales a single time per block)
   and do the dot-product from shared memory, instead of recomputing scales per element.
   Targets the 71% Q4_K + 29% Q6_K traffic. Highest impact; the main effort.
2. **Fused/batched prefill** (attacks bottleneck 2). Process the whole prompt as a GEMM
   (matrix-matrix) rather than per-token GEMV. Large prefill/TTFT win; pairs with (1).
3. **Flash-attention tiling** (attacks bottleneck 3). Tile the KV loop, keep the online-softmax
   state in registers, share KV across GQA heads, and cut the per-position `__syncthreads`.
   Helps long contexts.
4. **Vectorized loads** (`int4`/`float4`) for coalesced weight/activation reads, once (1)–(3)
   land.

Each step must keep the `refcpu` golden reference bit-exact and pass the E2E smoke tests
(`crates/core/tests/e2e_generation.rs`: "The capital of France is" → "Paris", chat → "Tokyo")
plus `cargo test --workspace`.

## Status

- [x] Baseline benchmark harness (`tezllm bench`) — **done** (this task's first deliverable).
- [x] Baseline numbers recorded (GPU + CPU) — **done**.
- [x] Bottleneck profiling (bytes + FLOPs) — **done**.
- [ ] Kernel optimization (roadmap items 1–4) — **remaining** (the open-ended P4 tuning).