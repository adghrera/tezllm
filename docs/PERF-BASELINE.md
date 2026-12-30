# tezllm performance baseline (pre-optimization)

> Baseline-only. **No kernel edits, no commit.** Captured on the current
> working tree (including pre-existing uncommitted WIP — see §1.5), before
> any T-037 optimization work, so later changes can be compared against
> reproducible numbers.
>
> Status: **in progress — sections filled incrementally as each step runs.**

## Contents

1. Environment
2. Build & test
3. Greedy references (T-037, before changes)
4. Benchmarks (best config)
5. Kernel-launch inventory
6. Bottleneck hypothesis (ranked)
7. Reproduction commands

---

## 1. Environment

Captured 2026-12-30 07:55 UTC (`/tmp/opencode/logs/env.txt`). No
`TEZLLM_*` variables were set in the shell (defaults apply; benchmark
flags are passed explicitly on the command line).

| Item | Value |
|---|---|
| Host / kernel | `bos`, Linux 7.0.0-48-generic x86_64 (Ubuntu) |
| CPU | AMD Ryzen AI MAX+ 395 w/ Radeon 8060S, 32 threads (16 cores, SMT), max 5187 MHz |
| RAM | 122 GiB total (~117 GiB available at capture) |
| GPU | AMD Radeon 8060S Graphics (Strix Halo), PCI `c6:00.0`, DID `0x1586` |
| GPU arch | `gfx1151` (40 CUs, 2 shader engines × 2 arrays, wavefront 32, max clock 2900 MHz) |
| GPU memory (rocminfo) | 125829120 KiB ≈ 120 GiB unified (APU) |
| `rocminfo` | Agent 2 `gfx1151` present; HSA runtime 1.14; `rocm-smi` shows device 0 (39 °C, low-power warning at idle) |
| ROCm / HIP | Debian/Ubuntu packages: HIP 7.1.52801-9999, clang 21.1.8; `hipcc` at `/usr/bin/hipcc` (no `/opt/rocm`) |
| Rust | `cargo 1.101.0 (6b5fa4792 2026-12-16)`, `rustc 1.101.0`; `rust-toolchain.toml`: `stable` |
| Build default | `TEZLLM_GPUS` unset → `gfx1151,gfx1201` (see `crates/hip/build.rs`) |

Models (`models/`, gitignored):

| File | Size |
|---|---|
| `Qwen3-4B-Instruct-2507-Q4_K_M.gguf` | 2,497,281,120 B (2.4 GiB) — **present** |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24,719,106,144 B (24 GiB) |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 11,520,258,240 B (11 GiB) |
| `qwen3-4b.tokenizer.json` / `.params` / `.template` | 11 MiB / 178 B / 1.5 KiB |

### 1.5 Working-tree state (baseline is the WIP, not HEAD)

HEAD is `f2248a6` (`T-036: …`), branch `main`, ahead of `origin/main` by 5.
**Pre-existing uncommitted changes were preserved (not reset/stashed):**

```
 M crates/core/src/engine.rs             (135 lines)
 M crates/hip/kernels/tezllm_kernels.hip (189 lines)
 M crates/hip/src/lib.rs                 (263 lines)
 M docs/TASKS.md                         (48 lines — adds T-037)
?? docs/PERF-BASELINE.md                (this file)
```

All build/test/benchmark numbers below are for this exact tree. The
uncommitted WIP includes T-037's flag-gated group-specification work
(`TEZLLM_T037_GROUP_SPEC`, default off) — defaults were checked against
the WIP, so §5 counts the *default* path plus the best-config path.

Qwen4 reference set `/tmp/opencode/t035_refs/` is present (8 files:
`smoke|crt|coding|rome` × `on|off`, `--temp 0 --max-tokens 96`,
`--device gpu`, Qwen4 head-screen on/off). Re-verification is in §3.

## 2. Build & test

All on the WIP tree of §1.5 (no source changes made by this baseline).

### Release build

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release
```

**rc 0, 0.13 s elapsed** — an incremental no-op: `target/release/tezllm-cli`
(7.1 MiB) was already built 2026-12-29 10:42 UTC, *after* the last WIP
source edit (10:41), so it is the current tree's binary. Only warnings
(pre-existing, e.g. unused variables in `tezllm-core`); no errors. A
from-scratch build time was **not** measured (no `cargo clean` — that
would have discarded the only binary for §3/§4 and cost a full hipcc
rebuild for no baseline signal).

### Workspace tests (non-ignored)

```bash
cargo test --workspace    # rc 0, 0.63 s
```

**82 passed, 0 failed, 57 ignored.** Per crate: tezllm-core 37 (+7
ignored), e2e 0 (+2 ignored), tezllm-gguf 4+1, tezllm-hip 3 (+48
ignored), tezllm-server 32, tezllm-tokenizer 2+3. No failures to fix.

### GPU tests (`--ignored`)

```bash
cargo test -p tezllm-hip -- --ignored    # rc 101, 15.91 s
```

**47 passed, 1 failed** (48 run, 3 filtered out — the non-ignored ones):

- **FAIL `tests::gemv_matches_cpu_reference`** (parallel run only) —
  `dtype 8 output 0: gpu 9735.688 vs cpu -1513.045`
  (`crates/hip/src/lib.rs:2356`). dtype 8 = Q8_0. **Rerun alone with
  `--test-threads=1`: passes** (1 passed, 0.30 s). So this is a
  parallel-load flake (consistent with the T-035 runbook note that
  tolerance tests flake under parallel load and pass alone), **not a
  reproducible baseline failure** — and not fixed here regardless
  (baseline-only). The other 47 GPU tests pass,
  including `head_screen_matches_full_argmax`,
  `hc_mix_fused_bit_exact_vs_per_launch`, `gemv_mmvq_matches_cpu_reference`
  and `qk_norm_rope_cache_matches_separate`.

> Note: `cargo test --workspace` alone does **not** exercise the GPU;
> the 57 ignored tests are the GPU/model-dependent ones and must be run
> with `--ignored` as above.

## 3. Greedy references (T-037, before changes)

Captured 2026-12-30 with the WIP binary, **before any change**:
`--device gpu --temp 0 --max-tokens 96 --gemv-mmvq --head-screen`
(`--prompt` goes through the chat template, as in the T-035
capture). Script: `/tmp/opencode/t037_refs/capture.sh`; outputs in
`/tmp/opencode/t037_refs/{smoke,crt,coding,rome,science}.txt`.

| Prompt | Output (first lines) | Stats |
|---|---|---|
| `The capital of France is` | **"The capital of France is Paris."** ✅ | prefill 13 tok, 66.7 tok/s; decode 7 tok (stop), 60.6 tok/s |
| bat/ball $1.10 CRT | "Let's solve the problem step by step. … ball be **x** dollars…" | prefill 46, 62.3 tok/s; decode 96, **60.1 tok/s** |
| merge sorted linked lists (Python) | `class ListNode: … def merge_two_lists(l1, l2):` | prefill 33, 61.3 tok/s; decode 96, **59.1 tok/s** |
| Eastern Roman Empire / Diocletian | "It appears there is a misunderstanding in the question…" | prefill 44, 59.4 tok/s; decode 96, **57.1 tok/s** |
| photosynthesis, 3 sentences | "Photosynthesis is how plants make their own food…" | prefill 23, 59.2 tok/s; decode 61 (stop), 53.8 tok/s |

All five captured on the first attempt (117 GiB available, no
retries). The smoke test required by T-037/AGENTS.md passes:
**"The capital of France is" → "Paris."** with
`--gemv-mmvq --head-screen`, temp 0.

Qwen4 refs (`/tmp/opencode/t035_refs/`, 8 files) were **not
re-run** in this baseline: re-running them takes ~10 min of Qwen4
loads and the shared-kernel concern only bites after a kernel
change (none made here). They remain the pre-change reference for
the next step; verify them then with
`/tmp/opencode/t035_refs/compare.sh`.

## 4. Benchmarks (best config)

Best config per T-037:
`--device gpu --gemv-mmvq --fuse-qk --head-screen` (greedy, `bench`
uses temp 0 / empty stop list). Qwen3-4B Q4_K_M, 2.32 GiB weights,
load **0.6–0.7 s** per process. Logs:
`/tmp/opencode/logs/bench-best-{1,2,phases}.txt`.

### Decode / prefill (`bench --max-tokens 64 --iters 3 --prefill-lens 32,128`)

| Run | Prefill 32 | Prefill 128 | Decode runs (64 tok × 3) | Decode best / mean |
|---|---|---|---|---|
| 1 | 61.7 tok/s (0.52 s) | 63.3 tok/s (2.02 s) | 56.0, 56.4, 53.9 | **56.4 / 55.4 tok/s** |
| 2 | 53.5 tok/s (0.60 s) | 60.1 tok/s (2.13 s) | 57.3, 57.2, 56.1 | **57.3 / 56.9 tok/s** |

Effective bandwidth (weight bytes × tokens / time, as `bench`
reports): decode peak **140.4–142.7 GB/s**, prefill peak
**149.8–157.7 GB/s**. Prefill tok/s tracks decode tok/s (default
per-token prefill, §5.3). The `run --prompt` refs in §3 saw
53.8–60.6 tok/s decode — same range, chat-templated prompts.

> **This baseline (56.4–57.3 best) sits ~3–4 tok/s below the
> ~60 tok/s "best" quoted in T-037** (itself drifting 57.5–60.5).
> Treat 57 ± 1 tok/s as the reproducible number on this tree/window;
> do not claim a T-037 gain against the 60 figure without an
> alternating A/B on the same window. Gap to the 71.6 llama.cpp
> oracle: **~14–15 tok/s** on this measurement.

### Phase attribution (`TEZLLM_PHASES=1`, 32-tok decode)

```
phases (32 tok): total 571.0 ms | forward 570.9 ms (17.8 ms/tok)
                 | sample 0.1 ms (0.00 ms/tok) | other 0.0 ms
```

**Forward (GPU) is 99.9% of decode time; sampling is 0.00
ms/token.** The ~17.5 ms/token budget is entirely in the forward
pass (kernels + the one sync/D2H per token inside `forward`). A
per-kernel profile (`TEZLLM_PROFILE=1`, first 200 calls) was not
run in this baseline — see §7.

## 5. Kernel-launch inventory

Counted from `crates/core/src/engine.rs` (`step`, `step_batch`,
`forward`, `screened_argmax`) + `crates/hip/src/lib.rs` wrappers +
`crates/hip/kernels/tezllm_kernels.hip` host functions. Geometry:
Qwen3-4B Q4_K_M — 36 layers, `n_embd` 2560, `n_ffn` 9728,
`n_head` 32 / `n_head_kv` 8, `head_dim` 128, vocab 151936, tied
Q6_K `token_embd` (319 MB). One `hip::attn` FFI = **2** kernel
launches (`attn_partial_kernel` + `attn_combine_kernel`, `head_dim`
128 ≤ 256); every other FFI = 1 kernel, except `hip::gemv` on the
MMVQ path (`tezllm_gemv_mmvq` = `quantize_x8` + MMVQ kernel = 2).
`gemv_mmvq_group` = 1 kernel for the whole group.

### 5.1 One layer, decode `step()` — default (no flags)

| # | FFI | Kernels | Notes |
|---|---|---|---|
| 1 | `rmsnorm` / `rmsnorm_add` | 1 | attn pre-norm (residual fused for l>0) |
| 2–4 | `gemv` ×3 (q, k, v) | 3 | separate tensors: mixed dtypes, no fused QKV |
| 5 | `rmsnorm` q | 1 | per-head QK norm |
| 6 | `rmsnorm` k | 1 | |
| 7–8 | `rope` q, k | 2 | in place |
| 9–10 | `cache_write` k, v | 2 | per-layer KV slice |
| 11 | `attn` | 2 | partial + combine |
| 12 | `gemv` o-proj | 1 | |
| 13 | `rmsnorm_add` | 1 | FFN pre-norm, residual fused |
| 14–15 | `gemv` ×2 (gate, up) | 2 | |
| 16 | `swiglu` | 1 | |
| 17 | `gemv` down | 1 | |

**17 FFI / 18 kernels per layer.** Plus `embed` (1) before the loop
and final `rmsnorm_add` (1) after: **614 FFI / 650 kernels per
`step()`**. With the lm_head `gemv` in `forward(want_logits=true)`:
**615 FFI / 651 kernels per decode token** (the last generated token
skips the lm_head: 614/650).

### 5.2 One layer — best config (`--gemv-mmvq --fuse-qk --head-screen`)

| FFI | Kernels | Notes |
|---|---|---|
| `rmsnorm`/`rmsnorm_add` | 1 | |
| `quantize_x8` + `gemv_mmvq_preq` ×3 (QKV) | 4 | shared quant, group off |
| `qk_norm_rope_cache` (fused) | 1 | replaces 6 launches |
| `attn` | 2 | |
| `gemv` o (MMVQ: quantize + kernel) | 2 | |
| `rmsnorm_add` | 1 | |
| `quantize_x8` + `gemv_mmvq_preq` ×2 (gate/up) | 3 | |
| `swiglu` | 1 | |
| `gemv` down (MMVQ) | 2 | |

**14 FFI / 17 kernels per layer**; `step()` = **506 FFI / 614
kernels**. Screened head instead of the full lm_head:
`quantize_x8`, `hs_prep`, `hs_scan`, `hs_clear`, `hs_threshold`,
`hs_candidates`, `hs_exact` = **+7 FFI / +7 kernels**, then 1 sync
+ 3 D2H. **Steady-state screened decode token: 513 FFI / 621
kernels.** (The first token of a generation still uses the full-head
path via prefill logits; `--gemv-group` would cut this further to
11 FFI / 14 kernels per layer but is known-neutral per T-037 and is
not in the best config.)

### 5.3 Prefill

Default (no `--prefill-gemm`): prefill is a per-token `step()` loop —
**identical 614 FFI / 650 kernels per prompt token**, lm_head only on
the last token. Prefill tok/s therefore tracks decode tok/s.

With `--prefill-gemm` (chunks of `MAX_BATCH=8`, padded to 8 rows):
per layer ≈ 75 FFI / 83 kernels per chunk (GEMM ×6, batched
`rmsnorm` ×3, per-real-token rope/cache/attn ×5 FFI / ×6 kernels,
`add`/`swiglu` ×8 each) → **≈ 339 FFI / 375 kernels per token at
n=8** (plus 2 H2D uploads/token: one `upload_scalars` per embed row
+ one `upload_pos` per real token). Partial chunks still pay the
8-row padded work.

### 5.4 Sync points, copies, allocations

- **No per-launch sync by default.** All kernels launch async on the
  legacy stream (0); `finish()` in `crates/hip/src/lib.rs` only
  synchronizes when `TEZLLM_SYNC=1` / `TEZLLM_PROFILE=1` (debug aid).
  The **only** production syncs are the `Device::synchronize()`
  before each D2H: **1 per decode token** (`forward` /
  `full_argmax` / `screened_argmax`) — the host then waits for the
  whole step before sampling and issuing the next token's H2D.
- **H2D per token:** 8 B `[token, pos]` scalars via blocking
  `hipMemcpy` (`memcpy_h2d`) — 1 per `step()`, 2 per token in
  batched prefill. Descriptor H2D (group path only): 0 after the
  first call (byte-cache in `gemv_mmvq_group`).
- **D2H per decode token:** full head: **607,744 B** (vocab × f32)
  + host argmax scan over 151,936 floats (greedy sampler: one pass,
  no allocation). Screened head: **32,792 B** total (16 B scalars +
  2 × 16,388 B candidate arrays) — ~18.5× less.
- **Allocations:** all device scratch allocated once at load
  (`GpuBackend::load`: ~22 `Buffer::alloc` + 2 KV buffers; weights
  uploaded per tensor). **No per-token device allocation** on the
  default/best paths. Host-side, only the group path allocates small
  `Vec`s per call and the non-greedy sampler allocates per sample.
- **KV cache:** per-layer `[n_layer, max_seq, n_head_kv, head_dim]`,
  fp32 by default (fp16 with `TEZLLM_KV_FP16=1`); `row_stride` =
  8 × 128 = 1024 elements. Allocated once, never reallocated.
- **Sampler cost:** greedy = single O(vocab) scan, negligible vs a
  step; temperature/top-k/top-p allocates and sorts — not in the
  greedy baseline. Tokenizer: `HashMap` vocab/ranks built once;
  encode is regex + BPE per prompt (amortized, not per token).

## 6. Bottleneck hypothesis (ranked)

From code alone (no profiler run yet — §4 gives wall-clock; phase
attribution with `TEZLLM_PHASES=1` / `TEZLLM_PROFILE=1` is the next
step, see §7). Qwen3-4B Q4_K_M: ~2.49 GB of weights read per token,
~8 GFLOP/token, ~615 FFI launches/token (best config: 513).

1. **Dequant / GEMV kernel throughput (bandwidth-bound in practice).**
   Decode reads every weight once per token; measured here at
   **140–143 GB/s effective** (56–57 tok/s, §4) — well under the
   ~240–250 GB/s LPDDR5X roofline, so the kernels themselves
   (scalar dequant in the warp-per-row / MMVQ paths, reduction
   order) leave roughly 40% of the roofline on the table. Phase
   attribution confirms it: forward is 99.9% of decode time
   (sample 0.00 ms/tok). This matches the T-037 framing: the gap
   to the 71.6 llama.cpp oracle is mostly kernel-side, not
   host-side.
2. **Launch + sync overhead (secondary, ~1–2 ms/token).** 513–615
   launches/token with a single sync + D2H per token serializes the
   host: every token pays one full pipeline drain. Prior work
   measured launch overhead as not dominant (687 null launches
   ≈ 1.19 ms), so this alone cannot explain a 12 tok/s gap, but it
   caps how much kernel gains translate.
3. **Attention (grows with context).** Split-K partial+combine per
   layer reads the whole KV cache per token; negligible at bench
   depths (pos < 128), material at long contexts. Not the short-
   context bottleneck.
4. **Host / sampler / tokenizer (negligible in greedy decode).**
   Greedy sampling is one O(vocab) scan; tokenization is per
   prompt, not per token. No per-token allocation on the GPU path.
5. **Not the gap:** the `gemv_matches_cpu_reference` Q8_0 parallel
   flake (§2) — it passes alone and Qwen3 Q4_K_M has no Q8_0
   tensors in its hot path anyway.

## 7. Reproduction commands

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cargo build --release
cargo test --workspace
cargo test -p tezllm-hip -- --ignored        # 47/48 parallel; rerun
                                             # gemv_matches_cpu_reference
                                             # alone if it flakes

M=models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
# Greedy reference (T-037 smoke; must print "Paris."):
./target/release/tezllm-cli run "$M" --device gpu --temp 0 \
  --max-tokens 96 --gemv-mmvq --head-screen \
  --prompt "The capital of France is"

# Benchmark, best config (this baseline: best 56.4 / 57.3 tok/s):
./target/release/tezllm-cli bench "$M" --device gpu \
  --gemv-mmvq --fuse-qk --head-screen \
  --max-tokens 64 --iters 3 --prefill-lens 32,128

# Phase attribution (forward vs sample):
TEZLLM_PHASES=1 ./target/release/tezllm-cli bench "$M" --device gpu \
  --gemv-mmvq --fuse-qk --head-screen --max-tokens 32 --iters 1

# Next step (not run here): per-kernel profile, first 200 calls:
TEZLLM_PROFILE=1 ./target/release/tezllm-cli bench "$M" --device gpu \
  --gemv-mmvq --fuse-qk --head-screen --max-tokens 8 --iters 1
```

Full greedy reference capture: `/tmp/opencode/t037_refs/capture.sh`
(5 prompts, `--temp 0 --max-tokens 96 --gemv-mmvq --head-screen`).