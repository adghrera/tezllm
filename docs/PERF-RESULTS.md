# tezllm performance results — T-037

Records every A/B for T-037 with exact commands/configs. Baseline:
`docs/PERF-BASELINE.md` (best config `--gemv-mmvq --fuse-qk
--head-screen`: decode best 56.4 / 57.3 tok/s, mean 55.4 / 56.9,
64 tok x3; forward 99.9% of decode; ~140-143 GB/s effective).

All runs on the pre-existing uncommitted WIP tree (DPP `mmvq_dpp_*`
+ `TEZLLM_T037_GROUP_SPEC`, both default-off at A/B time), preserved
unmodified except for the T-037 changes noted per idea. Flags are
presence-based in the WIP: OFF = unset.

## 1. DPP MMVQ reductions (`TEZLLM_T037_DPP`) — PASS, default-on

### What
`mmvq_bfly2` in `crates/hip/kernels/tezllm_kernels.hip`: the MMVQ row
kernels' final cross-lane reduction (off 16/8/4/2/1, two accumulators)
computed either by the portable `__shfl_xor_sync` tree or by AMD DPP
(`v_permlanex16` for off=16, `v_mov_b32_dpp` row_xmask for 8/4/2/1).
Same partner lanes, same add order => bit-identical. Wired through
`tezllm_gemv_mmvq_preq` / `tezllm_gemv_mmvq` / `tezllm_gemv_mmvq_group`
(`use_dpp` argument); head-screen and 2-warp/persistent fallbacks keep
`use_dpp=0`.

### VGPR/LDS audit (gfx1151, hipcc `-O3 --offload-arch=gfx1151
--save-temps`, parsed from the generated `.s` kernel-info blocks;
dynamic smem is runtime-sized, so LDS below is compile-time only)

| Kernel | VGPR | Scratch | Compile-time LDS | Occupancy |
|---|---:|---:|---:|---:|
| `gemv_q4k_mmvq_kernel` | 73 | 0 | 0 B | 16 |
| `gemv_q6k_mmvq_kernel` | 69 | 0 | 0 B | 16 |
| `gemv_q8_0_mmvq_kernel` | 22 | 0 | 0 B | 16 |
| `gemv_mmvq_group_kernel_t<0>` (Q4_K) | 78 | 0 | 0 B | 16 |
| `gemv_mmvq_group_kernel_t<1>` (Q6_K) | 73 | 0 | 0 B | 16 |
| `gemv_mmvq_group_kernel_t<-1>` (mixed) | 78 | 0 | 0 B | 16 |
| `quantize_x8_mmvq_kernel` | 10 | 0 | 0 B | 16 |

No VGPR cliff (all < 96) and no spills on any MMVQ kernel. The DPP
branch is present in the compiled Q4_K kernel (10 DPP instructions:
2 `v_permlanex16`, 8 `v_mov_b32_dpp`), alongside the shfl branch
(`ds_bpermute`) selected at runtime by `use_dpp`. Dynamic smem per
MMVQ launch is `cols + (cols/32)*4 + (cols/2)*4` bytes (e.g. ~5.4 KB
at cols=2560) — well under the 64 KB per-block limit.

### A/B (Qwen3-4B Q4_K_M, best config, alternating, 3 pairs)

Command per run (OFF = env unset; ON = `TEZLLM_T037_DPP=1`):

```bash
./target/release/tezllm-cli bench models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --device gpu --gemv-mmvq --fuse-qk --head-screen \
  --max-tokens 64 --iters 3 --prefill-lens 32,128
```

| Pair | OFF best / mean | ON best / mean | ON-OFF (best / mean) |
|---|---|---|---|
| 1 | 59.8 / 58.9 | 60.7 / 59.3 | +1.5% / +0.7% |
| 2 | 57.6 / 56.5 | 60.2 / 59.5 | +4.5% / +5.3% |
| 3 | 57.2 / 56.6 | 59.3 / 58.2 | +3.7% / +2.8% |
| **Aggregate** | **58.2 / 57.3** | **60.1 / 59.0** | **+3.2% / +2.9%** |

3/3 pairs positive; aggregate +2.9% mean / +3.2% best clears the
>=+2% reproducible gate. (Window was warmer than PERF-BASELINE's
56.4-57.3 best; the pair deltas, not the absolute numbers, are the
evidence.)

Sub-idea `TEZLLM_T037_GROUP_SPEC` (with `--gemv-group`,
`TEZLLM_T037_DPP=1`, same bench, 3 pairs): OFF means 52.7 / 55.2 /
55.0, ON means 54.7 / 54.3 / 54.8 => +0.5% mean, and `--gemv-group`
itself is ~4 tok/s slower than the no-group best config. **Neutral;
kept default-off.**

### Correctness gates
- GPU tests: `t037_dpp_butterfly_bit_identical` and
  `t037_group_variants_bit_identical` pass (byte-identical DPP vs shfl
  on 6 real Qwen3 shapes incl. Q8_0; group mixed/split/DPP identical).
- Qwen3 greedy: DPP on vs off byte-identical (token block) in all 6
  shipping modes x 5 prompts (capture/best/group/noscreen/plain/bare),
  plus `grp_spec` on vs off and vs refs; best-config DPP-on vs
  `/tmp/opencode/t037_refs/` byte-identical on all 5 prompts.
- Qwen4 greedy: `TEZLLM_T037_DPP=1` vs `/tmp/opencode/t035_refs/`
  byte-identical in all 8 (4 prompts x head-screen on/off) runs.
- Qwen4 bench (64 tok x3, `--prefill-lens 32,128`): OFF 39.4 / 39.2
  best, ON 43.1 / 39.8 best — no regression.

### Decision
`TEZLLM_T037_DPP` flipped **default-on** (kill switch:
`TEZLLM_T037_DPP=0`/`false` restores the shfl tree). `TEZLLM_T037_GROUP_SPEC`
stays default-off (neutral).

## 2. Fuse `quantize_x8` into producer norm — FAIL, reverted

### What was tried
`TEZLLM_FUSE_QUANT=1` (default off): `rmsnorm_quantize_kernel`
(RMSNorm + per-32 warp quantization of the normed output, same
reduction/scale/`lrintf` math as `quantize_x8_mmvq_kernel`) for the
QKV and gate/up producers, and `swiglu_quantize_kernel` for the down
projection, with the group/GEMV consumers switched to the
pre-quantized buffers. This deletes 3 `quantize_x8` launches per
layer (108/token) on the decode `step()` path.

### Correctness (all passed, then reverted anyway)
- GPU tests `fuse_quant_rmsnorm_bit_identical` /
  `fuse_quant_swiglu_bit_identical`: fused vs two-launch sequence
  byte-identical (fp32 output, `qx`, `xs`) at n=2560 and n=9728,
  with and without the residual addend.
- Greedy: flag on vs off byte-identical in 4 modes (capture/best/
  group/noscreen) x 5 prompts; best-config flag-on vs
  `/tmp/opencode/t037_refs/` byte-identical on all 5.

### A/B (Qwen3-4B, best config, DPP default-on, alternating, 3 pairs)

```bash
./target/release/tezllm-cli bench models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --device gpu --gemv-mmvq --fuse-qk --head-screen \
  --max-tokens 64 --iters 3 --prefill-lens 32,128   # OFF: env unset; ON: TEZLLM_FUSE_QUANT=1
```

| Pair | OFF best / mean | ON best / mean | ON-OFF |
|---|---|---|---|
| 1 | 60.3 / 59.6 | 59.0 / 57.9 | -2.2% / -2.9% |
| 2 | 58.1 / 57.1 | 59.0 / 58.3 | +1.5% / +2.1% |
| 3 | 58.5 / 56.8 | 58.1 / 55.3 | -0.7% / -2.6% |
| **Aggregate** | **59.0 / 57.8** | **58.7 / 57.2** | **-0.4% / -1.1%** |

Only 1/3 pairs positive; aggregate -1.1% mean. **Fails the >=+2%
reproducible gate. Reverted** (all kernel/wrapper/engine changes
removed; tree back to the DPP-only state). Diagnosis: the host
enqueues launches ahead, so deleting a launch saves ~nothing, while
the fused kernel does the same quantization work with only 8 warps
(256 threads) instead of the standalone quantize kernel's 80 warps
— the fused second pass is slower than the launch it replaces.
Prefill path was untouched by this idea.

## 3. Prefill chunk M=8 -> 32-128 / FP16 WMMA — NOT ATTEMPTED

Skipped per the ordering rule: idea 2 did not pass cleanly. The
warp-per-row GEMM kernels are templated on `B` (accumulators) and
dispatched only for B=1/2/4/8; B=16/32 would need new
instantiations whose VGPR use (16-32 accumulators) is unmeasured
and likely spills, and a WMMA GEMM is an L-effort rewrite on top
of that. Prefill baseline stands at 53.5-63.3 tok/s (PERF-BASELINE
§4). Revisit only with a dedicated prefill task.
## 4. T-038: prefill chunk M=8 -> 16/32/64/128 (token-tiled GEMM)

### What was built
`TEZLLM_PREFILL_CHUNK` (8/16/32/64/128, default 32) in
`crates/core/src/engine.rs` (`prefill_chunk()`), scratch buffers sized
for `MAX_CHUNK=128`, and token-tiled warp-per-row GEMM kernels
(`gemm_*_warp_tile_kernel<16>` / `gemm_tile_kernel<MODE,16>`) in
`tezllm_kernels.hip`: one warp handles one weight row and 16 token
rows, so chunk size is decoupled from the accumulator budget.
`tezllm_gemm` dispatches multiples of 16 to the tiled kernels and any
other count to power-of-two sub-launches. GPU test
`gemm_tiled_matches_cpu_reference`: tiled output is **bit-identical**
to the B=8 pow2 kernels at 16/32/64/128 on Q4_K/Q6_K/Q8_0/Q5_K.

### Baseline (per-token prefill, no `--prefill-gemm`)
```bash
./target/release/tezllm-cli bench models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --device gpu --gemv-mmvq --fuse-qk --head-screen \
  --max-tokens 16 --iters 1 --prefill-lens 512,2048
# 512: 63.5 tok/s; 2047: 58.0 tok/s
```

### Chunk sweep (`--prefill-gemm`, one run each)
```bash
TEZLLM_PREFILL_CHUNK=$c ./target/release/tezllm-cli bench ... \
  --prefill-gemm --max-tokens 16 --iters 1 --prefill-lens 512,2048
```
| Chunk | 512 tok/s | 2047 tok/s |
|---|---|---|
| 8 | 150.1 | 131.2 |
| 16 | 147.7 | 134.5 |
| 32 | 147.1 | 134.0 |
| 64 | 146.7 | 133.9 |
| 128 | 148.7 | 133.1 |

Flat within noise: prefill is per-token attention/launch bound, not
GEMM bound. A sudot4 `gemm_fast` experiment (`TEZLLM_PREFILL_FAST`,
chunk<=8) was also neutral (147.0/125.0 vs 140.5/127.7) and reverted.

### Alternating A/B, chunk 8 vs 32 (3 pairs, `--prefill-gemm`, 64 tok x 3 decode)
```bash
TEZLLM_PREFILL_CHUNK={8,32} ./target/release/tezllm-cli bench ... \
  --prefill-gemm --max-tokens 64 --iters 3 --prefill-lens 512,2048
```
| Pair | 512: chunk 8 / chunk 32 | 2047: chunk 8 / chunk 32 | Decode mean 8 / 32 |
|---|---|---|---|
| 1 | 146.2 / 147.0 | 127.2 / 132.0 | 57.4 / 57.3 |
| 2 | 138.6 / 144.0 | 126.1 / 131.0 | 57.4 / 57.8 |
| 3 | 133.9 / 145.0 | 124.7 / 132.4 | 55.6 / 57.4 |
| **Mean** | **139.6 / 145.3 (+4.1%)** | **126.0 / 131.8 (+4.6%)** | **unchanged** |

Chunk 32 wins 3/3 pairs at 2048, 2/3 at 512. Greedy: chunk 128 vs
chunk 8 byte-identical on all 5 Qwen3 refs, and vs
`/tmp/opencode/t037_refs/` (5/5). **Default set to 32** (only when
`--prefill-gemm` is on). This raises the chunk to the WMMA crossover
(M>=32), so T-039 proceeds. Tests: `cargo test --workspace` green;
`tezllm-hip -- --ignored` 49/49; `batched_prefill_matches_single_token`
ok.

## 5. T-039: native FP16 WMMA prefill GEMM (scale-folded, direct quants)

### What was built
`gemm_wmma_kernel<MODE>` in `tezllm_kernels.hip`: one wave32 per
16x16 tile (16 tokens x 16 weight rows), K in 16-wide steps via
`__builtin_amdgcn_wmma_f32_16x16x16_f16_w32`, fp32 accumulation.
Activation rows are converted fp32 -> fp16; weight rows are
dequantized directly from Q4_K/Q6_K/Q8_0/Q5_K (one scale unpack +
2 vector loads per K tile via `wmma_b_frag`, scales folded into the
fp16 B fragment). RDNA4 (gfx1201) has no wave32 WMMA builtin, so the
kernel has a scalar fallback there. FFI `tezllm_gemm_wmma` /
`hip::gemm_wmma`; `step_batch` dispatches through `gemm_prefill`
when the chunk is a multiple of 16 (default chunk 32 from T-038),
falling back to the plain warp GEMM on any error. GPU test
`gemm_wmma_matches_cpu_reference` passes (16/32 tokens, 4 dtypes,
RMS vs CPU ref). First version using per-element `dequant_at` was
~3x slower than the warp GEMM and was replaced by `wmma_b_frag`.

### Alternating A/B, WMMA off vs on (3 pairs, chunk 32 default, `--prefill-gemm`, 64 tok x 3 decode)
```bash
TEZLLM_PREFILL_WMMA={0,1} ./target/release/tezllm-cli bench ... \
  --prefill-gemm --max-tokens 64 --iters 3 --prefill-lens 512,2048
```
| Pair | 512: off / on | 2047: off / on | Decode mean off / on |
|---|---|---|---|
| 1 | 143.7 / 213.5 | 131.5 / 185.0 | 57.6 / 57.9 |
| 2 | 137.8 / 215.0 | 129.9 / 184.4 | 57.5 / 56.3 |
| 3 | 143.3 / 213.6 | 131.1 / 184.0 | 57.9 / 55.8 |
| **Mean** | **141.6 / 214.0 (+51.1%)** | **130.8 / 184.5 (+41.1%)** | **unchanged** |

3/3 pairs positive at both lengths. Greedy: WMMA on byte-identical
on all 5 Qwen3 refs vs `/tmp/opencode/t037_refs/` (5/5). **Default
set to ON** (kill switch `TEZLLM_PREFILL_WMMA=0`/`false`; default
run: 227.1/187.1 tok/s vs 147.1/132.4 with the kill switch).
Tests: `cargo test --workspace` green; `tezllm-hip -- --ignored`
49/50 parallel (known `gemv_matches_cpu_reference` parallel flake,
passes with `--test-threads=1`).

## 6. T-040: WMMA + GQA-packed split-K decode attention — REVERTED

### What was tried
`attn_partial_kernel_wmma` behind `TEZLLM_ATTN_WMMA` (default off):
one wave32 per (KV head, position tile) serving the GQA group of 4
query heads, FP16 WMMA scores with LDS-staged Q/K tiles, V
accumulation shared across the 4 heads, same partial/ml layout and
dynamic split-K (`attn_tiles`, ~16 positions/tile, cap 32) so
`attn_combine_kernel` was unchanged. Correctness test passed
(RMS vs CPU ref at seq 300/1000). A split-fp16 variant (3 WMMA per
K step) was also tried for numerics.

### Why it failed
- Greedy: 4/5 short refs byte-identical, but `rome` diverges at
  token 5 (FP16 score rounding flips a near-tie). Split-fp16 fixed
  the numerics class but was slower than the scalar kernel.
- Decode A/B at a 3489-token prompt (3 pairs, 32 decode tokens):
  off 46.5/45.9/45.6 vs on 46.8/46.9/45.7 — neutral (+1.1% mean,
  within noise). Long-context greedy on/off was identical.
- Split-count sweep (`TEZLLM_ATTN_TILES`, pos 4095, isolated
  attention timing): nt=1 2.754 vs 3.481 ms; nt=4 0.688 vs 0.843;
  nt=8 0.356 vs 0.422; nt=16 0.202 vs 0.238; nt=32 0.185 vs 0.189 —
  WMMA never beats the scalar kernel at the same split count (an
  earlier apparent -36% was clock noise between runs). The GQA
  packing cuts warps 4x but the WMMA/LDS path does not recover it.
All code reverted; dynamic split-K unchanged.

## 7. T-041: multi-row MTP verification M=2-8, genre-gated — REVERTED

### What was tried
Genre-gated draft length behind `TEZLLM_MTP_GENRE` (default off):
decode the prompt, classify code vs prose by marker words, use
`TEZLLM_MTP_GENRE_CODE` (default 3) / `TEZLLM_MTP_GENRE_PROSE`
(default 2) as the draft chain length. Verification itself was
already multi-row: `mtp_decode` verifies each chain in one
`forward_batch` pass (chunks of 8 rows, `gemm_rows` B=1/2/4/8),
with snapshot/rollback on rejection.

### Findings
- Acceptance is genre-dependent (k=2): code 88% (29/33) vs prose
  53% (21/40). Best k per genre: code k=3 (18.9), prose k=2
  (15.4). No k in 1-8 (incl. adaptive) beats plain decode.
- `forward_batch` does not share weights enough: 25 tokens in
  0.586s = 23.4 tok/s/token vs plain 24ms/token; MoE expert
  GEMVs are per-position (top-8 routing differs per row), so a
  batch of M rows costs ~M singles. Each draft forward costs
  ~3.6ms (head 2.3ms of it).
- Parity: genre-MTP byte-identical vs no-screen plain and vs
  `/tmp/opencode/t035_refs/*_off.txt` on all 4 prompts (8/8).
  (Vs head-screen plain, `crt` legitimately differs — the screen
  is approximate; MTP uses the full head.)

### Alternating A/B, plain (no-screen) vs genre-MTP, 64 tokens, 3 pairs
| | Plain mean | Genre-MTP mean |
|---|---|---|
| Code (k=3) | 35.2 tok/s | 18.7 tok/s (-47%) |
| Prose (k=2) | 35.5 tok/s | 15.5 tok/s (-56%) |

Gate ("MTP at least not-slower than plain") fails on both genres.
All code reverted; MTP remains flag-gated (`TEZLLM_QWEN4_MTP`),
slower than plain, as before.

## 8. T-042 · Continuous batching + prefix-checkpoint cache (2027-01-01)

Decode-prioritised scheduler (`crates/core/src/batch.rs`): one
`forward_multi` per step for all decoding sequences (per-sequence
dense KV slots, `TEZLLM_BATCH`/`TEZLLM_BATCH_SLOTS`, default 8),
then chunked prefill fills the remaining token budget
(`--budget`, default 256). `tezllm-cli batch` and
`tezllm-server --batch` (worker thread collecting up to
`n_slots` HTTP requests per 20 ms window) expose it; single-stream
`Engine` path untouched. Phase 2: single-snapshot prefix-KV
restore — one exact-match KV snapshot (RAM, optional disk tier
via `TEZLLM_PREFIX_CACHE_DIR`), deepest common-prefix partial
restore, prefill only the suffix (`TEZLLM_PREFIX_CACHE`).

### Aggregate throughput (concurrent prompts)

Server, 4 concurrent `POST /v1/completions`, Qwen3-4B Q4_K_M,
`--temp 0 --max-tokens 32`, prompt "The capital of France is":
- `--batch --batch-slots 4`: 2.00 s wall, 128 tokens = 64.0 tok/s
  (batched decode 78.3 tok/s per request, 4×0.41 s).
- Serialised baseline (no `--batch`): 2.86 s wall = 44.7 tok/s.
- **+43% aggregate; all 4 responses byte-identical to serial.**

CLI `batch`, 4 distinct prompts × 32 tokens: 128 tokens in
2.06 s = 62.1 tok/s vs ~46 tok/s serial single-stream.

### Prefix-KV restore (shared 348-token prefix, 2 requests, 32 tokens)

- Cache off: request 1 prefill 6.67 s (prefix_hit=0).
- Cache on: request 1 `prefix_hit=348`, prefill 0.12 s;
  aggregate 8.11 s vs 14.62 s off (-45%).
- Generated text byte-identical between cache-on and cache-off
  batch runs for both requests (restore is exact).

### Gates

- `cargo test --workspace` green; `cargo test -p tezllm-hip --
  --ignored --test-threads=1`: 50/50.
- Single-stream unchanged: default `tezllm-cli run`/`bench`
  paths do not allocate extra KV slots without `TEZLLM_BATCH`;
  smoke test prints "The capital of France is Paris."

Shipped default-off (`TEZLLM_BATCH` / `--batch`,
`TEZLLM_PREFIX_CACHE` / `--prefix-cache`).

## 9. T-043 · MMVQ A/Bs, quantize retry, resource audit (2027-01-01)

All sub-ideas flag-gated and A/B-tested with alternating pairs
(bench: `--device gpu --gemv-mmvq --fuse-qk --head-screen
--max-tokens 64 --iters 3 --prefill-lens 32,128`, decode best).
Gate: reproducible ≥+1% or revert. All three failed; all code
reverted.

- **(a) `dlc`-only (`__ldg`) weight loads in MMVQ kernels**
  (`TEZLLM_DLC=1`, templated Q4_K/Q6_K/Q8_0 kernels, byte-identical):
  off means 58.2/57.2 vs on 57.3/57.4 → **−1.3% mean**. Reverted.
- **(a) Row-pitch padding +64/+128 B** (`TEZLLM_ROW_PITCH`, upload
  repack + MMVQ launch stride): +64 means 55.1/56.9 vs 53.8/53.6
  (**−4.6%**); +128 similar. Worse: greedy output was incorrect
  (non-MMVQ paths still use packed stride), so the pitch plumbing
  is incomplete by design. Reverted.
- **(b) `quantize_x8` 256-thread retry** (`TEZLLM_QUANT_BLOCK=256`,
  8 warps/block vs 1): means 56.4/55.6 vs 56.4/53.6 → **−2.9%**
  (same total warp count, fewer blocks). Reverted.
- **(c) Resource audit guardrail (shipped):**
  `scripts/audit_kernels.sh [arch]` compiles with
  `--save-temps` and parses `.amdhsa_next_free_vgpr` per kernel.
  gfx1151: 159 kernels, MMVQ Q4_K 73 / Q6_K 69 / Q8_0 22 VGPR,
  group <0> 78 / <1> 73 / <-1> 78, `quantize_x8` 10, all 0
  scratch; 3 WARNs (BT=16 tile GEMMs at 99–158 VGPR, accepted
  T-038 trade-offs). Exit 0; fails only on scratch usage.

## 10. T-044 · Suffix decoding (2027-01-01)

Longest-suffix draft (window 32→3, ≥2 earlier occurrences =
repetition gate) verified via the existing batched
`spec_round_with`. Token-parity held (repetitive prompt text
byte-identical, only timing lines differ). Alternating A/B,
64 tokens, greedy, best config:

| Corpus | Plain mean | Suffix mean |
|---|---|---|
| Repetitive ("repeat sentence ×5") | 58.0 tok/s | 55.6 tok/s (−2.3%) |
| Prose (photosynthesis) | 54.5 tok/s | 54.1 tok/s (−0.5%) |
| Code (Fibonacci function) | 55.0 tok/s | 55.7 tok/s (+0.9%) |

Gate (win on repetitive, no regression on prose) fails.
All code reverted; `TEZLLM_SPEC_DECODE` n-gram path unchanged.

## 11. T-045 · Pinned staging + async small copies (2027-01-01)

`TEZLLM_PINNED`: pinned [token, pos] staging + `hipMemcpyAsync`
on the launch stream. Correctness failed without
`TEZLLM_SYNC=1` (host writes raced the previous async copy;
needs double-buffering to be safe). Alternating A/B, 3 pairs:
off means 56.0/56.4/54.6 vs on 55.4/56.0/54.1 → **−1.0% mean**.
Gate fails on both correctness and speed. All code reverted.

## 12. T-046 · Device top-k sampling (2027-01-01)

One-block (1024-thread) top-k kernel (k <= 64) + `forward_topk`
+ `sample_candidates`, gated `TEZLLM_DEVICE_TOPK` (sampled only,
plain top-k, no penalties). Same-seed (42) text byte-identical
vs host top-k (correct). Alternating A/B, temp 0.9, top-k 20,
48 tokens: host 56.3/51.5/53.5 (mean 53.8) vs device
52.5/49.2/48.8 (mean 50.2) -> **-6.7%**. Per-call buffer alloc
+ sync in `topk_n` costs more than the full-vocab download it
saves. Gate (within 2% of greedy) fails. All code reverted.

## 13. T-047 · WMMA prefill tile/chunk sweep (2027-01-01)

`gemm_wmma_tile_kernel<MODE, TM, TN>` (one wave32 per
TM*16 x TN*16 tile, A/B fragments shared across subtile grid)
+ `TEZLLM_PREFILL_TILE`. Chunk sweep (single runs, bench
`--prefill-gemm --prefill-lens 512,2048`): 16/32/64 flat
(207-208 / 177-182 tok/s), 128 worse at 2047 (169.9) -> keep 32.

Tile sweep (single runs): 16x16 221.3/181.0, **32x16
256.0/213.0**, 16x32 201.1/172.1, 32x32 225.0/190.3 tok/s.
Alternating A/B 32,16 vs 16 (3 pairs, prefill only):
512: 220.9/210.4/203.2 vs 259.8/254.7/255.5 (mean 211.5 vs
256.7, **+21.3%**); 2047: 182.7/179.8/180.0 vs 212.9/212.9/
213.8 (mean 180.8 vs 213.2, **+17.9%**); 3/3 pairs positive
both lengths. Audit: 32x16 kernels 65-100 VGPR, 0 scratch
(2 WARNs at 98/100 VGPR, accepted). Greedy 5/5 prompts
identical vs 16x16; GPU test `gemm_wmma_tile_matches_cpu_reference`
passes (Q4_K/Q6_K/Q8_0/Q5_K, tiles 2x1/1x2/2x2).
**Shipped default 32,16** (kill switch `TEZLLM_PREFILL_TILE=16`).
Tests: `cargo test --workspace` green, `tezllm-hip --ignored`
51/51.

## 14. T-048 · Tile-kernel Q8_0 KV (2027-01-01)

Q8_0 cache write (per-32-block scale, 34 B) + `attn_q8_0`
(partial + full kernels dequantizing on read), gated
`TEZLLM_KV_Q8_0`. Correct: GPU test `attention_q8_0_cache`
max err 9e-5 vs quantized CPU reference; long-context
(~4.2k tokens) greedy text byte-identical vs fp16 KV.
Decode at depth ~4.2k, 32 tokens: Q8_0 34.7 tok/s vs
fp16 42.4 / fp32 42.3 -> **-18%**. Per-element dequant on
read (no float4 fast path) costs more than the ~47% traffic
saving buys. Gate fails. All code reverted; do not retry
per-element dequant reads (a float4/tile-staged reader is
the only shape that could plausibly win).

## 15. T-049 · Published-drafter existence check (2027-01-01)

Qwen3-4B EAGLE-3 drafters DO exist as safetensors:
`AngelSlim/Qwen3-4B_eagle3`, `taobao-mnn/Qwen3-4B-Instruct-2507-Eagle3`,
`dai-cambridge/Qwen3-4B-EAGLE3`, `andyjjrt/Qwen3-4B-Instruct-2507-Eagle3`.
But no ready GGUF drafter was found: Hugging Face API search
("Qwen3-4B eagle3", top 20 repos) returns 0 `.gguf` files — all
safetensors. Conversion needs llama.cpp's `convert_hf_to_gguf.py`
(with `--target-model-dir`), and tezllm would additionally need
hidden-state taps at 3 target layers, a 1-layer draft transformer,
and the d2t vocabulary mapping — a new subsystem, not a flag.
Per the task's existence-first gate: documented and skipped;
no drafter trained. Revisit only if a ready GGUF appears.

## 16. T-050 · Qwen4 grouped MoE expert fusion (2027-01-01)

Analyzed, not implemented. `moe_batch` already collapses all
positions' gate/up (and down) into single `gemv_batch` launches.
Grouped-by-expert fusion would only share weight reads when
many rows select the same expert: at the live batch sizes
(1 token decode, <=8 verification rows) each of the 256 experts
gets ~0.25 rows, so grouping saves nothing — consistent with
T-041's measurement that `forward_batch` gives no weight-sharing
gain (MoE routes per position). A single-token gate+up fusion
would save one 10 KB x read against ~1.3 MB of weight reads
(<1%). No Qwen4 caller has batch >= 32. No code shipped.
