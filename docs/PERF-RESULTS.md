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