# tezllm

Fast, from-scratch LLM inference for AMD GPUs — written in Rust with hand-written HIP kernels.

tezllm loads GGUF-quantized models and runs the full transformer forward pass directly on
ROCm/HIP, with **no dependency on llama.cpp or ggml**. The aim is a lightweight, high-performance
inference engine that ultimately serves an OpenAI-compatible API on modern AMD hardware.

> **Status.** Qwen3-4B and Qwen4-35B-A3B both run through the `tezllm-cli` (GPU, with a CPU
> fallback) and match llama.cpp end-to-end. On a Radeon 8060S (`gfx1151`), Qwen3-4B decode
> runs at ~53 tok/s with `--gemv-mmvq` (llama.cpp: ~72 tok/s) and Qwen4 decode at ~30 tok/s.
> The OpenAI-compatible server currently serves Qwen3 only. See
> [`docs/TASKS.md`](docs/TASKS.md) for current work and
> [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) for measured numbers.

## Features

- **From-scratch engine** — hand-written HIP kernels (GEMV, RMSNorm, RoPE, SwiGLU, causal
  attention with online softmax) compiled at build time with `hipcc` and linked via FFI.
- **GGUF quantized weights** — `Q4_K` / `Q5_K` / `Q6_K` / `Q8_0` / `IQ4_NL` / `F16` / `BF16`,
  including multi-part (split) models; weights stay quantized on-device and dequantize inside
  the GEMV kernel.
- **Qwen3-4B** — dense transformer through the CLI and the OpenAI-compatible server.
- **Qwen4-35B-A3B** — hybrid 256-expert MoE (8 active) with SSM layers, hyper-connections and
  PLE through the CLI: matrix multiplies (GEMVs) on the GPU, the remaining oracle-validated
  logic on the host.
- **Oracle-validated tokenizer** — hand-rolled BPE that reproduces Hugging Face `tokenizers`
  semantics exactly (verified by differential fuzzing).
- **Per-layer KV cache** — correct causal attention across all layers, with incremental
  multi-turn reuse (longest-common-prefix) and safe re-prefill on divergence.
- **Sampling** — greedy, temperature, top-k, top-p; reproducible per seed.
- **Qwen3 instruct chat** — built-in chat template today; Jinja templates are planned.

## Requirements

| | |
|---|---|
| **OS** | Linux |
| **GPU** | AMD via ROCm — currently `gfx1151` (Strix Halo / Ryzen AI Max+); `gfx1201` (Radeon AI PRO R9700) is targeted |
| **ROCm** | 7.x (tested with ROCm 7.1; `hipcc` on `PATH`) |
| **Rust** | stable — see [`rust-toolchain.toml`](rust-toolchain.toml) (tested with 1.101) |
| **Disk** | ~3 GB for the Qwen3-4B `Q4_K_M` model; ~36 GB for the Qwen4-35B `UD-Q4_K_XL` pair |

## Build

```bash
git clone git@github.com:adghrera/tezllm.git
cd tezllm
cargo build --release
```

The build script (`crates/hip/build.rs`) locates `hipcc`, compiles
`crates/hip/kernels/tezllm_kernels.hip` for the target GPU architectures, archives it into a
static library, and links it against `libamdhip64` (with an rpath so the binary finds the ROCm
runtime without `LD_LIBRARY_PATH`). The CLI binary lands at `target/release/tezllm-cli`.

### Build-time environment variables

| Variable | Default | Purpose |
|---|---|---|
| `TEZLLM_GPUS` | `gfx1151,gfx1201` | Comma-separated GPU archs to compile for. Set `host` to auto-detect via `rocminfo`. |
| `TEZLLM_HIPCC` | auto-detected | Explicit path to `hipcc` if it is not on `PATH` / `$HIP_PATH` / `$ROCM_PATH`. |
| `TEZLLM_KERNELS` | *(unset)* | Set `0` to skip the HIP kernel build (`cargo doc` / CI only — linking will then fail). |
| `TEZLLM_RPATH` | *(unset)* | Extra colon-separated directories appended to the binary's rpath. |

### Runtime environment variables

Most feature flags can be set either as a CLI flag (see
[Options](#options)) or by setting the corresponding environment variable
before starting the process; the CLI flags are equivalent to setting the
variable. All feature flags are **off by default** — disabling them restores
the plain per-token path exactly.

| Variable | CLI flag | Default | Purpose |
|---|---|---|---|
| `TEZLLM_PREFILL_GEMM=1` | `--prefill-gemm` | off | Batched prefill (T-015): forward prompt chunks of 8 tokens with GEMM kernels instead of per-token GEMVs. Qwen3 GPU only; ~3× prefill. |
| `TEZLLM_SPEC_DECODE=1` | `--spec-decode` | off | Speculative decoding (T-013, Qwen3, greedy only): n-gram drafts verified in one batched pass. Roughly neutral on Qwen3; kept for experimentation. |
| `TEZLLM_DRAFT_TOKENS=<N>` | `--draft-tokens <N>` | `2` | Max draft tokens per speculative round (1–8; also used by `--mtp`). |
| `TEZLLM_KV_FP16=1` | `--kv-fp16` | off | fp16 KV cache (T-017, Qwen3 only): halves K/V memory (scores stay fp32). Roughly neutral on speed until long contexts. |
| `TEZLLM_GEMV_MMVQ=1` | `--gemv-mmvq` | off | MMVQ-style int8 GEMV (T-019, Qwen3): Q4_K/Q6_K/Q8_0 decode GEMVs with shared-memory x staging + `sudot4` dots. ~53 tok/s on Qwen3-4B vs ~46 without. |
| `TEZLLM_HIP_GRAPHS=1` | `--hip-graphs` | off | HIP graphs (T-016, Qwen3): capture one decode step and replay it per token. Measured neutral (host already enqueues ahead of the GPU). |
| `TEZLLM_QWEN4_MTP=1` | `--mtp` | off | MTP speculative decoding (T-020, Qwen4 only, greedy only): draft with the built-in `blk.40.nextn` block, verify with the trunk in one batched pass. Still slower than plain Qwen4 decode (~20 vs ~30 tok/s); the draft block loads only when set. |
| `TEZLLM_QWEN4_GEMM_FAST=1` | `--qwen4-gemm-fast` | off | Fast Qwen4 GEMV/GEMM kernels (T-021, Qwen4 only): shared-memory staged `sudot4` kernels. ~30 tok/s Qwen4 decode vs ~29 without. |
| `TEZLLM_QWEN4_PREFILL_BATCH=1` | `--qwen4-prefill-batch` | off | Batched Qwen4 prefill (T-022, Qwen4 only): forward prompt/suffix chunks of 8 tokens with GEMM. ~50 vs ~30 tok/s prefill; decode unchanged. |
| `TEZLLM_QWEN4_LOOKUP=1` | `--lookup` | off | Prompt-lookup speculative decode (T-023, Qwen4 only, greedy only): draft from copies of earlier text, verified in one batched pass. Roughly neutral (see BENCHMARKS). |
| `TEZLLM_LOOKUP_TOKENS=<N>` | — | `8` | Max prompt-lookup draft length (1–64). |
| `TEZLLM_MTP_ADAPTIVE=1` | — | off | Adaptive MTP draft length (T-024): grow/shrink k by recent acceptance, capped at `TEZLLM_DRAFT_TOKENS`. |
| `TEZLLM_FUSE_QK=1` | `--fuse-qk` | off | Fused QK front-end (T-025, Qwen3): q/k norm + RoPE + cache writes in one launch. +2.5 tok/s decode with `--gemv-mmvq`. |
| `TEZLLM_HEAD_SCREEN=1` | `--head-screen` | off | Screened greedy head (T-029, Qwen3, greedy only): 2-bit dithered sketch of the Q6_K lm_head bounds every row; exact logits only for rows that can still win. ~0.4–0.5 ms/token faster; sketch (~109 MB for Qwen3-4B) built at load. |
| `TEZLLM_READAHEAD=1` | `--readahead` | off | Weight read-ahead on a side stream (T-030, Qwen3): warm gate/up into L2 beside attention. Measured neutral-to-negative; kept for experimentation. `TEZLLM_READAHEAD_MB` sizes the slice (default 12). |
| `TEZLLM_SYNC=1` | — | off | Synchronize after every kernel launch (debug aid; kernels are async by default). |
| `TEZLLM_PROFILE=1` | — | off | Per-phase / per-kernel timing (`TEZLLM_PROFILE_CALLS=1` adds a per-call table). |
| `TEZLLM_DEVICE=<auto\|gpu\|cpu>` | `--device <D>` | `auto` | Backend selection when `--device` is not given. |
| `TEZLLM_DEV_SSM=0` / `TEZLLM_DEV_HC=0` / `TEZLLM_DEV_MOE=0` | — | on | Qwen4 kill switches: fall back to the host SSM / hyper-connection / MoE paths. |
| `TEZLLM_HEARTBEAT=<µs\|0>` | — | 25 µs | Qwen4 keep-awake heartbeat between GEMVs; `0` disables. |
| `TEZLLM_MMVQ_BLOCK=<128\|256\|512\|1024>` | — | `512` | MMVQ block size (threads per block) tuning knob; measured neutral. |
| `TEZLLM_MTP_DEBUG=1` | — | off | Print MTP round / drafted / accepted statistics. |
| `TEZLLM_NEXTN_TIMING=1` | — | off | Print per-stage timing for each MTP draft forward. |
| `TEZLLM_HIP_GRAPHS_DEBUG=1` | — | off | Verbose HIP graph capture diagnostics. |
| `TEZLLM_DEBUG_BATCH=1` | — | off | Verbose Qwen4 `gemv_batch` diagnostics. |
| `TEZLLM_CHAT_DEBUG=1` | — | off | Verbose chat-session diagnostics. |

The Qwen4 sparse-attention flag `TEZLLM_QWEN4_SPARSE_ATTN` (T-018) is
reserved for future work and currently has no effect.

## Get a model

Model weights are **not** in the repo (`models/` and `*.gguf` are gitignored). Download a GGUF
quant into `models/`. The two supported models are **Qwen3-4B-Instruct-2507** and
**Qwen4-35B-A3B**; unsloth publishes GGUF mirrors on Hugging Face. Qwen3 example:

```bash
hf download unsloth/Qwen3-4B-Instruct-2507-GGUF Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --local-dir models/
```

### Qwen4-35B-A3B (Qwen4)

The Qwen4 target is the two-part `UD-Q4_K_XL` quant (24.7 GB + 11.5 GB) from
`unsloth/Qwen4-35B-A3B-GGUF`. Download both parts into `models/` (flattening the
`UD-Q4_K_XL/` subfolder if your downloader nests it):

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF \
  "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" --local-dir models/
hf download unsloth/Qwen4-35B-A3B-GGUF \
  "UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf" --local-dir models/
```

## Run

### One-shot prompt

```bash
./target/release/tezllm-cli run models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --prompt "The capital of France is" --temp 0
```

### Interactive chat

```bash
./target/release/tezllm-cli run models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --chat
```

Type one message per line; `/reset` clears the conversation, `/exit` (or `/q`) quits.

### Qwen4-35B-A3B

The CLI detects the architecture from `general.architecture`, so the same
`run` / `bench` commands work with the two Qwen4 parts in order (chat template
applied, `--device auto` by default):

```bash
./target/release/tezllm-cli run \
  models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --prompt "What is the capital of France?" --temp 0 --max-tokens 64

./target/release/tezllm-cli run \
  models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf --chat
```

Weight upload takes ~10 s; decode runs at ~30 tok/s on a Radeon 8060S
(`gfx1151`, with `--qwen4-gemm-fast`). Qwen4 chat is incremental: it forwards
only the new suffix each turn and carries the recurrent state (SSM, conv,
PLE, KV) across turns. `--device cpu` runs the same forward pass on the
host (~1 tok/s).

Qwen4 MTP speculative decoding (`--mtp`, greedy only) drafts with the
built-in `blk.40.nextn` block and verifies with the trunk in one batched
pass. It is still slower than plain decode (~20 vs ~30 tok/s at the default
`--draft-tokens 2`), so it stays off by default; see `docs/TASKS.md` (T-020).

Raw-prompt, no-chat-template generation is still available via the examples
(`q4_gpu_generate` for the hybrid GPU path, `q4_generate` for the CPU
reference; both take `<part1> <part2> ["prompt"] [n_tokens]`), and
`qwen4_load` verifies that all 912 tensors resolve and fit on the device.
Set `TEZLLM_PROFILE=1` (plus `TEZLLM_PROFILE_CALLS=1`) for phase / GEMV timing.

### Options

`run` and `bench` share the performance flags below; `run` also takes the
sampling flags. Every performance flag is off by default and is equivalent
to its `TEZLLM_*` environment variable (see
[Runtime environment variables](#runtime-environment-variables)).

| Flag | Default | Description |
|---|---|---|
| `--prompt <PROMPT>` | — | One-shot prompt (chat template applied). Mutually exclusive with `--chat`. |
| `--chat` | off | Interactive chat REPL. |
| `--system <SYSTEM>` | — | System prompt (chat modes). |
| `--max-tokens <N>` | `256` (`run`); `64` (`bench`) | Maximum tokens to generate per turn / per decode-benchmark run. |
| `--temp <T>` | `0.6` | Sampling temperature (`0` = greedy). |
| `--top-k <K>` | `20` | Top-k truncation. |
| `--top-p <P>` | `0.95` | Nucleus (top-p) threshold. |
| `--min-p <P>` | `0.0` | Min-p threshold (`0` = disabled). |
| `--repeat-penalty <P>` | `1.0` | llama.cpp-style repetition penalty (`1.0` = disabled). |
| `--freq-penalty <P>` | `0.0` | OpenAI frequency penalty, scaled by token count. |
| `--presence-penalty <P>` | `0.0` | OpenAI presence penalty, flat per token. |
| `--seed <S>` | `24301` | RNG seed (same seed + prompt ⇒ same output). |
| `--ctx <N>` | `8192` (`run`); `2048` (`bench`) | KV cache context length (sequence positions). |
| `--device <D>` | `auto` | Compute backend: `auto` (prefer GPU, fall back to CPU), `gpu`, or `cpu`. |
| `--prefill-gemm` | off | Batched prefill (T-015, Qwen3 GPU only). `TEZLLM_PREFILL_GEMM=1`. |
| `--spec-decode` | off | Speculative decoding (T-013, Qwen3, greedy only). `TEZLLM_SPEC_DECODE=1`. |
| `--draft-tokens <N>` | `2` | Max draft tokens per speculative round (1–8). `TEZLLM_DRAFT_TOKENS=<N>`. |
| `--kv-fp16` | off | fp16 KV cache (T-017, Qwen3 only). `TEZLLM_KV_FP16=1`. |
| `--gemv-mmvq` | off | MMVQ-style int8 GEMV (T-019, Qwen3). `TEZLLM_GEMV_MMVQ=1`. |
| `--hip-graphs` | off | HIP graphs (T-016, Qwen3). `TEZLLM_HIP_GRAPHS=1`. |
| `--mtp` | off | MTP speculative decoding (T-020, Qwen4 only, greedy only). `TEZLLM_QWEN4_MTP=1`. |
| `--qwen4-gemm-fast` | off | Fast Qwen4 GEMV/GEMM kernels (T-021, Qwen4 only). `TEZLLM_QWEN4_GEMM_FAST=1`. |
| `--qwen4-prefill-batch` | off | Batched Qwen4 prefill (T-022, Qwen4 only). `TEZLLM_QWEN4_PREFILL_BATCH=1`. |
| `--lookup` | off | Prompt-lookup speculative decode (T-023, Qwen4 only, greedy only). `TEZLLM_QWEN4_LOOKUP=1`. |

`bench` additionally takes `--prompt <TEXT>` (default `The capital of France is`),
`--prefill-lens <CSV>` (default `32,128`), `--iters <N>` (default `3`),
`--no-warmup`, and `--json` (machine-readable report).

Generation stats (tokens/sec, load time) go to **stderr**, so stdout stays pipeable.

You can also run without building first:

```bash
cargo run --release -p tezllm-cli -- run models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --chat
```

## Serve (OpenAI-compatible API)

`tezllm-server` exposes the loaded model over an OpenAI-compatible REST API, so existing OpenAI
SDKs and tooling work against it unchanged. It currently serves Qwen3 models only (Qwen4 has
no server integration yet).

```bash
./target/release/tezllm-server models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080
```

| Endpoint | Description |
|---|---|
| `GET /v1/models` | Lists the loaded model. |
| `POST /v1/chat/completions` | Chat — stateless; the full `messages` history is rendered with the chat template on each request. |
| `POST /v1/completions` | Legacy raw-text completion. |
| `POST /v1/embeddings` | Embeddings via last-token pooling (L2-normalised; `dimensions` truncates + renormalises). The loaded model is a causal LM, not a trained embedding model — treat vectors as a rough similarity signal. |
| `GET /health` | Liveness probe (`{"status":"ok","model":...}`). |
| `GET /metrics` | Prometheus text exposition: requests/errors per endpoint, token counters, in-flight gauge, uptime. |

```bash
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Qwen3-4B-Instruct-2507-Q4_K_M",
  "messages": [{"role": "user", "content": "The capital of France is"}],
  "temperature": 0
}'
```

Requests are serialised (single GPU, single model); `temperature`, `top_p`, `max_tokens`, `seed`,
and string `stop` sequences are honoured. Streaming (`stream: true`) is **not** implemented yet
(returns `501`) and is tracked as a follow-up.

## Architecture

```
crates/
  gguf/        GGUF parser — mmap, multi-part open, zero-copy tensor access
  tokenizer/   hand-rolled BPE (NFC → added-token split → Qwen split regex → merge), HF-equivalent
  hip/         ROCm/HIP backend — Device/Buffer wrappers, FFI to compiled kernels, refcpu reference
  core/        inference runtime — config, weights, kv_cache, engine (forward), sampler, chat
  cli/         command-line interface (tezllm-cli)
  server/      OpenAI-compatible HTTP serving API (tezllm-server)
```

Per-token forward pass:

```
embed → per layer { attn pre-norm → QKV → per-head QK-norm → RoPE
                    → causal attention over the per-layer KV cache → out-proj + residual
                    → FFN pre-norm → SwiGLU → down-proj + residual }
      → final norm → tied lm_head
```

This matches llama.cpp's `qwen3.cpp` `build_backbone()` operation-for-operation, which is how the
implementation was validated.

The Qwen4 forward pass (`crates/core/src/qwen4/`) is a hybrid: every matrix multiply runs as a
HIP GEMV on the device, while the SSM recurrence, attention, hyper-connections, MoE routing and
PLE stay on the host over the fp32 activations the kernels return. The `Qwen4Engine`
(`crates/core/src/qwen4/engine.rs`) drives it from the CLI, alongside the `q4_*` examples.

## License

MIT — see [LICENSE](LICENSE).