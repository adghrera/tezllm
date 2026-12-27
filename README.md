# tezllm

Fast, from-scratch LLM inference for AMD GPUs — written in Rust with hand-written HIP kernels.

tezllm loads GGUF-quantized models and runs the full transformer forward pass directly on
ROCm/HIP, with **no dependency on llama.cpp or ggml**. The aim is a lightweight, high-performance
inference engine that ultimately serves an OpenAI-compatible API on modern AMD hardware.

> **Status.** Qwen3-4B runs through the `tezllm-cli` / `tezllm-server` front ends (GPU, with a
> CPU fallback) and matches llama.cpp end-to-end. Qwen4-35B-A3B runs through the
> `q4_gpu_generate` / `q4_generate` examples (~18.7–18.9 tok/s decode on a Radeon 8060S); the
> CLI and server do not yet support the `qwen4exp` architecture. See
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
  PLE, run via the `q4_*` examples: matrix multiplies (GEMVs) on the GPU, the remaining
  oracle-validated logic on the host.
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

| Variable | Purpose |
|---|---|
| `TEZLLM_SYNC=1` | Synchronize after every kernel launch (debug aid; kernels are async by default). |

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

The CLI and server currently load Qwen3 models only, so Qwen4 is run through the
`tezllm-core` examples. They take the two GGUF parts in order, a raw prompt, and a
token count (greedy decoding, no chat template):

```bash
# Hybrid GPU path: GEMVs on the device, SSM / attention / MoE / PLE on the host.
cargo run --release -p tezllm-core --example q4_gpu_generate -- \
  models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  "The capital of France is" 64

# CPU reference path (same arguments; ~0.8 tok/s, useful as a correctness check).
cargo run --release -p tezllm-core --example q4_generate -- \
  models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  "The capital of France is" 64
```

The prompt and token count are optional (defaults: `"The capital of France is"`, 8 tokens).
Weight upload takes ~9 s; decode runs at ~18.7–18.9 tok/s on a Radeon 8060S
(`gfx1151`), bit-identical to the CPU path. Set `TEZLLM_PROFILE=1` (plus
`TEZLLM_PROFILE_CALLS=1` for per-call-type detail) to print phase / GEMV timing.

To verify that all 912 tensors of both parts resolve and fit on the device:

```bash
cargo run --release -p tezllm-core --example qwen4_load -- \
  models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf
```

### Options

| Flag | Default | Description |
|---|---|---|
| `--prompt <PROMPT>` | — | One-shot prompt (chat template applied). Mutually exclusive with `--chat`. |
| `--chat` | off | Interactive chat REPL. |
| `--system <SYSTEM>` | — | System prompt (chat modes). |
| `--max-tokens <N>` | `256` | Maximum tokens to generate per turn. |
| `--temp <T>` | `0.6` | Sampling temperature (`0` = greedy). |
| `--top-k <K>` | `20` | Top-k truncation. |
| `--top-p <P>` | `0.95` | Nucleus (top-p) threshold. |
| `--seed <S>` | `24301` | RNG seed (same seed + prompt ⇒ same output). |
| `--ctx <N>` | `8192` | KV cache context length (sequence positions). |
| `--device <D>` | `auto` | Compute backend: `auto` (prefer GPU, fall back to CPU), `gpu`, or `cpu`. |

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
PLE stay on the host over the fp32 activations the kernels return. It is driven by the
`q4_gpu_generate` / `q4_generate` examples above, not by the `Engine` yet.

## License

MIT — see [LICENSE](LICENSE).