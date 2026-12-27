# tezllm

Fast, from-scratch LLM inference for AMD GPUs — written in Rust with hand-written HIP kernels.

tezllm loads GGUF-quantized models and runs the full transformer forward pass directly on
ROCm/HIP, with **no dependency on llama.cpp or ggml**. The aim is a lightweight, high-performance
inference engine that ultimately serves an OpenAI-compatible API on modern AMD hardware.

> **Status — P0 complete; P1 serving underway.** The core forward pass and a CLI are implemented
> and validated end-to-end against llama.cpp on Qwen3-4B (greedy output matches, coherent across
> prompts). An OpenAI-compatible serving API (`tezllm-server`) now works (non-streaming); Jinja
> chat templates and SSE streaming are the next P1 steps. Kernel performance tuning is a later
> phase.

## Features

- **From-scratch engine** — hand-written HIP kernels (GEMV, RMSNorm, RoPE, SwiGLU, causal
  attention with online softmax) compiled at build time with `hipcc` and linked via FFI.
- **GGUF quantized weights** — `Q4_K` / `Q6_K` / `Q8_0` / `F16` / `BF16`, including multi-part
  (split) models; weights stay quantized on-device and dequantize inside the GEMV kernel.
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
| **Disk** | ~3 GB for the Qwen3-4B `Q4_K_M` model |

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
quant into `models/`. The project currently targets **Qwen3-4B-Instruct-2507**; unsloth publishes
GGUF mirrors on Hugging Face. Example (adapt the repo / quant file name to what the repo lists):

```bash
hf download unsloth/Qwen3-4B-Instruct-2507-GGUF Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --local-dir models/
```

Multi-part (split) models are supported — pass every part in order (see below).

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

### Multi-part model

```bash
./target/release/tezllm-cli run \
  models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --chat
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

Generation stats (tokens/sec, load time) go to **stderr**, so stdout stays pipeable.

You can also run without building first:

```bash
cargo run --release -p tezllm-cli -- run models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf --chat
```

## Serve (OpenAI-compatible API)

`tezllm-server` exposes the loaded model over an OpenAI-compatible REST API, so existing OpenAI
SDKs and tooling work against it unchanged.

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

## Roadmap

- [x] **P0** — core forward pass + CLI (Qwen3-4B), validated end-to-end against llama.cpp
- [ ] **P1** — OpenAI-compatible serving API — *non-streaming server done; SSE streaming + Jinja
  chat templates remain*
- [ ] **P2** — Glimmer 1.5 vision
- [ ] **P3** — Qwen4-35B (multi-part model validation)
- [ ] **P4** — kernel tuning + Radeon AI PRO R9700 (`gfx1201`)

## License

MIT — see [LICENSE](LICENSE).