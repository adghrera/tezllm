# AGENTS.md

Instructions for AI coding agents working in the **tezllm** repository. Read this before making
changes.

## What this project is

tezllm is a from-scratch LLM inference engine in Rust for AMD GPUs (ROCm/HIP). It loads GGUF
quantized models and runs the transformer forward pass with hand-written HIP kernels — **no
llama.cpp, no ggml**. Current state: **P0 complete** — the core forward pass and a CLI are
implemented and validated end-to-end against llama.cpp on Qwen3-4B. See `README.md` for the
overview and `docs/TASKS.md` for what's next.

## Task workflow

Work is tracked in two places:

| File | Purpose |
|---|---|
| `docs/TASKS.md` | Pending tasks and future work. |
| `docs/COMPLETED-nnnnn.md` | Numbered archives of completed tasks. |

### Task format

Every task in `docs/TASKS.md` is a block like:

```markdown
### T-001 · One-line title

- **Priority:** High | Medium | Low
- **Phase:** P1 | P2 | ...   (roadmap phase; omit if none)
- **Added:** YYYY-MM-DD
- **Summary:** one line
- **Description:** detailed ...
```

- IDs (`T-nnn`) are **stable and never reused**. A new task takes the next free number.
- Priority is one of **High / Medium / Low**.
- `Added` is the date the task was created (`YYYY-MM-DD`).

### Choosing work

Unless the user directs otherwise, pick the **highest-priority incomplete task** in
`docs/TASKS.md` (High → Medium → Low; within a priority, lowest ID first).

### Completing a task

When you finish a task:

1. **Cut its block** out of `docs/TASKS.md`.
2. **Paste it into the active `docs/COMPLETED-nnnnn.md`**, keeping all original fields and adding a
   **`Completed:`** date (and a one-line note on how it was done, if useful).
3. **Numbering:** the first archive is `docs/COMPLETED-00000.md`. Each archive holds **up to 30**
   completed tasks; when one reaches 30, start the next number (`COMPLETED-00001.md`, and so on).
   Always append to the **highest-numbered archive that is not yet full**.
4. **Commit** with a message that references the task ID, e.g. `T-003: add MIT LICENSE file`.
   Push to `main` when asked.

If a task is only partially done, **leave it in `TASKS.md`** and add a note about what remains.
Never delete a task without moving it into a COMPLETED archive.

## Build, test, run

```bash
export PATH="$HOME/.cargo/bin:$PATH"        # if cargo is not already on PATH
cargo build --release                        # compiles HIP kernels via hipcc, then links
cargo test --workspace                       # unit tests (GPU kernel tests are --ignored)
cargo test -p tezllm-hip -- --ignored        # GPU kernel tests (needs a supported AMD GPU)

./target/release/tezllm-cli run models/<model>.gguf --chat
```

Relevant environment variables:

| Variable | Effect |
|---|---|
| `TEZLLM_GPUS` | GPU archs to compile for (default `gfx1151,gfx1201`; `host` = auto-detect). |
| `TEZLLM_HIPCC` | Explicit path to `hipcc`. |
| `TEZLLM_KERNELS=0` | Skip the HIP kernel build (doc/CI only; linking will then fail). |
| `TEZLLM_RPATH` | Extra rpath dirs for the binary. |
| `TEZLLM_SYNC=1` | Synchronize after every kernel launch (debug aid). |

## Codebase layout

```
crates/
  gguf/        GGUF parser — mmap, multi-part open, zero-copy tensor access
  tokenizer/   hand-rolled BPE (NFC → added-token split → Qwen split regex → merge)
  hip/         ROCm/HIP backend — Device/Buffer, FFI to kernels, refcpu reference
  core/        inference runtime — config, weights, kv_cache, engine, sampler, chat
  cli/         command-line interface (tezllm-cli)
```

## Conventions & gotchas

- Rust **edition 2021**, stable toolchain (see `rust-toolchain.toml`).
- **Model weights are gitignored** (`models/`, `*.gguf`) — never commit them.
- `cargo` may need `export PATH="$HOME/.cargo/bin:$PATH"` in a fresh shell.
- GPU kernel tests require a supported AMD GPU + ROCm; they are marked `--ignored`.
- The `refcpu` module is the **golden reference** for quant dequantization — keep kernel dequant in
  sync with it.
- The KV cache is **per-layer** (`[n_layer, max_seq, n_kv, head_dim]`). Do not regress to a single
  shared buffer; that was the incoherent-generation bug.
- Special tokens like `<|im_start|>` must be **constructed programmatically** (push the chars);
  literal copies get mangled through some tooling.
- Qwen3 `head_dim` comes from `qwen3.attention.key_length` (128), **not** `n_embd / n_head`.

## Validation

- Run `cargo test --workspace` (and the `--ignored` kernel tests if a GPU is available).
- For forward-pass changes, compare against the CPU reference
  (`cargo run -p tezllm-core --example cpuforward`) and/or the llama.cpp oracle.
- Known-good smoke test: greedy completion of *"The capital of France is"* should produce
  *"The capital of France is Paris."* on Qwen3-4B.