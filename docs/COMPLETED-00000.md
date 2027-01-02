# tezllm — Completed Tasks (archive 00000)

Completed tasks are moved here from `docs/TASKS.md`. Each entry keeps its original fields
(**Priority**, **Phase**, **Added**, **Summary**, **Description**) and adds a **Completed** date
(and a one-line note on how it was done, if useful).

This archive holds **up to 30** completed tasks. When it reaches 30, new completions go to
`docs/COMPLETED-00001.md`, and so on. See [`AGENTS.md`](../AGENTS.md) for the full workflow.

---

### T-001 · OpenAI-compatible HTTP serving API

- **Priority:** High
- **Phase:** P1 (serving)
- **Added:** 2026-12-26
- **Summary:** Expose the engine over an OpenAI-compatible REST API.
- **Description:** Implement an HTTP server (e.g. `axum`) that maps OpenAI-style requests onto
  `Engine` / `ChatSession`. Required endpoints: `/v1/chat/completions` (streaming and
  non-streaming), `/v1/completions`, and `/v1/models`. This is the P1 milestone and the primary
  user-facing surface; existing OpenAI SDKs and tooling should work against tezllm unchanged.
- **Completed:** 2026-12-26
- **Notes:** New `crates/server` binary (`tezllm-server`, axum 0.8 + tokio). Implements
  `GET /v1/models`, `POST /v1/chat/completions` (stateless — renders the full conversation each
  request via the existing Qwen3 template), and `POST /v1/completions` (legacy raw text). The
  engine is shared as `Arc<Mutex<Engine>>` and every generation runs in `tokio::task::
  spawn_blocking`, so requests serialise on the GPU while the async runtime stays free. OpenAI
  request fields are parsed leniently (unknown fields ignored); sampling overrides
  (temperature/top_p/max_tokens/seed), string `stop` truncation, and `finish_reason` are
  supported. 14 unit tests cover JSON mapping, message/role mapping, stop truncation and
  finish_reason. Validated live against Qwen3-4B: greedy chat → "Paris." / "Tokyo", legacy
  completion with `finish_reason: length`, and 400/501 error paths. **SSE streaming
  (`stream: true`) was deliberately split out to T-004** (currently returns 501) to keep this
  change reviewable and let T-004 own incremental token decoding.

### T-015 · Per-turn prefill + decode speed logging

- **Priority:** High
- **Added:** 2026-12-26
- **Summary:** Report prefill and decode throughput (tok/s) for every completed turn/prompt.
- **Description:** Direct user request. Time the prefill and decode phases of each generation and
  surface tokens/sec for both, in the CLI logs (per turn) and the server logs (per request), so
  performance is visible without extra tooling.
- **Completed:** 2026-12-26
- **Notes:** Added `GenStats` (prompt/completion token counts + prefill/decode seconds, with
  `prefill_tps()` / `decode_tps()`) and `GenOutput` in `tezllm-core`; `Engine::generate` and
  `ChatSession::turn` now time both phases and `ChatReply` carries the stats. The CLI prints
  `[prefill … tok/s | decode … tok/s]` per turn; `tezllm-server` logs the same per request to
  stderr. Verified live on Qwen3-4B (e.g. prefill 9.6 tok/s, decode 8.7 tok/s).

### T-002 · Jinja chat-template support

- **Priority:** High
- **Phase:** P1 (serving)
- **Added:** 2026-12-26
- **Summary:** Replace the hardcoded Qwen3 template with model-supplied Jinja templates.
- **Description:** Load each model's `chat_template` from the GGUF tokenizer metadata and render it
  with a Jinja2 engine, the way llama.cpp does. Needed for the serving API to work with arbitrary
  chat models and for correct multi-turn behavior across models. Tool/function-call template
  variants are a follow-on.
- **Completed:** 2026-12-26
- **Notes:** `Tokenizer` now reads GGUF `tokenizer.chat_template` (new `chat_template()` getter).
  New `chat::render_jinja` renders with **minijinja** (+ `minijinja-contrib`'s `pycompat` for the
  Python string methods the templates use — `.startswith`, `.split`, …) and `chat::render_auto`
  picks the model template when present, else the hardcoded Qwen3 fallback. `ChatSession::turn` and
  the server's chat handler both go through `render_auto`; the server captures the template once at
  startup. The template gets `messages` (system first), `tools` (empty — tool calls are a
  follow-on) and `add_generation_prompt`. 4 new unit tests; the real Qwen3 GGUF template renders
  byte-identical to the hardcoded one, and live smoke tests (CLI + server) still produce
  "Paris." / "Tokyo" / "2 + 2 = 4.". Stop-token ids remain Qwen3-specific (only `eos` generalises);
  generalising stops across models is left as future work.

### T-003 · Add the MIT LICENSE file

- **Priority:** High
- **Added:** 2026-12-26
- **Summary:** Ship the LICENSE file that Cargo.toml and the README already declare.
- **Description:** `Cargo.toml` and `README.md` declare the MIT license, but there is no `LICENSE`
  file. Add the standard MIT text so the public repository is unambiguous. Low effort; do it soon.
- **Completed:** 2026-12-26
- **Notes:** Added the standard MIT `LICENSE` (copyright 2026 adghrera, matching the repo owner)
  and pointed the README's License section at it. `Cargo.toml` already declared `license = "MIT"`.

### T-004 · Streaming (SSE) responses for the serving API

- **Priority:** Medium
- **Phase:** P1 (serving)
- **Added:** 2026-12-26
- **Summary:** Return tokens incrementally via server-sent events.
- **Description:** Add SSE streaming to the serving API so `/v1/chat/completions` supports
  `stream: true`, matching the OpenAI streaming protocol (chunked `data:` frames ending in
  `data: [DONE]`). Important for perceived latency in chat. Depends on T-001.
- **Completed:** 2026-12-26
- **Notes:** `Engine::generate_streamed` takes an `on_token: &mut dyn FnMut(i32) -> bool`
  callback (returning `false` stops decoding early); the tokenizer is now an `Arc<Tokenizer>` on
  the engine so the server's callback can decode without contending with the engine lock. New
  `Tokenizer::decode_bytes` (byte-level view behind `decode`). Server-side `crates/server/src/
  stream.rs` adds `StreamingDecoder` (buffers partial multi-byte UTF-8 across tokens, emits only
  complete sequences — invalid bytes become one U+FFFD, matching `from_utf8_lossy`) and
  `StopFilter` (holds back tails that could complete a request-level stop, latches on match).
  `/v1/chat/completions` with `stream: true` returns axum `Sse` over a bounded mpsc channel:
  role chunk → content chunks → finish chunk → `data: [DONE]`; a slow client backpressures
  generation and a disconnect stops it. `finish_reason` is "length" iff max_tokens reached and no
  stop matched. 12 new unit tests (chunk shapes, UTF-8 splitting, stop filtering). Live-verified
  on Qwen3-4B: "Paris." streams token-by-token, `stop: ["Paris"]` truncates, max_tokens →
  "length", Japanese "Tokyo" streams intact; `chat(stream)` speed logged per request. (Streaming
  for `/v1/completions` remains a follow-on.)


### T-005 · Cargo.toml workspace metadata

- **Priority:** Medium
- **Added:** 2026-12-26
- **Summary:** Fill in description/repository/keywords so crate metadata is complete.
- **Description:** The workspace and crate manifests set only `version`, `edition`, and `license`.
  Add `description`, `repository`, `homepage`, `readme`, `keywords`, and `categories`, and point
  `license-file` at the new LICENSE. Improves `cargo metadata` output and crates.io readiness.
- **Completed:** 2026-12-26
- **Notes:** Added `repository`, `readme`, `keywords` (`llm`/`inference`/`amd`/`rocm`/`gpu`) and
  `categories` (`science`/`hardware-support`) to `[workspace.package]`; every crate inherits them
  via `<field>.workspace = true` (verified with `cargo metadata` + `cargo package --list`, which
  resolves `readme` to the root README). Each crate keeps its own specific `description` (they
  already had accurate ones). Two requested fields were intentionally **not** added because cargo
  1.101 warns against them (both warn-by-default lints, so adding them would greet every build):
  `homepage` is redundant with `repository` (`cargo::redundant_homepage` — crates.io defaults the
  homepage to the repo), and `license-file` is unnecessary next to an SPDX `license` (cargo: "use
  `license` if the license is a standard SPDX expression" — MIT is; the root `LICENSE` remains the
  normative file). A workspace-level `description` was also left out (no crate inherits it →
  `unused_workspace_package_fields`). Result: complete, warning-free, crates.io-ready metadata.


### T-006 · CI pipeline (build + test)

- **Priority:** Medium
- **Added:** 2026-12-26
- **Summary:** Add GitHub Actions to build and test on push/PR.
- **Description:** Add a workflow that runs `cargo build` and `cargo test --workspace` on push and
  pull requests. GPU kernel tests need ROCm (unavailable on hosted runners), so CI should run the
  CPU-side tests (tokenizer, gguf, core unit tests) and optionally a `TEZLLM_KERNELS=0` doc build;
  a GPU-equipped self-hosted runner can be added later for the `--ignored` kernel tests.
- **Completed:** 2026-12-26
- **Notes:** Added `.github/workflows/ci.yml` (push→main + all PRs, `ubuntu-latest`, cargo
  registry/git/target cached, `TEZLLM_KERNELS=0` job-wide). A literal `cargo build/test
  --workspace` is impossible on hosted runners (no hipcc, and the cli/server binaries + hip lib
  tests link the kernel lib), so the workflow adapts to what is verifiable without ROCm:
  (1) `cargo check --workspace --all-targets` type-checks **every** crate — check never links, so
  the missing kernel symbols don't matter; (2) `cargo test -p tezllm-gguf -p tezllm-tokenizer
  -p tezllm-core -p tezllm-server` runs the CPU-side tests — their unit tests never touch the GPU,
  so the kernel-referencing code is dead-code-eliminated at link time and the binaries link
  cleanly (verified: 47 tests pass with `TEZLLM_KERNELS=0`); (3) `cargo doc --workspace --no-deps`
  (the optional doc build). The GPU `--ignored` kernel tests stay for a future self-hosted runner.
  Workflow validated with `actionlint` (clean) and every command run locally under
  `TEZLLM_KERNELS=0`.

### T-007 · CPU inference fallback

- **Priority:** Medium
- **Added:** 2026-12-26
- **Summary:** Promote the refcpu reference into a real CPU backend.
- **Description:** The `refcpu` module in `tezllm-hip` reimplements every quant layout on the CPU
  as the golden reference for kernel unit tests. Wire it into the engine as an actual fallback
  backend so tezllm can run without a supported AMD GPU (useful for development, CI, and users
  without ROCm). Needs a backend-selection layer in `Engine`.
- **Completed:** 2026-12-26
- **Notes:** Introduced a backend abstraction: a new `Backend` trait + `BackendKind` (Gpu/Cpu, with
  `parse`/`from_env`/`Display`) in `crates/core/src/backend.rs`. `Engine` is now a thin wrapper
  (public `config` + `Arc<Tokenizer>` + private `Box<dyn Backend>`) whose generation loop — prefill,
  sampling, stop handling, and the KV-cache-aware `ChatSession` — is backend-agnostic; a backend
  only runs one `forward` step per token (the trait takes `&Qwen3Config`, so backends don't store
  config). The old per-token HIP forward pass moved verbatim into `GpuBackend` (the default). New
  `CpuBackend` (`crates/core/src/cpu.rs`) keeps weights in their on-disk **quantized** layout as
  host bytes (~2.3 GiB — memory-portable, not a ~16 GiB fp32 expansion), runs the GEMV through
  `refcpu` parallelised across output rows (`std::thread::scope`, bit-identical to the serial
  reference), dequantises the small norm tensors to fp32 at load, and mirrors every other op in
  pure Rust (RMSNorm, per-head QK-norm, NeoX RoPE, SwiGLU, causal GQA attention) over a
  position-indexed per-layer KV cache (`CtxOverflow` at `max_seq`). Backend selection:
  `Engine::load` (GPU, unchanged for compatibility), `Engine::load_backend(kind)`, and
  `Engine::load_auto` (honours `TEZLLM_DEVICE=cpu|gpu`, else prefers the GPU and **falls back to
  the CPU** when no GPU is present, so tezllm runs on machines without ROCm). CLI and server gained
  a `--device auto|gpu|cpu` flag (default `auto`). Added 8 pure-Rust unit tests for the CPU ops
  (CI-runnable, no GPU/model needed). Live-verified: the GPU path is a no-regression refactor
  ("Tokyo" unchanged), and the CPU backend produces the **identical** "Tokyo" on Qwen3-4B — loads
  in 0.6 s with 2.32 GiB weights and ~26× parallel speedup on 32 cores; the server's `/v1/models`,
  non-stream and SSE-stream chat all still work. Note: CPU decode is deliberately slow (~0.6 tok/s
  on Qwen3-4B) because `refcpu::gemv`/`dequant_at` is the scalar golden reference (it recomputes
  Q4_K block scales per element); the goal here is correctness/portability, and faster CPU kernels
  (block-wise dequant + SIMD) are future work.

### T-010 · End-to-end integration tests

- **Priority:** Medium
- **Added:** 2026-12-26
- **Summary:** Add generation-level tests that assert coherent output.
- **Description:** Complement the existing unit and kernel tests with end-to-end tests that run
  real prompts through the engine and assert expected completions (e.g. the capital-of-France
  smoke test). Decide whether to gate on a small fixture model or the dev Qwen3-4B model, and keep
  runtime reasonable.
- **Completed:** 2026-12-26
- **Notes:** New `crates/core/tests/e2e_generation.rs` with two generation-level tests: a raw
  completion of "The capital of France is" (the classic P0 smoke test) asserting the output contains
  "Paris", and a `ChatSession` turn answering "What is the capital of Japan? Answer in one word."
  asserting "Tokyo". **Gating decision:** the real dev Qwen3-4B model, not a fixture — a
  random-weight fixture could only prove the plumbing runs, not that the engine produces *correct*
  completions; the tests skip gracefully when the model is absent (same pattern as the tokenizer
  golden tests), so CI (no model) stays green. They are `#[ignore]`d (they need the multi-GB
  gitignored model and real generation time) and run locally via `cargo test -p tezllm-core
  --test e2e_generation -- --ignored`. To keep them runnable **and** linkable without ROCm, they
  use a new `Engine::load_cpu` constructor (added with this task) that references only the pure-Rust
  `CpuBackend` — a test touching `load_backend`/`load_auto` would statically pull in `GpuBackend`'s
  kernel symbols and fail the `TEZLLM_KERNELS=0` link (verified empirically). Greedy decoding
  (deterministic) + the model's EOS as a stop token keep the slow CPU path quick (~43 s for both
  tests on 32 cores). Verified: both pass against the live model (raw → " Paris…", chat → "Tokyo"),
  and the full CI-equivalent suite (`check --workspace --all-targets` + the 4-crate test set +
  `cargo doc`) is green.

### T-016 · Expose top_k in the OpenAI API

- **Priority:** Medium
- **Phase:** P2 (API)
- **Added:** 2026-12-26
- **Summary:** Let API clients override top-k sampling (the engine already supported it).
- **Description:** The sampler has supported `top_k` since P0 and the CLI exposes `--top-k`, but the
  HTTP API hardcoded the server default (`build_params` kept `defaults.top_k`), so API clients could
  not control top-k. Add `top_k` to `/v1/chat/completions` and `/v1/completions` and honour it.
- **Completed:** 2026-12-26
- **Notes:** Added `top_k: Option<usize>` to `ChatCompletionRequest` and `CompletionRequest`;
  `build_params` now takes `top_k` and uses `top_k.unwrap_or(defaults.top_k)` (the same
  override-or-default pattern as temperature/top_p). Updated both call sites and the `build_params`
  unit test (now asserts a request override is honoured and the default kept when absent).
  Verified: 27/27 server tests pass; a live `/v1/chat/completions` request with `"top_k":5` returns
  a valid completion, and the server log shows the per-turn prefill/decode speed lines.

### T-017 · Sampling penalties (repetition / frequency / presence)

- **Priority:** Medium
- **Phase:** P2 (API)
- **Added:** 2026-12-26
- **Summary:** Support the three standard sampling penalties end-to-end.
- **Description:** The sampler only did temperature/top-k/top-p. Add llama.cpp-style
  `repetition_penalty` (multiplicative, once per distinct context token), OpenAI
  `frequency_penalty` (additive, scaled by count in the completion) and OpenAI
  `presence_penalty` (additive, flat per distinct completion token) to `GenParams`, the
  engine decode loop, the CLI (`--repeat-penalty/--freq-penalty/--presence-penalty`) and the
  HTTP API (`repetition_penalty/frequency_penalty/presence_penalty` on both endpoints).
- **Completed:** 2026-12-26
- **Notes:** New `sampler::apply_penalties(logits, params, prompt, generated)` applied in
  `decode_until_stop` before sampling (works for greedy too; penalties may flip the argmax).
  **Semantic decisions:** repetition penalty covers the full context (prompt + conversation
  history for chat turns) and hits each distinct token once; frequency/presence follow OpenAI
  and count only *generated* tokens. Out-of-range token ids are ignored. `build_params` was
  refactored from 6 positional args to a `ParamOverrides` struct (8+ overrides would be
  error-prone). Verified: 5 new unit tests (noop default, multiplicative repetition, count-
  scaled frequency, flat presence, combination + range guard); 25 core + 27 server tests pass;
  CLI A/B at temp 1.0 seed 7 shows the penalty visibly changing sampling; a live API request
  with all three penalties returns a valid completion with per-turn speed logging.

### T-018 · min_p sampling

- **Priority:** Medium
- **Phase:** P2 (API)
- **Added:** 2026-12-26
- **Summary:** Add min-p (relative-probability) filtering to the sampler and API.
- **Description:** min-p is the modern relative-threshold alternative to top-k/top-p used by
  vLLM, llama.cpp and koboldcpp: drop tokens whose probability is below `min_p * p_max`
  (p_max = highest post-top-k probability), then renormalize. Add `min_p` to `GenParams`,
  the sampler, the CLI (`--min-p`) and both HTTP endpoints.
- **Completed:** 2026-12-26
- **Notes:** Applied after top-k softmax, before top-p (standard ordering); clamped to
  `[0, 1]` so an out-of-range request value can never filter the whole vocabulary. `0.0`
  (default) disables it — existing behaviour is bit-identical. Verified: 2 new unit tests
  (min_p=0 noop / min_p=1 argmax-only; tail tokens never sampled at min_p=0.5); 27 core +
  27 server tests; CLI `--min-p 0.1` and an API request with `"min_p":0.2` both generate
  correctly.

### T-019 · logprobs / top_logprobs in the API

- **Priority:** Medium
- **Phase:** P2 (API)
- **Added:** 2026-12-26
- **Summary:** OpenAI-compatible per-token log-probabilities on both completion endpoints.
- **Description:** Add `logprobs` (bool) and `top_logprobs` (0-20) request fields to
  `/v1/chat/completions` and `/v1/completions`; return the OpenAI-shaped
  `choices[].logprobs.content[]` with `token` (decoded text), `logprob`, and optional
  `top_logprobs` candidates.
- **Completed:** 2026-12-26
- **Notes:** Engine collects logprobs in `decode_until_stop` from the *exact* distribution
  it sampled from (penalties/temperature/filtering applied — self-consistent with what the
  client got), kept 1:1 with the output tokens (stop tokens break before recording). New
  pure helpers `sampler::log_softmax_at` (stable, overflow-safe) and
  `sampler::top_logprobs` (partial selection, clamped to OpenAI's max of 20) are
  unit-tested without a model; `GenOutput::token_logprobs` carries them out. Leniency:
  `top_logprobs > 0` implies `logprobs` even if the flag is absent. **Scope decision:**
  non-streaming only — streaming chunks don't carry logprob data yet (documented in the
  request-field docs); the CLI has no logprob output channel. Verified: 2 new helper tests
  + 2 new response-shape serialization tests (incl. key-absent when not requested); 29
  core + 28 server tests; live requests on both endpoints return correct shapes
  (greedy "Hello" at logprob -0.228 with top-3; completions " Paris" -0.409, no
  top_logprobs key when not requested).

### T-020 · n (multiple completions) on both endpoints

- **Priority:** Medium
- **Phase:** P2 (API)
- **Added:** 2026-12-26
- **Summary:** Honour OpenAI's `n` parameter: generate multiple completions per prompt.
- **Description:** `n` was parsed but rejected ("only n=1 is supported") on chat and ignored
  on completions. Implement it: `n` choices per input on `/v1/chat/completions` and
  `/v1/completions`, with OpenAI's choice-index ordering (`prompt_index * n + sample` for
  completions) and aggregated usage.
- **Completed:** 2026-12-26
- **Notes:** **Decisions:** `n` clamped to `[1, 16]` (single-engine server; unbounded n
  means unbounded latency); sample *i* uses `seed + i` so samples *differ* (the engine is
  deterministic per seed) while staying reproducible — n=1 keeps the exact requested seed,
  so single-completion behaviour is bit-identical to before; `stream: true` with `n > 1`
  returns 400 (streaming is single-choice); per-generation speed logs (`chat[0]`,
  `completion[2]`, ...). Removed the old "only n=1" guard. Verified: 28 server tests;
  live checks — chat n=2 gives two distinct completions with summed usage; completions
  2 prompts × n=2 gives indices 0-3 with Paris/Paris + Tokyo/Tokyo diverging per sample;
  stream+n=2 → 400; n=1 unchanged.

### T-021 · Streaming for /v1/completions

- **Priority:** Medium
- **Phase:** P2 (API)
- **Added:** 2026-12-26
- **Summary:** SSE streaming for the legacy completions endpoint (was 501).
- **Description:** `/v1/completions` with `stream: true` returned 501. Implement it with
  OpenAI-shaped `text_completion` chunks (per-token `text` deltas, terminal chunk with
  `finish_reason`, then `data: [DONE]`), reusing the chat stream's machinery
  (`StreamingDecoder` + `StopFilter` + bounded-channel backpressure).
- **Completed:** 2026-12-26
- **Notes:** New `CompletionChunk`/`CompletionChunkChoice` types + a
  `StreamEvent::CompletionChunk` variant; the SSE mapping was refactored into a shared
  `stream_event_to_sse` helper (chat stream now uses it too — regression-checked).
  **Decisions:** streaming requires exactly one prompt (400 otherwise; multi-prompt
  streaming would need interleaved choice indices — not worth the complexity for a legacy
  endpoint); `n > 1` + stream stays 400 (from T-020). Per-turn speed logging works
  (`completion(stream): prefill … | decode …`). Verified: 29 server tests (incl. new chunk
  shape test); live stream shows correct chunk sequence; multi-prompt stream → 400; chat
  stream regression intact.

### T-022 · logit_bias

- **Priority:** Medium
- **Phase:** P2 (API)
- **Added:** 2026-12-26
- **Summary:** OpenAI-compatible additive per-token logit biases.
- **Description:** Add `logit_bias` (map of token-id-string → bias) to both completion
  endpoints; the bias is added to the logits before sampling (so it affects greedy too)
  and is included in the recorded logprob distribution.
- **Completed:** 2026-12-26
- **Notes:** New pure helper `sampler::apply_logit_bias` (unit-tested: additive, range-
  guarded, empty no-op); applied in `decode_until_stop` *after* penalties — the bias lands
  on the final distribution the sampler (and logprob recording) sees. `GenParams.logit_bias:
  Vec<(i32, f32)>` (sorted by id for determinism). **Decisions:** unparseable id keys are
  dropped, out-of-range ids ignored at apply time (leniency, consistent with the rest of
  the API); no CLI flag (map syntax is low-value there). `ParamOverrides` lost its `Copy`
  derive (HashMap). Verified: 30 core + 29 server tests; live self-referential check —
  bias +1000 on token 1108 forces "reak" (logprob 0.0), bias -1000 restores the natural
  " Paris" (-0.409, identical to the unbiased baseline).

### T-023 · echo for /v1/completions

- **Priority:** Medium
- **Phase:** P2 (API)
- **Added:** 2026-12-26
- **Summary:** OpenAI-compatible `echo`: return the prompt as part of the completion.
- **Description:** Add `echo` to `/v1/completions`; when true, the prompt text leads the
  completion text (non-streaming: prepended per choice; streaming: sent as the first
  content chunk), and — as OpenAI does — the echoed prompt counts toward
  `usage.completion_tokens`.
- **Completed:** 2026-12-26
- **Notes:** **Decisions:** `logprobs` still cover only the *generated* tokens when echo
  is on (prompt-token logprobs would need the engine to keep every prefill position's
  logits — prompt_len × vocab memory; documented on the request field). Chat has no echo
  (OpenAI doesn't either). Verified: 29 server tests; live — echo=true gives
  "The capital of France is Paris. The" with completion_tokens 8 (= 5 prompt + 3
  generated), echo=false unchanged (3), echo+stream leads with the prompt chunk.

### T-024 · /v1/embeddings

- **Priority:** Medium
- **Phase:** P2 (API)
- **Added:** 2026-12-26
- **Summary:** OpenAI-compatible embeddings endpoint via last-token pooling.
- **Description:** Add `POST /v1/embeddings`: `Backend::embed` (new trait method — runs one
  forward step and returns the final hidden state, the residual stream after the output
  norm, before the lm_head), `Engine::embed` (last-token pooling over the prompt), and the
  handler + request/response types.
- **Completed:** 2026-12-26
- **Notes:** Refactor: each backend's `forward` body moved into an inherent `step` method;
  `forward`/`embed` are thin trait wrappers (GPU downloads `x` after sync; CPU returns the
  normed hidden state). **Decisions:** outputs L2-normalised (OpenAI returns unit vectors;
  cosine is the standard use); `dimensions` truncates then renormalises (Matryoshka-style,
  OpenAI behaviour); `encoding_format` must be "float" (base64 → 400); token-id inputs and
  empty inputs → 400; over-context inputs → 400 (not 500 — it's the client's input).
  **Honest caveat (documented in README):** the loaded model is a causal LM, not a
  bi-encoder trained for embeddings — last-token pooling gives anisotropic vectors (all
  pairwise cosines land ~0.85-0.95 on Qwen3-4B), so treat them as a rough signal, not a
  replacement for a trained embedding model. Verified: 30 core + 30 server tests; live —
  norm exactly 1.0, dim 2560, `dimensions:64` → 64 dims, base64/oversize-dims → 400,
  identical inputs → bit-identical vectors.

### T-025 · /health + /metrics (Prometheus)

- **Priority:** Medium
- **Phase:** P2 (API)
- **Added:** 2026-12-26
- **Summary:** Operational endpoints: liveness probe and Prometheus metrics.
- **Description:** Add `GET /health` (liveness: the server only binds once the model
  loaded, so "port answering" is the health signal; body reports status + model) and
  `GET /metrics` (Prometheus text exposition, `text/plain; version=0.0.4`): requests per
  traffic endpoint, errors by class (4xx/5xx), prompt/completion token counters, an
  in-flight gauge, and uptime.
- **Completed:** 2026-12-26
- **Notes:** New `metrics` module: `Metrics` (lock-free atomics; RAII `InFlight` gauge
  guard) + `Endpoint::from_path`; counting via an axum `from_fn_with_state` middleware
  (ops endpoints — /health, /metrics, /v1/models — are deliberately not traffic); token
  counters wired into all five generation paths (chat/completions × streaming/non-
  streaming, embeddings — the echo'd prompt is *not* counted as generated tokens).
  **Decisions:** mid-stream generation errors surface as SSE events, not status flips,
  so they're logged but not counted in errors_total (documented in the middleware);
  no histogram/latency buckets — single-flight engine, per-request logs already carry
  prefill/decode tps. Verified: 32 server tests (2 new); live — /health ok; after
  1 chat + 1 completions + 1 embeddings + one 400: requests 2/1/1, client errors 1,
  prompt tokens 16, completion tokens 6, in_flight back to 0; correct content-type.

### T-016 · HIP graphs for the decode step

- **Priority:** Medium
- **Phase:** P4 (tuning)
- **Added:** 2026-12-27
- **Summary:** Capture the decode step as one HIP graph replay instead of ~579 launches.
- **Description:** Per-launch host overhead (~15–20 µs) dominates Qwen4 decode and is visible in
  Qwen3 too; in-sequence GEMV runs at ~130 GB/s vs the 240–246 GB/s roofline. Capture one decode
  step with device-side token/position indirection (the graph is re-parameterized by writing
  the token/pos into device memory, not by re-capturing). Fall back to the launch-per-kernel
  path when capture fails.
- **Feature flag:** `TEZLLM_HIP_GRAPHS=1` env var; **default off**. Per-backend only — a capture
  failure must degrade to the plain launch path, never fail the run.
- **Completed:** 2026-12-27
- **Done note:** `step()` captures into a HIP graph on a dedicated stream; token/pos
  live in an 8-byte device scalar buffer (kernels take `pos_ptr`/`token_ptr`);
  split-K attention unified on a fixed 32-tile grid deriving `chunk` from `pos_ptr`;
  all 13 step launchers take a `hipStream_t`. Behind `TEZLLM_HIP_GRAPHS=1` /
  `--hip-graphs`, default off; capture failure falls back to plain launches.
  Honest measurement: **neutral** (96-token decode 51–53 tok/s with graphs vs
  52–54 without, `--gemv-mmvq` on) — the host enqueues ahead of the GPU, so
  per-launch host gaps were never the bottleneck; GEMV DRAM bandwidth is.
  Kept behind the flag as a verified no-op; the real lever is GEMV bandwidth
  (see T-019). Also landed: residual adds fused into RMSNorm (`rmsnorm_add`).

### T-032 · Qwen4 device-resident decode (kill per-layer D2H round trips)

- **Priority:** High
- **Phase:** P4 (tuning)
- **Added:** 2026-12-29
- **Summary:** Make Qwen4-35B-A3B decode fully device-resident — no per-layer
  host↔device round trips — raising decode from 29.8 best / 29.6 mean tok/s
  toward ≥45 tok/s best (stretch 55+), with byte-identical greedy output.
- **Description:** Profiling shows Qwen4 decode is serialization-bound: ~160
  host↔device syncs/token (MoE wall ~12 ms/token vs ~4.4 ms of kernel time),
  while the per-token GEMV traffic (~3.07 GB at the 240–247 GB/s roofline)
  implies a ~12.5–13 ms/token kernel floor. Scope: (1) device-resident
  `res_hc` — the hyper-connection residual never leaves the device (no
  per-layer D2H of res_hc/mixed/inject); (2) device-side `hc_combine` (new
  kernel if needed); (3) device-side MoE router — softmax/top-8 over 256
  experts, clamped-sum weights and the shared-expert sigmoid gate computed on
  device (a fused one-launch router+top-k+gate-scale kernel is allowed), the
  host never sees expert logits; (4) launch reduction only where cheap. Out of
  scope: HIP graph capture, screened head for Qwen4, Qwen3 kernel work, MTP
  revival. Acceptance: greedy output byte-identical before/after (`--temp 0`;
  FP re-association is NOT acceptable — if a kernel change alters rounding,
  stop and report); new kernels need `#[ignore]` GPU tests vs refcpu/CPU; the
  `TEZLLM_DEV_SSM=0` / `TEZLLM_DEV_HC=0` / `TEZLLM_DEV_MOE=0` kill switches
  keep working (device path default-on, fallback preserved); Qwen3-4B must not
  regress.
- **Completed:** 2026-12-29
- **Done note:** Device-resident decode orchestration (`forward_token_dev_res`,
  gated on dev_ssm+dev_hc+dev_moe and `TEZLLM_DEV_RES!=0`): `res_hc` stays on
  device between mixers; new bit-exact kernels `hc_combine_kernel` and a fused
  one-launch `moe_router_kernel` (softmax/top-8/clamped weights/shared gate +
  the gu/dn `gemv_multi` descriptors, host never sees expert logits), with
  `dev_expf_glibc` (glibc-expf-bit-exact device exp) behind both; attention
  keeps its host math via a shared `attn_core` (KV cache stays host). Per-token
  syncs ~160 → ~27. The router kernel's first cut was 8x too slow (179 us/launch:
  serial top-k + serial shared-gate dot); rewritten as a parallel
  lexicographic-max top-k reduction + product-parallel dot keeping the exact
  serial left folds → 21.8 us, still bit-exact. The hybrid-path keep-awake
  heartbeat (~1 launch/25 us queue-serializing against decode, ~2.7 ms/token)
  is now dropped whenever the device path is active. Result: Qwen4-35B decode
  **35.2 best / 34.9 mean tok/s** vs 29.8/29.6 baseline (+18%; short of the
  >=45 bar — the remainder is GPU-bandwidth-bound: ssm 6.9 + moe 10.4 + hc 4.8 +
  attn 2.6 + head 2.5 ms/token of a ~29.5 ms GPU-bound token, see BENCHMARKS.md).
  Greedy byte-identical on 3 prompts; all 4 kill switches
  (`TEZLLM_DEV_RES/MOE/HC/SSM=0`) fall back to the round-trip path with
  identical output; 38/38 hip `--ignored` GPU tests pass serially (two
  tolerance tests flake under parallel load, pass alone — pre-existing);
  Qwen3-4B unchanged (59.9 best, "Paris.").

### T-034 · Screened greedy head for Qwen4 (port T-029)

- **Priority:** High
- **Phase:** P4 (tuning)
- **Added:** 2026-12-29
- **Summary:** Port the T-029 screened greedy head to Qwen4-35B-A3B: bound every
  `output.weight` logit row (248320x2048 Q6_K, ~2.5 ms/token at the bandwidth roofline)
  from a 2-bit dithered sketch and compute exact logits only for rows that can still win
  greedy; target head ~0.6-0.9 ms/token, >= 40.5 best tok/s (stretch 42+).
- **Description:** Qwen4 decode's lm_head GEMV is the single biggest remaining GEMV
  (per-phase attribution: head ~2.4-2.5 ms/token, already AT the Q6_K cold ceiling per
  T-033), so the only lever is to stop computing all 248320 rows exactly. T-029's
  gufo-style sketch (per-32-block scale + 2-bit dithered codes, transposed bit-planes
  dotted with the quantized x via sudot4) ports directly: same Q6_K dtype/layout family
  as Qwen3's head. Reuse the committed `hs_*` kernels (range/encode/prep/scan/threshold/
  candidates/exact) unchanged; add Qwen4 plumbing: sketch build at load (flag-gated),
  a screened single-token greedy argmax on the T-032 device-resident path (quantize the
  device head-mixer output, run the pipeline, one small round trip), overflow -> full
  head, greedy-only gating (temp 0, no penalties/bias/logprobs; sampling + MTP/lookup
  keep the full head). Numerics: exact values must be bit-identical to the full-head
  GEMV the screened path stands in for, so greedy tokens are identical by construction;
  any token divergence on the captured reference prompts is a FAIL.
- **Completed:** 2026-12-29
- **Done note:** New `crates/core/src/qwen4/head_screen.rs` (`Q4HeadScreen`) duplicates
  T-029's `HeadScreen` for Qwen4 (zero Qwen3 risk); the committed `hs_*` kernels are reused
  unchanged. Design C: with the screen on, greedy runs the head in MMVQ end to end —
  device-side `quantize_x8` of the T-032 head-mixer output, then bound/threshold/exact all
  via `mmvq_q6k_row`, overflow fallback = explicit `gemv_mmvq_preq` into the existing
  device logits buffer — so the screened argmax is the full-MMVQ-head argmax *by
  construction*; screened-ON vs the default warp-kernel head is the empirical identity the
  reference gate checks. Sketch build at load: **63-65 ms, 143 MB** device-resident
  (248320x2048 Q6_K, 1680 B/row). Head phase (T-033 `S_HEAD`): **2.44 → 1.10 ms/tok**;
  token wall 29.14 → 27.19 ms/tok (the screened step also skips the ~1 MB logits
  download). Qwen4-35B decode: baseline **36.2-36.4 best → sustained 42.0-42.7 best /
  41-42 mean** (+16-18%, peak ~1520 GB/s); this machine runs ~6% below the mission's
  reference GPU state, so the relative win is the robust number (first post-idle run reads
  ~40.4 while clocks ramp). Real-prompt candidate counts 3-636 of 248320 (CAP 4096, **zero
  overflow**). References: 3x96 greedy tokens **byte-identical** with the screen live on
  the chat path (smoke "The capital of France is" 27-tok prefill; bat-and-ball CRT 63 tok;
  Diocletian/East-West Rome 142 tok) — `decode_until_stop` screens every forward and
  regenerates the turn's tail logits from the resident head-mixer output via the same warp
  GEMV the unscreened path uses (bit-identical), so the next-turn seed is exact. Qwen3
  untouched: "Paris." with `--gemv-mmvq --head-screen`, bench **59.4 best** (in 59.0-61.5).
  Tests: `cargo test --workspace` green; `tezllm-hip -- --ignored` **45/45** serial, incl.
  two new Qwen4-shape tests — cost (sketch build / full-head / MMVQ / screened-pipeline
  timings) and consistency (screened argmax == full-MMVQ argmax on 4 inputs at 248320x2048
  with the cap lifted to the row count, so no bound failure can hide). Default **ON** (every
  acceptance criterion passed cleanly); kill switch `TEZLLM_QWEN4_HEAD_SCREEN=0`, CLI
  `--qwen4-head-screen`; sampling / MTP / prompt-lookup bypass the screen via the
  `screen_ok` gate.

### T-037 · Qwen3 decode gap diagnosis + gufo Q4_K ISA tricks

- **Priority:** Medium
- **Phase:** P4 (tuning)
- **Added:** 2026-12-29
- **Summary:** Diagnose where Qwen3-4B's remaining ~12 tok/s decode gap vs the
  llama.cpp oracle (71.6) goes and apply gufo's Q4_K ISA tricks where the
  diagnosis points; target a reproducible ≥ +2% (stretch +4%, ~62-63 best).
- **Description:** Qwen3-4B sits at ~60 best tok/s (drifts 57.5-60.5; baseline
  config `--gemv-mmvq --fuse-qk --head-screen`) vs a 71.6 llama.cpp oracle on
  the same hardware. Mandatory order: (1) capture greedy references on the
  current binary BEFORE changes — "The capital of France is" (must stay
  `Paris.` with `--gemv-mmvq --head-screen`) + 3-4 diverse prompts under
  /tmp/opencode/t037_refs/ (--temp 0; CLI default is 0.6), and verify the
  Qwen4 refs in /tmp/opencode/t035_refs/ still reproduce (shared kernels);
  (2) diagnose the gap with fresh phase/profile attribution on the best
  config — where does the ~16.7 ms/token go (GEMV gate/up vs attention vs
  head vs sampling vs host), which kernels are below standalone async-cold
  bandwidth on the real shapes (36 layers, hidden 2560, intermediate 9728,
  GQA, vocab 151936), and is the gap kernel-side or launch/host/
  oracle-methodology-side; (3) apply tricks ONLY where the diagnosis points:
  DPP `row_xmask` + `v_permlanex16` replacing `__shfl_xor` in warp
  reductions, force-inline per-format dequant (avoid spills at the 96/120/
  144/192/240 VGPR cliffs), wave64 batched Q4 for narrow shapes. Q4_K GEMV
  machinery is shared with Qwen4 MoE gate/up — any kernel change ripples to
  BOTH models; verify and bench both (T-033 found Qwen4 MoE gu bandwidth-
  bound, so expect Qwen4-neutral, but measure). Do NOT retry known-neutral/
  negative Qwen3 experiments (T-030 read-ahead, T-026 descriptor MMVQ group,
  T-027 2-warp Q4_K, T-028 persistent GEMV, T-019 K-split MMVQ, T-016 HIP
  graphs) without genuinely new conditions. Numerics: reduction-order
  changes are ALLOWED (T-019/T-033 precedent) BUT greedy must be
  byte-identical on BOTH reference sets (Qwen3 t037_refs + Qwen4
  t035_refs) in all shipping modes; dequant stays exact vs `refcpu`; any
  divergence = flipped logit + margin, reported, not shipped silently.
- **Feature flags:** env flags per trick following the repo pattern
  (`TEZLLM_*`); default OFF initially, default ON only if every acceptance
  gate passes cleanly.
- **Acceptance:** (1) diagnosis written up (where Qwen3's time goes; which
  kernels are below standalone bandwidth on real shapes; what the gap is
  NOT); (2) greedy byte-identical on both reference sets, all shipping
  modes; (3) same-window alternating A/B (≥3 pairs) shows reproducible
  ≥ +2% Qwen3 gain (stretch +4% → ~62-63) and no Qwen4 regression; (4)
  `cargo test --workspace` + `tezllm-hip -- --ignored` green; changed
  kernels GPU-tested vs refcpu/CPU reference on real shapes; (5) if no trick
  yields a reproducible gain: ship nothing, document the diagnosis +
  negative results in BENCHMARKS.md, close T-037 as "diagnosed, at floor"
  (T-036 precedent — a valid outcome).
- **Completed:** 2026-12-30
- **How done:** DPP MMVQ reductions (`TEZLLM_T037_DPP`) shipped default-on
  (kill switch `=0`): alternating A/B 3/3 pairs positive, mean 59.0 vs
  57.3 tok/s (+2.9%, best +3.2%) on the best config; greedy byte-identical
  on both reference sets in all shipping modes; VGPR/LDS audit clean
  (all MMVQ kernels 22-78 VGPR, 0 scratch). `TEZLLM_T037_GROUP_SPEC`
  neutral (+0.5%) and kept default-off. Idea 2 (fuse `quantize_x8` into
  producer norm) was bit-exact but -1.1% mean in A/B and reverted;
  prefill chunk/WMMA skipped per ordering. Full numbers in
  `docs/PERF-RESULTS.md`.

### T-038 · Prefill chunk M=8 -> 16/32/64/128, shape-gated

- **Priority:** High
- **Phase:** P4 (tuning)
- **Added:** 2026-12-30
- **Summary:** Raise Qwen3 batched-prefill chunk from 8 to 16/32/64/128, gated per dtype/shape class.
- **Description:** PERF-RESEARCH §5 idea 4. `step_batch` pads to `MAX_BATCH=8` and `tezllm_gemm` only instantiates B=1/2/4/8 warp-per-row kernels. Sweep chunk 16/32/64/128 via `TEZLLM_PREFILL_CHUNK` (default 8 = current behaviour), using token-tiled GEMM kernels (bounded accumulators, e.g. BT=16 tiles) so large chunks do not spill VGPR. Gate per dtype/shape class, not globally: pick the best chunk per projection class from alternating A/B. Acceptance: prefill tok/s at 512 and 2048 prompts vs baseline 53.5-63.3 tok/s (PERF-BASELINE §4), decode byte-identical on the greedy refs and no decode regression in alternating A/B. Record every A/B with exact commands in `docs/PERF-RESULTS.md`.
- **Completed:** 2026-12-30
- **How done:** Token-tiled BT=16 GEMM kernels + `TEZLLM_PREFILL_CHUNK`
  (default 32). Chunk 32: +4.6% prefill at 2048 (3/3 A/B pairs),
  +4.1% at 512, decode unchanged, greedy byte-identical on all refs.
  Larger chunks (64/128) neutral — prefill is attention/launch bound.
  Full numbers in `docs/PERF-RESULTS.md` §4.

### T-039 · Native FP16 WMMA prefill GEMM (scale-folded, direct Q4_K/Q6_K/Q8_0)

- **Priority:** High
- **Phase:** P4 (tuning)
- **Added:** 2026-12-30
- **Summary:** FP16 WMMA prefill GEMM reading GGUF quants directly, scales folded into FP16 weights.
- **Description:** PERF-RESEARCH §5 idea 3. Only if T-038 raised the chunk above the WMMA crossover (M>=32). NOT hipBLASLt, no dequantised weight upload: read Q4_K/Q6_K/Q8_0 directly, fold block scales into FP16 B operands, accumulate into FP32. Flag-gated `TEZLLM_PREFILL_WMMA` (default off). Acceptance: reproducible prefill gain in alternating A/B at 512/2048 prompts, greedy byte-identical on both ref sets, >=64 MB pool bandwidth check before any GB/s claim. If T-038 did not raise the chunk, record the negative and skip.
- **Completed:** 2026-12-30
- **How done:** Native FP16 WMMA GEMM (`gemm_wmma_kernel`, scale-folded
  `wmma_b_frag` dequant), default-on with kill switch. +51.1% @512 /
  +41.1% @2048 in 3/3 alternating A/B pairs, decode unchanged, greedy
  byte-identical 5/5. Full numbers in `docs/PERF-RESULTS.md` §5.

### T-040 · WMMA + GQA-packed split-K decode attention

- **Priority:** Medium
- **Phase:** P4 (tuning)
- **Added:** 2026-12-30
- **Summary:** GQA-packed split-K decode attention with WMMA inner loops, preserving dynamic split-K (T-031).
- **Description:** PERF-RESEARCH §5 idea 5. Rewrite `attn_partial_kernel`/`attn_combine_kernel` to read KV once per query-head group with WMMA inner loops, preserving the T-031 dynamic split counts. Flag-gated `TEZLLM_ATTN_WMMA` (default off). Acceptance: long-context greedy refs at 4k/8k depth, split-count sweep recorded; expect ~0 at short depth and positive at >=4k; revert on under-occupancy regression.
- **Completed:** 2026-12-30
- **How done:** Implemented, measured, reverted. WMMA GQA-packed
  attention was correct but neutral in decode A/B at 3.5k context,
  never beat the scalar kernel in the split-count sweep, and FP16
  score rounding broke one short greedy ref. Full negative in
  `docs/PERF-RESULTS.md` §6.

### T-041 · Multi-row MTP verification M=2-8, genre-gated

- **Priority:** Medium
- **Phase:** P4 (tuning)
- **Added:** 2026-12-30
- **Summary:** Verify Qwen4 MTP draft tokens in one batched forward (M=2-8 rows), genre-gated code vs prose.
- **Description:** PERF-RESEARCH §5 idea 6. Use multi-row weight-sharing verification (`forward_batch`) for MTP drafts instead of serial forwards, genre-gated (code vs prose). Flag-gated, default off. Acceptance: token-parity vs plain decode on greedy refs, Qwen4 MTP at least not-slower than plain decode in alternating A/B, no parity breaks.
- **Completed:** 2026-12-30
- **How done:** Implemented genre-gated draft lengths, verified
  token parity (8/8 vs no-screen plain and t035 refs), measured
  in alternating A/B: genre-MTP still ~2x slower than plain on
  both genres (code 18.7 vs 35.2, prose 15.5 vs 35.5 tok/s).
  Reverted; negative recorded in `docs/PERF-RESULTS.md` §7.

### T-042 · Continuous batching + prefix-checkpoint cache

- **Priority:** Medium
- **Phase:** P4 (serving)
- **Added:** 2026-12-30
- **Summary:** Decode-prioritised continuous batching with chunked prefill, plus gufo-style prefix-checkpoint cache (RAM+disk).
- **Description:** PERF-RESEARCH §5 idea 7 / T-014. Replace `crates/server`'s serialised `Arc<Mutex<Engine>>` with a minimal correct scheduler: decode-prioritised, chunked prefill into a token budget. Add prefix-checkpoint cache (RAM+disk tiers, deepest exact prefix restore). Flag-gated `TEZLLM_BATCH` (default off). Acceptance: aggregate throughput on concurrent prompts vs serialised baseline, single-stream unchanged, tests green. Minimal scheduler, not a full rewrite.

- **Completed:** 2027-01-01
- **Done as:** decode-prioritised scheduler (`crates/core/src/batch.rs`) with per-sequence dense KV slots (`TEZLLM_BATCH`, `TEZLLM_BATCH_SLOTS`), multi-row `step_batch_multi`/`forward_multi`, `tezllm-cli batch`, and `tezllm-server --batch` worker (`BatchClient`) replacing serialisation for chat/completions (streaming included). Phase 2: single-snapshot prefix-KV restore (RAM + optional disk tier, common-prefix partial restore, `TEZLLM_PREFIX_CACHE`). Aggregate +43% server A/B, prefix hit 348 tokens, restore byte-identical vs no-cache batch; single-stream unchanged.

### T-043 · Cheap MMVQ A/Bs, quantize retry, kernel resource audit

- **Priority:** Low
- **Phase:** P4 (tuning)
- **Added:** 2026-12-30
- **Summary:** Row-pitch padding and dlc-only cache hints A/Bs; retry quantize fusion with ~80 warps; gufo-style VGPR/scratch resource audit.
- **Description:** PERF-RESEARCH §5 idea 8 plus follow-ups. (a) Row-pitch padding (+64/+128 B) and `dlc`-only (not `slc`) cache hints in existing MMVQ kernels, flag-gated, with >=64 MB pool check; gate reproducible >=+1% or revert. (b) Retry `quantize_x8` fusion into producer norm with ~80-warp parallelism (prior fused kernel used 8 warps vs standalone 80). (c) Kernel resource audit (VGPR cliffs 96/120/144/192/240, scratch) as a script/test guardrail. Acceptance per sub-idea recorded in `docs/PERF-RESULTS.md`.

- **Completed:** 2027-01-01
- **Done as:** all three performance sub-ideas A/B-tested and reverted (DLC __ldg −1.3%, 256-thread quantize −2.9%, row-pitch +64/128 −2 to −5% and incorrect via non-MMVQ paths); shipped only the kernel resource audit guardrail `scripts/audit_kernels.sh` (159 kernels, MMVQ 22–78 VGPR, 0 scratch, exit 0).

### T-044 · Suffix decoding, single-stream (repetition-gated)

- **Priority:** Medium
- **Phase:** P4 (decode)
- **Added:** 2027-01-01
- **Summary:** CPU suffix-automaton over generated history proposing drafts, dense verification batch; repetition-gated.
- **Description:** PERF-RESEARCH-2 §8 idea 2. Draft continuations from the generated history (not just the prompt), verify in one batched forward (Qwen3 dense, chunk 32 WMMA where applicable). Auto-on for code/agentic/repeated spans, off for one-shot prose. Flag-gated `TEZLLM_SUFFIX` (default off). Acceptance: token-parity vs plain decode on all greedy references; alternating A/B on a repetitive corpus (win required) and a prose corpus (no regression). NVIDIA-only evidence — experiment, not a promise.

- **Completed:** 2027-01-01
- **Done as:** suffix draft (longest repeated suffix, ≥2 occurrences) + verification via existing `spec_round_with`; token-parity held, but A/B showed no win (repetitive −2.3%, prose −0.5%, code +0.9%) — reverted.

### T-045 · Pinned staging + async small copies

- **Priority:** Low
- **Phase:** P4 (decode hygiene)
- **Added:** 2027-01-01
- **Summary:** Pin the [token, pos] scalar staging buffer, async H2D on the launch stream, remove the blocking hipMemcpy from the per-step path.
- **Description:** PERF-RESEARCH-2 §8 idea 3. Keep the one sync+D2H per token for sampling. Flag-gated `TEZLLM_PINNED` (default off). Acceptance: greedy byte-identical, decode A/B ≥+1% or revert (T-043 gate). Hygiene, not a lever.

- **Completed:** 2027-01-01
- **Done as:** pinned + async scalar upload tried; racy without double-buffering (greedy diverged, fixed only with `TEZLLM_SYNC=1`) and −1.0% mean in A/B — reverted.

### T-046 · Device top-k sampling (sampled decode)

- **Priority:** Medium
- **Phase:** P4 (sampling)
- **Added:** 2027-01-01
- **Summary:** Keep lm_head logits on device; HIP kernel computes top-k/top-p, D2H only the candidate set.
- **Description:** PERF-RESEARCH-2 §8 idea 4. Reuse the screened-head `hs_*` machinery where possible; removes the full-vocab D2H + host sort for sampled decoding. Sampled decode only; greedy baseline unchanged. Flag-gated `TEZLLM_DEVICE_TOPK` (default off). Acceptance: same-seed sampled streams statistically identical vs host sampling; sampled decode tok/s within 2% of greedy.

- **Completed:** 2027-01-01
- **Done as:** device top-k kernel (1024-thread, k<=64) + `forward_topk` + candidate sampler; same-seed text identical (correct) but sampled decode slower (−6.7% mean vs host top-k) — reverted.

### T-047 · WMMA prefill tile/chunk sweep

- **Priority:** Medium
- **Phase:** P4 (prefill)
- **Added:** 2027-01-01
- **Summary:** Sweep `gemm_wmma_kernel` tile sizes (16×16 → 32×16, 16×32, 32×32) and WMMA chunk 32→64/128.
- **Description:** PERF-RESEARCH-2 §8 idea 5. Measure VGPR/scratch per tile with `scripts/audit_kernels.sh` (T-043 guardrail). T-038's flat chunk sweep was for sudot4; WMMA's crossover may sit higher. Acceptance: prefill tok/s at 512/2048 vs T-039's 214/185 tok/s, decode unchanged, greedy byte-identical. Bounded: if no tile beats 16×16, keep it and close.

- **Completed:** 2027-01-01
- **Done as:** tiled WMMA kernel (TM/TN 1|2); 32x16 shipped as default via `TEZLLM_PREFILL_TILE` (kill switch `16`): +21.3% @512 / +17.9% @2048 alternating A/B, greedy identical on 5 prompts, chunk sweep flat (32 kept).

### T-048 · Tile-kernel Q8_0 KV (long-context decode)

- **Priority:** Low
- **Phase:** P4 (long context)
- **Added:** 2027-01-01
- **Summary:** Native tile-kernel attention reader dequantising Q8_0 KV in tiles, halving fp16 KV traffic.
- **Description:** PERF-RESEARCH-2 §8 idea 6. Do NOT flip cache-type flags first — on gfx1151 that is a regression via the VEC fallback. Flag-gated (default off). Acceptance: long-context greedy at 4k/8k byte-identical vs fp16 KV, decode A/B at depth ≥4k.

- **Completed:** 2027-01-01
- **Done as:** Q8_0 KV write + tile attention implemented and correct (GPU test max err 9e-5, long-context text identical vs fp16) but decode at ~4.2k context was −18% vs fp16 (dequant-on-read cost) — reverted.

### T-049 · Published-drafter speculative (existence check first)

- **Priority:** Low
- **Phase:** P4 (decode, conditional)
- **Added:** 2027-01-01
- **Summary:** Check whether a published Qwen3-4B DSpark/DFlash2/EAGLE-3 drafter in GGUF exists; if none, stop and document.
- **Description:** PERF-RESEARCH-2 §8 idea 7. Search Hugging Face / llama.cpp first. Do not train a drafter. If one exists: load flag-gated, genre-gate (code on, prose off), require token-parity + alternating A/B vs plain decode, draft-count stats to rule out the zero-draft failure. Acceptance: ≥+15% on code, no regression on prose.

- **Completed:** 2027-01-01
- **Done as:** existence check only. Published Qwen3-4B EAGLE-3 drafters exist (safetensors), but no ready GGUF drafter was found (HF API: 0 GGUF files in top 20 repos); converting + EAGLE-3 support in tezllm is a new subsystem, out of scope. Documented, not implemented.

### T-050 · Qwen4 grouped MoE expert fusion

- **Priority:** Medium
- **Phase:** P4 (Qwen4 decode)
- **Added:** 2027-01-01
- **Summary:** Fuse gate+up+down for the top-8 experts into one grouped kernel reading each expert weight once for all rows.
- **Description:** PERF-RESEARCH-2 §8 idea 8. Sort rows by expert first (T-041 showed per-row routing breaks naive batching). Qwen4-only; do not block Qwen3 work. Flag-gated (default off). Acceptance: Qwen4 greedy byte-identical vs T-035 refs, decode A/B vs plain Qwen4.

- **Completed:** 2027-01-01
- **Done as:** analyzed, not implemented. `moe_batch` already issues one `gemv_batch` launch for all positions' gate/up; grouped-by-expert fusion only shares weight reads when many rows select the same expert (~8 rows x 8 experts -> ~0.25 rows/expert), and T-041 measured no weight-sharing gain from multi-row forwards. No live Qwen4 caller has batch >= 32. Documented, not shipped.
