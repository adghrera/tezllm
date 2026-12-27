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
