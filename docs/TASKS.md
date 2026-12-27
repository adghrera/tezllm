# tezllm — Task Tracker

Pending tasks and future work for **tezllm**.

**How this file works.** Each task is a block with a stable ID (`T-nnn`, never reused), a
**priority** (High / Medium / Low), the date it was **added**, a one-line **summary**, and a
detailed **description**. Tasks are grouped by priority, highest first. When a task is finished,
**move its block out of this file** into the active `docs/COMPLETED-nnnnn.md` archive (adding a
`Completed:` date). The first archive is `COMPLETED-00000.md`; each holds up to ~30 tasks, then you
roll to the next number. The full rules and the agent workflow live in
[`AGENTS.md`](../AGENTS.md).

Unless told otherwise, work the highest-priority incomplete task first.

---

## High priority

### T-001 · OpenAI-compatible HTTP serving API

- **Priority:** High
- **Phase:** P1 (serving)
- **Added:** 2026-12-26
- **Summary:** Expose the engine over an OpenAI-compatible REST API.
- **Description:** Implement an HTTP server (e.g. `axum`) that maps OpenAI-style requests onto
  `Engine` / `ChatSession`. Required endpoints: `/v1/chat/completions` (streaming and
  non-streaming), `/v1/completions`, and `/v1/models`. This is the P1 milestone and the primary
  user-facing surface; existing OpenAI SDKs and tooling should work against tezllm unchanged.

### T-002 · Jinja chat-template support

- **Priority:** High
- **Phase:** P1 (serving)
- **Added:** 2026-12-26
- **Summary:** Replace the hardcoded Qwen3 template with model-supplied Jinja templates.
- **Description:** Load each model's `chat_template` from the GGUF tokenizer metadata and render it
  with a Jinja2 engine, the way llama.cpp does. Needed for the serving API to work with arbitrary
  chat models and for correct multi-turn behavior across models. Tool/function-call template
  variants are a follow-on.

### T-003 · Add the MIT LICENSE file

- **Priority:** High
- **Added:** 2026-12-26
- **Summary:** Ship the LICENSE file that Cargo.toml and the README already declare.
- **Description:** `Cargo.toml` and `README.md` declare the MIT license, but there is no `LICENSE`
  file. Add the standard MIT text so the public repository is unambiguous. Low effort; do it soon.

---

## Medium priority

### T-004 · Streaming (SSE) responses for the serving API

- **Priority:** Medium
- **Phase:** P1 (serving)
- **Added:** 2026-12-26
- **Summary:** Return tokens incrementally via server-sent events.
- **Description:** Add SSE streaming to the serving API so `/v1/chat/completions` supports
  `stream: true`, matching the OpenAI streaming protocol (chunked `data:` frames ending in
  `data: [DONE]`). Important for perceived latency in chat. Depends on T-001.

### T-005 · Cargo.toml workspace metadata

- **Priority:** Medium
- **Added:** 2026-12-26
- **Summary:** Fill in description/repository/keywords so crate metadata is complete.
- **Description:** The workspace and crate manifests set only `version`, `edition`, and `license`.
  Add `description`, `repository`, `homepage`, `readme`, `keywords`, and `categories`, and point
  `license-file` at the new LICENSE. Improves `cargo metadata` output and crates.io readiness.

### T-006 · CI pipeline (build + test)

- **Priority:** Medium
- **Added:** 2026-12-26
- **Summary:** Add GitHub Actions to build and test on push/PR.
- **Description:** Add a workflow that runs `cargo build` and `cargo test --workspace` on push and
  pull requests. GPU kernel tests need ROCm (unavailable on hosted runners), so CI should run the
  CPU-side tests (tokenizer, gguf, core unit tests) and optionally a `TEZLLM_KERNELS=0` doc build;
  a GPU-equipped self-hosted runner can be added later for the `--ignored` kernel tests.

### T-007 · CPU inference fallback

- **Priority:** Medium
- **Added:** 2026-12-26
- **Summary:** Promote the refcpu reference into a real CPU backend.
- **Description:** The `refcpu` module in `tezllm-hip` reimplements every quant layout on the CPU
  as the golden reference for kernel unit tests. Wire it into the engine as an actual fallback
  backend so tezllm can run without a supported AMD GPU (useful for development, CI, and users
  without ROCm). Needs a backend-selection layer in `Engine`.

### T-008 · Glimmer 1.5 vision support

- **Priority:** Medium
- **Phase:** P2 (vision)
- **Added:** 2026-12-26
- **Summary:** Add image+text (multimodal) input for Glimmer 1.5.
- **Description:** Implement the P2 vision milestone: a vision encoder, image preprocessing, and
  multimodal prompt handling through the forward pass and chat template. Requires extending the
  config/weights layers for the vision tower and the chat renderer for image tokens.

### T-009 · Qwen4-35B support + multi-part validation

- **Priority:** Medium
- **Phase:** P3 (Qwen4)
- **Added:** 2026-12-26
- **Summary:** Support Qwen4-35B and validate the split-model loading path end to end.
- **Description:** Implement the P3 milestone: load and run Qwen4-35B (split across two GGUF parts)
  and validate tensor offset resolution, memory layout, and generation at scale. Check the model
  against a reference at the gates. The 24.7 GB + 11.5 GB parts are already downloaded under
  `models/`.

### T-010 · End-to-end integration tests

- **Priority:** Medium
- **Added:** 2026-12-26
- **Summary:** Add generation-level tests that assert coherent output.
- **Description:** Complement the existing unit and kernel tests with end-to-end tests that run
  real prompts through the engine and assert expected completions (e.g. the capital-of-France
  smoke test). Decide whether to gate on a small fixture model or the dev Qwen3-4B model, and keep
  runtime reasonable.

---

## Low priority

### T-011 · Kernel performance tuning + baseline benchmark

- **Priority:** Low
- **Phase:** P4 (tuning)
- **Added:** 2026-12-26
- **Summary:** Profile and optimize the HIP kernels and forward pass.
- **Description:** The P0 build is correctness-first (~6.8 tok/s decode on Qwen3-4B Q4_K_M). First
  establish a baseline benchmark (tokens/sec, prefill time, memory traffic), then attack the
  bottlenecks: GEMV occupancy, attention, and memory movement. This is the P4 milestone.

### T-012 · Radeon AI PRO R9700 (gfx1201) support

- **Priority:** Low
- **Phase:** P4 (R9700)
- **Added:** 2026-12-26
- **Summary:** Build and validate on the R9700 (gfx1201).
- **Description:** Add and validate support for the Radeon AI PRO R9700. Build for `gfx1201`, run
  the kernel test suite and end-to-end generation on that hardware, and fix any arch-specific
  issues. The build already targets `gfx1151,gfx1201` by default.

### T-013 · Speculative decoding

- **Priority:** Low
- **Added:** 2026-12-26
- **Summary:** Increase throughput without changing output quality.
- **Description:** Implement speculative decoding (draft model, or n-gram/lookahead decoding) to
  speed up generation. A future optimization; requires a draft source and verification logic in
  the decode loop.

### T-014 · Continuous batching for serving throughput

- **Priority:** Low
- **Added:** 2026-12-26
- **Summary:** Serve many concurrent requests efficiently.
- **Description:** Implement continuous/dynamic batching in the serving layer (T-001/T-004) so many
  concurrent requests share batches, improving throughput under load. A future serving
  optimization.