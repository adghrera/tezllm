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