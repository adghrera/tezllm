//! HTTP handlers and shared state for the OpenAI-compatible API.
//!
//! The [`Engine`] is GPU state and not concurrently usable, so it lives behind
//! a [`Mutex`] and every request serialises on it. Generation is blocking
//! (GPU launches + a synchronising readback), so it runs in
//! [`tokio::task::spawn_blocking`] to keep the async runtime free.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use tokio::sync::mpsc;
use tokio_stream::{StreamExt as _, wrappers::ReceiverStream};

use tezllm_core::chat::{self, Message};
use tezllm_core::batch::{BatchOutcome, BatchRequest, BatchScheduler};
use tezllm_core::{Engine, GenParams, GenStats, TokenLogprob, Tokenizer};

use crate::metrics::{Endpoint, Metrics};
use crate::openai::*;
use crate::stream::{StreamingDecoder, StopFilter};

/// Shared server state (cheap to clone: the engine is behind an `Arc`).
#[derive(Clone)]
pub struct AppState {
    pub engine: Arc<Mutex<Engine>>,
    /// Decode-prioritised batch scheduler worker (`--batch`); `None`
    /// in single-flight mode. When present, chat/completions use it
    /// (concurrent HTTP requests batch together); embeddings keep
    /// using `engine`.
    pub batch: Option<Arc<BatchClient>>,
    /// Shared tokenizer handle (same one the engine holds), so requests can
    /// tokenize/detokenize without contending with the engine lock.
    pub tokenizer: Arc<Tokenizer>,
    pub model_alias: String,
    /// The model's Jinja chat template (GGUF `tokenizer.chat_template`), if it
    /// supplied one; `None` falls back to the hardcoded Qwen3 template.
    pub chat_template: Option<String>,
    /// Defaults used when a request omits a sampling field.
    pub defaults: GenParams,
    pub created: i64,
    /// Prometheus-style counters/gauges (see [`crate::metrics`]).
    pub metrics: Arc<Metrics>,
}


/// One queued batch request. `token_tx` (streaming) receives each
/// generated token as it is produced; `result_tx` gets the final
/// outcome once the request finishes.
pub struct BatchJob {
    pub request: BatchRequest,
    pub token_tx: Option<std::sync::mpsc::Sender<i32>>,
    pub result_tx: std::sync::mpsc::Sender<Result<BatchOutcome, String>>,
}

/// Handle to the batch-scheduler worker thread. The worker owns a
/// [`BatchScheduler`] and, per batch, waits a short window to
/// collect up to `n_slots` queued jobs before running them together
/// — this is what makes concurrent HTTP requests decode in one
/// batched forward instead of serialising on the engine lock.
pub struct BatchClient {
    tx: std::sync::mpsc::Sender<BatchJob>,
}

impl BatchClient {
    pub fn spawn(scheduler: BatchScheduler) -> Arc<Self> {
        let (tx, rx) = std::sync::mpsc::channel::<BatchJob>();
        std::thread::Builder::new()
            .name("tezllm-batch".into())
            .spawn(move || {
                let mut scheduler = scheduler;
                let n_slots = scheduler.n_slots().max(1);
                loop {
                    let first = match rx.recv() {
                        Ok(j) => j,
                        Err(_) => break, // all clients dropped
                    };
                    let mut jobs = vec![first];
                    let deadline = Instant::now() + Duration::from_millis(20);
                    while jobs.len() < n_slots {
                        match rx.recv_timeout(deadline.saturating_duration_since(Instant::now())) {
                            Ok(j) => jobs.push(j),
                            Err(_) => break,
                        }
                    }
                    let mut token_txs: Vec<Option<std::sync::mpsc::Sender<i32>>> =
                        jobs.iter_mut().map(|j| j.token_tx.take()).collect();
                    let requests: Vec<BatchRequest> = jobs
                        .iter_mut()
                        .map(|j| {
                            std::mem::replace(
                                &mut j.request,
                                BatchRequest { prompt: Vec::new(), params: GenParams::default(), stop: Vec::new() },
                            )
                        })
                        .collect();
                    let _ = &mut token_txs;
                    let result = scheduler.run(requests, &mut |idx, tok| match token_txs.get(idx).and_then(|t| t.as_ref()) {
                        Some(tx) => tx.send(tok).is_ok(),
                        None => true,
                    });
                    match result {
                        Ok(outcomes) => {
                            for (job, outcome) in jobs.into_iter().zip(outcomes) {
                                let _ = job.result_tx.send(Ok(outcome));
                            }
                        }
                        Err(e) => {
                            for job in jobs {
                                let _ = job.result_tx.send(Err(e.to_string()));
                            }
                        }
                    }
                }
            })
            .expect("spawn batch worker");
        Arc::new(Self { tx })
    }

    /// Queue one request; the returned receiver yields its outcome.
    pub fn submit(&self, request: BatchRequest) -> std::sync::mpsc::Receiver<Result<BatchOutcome, String>> {
        let (result_tx, result_rx) = std::sync::mpsc::channel();
        self.tx.send(BatchJob { request, token_tx: None, result_tx }).expect("batch worker alive");
        result_rx
    }

    /// Queue one streaming request: tokens arrive on the first
    /// receiver, the final outcome on the second.
    pub fn submit_streaming(
        &self,
        request: BatchRequest,
    ) -> (
        std::sync::mpsc::Receiver<i32>,
        std::sync::mpsc::Receiver<Result<BatchOutcome, String>>,
    ) {
        let (token_tx, token_rx) = std::sync::mpsc::channel();
        let (result_tx, result_rx) = std::sync::mpsc::channel();
        self.tx.send(BatchJob { request, token_tx: Some(token_tx), result_tx }).expect("batch worker alive");
        (token_rx, result_rx)
    }
}

/// Unix seconds.
pub fn now() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

static ID_SEQ: AtomicU64 = AtomicU64::new(0);

/// A unique-ish completion id, OpenAI-style (`chatcmpl-…` / `cmpl-…`).
fn gen_id(prefix: &str) -> String {
    let n = ID_SEQ.fetch_add(1, Ordering::Relaxed);
    format!("{prefix}-{:x}-{n:x}", now())
}

/// One generation result, ready to be turned into a response.
struct GenResult {
    /// Choice index in the response (`prompt_index * n + sample` for
    /// completions; the sample index for chat).
    index: usize,
    stats: GenStats,
    text: String,
    finish_reason: &'static str,
    /// Per-token log-probabilities (1:1 with the generated tokens), when the
    /// request asked for them.
    token_logprobs: Option<Vec<TokenLogprob>>,
}

/// Map engine logprobs to the OpenAI response shape, decoding token ids to
/// their text with the model's tokenizer. `None` when not requested.
fn build_logprobs(tokenizer: &Tokenizer, tlp: &Option<Vec<TokenLogprob>>) -> Option<Logprobs> {
    let entries: Vec<LogprobEntry> = tlp.as_ref()?.iter().map(|e| build_logprob_entry(tokenizer, e)).collect();
    Some(Logprobs { content: Some(entries) })
}

fn build_logprob_entry(tokenizer: &Tokenizer, e: &TokenLogprob) -> LogprobEntry {
    LogprobEntry {
        token: tokenizer.decode(&[e.token]),
        logprob: e.logprob,
        top_logprobs: if e.top.is_empty() {
            None
        } else {
            Some(
                e.top
                    .iter()
                    .map(|&(id, l)| LogprobEntry {
                        token: tokenizer.decode(&[id]),
                        logprob: l,
                        top_logprobs: None,
                    })
                    .collect(),
            )
        },
    }
}

/// An item pushed from the blocking generation task into the SSE stream.
enum StreamEvent {
    /// A `chat.completion.chunk` to send.
    Chunk(ChatCompletionChunk),
    /// A `text_completion` chunk to send.
    CompletionChunk(CompletionChunk),
    /// The terminal `data: [DONE]` marker.
    Done,
    /// A mid-stream error, surfaced as an OpenAI error envelope.
    Err(String),
}

// ---------------------------------------------------------------------------
// Pure helpers (unit-tested without a GPU)
// ---------------------------------------------------------------------------

/// Map OpenAI chat messages onto engine `Message`s, splitting out `system`.
pub fn map_messages(msgs: &[ChatMessage]) -> Result<(Option<String>, Vec<Message>), String> {
    let mut system = None;
    let mut out = Vec::with_capacity(msgs.len());
    for m in msgs {
        let text = m.content.as_text()?;
        match m.role.as_str() {
            "system" => {
                // Last system message wins (matches common template behaviour).
                system = Some(text);
            }
            "user" => out.push(Message::user(text)),
            "assistant" => out.push(Message::assistant(text)),
            other => return Err(format!("unsupported message role '{other}'")),
        }
    }
    Ok((system, out))
}

/// Sampling-parameter overrides carried by an API request (all optional;
/// absent fields fall back to the server defaults).
#[derive(Debug, Default, Clone)]
pub struct ParamOverrides {
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub repetition_penalty: Option<f32>,
    pub frequency_penalty: Option<f32>,
    pub presence_penalty: Option<f32>,
    pub max_tokens: Option<usize>,
    pub seed: Option<u64>,
    pub logprobs: Option<bool>,
    pub top_logprobs: Option<usize>,
    pub logit_bias: Option<HashMap<String, f32>>,
}

/// Build `GenParams` from request overrides + server defaults. `top_k`, `min_p`
/// and the penalty knobs are non-OpenAI extensions (honoured by most clients,
/// e.g. llama.cpp / vLLM).
pub fn build_params(defaults: &GenParams, o: &ParamOverrides) -> GenParams {
    GenParams {
        temperature: o.temperature.unwrap_or(defaults.temperature),
        top_k: o.top_k.unwrap_or(defaults.top_k),
        top_p: o.top_p.unwrap_or(defaults.top_p),
        min_p: o.min_p.unwrap_or(defaults.min_p),
        repetition_penalty: o.repetition_penalty.unwrap_or(defaults.repetition_penalty),
        frequency_penalty: o.frequency_penalty.unwrap_or(defaults.frequency_penalty),
        presence_penalty: o.presence_penalty.unwrap_or(defaults.presence_penalty),
        seed: o.seed.unwrap_or(defaults.seed),
        max_tokens: o.max_tokens.unwrap_or(defaults.max_tokens),
        // OpenAI requires `logprobs: true` for `top_logprobs`; be lenient and
        // honour either (top_logprobs > 0 implies logprobs).
        logprobs: o.logprobs.unwrap_or(defaults.logprobs)
            || o.top_logprobs.unwrap_or(defaults.top_logprobs) > 0,
        top_logprobs: o.top_logprobs.unwrap_or(defaults.top_logprobs),
        // Leniency: unparseable token-id keys are dropped; out-of-range ids
        // are ignored at apply time (the engine guards them).
        logit_bias: match &o.logit_bias {
            Some(m) => {
                let mut v: Vec<(i32, f32)> = m
                    .iter()
                    .filter_map(|(k, &b)| k.trim().parse::<i32>().ok().map(|id| (id, b)))
                    .collect();
                v.sort_by_key(|&(id, _)| id);
                v
            }
            None => defaults.logit_bias.clone(),
        },
    }
}

/// Truncate `text` at the earliest occurrence of any stop string.
pub fn apply_stops(text: &str, stops: &[String]) -> String {
    let mut cut = text.len();
    for s in stops {
        if s.is_empty() {
            continue;
        }
        if let Some(p) = text.find(s.as_str()) {
            if p < cut {
                cut = p;
            }
        }
    }
    text[..cut].to_string()
}

/// `finish_reason`: "length" if we generated up to `max_tokens`, else "stop".
fn finish_reason(completion_tokens: usize, max_tokens: usize) -> &'static str {
    if max_tokens > 0 && completion_tokens >= max_tokens {
        "length"
    } else {
        "stop"
    }
}

/// Log prefill/decode throughput for one completed request (stderr).
fn log_stats(label: &str, stats: &GenStats) {
    eprintln!(
        "{label}: prefill {:.1} tok/s ({} tok, {:.2}s) | decode {:.1} tok/s ({} tok, {:.2}s)",
        stats.prefill_tps(),
        stats.prompt_tokens,
        stats.prefill_secs,
        stats.decode_tps(),
        stats.completion_tokens,
        stats.decode_secs
    );
}

/// Error response in the OpenAI envelope.
fn error(status: StatusCode, message: impl Into<String>, kind: impl Into<String>) -> Response {
    (status, Json(ErrorResponse::new(message, kind))).into_response()
}

const INVALID: &str = "invalid_request_error";
const SERVER: &str = "server_error";

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

/// `GET /v1/models` — list the loaded model.
pub async fn models(State(state): State<AppState>) -> Json<ModelList> {
    Json(ModelList {
        object: "list",
        data: vec![Model {
            id: state.model_alias.clone(),
            object: "model",
            created: state.created,
            owned_by: "tezllm",
        }],
    })
}

/// `GET /health` — liveness probe. The server only binds once the model has
/// loaded, so "port answering" *is* the health signal; the body reports the
/// loaded model for convenience.
pub async fn health(State(state): State<AppState>) -> Response {
    Json(serde_json::json!({
        "status": "ok",
        "model": state.model_alias,
    }))
    .into_response()
}

/// `GET /metrics` — Prometheus text exposition of [`Metrics`].
pub async fn metrics_page(State(state): State<AppState>) -> Response {
    (
        [(axum::http::header::CONTENT_TYPE, "text/plain; version=0.0.4; charset=utf-8")],
        state.metrics.render(),
    )
        .into_response()
}

/// Count traffic-endpoint requests and error classes; raise/lower the
/// in-flight gauge for the duration of the request. Ops endpoints
/// (`/health`, `/metrics`, `/v1/models`) are not counted.
///
/// Note: for streaming responses the status is 200 when the SSE stream
/// *starts*; a generation error mid-stream surfaces as an SSE error event
/// (and is logged) rather than flipping the HTTP status, so it is not
/// counted here.
pub async fn metrics_middleware(
    State(state): State<AppState>,
    req: axum::extract::Request,
    next: axum::middleware::Next,
) -> Response {
    let Some(ep) = Endpoint::from_path(req.uri().path()) else {
        return next.run(req).await;
    };
    state.metrics.request(ep);
    let _guard = state.metrics.enter();
    let resp = next.run(req).await;
    let status = resp.status();
    if status.is_client_error() {
        state.metrics.client_error();
    } else if status.is_server_error() {
        state.metrics.server_error();
    }
    resp
}

/// `POST /v1/chat/completions` — stateless chat (full history each request).
pub async fn chat_completions(
    State(state): State<AppState>,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let (system, messages) = match map_messages(&req.messages) {
        Ok(v) => v,
        Err(e) => return error(StatusCode::BAD_REQUEST, e, INVALID),
    };
    if messages.is_empty() {
        return error(StatusCode::BAD_REQUEST, "messages must not be empty", INVALID);
    }

    let prompt =
        match chat::render_auto(state.chat_template.as_deref(), system.as_deref(), &messages) {
            Ok(p) => p,
            Err(e) => {
                return error(StatusCode::INTERNAL_SERVER_ERROR, e.to_string(), SERVER)
            }
        };
    let params = build_params(
        &state.defaults,
        &ParamOverrides {
            temperature: req.temperature,
            top_k: req.top_k,
            top_p: req.top_p,
            min_p: req.min_p,
            repetition_penalty: req.repetition_penalty,
            frequency_penalty: req.frequency_penalty,
            presence_penalty: req.presence_penalty,
            max_tokens: req.max_tokens,
            seed: req.seed,
            logprobs: req.logprobs,
            top_logprobs: req.top_logprobs,
            logit_bias: req.logit_bias,
        },
    );
    let stops: Vec<String> = req.stop.map(|s| s.as_vec()).unwrap_or_default();
    let max_tokens = params.max_tokens;

    // Completions per input; capped to keep single-engine latency sane.
    // Sample i uses seed+i, so samples differ but stay reproducible.
    let n = req.n.unwrap_or(1).clamp(1, 16);

    if req.stream.unwrap_or(false) {
        if n > 1 {
            return error(
                StatusCode::BAD_REQUEST,
                "n > 1 is not supported with streaming",
                INVALID,
            );
        }
        return chat_completions_stream(state, prompt, params, stops, max_tokens);
    }

    if let Some(batch) = state.batch.clone() {
        let st = state.clone();
        let handle = tokio::task::spawn_blocking(move || -> Result<Vec<GenResult>, String> {
            let toks = st.tokenizer.encode(&prompt).map_err(|e| e.to_string())?;
            if toks.is_empty() {
                return Err("empty prompt after tokenization".to_string());
            }
            let stop_ids = chat::stop_token_ids(st.tokenizer.eos());
            let mut receivers = Vec::with_capacity(n);
            for s in 0..n {
                let mut p = params.clone();
                p.seed = params.seed.wrapping_add(s as u64);
                receivers.push(batch.submit(BatchRequest { prompt: toks.clone(), params: p, stop: stop_ids.clone() }));
            }
            let mut results = Vec::with_capacity(n);
            for (s, rx) in receivers.into_iter().enumerate() {
                let out = rx.recv().map_err(|_| "batch worker closed".to_string())??;
                let text = apply_stops(&st.tokenizer.decode(&out.tokens), &stops);
                results.push(GenResult {
                    index: s,
                    stats: out.stats,
                    text,
                    finish_reason: finish_reason(out.tokens.len(), max_tokens),
                    token_logprobs: None,
                });
            }
            Ok(results)
        });
        return match handle.await {
            Ok(Ok(results)) => {
                let mut total_p = 0; let mut total_c = 0; let single = results.len() == 1;
                let choices: Vec<ChatChoice> = results.into_iter().map(|r| {
                    total_p += r.stats.prompt_tokens; total_c += r.stats.completion_tokens;
                    if single { log_stats("chat", &r.stats); } else { log_stats(&format!("chat[{}]", r.index), &r.stats); }
                    ChatChoice { index: r.index, message: AssistantMessage { role: "assistant", content: r.text }, finish_reason: r.finish_reason, logprobs: build_logprobs(&state.tokenizer, &r.token_logprobs) }
                }).collect();
                state.metrics.tokens(total_p, total_c);
                Json(ChatCompletionResponse { id: gen_id("chatcmpl"), object: "chat.completion", created: now(), model: state.model_alias.clone(), choices, usage: Usage { prompt_tokens: total_p, completion_tokens: total_c, total_tokens: total_p + total_c } }).into_response()
            }
            Ok(Err(e)) => error(StatusCode::INTERNAL_SERVER_ERROR, e, SERVER),
            Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, format!("task join: {e}"), SERVER),
        };
    }
    let st = state.clone();
    let handle = tokio::task::spawn_blocking(move || -> Result<Vec<GenResult>, String> {
        let mut guard = st.engine.lock().map_err(|_| "engine lock poisoned".to_string())?;
        let toks = guard.tokenizer.encode(&prompt).map_err(|e| e.to_string())?;
        if toks.is_empty() {
            return Err("empty prompt after tokenization".to_string());
        }
        let stop_ids = chat::stop_token_ids(guard.tokenizer.eos());
        let mut results = Vec::with_capacity(n);
        for s in 0..n {
            let mut p = params.clone();
            p.seed = params.seed.wrapping_add(s as u64);
            let gen = guard.generate(&toks, &p, &stop_ids).map_err(|e| e.to_string())?;
            let text = apply_stops(&guard.tokenizer.decode(&gen.tokens), &stops);
            results.push(GenResult {
                index: s,
                stats: gen.stats,
                text,
                finish_reason: finish_reason(gen.tokens.len(), max_tokens),
                token_logprobs: gen.token_logprobs,
            });
        }
        Ok(results)
    });

    match handle.await {
        Ok(Ok(results)) => {
            let mut total_p = 0;
            let mut total_c = 0;
            let single = results.len() == 1;
            let choices: Vec<ChatChoice> = results
                .into_iter()
                .map(|r| {
                    total_p += r.stats.prompt_tokens;
                    total_c += r.stats.completion_tokens;
                    if single {
                        log_stats("chat", &r.stats);
                    } else {
                        log_stats(&format!("chat[{}]", r.index), &r.stats);
                    }
                    ChatChoice {
                        index: r.index,
                        message: AssistantMessage { role: "assistant", content: r.text },
                        finish_reason: r.finish_reason,
                        logprobs: build_logprobs(&state.tokenizer, &r.token_logprobs),
                    }
                })
                .collect();
            state.metrics.tokens(total_p, total_c);
            Json(ChatCompletionResponse {
                id: gen_id("chatcmpl"),
                object: "chat.completion",
                created: now(),
                model: state.model_alias.clone(),
                choices,
                usage: Usage {
                    prompt_tokens: total_p,
                    completion_tokens: total_c,
                    total_tokens: total_p + total_c,
                },
            })
            .into_response()
        }
        Ok(Err(e)) => error(StatusCode::INTERNAL_SERVER_ERROR, e, SERVER),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, format!("task join: {e}"), SERVER),
    }
}

/// Best-effort: push an error event followed by `[DONE]` (client may already
/// be gone) and end the stream. Used when generation fails after the SSE
/// response headers have been sent.
fn stream_fail(tx: &mpsc::Sender<StreamEvent>, msg: impl Into<String>) {
    let _ = tx.blocking_send(StreamEvent::Err(msg.into()));
    let _ = tx.blocking_send(StreamEvent::Done);
}

/// Streaming branch of [`chat_completions`]: generation runs in the same
/// blocking task as the non-streaming path, but every decoded token is pushed
/// through an mpsc channel into an SSE response (`chat.completion.chunk`
/// frames ending in `data: [DONE]`) as soon as it is complete.
///
/// Per token the bytes go through a [`StreamingDecoder`] (holds back partial
/// multi-byte UTF-8) and a [`StopFilter`] (holds back tails that could still
/// complete a request-level stop sequence, and stops generation once one is
/// seen). The channel is bounded, so a slow client applies backpressure to
/// generation; a dropped receiver (client disconnect) ends generation early.
fn chat_completions_stream(
    state: AppState,
    prompt: String,
    params: GenParams,
    stops: Vec<String>,
    max_tokens: usize,
) -> Response {
    let id = gen_id("chatcmpl");
    let model = state.model_alias.clone();
    let created = now();


    if let Some(batch) = state.batch.clone() {
        let (tx, rx) = mpsc::channel::<StreamEvent>(64);
        let _ = tx.try_send(StreamEvent::Chunk(ChatCompletionChunk::role_chunk(&id, &model, created)));
        let st = state.clone();
        let handle = tokio::task::spawn_blocking(move || {
            let toks = match st.tokenizer.encode(&prompt) {
                Ok(t) => t, Err(e) => { stream_fail(&tx, format!("tokenize: {e}")); return; }
            };
            if toks.is_empty() { stream_fail(&tx, "empty prompt after tokenization"); return; }
            let stop_ids = chat::stop_token_ids(st.tokenizer.eos());
            let (token_rx, result_rx) = batch.submit_streaming(BatchRequest { prompt: toks, params, stop: stop_ids });
            let tok = st.tokenizer.clone();
            let mut decoder = StreamingDecoder::new();
            let mut filter = StopFilter::new(stops);
            let mut done = false;
            while !done {
                if let Ok(res) = result_rx.try_recv() {
                    match res {
                        Ok(out) => {
                            let tail = decoder.finish();
                            if !tail.is_empty() { let safe = filter.push(&tail); if !safe.is_empty() { let _ = tx.blocking_send(StreamEvent::Chunk(ChatCompletionChunk::content_chunk(&id, &model, created, &safe))); } }
                            let rest = filter.finish();
                            if !rest.is_empty() { let _ = tx.blocking_send(StreamEvent::Chunk(ChatCompletionChunk::content_chunk(&id, &model, created, &rest))); }
                            let finish = if out.tokens.len() >= max_tokens && !filter.stopped() { "length" } else { "stop" };
                            let _ = tx.blocking_send(StreamEvent::Chunk(ChatCompletionChunk::finish_chunk(&id, &model, created, finish)));
                            let _ = tx.blocking_send(StreamEvent::Done);
                            log_stats("chat(stream)", &out.stats);
                            st.metrics.tokens(out.stats.prompt_tokens, out.stats.completion_tokens);
                        }
                        Err(e) => stream_fail(&tx, format!("generate: {e}")),
                    }
                    return;
                }
                match token_rx.recv_timeout(Duration::from_millis(20)) {
                    Ok(t) => {
                        let text = decoder.push(&tok.decode_bytes(&[t]));
                        let safe = filter.push(&text);
                        if !safe.is_empty() && tx.blocking_send(StreamEvent::Chunk(ChatCompletionChunk::content_chunk(&id, &model, created, &safe))).is_err() { return; }
                        if filter.stopped() { done = true; }
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => { /* worker finished; result next loop */ }
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                }
            }
        });
        tokio::spawn(async move { if let Err(e) = handle.await { eprintln!("chat(stream): generation task failed: {e}"); } });
        return Sse::new(ReceiverStream::new(rx).map(stream_event_to_sse)).into_response();
    }
    let (tx, rx) = mpsc::channel::<StreamEvent>(64);
    // Announce the assistant role up front (OpenAI's first chunk carries the
    // role delta). The channel is empty, so this cannot fail.
    let _ = tx.try_send(StreamEvent::Chunk(ChatCompletionChunk::role_chunk(
        &id, &model, created,
    )));
    let st = state.clone();
    let handle = tokio::task::spawn_blocking(move || {
        let mut guard = match st.engine.lock() {
            Ok(g) => g,
            Err(_) => {
                stream_fail(&tx, "engine lock poisoned");
                return;
            }
        };
        let toks = match st.tokenizer.encode(&prompt) {
            Ok(t) => t,
            Err(e) => {
                stream_fail(&tx, format!("tokenize: {e}"));
                return;
            }
        };
        if toks.is_empty() {
            stream_fail(&tx, "empty prompt after tokenization");
            return;
        }
        let stop_ids = chat::stop_token_ids(st.tokenizer.eos());

        // Tokenizer + streaming decoders, independent of the engine borrow.
        let tok = st.tokenizer.clone();
        let mut decoder = StreamingDecoder::new();
        let mut filter = StopFilter::new(stops);

        let gen = match guard.generate_streamed(&toks, &params, &stop_ids, &mut |t| {
            let text = decoder.push(&tok.decode_bytes(&[t]));
            let safe = filter.push(&text);
            if !safe.is_empty()
                && tx
                    .blocking_send(StreamEvent::Chunk(ChatCompletionChunk::content_chunk(
                        &id, &model, created, &safe,
                    )))
                    .is_err()
            {
                return false; // client disconnected: stop generating
            }
            !filter.stopped()
        }) {
            Ok(g) => g,
            Err(e) => {
                stream_fail(&tx, format!("generate: {e}"));
                return;
            }
        };

        // Flush: incomplete UTF-8 (lossy), then any held-back stop tail.
        let tail = decoder.finish();
        if !tail.is_empty() {
            let safe = filter.push(&tail);
            if !safe.is_empty() {
                let _ = tx.blocking_send(StreamEvent::Chunk(ChatCompletionChunk::content_chunk(
                    &id, &model, created, &safe,
                )));
            }
        }
        let rest = filter.finish();
        if !rest.is_empty() {
            let _ = tx.blocking_send(StreamEvent::Chunk(ChatCompletionChunk::content_chunk(
                &id, &model, created, &rest,
            )));
        }

        let finish =
            if gen.tokens.len() >= max_tokens && !filter.stopped() { "length" } else { "stop" };
        let stats = gen.stats;
        let _ = tx.blocking_send(StreamEvent::Chunk(ChatCompletionChunk::finish_chunk(
            &id, &model, created, finish,
        )));
        let _ = tx.blocking_send(StreamEvent::Done);
        log_stats("chat(stream)", &stats);
        st.metrics.tokens(stats.prompt_tokens, stats.completion_tokens);
    });

    // Keep the generation task observable (log panics / join failures) without
    // blocking the response.
    tokio::spawn(async move {
        if let Err(e) = handle.await {
            eprintln!("chat(stream): generation task failed: {e}");
        }
    });

    let stream = ReceiverStream::new(rx).map(stream_event_to_sse);
    Sse::new(stream).into_response()
}

/// Map one [`StreamEvent`] to an SSE [`Event`]. Infallible: serialization
/// failures become inline error payloads rather than dropping the stream.
fn stream_event_to_sse(ev: StreamEvent) -> Result<Event, Infallible> {
    let data = match ev {
        StreamEvent::Chunk(c) => serde_json::to_string(&c),
        StreamEvent::CompletionChunk(c) => serde_json::to_string(&c),
        StreamEvent::Err(msg) => serde_json::to_string(&ErrorResponse::new(msg, SERVER)),
        StreamEvent::Done => return Ok(Event::default().data("[DONE]")),
    };
    match data {
        Ok(s) => Ok(Event::default().data(s)),
        Err(e) => Ok(Event::default().data(format!(r#"{{"error":"serialization: {e}"}}"#))),
    }
}

/// Streaming branch of [`completions`]: the completion analogue of
/// [`chat_completions_stream`] — `text_completion` chunks instead of
/// `chat.completion.chunk`, and no leading role delta. Single prompt only
/// (the handler rejects `n > 1` and multi-prompt streams).
fn completions_stream(
    state: AppState,
    prompt: String,
    params: GenParams,
    stops: Vec<String>,
    max_tokens: usize,
    echo: bool,
) -> Response {
    let id = gen_id("cmpl");
    let model = state.model_alias.clone();
    let created = now();


    if let Some(batch) = state.batch.clone() {
        let (tx, rx) = mpsc::channel::<StreamEvent>(64);
        if echo { let _ = tx.try_send(StreamEvent::CompletionChunk(CompletionChunk::text_chunk(&id, &model, created, &prompt))); }
        let st = state.clone();
        let handle = tokio::task::spawn_blocking(move || {
            let toks = match st.tokenizer.encode(&prompt) {
                Ok(t) => t, Err(e) => { stream_fail(&tx, format!("tokenize: {e}")); return; }
            };
            if toks.is_empty() { stream_fail(&tx, "empty prompt after tokenization"); return; }
            let stop_ids = chat::stop_token_ids(st.tokenizer.eos());
            let (token_rx, result_rx) = batch.submit_streaming(BatchRequest { prompt: toks, params, stop: stop_ids });
            let tok = st.tokenizer.clone();
            let mut decoder = StreamingDecoder::new();
            let mut filter = StopFilter::new(stops);
            let mut done = false;
            while !done {
                if let Ok(res) = result_rx.try_recv() {
                    match res {
                        Ok(out) => {
                            let tail = decoder.finish();
                            if !tail.is_empty() { let safe = filter.push(&tail); if !safe.is_empty() { let _ = tx.blocking_send(StreamEvent::CompletionChunk(CompletionChunk::text_chunk(&id, &model, created, &safe))); } }
                            let rest = filter.finish();
                            if !rest.is_empty() { let _ = tx.blocking_send(StreamEvent::CompletionChunk(CompletionChunk::text_chunk(&id, &model, created, &rest))); }
                            let finish = if out.tokens.len() >= max_tokens && !filter.stopped() { "length" } else { "stop" };
                            let _ = tx.blocking_send(StreamEvent::CompletionChunk(CompletionChunk::finish_chunk(&id, &model, created, finish)));
                            let _ = tx.blocking_send(StreamEvent::Done);
                            log_stats("completion(stream)", &out.stats);
                            st.metrics.tokens(out.stats.prompt_tokens, out.stats.completion_tokens);
                        }
                        Err(e) => stream_fail(&tx, format!("generate: {e}")),
                    }
                    return;
                }
                match token_rx.recv_timeout(Duration::from_millis(20)) {
                    Ok(t) => {
                        let text = decoder.push(&tok.decode_bytes(&[t]));
                        let safe = filter.push(&text);
                        if !safe.is_empty() && tx.blocking_send(StreamEvent::CompletionChunk(CompletionChunk::text_chunk(&id, &model, created, &safe))).is_err() { return; }
                        if filter.stopped() { done = true; }
                    }
                    Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {}
                    Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
                }
            }
        });
        tokio::spawn(async move { if let Err(e) = handle.await { eprintln!("completion(stream): generation task failed: {e}"); } });
        return Sse::new(ReceiverStream::new(rx).map(stream_event_to_sse)).into_response();
    }
    let (tx, rx) = mpsc::channel::<StreamEvent>(64);
    if echo {
        // OpenAI sends the echoed prompt as the first content chunk. The
        // channel is empty, so this cannot fail.
        let _ = tx.try_send(StreamEvent::CompletionChunk(CompletionChunk::text_chunk(
            &id, &model, created, &prompt,
        )));
    }
    let st = state.clone();
    let handle = tokio::task::spawn_blocking(move || {
        let mut guard = match st.engine.lock() {
            Ok(g) => g,
            Err(_) => {
                stream_fail(&tx, "engine lock poisoned");
                return;
            }
        };
        let toks = match st.tokenizer.encode(&prompt) {
            Ok(t) => t,
            Err(e) => {
                stream_fail(&tx, format!("tokenize: {e}"));
                return;
            }
        };
        if toks.is_empty() {
            stream_fail(&tx, "empty prompt after tokenization");
            return;
        }
        let stop_ids = chat::stop_token_ids(st.tokenizer.eos());

        // Tokenizer + streaming decoders, independent of the engine borrow.
        let tok = st.tokenizer.clone();
        let mut decoder = StreamingDecoder::new();
        let mut filter = StopFilter::new(stops);

        let gen = match guard.generate_streamed(&toks, &params, &stop_ids, &mut |t| {
            let text = decoder.push(&tok.decode_bytes(&[t]));
            let safe = filter.push(&text);
            if !safe.is_empty()
                && tx
                    .blocking_send(StreamEvent::CompletionChunk(CompletionChunk::text_chunk(
                        &id, &model, created, &safe,
                    )))
                    .is_err()
            {
                return false; // client disconnected: stop generating
            }
            !filter.stopped()
        }) {
            Ok(g) => g,
            Err(e) => {
                stream_fail(&tx, format!("generate: {e}"));
                return;
            }
        };

        // Flush: incomplete UTF-8 (lossy), then any held-back stop tail.
        let tail = decoder.finish();
        if !tail.is_empty() {
            let safe = filter.push(&tail);
            if !safe.is_empty() {
                let _ = tx.blocking_send(StreamEvent::CompletionChunk(CompletionChunk::text_chunk(
                    &id, &model, created, &safe,
                )));
            }
        }
        let rest = filter.finish();
        if !rest.is_empty() {
            let _ = tx.blocking_send(StreamEvent::CompletionChunk(CompletionChunk::text_chunk(
                &id, &model, created, &rest,
            )));
        }

        let finish =
            if gen.tokens.len() >= max_tokens && !filter.stopped() { "length" } else { "stop" };
        let stats = gen.stats;
        let _ = tx.blocking_send(StreamEvent::CompletionChunk(CompletionChunk::finish_chunk(
            &id, &model, created, finish,
        )));
        let _ = tx.blocking_send(StreamEvent::Done);
        log_stats("completion(stream)", &stats);
        st.metrics.tokens(stats.prompt_tokens, stats.completion_tokens);
    });

    // Keep the generation task observable (log panics / join failures) without
    // blocking the response.
    tokio::spawn(async move {
        if let Err(e) = handle.await {
            eprintln!("completion(stream): generation task failed: {e}");
        }
    });

    let stream = ReceiverStream::new(rx).map(stream_event_to_sse);
    Sse::new(stream).into_response()
}

/// `POST /v1/completions` — legacy raw-text completions (no chat template).
pub async fn completions(
    State(state): State<AppState>,
    Json(req): Json<CompletionRequest>,
) -> Response {
    // Completions per prompt; capped to keep single-engine latency sane.
    // Sample i uses seed+i, so samples differ but stay reproducible.
    let n = req.n.unwrap_or(1).clamp(1, 16);
    let prompts = req.prompt.as_vec();
    if prompts.is_empty() {
        return error(StatusCode::BAD_REQUEST, "prompt must not be empty", INVALID);
    }
    let params = build_params(
        &state.defaults,
        &ParamOverrides {
            temperature: req.temperature,
            top_k: req.top_k,
            top_p: req.top_p,
            min_p: req.min_p,
            repetition_penalty: req.repetition_penalty,
            frequency_penalty: req.frequency_penalty,
            presence_penalty: req.presence_penalty,
            max_tokens: req.max_tokens,
            seed: req.seed,
            logprobs: req.logprobs,
            top_logprobs: req.top_logprobs,
            logit_bias: req.logit_bias,
        },
    );
    let stops: Vec<String> = req.stop.map(|s| s.as_vec()).unwrap_or_default();
    let max_tokens = params.max_tokens;
    let echo = req.echo.unwrap_or(false);

    if req.stream.unwrap_or(false) {
        if n > 1 {
            return error(
                StatusCode::BAD_REQUEST,
                "n > 1 is not supported with streaming",
                INVALID,
            );
        }
        if prompts.len() != 1 {
            return error(
                StatusCode::BAD_REQUEST,
                "streaming requires exactly one prompt",
                INVALID,
            );
        }
        let prompt = prompts.into_iter().next().expect("length checked above");
        return completions_stream(state, prompt, params, stops, max_tokens, echo);
    }

    if let Some(batch) = state.batch.clone() {
        let st = state.clone();
        let handle = tokio::task::spawn_blocking(move || -> Result<Vec<GenResult>, String> {
            let mut receivers: Vec<(usize, std::sync::mpsc::Receiver<Result<BatchOutcome, String>>)> = Vec::new();
            for (pi, prompt) in prompts.iter().enumerate() {
                let toks = st.tokenizer.encode(prompt).map_err(|e| e.to_string())?;
                if toks.is_empty() { return Err("empty prompt after tokenization".to_string()); }
                let stop_ids = chat::stop_token_ids(st.tokenizer.eos());
                for s in 0..n {
                    let mut p = params.clone();
                    p.seed = params.seed.wrapping_add(s as u64);
                    receivers.push((pi * n + s, batch.submit(BatchRequest { prompt: toks.clone(), params: p, stop: stop_ids.clone() })));
                }
            }
            let mut results = Vec::with_capacity(receivers.len());
            for (index, rx) in receivers {
                let out = rx.recv().map_err(|_| "batch worker closed".to_string())??;
                let mut text = apply_stops(&st.tokenizer.decode(&out.tokens), &stops);
                if echo { text = format!("{}{text}", prompts[index / n.max(1)]); }
                results.push(GenResult { index, stats: out.stats, text, finish_reason: finish_reason(out.tokens.len(), max_tokens), token_logprobs: None });
            }
            Ok(results)
        });
        return match handle.await {
            Ok(Ok(results)) => {
                let mut total_p = 0; let mut raw_c = 0; let mut total_c = 0;
                let choices: Vec<CompletionChoice> = results.into_iter().map(|r| {
                    log_stats(&format!("completion[{}]", r.index), &r.stats);
                    total_p += r.stats.prompt_tokens; raw_c += r.stats.completion_tokens;
                    total_c += r.stats.completion_tokens + if echo { r.stats.prompt_tokens } else { 0 };
                    CompletionChoice { index: r.index, text: r.text, finish_reason: r.finish_reason, logprobs: build_logprobs(&state.tokenizer, &r.token_logprobs) }
                }).collect();
                state.metrics.tokens(total_p, raw_c);
                Json(CompletionResponse { id: gen_id("cmpl"), object: "text_completion", created: now(), model: state.model_alias.clone(), choices, usage: Usage { prompt_tokens: total_p, completion_tokens: total_c, total_tokens: total_p + total_c } }).into_response()
            }
            Ok(Err(e)) => error(StatusCode::INTERNAL_SERVER_ERROR, e, SERVER),
            Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, format!("task join: {e}"), SERVER),
        };
    }
    let st = state.clone();
    let handle = tokio::task::spawn_blocking(move || -> Result<Vec<GenResult>, String> {
        let mut guard = st.engine.lock().map_err(|_| "engine lock poisoned".to_string())?;
        let mut results = Vec::with_capacity(prompts.len() * n);
        for (pi, prompt) in prompts.iter().enumerate() {
            let toks = guard.tokenizer.encode(prompt).map_err(|e| e.to_string())?;
            if toks.is_empty() {
                return Err("empty prompt after tokenization".to_string());
            }
            let stop_ids = chat::stop_token_ids(guard.tokenizer.eos());
            for s in 0..n {
                let mut p = params.clone();
                p.seed = params.seed.wrapping_add(s as u64);
                let gen = guard.generate(&toks, &p, &stop_ids).map_err(|e| e.to_string())?;
                let mut text = apply_stops(&guard.tokenizer.decode(&gen.tokens), &stops);
                if echo {
                    // OpenAI `echo`: the prompt leads the completion text.
                    text = format!("{prompt}{text}");
                }
                results.push(GenResult {
                    index: pi * n + s,
                    stats: gen.stats,
                    text,
                    finish_reason: finish_reason(gen.tokens.len(), max_tokens),
                    token_logprobs: gen.token_logprobs,
                });
            }
        }
        Ok(results)
    });

    match handle.await {
        Ok(Ok(results)) => {
            let mut total_p = 0;
            let mut total_c = 0;
            // Raw generated tokens (excl. echoed prompt) for metrics.
            let mut raw_c = 0;
            let choices: Vec<CompletionChoice> = results
                .into_iter()
                .map(|r| {
                    log_stats(&format!("completion[{}]", r.index), &r.stats);
                    total_p += r.stats.prompt_tokens;
                    raw_c += r.stats.completion_tokens;
                    // With `echo`, the echoed prompt counts toward
                    // completion_tokens (OpenAI semantics).
                    total_c += r.stats.completion_tokens + if echo { r.stats.prompt_tokens } else { 0 };
                    CompletionChoice {
                        index: r.index,
                        text: r.text,
                        finish_reason: r.finish_reason,
                        logprobs: build_logprobs(&state.tokenizer, &r.token_logprobs),
                    }
                })
                .collect();
            state.metrics.tokens(total_p, raw_c);
            Json(CompletionResponse {
                id: gen_id("cmpl"),
                object: "text_completion",
                created: now(),
                model: state.model_alias.clone(),
                choices,
                usage: Usage {
                    prompt_tokens: total_p,
                    completion_tokens: total_c,
                    total_tokens: total_p + total_c,
                },
            })
            .into_response()
        }
        Ok(Err(e)) => error(StatusCode::INTERNAL_SERVER_ERROR, e, SERVER),
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, format!("task join: {e}"), SERVER),
    }
}

/// `POST /v1/embeddings` — single-vector embeddings via **last-token pooling**
/// of the final hidden state (the standard decoder-only recipe; the loaded
/// model is a causal LM, not a bi-encoder trained for embeddings).
///
/// **Decisions:** outputs are L2-normalised (OpenAI returns unit vectors, and
/// cosine similarity is the standard use); `dimensions` truncates then
/// re-normalises (Matryoshka-style); `encoding_format` must be `"float"`
/// (base64 is rejected); token-id inputs are not supported; inputs longer
/// than the KV context are a 400.
pub async fn embeddings(
    State(state): State<AppState>,
    Json(req): Json<EmbeddingRequest>,
) -> Response {
    match req.encoding_format.as_deref() {
        None | Some("float") => {}
        Some(other) => {
            return error(
                StatusCode::BAD_REQUEST,
                format!("only encoding_format \"float\" is supported (got \"{other}\")"),
                INVALID,
            );
        }
    }
    let inputs = req.input.as_vec();
    if inputs.is_empty() {
        return error(StatusCode::BAD_REQUEST, "input must not be empty", INVALID);
    }
    if req.dimensions == Some(0) {
        return error(StatusCode::BAD_REQUEST, "dimensions must be >= 1", INVALID);
    }
    let dims = req.dimensions;
    let model = req.model.clone().unwrap_or_else(|| state.model_alias.clone());

    let st = state.clone();
    let handle = tokio::task::spawn_blocking(move || {
        let mut guard =
            st.engine.lock().map_err(|_| (StatusCode::INTERNAL_SERVER_ERROR, "engine lock poisoned".to_string()))?;
        let mut data = Vec::with_capacity(inputs.len());
        let mut total_tokens = 0usize;
        for (i, input) in inputs.iter().enumerate() {
            let toks = st
                .tokenizer
                .encode(input)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("tokenize: {e}")))?;
            if toks.is_empty() {
                return Err((StatusCode::BAD_REQUEST, format!("input[{i}] is empty after tokenization")));
            }
            if toks.len() > guard.ctx_len() {
                return Err((
                    StatusCode::BAD_REQUEST,
                    format!("input[{i}] exceeds context length ({} > {} tokens)", toks.len(), guard.ctx_len()),
                ));
            }
            let mut emb = guard
                .embed(&toks)
                .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;
            total_tokens += toks.len();
            if let Some(d) = dims {
                if d > emb.len() {
                    return Err((
                        StatusCode::BAD_REQUEST,
                        format!("dimensions {d} exceeds hidden size {}", emb.len()),
                    ));
                }
                emb.truncate(d);
            }
            // L2-normalise: OpenAI returns unit vectors.
            let norm: f32 = emb.iter().map(|x| x * x).sum::<f32>().sqrt();
            if norm > 0.0 {
                for x in &mut emb {
                    *x /= norm;
                }
            }
            data.push(EmbeddingData { object: "embedding", index: i, embedding: emb });
        }
        Ok::<_, (StatusCode, String)>((data, total_tokens))
    });

    match handle.await {
        Ok(Ok((data, total_tokens))) => {
            eprintln!("embeddings: {} input(s), {} tokens", data.len(), total_tokens);
            state.metrics.tokens(total_tokens, 0);
            Json(EmbeddingResponse {
                object: "list",
                data,
                model,
                usage: EmbeddingUsage { prompt_tokens: total_tokens, total_tokens },
            })
            .into_response()
        }
        Ok(Err((status, msg))) => {
            let kind = if status.is_client_error() { INVALID } else { SERVER };
            error(status, msg, kind)
        }
        Err(e) => error(StatusCode::INTERNAL_SERVER_ERROR, format!("task join: {e}"), SERVER),
    }
}

// ---------------------------------------------------------------------------
// Tests (pure, no GPU)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use tezllm_core::chat::Role;

    fn msg(role: &str, content: &str) -> ChatMessage {
        serde_json::from_str(&format!(r#"{{"role":"{role}","content":"{content}"}}"#)).unwrap()
    }

    #[test]
    fn map_messages_splits_system() {
        let msgs = vec![msg("system", "be nice"), msg("user", "hi"), msg("assistant", "hello")];
        let (system, out) = map_messages(&msgs).unwrap();
        assert_eq!(system.as_deref(), Some("be nice"));
        assert_eq!(out.len(), 2);
        assert!(matches!(out[0].role, Role::User));
        assert!(matches!(out[1].role, Role::Assistant));
    }

    #[test]
    fn map_messages_last_system_wins() {
        let msgs = vec![msg("system", "a"), msg("system", "b"), msg("user", "hi")];
        let (system, out) = map_messages(&msgs).unwrap();
        assert_eq!(system.as_deref(), Some("b"));
        assert_eq!(out.len(), 1);
    }

    #[test]
    fn map_messages_rejects_unknown_role() {
        let msgs = vec![msg("tool", "x")];
        assert!(map_messages(&msgs).is_err());
    }

    #[test]
    fn build_params_overrides_and_defaults() {
        let d = GenParams {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            logprobs: false,
            top_logprobs: 0,
            logit_bias: Vec::new(),
            seed: 7,
            max_tokens: 256,
        };
        let o = ParamOverrides {
            temperature: Some(0.0),
            top_k: Some(50),
            min_p: Some(0.05),
            repetition_penalty: Some(1.2),
            frequency_penalty: Some(0.3),
            max_tokens: Some(64),
            seed: Some(99),
            top_logprobs: Some(5),
            logit_bias: Some(HashMap::from([("10".to_string(), 0.5), ("bad".to_string(), 1.0)])),
            ..Default::default()
        };
        let p = build_params(&d, &o);
        assert_eq!(p.temperature, 0.0);
        assert_eq!(p.top_k, 50); // request override honoured
        assert_eq!(p.top_p, 0.95); // default kept
        assert_eq!(p.min_p, 0.05);
        assert_eq!(p.repetition_penalty, 1.2);
        assert_eq!(p.frequency_penalty, 0.3);
        assert_eq!(p.presence_penalty, 0.0); // default kept
        assert_eq!(p.max_tokens, 64);
        assert_eq!(p.seed, 99);
        // top_logprobs > 0 implies logprobs (OpenAI leniency).
        assert!(p.logprobs);
        assert_eq!(p.top_logprobs, 5);
        // logit_bias: parseable keys kept, unparseable dropped.
        assert_eq!(p.logit_bias, vec![(10, 0.5)]);

        let p2 = build_params(&d, &ParamOverrides::default());
        assert_eq!(p2.temperature, 0.6);
        assert_eq!(p2.top_k, 20); // default kept when absent
        assert_eq!(p2.max_tokens, 256);
        assert!(p2.logit_bias.is_empty());
    }

    #[test]
    fn apply_stops_truncates_at_earliest() {
        let stops = vec!["END".to_string(), "STOP".to_string()];
        assert_eq!(apply_stops("hello END world", &stops), "hello ");
        assert_eq!(apply_stops("a STOP b END", &stops), "a ");
        assert_eq!(apply_stops("no stops here", &stops), "no stops here");
        assert_eq!(apply_stops("x", &[]), "x");
        assert_eq!(apply_stops("x", &["".to_string()]), "x"); // empty stop ignored
    }

    #[test]
    fn finish_reason_logic() {
        assert_eq!(finish_reason(256, 256), "length");
        assert_eq!(finish_reason(10, 256), "stop");
        assert_eq!(finish_reason(0, 0), "stop");
    }
}