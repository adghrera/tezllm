//! `tezllm-server` — an OpenAI-compatible HTTP serving API for tezllm.
//!
//! ```text
//! tezllm-server [OPTIONS] <MODEL>...
//! ```
//!
//! Loads a Qwen3 GGUF (one or more parts) onto the GPU, then serves:
//!
//! - `GET  /v1/models`
//! - `POST /v1/chat/completions`
//! - `POST /v1/completions`
//! - `POST /v1/embeddings`
//! - `GET  /health` — liveness probe
//! - `GET  /metrics` — Prometheus text exposition
//!
//! The engine is single-flight (one generation at a time); requests serialise
//! on a mutex and run on a blocking thread so the async runtime stays free.

mod metrics;
mod openai;
mod server;
mod stream;

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use clap::Parser;
use tezllm_core::{BackendKind, Engine, GenParams};

#[derive(Parser)]
#[command(name = "tezllm-server", version, about = "OpenAI-compatible serving API for tezllm")]
struct Args {
    /// GGUF file(s); pass every part of a split model in order.
    #[arg(required = true)]
    model: Vec<PathBuf>,

    /// Address to bind.
    #[arg(long, default_value = "127.0.0.1")]
    host: String,

    /// Port to bind.
    #[arg(long, default_value_t = 8080)]
    port: u16,

    /// KV cache context length (sequence positions).
    #[arg(long, default_value_t = 8192)]
    ctx: usize,

    /// Compute backend: `auto` (prefer GPU, fall back to CPU), `gpu`, or
    /// `cpu`. Also honoured from the TEZLLM_DEVICE env var when `auto`.
    #[arg(long, default_value = "auto")]
    device: String,

    /// Model id reported by /v1/models (default: first file stem).
    #[arg(long)]
    model_alias: Option<String>,

    // Default sampling params, used when a request omits them.
    #[arg(long, default_value_t = 256)]
    max_tokens: usize,
    #[arg(long, default_value_t = 0.6)]
    temp: f32,
    #[arg(long, default_value_t = 20)]
    top_k: usize,
    #[arg(long, default_value_t = 0.95)]
    top_p: f32,
    /// Min-p threshold (0 = disabled).
    #[arg(long, default_value_t = 0.0)]
    min_p: f32,
    /// llama.cpp-style repetition penalty (1.0 = disabled).
    #[arg(long, default_value_t = 1.0)]
    repeat_penalty: f32,
    /// OpenAI frequency penalty, scaled by token count (0.0 = disabled).
    #[arg(long, default_value_t = 0.0)]
    freq_penalty: f32,
    /// OpenAI presence penalty, flat per token (0.0 = disabled).
    #[arg(long, default_value_t = 0.0)]
    presence_penalty: f32,
    #[arg(long, default_value_t = 0x5EED)]
    seed: u64,

    /// Decode-prioritised continuous batching (T-042): chat/completions
    /// run through a shared batch scheduler instead of serialising on
    /// the engine lock. Loads a second engine instance for the
    /// scheduler. Off by default.
    #[arg(long)]
    batch: bool,
    /// KV slots (concurrent sequences) for `--batch`.
    #[arg(long, default_value_t = 8)]
    batch_slots: usize,
    /// Per-step token budget for `--batch` prefill chunking.
    #[arg(long, default_value_t = 256)]
    batch_budget: usize,
    /// Prefix-KV checkpoint cache for `--batch` (T-042 phase 2).
    #[arg(long)]
    prefix_cache: bool,
}

fn main() {
    let args = Args::parse();
    if let Err(e) = run(args) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(args: Args) -> tezllm_core::Result<()> {
    let rt = tokio::runtime::Builder::new_multi_thread().enable_all().build()?;
    rt.block_on(async move { start(args).await })
}

async fn start(args: Args) -> tezllm_core::Result<()> {
    let alias = args.model_alias.clone().unwrap_or_else(|| {
        args.model
            .first()
            .and_then(|p| p.file_stem())
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "tezllm".to_string())
    });

    let names: Vec<String> = args.model.iter().map(|p| p.display().to_string()).collect();
    eprintln!("loading {} ...", names.join(", "));
    let engine = load_engine(&args.model, args.ctx, &args.device)?;
    let tokenizer = engine.tokenizer.clone();
    let chat_template = tokenizer.chat_template().map(str::to_owned);
    eprintln!(
        "loaded: {} layers, {} ctx positions, {:.2} GiB weights{}",
        engine.config.n_layer,
        engine.ctx_len(),
        engine.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0),
        if chat_template.is_some() { ", jinja chat template" } else { "" }
    );

    let batch_client = if args.batch {
        std::env::set_var("TEZLLM_BATCH", "1");
        std::env::set_var("TEZLLM_BATCH_SLOTS", args.batch_slots.to_string());
        std::env::set_var("TEZLLM_PREFILL_GEMM", "1");
        if args.prefix_cache {
            std::env::set_var("TEZLLM_PREFIX_CACHE", "1");
        }
        let batch_engine = load_engine(&args.model, args.ctx, &args.device)?;
        let scheduler = batch_engine.into_batch_scheduler(args.batch_budget);
        Some(server::BatchClient::spawn(scheduler))
    } else {
        None
    };

    let state = server::AppState {
        engine: Arc::new(Mutex::new(engine)),
        tokenizer,
        model_alias: alias.clone(),
        chat_template,
        defaults: GenParams {
            temperature: args.temp,
            top_k: args.top_k,
            top_p: args.top_p,
            min_p: args.min_p,
            repetition_penalty: args.repeat_penalty,
            frequency_penalty: args.freq_penalty,
            presence_penalty: args.presence_penalty,
            logprobs: false,
            top_logprobs: 0,
            logit_bias: Vec::new(),
            seed: args.seed,
            max_tokens: args.max_tokens,
        },
        batch: batch_client,
        created: server::now(),
        metrics: Arc::new(metrics::Metrics::new()),
    };

    let app = axum::Router::new()
        .route("/v1/models", axum::routing::get(server::models))
        .route("/v1/chat/completions", axum::routing::post(server::chat_completions))
        .route("/v1/completions", axum::routing::post(server::completions))
        .route("/v1/embeddings", axum::routing::post(server::embeddings))
        .route("/health", axum::routing::get(server::health))
        .route("/metrics", axum::routing::get(server::metrics_page))
        .layer(axum::middleware::from_fn_with_state(
            state.clone(),
            server::metrics_middleware,
        ))
        .with_state(state);

    let addr = format!("{}:{}", args.host, args.port);
    let listener = tokio::net::TcpListener::bind(&addr).await.map_err(tezllm_core::CoreError::Io)?;
    eprintln!("tezllm-server listening on http://{addr} (model: {alias})");
    axum::serve(listener, app).await.map_err(tezllm_core::CoreError::Io)?;
    Ok(())
}

/// Resolve the `--device` argument into an engine: `auto` prefers the GPU and
/// falls back to the CPU (honouring `TEZLLM_DEVICE`); `gpu`/`cpu` force a
/// backend.
fn load_engine(
    model: &[PathBuf],
    ctx: usize,
    device: &str,
) -> tezllm_core::Result<Engine> {
    if device == "auto" {
        return Engine::load_auto(model, ctx);
    }
    let kind = BackendKind::parse(device).ok_or_else(|| {
        tezllm_core::CoreError::Config(format!(
            "unknown --device '{device}' (use auto, gpu, or cpu)"
        ))
    })?;
    Engine::load_backend(model, ctx, kind)
}