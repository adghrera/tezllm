//! tezllm command line interface (P0).
//!
//! ```text
//! tezllm run [OPTIONS] <MODEL>...
//! ```
//!
//! Loads a Qwen3 or Qwen4 GGUF (one or more parts; the architecture is
//! detected from `general.architecture`), then either runs a one-shot prompt
//! or an interactive chat REPL. All generation stats go to stderr so stdout
//! stays pipeable.

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand};
use tezllm_core::{
    BackendKind, ChatSession, Engine, GenOutput, GenParams, Qwen4ChatSession, Qwen4Engine,
};
use tezllm_gguf::GgufFile;
use tezllm_tokenizer::Tokenizer;

#[derive(Parser)]
#[command(name = "tezllm", version, about = "Fast local LLM inference for AMD GPUs")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run a Qwen3 or Qwen4 GGUF model.
    Run {
        /// GGUF file(s); pass every part of a split model in order.
        #[arg(required = true)]
        model: Vec<PathBuf>,

        /// One-shot prompt (chat template applied). Mutually exclusive with --chat.
        #[arg(long, conflicts_with = "chat")]
        prompt: Option<String>,

        /// Interactive chat REPL.
        #[arg(long)]
        chat: bool,

        /// System prompt (chat modes).
        #[arg(long)]
        system: Option<String>,

        /// Maximum tokens to generate per turn.
        #[arg(long, default_value_t = 256)]
        max_tokens: usize,

        /// Sampling temperature (0 = greedy).
        #[arg(long, default_value_t = 0.6)]
        temp: f32,

        /// Top-k truncation.
        #[arg(long, default_value_t = 20)]
        top_k: usize,

        /// Nucleus (top-p) threshold.
        #[arg(long, default_value_t = 0.95)]
        top_p: f32,

        /// Min-p threshold (0 = disabled; keep tokens with prob >= min_p * p_max).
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

        /// RNG seed (same seed + prompt => same output).
        #[arg(long, default_value_t = 0x5EED)]
        seed: u64,

        /// KV cache context length (sequence positions).
        #[arg(long, default_value_t = 8192)]
        ctx: usize,

        /// Compute backend: `auto` (prefer GPU, fall back to CPU), `gpu`, or
        /// `cpu`. Also honoured from the TEZLLM_DEVICE env var when `auto`.
        #[arg(long, default_value = "auto")]
        device: String,

        /// Batched prefill (GEMM, T-015): forward prompt chunks of 8 tokens
        /// with GEMM kernels instead of per-token GEMVs. Qwen3 GPU only;
        /// same as TEZLLM_PREFILL_GEMM=1. Off by default.
        #[arg(long)]
        prefill_gemm: bool,

        /// Speculative decoding (T-013, greedy only): n-gram drafts verified
        /// in one batched pass. Same as TEZLLM_SPEC_DECODE=1. Off by default.
        #[arg(long)]
        spec_decode: bool,

        /// Max draft tokens per speculative round (default 2).
        #[arg(long)]
        draft_tokens: Option<usize>,

        /// fp16 KV cache (T-017): halve K/V memory traffic. Same as
        /// TEZLLM_KV_FP16=1. Off by default.
        #[arg(long)]
        kv_fp16: bool,

        /// MMVQ-style int8 GEMV (T-019): Q4_K/Q6_K/Q8_0 with shared-memory
        /// x staging + sudot4 dots. Same as TEZLLM_GEMV_MMVQ=1.
        /// Off by default.
        #[arg(long)]
        gemv_mmvq: bool,

        /// Fused QK front-end (T-025, Qwen3 only): one launch for q/k
        /// norm + RoPE + KV-cache writes. Same as TEZLLM_FUSE_QK=1.
        /// Off by default.
        #[arg(long)]
        fuse_qk: bool,

        /// Single MMVQ launch per QKV / gate-up group (T-026, Qwen3
        /// only). Same as TEZLLM_GEMV_GROUP=1. Off by default.
        #[arg(long)]
        gemv_group: bool,

        /// Weight read-ahead on a side stream (T-030, Qwen3 only):
        /// warm the next gate/up weight into L2 while attention runs.
        /// Same as TEZLLM_READAHEAD=1. Off by default.
        #[arg(long)]
        readahead: bool,

        /// Screened greedy output head (T-029, Qwen3 only): bound every
        /// lm_head row from a 2-bit sketch and compute exact logits only
        /// for rows that can still win greedy selection. Greedy only.
        /// Same as TEZLLM_HEAD_SCREEN=1. Off by default.
        #[arg(long)]
        head_screen: bool,

        /// Screened greedy output head (T-034, Qwen4 only): bound every
        /// lm_head row from a 2-bit sketch and compute exact logits only
        /// for rows that can still win greedy selection. Greedy only.
        /// Same as TEZLLM_QWEN4_HEAD_SCREEN=1. On by default;
        /// TEZLLM_QWEN4_HEAD_SCREEN=0 disables it.
        #[arg(long)]
        qwen4_head_screen: bool,

        /// HIP graphs (T-016): capture one decode step and replay it per
        /// token. Same as TEZLLM_HIP_GRAPHS=1. Off by default.
        #[arg(long)]
        hip_graphs: bool,

        /// MTP speculative decoding (T-020, Qwen4 only, greedy only):
        /// draft with the built-in nextn block, verify with the trunk.
        /// Same as TEZLLM_QWEN4_MTP=1. Off by default.
        #[arg(long)]
        mtp: bool,

        /// Fast Qwen4 GEMV/GEMM kernels (T-021, Qwen4 only): shared-memory
        /// staged sudot4 kernels. Same as TEZLLM_QWEN4_GEMM_FAST=1.
        /// Off by default.
        #[arg(long)]
        qwen4_gemm_fast: bool,

        /// Batched Qwen4 prefill (Qwen4 only): forward prompt/suffix
        /// chunks of 8 tokens with GEMM instead of per-token GEMVs.
        /// Same as TEZLLM_QWEN4_PREFILL_BATCH=1. Off by default.
        #[arg(long)]
        qwen4_prefill_batch: bool,

        /// Prompt-lookup speculative decode (T-023, Qwen4 only, greedy
        /// only): draft from copies of earlier text, verified in one
        /// batched pass. Same as TEZLLM_QWEN4_LOOKUP=1. Off by default.
        #[arg(long)]
        lookup: bool,
    },

    /// Benchmark prefill/decode throughput and memory bandwidth (T-011 baseline).
    Bench {
        /// GGUF file(s); pass every part of a split model in order.
        #[arg(required = true)]
        model: Vec<PathBuf>,

        /// Compute backend: `auto`, `gpu`, or `cpu`.
        #[arg(long, default_value = "auto")]
        device: String,

        /// KV cache context length (sequence positions).
        #[arg(long, default_value_t = 2048)]
        ctx: usize,

        /// Base prompt text. Tokenized, then cycled to reach each prefill
        /// length; also used (as-is) for the decode benchmark.
        #[arg(long, default_value = "The capital of France is")]
        prompt: String,

        /// Comma-separated prompt lengths (in tokens) to benchmark prefill at.
        #[arg(long, default_value = "32,128")]
        prefill_lens: String,

        /// Tokens to generate per decode-benchmark run.
        #[arg(long, default_value_t = 64)]
        max_tokens: usize,

        /// Number of decode-benchmark repetitions (best and mean are reported).
        #[arg(long, default_value_t = 3)]
        iters: usize,

        /// Skip the warmup generation.
        #[arg(long)]
        no_warmup: bool,

        /// Emit machine-readable JSON on stdout instead of a human report.
        #[arg(long)]
        json: bool,

        /// Batched prefill (GEMM, T-015): same as TEZLLM_PREFILL_GEMM=1.
        #[arg(long)]
        prefill_gemm: bool,

        /// Speculative decoding (T-013, greedy only): same as
        /// TEZLLM_SPEC_DECODE=1. Off by default.
        #[arg(long)]
        spec_decode: bool,

        /// Max draft tokens per speculative round (default 2).
        #[arg(long)]
        draft_tokens: Option<usize>,

        /// fp16 KV cache (T-017): same as TEZLLM_KV_FP16=1. Off by default.
        #[arg(long)]
        kv_fp16: bool,

        /// MMVQ-style int8 GEMV (T-019): same as TEZLLM_GEMV_MMVQ=1.
        /// Off by default.
        #[arg(long)]
        gemv_mmvq: bool,

        /// Fused QK front-end (T-025, Qwen3 only): one launch for q/k
        /// norm + RoPE + KV-cache writes. Same as TEZLLM_FUSE_QK=1.
        /// Off by default.
        #[arg(long)]
        fuse_qk: bool,

        /// Single MMVQ launch per QKV / gate-up group (T-026, Qwen3
        /// only). Same as TEZLLM_GEMV_GROUP=1. Off by default.
        #[arg(long)]
        gemv_group: bool,

        /// Weight read-ahead on a side stream (T-030, Qwen3 only):
        /// warm the next gate/up weight into L2 while attention runs.
        /// Same as TEZLLM_READAHEAD=1. Off by default.
        #[arg(long)]
        readahead: bool,

        /// Screened greedy output head (T-029, Qwen3 only): bound every
        /// lm_head row from a 2-bit sketch and compute exact logits only
        /// for rows that can still win greedy selection. Greedy only.
        /// Same as TEZLLM_HEAD_SCREEN=1. Off by default.
        #[arg(long)]
        head_screen: bool,

        /// Screened greedy output head (T-034, Qwen4 only): bound every
        /// lm_head row from a 2-bit sketch and compute exact logits only
        /// for rows that can still win greedy selection. Greedy only.
        /// Same as TEZLLM_QWEN4_HEAD_SCREEN=1. On by default;
        /// TEZLLM_QWEN4_HEAD_SCREEN=0 disables it.
        #[arg(long)]
        qwen4_head_screen: bool,

        /// HIP graphs (T-016): same as TEZLLM_HIP_GRAPHS=1. Off by default.
        #[arg(long)]
        hip_graphs: bool,

        /// MTP speculative decoding (T-020, Qwen4 only): same as
        /// TEZLLM_QWEN4_MTP=1. Off by default.
        #[arg(long)]
        mtp: bool,

        /// Fast Qwen4 GEMV/GEMM kernels (T-021, Qwen4 only): same as
        /// TEZLLM_QWEN4_GEMM_FAST=1. Off by default.
        #[arg(long)]
        qwen4_gemm_fast: bool,

        /// Batched Qwen4 prefill (Qwen4 only): forward prompt/suffix
        /// chunks of 8 tokens with GEMM instead of per-token GEMVs.
        /// Same as TEZLLM_QWEN4_PREFILL_BATCH=1. Off by default.
        #[arg(long)]
        qwen4_prefill_batch: bool,

        /// Prompt-lookup speculative decode (T-023, Qwen4 only, greedy
        /// only): draft from copies of earlier text, verified in one
        /// batched pass. Same as TEZLLM_QWEN4_LOOKUP=1. Off by default.
        #[arg(long)]
        lookup: bool,
    },

    /// Run several prompts concurrently through the decode-prioritised
    /// batch scheduler (T-042, Qwen3 GPU only). Same as TEZLLM_BATCH=1.
    Batch {
        /// GGUF file(s); pass every part of a split model in order.
        #[arg(required = true)]
        model: Vec<PathBuf>,

        /// KV cache context length (sequence positions).
        #[arg(long, default_value_t = 8192)]
        ctx: usize,

        /// Per-step token budget for prefill chunking.
        #[arg(long, default_value_t = 256)]
        budget: usize,

        /// Number of KV slots (concurrent sequences).
        #[arg(long, default_value_t = 8)]
        slots: usize,

        /// Tokens to generate per request.
        #[arg(long, default_value_t = 32)]
        max_tokens: usize,

        /// Prompts, one per request. Repeat the flag for each request.
        /// The same prompt may be repeated to exercise prefix caching.
        #[arg(long, required = true)]
        prompt: Vec<String>,

        /// Prefix-KV checkpoint cache (T-042 phase 2): same as
        /// TEZLLM_PREFIX_CACHE=1. Off by default.
        #[arg(long)]
        prefix_cache: bool,
    },
}

fn main() {
    let cli = Cli::parse();
    if let Err(e) = run(cli) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> tezllm_core::Result<()> {
    match cli.cmd {
        Cmd::Run {
            model,
            prompt,
            chat,
            system,
            max_tokens,
            temp,
            top_k,
            top_p,
            min_p,
            repeat_penalty,
            freq_penalty,
            presence_penalty,
            seed,
            ctx,
            device,
            prefill_gemm,
            spec_decode,
            draft_tokens,
            kv_fp16,
            gemv_mmvq,
            fuse_qk,
            gemv_group,
            readahead,
            head_screen,
            qwen4_head_screen,
            hip_graphs,
            mtp,
            qwen4_gemm_fast,
            qwen4_prefill_batch,
            lookup,
        } => {
            if prefill_gemm {
                std::env::set_var("TEZLLM_PREFILL_GEMM", "1");
            }
            if kv_fp16 {
                std::env::set_var("TEZLLM_KV_FP16", "1");
            }
            if gemv_mmvq {
                std::env::set_var("TEZLLM_GEMV_MMVQ", "1");
            }
            if fuse_qk {
                std::env::set_var("TEZLLM_FUSE_QK", "1");
            }
            if gemv_group {
                std::env::set_var("TEZLLM_GEMV_GROUP", "1");
            }
            if readahead {
                std::env::set_var("TEZLLM_READAHEAD", "1");
            }
            if head_screen {
                std::env::set_var("TEZLLM_HEAD_SCREEN", "1");
            }
            if qwen4_head_screen {
                std::env::set_var("TEZLLM_QWEN4_HEAD_SCREEN", "1");
            }
            if hip_graphs {
                std::env::set_var("TEZLLM_HIP_GRAPHS", "1");
            }
            if qwen4_gemm_fast {
                std::env::set_var("TEZLLM_QWEN4_GEMM_FAST", "1");
            }
            if qwen4_prefill_batch {
                std::env::set_var("TEZLLM_QWEN4_PREFILL_BATCH", "1");
            }
            if lookup {
                std::env::set_var("TEZLLM_QWEN4_LOOKUP", "1");
            }
            if spec_decode {
                std::env::set_var("TEZLLM_SPEC_DECODE", "1");
                std::env::set_var(
                    "TEZLLM_DRAFT_TOKENS",
                    draft_tokens.unwrap_or(2).to_string(),
                );
            }
            if mtp {
                std::env::set_var("TEZLLM_QWEN4_MTP", "1");
                // MTP wants 4 draft tokens by default; an explicit
                // --draft-tokens wins (including 2).
                if let Some(n) = draft_tokens {
                    std::env::set_var("TEZLLM_DRAFT_TOKENS", n.to_string());
                } else if std::env::var("TEZLLM_DRAFT_TOKENS").is_err() {
                    std::env::set_var("TEZLLM_DRAFT_TOKENS", "2");
                }
            }
            run_model(
            model,
            prompt,
            chat,
            system,
            max_tokens,
            temp,
            top_k,
            top_p,
            min_p,
            repeat_penalty,
            freq_penalty,
            presence_penalty,
            seed,
            ctx,
            device,
            )
        }
        Cmd::Bench {
            model,
            device,
            ctx,
            prompt,
            prefill_lens,
            max_tokens,
            iters,
            no_warmup,
            json,
            prefill_gemm,
            spec_decode,
            draft_tokens,
            kv_fp16,
            gemv_mmvq,
            fuse_qk,
            gemv_group,
            readahead,
            head_screen,
            qwen4_head_screen,
            hip_graphs,
            mtp,
            qwen4_gemm_fast,
            qwen4_prefill_batch,
            lookup,
        } => {
            if prefill_gemm {
                std::env::set_var("TEZLLM_PREFILL_GEMM", "1");
            }
            if kv_fp16 {
                std::env::set_var("TEZLLM_KV_FP16", "1");
            }
            if gemv_mmvq {
                std::env::set_var("TEZLLM_GEMV_MMVQ", "1");
            }
            if fuse_qk {
                std::env::set_var("TEZLLM_FUSE_QK", "1");
            }
            if gemv_group {
                std::env::set_var("TEZLLM_GEMV_GROUP", "1");
            }
            if readahead {
                std::env::set_var("TEZLLM_READAHEAD", "1");
            }
            if head_screen {
                std::env::set_var("TEZLLM_HEAD_SCREEN", "1");
            }
            if qwen4_head_screen {
                std::env::set_var("TEZLLM_QWEN4_HEAD_SCREEN", "1");
            }
            if hip_graphs {
                std::env::set_var("TEZLLM_HIP_GRAPHS", "1");
            }
            if qwen4_gemm_fast {
                std::env::set_var("TEZLLM_QWEN4_GEMM_FAST", "1");
            }
            if qwen4_prefill_batch {
                std::env::set_var("TEZLLM_QWEN4_PREFILL_BATCH", "1");
            }
            if lookup {
                std::env::set_var("TEZLLM_QWEN4_LOOKUP", "1");
            }
            if spec_decode {
                std::env::set_var("TEZLLM_SPEC_DECODE", "1");
                std::env::set_var(
                    "TEZLLM_DRAFT_TOKENS",
                    draft_tokens.unwrap_or(2).to_string(),
                );
            }
            if mtp {
                std::env::set_var("TEZLLM_QWEN4_MTP", "1");
                if let Some(n) = draft_tokens {
                    std::env::set_var("TEZLLM_DRAFT_TOKENS", n.to_string());
                } else if std::env::var("TEZLLM_DRAFT_TOKENS").is_err() {
                    std::env::set_var("TEZLLM_DRAFT_TOKENS", "2");
                }
            }
            run_bench(
                model, device, ctx, prompt, prefill_lens, max_tokens, iters, no_warmup, json,
            )
        }
        Cmd::Batch {
            model,
            ctx,
            budget,
            slots,
            max_tokens,
            prompt,
            prefix_cache,
        } => {
            std::env::set_var("TEZLLM_BATCH", "1");
            std::env::set_var("TEZLLM_BATCH_SLOTS", slots.to_string());
            std::env::set_var("TEZLLM_PREFILL_GEMM", "1");
            if prefix_cache {
                std::env::set_var("TEZLLM_PREFIX_CACHE", "1");
            }
            run_batch(model, ctx, budget, max_tokens, prompt)
        }
    }
}

fn run_batch(
    model: Vec<PathBuf>,
    ctx: usize,
    budget: usize,
    max_tokens: usize,
    prompts: Vec<String>,
) -> tezllm_core::Result<()> {
    use tezllm_core::batch::{BatchRequest, BatchScheduler};
    let mut engine = tezllm_core::Engine::load(&model, ctx)?;
    let t0 = std::time::Instant::now();
    let mut scheduler = engine.into_batch_scheduler(budget);
    let requests: Vec<BatchRequest> = prompts
        .iter()
        .map(|p| {
            let toks = scheduler.tokenizer.encode(p).unwrap_or_default();
            BatchRequest {
                prompt: toks,
                params: tezllm_core::GenParams {
                    temperature: 0.0,
                    top_k: 1,
                    top_p: 1.0,
                    seed: 0x5EED,
                    max_tokens,
                    ..Default::default()
                },
                stop: vec![],
            }
        })
        .collect();
    let outcomes = scheduler.run(requests, &mut |_, _| true)?;
    let total_secs = t0.elapsed().as_secs_f64();
    let total_tokens: usize = outcomes.iter().map(|o| o.stats.completion_tokens).sum();
    for (i, o) in outcomes.iter().enumerate() {
        println!(
            "request {i}: {} completion tokens (prefix_hit={}) prefill {:.2}s decode {:.2}s -> {:.1} tok/s",
            o.stats.completion_tokens,
            o.prefix_hit,
            o.stats.prefill_secs,
            o.stats.decode_secs,
            if o.stats.decode_secs > 0.0 {
                o.stats.completion_tokens as f64 / o.stats.decode_secs
            } else {
                0.0
            }
        );
        println!("{}", scheduler.tokenizer.decode(&o.tokens));
    }
    println!(
        "aggregate: {total_tokens} completion tokens in {total_secs:.2}s = {:.1} tok/s",
        total_tokens as f64 / total_secs
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_model(
    model: Vec<PathBuf>,
    prompt: Option<String>,
    chat: bool,
    system: Option<String>,
    max_tokens: usize,
    temp: f32,
    top_k: usize,
    top_p: f32,
    min_p: f32,
    repeat_penalty: f32,
    freq_penalty: f32,
    presence_penalty: f32,
    seed: u64,
    ctx: usize,
    device: String,
) -> tezllm_core::Result<()> {
    let params = GenParams {
        temperature: temp,
        top_k,
        top_p,
        min_p,
        repetition_penalty: repeat_penalty,
        frequency_penalty: freq_penalty,
        presence_penalty,
        // The CLI has no logprob output channel; sampling is unaffected.
        logprobs: false,
        top_logprobs: 0,
        logit_bias: Vec::new(),
        seed,
        max_tokens,
    };

    let names: Vec<String> = model.iter().map(|p| p.display().to_string()).collect();
    eprintln!("loading {} ...", names.join(", "));
    let t0 = Instant::now();
    let engine = load_model(&model, ctx, &device)?;
    let gib = engine.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    eprintln!(
        "loaded in {:.1}s: {} layers, {} ctx positions, {:.2} GiB weights",
        t0.elapsed().as_secs_f64(),
        engine.n_layer(),
        engine.ctx_len(),
        gib
    );

    let mut session = Session::new(engine, system.as_deref());

    match (prompt, chat) {
        (Some(p), _) => {
            let reply = session.send(&p, &params)?;
            report(&reply.text, &reply.stats);
        }
        (None, true) | (None, false) => repl(&mut session, &params)?,
    }
    Ok(())
}

/// A loaded model, either architecture. The CLI dispatches on
/// `general.architecture` (`qwen4exp` → [`Qwen4Engine`], anything else →
/// [`Engine`], which parses the `qwen3.*` config).
enum Model {
    Qwen3(Engine),
    Qwen4(Qwen4Engine),
}

impl Model {
    fn n_layer(&self) -> usize {
        match self {
            Model::Qwen3(e) => e.config.n_layer,
            Model::Qwen4(e) => e.config.n_layer,
        }
    }

    fn weight_bytes(&self) -> usize {
        match self {
            Model::Qwen3(e) => e.weight_bytes(),
            Model::Qwen4(e) => e.weight_bytes(),
        }
    }

    fn ctx_len(&self) -> usize {
        match self {
            Model::Qwen3(e) => e.ctx_len(),
            Model::Qwen4(e) => e.ctx_len(),
        }
    }

    fn tokenizer(&self) -> &Tokenizer {
        match self {
            Model::Qwen3(e) => &e.tokenizer,
            Model::Qwen4(e) => &e.tokenizer,
        }
    }

    fn generate(
        &mut self,
        prompt: &[i32],
        params: &GenParams,
        stop: &[i32],
    ) -> tezllm_core::Result<GenOutput> {
        match self {
            Model::Qwen3(e) => e.generate(prompt, params, stop),
            Model::Qwen4(e) => e.generate(prompt, params, stop),
        }
    }
}

/// Resolve the `--device` argument into a loaded model: `auto` prefers the
/// GPU and falls back to the CPU (honouring `TEZLLM_DEVICE`); `gpu`/`cpu`
/// force a backend. The architecture is detected from the GGUF header.
fn load_model(
    model: &[std::path::PathBuf],
    ctx: usize,
    device: &str,
) -> tezllm_core::Result<Model> {
    let kind = if device == "auto" {
        None
    } else {
        Some(BackendKind::parse(device).ok_or_else(|| {
            tezllm_core::CoreError::Config(format!(
                "unknown --device '{device}' (use auto, gpu, or cpu)"
            ))
        })?)
    };
    let is_qwen4 = GgufFile::open(model)
        .map(|f| f.architecture() == Some("qwen4exp"))
        .unwrap_or(false);
    if is_qwen4 {
        let engine = match kind {
            Some(k) => Qwen4Engine::load_backend(model, ctx, k)?,
            None => Qwen4Engine::load_auto(model, ctx)?,
        };
        Ok(Model::Qwen4(engine))
    } else {
        let engine = match kind {
            Some(k) => Engine::load_backend(model, ctx, k)?,
            None => Engine::load_auto(model, ctx)?,
        };
        Ok(Model::Qwen3(engine))
    }
}

/// A chat session over either engine.
enum Session {
    Qwen3(ChatSession),
    Qwen4(Qwen4ChatSession),
}

impl Session {
    fn new(engine: Model, system: Option<&str>) -> Self {
        match engine {
            Model::Qwen3(e) => Session::Qwen3(ChatSession::new(e, system)),
            Model::Qwen4(e) => Session::Qwen4(Qwen4ChatSession::new(e, system)),
        }
    }

    fn reset(&mut self) {
        match self {
            Session::Qwen3(s) => s.reset(),
            Session::Qwen4(s) => s.reset(),
        }
    }

    fn send(
        &mut self,
        user: &str,
        params: &GenParams,
    ) -> tezllm_core::Result<tezllm_core::ChatReply> {
        match self {
            Session::Qwen3(s) => s.send(user, params),
            Session::Qwen4(s) => s.send(user, params),
        }
    }
}

fn report(text: &str, stats: &tezllm_core::GenStats) {
    println!("{text}");
    eprintln!(
        "[prefill {} tok in {:.2}s = {:.1} tok/s | decode {} tok in {:.2}s = {:.1} tok/s]",
        stats.prompt_tokens,
        stats.prefill_secs,
        stats.prefill_tps(),
        stats.completion_tokens,
        stats.decode_secs,
        stats.decode_tps()
    );
}

/// Interactive REPL: one user message per line.
///
/// Commands: `/reset` (clear history), `/exit`, `/quit`, or EOF.
fn repl(session: &mut Session, params: &GenParams) -> tezllm_core::Result<()> {
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    let stdin = std::io::stdin();
    let mut lines = stdin.lock().lines();

    eprintln!("chat mode — type a message per line; /reset clears, /exit quits");
    loop {
        print!("user> ");
        let _ = out.flush();
        let Some(line) = lines.next() else { break };
        let line = line.map_err(tezllm_core::CoreError::Io)?;
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        match line {
            "/exit" | "/quit" | "/q" => break,
            "/reset" => {
                session.reset();
                eprintln!("[conversation reset]");
            }
            _ => {
                match session.send(line, params) {
                    Ok(reply) => report(&reply.text, &reply.stats),
                    Err(e) => eprintln!("error: {e} (turn skipped)"),
                }
            }
        }
    }
    Ok(())
}

/// One measured prefill run at a given prompt length.
struct PrefillBench {
    tokens: usize,
    secs: f64,
    tps: f64,
    bw_gbs: f64,
}

/// One measured decode run.
struct DecodeBench {
    tokens: usize,
    secs: f64,
    tps: f64,
    bw_gbs: f64,
}

/// Benchmark prefill/decode throughput and effective memory bandwidth.
///
/// This is the T-011 baseline tool. It loads the model once, then measures:
/// - **prefill** tok/s at each requested prompt length. Note tezllm's prefill is
///   a sequence of single-token forward passes (not yet a fused/batched matmul),
///   so prefill tok/s tracks decode tok/s — the benchmark makes that visible.
/// - **decode** tok/s over `--max-tokens` generated tokens, repeated `--iters`
///   times (best and mean reported). The stop list is empty, so each run
///   generates exactly `--max-tokens` tokens for a stable measurement.
/// - **effective bandwidth** (GB/s) = weight bytes touched per second, i.e. how
///   close the loop runs to the device memory roofline (decode reads every
///   weight once per token, so `weight_bytes × tokens / seconds` approximates
///   the memory traffic).
#[allow(clippy::too_many_arguments)]
fn run_bench(
    model: Vec<PathBuf>,
    device: String,
    ctx: usize,
    prompt: String,
    prefill_lens: String,
    max_tokens: usize,
    iters: usize,
    no_warmup: bool,
    json: bool,
) -> tezllm_core::Result<()> {
    let names: Vec<String> = model.iter().map(|p| p.display().to_string()).collect();
    eprintln!("loading {} ...", names.join(", "));
    let t_load = Instant::now();
    let mut engine = load_model(&model, ctx, &device)?;
    let load_secs = t_load.elapsed().as_secs_f64();
    let weight_bytes = engine.weight_bytes();
    let gib = weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0);

    let iters = iters.max(1);
    // Greedy + deterministic; the empty stop list forces exactly max_tokens.
    let no_stop: Vec<i32> = Vec::new();
    let params = |max_tokens: usize| GenParams {
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        seed: 0x5EED,
        max_tokens,
        ..Default::default()
    };

    // Base prompt (encoded once); cycled to synthesize longer prefill prompts.
    let base = engine.tokenizer().encode(&prompt)?;
    if base.is_empty() {
        return Err(tezllm_core::CoreError::EmptyPrompt);
    }
    let cycle = |n: usize| -> Vec<i32> {
        let mut v = Vec::with_capacity(n);
        while v.len() < n {
            for &b in &base {
                if v.len() == n {
                    break;
                }
                v.push(b);
            }
        }
        v
    };

    let mut lens: Vec<usize> = prefill_lens
        .split(',')
        .filter_map(|s| s.trim().parse::<usize>().ok())
        .filter(|&n| n > 0)
        .collect();
    if lens.is_empty() {
        lens.push(32);
    }
    lens.sort_unstable();
    lens.dedup();

    // Warmup (stabilizes clocks / lazy allocator init); not measured.
    if !no_warmup {
        let w = cycle(16.min(ctx));
        let _ = engine.generate(&w, &params(4), &no_stop)?;
    }

    // --- prefill: time the prompt-only phase at each length ---
    let mut prefill = Vec::new();
    for &n in &lens {
        // Leave room for the single decode token `generate` appends.
        let n = n.min(ctx.saturating_sub(1));
        if n == 0 {
            continue;
        }
        let p = cycle(n);
        let out = engine.generate(&p, &params(1), &no_stop)?;
        let secs = out.stats.prefill_secs;
        prefill.push(PrefillBench {
            tps: if secs > 0.0 { n as f64 / secs } else { 0.0 },
            bw_gbs: if secs > 0.0 { weight_bytes as f64 * n as f64 / secs / 1e9 } else { 0.0 },
            tokens: n,
            secs,
        });
    }

    // --- decode: generate max_tokens, repeated ---
    let mut decode = Vec::new();
    for _ in 0..iters {
        let out = engine.generate(&base, &params(max_tokens), &no_stop)?;
        let toks = out.stats.completion_tokens;
        let secs = out.stats.decode_secs;
        decode.push(DecodeBench {
            tps: if secs > 0.0 { toks as f64 / secs } else { 0.0 },
            bw_gbs: if secs > 0.0 { weight_bytes as f64 * toks as f64 / secs / 1e9 } else { 0.0 },
            tokens: toks,
            secs,
        });
    }

    let mut best_decode = 0.0f64;
    let mut best_bw = 0.0f64;
    let mut sum_decode = 0.0f64;
    for d in &decode {
        best_decode = best_decode.max(d.tps);
        best_bw = best_bw.max(d.bw_gbs);
        sum_decode += d.tps;
    }
    let mean_decode = sum_decode / decode.len() as f64;

    if json {
        let runs = decode
            .iter()
            .map(|d| {
                serde_json::json!({ "tokens": d.tokens, "secs": d.secs, "tok_s": d.tps, "bw_gbs": d.bw_gbs })
            })
            .collect::<Vec<_>>();
        let pre = prefill
            .iter()
            .map(|p| {
                serde_json::json!({ "tokens": p.tokens, "secs": p.secs, "tok_s": p.tps, "bw_gbs": p.bw_gbs })
            })
            .collect::<Vec<_>>();
        let v = serde_json::json!({
            "model": names,
            "device": device,
            "weight_gib": gib,
            "load_secs": load_secs,
            "prefill": pre,
            "decode": {
                "max_tokens": max_tokens,
                "iters": iters,
                "best_tok_s": best_decode,
                "mean_tok_s": mean_decode,
                "best_bw_gbs": best_bw,
                "runs": runs,
            },
        });
        let s = serde_json::to_string_pretty(&v)
            .map_err(|e| tezllm_core::CoreError::Config(format!("json: {e}")))?;
        println!("{s}");
        return Ok(());
    }

    println!(
        "tezllm bench — {} ({:.2} GiB weights, loaded in {:.1}s)",
        names.join(", "),
        gib,
        load_secs
    );
    println!();
    println!("prefill (single-token forward per prompt token; not yet fused):");
    for p in &prefill {
        println!(
            "  {:>5} tok  {:8.2}s  {:8.1} tok/s  {:6.1} GB/s",
            p.tokens, p.secs, p.tps, p.bw_gbs
        );
    }
    println!();
    println!("decode (greedy, {max_tokens} tokens × {iters} iters):");
    for (i, d) in decode.iter().enumerate() {
        println!(
            "  run {}: {:>4} tok  {:8.2}s  {:8.1} tok/s  {:6.1} GB/s",
            i + 1,
            d.tokens,
            d.secs,
            d.tps,
            d.bw_gbs
        );
    }
    println!(
        "  best {:.1} tok/s | mean {:.1} tok/s | peak {:.1} GB/s effective",
        best_decode, mean_decode, best_bw
    );
    Ok(())
}