//! tezllm command line interface (P0).
//!
//! ```text
//! tezllm run [OPTIONS] <MODEL>...
//! ```
//!
//! Loads a Qwen3 GGUF (one or more parts), then either runs a one-shot
//! prompt or an interactive chat REPL. All generation stats go to stderr so
//! stdout stays pipeable.

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::time::Instant;

use clap::{Parser, Subcommand};
use tezllm_core::{BackendKind, ChatSession, Engine, GenParams};

#[derive(Parser)]
#[command(name = "tezllm", version, about = "Fast local LLM inference for AMD GPUs")]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run a Qwen3 GGUF model.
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
    let Cmd::Run {
        model,
        prompt,
        chat,
        system,
        max_tokens,
        temp,
        top_k,
        top_p,
        seed,
        ctx,
        device,
    } = cli.cmd;

    let params = GenParams {
        temperature: temp,
        top_k,
        top_p,
        seed,
        max_tokens,
    };

    let names: Vec<String> = model.iter().map(|p| p.display().to_string()).collect();
    eprintln!("loading {} ...", names.join(", "));
    let t0 = Instant::now();
    let engine = load_engine(&model, ctx, &device)?;
    let gib = engine.weight_bytes() as f64 / (1024.0 * 1024.0 * 1024.0);
    eprintln!(
        "loaded in {:.1}s: {} layers, {} ctx positions, {:.2} GiB weights",
        t0.elapsed().as_secs_f64(),
        engine.config.n_layer,
        engine.ctx_len(),
        gib
    );

    let mut session = ChatSession::new(engine, system.as_deref());

    match (prompt, chat) {
        (Some(p), _) => {
            let reply = session.send(&p, &params)?;
            report(&reply.text, &reply.stats);
        }
        (None, true) | (None, false) => repl(&mut session, &params)?,
    }
    Ok(())
}

/// Resolve the `--device` argument into an engine: `auto` prefers the GPU and
/// falls back to the CPU (honouring `TEZLLM_DEVICE`); `gpu`/`cpu` force a
/// backend.
fn load_engine(
    model: &[std::path::PathBuf],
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
fn repl(session: &mut ChatSession, params: &GenParams) -> tezllm_core::Result<()> {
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