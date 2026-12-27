//! End-to-end generation tests: run real prompts through the engine and
//! assert coherent (greedy) completions — the "capital-of-France" style
//! smoke tests, at the generation level.
//!
//! # Why these are `#[ignore]`d and CPU-only
//!
//! - They need the dev **Qwen3-4B** GGUF (multi-GB, gitignored), so they can't
//!   run in CI; when the model is absent they **skip gracefully** (like the
//!   tokenizer golden tests). We deliberately gate on the real dev model
//!   rather than a fixture: a random-weight fixture could only prove the
//!   plumbing runs, not that the engine produces *correct* completions.
//! - They use [`Engine::load_cpu`] (the pure-Rust CPU backend) so they run on
//!   any machine **and link without the HIP kernel library** — essential
//!   because CI builds with `TEZLLM_KERNELS=0`, where any reference to the GPU
//!   backend's kernel symbols would fail the link.
//! - Greedy decoding (temperature 0) makes the output deterministic, and the
//!   model's EOS is a stop token so generation ends as soon as the answer is
//!   complete (keeps the slow CPU path quick).
//!
//! Run locally (model present):
//!
//! ```text
//! cargo test -p tezllm-core --test e2e_generation -- --ignored --nocapture
//! ```

use std::path::Path;

use tezllm_core::{chat, ChatSession, Engine, GenParams};

/// The dev model, at the repo-root `models/` dir (same convention as the
/// tokenizer golden tests).
fn model_path() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf")
}

/// Load the dev model on the CPU backend, or `None` (→ the test skips) when
/// the model is not present.
fn load() -> Option<Engine> {
    let path = model_path();
    if !path.exists() {
        eprintln!("SKIP: model not found at {}", path.display());
        return None;
    }
    // A small context is plenty for these short prompts (and keeps the CPU
    // KV cache tiny).
    Some(Engine::load_cpu(&[path], 512).expect("engine load"))
}

/// Greedy sampling parameters (temperature 0 ⇒ argmax; seed is irrelevant).
fn greedy(max_tokens: usize) -> GenParams {
    GenParams {
        temperature: 0.0,
        top_k: 1,
        top_p: 1.0,
        seed: 0x5EED,
        max_tokens,
        ..Default::default()
    }
}

/// Raw (non-chat) completion: the classic P0 smoke test. "The capital of
/// France is" should continue with "Paris".
#[test]
#[ignore]
fn e2e_raw_completion_capital_of_france() {
    let Some(mut engine) = load() else { return };
    let prompt = engine.tokenizer.encode("The capital of France is").unwrap();
    let stop = chat::stop_token_ids(engine.tokenizer.eos());
    // "Paris" is the very next token; a short budget keeps the (slow) CPU
    // path quick. The model rambles past the answer without a chat template,
    // so we only need the first few tokens.
    let out = engine.generate(&prompt, &greedy(8), &stop).unwrap();
    let text = engine.tokenizer.decode(&out.tokens);
    eprintln!(
        "raw completion: {text:?} ({} tokens, decode {:.1} tok/s)",
        out.tokens.len(),
        out.stats.decode_tps()
    );
    assert!(
        text.contains("Paris"),
        "expected the completion to contain 'Paris', got {text:?}"
    );
}

/// Chat completion through [`ChatSession`]: a one-word factual question should
/// yield the right answer ("Tokyo").
#[test]
#[ignore]
fn e2e_chat_reply_capital_of_japan() {
    let Some(engine) = load() else { return };
    let mut session = ChatSession::new(engine, None);
    let reply = session
        .send("What is the capital of Japan? Answer in one word.", &greedy(16))
        .unwrap();
    eprintln!(
        "chat reply: {:?} ({} tokens, decode {:.1} tok/s)",
        reply.text,
        reply.n_tokens,
        reply.stats.decode_tps()
    );
    assert!(
        reply.text.contains("Tokyo"),
        "expected the reply to contain 'Tokyo', got {:?}",
        reply.text
    );
}