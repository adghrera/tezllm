//! Qwen4-35B (`qwen4exp`) engine: the CLI-facing generation loop over the
//! hybrid [`Qwen4Forward`] (GEMVs on the GPU, the rest on the host).
//!
//! This mirrors [`crate::Engine`] for the Qwen3 architecture. The Qwen4
//! forward pass carries recurrent state (SSM state, conv histories, PLE
//! token window) that only advances forward, so [`Qwen4Engine::generate`]
//! resets the state and re-prefills from position 0 on every call — exactly
//! what the `q4_*` examples do. [`Qwen4ChatSession`] instead keeps the
//! state across turns and forwards only the new suffix, re-prefilling from
//! position 0 only when the re-encoded conversation diverges.

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use tezllm_gguf::GgufFile;
use tezllm_hip::Device;
use tezllm_tokenizer::Tokenizer;

use crate::backend::BackendKind;
use crate::chat;
use crate::qwen4::weights::Qwen4Weights;
use crate::qwen4::{DumpSink, Qwen4Forward, Qwen4State};
use crate::qwen4_config::Qwen4Config;
use crate::sampler::{
    apply_logit_bias, apply_penalties, log_softmax_at, top_logprobs, GenParams, Sampler,
    TokenLogprob,
};
use crate::{ChatReply, CoreError, GenOutput, GenStats, Result};

/// Index of the largest logit (ties: lowest index).
fn argmax(logits: &[f32]) -> i32 {
    let mut best = 0usize;
    let mut bv = logits[0];
    for (i, &v) in logits.iter().enumerate().skip(1) {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best as i32
}

/// A loaded Qwen4 model ready to generate.
pub struct Qwen4Engine {
    fwd: Qwen4Forward,
    state: Qwen4State,
    pub tokenizer: Arc<Tokenizer>,
    pub config: Qwen4Config,
    ctx_len: usize,
    n_trunk: usize,
}

impl Qwen4Engine {
    /// Load a Qwen4 model on the GPU (the hybrid path: matrix tensors
    /// uploaded to the device, everything else on the host).
    pub fn load<P: AsRef<Path>>(paths: &[P], ctx_len: usize) -> Result<Self> {
        Self::load_backend(paths, ctx_len, BackendKind::Gpu)
    }

    /// Load a Qwen4 model on an explicit backend.
    pub fn load_backend<P: AsRef<Path>>(
        paths: &[P],
        ctx_len: usize,
        kind: BackendKind,
    ) -> Result<Self> {
        let gguf = GgufFile::open(paths)?;
        let config = Qwen4Config::from_gguf(&gguf)?;
        let n_trunk = config.n_layer - config.nextn_predict_layers;
        let weights = match kind {
            BackendKind::Gpu => {
                Device::init(0)?;
                Qwen4Weights::load_gpu(&gguf, n_trunk)?
            }
            BackendKind::Cpu => Qwen4Weights::load(&gguf, n_trunk)?,
        };
        let tokenizer = Arc::new(Tokenizer::from_gguf(&gguf)?);
        let fwd = Qwen4Forward::new(weights, config.clone(), n_trunk)?;
        let state = Qwen4State::new(&config, ctx_len, n_trunk);
        Ok(Self {
            fwd,
            state,
            tokenizer,
            config,
            ctx_len,
            n_trunk,
        })
    }

    /// Load a model, choosing the backend automatically: `TEZLLM_DEVICE`
    /// forces one; otherwise the GPU is preferred, falling back to the CPU
    /// when no GPU is available (mirrors [`crate::Engine::load_auto`]).
    pub fn load_auto<P: AsRef<Path>>(paths: &[P], ctx_len: usize) -> Result<Self> {
        match BackendKind::from_env() {
            Some(kind) => Self::load_backend(paths, ctx_len, kind),
            None => match Self::load_backend(paths, ctx_len, BackendKind::Gpu) {
                Ok(engine) => Ok(engine),
                Err(e) => {
                    eprintln!("warning: GPU backend unavailable ({e}); falling back to CPU");
                    Self::load_backend(paths, ctx_len, BackendKind::Cpu)
                }
            },
        }
    }

    /// Total bytes occupied by model weights (host layout, counted once).
    pub fn weight_bytes(&self) -> usize {
        self.fwd.w.total_bytes()
    }

    /// Sequence positions the state can hold.
    pub fn ctx_len(&self) -> usize {
        self.ctx_len
    }

    /// Number of tokens currently resident in the recurrent state.
    pub(crate) fn state_len(&self) -> usize {
        self.state.n_tok
    }

    /// Drop all recurrent / cache state, back to position 0.
    fn reset_state(&mut self) {
        self.state = Qwen4State::new(&self.config, self.ctx_len, self.n_trunk);
    }

    /// Run one token through the model, returning the next-token logits.
    fn forward_token(&mut self, token: i32) -> Result<Vec<f32>> {
        Ok(self.forward_token_h(token)?.0)
    }

    /// Batched prefill (flag `TEZLLM_QWEN4_PREFILL_BATCH=1`, default
    /// off): forward `tokens` in one `forward_batch` pass instead of one
    /// trunk forward per token. GEMM projections batch across positions
    /// (weight read amortized), recurrent state is stepped in position
    /// order, so results match per-token forwarding within GEMM
    /// rounding. Returns `(logits, res_hc)` per token.
    fn prefill_batch(&mut self, tokens: &[i32]) -> Result<Vec<(Vec<f32>, Vec<f32>)>> {
        if self.state.n_tok + tokens.len() > self.ctx_len {
            return Err(CoreError::CtxOverflow {
                pos: self.state.n_tok,
                max: self.ctx_len,
            });
        }
        let mut dump = DumpSink::new();
        self.fwd.forward_batch(tokens, &mut self.state, &mut dump)
    }

    fn prefill_batch_enabled(&self) -> bool {
        std::env::var("TEZLLM_QWEN4_PREFILL_BATCH").is_ok()
    }

    /// Like [`Self::forward_token`], but also returns the trunk's hc
    /// residual state (the `h_nextn` input for the MTP draft block).
    fn forward_token_h(&mut self, token: i32) -> Result<(Vec<f32>, Vec<f32>)> {
        if self.state.n_tok >= self.ctx_len {
            return Err(CoreError::CtxOverflow {
                pos: self.state.n_tok,
                max: self.ctx_len,
            });
        }
        let mut dump = DumpSink::new();
        self.fwd
            .forward_token_h(token as usize, &mut self.state, &mut dump)
    }

    /// T-034: one decode step through the screened greedy head — forward +
    /// sketch-bounded argmax in one device round trip, returning the next
    /// token directly (no full-vocab GEMV, no logits download). Greedy-only
    /// and device-path-only; the caller's `screen_ok` gate decides when to
    /// use it. Overflow inside the screen falls back to the full MMVQ head,
    /// so the token is exact either way.
    fn forward_token_screened(&mut self, token: i32) -> Result<i32> {
        if self.state.n_tok >= self.ctx_len {
            return Err(CoreError::CtxOverflow {
                pos: self.state.n_tok,
                max: self.ctx_len,
            });
        }
        self.fwd
            .forward_token_screened(token as usize, &mut self.state)
    }

    /// T-034: the screened greedy head is available for this run (flag on,
    /// sketch built, device-resident decode path live).
    fn head_screen_available(&self) -> bool {
        crate::qwen4::head_screen::qwen4_head_screen_enabled()
            && self.fwd.head_screen.is_some()
            && self.fwd.dev_res_active()
    }

    /// MTP speculative decoding is available when the flag is set, the
    /// nextn weights loaded, and sampling is greedy (acceptance is exact
    /// only under greedy sampling; temperature sampling would need
    /// residual-distribution handling).
    fn mtp_enabled(&self, params: &GenParams) -> bool {
        std::env::var("TEZLLM_QWEN4_MTP").is_ok()
            && params.temperature < 1e-6
            && !params.logprobs
            && params.top_logprobs == 0
            && self.fwd.w.nextn.is_some()
    }

    /// Draft chain length (`--draft-tokens`, default 2).
    fn draft_tokens(&self) -> usize {
        std::env::var("TEZLLM_DRAFT_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(2)
            .clamp(1, 8)
    }

    /// Generate up to `max_tokens` tokens after `prompt` (prefill from
    /// position 0, state reset first). Returns only the generated ids, plus
    /// prefill/decode timing stats. Stops early on any `stop` token.
    pub fn generate(
        &mut self,
        prompt: &[i32],
        params: &GenParams,
        stop: &[i32],
    ) -> Result<GenOutput> {
        self.generate_streamed(prompt, params, stop, &mut |_| true)
    }

    /// Like [`Qwen4Engine::generate`], but calls `on_token` for every
    /// generated token id as it is produced. If `on_token` returns `false`,
    /// generation stops early.
    /// MTP speculative decoding (`TEZLLM_QWEN4_MTP=1`, greedy only): draft
    /// with the nextn block, verify with the trunk. Output is identical to
    /// the plain greedy loop — every emitted token is the trunk's argmax.
    /// One MTP decode loop over an already-seeded draft state: draft
    /// chains of `draft_tokens()` nextn forwards, verified against the
    /// trunk's (penalized) argmax in ONE batched `forward_batch` pass
    /// per round. Every emitted token is the trunk's argmax, so output
    /// is identical to the plain greedy loop. On rejection the recurrent
    /// state is rolled back to the pre-batch snapshot and the accepted
    /// prefix (plus the correction token) is re-forwarded in one batch.
    /// Returns the last forwarded token's `(logits, h_nextn)`.
    fn mtp_decode(
        &mut self,
        params: &GenParams,
        prompt: &[i32],
        stop: &[i32],
        draft: &mut crate::qwen4::NextnState,
        last_token: i32,
        last_logits: Vec<f32>,
        last_h: Vec<f32>,
        out: &mut Vec<i32>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<(Vec<f32>, Vec<f32>)> {
        let mut last_token = last_token;
        let mut last_logits = last_logits;
        let mut last_h = last_h;
        let k_max = self.draft_tokens();
        // Adaptive draft length (T-024, TEZLLM_MTP_ADAPTIVE=1, default
        // off): start at min(k_max, 2), grow on fully-accepted rounds,
        // shrink on rounds with no acceptance. Off: fixed k_max.
        let adaptive = std::env::var("TEZLLM_MTP_ADAPTIVE").is_ok();
        let mut k_cur = if adaptive { k_max.min(2).max(1) } else { k_max };
        let mut dbg_rounds = 0usize;
        let mut dbg_drafted = 0usize;
        let mut dbg_accepted = 0usize;
        let mut dbg_batches = 0usize;
        while out.len() < params.max_tokens {
            dbg_rounds += 1;
            // Draft chain: first step from the last accepted token + its
            // trunk h, then chained on the draft's own h_nextn output.
            let mut drafts: Vec<i32> = Vec::new();
            let mut h_cur = last_h.clone();
            let mut tok_cur = last_token;
            let mut pos = self.state.n_tok - 1;
            let k = k_cur;
            let mut accepted_round = 0usize;
            for _ in 0..k {
                if out.len() + drafts.len() >= params.max_tokens {
                    break;
                }
                let mut dump = DumpSink::new();
                let (d_logits, d_h) =
                    self.fwd.forward_nextn(tok_cur as usize, &h_cur, draft, pos, &mut dump)?;
                let d = argmax(&d_logits);
                dbg_drafted += 1;
                drafts.push(d);
                h_cur = d_h;
                tok_cur = d;
                pos += 1;
            }
            if drafts.is_empty() {
                break;
            }
            // Verify the whole chain in one batched pass. The batch
            // advances state through every draft; on any early exit we
            // roll back to the snapshot and re-forward only the tokens
            // actually emitted.
            let snap = self.fwd.snapshot_recurrent(&self.state)?;
            let mut dump = DumpSink::new();
            let results = self.fwd.forward_batch(&drafts, &mut self.state, &mut dump)?;
            dbg_batches += 1;
            let mut emitted: Vec<i32> = Vec::new();
            let mut cur_logits = last_logits.clone();
            let mut broke = false;
            let mut all_accepted = true;
            for (j, &d) in drafts.iter().enumerate() {
                let mut lg = cur_logits.clone();
                apply_penalties(&mut lg, params, prompt, out);
                apply_logit_bias(&mut lg, &params.logit_bias);
                let want = argmax(&lg);
                if stop.contains(&want) {
                    broke = true;
                    all_accepted = false;
                    break;
                }
                if want != d {
                    // Rejection at j: emit the correction token, then
                    // roll back and re-forward accepted prefix + correction.
                    out.push(want);
                    emitted.push(want);
                    if !on_token(want) {
                        broke = true;
                        all_accepted = false;
                        break;
                    }
                    if out.len() >= params.max_tokens {
                        broke = true;
                        all_accepted = false;
                        break;
                    }
                    all_accepted = false;
                    let mut toks: Vec<i32> = drafts[..j].to_vec();
                    toks.push(want);
                    self.fwd.restore_recurrent(&mut self.state, &snap)?;
                    let mut dump2 = DumpSink::new();
                    let r = self.fwd.forward_batch(&toks, &mut self.state, &mut dump2)?;
                    let (logits, h) = r.into_iter().last().unwrap();
                    last_logits = logits;
                    last_h = h;
                    last_token = want;
                    break;
                }
                out.push(d);
                emitted.push(d);
                if !on_token(d) {
                    broke = true;
                    all_accepted = false;
                    break;
                }
                if out.len() >= params.max_tokens {
                    broke = true;
                    all_accepted = false;
                    break;
                }
                cur_logits = results[j].0.clone();
                last_h = results[j].1.clone();
                last_token = d;
                dbg_accepted += 1;
                accepted_round += 1;
            }
            if !all_accepted && !broke {
                // Rejection already handled above (state rolled back).
            } else if !all_accepted {
                // Early exit (stop / on_token / max_tokens) before a
                // rejection was handled: state was advanced by the full
                // batch, so roll back and re-forward only what was
                // emitted (nothing if the first token was a stop).
                if !emitted.is_empty() {
                    self.fwd.restore_recurrent(&mut self.state, &snap)?;
                    let mut dump2 = DumpSink::new();
                    let r = self.fwd.forward_batch(&emitted, &mut self.state, &mut dump2)?;
                    let (logits, h) = r.into_iter().last().unwrap();
                    last_logits = logits;
                    last_h = h;
                    last_token = *emitted.last().unwrap();
                } else {
                    self.fwd.restore_recurrent(&mut self.state, &snap)?;
                }
                break;
            } else {
                // All drafts accepted and emitted: state already correct.
                let (logits, h) = results.into_iter().last().unwrap();
                last_logits = logits;
                last_h = h;
                last_token = *drafts.last().unwrap();
            }
            if adaptive && !broke && !drafts.is_empty() {
                if accepted_round == 0 && k_cur > 1 {
                    k_cur -= 1;
                } else if accepted_round == drafts.len()
                    && drafts.len() >= k
                    && k_cur < k_max
                {
                    k_cur += 1;
                }
            }
            // Drop draft entries beyond the accepted prefix (the next
            // round reseeds from the last accepted token).
            draft.truncate(self.state.n_tok);
        }
        if std::env::var("TEZLLM_MTP_DEBUG").is_ok() {
            eprintln!(
                "[mtp] rounds={dbg_rounds} drafted={dbg_drafted} accepted={dbg_accepted} batches={dbg_batches} \
                 accept_rate={:.2} tokens={}",
                dbg_accepted as f64 / dbg_drafted.max(1) as f64,
                out.len()
            );
        }
        Ok((last_logits, last_h))
    }


    /// Prompt-lookup draft (T-023): find the longest suffix of `context`
    /// (window 6 down to 2) that occurred earlier, and return the tokens
    /// that followed that earlier occurrence (up to `max_len`). Empty
    /// when no earlier occurrence exists — the caller then takes one
    /// plain token. A proposal only: the trunk verifies it, so a bad
    /// draft costs one batched pass and never changes the output.
    fn draft_lookup(context: &[i32], max_len: usize) -> Vec<i32> {
        if max_len == 0 || context.len() < 5 {
            return Vec::new();
        }
        // Require a >=4-token match: 2-3 token matches are too common
        // in prose and mostly rejected (each costs a batched verify).
        for w in (4..=6usize).rev() {
            if context.len() < w + 1 {
                continue;
            }
            let suffix = &context[context.len() - w..];
            for i in (0..context.len() - w).rev() {
                if i + w < context.len() && &context[i..i + w] == suffix {
                    let end = (i + w + max_len).min(context.len());
                    return context[i + w..end].to_vec();
                }
            }
        }
        Vec::new()
    }

    fn lookup_enabled(&self, params: &GenParams) -> bool {
        std::env::var("TEZLLM_QWEN4_LOOKUP").is_ok()
            && params.temperature < 1e-6
            && !params.logprobs
            && params.top_logprobs == 0
    }

    fn lookup_max(&self) -> usize {
        std::env::var("TEZLLM_LOOKUP_TOKENS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(8)
            .clamp(1, 64)
    }

    /// Prompt-lookup speculative decode (T-023, greedy only): draft from
    /// copies of earlier text (`draft_lookup` over prompt + generated
    /// tokens), verify each chain in ONE batched `forward_batch` pass
    /// with snapshot/rollback on rejection, exactly like `mtp_decode`
    /// but with no draft forwards at all. Returns the last forwarded
    /// token's raw logits. State ends holding exactly `prompt` + `out`.
    fn lookup_decode(
        &mut self,
        params: &GenParams,
        prompt: &[i32],
        stop: &[i32],
        mut logits: Vec<f32>,
        out: &mut Vec<i32>,
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<Vec<f32>> {
        let max = self.lookup_max();
        let mut dbg_rounds = 0usize;
        let mut dbg_drafted = 0usize;
        let mut dbg_accepted = 0usize;
        // Early-exit logits from the no-draft fallback (stop / on_token /
        // max_tokens): returned after the debug print below.
        let mut done_logits: Option<Vec<f32>> = None;
        while out.len() < params.max_tokens {
            dbg_rounds += 1;
            let mut context: Vec<i32> = Vec::with_capacity(prompt.len() + out.len());
            context.extend_from_slice(prompt);
            context.extend_from_slice(out);
            let remaining = params.max_tokens - out.len();
            let drafts = Self::draft_lookup(&context, remaining.min(max));
            if drafts.is_empty() {
                // No repeat to copy: one plain greedy token. Return the
                // raw (pre-penalty) logits on early exits, matching
                // decode_until_stop.
                let raw_logits = logits.clone();
                let mut lg = std::mem::take(&mut logits);
                apply_penalties(&mut lg, params, prompt, out);
                apply_logit_bias(&mut lg, &params.logit_bias);
                let next = argmax(&lg);
                if stop.contains(&next) {
                    done_logits = Some(raw_logits);
                    break;
                }
                out.push(next);
                if !on_token(next) {
                    done_logits = Some(raw_logits);
                    break;
                }
                if out.len() < params.max_tokens {
                    logits = self.forward_token(next)?;
                } else {
                    done_logits = Some(raw_logits);
                    break;
                }
                continue;
            }
            dbg_drafted += drafts.len();
            let snap = self.fwd.snapshot_recurrent(&self.state)?;
            let mut dump = DumpSink::new();
            let results = self.fwd.forward_batch(&drafts, &mut self.state, &mut dump)?;
            let mut emitted: Vec<i32> = Vec::new();
            let mut cur_logits = logits.clone();
            let mut broke = false;
            let mut all_accepted = true;
            for (j, &d) in drafts.iter().enumerate() {
                let mut lg = cur_logits.clone();
                apply_penalties(&mut lg, params, prompt, out);
                apply_logit_bias(&mut lg, &params.logit_bias);
                let want = argmax(&lg);
                if stop.contains(&want) {
                    broke = true;
                    all_accepted = false;
                    break;
                }
                if want != d {
                    out.push(want);
                    emitted.push(want);
                    if !on_token(want) {
                        broke = true;
                        all_accepted = false;
                        break;
                    }
                    if out.len() >= params.max_tokens {
                        broke = true;
                        all_accepted = false;
                        break;
                    }
                    all_accepted = false;
                    let mut toks: Vec<i32> = drafts[..j].to_vec();
                    toks.push(want);
                    self.fwd.restore_recurrent(&mut self.state, &snap)?;
                    let mut dump2 = DumpSink::new();
                    let r = self.fwd.forward_batch(&toks, &mut self.state, &mut dump2)?;
                    logits = r.into_iter().last().unwrap().0;
                    break;
                }
                out.push(d);
                emitted.push(d);
                if !on_token(d) {
                    broke = true;
                    all_accepted = false;
                    break;
                }
                if out.len() >= params.max_tokens {
                    broke = true;
                    all_accepted = false;
                    break;
                }
                cur_logits = results[j].0.clone();
                dbg_accepted += 1;
            }
            if all_accepted {
                logits = results.into_iter().last().unwrap().0;
            } else if broke {
                // Early exit before a rejection was handled: roll back
                // and re-forward only what was emitted.
                if !emitted.is_empty() {
                    self.fwd.restore_recurrent(&mut self.state, &snap)?;
                    let mut dump2 = DumpSink::new();
                    let r = self.fwd.forward_batch(&emitted, &mut self.state, &mut dump2)?;
                    logits = r.into_iter().last().unwrap().0;
                } else {
                    self.fwd.restore_recurrent(&mut self.state, &snap)?;
                }
                break;
            }
            // Rejection already handled above (state rolled back).
        }
        if std::env::var("TEZLLM_MTP_DEBUG").is_ok() {
            eprintln!(
                "[lookup] rounds={dbg_rounds} drafted={dbg_drafted} accepted={dbg_accepted} \
                 accept_rate={:.2} tokens={}",
                dbg_accepted as f64 / dbg_drafted.max(1) as f64,
                out.len()
            );
        }
        Ok(done_logits.unwrap_or(logits))
    }

    fn generate_streamed_mtp(
        &mut self,
        prompt: &[i32],
        params: &GenParams,
        stop: &[i32],
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenOutput> {
        self.reset_state();
        let mut draft = crate::qwen4::NextnState::new(&self.config, self.ctx_len);
        let t_prefill = Instant::now();
        // Prefill, seeding the draft KV cache with one nextn forward per
        // prompt token (the draft attends over the whole prompt).
        let mut last_logits = Vec::new();
        let mut last_h = Vec::new();
        if self.prefill_batch_enabled() && prompt.len() > 1 {
            // Batched trunk prefill; the draft cache is still seeded one
            // nextn forward per prompt token, in position order, from
            // each token's batched h_nextn.
            let results = self.prefill_batch(prompt)?;
            for (pos, ((logits, h), &tok)) in results.into_iter().zip(prompt.iter()).enumerate() {
                let mut dump = DumpSink::new();
                self.fwd.forward_nextn(tok as usize, &h, &mut draft, pos, &mut dump)?;
                last_logits = logits;
                last_h = h;
            }
        } else {
            for (pos, &tok) in prompt.iter().enumerate() {
                let (logits, h) = self.forward_token_h(tok)?;
                let mut dump = DumpSink::new();
                self.fwd.forward_nextn(tok as usize, &h, &mut draft, pos, &mut dump)?;
                last_logits = logits;
                last_h = h;
            }
        }
        let prefill_secs = t_prefill.elapsed().as_secs_f64();
        let mut out: Vec<i32> = Vec::new();
        let t_decode = Instant::now();
        let last_token = *prompt.last().unwrap();
        self.mtp_decode(params, prompt, stop, &mut draft, last_token, last_logits, last_h, &mut out, on_token)?;
        let decode_secs = t_decode.elapsed().as_secs_f64();
        let completion_tokens = out.len();
        Ok(GenOutput {
            tokens: out,
            stats: GenStats {
                prompt_tokens: prompt.len(),
                prefill_secs,
                completion_tokens,
                decode_secs,
            },
            token_logprobs: None,
        })
    }

    pub fn generate_streamed(
        &mut self,
        prompt: &[i32],
        params: &GenParams,
        stop: &[i32],
        on_token: &mut dyn FnMut(i32) -> bool,
    ) -> Result<GenOutput> {
        if prompt.is_empty() {
            return Err(CoreError::EmptyPrompt);
        }
        if self.mtp_enabled(params) {
            return self.generate_streamed_mtp(prompt, params, stop, on_token);
        }
        self.reset_state();
        let t_prefill = Instant::now();
        let mut logits = Vec::new();
        if self.prefill_batch_enabled() && prompt.len() > 1 {
            // Batched prefill (flag-gated): one forward_batch pass, last
            // token's logits seed decode. Same recurrent state advance.
            logits = self.prefill_batch(prompt)?.into_iter().last().unwrap().0;
        } else {
            for &tok in prompt {
                logits = self.forward_token(tok)?;
            }
        }
        let prefill_secs = t_prefill.elapsed().as_secs_f64();

        let mut out: Vec<i32> = Vec::new();
        let mut lp: Vec<TokenLogprob> = Vec::new();
        let want_lp = params.logprobs || params.top_logprobs > 0;
        let t_decode = Instant::now();
        if self.lookup_enabled(params) {
            // Prompt-lookup speculative decode (T-023, greedy only):
            // batched verification, no draft forwards.
            let _ = self.lookup_decode(params, prompt, stop, logits, &mut out, on_token)?;
            let completion_tokens = out.len();
            return Ok(GenOutput {
                tokens: out,
                stats: GenStats {
                    prompt_tokens: prompt.len(),
                    prefill_secs,
                    completion_tokens,
                    decode_secs: t_decode.elapsed().as_secs_f64(),
                },
                token_logprobs: None,
            });
        }
        let mut sampler = Sampler::new(params.seed);
        // T-034: screened greedy head — pure greedy with no penalties or
        // logprobs can take the screened argmax shortcut (sketch-bounded
        // lm_head, no full-vocab GEMV or download). Default on (kill switch
        // `TEZLLM_QWEN4_HEAD_SCREEN=0`); sampling, MTP and lookup (routed
        // above / elsewhere) keep the full head.
        let screen_ok = self.head_screen_available()
            && params.temperature < 1e-6
            && !want_lp
            && params.logit_bias.is_empty()
            && params.repetition_penalty == 1.0
            && params.presence_penalty == 0.0
            && params.frequency_penalty == 0.0;
        let mut screened: Option<i32> = None;
        // TEZLLM_PHASES=1: wall-clock breakdown of the decode loop into
        // forward (GPU) vs sample (CPU) vs other (debug aid, mirrors the
        // Qwen3 engine's report).
        let phases = std::env::var("TEZLLM_PHASES").is_ok();
        let (mut t_fwd, mut t_smp, t_begin) = (0f64, 0f64, Instant::now());
        while out.len() < params.max_tokens {
            let next = if let Some(t) = screened.take() {
                // Screened step (T-034): the screened head already selected
                // this token on the previous iteration.
                t
            } else {
                let t_s0 = Instant::now();
                apply_penalties(&mut logits, params, prompt, &out);
                apply_logit_bias(&mut logits, &params.logit_bias);
                let next = sampler.sample(&logits, params);
                t_smp += t_s0.elapsed().as_secs_f64();
                if want_lp && (next as usize) < logits.len() {
                    let top = if params.top_logprobs > 0 {
                        top_logprobs(&logits, params.top_logprobs)
                            .into_iter()
                            .map(|(id, l)| (id as i32, l))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    lp.push(TokenLogprob {
                        token: next,
                        logprob: log_softmax_at(&logits, next as usize),
                        top,
                    });
                }
                next
            };
            if stop.contains(&next) {
                break;
            }
            out.push(next);
            if !on_token(next) {
                break;
            }
            let t_f0 = Instant::now();
            if out.len() < params.max_tokens {
                if screen_ok {
                    // Screened greedy head (T-034): forward + sketch-bounded
                    // argmax in one round trip; no full-vocab GEMV or
                    // download.
                    screened = Some(self.forward_token_screened(next)?);
                } else {
                    logits = self.forward_token(next)?;
                }
            }
            t_fwd += t_f0.elapsed().as_secs_f64();
        }
        if phases {
            let total = t_begin.elapsed().as_secs_f64();
            let n = out.len().max(1);
            let other = total - t_fwd - t_smp;
            eprintln!(
                "phases ({} tok): total {:.1} ms | forward {:.1} ms ({:.1} ms/tok) | \
                 sample {:.1} ms ({:.2} ms/tok) | other {:.1} ms",
                out.len(),
                total * 1e3,
                t_fwd * 1e3,
                t_fwd * 1e3 / n as f64,
                t_smp * 1e3,
                t_smp * 1e3 / n as f64,
                other * 1e3,
            );
        }
        let decode_secs = t_decode.elapsed().as_secs_f64();
        let completion_tokens = out.len();
        Ok(GenOutput {
            tokens: out,
            stats: GenStats {
                prompt_tokens: prompt.len(),
                prefill_secs,
                completion_tokens,
                decode_secs,
            },
            token_logprobs: if want_lp { Some(lp) } else { None },
        })
    }

    /// Sample from `logits` until a stop token or `max_tokens` is reached,
    /// forwarding **every** accepted token (including the last one) so the
    /// recurrent state ends up holding exactly `prompt` + `out`. Unlike
    /// [`Self::generate_streamed`], which skips the final forward, this
    /// leaves the state ready for the next incremental chat turn.
    ///
    /// Returns the raw (pre-penalty) logits produced by forwarding the last
    /// accepted token — or `logits` unchanged when no token was accepted —
    /// so the caller can seed the next turn without re-forwarding.
    fn decode_until_stop(
        &mut self,
        mut logits: Vec<f32>,
        params: &GenParams,
        prompt: &[i32],
        stop: &[i32],
        out: &mut Vec<i32>,
        lp: &mut Vec<TokenLogprob>,
    ) -> Result<Vec<f32>> {
        let mut sampler = Sampler::new(params.seed);
        let want_lp = params.logprobs || params.top_logprobs > 0;
        // T-034: screened greedy head — same gate as `generate_streamed`.
        // The chat path forwards every accepted token (including the last,
        // so the recurrent state matches `fed` for the next turn), and its
        // return value seeds the next turn — so a screened forward's token
        // is taken directly, and the turn's raw logits are regenerated from
        // the resident head-mixer output at the end ([`tail_logits`]).
        let screen_ok = self.head_screen_available()
            && params.temperature < 1e-6
            && !want_lp
            && params.logit_bias.is_empty()
            && params.repetition_penalty == 1.0
            && params.presence_penalty == 0.0
            && params.frequency_penalty == 0.0;
        // Raw logits from the last forwarded token (or the seed `logits`
        // when nothing has been forwarded yet).
        let mut last_raw = logits.clone();
        let mut screened: Option<i32> = None;
        // True when the most recent forward was screened: its logits were
        // not downloaded and must be regenerated from the device for the
        // return value.
        let mut screened_tail = false;
        while out.len() < params.max_tokens {
            let next = if let Some(t) = screened.take() {
                // Screened step (T-034): the screened head already selected
                // this token on the previous iteration.
                t
            } else {
                let mut lg = std::mem::take(&mut logits);
                apply_penalties(&mut lg, params, prompt, out);
                apply_logit_bias(&mut lg, &params.logit_bias);
                let next = sampler.sample(&lg, params);
                if want_lp && (next as usize) < lg.len() {
                    let top = if params.top_logprobs > 0 {
                        top_logprobs(&lg, params.top_logprobs)
                            .into_iter()
                            .map(|(id, l)| (id as i32, l))
                            .collect()
                    } else {
                        Vec::new()
                    };
                    lp.push(TokenLogprob {
                        token: next,
                        logprob: log_softmax_at(&lg, next as usize),
                        top,
                    });
                }
                next
            };
            if stop.contains(&next) {
                return self.tail_logits(screened_tail, last_raw);
            }
            out.push(next);
            // Forward every accepted token, including the last, so the
            // state (SSM/conv/PLE/KV) matches `fed` for the next turn.
            if screen_ok {
                screened = Some(self.forward_token_screened(next)?);
                screened_tail = true;
            } else {
                logits = self.forward_token(next)?;
                last_raw = logits.clone();
                screened_tail = false;
            }
        }
        self.tail_logits(screened_tail, last_raw)
    }

    /// T-034: the turn's raw logits, for the next turn's seed. When the
    /// last forward was screened, regenerate them from the resident
    /// head-mixer output (full-head GEMV — bit-identical to the unscreened
    /// path's logits for the same token); otherwise the already-computed
    /// raw logits.
    fn tail_logits(&mut self, screened_tail: bool, last_raw: Vec<f32>) -> Result<Vec<f32>> {
        if screened_tail {
            self.fwd.regenerate_head_logits()
        } else {
            Ok(last_raw)
        }
    }
}

/// Stateful multi-turn chat over a [`Qwen4Engine`].
///
/// Incremental, like the Qwen3 session: [`Qwen4Forward::forward_token`]
/// advances the recurrent state (SSM/conv/PLE/KV) one position at a time,
/// so the state left by a previous turn can simply continue at the next
/// position. Each turn re-renders and re-encodes the whole conversation
/// (cheap), then forwards only the suffix that is new relative to the
/// cached token stream `fed` — the previous turn's prompt plus every
/// generated token, all forwarded into the state. If the re-encoding
/// diverges from `fed` (template or BPE-seam effects), the state is reset
/// and the whole conversation is re-prefilled from position 0, which is
/// always correct.
pub struct Qwen4ChatSession {
    engine: Qwen4Engine,
    system: Option<String>,
    history: Vec<chat::Message>,
    /// Token ids currently resident in the recurrent state (positions
    /// `0..len`); invariant: `engine.state_len() == fed.len()` between turns.
    fed: Vec<i32>,
    /// Raw logits from forwarding the last token in `fed`; seeds the next
    /// turn when the new encoding adds no tokens.
    last_logits: Option<Vec<f32>>,
    /// Trunk `h_nextn` from the last forwarded token (MTP draft seed).
    last_h: Option<Vec<f32>>,
    /// MTP draft KV cache, seeded per forwarded token when
    /// `TEZLLM_QWEN4_MTP=1` (greedy only). `None` when MTP is off, so the
    /// plain path never pays for it.
    draft: Option<crate::qwen4::NextnState>,
}

impl Qwen4ChatSession {
    pub fn new(engine: Qwen4Engine, system: Option<&str>) -> Self {
        Self {
            engine,
            system: system.map(str::to_owned),
            history: Vec::new(),
            fed: Vec::new(),
            last_logits: None,
            last_h: None,
            draft: None,
        }
    }

    pub fn engine(&self) -> &Qwen4Engine {
        &self.engine
    }

    pub fn history(&self) -> &[chat::Message] {
        &self.history
    }

    /// Forget the conversation and the cached token stream. The state is
    /// reset on the next turn (its prefix is 0 against the cleared `fed`).
    pub fn reset(&mut self) {
        self.history.clear();
        self.fed.clear();
        self.last_logits = None;
        self.last_h = None;
        self.draft = None;
    }

    /// Append a user message and generate the assistant reply.
    pub fn send(&mut self, user: &str, params: &GenParams) -> Result<ChatReply> {
        self.history.push(chat::Message::user(user));
        self.turn(params)
    }

    /// Generate the next assistant turn from the current history.
    pub fn turn(&mut self, params: &GenParams) -> Result<ChatReply> {
        let text = chat::render_auto(
            self.engine.tokenizer.chat_template(),
            self.system.as_deref(),
            &self.history,
        )?;
        let all = self.engine.tokenizer.encode(&text)?;
        if all.is_empty() {
            return Err(CoreError::EmptyPrompt);
        }
        // Longest common prefix with the cached token stream.
        let mut prefix = 0;
        while prefix < self.fed.len() && prefix < all.len() && self.fed[prefix] == all[prefix] {
            prefix += 1;
        }
        if std::env::var("TEZLLM_CHAT_DEBUG").is_ok() {
            let show = |ids: &[i32]| -> Vec<String> {
                ids.iter()
                    .map(|&id| {
                        self.engine
                            .tokenizer
                            .token_to_string(id)
                            .map(str::to_owned)
                            .unwrap_or_else(|| format!("<{id}>"))
                    })
                    .collect()
            };
            eprintln!(
                "[chat] fed={} all={} common_prefix={} fed_at_prefix={:?} all_at_prefix={:?}",
                self.fed.len(),
                all.len(),
                prefix,
                show(&self.fed[prefix..prefix.saturating_add(8).min(self.fed.len())]),
                show(&all[prefix..prefix.saturating_add(8).min(all.len())]),
            );
        }
        // Divergence inside already-cached content: re-prefill from 0.
        if prefix < self.fed.len() {
            prefix = 0;
        }
        if prefix == 0 {
            // Fresh sequence: reset host + device recurrent state. The
            // device SSM reset also happens on the pos-0 forward, but the
            // host state (SSM/conv/PLE) must be cleared here.
            self.engine.reset_state();
            self.last_logits = None;
            self.last_h = None;
            self.draft = None;
        } else {
            debug_assert_eq!(self.engine.state_len(), prefix);
        }
        self.fed.truncate(prefix);

        // MTP engages only when greedy + flag + nextn loaded, and the
        // draft cache can be seeded: fresh from 0, or continued from a
        // previous MTP turn. Otherwise this turn decodes plainly.
        let mut use_mtp = self.engine.mtp_enabled(params)
            && (prefix == 0 || self.draft.is_some());
        if use_mtp && prefix == 0 {
            self.draft = Some(crate::qwen4::NextnState::new(
                &self.engine.config,
                self.engine.ctx_len(),
            ));
        }
        // Forward only the new tokens, keeping the last one's logits
        // (and, under MTP, its h_nextn + one draft seed per token).
        let t_prefill = Instant::now();
        let mut logits: Option<Vec<f32>> = None;
        let mut new_h: Option<Vec<f32>> = None;
        let suffix = &all[prefix..];
        if self.engine.prefill_batch_enabled() && suffix.len() > 1 {
            // Batched suffix prefill (flag-gated); draft seeding stays
            // per-token, in position order, from each batched h_nextn.
            let results = self.engine.prefill_batch(suffix)?;
            for (i, ((l, h), &tok)) in results.into_iter().zip(suffix.iter()).enumerate() {
                if use_mtp {
                    if let Some(draft) = self.draft.as_mut() {
                        let mut dump = DumpSink::new();
                        self.engine
                            .fwd
                            .forward_nextn(tok as usize, &h, draft, prefix + i, &mut dump)?;
                    }
                    logits = Some(l);
                    new_h = Some(h);
                } else {
                    logits = Some(l);
                }
            }
        } else {
            for (i, &tok) in suffix.iter().enumerate() {
                if use_mtp {
                    let (l, h) = self.engine.forward_token_h(tok)?;
                    if let Some(draft) = self.draft.as_mut() {
                        let mut dump = DumpSink::new();
                        self.engine
                            .fwd
                            .forward_nextn(tok as usize, &h, draft, prefix + i, &mut dump)?;
                    }
                    logits = Some(l);
                    new_h = Some(h);
                } else {
                    logits = Some(self.engine.forward_token(tok)?);
                }
            }
        }
        let prefill_secs = t_prefill.elapsed().as_secs_f64();
        let prefill_tokens = all.len().saturating_sub(prefix);
        self.fed.extend_from_slice(&all[prefix..]);
        // No new tokens (the encoding is fully cached): reuse the logits
        // from the last forwarded token instead of re-forwarding it — the
        // recurrent state is not idempotent, so a duplicate forward would
        // advance it twice.
        let (logits, last_h) = match (logits, new_h) {
            (Some(l), h) => (l, h),
            (None, _) => match (self.last_logits.take(), self.last_h.take()) {
                (Some(l), h) => (l, h),
                (None, _) => {
                    // Should not happen (prefix == 0 forwards everything);
                    // fall back to a full re-prefill.
                    self.engine.reset_state();
                    self.fed.clear();
                    let mut l = Vec::new();
                    for &tok in &all {
                        l = self.engine.forward_token(tok)?;
                    }
                    self.fed.extend_from_slice(&all);
                    (l, None)
                }
            },
        };
        // MTP needs the last token's h_nextn seed; without one, decode
        // plainly (the draft cache stays for a later turn if seeded).
        use_mtp &= last_h.is_some() && self.draft.is_some();

        let stop = stop_token_ids(&self.engine.tokenizer);
        let mut out: Vec<i32> = Vec::new();
        let mut lp: Vec<TokenLogprob> = Vec::new();
        let t_decode = Instant::now();
        if use_mtp {
            let last_token = *all.last().unwrap();
            let draft = self.draft.as_mut().unwrap();
            let (l, h) = self.engine.mtp_decode(
                params,
                &all,
                &stop,
                draft,
                last_token,
                logits,
                last_h.unwrap(),
                &mut out,
                &mut |_| true,
            )?;
            self.last_logits = Some(l);
            self.last_h = Some(h);
        } else if self.engine.lookup_enabled(params) {
            self.last_logits = Some(
                self.engine
                    .lookup_decode(params, &all, &stop, logits, &mut out, &mut |_| true)?,
            );
            self.last_h = None;
        } else {
            self.last_logits = Some(
                self.engine
                    .decode_until_stop(logits, params, &all, &stop, &mut out, &mut lp)?,
            );
            self.last_h = None;
        }
        let decode_secs = t_decode.elapsed().as_secs_f64();
        self.fed.extend_from_slice(&out);

        // Split the reply at `</think>`: the generation prompt opens a
        // `<think>` block, so text before `</think>` is reasoning and text
        // after it is the visible answer. Keeping the split lets the next
        // turn's re-render reproduce the exact tokens fed (prefix match),
        // instead of inserting a `</think>` the model never generated —
        // which would force a full re-prefill every turn.
        let reply_text = self.engine.tokenizer.decode(&out);
        let think_end = think_end_id(&self.engine.tokenizer);
        let msg = match think_end.and_then(|id| out.iter().position(|&t| t == id)) {
            Some(i) => chat::Message::assistant_with_reasoning(
                self.engine.tokenizer.decode(&out[i + 1..]),
                self.engine.tokenizer.decode(&out[..i]),
            ),
            // No `</think>` yet (truncated inside the think block, or the
            // model answered without one): everything is reasoning so far.
            None => chat::Message::assistant_with_reasoning(String::new(), reply_text.clone()),
        };
        self.history.push(msg);
        Ok(ChatReply {
            text: reply_text,
            n_tokens: out.len(),
            stats: GenStats {
                prompt_tokens: prefill_tokens,
                prefill_secs,
                completion_tokens: out.len(),
                decode_secs,
            },
        })
    }
}

/// The `</think>` token id, looked up by name (ids differ across exports).
fn think_end_id(tokenizer: &Tokenizer) -> Option<i32> {
    let mut s = String::with_capacity(8);
    s.push('<');
    s.push('/');
    s.push_str("think");
    s.push('>');
    (0..tokenizer.n_vocab() as i32).find(|&id| tokenizer.token_to_string(id) == Some(s.as_str()))
}

/// Stop token ids for Qwen4 chat generation: the model's EOS plus the
/// `< |im_start|>` / `< |im_end|>` control tokens when present in the vocab
/// (their ids differ from Qwen3's, so they are looked up by name).
fn stop_token_ids(tokenizer: &Tokenizer) -> Vec<i32> {
    let mut v: Vec<i32> = Vec::new();
    if let Some(eos) = tokenizer.eos() {
        v.push(eos);
    }
    // Build the control-token strings programmatically (see chat.rs).
    let ctl = |name: &str| {
        let mut s = String::with_capacity(name.len() + 4);
        s.push('<');
        s.push('|');
        s.push_str(name);
        s.push('|');
        s.push('>');
        s
    };
    for name in ["im_start", "im_end"] {
        let want = ctl(name);
        for id in 0..tokenizer.n_vocab() as i32 {
            if tokenizer.token_to_string(id) == Some(want.as_str()) {
                if !v.contains(&id) {
                    v.push(id);
                }
                break;
            }
        }
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "needs the Qwen4 GGUF parts in models/ and a GPU; run with --ignored"]
    fn qwen4_engine_greedy_smoke() {
        let root = env!("CARGO_MANIFEST_DIR");
        let root = std::path::Path::new(root)
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let p1 = root.join("models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
        let p2 = root.join("models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf");
        if !p1.exists() || !p2.exists() {
            eprintln!("skipping: Qwen4 model parts not present");
            return;
        }
        let mut engine = Qwen4Engine::load(&[p1, p2], 256).expect("load gpu");
        let prompt = engine
            .tokenizer
            .encode("The capital of France is")
            .expect("encode");
        let params = GenParams {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            seed: 0x5EED,
            max_tokens: 8,
            ..Default::default()
        };
        let out = engine.generate(&prompt, &params, &[]).expect("generate");
        let text = engine.tokenizer.decode(&out.tokens);
        assert!(
            text.contains("Paris"),
            "expected 'Paris' in continuation, got {text:?}"
        );
    }

    #[test]
    #[ignore = "needs the Qwen4 GGUF parts in models/ and a GPU; run with --ignored"]
    fn qwen4_chat_incremental_two_turns() {
        let root = env!("CARGO_MANIFEST_DIR");
        let root = std::path::Path::new(root)
            .ancestors()
            .nth(2)
            .expect("workspace root")
            .to_path_buf();
        let p1 = root.join("models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf");
        let p2 = root.join("models/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf");
        if !p1.exists() || !p2.exists() {
            eprintln!("skipping: Qwen4 model parts not present");
            return;
        }
        let engine = Qwen4Engine::load(&[p1, p2], 512).expect("load gpu");
        let mut session = Qwen4ChatSession::new(engine, None);
        let params = GenParams {
            temperature: 0.0,
            top_k: 1,
            top_p: 1.0,
            seed: 0x5EED,
            max_tokens: 32,
            ..Default::default()
        };
        let r1 = session
            .send("What is the capital of France?", &params)
            .expect("turn 1");
        assert!(
            r1.text.contains("Paris"),
            "turn 1 should mention Paris, got {:?}",
            r1.text
        );
        // Second turn reuses the recurrent state: only the new suffix is
        // forwarded (prompt_tokens << full conversation length).
        let r2 = session
            .send("And what is the capital of Germany?", &params)
            .expect("turn 2");
        assert!(
            r2.text.contains("Berlin"),
            "turn 2 should mention Berlin, got {:?}",
            r2.text
        );
        assert!(
            r2.stats.prompt_tokens < r1.stats.prompt_tokens + r1.n_tokens + 32,
            "turn 2 should prefill only the new suffix: {:?}",
            r2.stats
        );
    }
}