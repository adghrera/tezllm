//! Qwen4-35B (`qwen4exp`) engine: the CLI-facing generation loop over the
//! hybrid [`Qwen4Forward`] (GEMVs on the GPU, the rest on the host).
//!
//! This mirrors [`crate::Engine`] for the Qwen3 architecture, but the Qwen4
//! forward pass carries recurrent state (SSM state, conv histories, PLE
//! token window) that only advances forward, so [`Qwen4Engine::generate`]
//! resets the state and re-prefills from position 0 on every call — exactly
//! what the `q4_*` examples do. Chat turns therefore re-render and
//! re-prefill the whole conversation; correct, at the cost of prefill work
//! on later turns.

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

    /// Drop all recurrent / cache state, back to position 0.
    fn reset_state(&mut self) {
        self.state = Qwen4State::new(&self.config, self.ctx_len, self.n_trunk);
    }

    /// Run one token through the model, returning the next-token logits.
    fn forward_token(&mut self, token: i32) -> Result<Vec<f32>> {
        if self.state.n_tok >= self.ctx_len {
            return Err(CoreError::CtxOverflow {
                pos: self.state.n_tok,
                max: self.ctx_len,
            });
        }
        let mut dump = DumpSink::new();
        self.fwd.forward_token(token as usize, &mut self.state, &mut dump)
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
        self.reset_state();
        let t_prefill = Instant::now();
        let mut logits = Vec::new();
        for &tok in prompt {
            logits = self.forward_token(tok)?;
        }
        let prefill_secs = t_prefill.elapsed().as_secs_f64();

        let mut out: Vec<i32> = Vec::new();
        let mut lp: Vec<TokenLogprob> = Vec::new();
        let want_lp = params.logprobs || params.top_logprobs > 0;
        let t_decode = Instant::now();
        let mut sampler = Sampler::new(params.seed);
        while out.len() < params.max_tokens {
            apply_penalties(&mut logits, params, prompt, &out);
            apply_logit_bias(&mut logits, &params.logit_bias);
            let next = sampler.sample(&logits, params);
            if stop.contains(&next) {
                break;
            }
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
            out.push(next);
            if !on_token(next) {
                break;
            }
            if out.len() < params.max_tokens {
                logits = self.forward_token(next)?;
            }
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
}

/// Stateful multi-turn chat over a [`Qwen4Engine`].
///
/// Unlike the Qwen3 session, there is no incremental KV-cache reuse: the
/// Qwen4 state is recurrent, so each turn re-renders the whole conversation
/// and [`Qwen4Engine::generate`] re-prefills it from position 0.
pub struct Qwen4ChatSession {
    engine: Qwen4Engine,
    system: Option<String>,
    history: Vec<chat::Message>,
}

impl Qwen4ChatSession {
    pub fn new(engine: Qwen4Engine, system: Option<&str>) -> Self {
        Self {
            engine,
            system: system.map(str::to_owned),
            history: Vec::new(),
        }
    }

    pub fn engine(&self) -> &Qwen4Engine {
        &self.engine
    }

    pub fn history(&self) -> &[chat::Message] {
        &self.history
    }

    /// Forget the conversation. State is reset on the next turn anyway.
    pub fn reset(&mut self) {
        self.history.clear();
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
        let stop = stop_token_ids(&self.engine.tokenizer);
        let out = self.engine.generate(&all, params, &stop)?;
        let reply_text = self.engine.tokenizer.decode(&out.tokens);
        self.history.push(chat::Message::assistant(reply_text.clone()));
        Ok(ChatReply {
            text: reply_text,
            n_tokens: out.tokens.len(),
            stats: out.stats,
        })
    }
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
}