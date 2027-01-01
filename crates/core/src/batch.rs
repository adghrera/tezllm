//! Decode-prioritised continuous-batching scheduler (T-042, phase 1).
//!
//! One shared backend (weights read once per batched forward), one
//! dense KV slot per concurrent sequence. Each step first advances
//! every *decoding* request by one token in a single
//! [`Backend::forward_multi`] call, then fills the remaining token
//! budget with prefill chunks of waiting requests (chunked prefill,
//! vLLM V1 shape). A request is "decoding" once its prompt is fully
//! computed; before that it is prefilling, one budget-sized chunk
//! per step. No page table, no radix tree.
//!
//! Phase 2 (single-snapshot prefix-KV restore): when
//! `TEZLLM_PREFIX_CACHE` is set, a completed prefill snapshots the
//! slot's KV for the full prompt; a later request whose prompt
//! starts with a cached token sequence restores the deepest such
//! snapshot and prefills only the suffix. The snapshot is exact
//! (byte-identical KV), so outputs match full prefill.
//!
//! Gated by `TEZLLM_BATCH` at load time (extra KV slots are only
//! allocated then); the single-stream `Engine` path is untouched.

use std::collections::HashMap;
use std::path::PathBuf;
use std::time::Instant;

use crate::backend::Backend;
use crate::config::Qwen3Config;
use crate::sampler::{apply_logit_bias, apply_penalties, GenParams, Sampler};
use crate::{GenStats, GenOutput, Result};
use tezllm_tokenizer::Tokenizer;
use std::sync::Arc;

pub struct BatchRequest {
    pub prompt: Vec<i32>,
    pub params: GenParams,
    pub stop: Vec<i32>,
}

#[derive(Clone)]
pub struct BatchOutcome {
    pub tokens: Vec<i32>,
    pub stats: GenStats,
    pub prefix_hit: usize,
}

struct ReqState {
    prompt: Vec<i32>,
    params: GenParams,
    stop: Vec<i32>,
    slot: usize,
    computed: usize,
    logits: Option<Vec<f32>>,
    sampler: Sampler,
    out: Vec<i32>,
    prefix_hit: usize,
    prefill_secs: f64,
    decode_secs: f64,
    decode_started: bool,
    done: bool,
}

pub struct BatchScheduler {
    backend: Box<dyn Backend>,
    config: Qwen3Config,
    pub tokenizer: Arc<Tokenizer>,
    budget: usize,
    prefix_cache: HashMap<u64, (Vec<i32>, Vec<u8>)>,
    prefix_enabled: bool,
    prefix_dir: Option<PathBuf>,
}

fn prefix_key(tokens: &[i32]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &t in tokens {
        h ^= (t as u64) + 0x9e3779b97f4a7c15 + (h << 6) + (h >> 2);
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

impl BatchScheduler {
    pub fn new(
        backend: Box<dyn Backend>,
        config: Qwen3Config,
        tokenizer: Arc<Tokenizer>,
        budget: usize,
    ) -> Self {
        Self {
            backend,
            config,
            tokenizer,
            budget: budget.max(1),
            prefix_cache: HashMap::new(),
            prefix_enabled: std::env::var("TEZLLM_PREFIX_CACHE").is_ok(),
            prefix_dir: std::env::var("TEZLLM_PREFIX_CACHE_DIR")
                .ok()
                .map(PathBuf::from),
        }
    }

    pub fn n_slots(&self) -> usize {
        self.backend.n_slots()
    }

    /// Deepest cached prefix shared with `prompt` (token-for-token
    /// common prefix of any cached snapshot, not just whole cached
    /// prompts). Returns (prefix_len, snapshot_bytes, src_len).
    fn find_prefix(&mut self, prompt: &[i32]) -> Option<(usize, Vec<u8>, usize)> {
        if !self.prefix_enabled || prompt.len() < 8 {
            return None;
        }
        let mut best: Option<(usize, Vec<u8>, usize)> = None;
        for (_key, (toks, data)) in self.prefix_cache.iter() {
            let common = toks.iter().zip(prompt.iter()).take_while(|(a, b)| a == b).count();
            if common >= 8 && common < prompt.len() {
                if best.as_ref().map_or(true, |(l, _, _)| common > *l) {
                    best = Some((common, data.clone(), toks.len()));
                }
            }
        }
        if let Some(b) = best {
            return Some(b);
        }
        if let Some(dir) = &self.prefix_dir {
            for len in (8..prompt.len()).rev() {
                let path = dir.join(format!("{:016x}.kv", prefix_key(&prompt[..len])));
                if let Ok(data) = std::fs::read(&path) {
                    self.prefix_cache.insert(prefix_key(&prompt[..len]), (prompt[..len].to_vec(), data.clone()));
                    return Some((len, data, len));
                }
            }
        }
        None
    }

    fn store_prefix(&mut self, slot: usize, tokens: &[i32]) {
        if !self.prefix_enabled || tokens.len() < 8 {
            return;
        }
        if let Ok(Some(data)) = self.backend.snapshot_kv(slot, tokens.len()) {
            // Keep only the largest few entries (RAM bound).
            if self.prefix_cache.len() >= 4 {
                self.prefix_cache.clear();
            }
            if let Some(dir) = &self.prefix_dir {
                let _ = std::fs::create_dir_all(dir);
                let _ = std::fs::write(dir.join(format!("{:016x}.kv", prefix_key(tokens))), &data);
            }
            self.prefix_cache.insert(prefix_key(tokens), (tokens.to_vec(), data));
        }
    }

    /// Run all requests to completion. `on_token(req_index, token)`
    /// is called per generated token; returning false ends that
    /// request early (like `generate_streamed`).
    pub fn run(
        &mut self,
        requests: Vec<BatchRequest>,
        on_token: &mut dyn FnMut(usize, i32) -> bool,
    ) -> Result<Vec<BatchOutcome>> {
        let n_slots = self.backend.n_slots();
        if requests.len() > n_slots {
            return Err(crate::CoreError::Config(format!(
                "batch: {} requests but only {n_slots} KV slots (raise TEZLLM_BATCH_SLOTS)",
                requests.len()
            )));
        }
        let mut states: Vec<ReqState> = requests
            .into_iter()
            .enumerate()
            .map(|(i, r)| {
                let sampler = Sampler::new(r.params.seed);
                ReqState {
                    prompt: r.prompt,
                    params: r.params,
                    stop: r.stop,
                    slot: i,
                    computed: 0,
                    logits: None,
                    sampler,
                    out: Vec::new(),
                    prefix_hit: 0,
                    prefill_secs: 0.0,
                    decode_secs: 0.0,
                    decode_started: false,
                    done: false,
                }
            })
            .collect();

        // Phase 0: prefix restore for each request (deepest exact match).
        for s in states.iter_mut() {
            if let Some((len, data, src_len)) = self.find_prefix(&s.prompt) {
                if self.backend.restore_kv_partial(s.slot, &data, len, src_len)? {
                    s.computed = len;
                    s.prefix_hit = len;
                }
            }
        }

        let mut outcomes: Vec<Option<BatchOutcome>> = Vec::new();
        outcomes.resize_with(states.len(), || None);

        while states.iter().any(|s| !s.done) {
            // 1. Decode-prioritised: advance every request that has
            //    pending logits (its prompt is fully computed).
            let decoding: Vec<usize> = states
                .iter()
                .enumerate()
                .filter(|(_, s)| !s.done && s.logits.is_some())
                .map(|(i, _)| i)
                .collect();
            if !decoding.is_empty() {
                // Sample one token per decoding request from its logits.
                let mut rows: Vec<(i32, usize, usize)> = Vec::with_capacity(decoding.len());
                let mut row_reqs: Vec<usize> = Vec::with_capacity(decoding.len());
                let mut finished: Vec<usize> = Vec::new();
                for &i in &decoding {
                    let s = &mut states[i];
                    if !s.decode_started {
                        s.decode_started = true;
                    }
                    let mut lg = s.logits.take().unwrap();
                    apply_penalties(&mut lg, &s.params, &s.prompt, &s.out);
                    apply_logit_bias(&mut lg, &s.params.logit_bias);
                    let next = s.sampler.sample(&lg, &s.params);
                    if s.stop.contains(&next) || s.out.len() >= s.params.max_tokens {
                        finished.push(i);
                        continue;
                    }
                    s.out.push(next);
                    if !on_token(i, next) {
                        finished.push(i);
                        continue;
                    }
                    if s.out.len() >= s.params.max_tokens {
                        finished.push(i);
                        continue;
                    }
                    rows.push((next, s.computed, s.slot));
                    row_reqs.push(i);
                }
                for i in finished {
                    states[i].done = true;
                    outcomes[i] = Some(self.finish(i, &mut states));
                }
                if !rows.is_empty() {
                    let t0 = Instant::now();
                    let next_logits = self.backend.forward_multi(&self.config, &rows)?;
                    let per = t0.elapsed().as_secs_f64() / rows.len().max(1) as f64;
                    for (i, lg) in row_reqs.into_iter().zip(next_logits.into_iter()) {
                        states[i].logits = Some(lg);
                        states[i].computed += 1;
                        states[i].decode_secs += per;
                    }
                }
                continue;
            }

            // 2. Prefill: fill the token budget with chunks of waiting
            //    requests (one chunk per request per step, in order).
            let mut remaining = self.budget;
            let mut any = false;
            for i in 0..states.len() {
                if remaining == 0 {
                    break;
                }
                if states[i].done || states[i].logits.is_some() {
                    continue;
                }
                // Lazy prefix restore: a sibling request may have
                // completed its prefill (and snapshot) since phase 0.
                if states[i].computed == 0 && states[i].prefix_hit == 0 {
                    let slot = states[i].slot;
                    let prompt = states[i].prompt.clone();
                    if let Some((len, data, src_len)) = self.find_prefix(&prompt) {
                        if self.backend.restore_kv_partial(slot, &data, len, src_len)? {
                            states[i].computed = len;
                            states[i].prefix_hit = len;
                        }
                    }
                }
                let s = &mut states[i];
                if s.computed >= s.prompt.len() {
                    continue;
                }
                let chunk = remaining.min(s.prompt.len() - s.computed).max(1);
                let start = s.computed;
                let end = start + chunk;
                let t0 = Instant::now();
                self.backend.set_slot(s.slot);
                let lg = self.backend.forward_batch(
                    &self.config,
                    &s.prompt[start..end],
                    start,
                    end == s.prompt.len(),
                )?;
                s.prefill_secs += t0.elapsed().as_secs_f64();
                s.computed = end;
                remaining -= chunk;
                any = true;
                if end == s.prompt.len() {
                    // Prompt complete: snapshot for future prefix hits,
                    // then enter decode with the final logits.
                    let slot = s.slot;
                    let prompt = s.prompt.clone();
                    let hit = s.prefix_hit;
                    drop(s);
                    self.store_prefix(slot, &prompt);
                    states[i].logits = lg;
                    states[i].prefix_hit = hit;
                }
            }
            if !any {
                break;
            }
        }

        for (i, o) in outcomes.iter_mut().enumerate() {
            if o.is_none() {
                *o = Some(self.finish(i, &mut states));
            }
        }
        Ok(outcomes.into_iter().map(|o| o.unwrap()).collect())
    }

    fn finish(&self, i: usize, states: &mut [ReqState]) -> BatchOutcome {
        let s = &states[i];
        BatchOutcome {
            tokens: s.out.clone(),
            stats: GenStats {
                prompt_tokens: s.prompt.len(),
                prefill_secs: s.prefill_secs,
                completion_tokens: s.out.len(),
                decode_secs: s.decode_secs,
            },
            prefix_hit: s.prefix_hit,
        }
    }
}

impl From<BatchOutcome> for GenOutput {
    fn from(o: BatchOutcome) -> Self {
        GenOutput {
            tokens: o.tokens,
            stats: o.stats,
            token_logprobs: None,
        }
    }
}