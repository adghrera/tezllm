//! Next-token sampling: greedy, temperature, top-k, top-p (nucleus).
//!
//! Uses a deterministic splitmix64 PRNG so runs are reproducible for a fixed
//! seed. No external RNG dependency.

#[derive(Debug, Clone)]
pub struct GenParams {
    /// `<= 0` (or `< 1e-6`) means greedy.
    pub temperature: f32,
    /// Keep at most this many logits (clamped to `[1, vocab]`).
    pub top_k: usize,
    /// Nucleus threshold in `(0, 1]`. `1.0` disables top-p.
    pub top_p: f32,
    /// Min-p threshold in `[0, 1]`: drop tokens with prob < `min_p * p_max`
    /// (vLLM/llama.cpp extension). `0.0` disables.
    pub min_p: f32,
    /// Collect per-token log-probabilities during generation (OpenAI
    /// `logprobs`). Off by default; the engine records them in
    /// [`crate::GenOutput::token_logprobs`].
    pub logprobs: bool,
    /// Also record the top-N candidates per token (OpenAI `top_logprobs`,
    /// 0-20; implies [`Self::logprobs`]). `0` disables.
    pub top_logprobs: usize,
    /// Additive per-token logit biases (OpenAI `logit_bias`), applied after
    /// penalties and before sampling. Empty disables.
    pub logit_bias: Vec<(i32, f32)>,
    /// llama.cpp-style repetition penalty (multiplicative on the logit):
    /// `logit > 0 → logit / rp`, `logit < 0 → logit * rp`. `1.0` disables.
    pub repetition_penalty: f32,
    /// OpenAI frequency penalty (additive, scaled by the token's count in the
    /// context): `logit -= fp * count`. `0.0` disables.
    pub frequency_penalty: f32,
    /// OpenAI presence penalty (additive, flat per distinct token):
    /// `logit -= pp`. `0.0` disables.
    pub presence_penalty: f32,
    pub seed: u64,
    pub max_tokens: usize,
}

impl Default for GenParams {
    fn default() -> Self {
        Self {
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            logprobs: false,
            top_logprobs: 0,
            logit_bias: Vec::new(),
            repetition_penalty: 1.0,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            seed: 0x5eed,
            max_tokens: 256,
        }
    }
}

pub struct Sampler {
    state: u64,
}

impl Sampler {
    pub fn new(seed: u64) -> Self {
        // Avoid a zero state (splitmix64 would still work, but start nonzero).
        Self { state: seed.wrapping_add(1) }
    }

    /// Uniform f32 in `[0, 1)`.
    fn next_f32(&mut self) -> f32 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        (z >> 40) as f32 / ((1u64 << 24) as f32)
    }

    /// Sample the next token id from `logits`.
    pub fn sample(&mut self, logits: &[f32], p: &GenParams) -> i32 {
        debug_assert!(!logits.is_empty());
        let n = logits.len();

        // Greedy.
        if p.temperature < 1e-6 {
            let mut best = 0usize;
            let mut bestv = f32::NEG_INFINITY;
            for (i, &v) in logits.iter().enumerate() {
                if v > bestv {
                    bestv = v;
                    best = i;
                }
            }
            return best as i32;
        }

        let k = p.top_k.clamp(1, n);

        // (scaled_logit, token_id) pairs — ids travel with their logit.
        // NaN logits (a kernel glitch upstream) are demoted to -inf so a
        // bad forward degrades the sample instead of panicking.
        let mut pairs: Vec<(f32, usize)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (if v.is_nan() { f32::NEG_INFINITY } else { v } / p.temperature, i))
            .collect();

        // Keep the top-k by scaled logit (partial selection, descending).
        if k < n {
            pairs.select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0));
            pairs.truncate(k);
        }

        // Softmax over the surviving logits.
        let maxv = pairs.iter().map(|&(v, _)| v).fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        let mut exps: Vec<f32> = Vec::with_capacity(pairs.len());
        for &(v, _) in &pairs {
            let e = (v - maxv).exp();
            exps.push(e);
            sum += e;
        }
        let mut probs: Vec<(usize, f32)> = pairs
            .iter()
            .zip(exps.iter())
            .map(|(&(_, id), &e)| (id, e / sum))
            .collect();

        // Min-p (vLLM/llama.cpp extension): drop tokens whose probability is
        // below `min_p * p_max`, then renormalize. Applied after top-k, before
        // top-p.
        if p.min_p > 0.0 {
            let min_p = p.min_p.clamp(0.0, 1.0);
            let p_max = probs.iter().map(|&(_, pr)| pr).fold(0.0f32, f32::max);
            let threshold = min_p * p_max;
            probs.retain(|&(_, pr)| pr >= threshold);
            let tot: f32 = probs.iter().map(|&(_, pr)| pr).sum();
            for &mut (_, ref mut pr) in &mut probs {
                *pr /= tot;
            }
        }

        // Top-p (nucleus): keep the smallest set whose cumulative prob >= top_p.
        if p.top_p < 1.0 {
            probs.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut cum = 0.0f32;
            let mut keep: Vec<(usize, f32)> = Vec::with_capacity(probs.len());
            for &(id, pr) in &probs {
                cum += pr;
                keep.push((id, pr));
                if cum >= p.top_p {
                    break;
                }
            }
            let tot: f32 = keep.iter().map(|&(_, pr)| pr).sum();
            probs = keep.into_iter().map(|(id, pr)| (id, pr / tot)).collect();
        }

        // Sample from the (renormalized) distribution.
        let u = self.next_f32();
        let mut cum = 0.0f32;
        for &(id, pr) in &probs {
            cum += pr;
            if u <= cum {
                return id as i32;
            }
        }
        probs.last().map(|&(id, _)| id as i32).unwrap_or(0)
    }
}

/// Apply repetition / frequency / presence penalties to `logits` in place,
/// before sampling. All three are no-ops at their default values, so the
/// fast path is a single comparison chain.
///
/// Semantics (matching the tools clients come from):
/// - `repetition_penalty` (llama.cpp extension): *multiplicative*, applied
///   once per distinct token in the full context (prompt + generated):
///   `l > 0 → l / rp`, `l < 0 → l * rp`. `1.0` disables it.
/// - `frequency_penalty` (OpenAI): *additive*, scaled by the token's count
///   in the generated tokens: `l -= fp * count`. `0.0` disables it.
/// - `presence_penalty` (OpenAI): *additive*, flat per distinct generated
///   token: `l -= pp`. `0.0` disables it.
///
/// `prompt` is the prompt token ids, `generated` the tokens produced so far
/// (both may be empty). Token ids outside `[0, logits.len())` are ignored.
pub fn apply_penalties(logits: &mut [f32], p: &GenParams, prompt: &[i32], generated: &[i32]) {
    let rp = p.repetition_penalty;
    let fp = p.frequency_penalty;
    let pp = p.presence_penalty;
    if rp == 1.0 && fp == 0.0 && pp == 0.0 {
        return; // no penalties configured
    }

    // Repetition penalty: multiplicative, once per distinct context token.
    if rp != 1.0 {
        let mut seen = std::collections::HashSet::new();
        for &id in prompt.iter().chain(generated.iter()) {
            if id >= 0 && seen.insert(id) {
                if let Some(slot) = logits.get_mut(id as usize) {
                    *slot = if *slot > 0.0 { *slot / rp } else { *slot * rp };
                }
            }
        }
    }

    // Frequency + presence penalties: over generated tokens only (OpenAI).
    if fp != 0.0 || pp != 0.0 {
        let mut counts: std::collections::HashMap<i32, u32> = std::collections::HashMap::new();
        for &id in generated {
            if id >= 0 {
                *counts.entry(id).or_insert(0) += 1;
            }
        }
        for (&id, &count) in &counts {
            if let Some(slot) = logits.get_mut(id as usize) {
                if fp != 0.0 {
                    *slot -= fp * count as f32;
                }
                if pp != 0.0 {
                    *slot -= pp;
                }
            }
        }
    }
}

/// Add a per-token bias to `logits` in place (OpenAI `logit_bias`):
/// `logits[id] += bias`, applied after penalties and before sampling (so it
/// affects greedy decoding too). Out-of-range ids are ignored. An empty
/// slice is a no-op.
pub fn apply_logit_bias(logits: &mut [f32], bias: &[(i32, f32)]) {
    for &(id, b) in bias {
        if id >= 0 {
            if let Some(slot) = logits.get_mut(id as usize) {
                *slot += b;
            }
        }
    }
}

/// Log-probability info for one generated token.
///
/// `logprob` is the log-probability the sampler actually used (i.e. after any
/// repetition/frequency/presence penalties, temperature, top-k/min-p/top-p
/// filtering). `top` lists the N highest-probability candidates (id, logprob),
/// descending; it is empty unless `top_logprobs` was requested.
#[derive(Debug, Clone)]
pub struct TokenLogprob {
    pub token: i32,
    pub logprob: f32,
    pub top: Vec<(i32, f32)>,
}

/// Log-probability of `id` under the softmax of `logits` (computed stably).
pub fn log_softmax_at(logits: &[f32], id: usize) -> f32 {
    let maxv = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|&v| (v - maxv).exp()).sum();
    (logits[id] - maxv) - sum.ln()
}

/// The `n` highest-logit token ids with their log-probabilities under the
/// softmax of `logits`, descending by logit. `n` is clamped to `[1, len]` and
/// to OpenAI's documented maximum of 20.
pub fn top_logprobs(logits: &[f32], n: usize) -> Vec<(usize, f32)> {
    let n = n.clamp(1, logits.len().min(20));
    // Partial selection of the top-n by logit (softmax is monotone, so the
    // top-n by logit is also the top-n by log-probability).
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.select_nth_unstable_by(n - 1, |&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    idx.truncate(n);
    idx.sort_by(|&a, &b| logits[b].partial_cmp(&logits[a]).unwrap());
    idx.into_iter().map(|i| (i, log_softmax_at(logits, i))).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_picks_argmax() {
        let mut s = Sampler::new(1);
        let logits = vec![0.1, 5.0, 2.0, 0.3];
        let p = GenParams { temperature: 0.0, ..Default::default() };
        assert_eq!(s.sample(&logits, &p), 1);
    }

    #[test]
    fn top_k_1_is_greedy() {
        let mut s = Sampler::new(2);
        let logits = vec![0.1, 5.0, 2.0, 0.3];
        let p = GenParams { temperature: 1.0, top_k: 1, top_p: 1.0, ..Default::default() };
        for _ in 0..10 {
            assert_eq!(s.sample(&logits, &p), 1);
        }
    }

    #[test]
    fn distribution_is_respected() {
        // With a huge temperature the distribution is near-uniform; over many
        // samples every token should appear at least once.
        let mut s = Sampler::new(3);
        let logits = vec![0.0, 0.0, 0.0, 0.0];
        let p = GenParams { temperature: 1e6, top_k: 4, top_p: 1.0, ..Default::default() };
        let mut seen = [false; 4];
        for _ in 0..200 {
            let t = s.sample(&logits, &p);
            assert!((0..4).contains(&t));
            seen[t as usize] = true;
        }
        assert!(seen.iter().all(|&x| x), "not all tokens sampled");
    }

    #[test]
    fn top_p_filters_low_prob() {
        // One dominant token: top_p=0.5 should always pick it.
        let mut s = Sampler::new(4);
        let logits = vec![10.0, 0.0, 0.0, 0.0];
        let p = GenParams { temperature: 1.0, top_k: 4, top_p: 0.5, ..Default::default() };
        for _ in 0..20 {
            assert_eq!(s.sample(&logits, &p), 0);
        }
    }

    #[test]
    fn top_k_keeps_highest_ids() {
        // Logits where the true top-3 are ids {4, 1, 3}. With top_k=3 and a hot
        // temperature, only those ids may ever be sampled.
        let mut logits = vec![0.0f32; 8];
        logits[4] = 9.0;
        logits[1] = 8.0;
        logits[3] = 7.0;
        let mut s = Sampler::new(5);
        let p = GenParams { temperature: 1.0, top_k: 3, top_p: 1.0, ..Default::default() };
        for _ in 0..100 {
            let t = s.sample(&logits, &p);
            assert!(matches!(t, 1 | 3 | 4), "sampled id {t} outside top-k");
        }
    }

    #[test]
    fn min_p_zero_is_noop_and_one_is_argmax() {
        // min_p=0: nothing filtered.
        let mut logits = vec![0.0f32; 4];
        logits[0] = 10.0;
        logits[1] = 9.5;
        let mut s = Sampler::new(11);
        let p = GenParams { temperature: 1.0, top_k: 4, top_p: 1.0, min_p: 0.0, ..Default::default() };
        // With min_p=0 every token stays eligible; over many draws the
        // near-top tokens appear (sanity: sampling still works).
        let mut seen = [false; 4];
        for _ in 0..200 {
            seen[s.sample(&logits, &p) as usize] = true;
        }
        assert!(seen[0] && seen[1]);

        // min_p=1: only the argmax survives (p_max itself).
        let p1 = GenParams {
            temperature: 1.0,
            top_k: 4,
            top_p: 1.0,
            min_p: 1.0,
            ..Default::default()
        };
        for _ in 0..20 {
            assert_eq!(s.sample(&logits, &p1), 0);
        }
    }

    #[test]
    fn min_p_drops_tail_tokens() {
        // Logits [10, 9.5, 0, 0] at temp 1: p_max ~ e^10 dominates; tokens 2/3
        // have prob << min_p * p_max for min_p=0.5, so they must never be
        // sampled, while 0/1 remain eligible.
        let mut logits = vec![0.0f32; 4];
        logits[0] = 10.0;
        logits[1] = 9.5;
        let mut s = Sampler::new(12);
        let p = GenParams {
            temperature: 1.0,
            top_k: 4,
            top_p: 1.0,
            min_p: 0.5,
            ..Default::default()
        };
        for _ in 0..100 {
            let t = s.sample(&logits, &p);
            assert!(matches!(t, 0 | 1), "sampled id {t} below min-p threshold");
        }
    }

    #[test]
    fn penalties_default_is_noop() {
        let mut logits = vec![1.0f32, -2.0, 3.0];
        let before = logits.clone();
        let p = GenParams::default();
        apply_penalties(&mut logits, &p, &[0, 1], &[2]);
        assert_eq!(logits, before);
    }

    #[test]
    fn repetition_penalty_is_multiplicative_per_distinct_token() {
        // rp=2: positive logits halved, negative doubled; prompt and generated
        // both count; a repeated id is only penalized once.
        let mut logits = vec![4.0f32, -4.0, 8.0];
        let p = GenParams { repetition_penalty: 2.0, ..Default::default() };
        apply_penalties(&mut logits, &p, &[0, 0], &[1]);
        assert_eq!(logits[0], 2.0); // 4 / 2 (id 0 appeared twice, penalized once)
        assert_eq!(logits[1], -8.0); // -4 * 2
        assert_eq!(logits[2], 8.0); // untouched
    }

    #[test]
    fn frequency_penalty_scales_by_count() {
        // fp=0.5, id 1 generated twice => -1.0; id 2 once => -0.5.
        let mut logits = vec![0.0f32, 0.0, 0.0, 0.0];
        let p = GenParams { frequency_penalty: 0.5, ..Default::default() };
        apply_penalties(&mut logits, &p, &[3], &[1, 1, 2]);
        assert_eq!(logits[1], -1.0);
        assert_eq!(logits[2], -0.5);
        assert_eq!(logits[0], 0.0);
        assert_eq!(logits[3], 0.0); // prompt tokens do not count for frequency
    }

    #[test]
    fn presence_penalty_is_flat_per_token() {
        let mut logits = vec![0.0f32, 0.0];
        let p = GenParams { presence_penalty: 1.5, ..Default::default() };
        apply_penalties(&mut logits, &p, &[], &[1, 1, 1]);
        assert_eq!(logits[1], -1.5); // flat, not scaled by count
        assert_eq!(logits[0], 0.0);
    }

    #[test]
    fn penalties_combine_and_ignore_out_of_range_ids() {
        let mut logits = vec![2.0f32, -2.0];
        let p = GenParams {
            repetition_penalty: 2.0,
            frequency_penalty: 0.5,
            presence_penalty: 0.5,
            ..Default::default()
        };
        // id 5 is out of range for a 2-element logits vector: ignored.
        apply_penalties(&mut logits, &p, &[5], &[1, 5]);
        assert_eq!(logits[0], 2.0); // untouched
        assert_eq!(logits[1], -2.0 * 2.0 - 0.5 - 0.5); // rp, then fp*1, then pp
    }

    #[test]
    fn logit_bias_is_additive_and_range_guarded() {
        let mut logits = vec![1.0f32, -2.0, 3.0];
        apply_logit_bias(&mut logits, &[(0, 10.0), (2, -5.0), (7, 1.0), (-1, 1.0)]);
        assert_eq!(logits[0], 11.0);
        assert_eq!(logits[2], -2.0);
        // id 7 out of range and id -1 negative: both ignored, no panic.
        assert_eq!(logits.len(), 3);
        // Empty bias is a no-op.
        let before = logits.clone();
        apply_logit_bias(&mut logits, &[]);
        assert_eq!(logits, before);
    }

    #[test]
    fn log_softmax_at_is_stable_and_normalized() {
        // Large logits: the naive exp would overflow; the stable form must not.
        let logits = vec![1000.0f32, 999.0, 998.0];
        let lp0 = log_softmax_at(&logits, 0);
        let lp1 = log_softmax_at(&logits, 1);
        // The highest logit must have the highest log-probability, and the
        // gaps must match the logit gaps exactly (softmax is shift-invariant).
        assert!(lp0 > lp1);
        assert!((lp0 - lp1 - 1.0).abs() < 1e-4, "gap {lp0} - {lp1} != 1.0");
        // All logprobs must sum (in probability) to 1.
        let tot: f32 = (0..3).map(|i| log_softmax_at(&logits, i).exp()).sum();
        assert!((tot - 1.0).abs() < 1e-5, "sum of probs {tot}");
    }

    #[test]
    fn top_logprobs_orders_and_caps() {
        let mut logits = vec![0.0f32; 30];
        logits[7] = 5.0;
        logits[3] = 4.0;
        logits[11] = 3.0;
        let top = top_logprobs(&logits, 3);
        assert_eq!(top.len(), 3);
        assert_eq!(top[0].0, 7);
        assert_eq!(top[1].0, 3);
        assert_eq!(top[2].0, 11);
        assert!(top[0].1 > top[1].1 && top[1].1 > top[2].1);
        // n is capped at 20 (OpenAI maximum) and at the vocab size.
        assert_eq!(top_logprobs(&logits, 100).len(), 20);
        assert_eq!(top_logprobs(&logits[..4], 10).len(), 4);
        // n=0 clamps to 1.
        assert_eq!(top_logprobs(&logits, 0).len(), 1);
    }
}