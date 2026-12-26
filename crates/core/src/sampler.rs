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
    pub seed: u64,
    pub max_tokens: usize,
}

impl Default for GenParams {
    fn default() -> Self {
        Self { temperature: 0.6, top_k: 20, top_p: 0.95, seed: 0x5eed, max_tokens: 256 }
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
        let mut pairs: Vec<(f32, usize)> =
            logits.iter().enumerate().map(|(i, &v)| (v / p.temperature, i)).collect();

        // Keep the top-k by scaled logit (partial selection, descending).
        if k < n {
            pairs.select_nth_unstable_by(k - 1, |a, b| b.0.partial_cmp(&a.0).unwrap());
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

        // Top-p (nucleus): keep the smallest set whose cumulative prob >= top_p.
        if p.top_p < 1.0 {
            probs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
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
}