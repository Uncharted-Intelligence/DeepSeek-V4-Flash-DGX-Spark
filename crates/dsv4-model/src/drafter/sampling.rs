// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Fused Markov step reductions, seeded SplitMix64 sampling, mathematically lossless speculative
//! rejection sampling (with respect to evaluated target logits), metrics accounting, and logprob extraction.

use crate::{PromptLogprobEntry, TopLogprobEntry};
use dsv4_core::{EngineError, MetricsRegistry, Result};
use std::sync::atomic::Ordering;

/// Result of single-pass fused vocab reduction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarkovStepReduce {
    pub argmax_id: u32,
    pub max_logit: f32,
    pub logsumexp: f32,
    pub log_q_max: f32,
}

/// Per-TP-shard partial output produced on GPU by `Exl3Kernels::bf16_add_row_reduce_lse`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarkovShardReduce {
    pub argmax_id: u32,
    pub max_logit: f32,
    pub logsumexp: f32,
}

/// Exact merge of per-TP-shard `(argmax_id, max_logit, logsumexp)` tuples into global
/// `MarkovStepReduce` (`argmax` with lowest-index tie-break, exact FP64 `logaddexp` across shards).
pub fn combine_tp_markov_reduce(partials: &[MarkovShardReduce]) -> Result<MarkovStepReduce> {
    if partials.is_empty() {
        return Err(EngineError::TensorMismatch {
            tensor: "draft_markov_reduce".to_owned(),
            reason: "empty TP shard partial list".to_owned(),
        });
    }
    let mut best_max = f32::NEG_INFINITY;
    let mut best_id = u32::MAX;
    let mut max_lse = f64::NEG_INFINITY;

    for p in partials {
        if p.max_logit.is_finite()
            && (p.max_logit > best_max || (p.max_logit == best_max && p.argmax_id < best_id))
        {
            best_max = p.max_logit;
            best_id = p.argmax_id;
        }
        if p.logsumexp.is_finite() {
            let lse64 = f64::from(p.logsumexp);
            if lse64 > max_lse {
                max_lse = lse64;
            }
        }
    }

    if !best_max.is_finite() || !max_lse.is_finite() {
        return Err(EngineError::TensorMismatch {
            tensor: "draft_markov_reduce".to_owned(),
            reason: "all TP shard partials are non-finite".to_owned(),
        });
    }

    let mut exp_sum = 0.0f64;
    for p in partials {
        if p.logsumexp.is_finite() {
            exp_sum += (f64::from(p.logsumexp) - max_lse).exp();
        }
    }
    let logsumexp = (max_lse + exp_sum.ln()) as f32;
    let log_q_max = best_max - logsumexp;
    Ok(MarkovStepReduce {
        argmax_id: best_id,
        max_logit: best_max,
        logsumexp,
        log_q_max,
    })
}

/// Single-pass online logsumexp + argmax + `log q_max` scan over a vocabulary logit row.
pub fn fused_markov_step_reduce(logits: &[f32]) -> Result<MarkovStepReduce> {
    if logits.is_empty() {
        return Err(EngineError::TensorMismatch {
            tensor: "draft_logits".to_owned(),
            reason: "empty vocabulary row".to_owned(),
        });
    }
    let mut max_val = f32::NEG_INFINITY;
    let mut argmax_id = 0u32;
    let mut exp_sum = 0.0f64;

    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if v > max_val {
            if max_val.is_finite() {
                exp_sum *= (f64::from(max_val) - f64::from(v)).exp();
            }
            max_val = v;
            argmax_id = idx as u32;
            exp_sum += 1.0;
        } else {
            exp_sum += (f64::from(v) - f64::from(max_val)).exp();
        }
    }

    if !max_val.is_finite() || exp_sum <= 0.0 {
        return Err(EngineError::TensorMismatch {
            tensor: "draft_logits".to_owned(),
            reason: "all logits are non-finite".to_owned(),
        });
    }
    let logsumexp = (f64::from(max_val) + exp_sum.ln()) as f32;
    let log_q_max = max_val - logsumexp;
    Ok(MarkovStepReduce {
        argmax_id,
        max_logit: max_val,
        logsumexp,
        log_q_max,
    })
}

/// Deterministic seeded SplitMix64 PRNG for exact reproducible speculative rejection sampling.
#[derive(Debug, Clone)]
pub struct StepRng {
    state: u64,
}

impl StepRng {
    pub fn new(seed: u64, position: usize, stream_tag: u64) -> Self {
        let mut x = seed
            .wrapping_add((position as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            .wrapping_add(stream_tag.wrapping_mul(0xBF58_476D_1CE4_E5B9));
        x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Self {
            state: x ^ (x >> 31),
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in `[0.0, 1.0)` with 53 bits of precision.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

pub fn softmax_with_temperature(logits: &[f32], temperature: f32) -> Result<Vec<f64>> {
    if logits.is_empty() {
        return Err(EngineError::TensorMismatch {
            tensor: "logits".to_owned(),
            reason: "empty logits row".to_owned(),
        });
    }
    let inv_t = 1.0 / f64::from(temperature.max(1e-6));
    let mut max_v = f64::NEG_INFINITY;
    for &x in logits {
        if x.is_finite() {
            let scaled = f64::from(x) * inv_t;
            if scaled > max_v {
                max_v = scaled;
            }
        }
    }
    if !max_v.is_finite() {
        return Err(EngineError::TensorMismatch {
            tensor: "logits".to_owned(),
            reason: "no finite entries in logits".to_owned(),
        });
    }
    let mut probs = vec![0.0f64; logits.len()];
    let mut sum = 0.0f64;
    for (i, &x) in logits.iter().enumerate() {
        if x.is_finite() {
            let e = (f64::from(x) * inv_t - max_v).exp();
            probs[i] = e;
            sum += e;
        }
    }
    let inv_sum = 1.0 / sum;
    for p in &mut probs {
        *p *= inv_sum;
    }
    Ok(probs)
}

/// Computes temperature-scaled softmax probabilities AND the temperature-1.0 `log_q_max`
/// required by `ConfGateConfig`. When `temperature ≈ 1.0`, fuses both into a single pass
/// over `logits` (avoiding a redundant `vocab_size`-element `f64::exp` scan).
pub fn softmax_with_temperature_and_log_q_max(
    logits: &[f32],
    temperature: f32,
) -> Result<(Vec<f64>, f32)> {
    if logits.is_empty() {
        return Err(EngineError::TensorMismatch {
            tensor: "logits".to_owned(),
            reason: "empty logits row".to_owned(),
        });
    }
    if (temperature - 1.0).abs() <= 1e-6 {
        let mut max_v = f32::NEG_INFINITY;
        for &x in logits {
            if x.is_finite() && x > max_v {
                max_v = x;
            }
        }
        if !max_v.is_finite() {
            return Err(EngineError::TensorMismatch {
                tensor: "logits".to_owned(),
                reason: "no finite entries in logits".to_owned(),
            });
        }
        let max_f64 = f64::from(max_v);
        let mut probs = vec![0.0f64; logits.len()];
        let mut sum = 0.0f64;
        for (i, &x) in logits.iter().enumerate() {
            if x.is_finite() {
                let e = (f64::from(x) - max_f64).exp();
                probs[i] = e;
                sum += e;
            }
        }
        let logsumexp = (max_f64 + sum.ln()) as f32;
        let log_q_max = max_v - logsumexp;
        let inv_sum = 1.0 / sum;
        for p in &mut probs {
            *p *= inv_sum;
        }
        return Ok((probs, log_q_max));
    }
    let reduced = fused_markov_step_reduce(logits)?;
    let probs = softmax_with_temperature(logits, temperature)?;
    Ok((probs, reduced.log_q_max))
}

pub fn sample_categorical(probs: &[f64], u: f64) -> u32 {
    let mut cdf = 0.0f64;
    let mut last_nonzero = 0usize;
    for (idx, &p) in probs.iter().enumerate() {
        if p > 0.0 {
            last_nonzero = idx;
            cdf += p;
            if u < cdf {
                return idx as u32;
            }
        }
    }
    last_nonzero as u32
}

/// Output of verifying `0..cap` draft tokens against `1 + cap` target logit rows.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RejectionResult {
    /// Emitted target tokens (`num_accepted` accepted drafts + 1 correction or bonus token).
    pub emitted_tokens: Vec<u32>,
    /// Index of the target row that produced each emitted token (`0..=cap`).
    pub emitted_row_indices: Vec<usize>,
    /// Number of draft tokens verified (`cap`).
    pub verified_drafts: usize,
    /// Number of verified draft tokens accepted (`0..=cap`).
    pub accepted_drafts: usize,
}

/// Greedy speculative verification (`temperature == 0.0`), lossless with respect to the
/// evaluated target verify logits (end-to-end equivalence with target-only decoding also requires
/// `DSV4_UNION_TOP5=0 DSV4_DRAFTER_UNION_MODE=0 DSV4_FP6=off DSV4_ONLINE_E2M3=0`).
pub fn rejection_sample_greedy(
    target_logits_rows: &[&[f32]],
    draft_tokens: &[u32],
    cap: usize,
) -> Result<RejectionResult> {
    let eff_cap = cap.min(draft_tokens.len());
    if target_logits_rows.len() <= eff_cap {
        return Err(EngineError::TensorMismatch {
            tensor: "target_logits_rows".to_owned(),
            reason: format!(
                "need at least {} rows for cap {eff_cap}, got {}",
                eff_cap + 1,
                target_logits_rows.len()
            ),
        });
    }

    let mut emitted_tokens = Vec::with_capacity(eff_cap + 1);
    let mut emitted_row_indices = Vec::with_capacity(eff_cap + 1);
    let mut accepted = 0usize;

    for i in 0..eff_cap {
        let target_tok = fused_markov_step_reduce(target_logits_rows[i])?.argmax_id;
        emitted_tokens.push(target_tok);
        emitted_row_indices.push(i);
        if target_tok == draft_tokens[i] {
            accepted += 1;
        } else {
            return Ok(RejectionResult {
                emitted_tokens,
                emitted_row_indices,
                verified_drafts: eff_cap,
                accepted_drafts: accepted,
            });
        }
    }

    let bonus = fused_markov_step_reduce(target_logits_rows[eff_cap])?.argmax_id;
    emitted_tokens.push(bonus);
    emitted_row_indices.push(eff_cap);
    Ok(RejectionResult {
        emitted_tokens,
        emitted_row_indices,
        verified_drafts: eff_cap,
        accepted_drafts: accepted,
    })
}

/// Stochastic speculative rejection sampling (`temperature > 0.0`), lossless with respect to the
/// evaluated target verify logits.
pub fn rejection_sample_stochastic(
    target_logits_rows: &[&[f32]],
    draft_logits_rows: &[&[f32]],
    draft_tokens: &[u32],
    cap: usize,
    temperature: f32,
    seed: u64,
    base_pos: usize,
) -> Result<RejectionResult> {
    if temperature <= 0.0 {
        return rejection_sample_greedy(target_logits_rows, draft_tokens, cap);
    }
    let eff_cap = cap.min(draft_tokens.len()).min(draft_logits_rows.len());
    if target_logits_rows.len() <= eff_cap {
        return Err(EngineError::TensorMismatch {
            tensor: "target_logits_rows".to_owned(),
            reason: format!(
                "need at least {} rows for cap {eff_cap}, got {}",
                eff_cap + 1,
                target_logits_rows.len()
            ),
        });
    }

    let mut emitted_tokens = Vec::with_capacity(eff_cap + 1);
    let mut emitted_row_indices = Vec::with_capacity(eff_cap + 1);
    let mut accepted = 0usize;

    for i in 0..eff_cap {
        let p = softmax_with_temperature(target_logits_rows[i], temperature)?;
        let q = softmax_with_temperature(draft_logits_rows[i], temperature)?;
        let d = draft_tokens[i] as usize;
        if d >= p.len() || d >= q.len() {
            return Err(EngineError::TensorMismatch {
                tensor: "draft_tokens".to_owned(),
                reason: format!("draft token id {d} out of vocab bounds {}", p.len()),
            });
        }

        let mut rng = StepRng::new(seed, base_pos + i, 0xA11CE);
        let u = rng.next_f64();
        if u * q[d] <= p[d] {
            emitted_tokens.push(draft_tokens[i]);
            emitted_row_indices.push(i);
            accepted += 1;
        } else {
            // Exact residual distribution `r(v) = max(0, p(v) - q(v)) / Z`.
            let mut residual = vec![0.0f64; p.len()];
            let mut z = 0.0f64;
            for v in 0..p.len() {
                let diff = (p[v] - q[v]).max(0.0);
                residual[v] = diff;
                z += diff;
            }
            let u_res = rng.next_f64();
            let replacement = if z > 1e-12 {
                let inv_z = 1.0 / z;
                for r in &mut residual {
                    *r *= inv_z;
                }
                sample_categorical(&residual, u_res)
            } else {
                sample_categorical(&p, u_res)
            };
            emitted_tokens.push(replacement);
            emitted_row_indices.push(i);
            return Ok(RejectionResult {
                emitted_tokens,
                emitted_row_indices,
                verified_drafts: eff_cap,
                accepted_drafts: accepted,
            });
        }
    }

    let p_bonus = softmax_with_temperature(target_logits_rows[eff_cap], temperature)?;
    let mut rng = StepRng::new(seed, base_pos + eff_cap, 0xB0405);
    let bonus = sample_categorical(&p_bonus, rng.next_f64());
    emitted_tokens.push(bonus);
    emitted_row_indices.push(eff_cap);
    Ok(RejectionResult {
        emitted_tokens,
        emitted_row_indices,
        verified_drafts: eff_cap,
        accepted_drafts: accepted,
    })
}

/// Update `vllm:spec_decode_num_{drafts,draft_tokens,accepted_tokens}_total` and `generation_tokens_total`.
pub fn record_spec_decode_metrics(
    metrics: &MetricsRegistry,
    res: &RejectionResult,
    emitted_tokens_actual: usize,
) {
    metrics
        .spec_decode_num_drafts_total
        .fetch_add(1, Ordering::Relaxed);
    metrics
        .spec_decode_num_draft_tokens_total
        .fetch_add(res.verified_drafts as u64, Ordering::Relaxed);
    metrics
        .spec_decode_num_accepted_tokens_total
        .fetch_add(
            res.accepted_drafts.min(emitted_tokens_actual) as u64,
            Ordering::Relaxed,
        );
    metrics
        .generation_tokens_total
        .fetch_add(emitted_tokens_actual as u64, Ordering::Relaxed);
}

/// Exact FP32 log-softmax extraction of sampled logprob and top-K logprobs sorted by `(-logprob, token_id)`.
pub fn extract_top_logprobs<F>(
    logits: &[f32],
    sampled_id: u32,
    top_k: usize,
    mut format_token: F,
) -> Result<(f32, Vec<TopLogprobEntry>)>
where
    F: FnMut(u32) -> String,
{
    let reduced = fused_markov_step_reduce(logits)?;
    let lse = f64::from(reduced.logsumexp);
    let sampled_lp = logits
        .get(sampled_id as usize)
        .map(|&x| (f64::from(x) - lse) as f32)
        .ok_or_else(|| EngineError::TensorMismatch {
            tensor: "sampled_id".to_owned(),
            reason: format!("sampled token {sampled_id} out of vocab {}", logits.len()),
        })?;

    if top_k == 0 {
        return Ok((sampled_lp, Vec::new()));
    }

    let k = top_k.min(logits.len());
    let mut ranked: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(id, &x)| (id as u32, (f64::from(x) - lse) as f32))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(k);

    let top_entries = ranked
        .into_iter()
        .map(|(id, lp)| TopLogprobEntry {
            token_id: id,
            token_text: format_token(id),
            logprob: lp,
        })
        .collect();
    Ok((sampled_lp, top_entries))
}

/// Extract per-position `prompt_logprobs` (`{token_id: {logprob, rank}}`).
pub fn extract_prompt_logprobs_pos(
    logits: &[f32],
    target_token_id: u32,
    top_k: usize,
) -> Result<Vec<PromptLogprobEntry>> {
    let reduced = fused_markov_step_reduce(logits)?;
    let lse = f64::from(reduced.logsumexp);
    let mut ranked: Vec<(u32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(id, &x)| (id as u32, (f64::from(x) - lse) as f32))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let k = top_k.min(ranked.len());
    let mut out = Vec::with_capacity(k + 1);
    let mut saw_target = false;
    for (idx, &(id, lp)) in ranked.iter().take(k).enumerate() {
        if id == target_token_id {
            saw_target = true;
        }
        out.push(PromptLogprobEntry {
            token_id: id,
            logprob: lp,
            rank: idx + 1,
        });
    }
    if !saw_target {
        if let Some((pos, &(_, lp))) = ranked
            .iter()
            .enumerate()
            .find(|(_, (id, _))| *id == target_token_id)
        {
            out.push(PromptLogprobEntry {
                token_id: target_token_id,
                logprob: lp,
                rank: pos + 1,
            });
        }
    }
    Ok(out)
}
