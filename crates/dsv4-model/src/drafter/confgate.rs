// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Confidence Depth Gate (`confgate`) cost model, `ForeSpark` / `EdgeAgent` draft width
//! allocation, and verify padding mask construction.

use dsv4_core::{EngineError, Result};

/// Default marginal per-draft-row cost multiplier for multi-request (`B >= 2`) verify batches.
///
/// Empirical prior calibration fit measured by Uncharted Intelligence on GB10 (`TP=2`).
/// Used as the shared default for both `TP=1` and `TP=2` unless overridden on the CLI
/// (`--confgate-multi-scale` / `DSV4_CONF_MULTI_SCALE`); current-tree `TP=2` calibration remains
/// pending hardware verification.
pub const DEFAULT_DSV4_MULTI_ROW_SCALE: f32 = 0.9276;
/// Default captured decode/verify CUDA graph bucket edges (`[1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24]`).
pub const DEFAULT_DSV4_GRAPH_BUCKETS: &[usize] = dsv4_core::DEFAULT_DECODE_GRAPH_SIZES;
/// Discrete MoE `RX` tile-cliff step jump (ms) when verify rows cross `bucket > 8` (`RX=8->16`)
/// or `bucket > 16` (`RX=16->24`).
pub const DEFAULT_DSV4_RX_CLIFF_MS: f32 = 2.0;
/// Dense/RoCE/mHC padded-row cost fraction relative to active-row marginal MoE cost.
pub const DEFAULT_DSV4_PAD_ROW_FRAC: f32 = 0.15;

/// Verify-cycle cost table (ms for caps `0..=7`).
///
/// Empirical prior calibration fit measured by Uncharted Intelligence on GB10 (`TP=2`, online
/// `e2m3rel32` + `ua2` + `K=7` ForeSpark). Used as the shared default cost table for both `TP=1`
/// and `TP=2` unless overridden on the CLI (`--confgate-costs` / `DSV4_CONF_COST`);
/// current-tree `TP=2` calibration remains pending hardware verification.
pub const DEFAULT_V4_FLASH_TP2_COST_MS: &[f32] = &[
    24.500, 27.100, 29.900, 31.300, 32.900, 34.300, 35.700, 37.100,
];
/// `K=7` logistic `(a_i, b_i)` pairs mapping `logit(q_max_i)` -> conditional acceptance
/// probability.
///
/// Empirical prior calibration fit measured by Uncharted Intelligence on GB10 (`K=7`). Used as
/// the shared default for both `TP=1` and `TP=2` unless overridden on the CLI
/// (`--confgate-coef` / `DSV4_CONF_COEF`); current-tree `TP=2` calibration remains pending
/// hardware verification.
pub const DEFAULT_V4_FLASH_COEF: &[(f32, f32)] = &[
    (0.66851, -0.43555),
    (0.65169, -0.77245),
    (0.81818, -0.55607),
    (0.53292, -0.16230),
    (0.66275, -0.19458),
    (0.63542, -0.53950),
    (0.74257, -1.04675),
];

/// Return the smallest captured CUDA graph bucket `b >= rows` (or `rows` if `buckets` is empty or
/// `rows` exceeds every bucket).
pub fn select_verify_graph_bucket(rows: usize, buckets: &[usize]) -> usize {
    buckets
        .iter()
        .copied()
        .filter(|&b| b >= rows)
        .min()
        .unwrap_or(rows)
}

/// Parse comma-separated `C0,C1,...,Cn` verify-cycle cost vector (`--confgate-costs` / `DSV4_CONF_COST`).
pub fn parse_confgate_costs(raw: &str) -> Result<Vec<f32>> {
    let parts: Vec<&str> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if parts.is_empty() {
        return Err(EngineError::Config {
            field: "confgate_costs".to_owned(),
            reason: "empty cost list".to_owned(),
        });
    }
    let mut out = Vec::with_capacity(parts.len());
    for p in parts {
        let v: f32 = p.parse().map_err(|_| EngineError::Config {
            field: "confgate_costs".to_owned(),
            reason: format!("invalid float {p:?}"),
        })?;
        if !v.is_finite() || v <= 0.0 {
            return Err(EngineError::Config {
                field: "confgate_costs".to_owned(),
                reason: format!("all cost entries must be finite and > 0, got {v}"),
            });
        }
        out.push(v);
    }
    Ok(out)
}

/// Parse comma-separated `a0,b0,...,a{n-1},b{n-1}` logistic coefficients (`--confgate-coef` / `DSV4_CONF_COEF`).
pub fn parse_confgate_coef(raw: &str) -> Result<Vec<(f32, f32)>> {
    let parts: Vec<&str> = raw
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if parts.is_empty() || parts.len() % 2 != 0 {
        return Err(EngineError::Config {
            field: "confgate_coef".to_owned(),
            reason: format!(
                "expected an even non-empty list of (a_i,b_i) floats, got {} values",
                parts.len()
            ),
        });
    }
    let mut out = Vec::with_capacity(parts.len() / 2);
    for pair in parts.chunks_exact(2) {
        let a: f32 = pair[0].parse().map_err(|_| EngineError::Config {
            field: "confgate_coef".to_owned(),
            reason: format!("invalid float {:?}", pair[0]),
        })?;
        let b: f32 = pair[1].parse().map_err(|_| EngineError::Config {
            field: "confgate_coef".to_owned(),
            reason: format!("invalid float {:?}", pair[1]),
        })?;
        if !a.is_finite() || !b.is_finite() {
            return Err(EngineError::Config {
                field: "confgate_coef".to_owned(),
                reason: "all coef entries must be finite".to_owned(),
            });
        }
        out.push((a, b));
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq)]
pub enum ConfGateMode {
    Off,
    Shadow,
    Fixed(usize),
    On,
}

#[derive(Debug, Clone)]
pub struct ConfGateConfig {
    pub mode: ConfGateMode,
    pub num_spec_tokens: usize,
    /// `(a_i, b_i)` for each draft position `0..num_spec_tokens`.
    pub coef: Vec<(f32, f32)>,
    /// Cycle cost `C[k]` (`k = 0..=num_spec_tokens`), strictly positive.
    pub cost: Vec<f32>,
    /// Marginal per-draft-row cost multiplier for multi-request (`B >= 2`) joint batch optimization.
    pub multi_row_scale: f32,
}

impl ConfGateConfig {
    /// Construct the default DeepSeek V4 Flash [`ConfGateConfig`] for `num_spec_tokens`.
    ///
    /// Populates `coef`, `cost`, and `multi_row_scale` from Uncharted Intelligence's empirical
    /// prior GB10 calibration fits ([`DEFAULT_V4_FLASH_COEF`] for `K=7`,
    /// [`DEFAULT_V4_FLASH_TP2_COST_MS`], and [`DEFAULT_DSV4_MULTI_ROW_SCALE`] fitted on `TP=2`),
    /// which serve as shared defaults for both `TP=1` and `TP=2` unless overridden on the CLI
    /// (`--confgate-costs`, `--confgate-coef`, `--confgate-multi-scale`). For positions beyond
    /// `K=7`, falls back to a linear extrapolation of the prior `TP=2` cost fit
    /// (`26.712 + 1.6754 * k`) and a monotonic conservative logistic decay. Current-tree `TP=2`
    /// calibration remains pending hardware verification.
    pub fn default_v4_flash(enabled: bool, num_spec_tokens: usize) -> Result<Self> {
        if num_spec_tokens == 0 {
            return Err(EngineError::Config {
                field: "num_spec_tokens".to_owned(),
                reason: "must be >= 1".to_owned(),
            });
        }
        let coef = (0..num_spec_tokens)
            .map(|i| {
                DEFAULT_V4_FLASH_COEF.get(i).copied().unwrap_or_else(|| {
                    // Conservative monotonic logistic tail fallback beyond the K=7 GB10 prior fit.
                    let extra = (i.saturating_sub(DEFAULT_V4_FLASH_COEF.len()) + 1) as f32;
                    ((0.35 - 0.05 * extra).max(0.25), -0.50 - 0.10 * extra)
                })
            })
            .collect();
        let cost = (0..=num_spec_tokens)
            .map(|k| {
                DEFAULT_V4_FLASH_TP2_COST_MS
                    .get(k)
                    .copied()
                    // Linear extrapolation of the prior GB10 TP=2 verify-cycle cost fit for k > 7.
                    .unwrap_or(26.712 + 1.6754 * k as f32)
            })
            .collect();
        let cfg = Self {
            mode: if enabled {
                ConfGateMode::On
            } else {
                ConfGateMode::Off
            },
            num_spec_tokens,
            coef,
            cost,
            multi_row_scale: DEFAULT_DSV4_MULTI_ROW_SCALE,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    pub fn validate(&self) -> Result<()> {
        if self.num_spec_tokens == 0 {
            return Err(EngineError::Config {
                field: "confgate.num_spec_tokens".to_owned(),
                reason: "must be >= 1".to_owned(),
            });
        }
        if let ConfGateMode::Fixed(cap) = self.mode {
            if cap > self.num_spec_tokens {
                return Err(EngineError::Config {
                    field: "confgate.fixed_cap".to_owned(),
                    reason: format!("cap {cap} > num_spec_tokens {}", self.num_spec_tokens),
                });
            }
        }
        if !self.multi_row_scale.is_finite() || self.multi_row_scale <= 0.0 {
            return Err(EngineError::Config {
                field: "confgate.multi_row_scale".to_owned(),
                reason: format!("must be finite and > 0, got {}", self.multi_row_scale),
            });
        }
        if self.mode == ConfGateMode::On {
            if self.coef.len() != self.num_spec_tokens {
                return Err(EngineError::Config {
                    field: "confgate.coef".to_owned(),
                    reason: format!(
                        "expected {} (a,b) pairs, got {}",
                        self.num_spec_tokens,
                        self.coef.len()
                    ),
                });
            }
            if self.cost.len() != self.num_spec_tokens + 1 {
                return Err(EngineError::Config {
                    field: "confgate.cost".to_owned(),
                    reason: format!(
                        "expected {} cost entries, got {}",
                        self.num_spec_tokens + 1,
                        self.cost.len()
                    ),
                });
            }
            if !self.cost.iter().all(|c| c.is_finite() && *c > 0.0) {
                return Err(EngineError::Config {
                    field: "confgate.cost".to_owned(),
                    reason: "all cost entries must be finite and > 0".to_owned(),
                });
            }
        }
        Ok(())
    }

    /// Per-position cumulative acceptance survival probabilities `surv_i = prod_{j<=i} sigmoid(a_j * logit(q_j) + b_j)`.
    fn survival_probs(&self, log_q_max: &[f32]) -> Vec<f32> {
        let len = log_q_max.len().min(self.num_spec_tokens);
        let mut out = Vec::with_capacity(len);
        let mut surv = 1.0f32;
        for i in 0..len {
            let lq = log_q_max[i].min(-1e-6);
            // log1p(-exp(lq)) = ln(1 - q_max)
            let one_minus_q_log = (-lq.exp()).ln_1p();
            let x = (lq - one_minus_q_log).clamp(-30.0, 30.0);
            let (a, b) = self.coef[i];
            let s = 1.0f32 / (1.0f32 + (-(x * a + b)).exp());
            surv *= s;
            out.push(surv);
        }
        out
    }

    /// Exact DSpark confgate algorithm:
    /// `lq = min(log_q_max, -1e-6)`, `x = clamp(lq - ln(1 - exp(lq)), -30, 30)`,
    /// `s_i = sigmoid(a_i * x + b_i)`, `surv_i = prod_{j<=i} s_j`,
    /// `cap = argmax_{k=0..=n} (1 + sum_{j<k} surv_j) / cost[k]`.
    pub fn compute_cap(&self, log_q_max: &[f32]) -> usize {
        let n = self.num_spec_tokens;
        match self.mode {
            ConfGateMode::Off | ConfGateMode::Shadow => n,
            ConfGateMode::Fixed(k) => k.min(n),
            ConfGateMode::On => {
                let survs = self.survival_probs(log_q_max);
                let mut expected_sum = 1.0f32;
                let mut best_k = 0usize;
                let mut best_score = expected_sum / self.cost[0];

                for (i, &surv) in survs.iter().enumerate() {
                    expected_sum += surv;
                    let score = expected_sum / self.cost[i + 1];
                    if score > best_score {
                        best_score = score;
                        best_k = i + 1;
                    }
                }
                best_k
            }
        }
    }

    fn row_cost_params(&self, num_reqs: usize) -> (f32, f32) {
        let b = num_reqs.max(1);
        let n = self.num_spec_tokens.max(1);
        let c0 = self.cost.first().copied().unwrap_or(32.5);
        let cn = self
            .cost
            .get(n)
            .copied()
            .or_else(|| self.cost.last().copied())
            .unwrap_or(c0);
        let c_row = ((cn - c0) / n as f32).max(1.0) * self.multi_row_scale;
        let t_base = c0 + (b - 1) as f32 * (c_row + 0.8);
        (c_row, t_base)
    }

    /// Bucket-cliff-aware multi-request (`B >= 2`) verify+draft cycle cost model (ms) for
    /// `[1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24]` CUDA graph buckets.
    pub fn multi_req_verify_cycle_cost_ms(
        &self,
        num_reqs: usize,
        total_drafts: usize,
        graph_buckets: &[usize],
    ) -> f32 {
        let b = num_reqs.max(1);
        let (c_row, t_base) = self.row_cost_params(b);
        let total_rows = b.saturating_add(total_drafts);
        let bucket = select_verify_graph_bucket(total_rows, graph_buckets);
        let pad_rows = bucket.saturating_sub(total_rows);
        let rx_cliff = bucket_rx_cliff_ms(bucket);
        t_base
            + c_row * total_drafts as f32
            + (DEFAULT_DSV4_PAD_ROW_FRAC * c_row) * pad_rows as f32
            + rx_cliff
    }

    /// Batch-size-aware globally optimal per-request verify caps (preserves verify logit alignment for kept rows).
    pub fn compute_batch_caps(&self, per_req_log_q_max: &[&[f32]]) -> Vec<usize> {
        self.compute_batch_caps_budgeted_with_buckets(
            per_req_log_q_max,
            usize::MAX,
            DEFAULT_DSV4_GRAPH_BUCKETS,
        )
    }

    /// Globally optimal per-request verify caps with a hard total-row verify budget
    /// `sum_r (1 + cap_r) <= max_total_verify_rows`, using [`DEFAULT_DSV4_GRAPH_BUCKETS`].
    pub fn compute_batch_caps_budgeted(
        &self,
        per_req_log_q_max: &[&[f32]],
        max_total_verify_rows: usize,
    ) -> Vec<usize> {
        self.compute_batch_caps_budgeted_with_buckets(
            per_req_log_q_max,
            max_total_verify_rows,
            DEFAULT_DSV4_GRAPH_BUCKETS,
        )
    }

    /// Bucket-cliff-aware globally optimal per-request verify caps with explicit captured CUDA graph
    /// `graph_buckets` and hard budget `sum_r (1 + cap_r) <= max_total_verify_rows`.
    pub fn compute_batch_caps_budgeted_with_buckets(
        &self,
        per_req_log_q_max: &[&[f32]],
        max_total_verify_rows: usize,
        graph_buckets: &[usize],
    ) -> Vec<usize> {
        let b = per_req_log_q_max.len();
        if b == 0 {
            return Vec::new();
        }
        let max_draft_budget = max_total_verify_rows.saturating_sub(b);
        let n = self.num_spec_tokens;
        if b == 1 {
            let max_r = per_req_log_q_max[0].len().min(n).min(max_draft_budget);
            return vec![self.compute_cap(per_req_log_q_max[0]).min(max_r)];
        }
        match self.mode {
            ConfGateMode::Off | ConfGateMode::Shadow => {
                let desired: Vec<usize> = per_req_log_q_max.iter().map(|s| s.len().min(n)).collect();
                clamp_caps_to_budget(&desired, max_draft_budget)
            }
            ConfGateMode::Fixed(k) => {
                let k_lim = k.min(n);
                let desired: Vec<usize> = per_req_log_q_max
                    .iter()
                    .map(|s| s.len().min(k_lim))
                    .collect();
                clamp_caps_to_budget(&desired, max_draft_budget)
            }
            ConfGateMode::On => {
                let mut items: Vec<(f32, usize, usize)> = Vec::with_capacity(b * n);
                for (r, lqs) in per_req_log_q_max.iter().enumerate() {
                    for (pos, surv) in self.survival_probs(lqs).into_iter().enumerate() {
                        items.push((surv, r, pos));
                    }
                }
                items.sort_by(|a, b_item| {
                    b_item
                        .0
                        .total_cmp(&a.0)
                        .then_with(|| a.1.cmp(&b_item.1))
                        .then_with(|| a.2.cmp(&b_item.2))
                });

                let max_d = items.len().min(max_draft_budget);
                let mut expected_total = b as f32;
                let mut best_d = 0usize;
                let mut best_score =
                    expected_total / self.multi_req_verify_cycle_cost_ms(b, 0, graph_buckets);
                for (idx, &(surv, _, _)) in items.iter().take(max_d).enumerate() {
                    let d = idx + 1;
                    expected_total += surv;
                    let step_cost = self.multi_req_verify_cycle_cost_ms(b, d, graph_buckets);
                    let score = expected_total / step_cost;
                    if score > best_score {
                        best_score = score;
                        best_d = d;
                    }
                }

                let mut caps = vec![0usize; b];
                for &(_, r, _) in items.iter().take(best_d) {
                    caps[r] += 1;
                }
                caps
            }
        }
    }

    /// `ForeSpark` bucket-cliff-aware pre-draft width allocator (`sum_r (1 + k_r) <= max_verify_rows`).
    pub fn allocate_forespark_draft_widths(
        &self,
        ema_probs: &[f32],
        max_spec: usize,
        max_verify_rows: usize,
        graph_buckets: &[usize],
    ) -> Vec<usize> {
        let b = ema_probs.len();
        if b == 0 || max_spec == 0 {
            return vec![0; b];
        }
        if self.mode != ConfGateMode::On {
            return allocate_edgeagent_draft_widths(ema_probs, max_spec, max_verify_rows);
        }
        if b == 1 {
            if max_spec > 5 {
                let p_hat = if ema_probs[0].is_finite() {
                    ema_probs[0]
                } else {
                    0.50
                };
                let default_thresh = if self.cost.get(5).copied().unwrap_or(45.0) < 38.0 {
                    0.65
                } else {
                    0.55
                };
                static FORESPARK_P_THRESH: std::sync::OnceLock<Option<f32>> =
                    std::sync::OnceLock::new();
                static FORESPARK_P_HI: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
                let p_thresh: f32 = FORESPARK_P_THRESH
                    .get_or_init(|| {
                        std::env::var("DSV4_FORESPARK_P_THRESH")
                            .ok()
                            .and_then(|v| v.parse().ok())
                    })
                    .unwrap_or(default_thresh);
                let p_thresh_hi: f32 = *FORESPARK_P_HI.get_or_init(|| {
                    std::env::var("DSV4_FORESPARK_P_HI")
                        .ok()
                        .and_then(|v| v.parse().ok())
                        .unwrap_or(0.78)
                });
                let target_k = if p_hat < p_thresh {
                    5
                } else if max_spec > 7 && p_hat < p_thresh_hi {
                    7
                } else {
                    max_spec
                };
                return vec![target_k.min(max_spec).min(max_verify_rows.saturating_sub(1))];
            }
            return allocate_edgeagent_draft_widths(ema_probs, max_spec, max_verify_rows);
        }
        let budget = max_verify_rows.saturating_sub(b);
        if budget == 0 {
            return vec![0; b];
        }

        let min_per_req = if budget >= b { 1 } else { 0 };
        let base_d = min_per_req * b;
        let mut widths = vec![min_per_req; b];
        let mut base_exp = b as f32;
        let mut items: Vec<(f32, usize, usize)> = Vec::with_capacity(b * max_spec);
        for (r, &raw_p) in ema_probs.iter().enumerate() {
            let p = if raw_p.is_finite() {
                raw_p.clamp(0.05, 0.99)
            } else {
                0.50
            };
            if min_per_req > 0 {
                base_exp += p;
            }
            for pos in min_per_req..max_spec {
                items.push((p.powi((pos + 1) as i32), r, pos));
            }
        }
        items.sort_by(|a, b_item| {
            b_item
                .0
                .total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b_item.1))
                .then_with(|| a.2.cmp(&b_item.2))
        });

        let (c_row, t_base) = self.row_cost_params(b);
        let pre_draft_cost = |total_d: usize, exp_acc_drafts: f32| -> f32 {
            let total_rows = b.saturating_add(total_d);
            let bucket = select_verify_graph_bucket(total_rows, graph_buckets);
            let pad_rows = bucket.saturating_sub(total_rows);
            let rx_cliff = bucket_rx_cliff_ms(bucket);
            let unaccepted = (total_d as f32 - exp_acc_drafts).max(0.0);
            let eff_verify_d = exp_acc_drafts + 0.35 * unaccepted;
            let draft_ms = 0.35 * total_d as f32;
            t_base
                + draft_ms
                + c_row * eff_verify_d
                + (DEFAULT_DSV4_PAD_ROW_FRAC * c_row) * pad_rows as f32
                + rx_cliff
        };

        let max_extra = items.len().min(budget.saturating_sub(base_d));
        let mut exp_total = base_exp;
        let mut best_extra = 0usize;
        let mut best_score = exp_total / pre_draft_cost(base_d, exp_total - b as f32);
        for (idx, &(gain, _, _)) in items.iter().take(max_extra).enumerate() {
            let extra = idx + 1;
            exp_total += gain;
            let score = exp_total / pre_draft_cost(base_d + extra, exp_total - b as f32);
            if score > best_score {
                best_score = score;
                best_extra = extra;
            }
        }
        for &(_, r, _) in items.iter().take(best_extra) {
            widths[r] += 1;
        }
        widths
    }
}

fn bucket_rx_cliff_ms(bucket: usize) -> f32 {
    if bucket > 16 {
        2.0 * DEFAULT_DSV4_RX_CLIFF_MS
    } else if bucket > 8 {
        DEFAULT_DSV4_RX_CLIFF_MS
    } else {
        0.0
    }
}

/// Fairly clamp a desired per-request draft cap vector so `sum_r caps[r] <= max_draft_budget`.
fn clamp_caps_to_budget(desired: &[usize], max_draft_budget: usize) -> Vec<usize> {
    let total: usize = desired.iter().sum();
    if total <= max_draft_budget {
        return desired.to_vec();
    }
    let mut caps = vec![0usize; desired.len()];
    let mut rem = max_draft_budget;
    let mut level = 0usize;
    while rem > 0 {
        let mut progressed = false;
        for (r, &want) in desired.iter().enumerate() {
            if rem == 0 {
                break;
            }
            if want > level {
                caps[r] += 1;
                rem -= 1;
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
        level += 1;
    }
    caps
}

/// `EdgeAgent` heterogeneous pre-draft width allocator (`sum_r (1 + k_r) <= max_verify_rows`).
pub fn allocate_edgeagent_draft_widths(
    ema_probs: &[f32],
    max_spec: usize,
    max_verify_rows: usize,
) -> Vec<usize> {
    let b = ema_probs.len();
    if b == 0 || max_spec == 0 {
        return vec![0; b];
    }
    let budget = max_verify_rows.saturating_sub(b);
    if b.saturating_mul(max_spec) <= budget {
        return vec![max_spec; b];
    }
    if budget == 0 {
        return vec![0; b];
    }

    let mut widths = vec![0usize; b];
    let mut rem = budget;
    if rem >= b {
        for w in &mut widths {
            *w = 1;
        }
        rem -= b;
    }
    if rem == 0 {
        return widths;
    }

    let mut candidates: Vec<(f32, usize, usize)> = Vec::with_capacity(b * max_spec);
    for (r, &raw_p) in ema_probs.iter().enumerate() {
        let p = if raw_p.is_finite() {
            raw_p.clamp(0.05, 0.99)
        } else {
            0.50
        };
        for pos in widths[r]..max_spec {
            let gain = p.powi((pos + 1) as i32);
            candidates.push((gain, r, pos));
        }
    }
    candidates.sort_unstable_by(|a, b_item| {
        b_item
            .0
            .total_cmp(&a.0)
            .then_with(|| a.1.cmp(&b_item.1))
            .then_with(|| a.2.cmp(&b_item.2))
    });
    for &(_, r, _) in candidates.iter().take(rem) {
        widths[r] += 1;
    }
    widths
}

/// Build the per-row routed-MoE padding mask (`1` = skip routed MoE, `0` = active) for a verify batch.
///
/// Preserves exact physical row starts `[r * (1 + max_spec_tokens)]` so kept rows never change
/// alignment. Default gates only batch-1 verify, while ALWAYS masking fake filler rows
/// past `per_req_draft_counts[r]` in mixed batches.
pub fn build_verify_padding_mask(
    per_req_caps: &[usize],
    per_req_draft_counts: &[usize],
    max_spec_tokens: usize,
    graph_bucket_rows: usize,
    per_req_verify_cap: bool,
) -> (Vec<u8>, Vec<usize>) {
    let num_reqs = per_req_caps.len();
    let stride = 1 + max_spec_tokens;
    let active_rows = num_reqs * stride;
    let total_rows = graph_bucket_rows.max(active_rows);
    let mut mask = vec![0u8; total_rows];
    let mut effective_caps = Vec::with_capacity(num_reqs);

    for (r, &raw_cap) in per_req_caps.iter().enumerate() {
        let actual_drafts = per_req_draft_counts
            .get(r)
            .copied()
            .unwrap_or(max_spec_tokens)
            .min(max_spec_tokens);
        let cap = if num_reqs == 1 || per_req_verify_cap {
            raw_cap.min(actual_drafts)
        } else {
            actual_drafts
        };
        effective_caps.push(cap);
        let row_start = r * stride;
        for local in (1 + cap)..stride {
            mask[row_start + local] = 1;
        }
    }
    for slot in mask.iter_mut().take(total_rows).skip(active_rows) {
        *slot = 1;
    }
    (mask, effective_caps)
}
