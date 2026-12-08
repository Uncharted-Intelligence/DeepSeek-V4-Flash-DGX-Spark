// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Continuous batching scheduler with CPU-GPU overlap step preparation, bounded prefill yield
//! (`prefill-yield-short-requests`), and exact `vllm:num_requests_{running,waiting}` accounting.

use crate::kv_cache::{BlockHash, BlockId, KvCacheManager, KvCowBlockCopy};
use crate::tp::{StepKind, StepPlan, StepSeqEntry, SwaPageCapture};
use crate::{GenerateRequest, PromptLogprobEntry, TokenDelta};
use dsv4_core::{EngineConfig, EngineError, MetricsRegistry, Result};
use std::collections::VecDeque;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use tokio::sync::mpsc;

/// Default full prefill chunk size when no active decode streams are waiting.
pub const DEFAULT_PREFILL_CHUNK_SIZE: usize = 4096;
/// Default throttled prefill chunk size when active decode streams are waiting.
pub const DEFAULT_DECODE_YIELD_CHUNK_SIZE: usize = 512;

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub max_num_seqs: usize,
    /// Full prefill chunk size used when the GPU has no active decode streams waiting (default `4096`).
    pub prefill_chunk_size: usize,
    /// Smaller prefill chunk size used ONLY while active decode streams are waiting (`prefill-yield-short-requests`, default `512`).
    pub decode_yield_prefill_chunk_size: usize,
    /// Prompts `<= short_prompt_threshold` may cut in ahead of an active long cold prefill.
    pub short_prompt_threshold: usize,
    /// Maximum consecutive prefill chunks before yielding to active decode streams.
    pub yield_every_chunks: usize,
    /// Upper bound on consecutive yields so a long cold prefill never starves.
    pub max_consecutive_yields: usize,
    /// Optional FP32 indexer logits element ceiling (`chunk_len * align8(end) <= budget`) matching
    /// preallocated `CudaAttentionKernels` scratch so ultra-long prompts (`> 36K`) never trigger late `cudaMalloc`.
    pub max_indexer_logits_elems: Option<usize>,
    pub num_spec_tokens: usize,
    pub decode_graph_sizes: Vec<usize>,
    /// Maximum total rows `sum_r (1 + cap_r)` packed into one `DecodeVerify` step (`EdgeAgent`
    /// default `24`, keeping `B = 6..8` streams inside existing `24`-row CUDA graphs).
    pub max_verify_rows: usize,
    /// Compatibility no-op for `--lossy-per-req-verify-cap` (alias `--per-req-verify-cap`):
    /// the current production scheduler always applies per-request verification caps directly
    /// (`pending_verify_cap` in `plan_clamped_verify_caps`) without consulting this field.
    pub per_req_verify_cap: bool,
    /// Model SWA sliding window length (default `128` for DeepSeek V4 Flash).
    pub sliding_window: usize,
    /// Pack multiple prefilling sequences into a single `PrefillChunk` step up to `prefill_chunk_size`.
    pub batch_prefill_enabled: bool,
}

impl SchedulerConfig {
    pub fn from_engine_config(cfg: &EngineConfig, num_spec_tokens: usize) -> Self {
        let mut buckets = cfg.decode_graph_sizes.clone();
        buckets.sort_unstable();
        buckets.dedup();
        let max_num_seqs = cfg.max_num_seqs.max(1);
        let max_graph_bucket = buckets.last().copied().unwrap_or(24);
        Self {
            max_num_seqs,
            prefill_chunk_size: DEFAULT_PREFILL_CHUNK_SIZE,
            decode_yield_prefill_chunk_size: DEFAULT_DECODE_YIELD_CHUNK_SIZE,
            short_prompt_threshold: 512,
            yield_every_chunks: 1,
            max_consecutive_yields: 4,
            max_indexer_logits_elems: None,
            num_spec_tokens,
            decode_graph_sizes: buckets,
            max_verify_rows: max_graph_bucket.max(max_num_seqs),
            per_req_verify_cap: cfg.lossy.per_req_verify_cap,
            sliding_window: 128,
            batch_prefill_enabled: false,
        }
    }

    pub fn select_graph_bucket(&self, rows: usize) -> Option<usize> {
        self.decode_graph_sizes.iter().copied().find(|&b| b >= rows)
    }

    /// Effective prefill chunk cap given whether any decode stream is actively waiting.
    pub fn active_prefill_chunk_limit(&self, has_active_decode: bool) -> usize {
        let base = self.prefill_chunk_size.max(1);
        if has_active_decode {
            base.min(self.decode_yield_prefill_chunk_size.max(1))
        } else {
            base
        }
    }

    /// Computes the exact prefill chunk length for `(start_pos, remaining)` respecting both
    /// active-decode yield throttling and optional preallocated indexer scratch budget.
    pub fn compute_prefill_chunk_len(
        &self,
        has_active_decode: bool,
        start_pos: usize,
        remaining: usize,
    ) -> usize {
        if remaining == 0 {
            return 0;
        }
        let limit = self.active_prefill_chunk_limit(has_active_decode);
        let mut c = remaining.min(limit).max(1);
        if let Some(budget) = self.max_indexer_logits_elems {
            if budget > 0 {
                while c > 1 {
                    let end_aligned = (start_pos.saturating_add(c)).div_ceil(8).saturating_mul(8);
                    if c.saturating_mul(end_aligned) <= budget {
                        break;
                    }
                    let mut next_c = (budget / end_aligned.max(1)).min(c - 1).max(1);
                    if next_c >= 64 {
                        next_c = (next_c / 64) * 64;
                    }
                    c = next_c.max(1);
                }
            }
        }
        c
    }
}

/// Active or waiting sequence tracked by the continuous batching scheduler.
pub struct SequenceState {
    pub seq_id: u64,
    pub req: GenerateRequest,
    /// Full token history (prompt + emitted tokens so far).
    pub tokens: Vec<u32>,
    /// Number of prompt tokens already prefilled (starts at `cached_tokens`).
    pub prefill_cursor: usize,
    pub cached_tokens: usize,
    pub generated_tokens: usize,
    pub pending_drafts: Vec<u32>,
    pub pending_draft_logits: Vec<Vec<f32>>,
    /// Per-position draft `log(q_max)` values (already on CPU from `DraftProposal`) used for
    /// zero-GPU-sync `DSV4_CONF_LOG` shadow capture feeding `confgate_fit.py`.
    pub pending_draft_log_q_max: Vec<f32>,
    pub pending_verify_cap: usize,
    /// Per-sequence unbiased geometric draft continuation posterior mean (`[0.15, 0.95]`),
    /// maintained via a discounted conjugate Beta-Geometric filter (`accept_beta_{alpha,beta}`)
    /// driving `ForeSpark` & `EdgeAgent` heterogeneous pre-draft widths `k_i`.
    pub ema_accept_rate: f32,
    /// Discounted Beta-Geometric success count (`alpha += accepted_drafts`).
    pub accept_beta_alpha: f32,
    /// Discounted Beta-Geometric rejection count (`beta += (accepted_drafts < verified_drafts)`).
    pub accept_beta_beta: f32,
    /// Accumulated per-position `prompt_logprobs` across chunked prefill steps (live GPU path).
    pub accumulated_prompt_logprobs: Option<Vec<Option<Vec<PromptLogprobEntry>>>>,
    /// Saved last-token logits from the previous prefill chunk (to score position `chunk_start` on next chunk).
    pub prev_chunk_last_logits: Option<Vec<f32>>,
    pub tx: mpsc::UnboundedSender<Result<TokenDelta>>,
}

impl SequenceState {
    pub fn prompt_len(&self) -> usize {
        self.req.prompt_tokens.len()
    }

    pub fn is_prefilling(&self) -> bool {
        self.prefill_cursor < self.prompt_len()
    }

    pub fn remaining_prefill(&self) -> usize {
        self.prompt_len().saturating_sub(self.prefill_cursor)
    }

    pub fn is_client_disconnected(&self) -> bool {
        self.tx.is_closed()
    }

    /// Update per-sequence geometric continuation probability via a discounted conjugate
    /// Beta-Geometric posterior (`alpha += a`, `beta += (a < v)`).
    ///
    /// Under a right-censored geometric acceptance process truncated at `v = verified_drafts`,
    /// the exact likelihood is `p^a * (1 - p)^(a < v)`: full acceptance (`a == v`) contributes `a`
    /// continuations and `0` rejections, eliminating downward right-censoring bias on narrow
    /// pre-draft widths (`v = 1..2` under `ForeSpark` / `EdgeAgent`).
    pub fn record_acceptance(&mut self, accepted_drafts: usize, verified_drafts: usize) {
        if verified_drafts == 0 {
            return;
        }
        const DECAY: f32 = 0.85;
        const PRIOR_ALPHA: f32 = 0.26; // 0.65 * 0.40
        const PRIOR_BETA: f32 = 0.14; // 0.35 * 0.40
        let a = accepted_drafts.min(verified_drafts) as f32;
        let fail = if accepted_drafts < verified_drafts {
            1.0f32
        } else {
            0.0f32
        };
        self.accept_beta_alpha = self.accept_beta_alpha * DECAY + a + PRIOR_ALPHA * (1.0 - DECAY);
        self.accept_beta_beta = self.accept_beta_beta * DECAY + fail + PRIOR_BETA * (1.0 - DECAY);
        let denom = self.accept_beta_alpha + self.accept_beta_beta;
        self.ema_accept_rate = if denom.is_finite() && denom > 0.0 {
            (self.accept_beta_alpha / denom).clamp(0.15, 0.95)
        } else {
            0.65
        };
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SchedulerStats {
    pub steps_scheduled: u64,
    pub prefill_steps: u64,
    pub decode_steps: u64,
    pub prefill_yields_to_decode: u64,
    pub short_request_cut_ins: u64,
    pub aborted_requests: u64,
}

/// Continuous batching scheduler maintaining waiting/running queues, KV cache admission,
/// bounded prefill yield, and exact Prometheus running/waiting gauges.
pub struct Scheduler {
    cfg: SchedulerConfig,
    metrics: Arc<MetricsRegistry>,
    kv_cache: KvCacheManager,
    waiting: VecDeque<SequenceState>,
    running: Vec<SequenceState>,
    next_seq_id: u64,
    next_step_id: u64,
    prefill_chunks_since_decode: usize,
    consecutive_yields: usize,
    stats: SchedulerStats,
    pending_cow_copies: Vec<KvCowBlockCopy>,
    pending_swa_captures: Vec<SwaPageCapture>,
    dropped_seq_ids: Vec<u64>,
}

impl Scheduler {
    pub fn new(
        cfg: SchedulerConfig,
        kv_cache: KvCacheManager,
        metrics: Arc<MetricsRegistry>,
    ) -> Self {
        Self {
            cfg,
            metrics,
            kv_cache,
            waiting: VecDeque::new(),
            running: Vec::new(),
            next_seq_id: 1,
            next_step_id: 1,
            prefill_chunks_since_decode: 0,
            consecutive_yields: 0,
            stats: SchedulerStats::default(),
            pending_cow_copies: Vec::new(),
            pending_swa_captures: Vec::new(),
            dropped_seq_ids: Vec::new(),
        }
    }

    /// Drains `seq_id`s removed internally by `Scheduler` (`fail_sequence`, `fail_all_running`,
    /// `reap_cancelled_ids`, or permanent admission rejection) so engine callers can release
    /// per-sequence state (`thinking_filters`, `token_decoders`) without leaks.
    pub fn drain_dropped_seq_ids(&mut self) -> Vec<u64> {
        std::mem::take(&mut self.dropped_seq_ids)
    }

    pub fn push_cow_copy(&mut self, copy: KvCowBlockCopy) {
        self.pending_cow_copies.push(copy);
    }

    pub fn push_swa_capture(&mut self, cap: SwaPageCapture) {
        self.pending_swa_captures.push(cap);
    }

    pub fn complete_pending_cow_copies(&mut self, copies: &[(u32, u32, usize)]) {
        if copies.is_empty() {
            return;
        }
        for &(src, dst, valid_tokens) in copies {
            self.kv_cache.complete_cow_copy(KvCowBlockCopy {
                src_block: crate::kv_cache::BlockId(src),
                dst_block: crate::kv_cache::BlockId(dst),
                valid_tokens,
            });
        }
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.cfg
    }

    pub fn kv_cache(&self) -> &KvCacheManager {
        &self.kv_cache
    }

    pub fn kv_cache_mut(&mut self) -> &mut KvCacheManager {
        &mut self.kv_cache
    }

    pub fn stats(&self) -> SchedulerStats {
        self.stats
    }

    pub fn num_running(&self) -> usize {
        self.running.len()
    }

    pub fn num_waiting(&self) -> usize {
        self.waiting.len()
    }

    pub fn has_pending_work(&self) -> bool {
        !self.running.is_empty() || !self.waiting.is_empty()
    }

    pub fn running_seq_mut(&mut self, seq_id: u64) -> Option<&mut SequenceState> {
        self.running.iter_mut().find(|s| s.seq_id == seq_id)
    }

    pub fn running_seq(&self, seq_id: u64) -> Option<&SequenceState> {
        self.running.iter().find(|s| s.seq_id == seq_id)
    }

    /// Record speculative verification acceptance for `seq_id` so `EdgeAgent` heterogeneous
    /// draft-width allocation adapts online to per-stream predictability (`code` vs `prose`).
    pub fn update_seq_acceptance(
        &mut self,
        seq_id: u64,
        accepted_drafts: usize,
        verified_drafts: usize,
    ) {
        if let Some(seq) = self.running_seq_mut(seq_id) {
            seq.record_acceptance(accepted_drafts, verified_drafts);
        }
    }

    /// Zero-clone decode KV commit + optional speculative-tail truncation.
    /// Borrows `&seq.tokens[..computed_len]` from `self.running` directly against `self.kv_cache`
    /// (eliminating `O(seq_len)` `seq.tokens.clone()` on every decode step). Returns `Ok(None)` if
    /// `seq_id` is no longer running.
    pub fn commit_and_truncate_seq_kv(
        &mut self,
        seq_id: u64,
        computed_len: usize,
        truncate_tail: bool,
    ) -> Result<Option<(Vec<(usize, BlockId, BlockHash)>, Option<KvCowBlockCopy>)>> {
        let Some(seq) = self.running.iter().find(|s| s.seq_id == seq_id) else {
            return Ok(None);
        };
        let eff_len = computed_len.min(seq.tokens.len());
        let tokens_slice = &seq.tokens[..eff_len];
        self.kv_cache.ensure_capacity(seq_id, eff_len)?;
        let newly_sealed = self
            .kv_cache
            .commit_computed_tokens_with_sealed(seq_id, tokens_slice)?;
        let cow = if truncate_tail {
            self.kv_cache.truncate_sequence(seq_id, eff_len)?
        } else {
            None
        };
        Ok(Some((newly_sealed, cow)))
    }

    /// Zero-clone prefill chunk cursor advance + KV commit (`&seq.req.prompt_tokens[..chunk_end]`).
    /// Returns `Ok(false)` if `seq_id` is no longer running.
    pub fn commit_prefill_chunk_kv(&mut self, seq_id: u64, chunk_end: usize) -> Result<bool> {
        let Some(seq) = self.running.iter_mut().find(|s| s.seq_id == seq_id) else {
            return Ok(false);
        };
        seq.prefill_cursor = chunk_end;
        self.kv_cache
            .commit_computed_tokens(seq_id, &seq.req.prompt_tokens[..chunk_end])?;
        Ok(true)
    }

    fn sync_gauges(&self) {
        self.metrics
            .num_requests_running
            .store(self.running.len() as i64, Ordering::Relaxed);
        self.metrics
            .num_requests_waiting
            .store(self.waiting.len() as i64, Ordering::Relaxed);
    }

    /// Enqueue a newly submitted request into `waiting` and update `vllm:num_requests_waiting`.
    pub fn enqueue(
        &mut self,
        mut req: GenerateRequest,
        tx: mpsc::UnboundedSender<Result<TokenDelta>>,
    ) -> Result<u64> {
        if req.prompt_tokens.is_empty() {
            return Err(EngineError::Config {
                field: "prompt_tokens".to_owned(),
                reason: "prompt cannot be empty".to_owned(),
            });
        }
        let max_len = self.kv_cache.geometry().max_model_len;
        if req.prompt_tokens.len() > max_len {
            return Err(EngineError::Capacity(format!(
                "prompt length {} exceeds max_model_len {max_len}",
                req.prompt_tokens.len()
            )));
        }
        if req.seed.is_none() {
            req.seed = Some(crate::next_random_seed());
        }
        let seq_id = self.next_seq_id;
        self.next_seq_id += 1;
        let tokens = req.prompt_tokens.clone();
        self.waiting.push_back(SequenceState {
            seq_id,
            req,
            tokens,
            prefill_cursor: 0,
            cached_tokens: 0,
            generated_tokens: 0,
            pending_drafts: Vec::new(),
            pending_draft_logits: Vec::new(),
            pending_draft_log_q_max: Vec::new(),
            pending_verify_cap: self.cfg.num_spec_tokens,
            ema_accept_rate: 0.65,
            accept_beta_alpha: 1.30,
            accept_beta_beta: 0.70,
            accumulated_prompt_logprobs: None,
            prev_chunk_last_logits: None,
            tx,
        });
        self.sync_gauges();
        Ok(seq_id)
    }

    /// Immediately evict disconnected requests (e.g. client closed stream at Purrformance deadline)
    /// so `vllm:num_requests_{running,waiting}` return cleanly to `0`, returning all reaped `seq_id`s.
    pub fn reap_cancelled_ids(&mut self) -> Vec<u64> {
        let mut reaped_ids = Vec::new();
        let mut i = 0;
        while i < self.waiting.len() {
            if self.waiting[i].is_client_disconnected() {
                if let Some(removed) = self.waiting.remove(i) {
                    reaped_ids.push(removed.seq_id);
                }
            } else {
                i += 1;
            }
        }

        let mut j = 0;
        while j < self.running.len() {
            if self.running[j].is_client_disconnected() {
                let removed = self.running.remove(j);
                self.kv_cache.release_sequence(removed.seq_id);
                reaped_ids.push(removed.seq_id);
            } else {
                j += 1;
            }
        }
        if !reaped_ids.is_empty() {
            self.dropped_seq_ids.extend_from_slice(&reaped_ids);
            self.stats.aborted_requests += reaped_ids.len() as u64;
            self.sync_gauges();
        }
        reaped_ids
    }

    pub fn reap_cancelled(&mut self) -> usize {
        self.reap_cancelled_ids().len()
    }

    /// Fail one active sequence with `err`, freeing its KV blocks and updating running/waiting gauges.
    pub fn fail_sequence(&mut self, seq_id: u64, err_msg: String) -> bool {
        if let Some(pos) = self.running.iter().position(|s| s.seq_id == seq_id) {
            let removed = self.running.remove(pos);
            self.kv_cache.release_sequence(removed.seq_id);
            self.dropped_seq_ids.push(removed.seq_id);
            let _ = removed.tx.send(Err(EngineError::Capacity(err_msg)));
            self.stats.aborted_requests += 1;
            self.sync_gauges();
            return true;
        }
        false
    }

    /// Fail all active running sequences (e.g. fatal step/CUDA/comm error), returning their `seq_id`s
    /// so callers release per-sequence state and gauges return to `0` without hanging or spinning.
    pub fn fail_all_running(&mut self, err_msg: &str) -> Vec<u64> {
        let mut failed_ids = Vec::with_capacity(self.running.len());
        let drained: Vec<SequenceState> = self.running.drain(..).collect();
        for seq in drained {
            failed_ids.push(seq.seq_id);
            self.kv_cache.release_sequence(seq.seq_id);
            let _ = seq
                .tx
                .send(Err(EngineError::Capacity(err_msg.to_owned())));
        }
        if !failed_ids.is_empty() {
            self.dropped_seq_ids.extend_from_slice(&failed_ids);
            self.stats.aborted_requests += failed_ids.len() as u64;
            self.sync_gauges();
        }
        failed_ids
    }

    /// Admit waiting requests up to `max_num_seqs`, allowing short requests to cut in ahead
    /// of long cold prompts when a long prefill is active (`prefill-yield-short-requests`).
    pub fn admit_waiting(&mut self) {
        self.admit_waiting_with_swa_cap(&|_| None);
    }

    /// Admit waiting requests with an optional SWA prefix-snapshot verifier callback that caps
    /// prefix-cache hits to the longest boundary with verified SWA state (`Some(0)` forces full
    /// recompute when no SWA snapshot matches, preventing silent SWA ring corruption).
    pub fn admit_waiting_with_swa_cap(
        &mut self,
        swa_cap_fn: &dyn Fn(&[(u32, usize)]) -> Option<usize>,
    ) {
        self.admit_waiting_with_swa_hash_cap(&|matched| {
            let plain: Vec<(u32, usize)> = matched.iter().map(|&(b, _, t)| (b, t)).collect();
            swa_cap_fn(&plain)
        });
    }

    /// Admit waiting requests with a `(phys_blk, block_hash, cached_tokens)` SWA snapshot verifier
    /// callback so recycled physical blocks can never match an evicted block's SWA snapshot.
    pub fn admit_waiting_with_swa_hash_cap(
        &mut self,
        swa_cap_fn: &dyn Fn(&[(u32, u64, usize)]) -> Option<usize>,
    ) {
        let has_active_decode = self.running.iter().any(|s| !s.is_prefilling());
        let active_chunk_limit = self.cfg.active_prefill_chunk_limit(has_active_decode);
        let has_long_prefill_running = self
            .running
            .iter()
            .any(|s| s.remaining_prefill() > active_chunk_limit);

        while self.running.len() < self.cfg.max_num_seqs && !self.waiting.is_empty() {
            // Pick a short request first when a long cold prefill is active (bounded admission).
            let pick_idx = if has_long_prefill_running {
                self.waiting
                    .iter()
                    .position(|s| s.prompt_len() <= self.cfg.short_prompt_threshold)
                    .unwrap_or(0)
            } else {
                0
            };

            let mut seq = self.waiting.remove(pick_idx).expect("valid waiting idx");
            if pick_idx > 0 {
                self.stats.short_request_cut_ins += 1;
            }

            // Skip prefix-cache reads on `prompt_logprobs` requests (`kld_vllm.py:57`).
            let skip_prefix = seq.req.prompt_logprobs.is_some();
            let max_cached_tokens = if skip_prefix {
                None
            } else {
                let matched = self.kv_cache.peek_prefix_matches_with_hash(
                    &seq.req.prompt_tokens,
                    seq.req.cache_salt.as_deref(),
                );
                if matched.is_empty() {
                    None
                } else {
                    swa_cap_fn(&matched)
                }
            };
            match self.kv_cache.allocate_sequence_capped(
                seq.seq_id,
                &seq.req.prompt_tokens,
                seq.req.cache_salt.as_deref(),
                skip_prefix,
                max_cached_tokens,
                &self.metrics,
            ) {
                Ok(kv_state) => {
                    seq.cached_tokens = kv_state.cached_tokens;
                    seq.prefill_cursor = kv_state.cached_tokens;
                    self.running.push(seq);
                }
                Err(EngineError::Capacity(_)) if !self.running.is_empty() => {
                    // Temporarily out of KV blocks while other requests run -> re-queue at front.
                    self.waiting.push_front(seq);
                    break;
                }
                Err(err) => {
                    self.dropped_seq_ids.push(seq.seq_id);
                    let _ = seq.tx.send(Err(err));
                }
            }
        }
        self.sync_gauges();
    }

    /// Prepare the next CPU-side `StepPlan` (decoupled from GPU execution for CPU-GPU overlap).
    pub fn prepare_next_step(&mut self) -> Option<StepPlan> {
        self.prepare_next_step_with_swa_hash_cap(&|_| None)
    }

    /// Prepare the next CPU-side `StepPlan`, applying `swa_cap_fn` during waiting-queue admission.
    pub fn prepare_next_step_with_swa_cap(
        &mut self,
        swa_cap_fn: &dyn Fn(&[(u32, usize)]) -> Option<usize>,
    ) -> Option<StepPlan> {
        self.prepare_next_step_with_swa_hash_cap(&|matched| {
            let plain: Vec<(u32, usize)> = matched.iter().map(|&(b, _, t)| (b, t)).collect();
            swa_cap_fn(&plain)
        })
    }

    /// Prepare the next CPU-side `StepPlan`, verifying `(phys_blk, block_hash, cached_tokens)` during admission.
    pub fn prepare_next_step_with_swa_hash_cap(
        &mut self,
        swa_cap_fn: &dyn Fn(&[(u32, u64, usize)]) -> Option<usize>,
    ) -> Option<StepPlan> {
        self.reap_cancelled();
        self.admit_waiting_with_swa_hash_cap(swa_cap_fn);
        if self.running.is_empty() {
            return None;
        }

        let mut prefilling_indices: Vec<usize> = Vec::new();
        let mut decoding_indices: Vec<usize> = Vec::new();
        for (idx, seq) in self.running.iter().enumerate() {
            if seq.is_prefilling() {
                prefilling_indices.push(idx);
            } else {
                decoding_indices.push(idx);
            }
        }

        let has_active_decode = !decoding_indices.is_empty();
        let active_chunk_limit = self.cfg.active_prefill_chunk_limit(has_active_decode);
        let short_prefill_idx = prefilling_indices
            .iter()
            .copied()
            .find(|&i| self.running[i].remaining_prefill() <= self.cfg.short_prompt_threshold);
        let long_prefill_idx = prefilling_indices
            .iter()
            .copied()
            .find(|&i| self.running[i].remaining_prefill() > active_chunk_limit);

        // Bounded prefill yield (`prefill-yield-short-requests`):
        // 1) If a short prompt is waiting to prefill alongside a long cold prefill, let it cut in.
        // 2) If active decode streams exist while a long cold prefill is running, use the smaller
        //    `decode_yield_prefill_chunk_size` (512) and interleave decode steps after
        //    `yield_every_chunks` prefill chunks (up to `max_consecutive_yields`).
        let should_yield_to_decode = has_active_decode
            && short_prefill_idx.is_none()
            && !prefilling_indices.is_empty()
            && long_prefill_idx.is_some()
            && self.prefill_chunks_since_decode >= self.cfg.yield_every_chunks
            && self.consecutive_yields < self.cfg.max_consecutive_yields;

        if !prefilling_indices.is_empty() && !should_yield_to_decode {
            return Some(self.prepare_prefill_step_plan(
                &prefilling_indices,
                has_active_decode,
                active_chunk_limit,
                short_prefill_idx,
                long_prefill_idx,
            ));
        }

        if decoding_indices.is_empty() {
            return None;
        }
        self.prepare_decode_verify_step_plan(&decoding_indices, should_yield_to_decode)
    }

    fn prepare_prefill_step_plan(
        &mut self,
        prefilling_indices: &[usize],
        has_active_decode: bool,
        active_chunk_limit: usize,
        short_prefill_idx: Option<usize>,
        long_prefill_idx: Option<usize>,
    ) -> StepPlan {
        let chosen_idx = if let Some(si) = short_prefill_idx {
            if long_prefill_idx.is_some() {
                self.stats.short_request_cut_ins += 1;
            }
            si
        } else {
            prefilling_indices[0]
        };

        let batch_mode = self.cfg.batch_prefill_enabled && prefilling_indices.len() > 1;
        let total_budget = if batch_mode {
            self.cfg.prefill_chunk_size.max(1)
        } else {
            active_chunk_limit
        };
        let can_batch_primary =
            batch_mode && self.running[chosen_idx].req.prompt_logprobs.is_none();

        let mut entries = if can_batch_primary {
            self.allocate_batched_prefill_entries(prefilling_indices, chosen_idx, total_budget)
        } else {
            Vec::new()
        };
        if entries.is_empty() {
            let entry = self.build_prefill_entry(
                chosen_idx,
                total_budget,
                if batch_mode { false } else { has_active_decode },
            );
            entries.push(entry);
        }

        self.prefill_chunks_since_decode += 1;
        self.consecutive_yields = 0;
        self.stats.prefill_steps += 1;

        let total_chunk_len: usize = entries.iter().map(|e| e.token_ids.len()).sum();
        let graph_bucket_rows = self.cfg.select_graph_bucket(total_chunk_len);
        let padding_mask = vec![0u8; graph_bucket_rows.unwrap_or(total_chunk_len)];
        self.finalize_step_plan(
            StepKind::PrefillChunk,
            entries,
            padding_mask,
            graph_bucket_rows,
            false,
        )
    }

    /// Short-first water-filling fair-share across batchable prefill sequences so
    /// concurrent streams finish prefill together instead of starving behind Seq 0.
    fn allocate_batched_prefill_entries(
        &self,
        prefilling_indices: &[usize],
        chosen_idx: usize,
        total_budget: usize,
    ) -> Vec<StepSeqEntry> {
        let mut candidates =
            Vec::with_capacity(prefilling_indices.len().min(self.cfg.max_num_seqs));
        candidates.push(chosen_idx);
        for &idx in prefilling_indices {
            if idx == chosen_idx || self.running[idx].req.prompt_logprobs.is_some() {
                continue;
            }
            if candidates.len() >= self.cfg.max_num_seqs {
                break;
            }
            candidates.push(idx);
        }

        let mut allocs = vec![0usize; candidates.len()];
        let mut rem_budget = total_budget;

        // 1) Allocate short prompts (<= short_prompt_threshold) in full first.
        for (slot, &idx) in candidates.iter().enumerate() {
            if rem_budget == 0 {
                break;
            }
            let rem = self.running[idx].remaining_prefill();
            if rem <= self.cfg.short_prompt_threshold {
                let take = rem.min(rem_budget);
                allocs[slot] = take;
                rem_budget -= take;
            }
        }

        // 2) Fair-share remaining budget across long prefill sequences.
        self.distribute_long_prefill_budget(&candidates, &mut allocs, &mut rem_budget);

        candidates
            .iter()
            .enumerate()
            .filter(|&(slot, _)| allocs[slot] > 0)
            .map(|(slot, &idx)| self.build_prefill_entry(idx, allocs[slot], false))
            .collect()
    }

    fn distribute_long_prefill_budget(
        &self,
        candidates: &[usize],
        allocs: &mut [usize],
        rem_budget: &mut usize,
    ) {
        let long_slots: Vec<usize> = candidates
            .iter()
            .enumerate()
            .filter(|&(slot, &idx)| allocs[slot] == 0 && self.running[idx].remaining_prefill() > 0)
            .map(|(slot, _)| slot)
            .collect();
        if long_slots.is_empty() || *rem_budget == 0 {
            return;
        }

        let bs = self.kv_cache.geometry().block_size.max(1);
        let align = if self.kv_cache.geometry().is_v4_c128() {
            2 * bs
        } else {
            bs
        };
        let total_long_rem: usize = long_slots
            .iter()
            .map(|&s| self.running[candidates[s]].remaining_prefill())
            .sum();
        if total_long_rem <= *rem_budget {
            for &slot in &long_slots {
                allocs[slot] = self.running[candidates[slot]].remaining_prefill();
            }
            return;
        }

        let base_raw = *rem_budget / long_slots.len();
        let base = if base_raw >= align {
            (base_raw / align) * align
        } else {
            base_raw.max(1)
        };
        for &slot in &long_slots {
            if *rem_budget == 0 {
                break;
            }
            let rem = self.running[candidates[slot]].remaining_prefill();
            let take = rem.min(base).min(*rem_budget);
            allocs[slot] = take;
            *rem_budget -= take;
        }

        // Distribute leftover budget in `align`-sized steps round-robin.
        while *rem_budget > 0 {
            let mut progressed = false;
            for &slot in &long_slots {
                if *rem_budget == 0 {
                    break;
                }
                let rem = self.running[candidates[slot]]
                    .remaining_prefill()
                    .saturating_sub(allocs[slot]);
                if rem == 0 {
                    continue;
                }
                let step = if *rem_budget >= align {
                    rem.min(align)
                } else {
                    rem.min(*rem_budget)
                };
                if step > 0 {
                    allocs[slot] += step;
                    *rem_budget -= step;
                    progressed = true;
                }
            }
            if !progressed {
                break;
            }
        }
    }

    fn prepare_decode_verify_step_plan(
        &mut self,
        decoding_indices: &[usize],
        should_yield_to_decode: bool,
    ) -> Option<StepPlan> {
        if should_yield_to_decode {
            self.stats.prefill_yields_to_decode += 1;
            self.consecutive_yields += 1;
        }
        self.prefill_chunks_since_decode = 0;

        let planned_caps = self.plan_clamped_verify_caps(decoding_indices);

        // Pre-ensure KV block capacity for each sequence's exact packed length `1 + cap_r`.
        let mut decode_plans: Vec<(u64, usize, usize)> = Vec::with_capacity(planned_caps.len());
        for (seq_id, draft_count, cap, _) in planned_caps {
            let Some(seq) = self.running.iter().find(|s| s.seq_id == seq_id) else {
                continue;
            };
            let start_pos = seq.tokens.len().saturating_sub(1);
            let need_tokens =
                (start_pos + 1 + cap).min(self.kv_cache.geometry().max_model_len);
            if let Err(err) = self.kv_cache.ensure_capacity(seq_id, need_tokens) {
                let msg = err.to_string();
                self.fail_sequence(seq_id, msg);
            } else {
                decode_plans.push((seq_id, draft_count, cap));
            }
        }
        if decode_plans.is_empty() {
            return None;
        }

        let mut entries = Vec::with_capacity(decode_plans.len());
        let mut active_rows = 0usize;
        for (seq_id, draft_count, cap) in decode_plans {
            if let Some((entry, entry_len)) = self.build_decode_verify_entry(seq_id, draft_count, cap)
            {
                active_rows += entry_len;
                entries.push(entry);
            }
        }

        let graph_bucket_rows = self.cfg.select_graph_bucket(active_rows);
        let bucket = graph_bucket_rows.unwrap_or(active_rows);
        let mut padding_mask = vec![0u8; bucket];
        for slot in padding_mask.iter_mut().take(bucket).skip(active_rows) {
            *slot = 1;
        }

        self.stats.decode_steps += 1;
        Some(self.finalize_step_plan(
            StepKind::DecodeVerify,
            entries,
            padding_mask,
            graph_bucket_rows,
            should_yield_to_decode,
        ))
    }

    /// Pre-compute packed verify caps and defensively clamp `sum_r (1 + cap_r) <= max_verify_rows`
    /// (`EdgeAgent` 24-row CUDA graph ceiling) before KV capacity check so a newly prefilled
    /// sequence joining an active decode batch can never push verify rows out of CUDA graphs.
    fn plan_clamped_verify_caps(&self, decoding_indices: &[usize]) -> Vec<(u64, usize, usize, f32)> {
        let n_spec = self.cfg.num_spec_tokens;
        let has_any_drafts = decoding_indices
            .iter()
            .any(|&i| !self.running[i].pending_drafts.is_empty());

        let mut planned_caps = Vec::with_capacity(decoding_indices.len());
        for &idx in decoding_indices {
            let seq = &self.running[idx];
            let draft_count = if has_any_drafts && n_spec > 0 {
                seq.pending_drafts.len().min(n_spec)
            } else {
                0
            };
            let cap = if draft_count == 0 {
                0
            } else {
                seq.pending_verify_cap.min(draft_count)
            };
            planned_caps.push((seq.seq_id, draft_count, cap, seq.ema_accept_rate));
        }

        let max_verify_budget = self.cfg.max_verify_rows.max(planned_caps.len());
        let mut total_planned_rows: usize = planned_caps.iter().map(|&(_, _, cap, _)| 1 + cap).sum();
        while total_planned_rows > max_verify_budget {
            let victim = planned_caps
                .iter()
                .enumerate()
                .filter(|(_, &(_, _, cap, _))| cap > 0)
                .min_by(|(ia, &(_, _, ca, ea)), (ib, &(_, _, cb, eb))| {
                    ea.total_cmp(&eb)
                        .then_with(|| cb.cmp(&ca))
                        .then_with(|| ib.cmp(ia))
                })
                .map(|(i, _)| i);
            let Some(v_idx) = victim else {
                break;
            };
            planned_caps[v_idx].2 -= 1;
            total_planned_rows -= 1;
        }
        planned_caps
    }

    fn build_decode_verify_entry(
        &self,
        seq_id: u64,
        draft_count: usize,
        cap: usize,
    ) -> Option<(StepSeqEntry, usize)> {
        let seq = self.running.iter().find(|s| s.seq_id == seq_id)?;
        let last_tok = *seq.tokens.last().expect("non-empty tokens");
        let start_pos = seq.tokens.len().saturating_sub(1);
        let entry_len = 1 + cap;

        let mut token_ids = Vec::with_capacity(entry_len);
        let mut positions = Vec::with_capacity(entry_len);
        token_ids.push(last_tok);
        positions.push(start_pos as i64);

        // Preserve full `draft_tokens` (even when `cap == 0`) so `record_spec_decode_metrics`
        // counts confgate-gated steps in `vllm:spec_decode_num_drafts_total` accurately.
        let drafts: Vec<u32> = seq.pending_drafts[..draft_count].to_vec();
        for (d_idx, &tok) in drafts.iter().take(cap).enumerate() {
            token_ids.push(tok);
            positions.push((start_pos + 1 + d_idx) as i64);
        }

        let (swa_ring_slot, block_table) = self.kv_ring_slot_and_block_table(seq_id);
        let max_valid_count = entry_len.min(
            self.kv_cache
                .geometry()
                .max_model_len
                .saturating_sub(start_pos),
        );
        let (mut cr1_slot_mapping, mut compressed_slot_mapping) =
            self.compute_slot_mappings(seq_id, start_pos, max_valid_count);
        cr1_slot_mapping.resize(entry_len, -1);
        compressed_slot_mapping.resize(entry_len, -1);

        let entry = StepSeqEntry {
            seq_id,
            prompt_len: seq.prompt_len(),
            cached_tokens: seq.cached_tokens,
            start_pos,
            token_ids,
            positions,
            seq_len: start_pos + entry_len,
            swa_ring_slot,
            block_table,
            cr1_slot_mapping,
            compressed_slot_mapping,
            cached_block_hash: None,
            cached_swa_block_hashes: Vec::new(),
            repeat_block_hash: None,
            full_block_hash: None,
            prefill_swa_captures: Vec::new(),
            is_prefill_final: false,
            draft_tokens: drafts,
            verify_cap: cap,
            temperature: seq.req.temperature,
            seed: seq.req.seed,
            logprobs: seq.req.logprobs,
            top_logprobs: seq.req.top_logprobs,
            prompt_logprobs: None,
            ignore_eos: seq.req.ignore_eos,
            min_tokens: seq.req.min_tokens,
            max_tokens: seq.req.max_tokens,
            generated_so_far: seq.generated_tokens,
        };
        Some((entry, entry_len))
    }

    fn finalize_step_plan(
        &mut self,
        kind: StepKind,
        entries: Vec<StepSeqEntry>,
        padding_mask: Vec<u8>,
        graph_bucket_rows: Option<usize>,
        yielded_long_prefill: bool,
    ) -> StepPlan {
        let step_id = self.next_step_id;
        self.next_step_id += 1;
        self.stats.steps_scheduled += 1;
        let pending_cow_copies = self
            .pending_cow_copies
            .drain(..)
            .map(|c| (c.src_block.0, c.dst_block.0, c.valid_tokens))
            .collect();
        let pending_swa_captures: Vec<SwaPageCapture> =
            self.pending_swa_captures.drain(..).collect();
        StepPlan {
            step_id,
            kind,
            entries,
            padding_mask,
            graph_bucket_rows,
            yielded_long_prefill,
            pending_cow_copies,
            pending_swa_captures,
        }
    }

    fn kv_ring_slot_and_block_table(&self, seq_id: u64) -> (usize, Vec<u32>) {
        self.kv_cache
            .seq_state(seq_id)
            .map(|kv| {
                (
                    kv.swa_ring_slot,
                    kv.block_table.iter().map(|b| b.0).collect::<Vec<u32>>(),
                )
            })
            .unwrap_or((0, Vec::new()))
    }

    fn compute_slot_mappings(&self, seq_id: u64, start: usize, count: usize) -> (Vec<i64>, Vec<i64>) {
        let is_v4_c128 = self.kv_cache.geometry().is_v4_c128();
        let cr1_slot_mapping = if is_v4_c128 {
            self.kv_cache
                .compressed_slot_mapping_for_range(seq_id, start, count, 128)
                .unwrap_or_default()
        } else {
            self.kv_cache
                .slot_mapping_for_range(seq_id, start, count)
                .unwrap_or_default()
        };
        let compressed_slot_mapping = self
            .kv_cache
            .compressed_slot_mapping_for_range(
                seq_id,
                start,
                count,
                if is_v4_c128 { 4 } else { 2 },
            )
            .unwrap_or_default();
        (cr1_slot_mapping, compressed_slot_mapping)
    }

    fn build_prefill_entry(
        &self,
        seq_idx: usize,
        max_chunk_tokens: usize,
        has_active_decode: bool,
    ) -> StepSeqEntry {
        let seq = &self.running[seq_idx];
        let seq_id = seq.seq_id;
        let start = seq.prefill_cursor;
        let remaining = seq.remaining_prefill().min(max_chunk_tokens.max(1));
        let chunk_len = self
            .cfg
            .compute_prefill_chunk_len(has_active_decode, start, remaining);
        let end = start + chunk_len;
        let token_ids = seq.req.prompt_tokens[start..end].to_vec();
        let positions: Vec<i64> = (start..end).map(|p| p as i64).collect();
        let is_prefill_final = end >= seq.prompt_len();

        let (swa_ring_slot, block_table) = self.kv_ring_slot_and_block_table(seq_id);
        let (cr1_slot_mapping, compressed_slot_mapping) =
            self.compute_slot_mappings(seq_id, start, chunk_len);
        let skip_swa_snapshot = seq
            .req
            .cache_salt
            .as_deref()
            .is_some_and(|s| s.starts_with("nocache-"));
        let (cached_block_hash, cached_swa_block_hashes, repeat_block_hash, full_block_hash) =
            self.compute_prefill_prefix_hashes(seq, start, is_prefill_final, skip_swa_snapshot);
        let prefill_swa_captures = if skip_swa_snapshot {
            Vec::new()
        } else {
            self.collect_prefill_swa_captures(
                seq,
                swa_ring_slot,
                &block_table,
                start,
                end,
                is_prefill_final,
            )
        };

        StepSeqEntry {
            seq_id,
            prompt_len: seq.prompt_len(),
            cached_tokens: seq.cached_tokens,
            start_pos: start,
            token_ids,
            positions,
            seq_len: end,
            swa_ring_slot,
            block_table,
            cr1_slot_mapping,
            compressed_slot_mapping,
            cached_block_hash,
            cached_swa_block_hashes,
            repeat_block_hash,
            full_block_hash,
            prefill_swa_captures,
            is_prefill_final,
            draft_tokens: Vec::new(),
            verify_cap: 0,
            temperature: seq.req.temperature,
            seed: seq.req.seed,
            logprobs: seq.req.logprobs,
            top_logprobs: seq.req.top_logprobs,
            prompt_logprobs: seq.req.prompt_logprobs,
            ignore_eos: seq.req.ignore_eos,
            min_tokens: seq.req.min_tokens,
            max_tokens: seq.req.max_tokens,
            generated_so_far: seq.generated_tokens,
        }
    }

    fn compute_prefill_prefix_hashes(
        &self,
        seq: &SequenceState,
        start: usize,
        is_prefill_final: bool,
        skip_swa_snapshot: bool,
    ) -> (Option<u64>, Vec<u64>, Option<u64>, Option<u64>) {
        let bs = self.kv_cache.geometry().block_size;
        let need_swa_pages = self.cfg.sliding_window.div_ceil(bs).max(1);
        let hash_at = |blk_count: usize| {
            self.kv_cache.compute_prefix_block_hash(
                &seq.req.prompt_tokens,
                seq.req.cache_salt.as_deref(),
                blk_count,
            )
        };

        let is_prefix_resume = seq.cached_tokens > 0 && start == seq.cached_tokens;
        let cached_block_hash = if is_prefix_resume {
            hash_at(seq.cached_tokens / bs)
        } else {
            None
        };
        let cached_swa_block_hashes = if is_prefix_resume {
            let cached_blocks = seq.cached_tokens / bs;
            let pages = need_swa_pages.min(cached_blocks);
            ((cached_blocks + 1 - pages)..=cached_blocks)
                .filter_map(hash_at)
                .collect()
        } else {
            Vec::new()
        };
        let repeat_block_hash = if is_prefill_final && !skip_swa_snapshot {
            hash_at(seq.prompt_len().saturating_sub(1) / bs)
        } else {
            None
        };
        let full_block_hash =
            if is_prefill_final && !skip_swa_snapshot && seq.prompt_len() % bs == 0 {
                hash_at(seq.prompt_len() / bs)
            } else {
                None
            };
        (
            cached_block_hash,
            cached_swa_block_hashes,
            repeat_block_hash,
            full_block_hash,
        )
    }

    fn collect_prefill_swa_captures(
        &self,
        seq: &SequenceState,
        swa_ring_slot: usize,
        block_table: &[u32],
        start: usize,
        end: usize,
        is_prefill_final: bool,
    ) -> Vec<SwaPageCapture> {
        let bs = self.kv_cache.geometry().block_size;
        let is_v4_c128 = self.kv_cache.geometry().is_v4_c128();
        let need_swa_pages = self.cfg.sliding_window.div_ceil(bs).max(1);

        let mut prefill_swa_captures = Vec::new();
        let mut captured_blocks: Vec<usize> = Vec::new();
        let mut push_capture_range = |lo_blk: usize, hi_blk: usize| {
            for blk_idx in lo_blk..hi_blk {
                if blk_idx >= block_table.len() || captured_blocks.contains(&blk_idx) {
                    continue;
                }
                if let Some(h) = self.kv_cache.compute_prefix_block_hash(
                    &seq.req.prompt_tokens,
                    seq.req.cache_salt.as_deref(),
                    blk_idx + 1,
                ) {
                    let canonical_phys = self
                        .kv_cache
                        .canonical_block_for_hash(BlockHash(h))
                        .map(|b| b.0)
                        .unwrap_or(block_table[blk_idx]);
                    captured_blocks.push(blk_idx);
                    prefill_swa_captures.push(SwaPageCapture {
                        swa_ring_slot,
                        logical_block: blk_idx,
                        phys_block: canonical_phys,
                        block_hash: h,
                    });
                }
            }
        };

        if is_prefill_final {
            let end_full_blocks = end / bs;
            if end_full_blocks > 0 {
                let span_pages = if is_v4_c128 {
                    need_swa_pages + 2
                } else {
                    need_swa_pages + 1
                };
                push_capture_range(end_full_blocks.saturating_sub(span_pages), end_full_blocks);
            }
        }

        // Capture SWA pages at explicit shared-prefix junction anchors (e.g. system prompt /
        // prior turns), as long as those SWA slots are still live in this step's SWA ring buffer.
        let align = if is_v4_c128 { 2 * bs } else { bs };
        let swa_ring_safe_span = self.cfg.prefill_chunk_size.saturating_sub(need_swa_pages * bs);
        for &raw_j in &seq.req.prefix_junction_anchors {
            let j_tok = (raw_j / align) * align;
            let j_blks = j_tok / bs;
            if j_blks == 0 || j_tok > end {
                continue;
            }
            let in_this_chunk = j_tok > start;
            let still_in_ring =
                is_prefill_final && end.saturating_sub(j_tok) <= swa_ring_safe_span;
            if in_this_chunk || still_in_ring {
                push_capture_range(j_blks.saturating_sub(need_swa_pages), j_blks);
            }
        }
        prefill_swa_captures
    }

    /// Finish a request normally: release KV blocks (retaining cached prefix), update gauges & success counter.
    pub fn finish_sequence(&mut self, seq_id: u64, count_success: bool) {
        if let Some(pos) = self.running.iter().position(|s| s.seq_id == seq_id) {
            let removed = self.running.remove(pos);
            self.kv_cache.release_sequence(removed.seq_id);
            if count_success {
                self.metrics
                    .request_success_total
                    .fetch_add(1, Ordering::Relaxed);
            }
            self.sync_gauges();
        }
    }
}
