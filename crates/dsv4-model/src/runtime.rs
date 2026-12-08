// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! `Dsv4Engine` step executor, `ThinkingFilter`, and `Dsv4Runtime` (`InferenceRuntime` facade).

use crate::cuda_graph::ExecutionMode;
use crate::drafter::{
    allocate_edgeagent_draft_widths, extract_prompt_logprobs_pos, extract_top_logprobs,
    fused_markov_step_reduce, record_spec_decode_metrics, rejection_sample_greedy,
    rejection_sample_stochastic, sample_categorical, softmax_with_temperature, ConfGateConfig,
    DsparkDrafter, DraftStepReport, RejectionResult, StepRng,
};
use crate::pipeline::{
    profile_timing_enabled, Dsv4Pipeline, ForwardStepInput, ForwardStepReport, LmHeadMode,
    LM_HEAD_AG_CHUNK_ROWS,
};
use crate::scheduler::{Scheduler, SequenceState};
use crate::tp::{
    DraftSeqInput, StepKind, StepPlan, StepSeqEntry, SwaPageCapture, TpControlChannel,
};
use crate::{
    GenerateRequest, InferenceRuntime, PromptLogprobEntry, TokenDelta, TopLogprobEntry,
};
use dsv4_core::{EngineConfig, EngineError, MetricsRegistry, ModelConfig, Result};
use dsv4_loader::ChatTokenizer;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use tokio::sync::{mpsc, Notify};

const THINK_OPEN: &str = "<think>";
const THINK_CLOSE: &str = "</think>";

/// Environment variable specifying an optional rank-0 JSONL shadow-capture output path for
/// `confgate_fit.py` (`{"logq":[...],"cap":...,"accepted":...,"drafts":...,"t":...}` on `B=1` steps).
pub const CONFGATE_LOG_ENV_VAR: &str = "DSV4_CONF_LOG";

fn append_conf_log_record(
    writer: &mut std::io::BufWriter<std::fs::File>,
    log_q_max: &[f32],
    cap: usize,
    accepted: usize,
    drafts: usize,
) {
    use std::io::Write;
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs_f64())
        .unwrap_or(0.0);
    let mut line = String::with_capacity(64 + log_q_max.len() * 12);
    line.push_str("{\"logq\":[");
    for (i, &v) in log_q_max.iter().enumerate() {
        if i > 0 {
            line.push(',');
        }
        let finite = if v.is_finite() { v } else { -30.0 };
        let _ = std::fmt::Write::write_fmt(&mut line, format_args!("{finite:.6}"));
    }
    let _ = std::fmt::Write::write_fmt(
        &mut line,
        format_args!(
            "],\"cap\":{cap},\"accepted\":{accepted},\"drafts\":{drafts},\"t\":{t:.6}}}\n"
        ),
    );
    if let Err(err) = writer
        .write_all(line.as_bytes())
        .and_then(|_| writer.flush())
    {
        tracing::warn!(error = %err, "failed writing DSV4_CONF_LOG shadow record");
    }
}

pub type RawEncoderFn = Arc<dyn Fn(&str, bool) -> Result<Vec<u32>> + Send + Sync>;

/// Filters `<think>...</think>` spans and enforces the strict zero-leak thinking-off contract:
/// when `enable_thinking == false`, emits zero `is_thinking` tokens and strips any `<think>`/`</think>`.
#[derive(Debug, Default, Clone)]
pub struct ThinkingFilter {
    enable_thinking: bool,
    in_think: bool,
    pending_buf: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FilteredPiece {
    pub text: String,
    pub is_thinking: bool,
}

impl ThinkingFilter {
    /// Creates a new thinking-span filter.
    ///
    /// When `enable_thinking == true`, DeepSeek V4 Flash's chat template ends the assistant prompt
    /// with `<think>`, so generation starts ALREADY inside the thinking span (`in_think = true`).
    /// Any redundant `<think>` emitted inside a thinking span is stripped cleanly so both
    /// prompt-opened (`"plan</think>answer"`) and explicitly-opened (`"<think>plan</think>answer"`)
    /// streams separate `reasoning_content` and `content` cleanly.
    pub fn new(enable_thinking: bool) -> Self {
        Self {
            enable_thinking,
            in_think: enable_thinking,
            pending_buf: String::new(),
        }
    }

    pub fn push_piece(&mut self, raw: &str) -> Vec<FilteredPiece> {
        self.pending_buf.push_str(raw);
        let mut out = Vec::new();
        loop {
            let progressed = if self.in_think {
                self.push_inside_think(&mut out)
            } else {
                self.push_outside_think(&mut out)
            };
            if !progressed {
                break;
            }
        }
        out
    }

    fn consume_prefix_before_tag(&mut self, pos: usize, tag_len: usize) -> String {
        let before = self.pending_buf[..pos].to_owned();
        let after = self.pending_buf[pos + tag_len..].to_owned();
        self.pending_buf = after;
        before
    }

    fn emit_trailing_non_tag(
        &mut self,
        out: &mut Vec<FilteredPiece>,
        is_thinking: bool,
        emit_enabled: bool,
    ) {
        let hold = trailing_tag_prefix_len(&self.pending_buf, &[THINK_OPEN, THINK_CLOSE]);
        let emit_len = self.pending_buf.len() - hold;
        if emit_len > 0 {
            let emit = self.pending_buf[..emit_len].to_owned();
            self.pending_buf.drain(..emit_len);
            if emit_enabled {
                out.push(FilteredPiece {
                    text: emit,
                    is_thinking,
                });
            }
        }
    }

    fn push_outside_think(&mut self, out: &mut Vec<FilteredPiece>) -> bool {
        if let Some(pos) = self.pending_buf.find(THINK_OPEN) {
            let before = self.consume_prefix_before_tag(pos, THINK_OPEN.len());
            if !before.is_empty() {
                out.push(FilteredPiece {
                    text: before.replace(THINK_CLOSE, ""),
                    is_thinking: false,
                });
            }
            self.in_think = true;
            return true;
        }
        if let Some(pos) = self.pending_buf.find(THINK_CLOSE) {
            let before = self.consume_prefix_before_tag(pos, THINK_CLOSE.len());
            if !before.is_empty() {
                out.push(FilteredPiece {
                    text: before,
                    is_thinking: false,
                });
            }
            return true;
        }
        self.emit_trailing_non_tag(out, false, true);
        false
    }

    fn push_inside_think(&mut self, out: &mut Vec<FilteredPiece>) -> bool {
        let close_pos = self.pending_buf.find(THINK_CLOSE);
        let open_pos = self.pending_buf.find(THINK_OPEN);
        match (close_pos, open_pos) {
            (Some(cpos), Some(opos)) if opos < cpos => {
                let before = self.consume_prefix_before_tag(opos, THINK_OPEN.len());
                if self.enable_thinking && !before.is_empty() {
                    out.push(FilteredPiece {
                        text: before,
                        is_thinking: true,
                    });
                }
                true
            }
            (Some(cpos), _) => {
                let inside = self.consume_prefix_before_tag(cpos, THINK_CLOSE.len());
                if self.enable_thinking && !inside.is_empty() {
                    out.push(FilteredPiece {
                        text: inside,
                        is_thinking: true,
                    });
                }
                self.in_think = false;
                true
            }
            (None, Some(opos)) => {
                let before = self.consume_prefix_before_tag(opos, THINK_OPEN.len());
                if self.enable_thinking && !before.is_empty() {
                    out.push(FilteredPiece {
                        text: before,
                        is_thinking: true,
                    });
                }
                true
            }
            (None, None) => {
                self.emit_trailing_non_tag(out, true, self.enable_thinking);
                false
            }
        }
    }

    pub fn flush(&mut self) -> Vec<FilteredPiece> {
        let mut out = Vec::new();
        if !self.pending_buf.is_empty() {
            let tail = std::mem::take(&mut self.pending_buf)
                .replace(THINK_OPEN, "")
                .replace(THINK_CLOSE, "");
            if !tail.is_empty() && (!self.in_think || self.enable_thinking) {
                out.push(FilteredPiece {
                    text: tail,
                    is_thinking: self.in_think && self.enable_thinking,
                });
            }
        }
        out
    }
}

const MAX_UTF8_TOKEN_WINDOW: usize = 8;

/// Incremental UTF-8-safe streaming token decoder.
///
/// Buffers consecutive tokens across split multi-byte UTF-8 boundaries (avoiding spurious `U+FFFD`
/// replacement characters when BPE tokens split a 2/3/4-byte codepoint) while explicitly
/// preserving `<think>` and `</think>` special tokens for `ThinkingFilter` without leaking
/// other special tokens (EOS/BOS/PAD).
#[derive(Debug, Default, Clone)]
pub struct IncrementalTokenDecoder {
    pending_tokens: Vec<u32>,
    emitted_prefix_len: usize,
}

impl IncrementalTokenDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_token(&mut self, tok: u32, tokenizer: &dyn ChatTokenizer) -> Result<String> {
        let start_id = tokenizer.think_start_token_id();
        let end_id = tokenizer.think_end_token_id();
        if start_id == Some(tok) {
            let mut out = self.flush(tokenizer)?;
            out.push_str(THINK_OPEN);
            return Ok(out);
        }
        if end_id == Some(tok) {
            let mut out = self.flush(tokenizer)?;
            out.push_str(THINK_CLOSE);
            return Ok(out);
        }
        if start_id.is_none() || end_id.is_none() {
            if let Ok(sp) = tokenizer.decode_tokens_with_specials(&[tok]) {
                let match_open = start_id.is_none() && sp == THINK_OPEN;
                let match_close = end_id.is_none() && sp == THINK_CLOSE;
                if match_open || match_close {
                    let mut out = self.flush(tokenizer)?;
                    out.push_str(&sp);
                    return Ok(out);
                }
            }
        }

        self.pending_tokens.push(tok);
        let decoded = tokenizer.decode_tokens(&self.pending_tokens)?;
        let safe_start = floor_char_boundary(&decoded, self.emitted_prefix_len);

        if !decoded.ends_with('\u{FFFD}') || self.pending_tokens.len() >= MAX_UTF8_TOKEN_WINDOW {
            let out = decoded[safe_start..].to_owned();
            self.pending_tokens.clear();
            self.emitted_prefix_len = 0;
            return Ok(out);
        }

        let safe_end = decoded.trim_end_matches('\u{FFFD}').len();
        if safe_end > safe_start {
            let out = decoded[safe_start..safe_end].to_owned();
            self.emitted_prefix_len = safe_end;
            Ok(out)
        } else {
            Ok(String::new())
        }
    }

    pub fn flush(&mut self, tokenizer: &dyn ChatTokenizer) -> Result<String> {
        if self.pending_tokens.is_empty() {
            return Ok(String::new());
        }
        let decoded = tokenizer.decode_tokens(&self.pending_tokens)?;
        let safe_start = floor_char_boundary(&decoded, self.emitted_prefix_len);
        let out = decoded[safe_start..].to_owned();
        self.pending_tokens.clear();
        self.emitted_prefix_len = 0;
        Ok(out)
    }
}

fn floor_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.min(s.len());
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn trailing_tag_prefix_len(s: &str, tags: &[&str]) -> usize {
    let mut max_keep = 0usize;
    for tag in tags {
        let max_len = s.len().min(tag.len().saturating_sub(1));
        for k in 1..=max_len {
            if s.is_char_boundary(s.len() - k) && tag.starts_with(&s[s.len() - k..]) {
                max_keep = max_keep.max(k);
            }
        }
    }
    max_keep
}

#[derive(Debug, Clone)]
pub struct DraftProposal {
    pub draft_tokens: Vec<u32>,
    pub draft_logits: Vec<Vec<f32>>,
    pub log_q_max: Vec<f32>,
}

/// Host-accessible logit evaluation interface paired with `Dsv4Pipeline` / `DsparkDrafter`.
pub trait LogitsBackend: Send + Sync {
    fn eval_target_rows(
        &self,
        seq_tokens: &[u32],
        start_pos: usize,
        row_tokens: &[u32],
    ) -> Result<Vec<Vec<f32>>>;

    fn eval_draft_proposal(
        &self,
        seq_tokens: &[u32],
        anchor_token: u32,
        num_spec_tokens: usize,
        temperature: f32,
        seed: Option<u64>,
    ) -> Result<DraftProposal>;
}

/// Live GPU staging/readback bridge attached to `Dsv4Engine` for real checkpoint inference.
/// When `None`, `Dsv4Engine` uses `LogitsBackend` (preserving all deterministic CPU mock tests).
pub trait LiveGpuBridge: Send + Sync {
    /// Execute pending copy-on-write KV block copies `(src_block, dst_block, valid_tokens)` on GPU.
    fn execute_cow_copies(&self, copies: &[(u32, u32, usize)]) -> Result<()>;

    /// Stage target forward inputs (`input_ids`, `positions`, `padding_mask`, `cu_seqlens_q`,
    /// `seq_lens`, `token_to_req`, SWA/cr1/compressed slot mappings & block tables) into `ScratchArena`.
    fn stage_forward_inputs(&self, plan: &StepPlan, bucket_rows: usize) -> Result<()>;

    /// Synchronize main stream and read `[start_row .. start_row + count)` global argmax IDs (`4 B/row`).
    fn read_target_argmax_slice(&self, start_row: usize, count: usize) -> Result<Vec<u32>>;

    /// Synchronize main stream and read `[start_row .. start_row + count)` full-vocab FP32 logits
    /// (`total_lm_rows` is `report.lm_head_rows`, needed to de-interleave chunked TP all-gather output).
    fn read_target_logits_slice(
        &self,
        start_row: usize,
        count: usize,
        total_lm_rows: usize,
        all_gathered: bool,
    ) -> Result<Vec<Vec<f32>>>;

    /// Compute `lm_head` (plus TP `all_gather_bytes` when `tp_size > 1`) on
    /// `arena.head.final_hidden[start_row..start_row + count]` (`count <= arena.dims.lm_head_max_rows`).
    /// Rank 0 passes `readback_host = true` to synchronize and return full-vocab FP32 rows;
    /// worker ranks pass `readback_host = false` to stay in lockstep with zero D2H readback.
    fn eval_lm_head_chunk(
        &self,
        _start_row: usize,
        _count: usize,
        _readback_host: bool,
    ) -> Result<Vec<Vec<f32>>> {
        Err(EngineError::Unimplemented(
            "LiveGpuBridge::eval_lm_head_chunk",
        ))
    }

    /// Optional hook after a sequence completes its final prefill chunk (e.g. SWA tail snapshot).
    fn on_prefill_final(&self, _entry: &StepSeqEntry, _last_block_hash: Option<u64>) -> Result<()> {
        Ok(())
    }

    /// Capture one or more verified 64-token SWA pages across all backbone + 3 drafter SWA rings
    /// (used for `b - 128 .. b` prefill tail retention, decode-filled multi-turn block retention,
    /// and shared-prefix junction anchors `J`). Default no-op for mock bridges.
    fn capture_swa_pages(&self, _captures: &[SwaPageCapture]) -> Result<()> {
        Ok(())
    }

    /// Optional SWA prefix-snapshot verifier: given radix-matched `[(phys_block_id, cached_tokens)]`,
    /// returns `Some(max_verified_tokens)` (`Some(0)` if no verified snapshot matches) so live GPU
    /// prefill never skips past uninitialized SWA rings. Default `None` leaves hits uncapped.
    fn verified_swa_prefix_tokens(&self, _matched_blocks: &[(u32, usize)]) -> Option<usize> {
        None
    }

    /// Hash-aware SWA prefix-snapshot verifier keyed by `(phys_block_id, block_hash, cached_tokens)`
    /// so recycled physical blocks under heavy KV eviction never alias evicted snapshots.
    fn verified_swa_prefix_tokens_hashed(
        &self,
        matched_blocks: &[(u32, u64, usize)],
    ) -> Option<usize> {
        let plain: Vec<(u32, usize)> = matched_blocks.iter().map(|&(b, _, t)| (b, t)).collect();
        self.verified_swa_prefix_tokens(&plain)
    }

    /// Stage DSpark drafter inputs (`[anchor, mask x (n_spec-1)]`, positions, SWA metadata, step-0 Markov embed).
    fn stage_draft_inputs(
        &self,
        draft_entries: &[DraftSeqInput],
        bucket_rows: usize,
        mask_token_id: u32,
        n_spec: usize,
    ) -> Result<()>;

    /// Run sequential Markov head steps `0..n_spec` in lockstep across TP ranks, returning
    /// `(DraftProposal, confgate_cap)` for each active request.
    fn finish_draft_proposals(
        &self,
        draft_entries: &[DraftSeqInput],
        n_spec: usize,
        confgate: &ConfGateConfig,
    ) -> Result<Vec<(DraftProposal, i32)>>;

    /// Budget-aware variant of `finish_draft_proposals` honoring `EdgeAgent` `max_verify_rows`.
    fn finish_draft_proposals_budgeted(
        &self,
        draft_entries: &[DraftSeqInput],
        n_spec: usize,
        confgate: &ConfGateConfig,
        _max_verify_rows: usize,
    ) -> Result<Vec<(DraftProposal, i32)>> {
        self.finish_draft_proposals(draft_entries, n_spec, confgate)
    }

    /// Read back outputs of a single-launch persistent GPU Markov walk (`CommBackend::markov_walk_greedy`)
    /// via ONE D2H + ONE stream sync, returning bit-identical `(DraftProposal, confgate_cap)` across
    /// all TP ranks (no TCP `broadcast_caps` needed!).
    fn finish_persistent_draft_proposals(
        &self,
        draft_entries: &[DraftSeqInput],
        max_n_spec: usize,
        confgate: &ConfGateConfig,
        max_verify_rows: usize,
    ) -> Result<Vec<(DraftProposal, i32)>> {
        self.finish_draft_proposals_budgeted(draft_entries, max_n_spec, confgate, max_verify_rows)
    }

    /// Synchronize all GPU work on shutdown.
    fn synchronize(&self) -> Result<()>;

    /// Opt-in `DSV4_PROFILE_TIMING=1` hook called right after `StepPlan` is agreed (default no-op).
    fn profile_step_begin(
        &self,
        _step_id: u64,
        _kind: StepKind,
        _active_rows: usize,
        _bucket_rows: usize,
        _all_greedy: bool,
    ) {
    }

    /// Opt-in `DSV4_PROFILE_TIMING=1` hook recording the effective verify cap for the step (`None` if non-spec/prefill).
    fn profile_set_verify_cap(&self, _verify_cap: Option<usize>) {}

    /// Opt-in `DSV4_PROFILE_TIMING=1` hook recorded right before `forward_step_with_lm_head`.
    fn profile_mark_forward_start(&self) {}

    /// Opt-in `DSV4_PROFILE_TIMING=1` hook recorded right after `forward_step_with_lm_head`.
    fn profile_mark_forward_end(&self, _graph_hit: bool) {}

    /// Opt-in `DSV4_PROFILE_TIMING=1` hook recorded right after target sampling/readback finishes.
    fn profile_mark_sample_end(&self) {}

    /// Opt-in `DSV4_PROFILE_TIMING=1` hook recorded right before `drafter.run_draft_step`.
    fn profile_mark_draft_start(&self) {}

    /// Opt-in `DSV4_PROFILE_TIMING=1` hook recorded right after `drafter.run_draft_step`.
    fn profile_mark_draft_fwd_end(&self, _draft_graph_hit: bool) {}

    /// Opt-in `DSV4_PROFILE_TIMING=1` hook called at the end of `step_once` to emit the timing line.
    fn profile_step_end(&self, _draft_reqs: usize) {}
}

/// No-op `LogitsBackend` used when `Dsv4Engine` runs with a `LiveGpuBridge`.
#[derive(Debug, Default, Clone, Copy)]
pub struct UnusedLogitsBackend;

impl LogitsBackend for UnusedLogitsBackend {
    fn eval_target_rows(&self, _: &[u32], _: usize, _: &[u32]) -> Result<Vec<Vec<f32>>> {
        Err(EngineError::Unimplemented(
            "UnusedLogitsBackend::eval_target_rows (live GPU bridge should handle logits)",
        ))
    }

    fn eval_draft_proposal(
        &self,
        _: &[u32],
        _: u32,
        _: usize,
        _: f32,
        _: Option<u64>,
    ) -> Result<DraftProposal> {
        Err(EngineError::Unimplemented(
            "UnusedLogitsBackend::eval_draft_proposal (live GPU bridge should handle drafting)",
        ))
    }
}

#[derive(Debug, Clone)]
pub struct EngineStepSummary {
    pub plan: StepPlan,
    pub forward_report: ForwardStepReport,
    pub draft_reqs_executed: usize,
    pub tp_cap_mismatches: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EmitOutcome {
    Continue,
    Finished,
    Disconnected,
}

/// Token emission payload computed during fast pre-draft Phase 1 and detokenized/sent on CPU
/// in Phase 2 while the GPU executes the asynchronous `DraftStep` CUDA graph.
struct DeferredEmitToken {
    tok: u32,
    row_idx: usize,
    hit_eos: bool,
    finish_reason: Option<String>,
    enable_thinking: bool,
    prompt_tokens: usize,
    cached_tokens: usize,
    completion_tokens: usize,
}

struct DeferredVerifyEntry {
    seq_id: u64,
    swa_ring_slot: usize,
    row_cursor: usize,
    want_logprobs: bool,
    top_logprobs: usize,
    return_as_ids: bool,
    skip_swa_snapshot: bool,
    computed_len: usize,
    spec_res: Option<RejectionResult>,
    outcome: EmitOutcome,
    tokens: Vec<DeferredEmitToken>,
}

struct DeferredDecodeVerify {
    logits_all: Option<Vec<Vec<f32>>>,
    entries: Vec<DeferredVerifyEntry>,
}

/// Single-threaded deterministic step engine (driven directly in tests, by `Dsv4Runtime`, or by TP workers).
pub struct Dsv4Engine {
    pipeline: Dsv4Pipeline,
    drafter: Option<DsparkDrafter>,
    scheduler: Scheduler,
    tp_channel: Arc<dyn TpControlChannel>,
    tokenizer: Arc<dyn ChatTokenizer>,
    raw_encoder: Option<RawEncoderFn>,
    logits_backend: Arc<dyn LogitsBackend>,
    live_bridge: Option<Arc<dyn LiveGpuBridge>>,
    metrics: Arc<MetricsRegistry>,
    thinking_filters: std::collections::HashMap<u64, ThinkingFilter>,
    token_decoders: std::collections::HashMap<u64, IncrementalTokenDecoder>,
    tp_cap_mismatches_total: u64,
    conf_log: Option<std::io::BufWriter<std::fs::File>>,
}

impl Dsv4Engine {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        pipeline: Dsv4Pipeline,
        drafter: Option<DsparkDrafter>,
        scheduler: Scheduler,
        tp_channel: Arc<dyn TpControlChannel>,
        tokenizer: Arc<dyn ChatTokenizer>,
        logits_backend: Arc<dyn LogitsBackend>,
        metrics: Arc<MetricsRegistry>,
    ) -> Self {
        Self {
            pipeline,
            drafter,
            scheduler,
            tp_channel,
            tokenizer,
            raw_encoder: None,
            logits_backend,
            live_bridge: None,
            metrics,
            thinking_filters: std::collections::HashMap::new(),
            token_decoders: std::collections::HashMap::new(),
            tp_cap_mismatches_total: 0,
            conf_log: None,
        }
    }

    pub fn with_raw_encoder(mut self, encoder: RawEncoderFn) -> Self {
        self.raw_encoder = Some(encoder);
        self
    }

    pub fn with_live_bridge(mut self, bridge: Arc<dyn LiveGpuBridge>) -> Self {
        self.live_bridge = Some(bridge);
        self
    }

    /// Enable zero-GPU-sync `B=1` speculative shadow logging (`DSV4_CONF_LOG`) appending
    /// `confgate_fit.py`-compatible JSONL records on rank 0.
    pub fn with_conf_log_path<P: AsRef<std::path::Path>>(mut self, path: P) -> Result<Self> {
        let p = path.as_ref();
        let file = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)
            .map_err(|err| EngineError::Io {
                path: p.display().to_string(),
                reason: err.to_string(),
            })?;
        self.conf_log = Some(std::io::BufWriter::new(file));
        Ok(self)
    }

    pub fn is_live(&self) -> bool {
        self.live_bridge.is_some()
    }

    /// Blocking lockstep execution loop for TP worker ranks (`tp_rank >= 1`) until rank 0 signals shutdown.
    pub fn run_tp_worker_loop(&mut self) -> Result<()> {
        while self.step_once()?.is_some() {}
        if let Some(ref b) = self.live_bridge {
            b.synchronize()?;
        }
        Ok(())
    }

    pub fn pipeline(&self) -> &Dsv4Pipeline {
        &self.pipeline
    }

    pub fn scheduler(&self) -> &Scheduler {
        &self.scheduler
    }

    pub fn scheduler_mut(&mut self) -> &mut Scheduler {
        &mut self.scheduler
    }

    pub fn thinking_filters_len(&self) -> usize {
        self.thinking_filters.len()
    }

    pub fn token_decoders_len(&self) -> usize {
        self.token_decoders.len()
    }

    pub fn tp_cap_mismatches_total(&self) -> u64 {
        self.tp_cap_mismatches_total
    }

    fn cleanup_seq_state(&mut self, seq_id: u64) {
        self.thinking_filters.remove(&seq_id);
        self.token_decoders.remove(&seq_id);
    }

    fn drain_scheduler_dropped_state(&mut self) {
        for seq_id in self.scheduler.drain_dropped_seq_ids() {
            self.cleanup_seq_state(seq_id);
        }
    }

    pub fn enqueue(
        &mut self,
        req: GenerateRequest,
        tx: mpsc::UnboundedSender<Result<TokenDelta>>,
    ) -> Result<u64> {
        let enable_thinking = req.enable_thinking;
        let seq_id = self.scheduler.enqueue(req, tx)?;
        self.thinking_filters
            .insert(seq_id, ThinkingFilter::new(enable_thinking));
        self.token_decoders
            .insert(seq_id, IncrementalTokenDecoder::new());
        Ok(seq_id)
    }

    /// Reap disconnected requests from scheduler AND clean up their per-sequence decoder/filter entries.
    pub fn reap_cancelled(&mut self) -> usize {
        let ids = self.scheduler.reap_cancelled_ids();
        self.drain_scheduler_dropped_state();
        ids.len()
    }

    /// Fail all active running sequences on a fatal step error, freeing KV blocks, clearing
    /// `thinking_filters`/`token_decoders`, and resetting Prometheus busy gauges so no client hangs or spins.
    pub fn fail_all_running(&mut self, err_msg: &str) -> usize {
        let failed_ids = self.scheduler.fail_all_running(err_msg);
        self.drain_scheduler_dropped_state();
        failed_ids.len()
    }

    /// Broadcast clean shutdown (`None` step plan) from rank 0 to all TP worker ranks.
    pub fn signal_tp_shutdown(&self) -> Result<()> {
        if self.tp_channel.tp_size() > 1 && self.tp_channel.tp_rank() == 0 {
            let _ = self.tp_channel.broadcast_step_plan(None)?;
        }
        Ok(())
    }

    /// Run one complete continuous-batching step in strict lockstep across all TP ranks:
    /// 1. Rank 0 prepares `StepPlan` -> broadcast to all TP ranks
    /// 2. All ranks execute `Dsv4Pipeline::forward_step_with_lm_head_and_ranges`
    /// 3. Rank 0 finishes prefill/decode sampling & updates active decode list
    /// 4. If drafter enabled, ALL ranks receive agreed draft trigger/plan;
    ///    when active, ALL ranks execute `DsparkDrafter::run_draft_step` and `broadcast_caps`!
    pub fn step_once(&mut self) -> Result<Option<EngineStepSummary>> {
        let is_rank0 = self.tp_channel.tp_rank() == 0;
        let live_bridge = self.live_bridge.clone();
        let local_plan = self.prepare_step_plan_for_rank(is_rank0, live_bridge.as_deref());
        if is_rank0 && local_plan.is_none() {
            return Ok(None);
        }

        let Some(plan) = self.tp_channel.broadcast_step_plan(local_plan.as_ref())? else {
            return Ok(None);
        };

        let prof_enabled = live_bridge.is_some() && profile_timing_enabled();
        let active_rows_step = plan.total_active_tokens();
        let all_greedy_no_lp = plan
            .entries
            .iter()
            .all(|e| e.temperature <= 0.0 && !e.logprobs && e.prompt_logprobs.is_none());
        let has_drafter = self.drafter.is_some();
        let is_verify = plan.kind == StepKind::DecodeVerify
            && plan
                .entries
                .iter()
                .any(|e| !e.draft_tokens.is_empty() && e.verify_cap > 0);
        let allow_cuda_graph = plan.kind == StepKind::DecodeVerify;
        let bucket_rows_step = if allow_cuda_graph {
            self.pipeline
                .graph_runner()
                .select_bucket(active_rows_step)
                .unwrap_or(active_rows_step)
        } else {
            active_rows_step
        };

        if let Some(ref bridge) = live_bridge {
            self.prepare_live_step_before_forward(
                &plan,
                bucket_rows_step,
                all_greedy_no_lp,
                is_rank0,
                prof_enabled,
                bridge.as_ref(),
            )?;
        } else if is_rank0 && !plan.pending_cow_copies.is_empty() {
            self.scheduler
                .complete_pending_cow_copies(&plan.pending_cow_copies);
        }

        let (fwd_in, lm_head_mode, prefill_seq_ranges) = self.build_forward_step_input(
            &plan,
            active_rows_step,
            is_verify,
            all_greedy_no_lp,
            has_drafter,
            allow_cuda_graph,
            live_bridge.is_some(),
        );
        if let Some(ref bridge) = live_bridge {
            bridge.stage_forward_inputs(&plan, bucket_rows_step)?;
            if prof_enabled {
                bridge.profile_mark_forward_start();
            }
        }
        let forward_report = self
            .pipeline
            .forward_step_with_lm_head_and_ranges(&fwd_in, lm_head_mode, &prefill_seq_ranges)?;
        if prof_enabled {
            if let Some(ref bridge) = live_bridge {
                let graph_hit = matches!(
                    forward_report.execution_mode,
                    ExecutionMode::GraphReplayed { .. }
                );
                bridge.profile_mark_forward_end(graph_hit);
                self.pipeline.flush_eager_profile_log(
                    plan.step_id,
                    self.tp_channel.tp_rank(),
                    false,
                );
            }
        }

        let mut deferred_last_logits =
            if plan.kind == StepKind::PrefillChunk && lm_head_mode == LmHeadMode::DeferredChunked {
                if let Some(ref bridge) = live_bridge {
                    self.eval_deferred_chunked_lm_head(&plan, is_rank0, bridge.as_ref())?
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };

        let mut deferred_verify: Option<DeferredDecodeVerify> = None;
        let mut active_draft_ids: Vec<u64> = Vec::new();
        let mut local_draft_plan: Vec<DraftSeqInput> = Vec::new();
        if is_rank0 {
            deferred_verify = self.finish_target_step_rank0(
                &plan,
                &forward_report,
                lm_head_mode,
                &mut deferred_last_logits,
                live_bridge.as_deref(),
            )?;
            if has_drafter {
                (active_draft_ids, local_draft_plan) = self.build_lockstep_draft_plan(
                    &plan,
                    deferred_verify.as_ref(),
                    live_bridge.is_some(),
                );
            }
        } else if let Some(ref bridge) = live_bridge {
            self.sync_worker_prefill_captures(&plan, bridge.as_ref())?;
        }

        if prof_enabled {
            if let Some(ref bridge) = live_bridge {
                bridge.profile_mark_sample_end();
            }
        }

        let (draft_reqs_executed, tp_cap_mismatches) = if has_drafter {
            self.run_lockstep_drafter(
                is_rank0,
                &active_draft_ids,
                &local_draft_plan,
                live_bridge.as_deref(),
                prof_enabled,
                &mut deferred_verify,
            )?
        } else {
            (0, 0)
        };

        if let Some(dv) = deferred_verify.take() {
            if let Some(ref bridge) = live_bridge {
                self.flush_deferred_decode_verify_live(dv, bridge.as_ref())?;
            }
        }

        if prof_enabled {
            if let Some(ref bridge) = live_bridge {
                bridge.profile_step_end(draft_reqs_executed);
            }
        }

        Ok(Some(EngineStepSummary {
            plan,
            forward_report,
            draft_reqs_executed,
            tp_cap_mismatches,
        }))
    }

    fn prepare_step_plan_for_rank(
        &mut self,
        is_rank0: bool,
        live_bridge: Option<&dyn LiveGpuBridge>,
    ) -> Option<StepPlan> {
        if !is_rank0 {
            return None;
        }
        self.reap_cancelled();
        let plan = if let Some(bridge) = live_bridge {
            self.scheduler
                .prepare_next_step_with_swa_hash_cap(&|matched| {
                    bridge.verified_swa_prefix_tokens_hashed(matched)
                })
        } else {
            self.scheduler.prepare_next_step()
        };
        self.drain_scheduler_dropped_state();
        plan
    }

    fn prepare_live_step_before_forward(
        &mut self,
        plan: &StepPlan,
        bucket_rows_step: usize,
        all_greedy_no_lp: bool,
        is_rank0: bool,
        prof_enabled: bool,
        bridge: &dyn LiveGpuBridge,
    ) -> Result<()> {
        if prof_enabled {
            bridge.profile_step_begin(
                plan.step_id,
                plan.kind,
                plan.total_active_tokens(),
                bucket_rows_step,
                all_greedy_no_lp,
            );
            let prof_verify_cap = if plan.kind == StepKind::DecodeVerify
                && plan.entries.iter().any(|e| !e.draft_tokens.is_empty())
            {
                plan.entries.iter().map(|e| e.verify_cap).max()
            } else {
                None
            };
            bridge.profile_set_verify_cap(prof_verify_cap);
        }
        if !plan.pending_swa_captures.is_empty() && !is_rank0 {
            // Worker ranks capture decode-filled SWA pages from still-intact SWA rings BEFORE
            // `stage_forward_inputs` overwrites any `swa_ring_slot` or restores snapshots.
            bridge.capture_swa_pages(&plan.pending_swa_captures)?;
        }
        if !plan.pending_cow_copies.is_empty() {
            bridge.execute_cow_copies(&plan.pending_cow_copies)?;
            if is_rank0 {
                self.scheduler
                    .complete_pending_cow_copies(&plan.pending_cow_copies);
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_forward_step_input(
        &self,
        plan: &StepPlan,
        active_rows_step: usize,
        is_verify: bool,
        all_greedy_no_lp: bool,
        has_drafter: bool,
        allow_cuda_graph: bool,
        has_live_bridge: bool,
    ) -> (ForwardStepInput, LmHeadMode, Vec<(usize, usize)>) {
        let mut flat_tokens = Vec::with_capacity(active_rows_step);
        let mut flat_positions = Vec::with_capacity(active_rows_step);
        for entry in &plan.entries {
            flat_tokens.extend_from_slice(&entry.token_ids);
            flat_positions.extend_from_slice(&entry.positions);
        }

        let swa_window = self.scheduler.config().sliding_window;
        let overlap_drafter_context = has_drafter
            && (plan.kind == StepKind::DecodeVerify
                || plan.entries.iter().any(|e| {
                    e.is_prefill_final
                        || !e.prefill_swa_captures.is_empty()
                        || e.prompt_len.saturating_sub(e.start_pos + e.token_ids.len())
                            < swa_window
                }));
        let fwd_in = ForwardStepInput {
            token_ids: flat_tokens,
            positions: flat_positions,
            num_reqs: plan.entries.len(),
            // Target forward is ALWAYS causal (prefill, decode, and speculative verify);
            // only the 3-layer DSpark drafter runs non-causal bidirectional block attention.
            is_causal: true,
            is_verify,
            padding_mask: plan.padding_mask.clone(),
            use_rank_local_argmax: all_greedy_no_lp,
            overlap_drafter_context,
            allow_cuda_graph,
        };
        let lm_head_mode = self.select_lm_head_mode(plan, has_live_bridge);
        let prefill_seq_ranges = Self::compute_prefill_seq_ranges(plan);
        (fwd_in, lm_head_mode, prefill_seq_ranges)
    }

    fn select_lm_head_mode(&self, plan: &StepPlan, has_live_bridge: bool) -> LmHeadMode {
        match plan.kind {
            StepKind::DecodeVerify => LmHeadMode::AllRows,
            StepKind::PrefillChunk => {
                let wants_prompt_lp = plan.entries.iter().any(|e| e.prompt_logprobs.is_some());
                let any_final = plan.entries.iter().any(|e| e.is_prefill_final);
                if wants_prompt_lp || (any_final && plan.entries.len() > 1 && has_live_bridge) {
                    if has_live_bridge {
                        LmHeadMode::DeferredChunked
                    } else {
                        LmHeadMode::LastRowOnly
                    }
                } else if any_final && plan.entries.len() == 1 {
                    LmHeadMode::LastRowOnly
                } else if any_final {
                    LmHeadMode::AllRows
                } else {
                    LmHeadMode::Skip
                }
            }
        }
    }

    fn compute_prefill_seq_ranges(plan: &StepPlan) -> Vec<(usize, usize)> {
        if plan.kind != StepKind::PrefillChunk || plan.entries.len() <= 1 {
            return Vec::new();
        }
        let mut cur = 0usize;
        plan.entries
            .iter()
            .map(|e| {
                let len = e.token_ids.len();
                let range = (cur, len);
                cur += len;
                range
            })
            .collect()
    }

    /// Lockstep chunked `lm_head` + TP all-gather for `prompt_logprobs` prefill chunks:
    /// streams 64-row slices from `arena.head.final_hidden` so `[2048, 129280]` logits are never allocated.
    fn eval_deferred_chunked_lm_head(
        &mut self,
        plan: &StepPlan,
        is_rank0: bool,
        bridge: &dyn LiveGpuBridge,
    ) -> Result<Vec<Option<Vec<f32>>>> {
        let mut deferred_last_logits = vec![None; plan.entries.len()];
        let mut row_cursor = 0usize;
        for (entry_idx, entry) in plan.entries.iter().enumerate() {
            let chunk_len = entry.token_ids.len();
            if let Some(k) = entry.prompt_logprobs {
                let mut c0 = 0usize;
                while c0 < chunk_len {
                    let cnt = (chunk_len - c0).min(LM_HEAD_AG_CHUNK_ROWS);
                    let chunk_rows = bridge.eval_lm_head_chunk(row_cursor + c0, cnt, is_rank0)?;
                    if is_rank0 {
                        if let Some(seq) = self.scheduler.running_seq_mut(entry.seq_id) {
                            let is_very_first = entry.start_pos == 0 && c0 == 0;
                            Self::accumulate_prompt_logprobs_slice(
                                seq,
                                &chunk_rows,
                                &entry.token_ids[c0..c0 + cnt],
                                entry.prompt_len,
                                is_very_first,
                                k,
                            )?;
                            let last = chunk_rows.last().cloned();
                            if c0 + cnt >= chunk_len && entry.is_prefill_final {
                                deferred_last_logits[entry_idx] = last;
                            } else {
                                seq.prev_chunk_last_logits = last;
                            }
                        }
                    }
                    c0 += cnt;
                }
            } else if entry.is_prefill_final {
                let last_rows = bridge.eval_lm_head_chunk(row_cursor + chunk_len - 1, 1, is_rank0)?;
                if is_rank0 {
                    deferred_last_logits[entry_idx] = last_rows.into_iter().next();
                }
            }
            row_cursor += chunk_len;
        }
        Ok(deferred_last_logits)
    }

    fn finish_target_step_rank0(
        &mut self,
        plan: &StepPlan,
        forward_report: &ForwardStepReport,
        lm_head_mode: LmHeadMode,
        deferred_last_logits: &mut [Option<Vec<f32>>],
        live_bridge: Option<&dyn LiveGpuBridge>,
    ) -> Result<Option<DeferredDecodeVerify>> {
        if let Some(bridge) = live_bridge {
            match plan.kind {
                StepKind::PrefillChunk => {
                    self.finish_prefill_step_live(
                        plan,
                        forward_report,
                        lm_head_mode,
                        deferred_last_logits,
                        bridge,
                    )?;
                    Ok(None)
                }
                StepKind::DecodeVerify => Ok(Some(self.prepare_decode_verify_step_live(
                    plan,
                    forward_report,
                    bridge,
                )?)),
            }
        } else {
            match plan.kind {
                StepKind::PrefillChunk => self.finish_prefill_step(plan)?,
                StepKind::DecodeVerify => self.finish_decode_verify_step(plan)?,
            }
            Ok(None)
        }
    }

    fn build_lockstep_draft_plan(
        &self,
        plan: &StepPlan,
        deferred_verify: Option<&DeferredDecodeVerify>,
        has_live_bridge: bool,
    ) -> (Vec<u64>, Vec<DraftSeqInput>) {
        let n_spec = self
            .drafter
            .as_ref()
            .map(|d| d.num_spec_tokens())
            .unwrap_or(0);
        let max_verify_rows = self.scheduler.config().max_verify_rows;
        let max_model_len = self.pipeline.engine_cfg().max_model_len;

        let mut active_draft_ids = Vec::new();
        let mut ema_probs = Vec::new();
        let mut push_if_draftable = |seq_id: u64| {
            if let Some(seq) = self.scheduler.running_seq(seq_id) {
                if !seq.is_prefilling()
                    && seq.generated_tokens < seq.req.max_tokens
                    && seq.tokens.len() < max_model_len
                {
                    active_draft_ids.push(seq_id);
                    ema_probs.push(seq.ema_accept_rate);
                }
            }
        };
        if let Some(dv) = deferred_verify {
            for d_entry in &dv.entries {
                if d_entry.outcome == EmitOutcome::Continue {
                    push_if_draftable(d_entry.seq_id);
                }
            }
        } else {
            for entry in &plan.entries {
                push_if_draftable(entry.seq_id);
            }
        }

        let draft_widths = match self.drafter.as_ref() {
            Some(drafter) => drafter.confgate().allocate_forespark_draft_widths(
                &ema_probs,
                n_spec,
                max_verify_rows,
                &self.scheduler.config().decode_graph_sizes,
            ),
            None => allocate_edgeagent_draft_widths(&ema_probs, n_spec, max_verify_rows),
        };

        let mut local_draft_plan = Vec::new();
        if has_live_bridge {
            for (&seq_id, &draft_width) in active_draft_ids.iter().zip(draft_widths.iter()) {
                if let Some(seq) = self.scheduler.running_seq(seq_id) {
                    let swa_ring_slot = self
                        .scheduler
                        .kv_cache()
                        .seq_state(seq_id)
                        .map(|kv| kv.swa_ring_slot)
                        .unwrap_or(0);
                    let anchor_pos = seq.tokens.len().saturating_sub(1);
                    local_draft_plan.push(DraftSeqInput {
                        seq_id,
                        swa_ring_slot,
                        anchor_token: *seq.tokens.last().expect("non-empty tokens"),
                        anchor_pos,
                        temperature: seq.req.temperature,
                        seed: seq.req.seed,
                        draft_width,
                    });
                }
            }
        }
        (active_draft_ids, local_draft_plan)
    }

    fn sync_worker_prefill_captures(
        &self,
        plan: &StepPlan,
        bridge: &dyn LiveGpuBridge,
    ) -> Result<()> {
        // Keep TP worker ranks' per-page SWA snapshots in lockstep on prefill completion
        // and shared-prefix junction anchors `J`.
        if plan.kind == StepKind::PrefillChunk {
            for entry in &plan.entries {
                if !entry.prefill_swa_captures.is_empty() {
                    bridge.capture_swa_pages(&entry.prefill_swa_captures)?;
                }
                if entry.is_prefill_final {
                    bridge.on_prefill_final(entry, None)?;
                }
            }
        }
        Ok(())
    }

    /// Strict TP lockstep drafting: ALL ranks receive the exact draft trigger/metadata
    /// and execute `run_draft_step` + collectives + `broadcast_caps` together.
    /// Deferred Phase 2 decode host work (`deferred_verify`) executes on CPU immediately after
    /// the async `DraftStep` CUDA graph launches, before blocking on draft readback sync.
    fn run_lockstep_drafter(
        &mut self,
        is_rank0: bool,
        active_draft_ids: &[u64],
        local_draft_plan: &[DraftSeqInput],
        live_bridge: Option<&dyn LiveGpuBridge>,
        prof_enabled: bool,
        deferred_verify: &mut Option<DeferredDecodeVerify>,
    ) -> Result<(usize, u64)> {
        if let Some(bridge) = live_bridge {
            let agreed_plan = self.tp_channel.broadcast_draft_plan(local_draft_plan)?;
            if agreed_plan.is_empty() {
                return Ok((0, 0));
            }
            let mismatches = self.execute_lockstep_draft_step_live(
                &agreed_plan,
                bridge,
                prof_enabled,
                deferred_verify,
            )?;
            Ok((agreed_plan.len(), mismatches))
        } else {
            let local_n = if is_rank0 { active_draft_ids.len() } else { 0 };
            let agreed_n = self.tp_channel.broadcast_draft_reqs(local_n)?;
            if agreed_n == 0 {
                return Ok((0, 0));
            }
            let mismatches = self.execute_lockstep_draft_step(active_draft_ids, agreed_n)?;
            Ok((agreed_n, mismatches))
        }
    }

    fn finish_prefill_step(&mut self, plan: &StepPlan) -> Result<()> {
        let eos_id = self.tokenizer.eos_token_id();
        for entry in &plan.entries {
            let chunk_end = entry.start_pos + entry.token_ids.len();
            let all_prompt_prefix = {
                let Some(seq) = self.scheduler.running_seq_mut(entry.seq_id) else {
                    continue;
                };
                seq.prefill_cursor = chunk_end;
                seq.req.prompt_tokens[..chunk_end].to_vec()
            };
            if let Err(err) = self
                .scheduler
                .kv_cache_mut()
                .commit_computed_tokens(entry.seq_id, &all_prompt_prefix)
            {
                self.scheduler.fail_sequence(entry.seq_id, err.to_string());
                self.cleanup_seq_state(entry.seq_id);
                continue;
            }

            if !entry.is_prefill_final {
                continue;
            }

            let target_rows = self.logits_backend.eval_target_rows(
                &all_prompt_prefix,
                entry.start_pos,
                &entry.token_ids,
            )?;
            let prompt_lp =
                self.compute_full_prompt_logprobs(&all_prompt_prefix, entry, &target_rows)?;

            let last_logits = target_rows
                .last()
                .ok_or_else(|| EngineError::TensorMismatch {
                    tensor: "prefill_logits".to_owned(),
                    reason: "empty target rows".to_owned(),
                })?;

            let tok = if entry.generated_so_far < entry.min_tokens
                && (eos_id as usize) < last_logits.len()
            {
                let mut masked = last_logits.to_vec();
                masked[eos_id as usize] = f32::NEG_INFINITY;
                sample_one_token(
                    &masked,
                    entry.temperature,
                    entry.seed.unwrap_or(0),
                    entry.prompt_len,
                )?
            } else {
                sample_one_token(
                    last_logits,
                    entry.temperature,
                    entry.seed.unwrap_or(0),
                    entry.prompt_len,
                )?
            };

            let return_as_ids = self
                .scheduler
                .running_seq(entry.seq_id)
                .map(|s| s.req.return_tokens_as_token_ids)
                .unwrap_or(false);
            let (lp_opt, top_lps) = self.extract_logprobs_if_needed(
                last_logits,
                tok,
                entry.logprobs,
                entry.top_logprobs,
                return_as_ids,
            )?;

            let outcome = self.emit_token(entry.seq_id, tok, eos_id, lp_opt, top_lps, prompt_lp)?;
            self.record_emit_outcome(entry.seq_id, outcome, true);
        }
        Ok(())
    }

    fn compute_full_prompt_logprobs(
        &self,
        all_prompt_prefix: &[u32],
        entry: &StepSeqEntry,
        target_rows: &[Vec<f32>],
    ) -> Result<Option<Vec<Option<Vec<PromptLogprobEntry>>>>> {
        let Some(k) = entry.prompt_logprobs else {
            return Ok(None);
        };
        let full_rows = if entry.start_pos == 0 {
            target_rows.to_vec()
        } else {
            self.logits_backend
                .eval_target_rows(all_prompt_prefix, 0, all_prompt_prefix)?
        };
        let mut per_pos = Vec::with_capacity(all_prompt_prefix.len());
        per_pos.push(None);
        for pos in 1..all_prompt_prefix.len() {
            let entries =
                extract_prompt_logprobs_pos(&full_rows[pos - 1], all_prompt_prefix[pos], k)?;
            per_pos.push(Some(entries));
        }
        Ok(Some(per_pos))
    }

    fn record_emit_outcome(&mut self, seq_id: u64, outcome: EmitOutcome, count_gen_token: bool) {
        match outcome {
            EmitOutcome::Continue => {
                if count_gen_token {
                    self.metrics
                        .generation_tokens_total
                        .fetch_add(1, Ordering::Relaxed);
                }
            }
            EmitOutcome::Finished => {
                if count_gen_token {
                    self.metrics
                        .generation_tokens_total
                        .fetch_add(1, Ordering::Relaxed);
                }
                self.scheduler.finish_sequence(seq_id, true);
                self.cleanup_seq_state(seq_id);
            }
            EmitOutcome::Disconnected => {
                self.scheduler.finish_sequence(seq_id, false);
                self.cleanup_seq_state(seq_id);
            }
        }
    }

    fn finish_decode_verify_step(&mut self, plan: &StepPlan) -> Result<()> {
        let eos_id = self.tokenizer.eos_token_id();
        for entry in &plan.entries {
            let (seq_tokens, pending_draft_logits, return_as_ids) = {
                let Some(seq) = self.scheduler.running_seq(entry.seq_id) else {
                    continue;
                };
                (
                    seq.tokens.clone(),
                    seq.pending_draft_logits.clone(),
                    seq.req.return_tokens_as_token_ids,
                )
            };

            let target_rows = self.logits_backend.eval_target_rows(
                &seq_tokens,
                entry.start_pos,
                &entry.token_ids,
            )?;

            let target_refs: Vec<&[f32]> = target_rows.iter().map(Vec::as_slice).collect();
            let draft_refs: Vec<&[f32]> = pending_draft_logits.iter().map(Vec::as_slice).collect();
            let (spec_res, emitted, row_indices) = Self::sample_or_reject_decode_logits(
                entry,
                &target_refs,
                &draft_refs,
                eos_id,
            )?;

            let mut actually_emitted = 0usize;
            let mut outcome = EmitOutcome::Continue;
            for (tok, row_idx) in emitted.into_iter().zip(row_indices.into_iter()) {
                let (lp_opt, top_lps) = self.extract_logprobs_if_needed(
                    target_refs[row_idx],
                    tok,
                    entry.logprobs,
                    entry.top_logprobs,
                    return_as_ids,
                )?;
                outcome = self.emit_token(entry.seq_id, tok, eos_id, lp_opt, top_lps, None)?;
                if outcome != EmitOutcome::Disconnected {
                    actually_emitted += 1;
                }
                if outcome != EmitOutcome::Continue {
                    break;
                }
            }

            if let Some(ref res) = spec_res {
                self.record_conf_log_and_acceptance(
                    entry.seq_id,
                    plan.entries.len() == 1,
                    res,
                    true,
                );
                record_spec_decode_metrics(&self.metrics, res, actually_emitted);
            } else if actually_emitted > 0 {
                self.metrics
                    .generation_tokens_total
                    .fetch_add(actually_emitted as u64, Ordering::Relaxed);
            }

            if outcome == EmitOutcome::Continue {
                self.commit_and_truncate_decode_kv(entry.seq_id);
            } else {
                self.record_emit_outcome(entry.seq_id, outcome, false);
            }
        }
        Ok(())
    }

    fn sample_or_reject_decode_logits(
        entry: &StepSeqEntry,
        target_refs: &[&[f32]],
        draft_refs: &[&[f32]],
        eos_id: u32,
    ) -> Result<(Option<RejectionResult>, Vec<u32>, Vec<usize>)> {
        let needs_eos_mask = entry.generated_so_far < entry.min_tokens
            && target_refs.iter().any(|r| (eos_id as usize) < r.len());
        let masked_rows: Vec<Vec<f32>> = if needs_eos_mask {
            target_refs
                .iter()
                .enumerate()
                .map(|(i, row)| {
                    let mut v = row.to_vec();
                    if entry.generated_so_far + i < entry.min_tokens && (eos_id as usize) < v.len()
                    {
                        v[eos_id as usize] = f32::NEG_INFINITY;
                    }
                    v
                })
                .collect()
        } else {
            Vec::new()
        };
        let eff_refs: Vec<&[f32]> = if needs_eos_mask {
            masked_rows.iter().map(Vec::as_slice).collect()
        } else {
            target_refs.to_vec()
        };
        if !entry.draft_tokens.is_empty() {
            let res = if entry.temperature <= 0.0 {
                rejection_sample_greedy(&eff_refs, &entry.draft_tokens, entry.verify_cap)?
            } else {
                rejection_sample_stochastic(
                    &eff_refs,
                    draft_refs,
                    &entry.draft_tokens,
                    entry.verify_cap,
                    entry.temperature,
                    entry.seed.unwrap_or(0),
                    entry.start_pos + 1,
                )?
            };
            let toks = res.emitted_tokens.clone();
            let idxs = res.emitted_row_indices.clone();
            Ok((Some(res), toks, idxs))
        } else {
            let tok = sample_one_token(
                eff_refs[0],
                entry.temperature,
                entry.seed.unwrap_or(0),
                entry.start_pos + 1,
            )?;
            Ok((None, vec![tok], vec![0usize]))
        }
    }

    fn record_conf_log_and_acceptance(
        &mut self,
        seq_id: u64,
        is_single_entry: bool,
        res: &RejectionResult,
        update_scheduler_ema: bool,
    ) {
        if let Some(seq) = self.scheduler.running_seq_mut(seq_id) {
            if is_single_entry && !seq.pending_draft_log_q_max.is_empty() {
                if let Some(ref mut writer) = self.conf_log {
                    append_conf_log_record(
                        writer,
                        &seq.pending_draft_log_q_max,
                        res.verified_drafts,
                        res.accepted_drafts,
                        seq.pending_drafts.len(),
                    );
                }
            }
            seq.pending_draft_log_q_max.clear();
        }
        if update_scheduler_ema {
            self.scheduler
                .update_seq_acceptance(seq_id, res.accepted_drafts, res.verified_drafts);
        }
    }

    fn commit_and_truncate_decode_kv(&mut self, seq_id: u64) {
        let Some(seq) = self.scheduler.running_seq(seq_id) else {
            return;
        };
        let new_tokens = seq.tokens.clone();
        let computed_len = new_tokens.len().saturating_sub(1);
        let kv_res = self
            .scheduler
            .kv_cache_mut()
            .ensure_capacity(seq_id, computed_len)
            .and_then(|_| {
                self.scheduler
                    .kv_cache_mut()
                    .commit_computed_tokens(seq_id, &new_tokens[..computed_len])
            })
            .and_then(|_| {
                self.scheduler
                    .kv_cache_mut()
                    .truncate_sequence(seq_id, computed_len)
            });
        match kv_res {
            Ok(Some(cow_copy)) => {
                self.scheduler.kv_cache_mut().complete_cow_copy(cow_copy);
            }
            Ok(None) => {}
            Err(err) => {
                self.scheduler.fail_sequence(seq_id, err.to_string());
                self.cleanup_seq_state(seq_id);
            }
        }
    }

    fn extract_logprobs_if_needed(
        &self,
        logits: &[f32],
        sampled_id: u32,
        want_logprobs: bool,
        top_k: usize,
        return_as_ids: bool,
    ) -> Result<(Option<f32>, Vec<TopLogprobEntry>)> {
        if !want_logprobs {
            return Ok((None, Vec::new()));
        }
        let tokenizer = &self.tokenizer;
        let (lp, entries) = extract_top_logprobs(logits, sampled_id, top_k, |id| {
            if return_as_ids {
                format!("token_id:{id}")
            } else {
                tokenizer
                    .decode_tokens(&[id])
                    .unwrap_or_else(|_| format!("token_id:{id}"))
            }
        })?;
        Ok((Some(lp), entries))
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_token(
        &mut self,
        seq_id: u64,
        tok: u32,
        eos_id: u32,
        logprob: Option<f32>,
        top_logprobs: Vec<TopLogprobEntry>,
        prompt_logprobs: Option<Vec<Option<Vec<PromptLogprobEntry>>>>,
    ) -> Result<EmitOutcome> {
        let (
            hit_eos,
            finish_reason,
            enable_thinking,
            prompt_tokens,
            cached_tokens,
            completion_tokens,
        ) = {
            let Some(seq) = self.scheduler.running_seq_mut(seq_id) else {
                return Ok(EmitOutcome::Disconnected);
            };
            if seq.tx.is_closed() {
                return Ok(EmitOutcome::Disconnected);
            }
            seq.tokens.push(tok);
            seq.generated_tokens += 1;

            let hit_eos =
                !seq.req.ignore_eos && seq.generated_tokens > seq.req.min_tokens && tok == eos_id;
            let hit_len = seq.generated_tokens >= seq.req.max_tokens;
            let hit_ctx = seq.tokens.len() >= self.pipeline.engine_cfg().max_model_len;
            let finish_reason = if hit_eos {
                Some("stop".to_owned())
            } else if hit_len || hit_ctx {
                Some("length".to_owned())
            } else {
                None
            };
            (
                hit_eos,
                finish_reason,
                seq.req.enable_thinking,
                seq.prompt_len(),
                seq.cached_tokens,
                seq.generated_tokens,
            )
        };

        self.emit_decoded_token_delta(
            seq_id,
            tok,
            hit_eos,
            finish_reason,
            enable_thinking,
            prompt_tokens,
            cached_tokens,
            completion_tokens,
            logprob,
            top_logprobs,
            prompt_logprobs,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_decoded_token_delta(
        &mut self,
        seq_id: u64,
        tok: u32,
        hit_eos: bool,
        finish_reason: Option<String>,
        enable_thinking: bool,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        logprob: Option<f32>,
        top_logprobs: Vec<TopLogprobEntry>,
        prompt_logprobs: Option<Vec<Option<Vec<PromptLogprobEntry>>>>,
    ) -> Result<EmitOutcome> {
        let pieces = self.decode_and_filter_piece(
            seq_id,
            tok,
            hit_eos,
            finish_reason.as_deref(),
            enable_thinking,
        )?;
        Ok(self.send_filtered_deltas(
            seq_id,
            tok,
            finish_reason,
            prompt_tokens,
            cached_tokens,
            completion_tokens,
            logprob,
            top_logprobs,
            prompt_logprobs,
            pieces,
        ))
    }

    fn decode_and_filter_piece(
        &mut self,
        seq_id: u64,
        tok: u32,
        hit_eos: bool,
        finish_reason: Option<&str>,
        enable_thinking: bool,
    ) -> Result<Vec<FilteredPiece>> {
        let decoder = self.token_decoders.entry(seq_id).or_default();
        let piece_raw = if hit_eos {
            decoder.flush(self.tokenizer.as_ref())?
        } else {
            let mut s = decoder.push_token(tok, self.tokenizer.as_ref())?;
            if finish_reason.is_some() {
                s.push_str(&decoder.flush(self.tokenizer.as_ref())?);
            }
            s
        };

        let filter = self
            .thinking_filters
            .entry(seq_id)
            .or_insert_with(|| ThinkingFilter::new(enable_thinking));

        let mut pieces = if hit_eos && piece_raw.is_empty() {
            Vec::new()
        } else {
            filter.push_piece(&piece_raw)
        };
        if hit_eos || finish_reason.is_some() {
            pieces.extend(filter.flush());
        }
        Ok(pieces)
    }

    #[allow(clippy::too_many_arguments)]
    fn send_filtered_deltas(
        &self,
        seq_id: u64,
        tok: u32,
        finish_reason: Option<String>,
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        logprob: Option<f32>,
        top_logprobs: Vec<TopLogprobEntry>,
        prompt_logprobs: Option<Vec<Option<Vec<PromptLogprobEntry>>>>,
        mut pieces: Vec<FilteredPiece>,
    ) -> EmitOutcome {
        let Some(seq) = self.scheduler.running_seq(seq_id) else {
            return EmitOutcome::Disconnected;
        };

        if pieces.is_empty() {
            let delta = TokenDelta {
                token_id: tok,
                text: String::new(),
                is_thinking: false,
                finish_reason: finish_reason.clone(),
                prompt_tokens,
                cached_tokens,
                completion_tokens,
                logprob,
                top_logprobs,
                prompt_logprobs,
            };
            if seq.tx.send(Ok(delta)).is_err() {
                return EmitOutcome::Disconnected;
            }
        } else {
            let last_idx = pieces.len() - 1;
            let mut lp_take = logprob;
            let mut top_take = top_logprobs;
            let mut plp_take = prompt_logprobs;
            for (idx, piece) in pieces.drain(..).enumerate() {
                let delta = TokenDelta {
                    token_id: tok,
                    text: piece.text,
                    is_thinking: piece.is_thinking,
                    finish_reason: if idx == last_idx {
                        finish_reason.clone()
                    } else {
                        None
                    },
                    prompt_tokens,
                    cached_tokens,
                    completion_tokens,
                    logprob: if idx == 0 { lp_take.take() } else { None },
                    top_logprobs: if idx == 0 {
                        std::mem::take(&mut top_take)
                    } else {
                        Vec::new()
                    },
                    prompt_logprobs: if idx == 0 { plp_take.take() } else { None },
                };
                if seq.tx.send(Ok(delta)).is_err() {
                    return EmitOutcome::Disconnected;
                }
            }
        }

        if finish_reason.is_some() {
            EmitOutcome::Finished
        } else {
            EmitOutcome::Continue
        }
    }

    fn execute_lockstep_draft_step(
        &mut self,
        rank0_active_ids: &[u64],
        agreed_num_reqs: usize,
    ) -> Result<u64> {
        let Some(n_spec) = self.drafter.as_ref().map(|d| d.num_spec_tokens()) else {
            return Ok(0);
        };
        let max_verify_rows = self.scheduler.config().max_verify_rows;
        let is_rank0 = self.tp_channel.tp_rank() == 0;

        let rank0_draft_widths = if is_rank0 {
            self.allocate_rank0_draft_widths(rank0_active_ids, n_spec, max_verify_rows)
        } else {
            Vec::new()
        };

        let total_draft_rows = if is_rank0 && !rank0_draft_widths.is_empty() {
            rank0_draft_widths.iter().sum::<usize>().max(1)
        } else {
            (agreed_num_reqs * n_spec).min(max_verify_rows.max(1))
        };
        let max_n_spec = if is_rank0 && !rank0_draft_widths.is_empty() {
            rank0_draft_widths
                .iter()
                .copied()
                .max()
                .unwrap_or(n_spec)
                .max(1)
        } else {
            n_spec
        };
        let is_ragged = is_rank0 && rank0_draft_widths.iter().any(|&w| w != max_n_spec);
        self.run_drafter_step(
            agreed_num_reqs,
            total_draft_rows,
            max_n_spec,
            is_ragged,
            false,
            max_verify_rows,
            n_spec,
        )?;

        let mut local_caps = Vec::with_capacity(agreed_num_reqs);
        let mut proposals = Vec::with_capacity(if is_rank0 { agreed_num_reqs } else { 0 });

        if is_rank0 {
            for (&seq_id, &req_k) in rank0_active_ids.iter().zip(rank0_draft_widths.iter()) {
                let seq = self.scheduler.running_seq(seq_id).expect("checked active");
                let anchor = *seq.tokens.last().expect("non-empty tokens");
                let prop = self.logits_backend.eval_draft_proposal(
                    &seq.tokens,
                    anchor,
                    req_k,
                    seq.req.temperature,
                    seq.req.seed,
                )?;
                proposals.push(prop);
            }
            let log_q_refs: Vec<&[f32]> = proposals.iter().map(|p| p.log_q_max.as_slice()).collect();
            let confgate = self.drafter.as_ref().expect("drafter checked").confgate();
            for cap in confgate.compute_batch_caps_budgeted_with_buckets(
                &log_q_refs,
                max_verify_rows,
                &self.scheduler.config().decode_graph_sizes,
            ) {
                local_caps.push(cap as i32);
            }
        } else {
            local_caps.resize(agreed_num_reqs, n_spec as i32);
        }

        let (agreed_caps, mismatches) = self.tp_channel.broadcast_caps(&local_caps)?;
        self.tp_cap_mismatches_total += mismatches;

        if is_rank0 {
            self.store_pending_draft_proposals(
                rank0_active_ids.iter().copied(),
                proposals,
                &agreed_caps,
                n_spec,
            );
        }
        Ok(mismatches)
    }

    fn allocate_rank0_draft_widths(
        &self,
        rank0_active_ids: &[u64],
        n_spec: usize,
        max_verify_rows: usize,
    ) -> Vec<usize> {
        let Some(ref drafter) = self.drafter else {
            return Vec::new();
        };
        let ema_probs: Vec<f32> = rank0_active_ids
            .iter()
            .filter_map(|&sid| self.scheduler.running_seq(sid).map(|s| s.ema_accept_rate))
            .collect();
        drafter.confgate().allocate_forespark_draft_widths(
            &ema_probs,
            n_spec,
            max_verify_rows,
            &self.scheduler.config().decode_graph_sizes,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_drafter_step(
        &mut self,
        agreed_num_reqs: usize,
        total_draft_rows: usize,
        max_n_spec: usize,
        is_ragged: bool,
        all_greedy: bool,
        max_verify_rows: usize,
        n_spec: usize,
    ) -> Result<DraftStepReport> {
        let drafter = self.drafter.as_ref().expect("drafter checked");
        if !is_ragged
            && !all_greedy
            && max_n_spec == n_spec
            && total_draft_rows == agreed_num_reqs * n_spec
        {
            drafter.run_draft_step(self.pipeline.graph_runner_mut(), agreed_num_reqs, true)
        } else {
            drafter.run_draft_step_configured(
                self.pipeline.graph_runner_mut(),
                agreed_num_reqs,
                total_draft_rows,
                max_n_spec,
                is_ragged,
                all_greedy,
                max_verify_rows,
                true,
            )
        }
    }

    fn store_pending_draft_proposals(
        &mut self,
        seq_ids: impl Iterator<Item = u64>,
        proposals: Vec<DraftProposal>,
        agreed_caps: &[i32],
        n_spec: usize,
    ) {
        for ((seq_id, prop), &cap) in seq_ids.zip(proposals.into_iter()).zip(agreed_caps.iter()) {
            let eff_cap = (cap.max(0) as usize)
                .min(prop.draft_tokens.len())
                .min(n_spec);
            if let Some(seq) = self.scheduler.running_seq_mut(seq_id) {
                seq.pending_drafts = prop.draft_tokens;
                seq.pending_draft_logits = prop.draft_logits;
                seq.pending_draft_log_q_max = prop.log_q_max;
                seq.pending_verify_cap = eff_cap;
            }
        }
    }

    fn finish_prefill_step_live(
        &mut self,
        plan: &StepPlan,
        report: &ForwardStepReport,
        lm_head_mode: LmHeadMode,
        deferred_last_logits: &mut [Option<Vec<f32>>],
        bridge: &dyn LiveGpuBridge,
    ) -> Result<()> {
        let eos_id = self.tokenizer.eos_token_id();
        let all_gathered = self.tp_channel.tp_size() > 1;
        let mut row_cursor = 0usize;

        for (entry_idx, entry) in plan.entries.iter().enumerate() {
            let chunk_len = entry.token_ids.len();
            let chunk_end = entry.start_pos + chunk_len;
            match self
                .scheduler
                .commit_prefill_chunk_kv(entry.seq_id, chunk_end)
            {
                Ok(true) => {}
                Ok(false) => {
                    row_cursor += chunk_len;
                    continue;
                }
                Err(err) => {
                    self.scheduler.fail_sequence(entry.seq_id, err.to_string());
                    self.cleanup_seq_state(entry.seq_id);
                    row_cursor += chunk_len;
                    continue;
                }
            }

            let mut last_row_logits_opt: Option<Vec<f32>> = deferred_last_logits
                .get_mut(entry_idx)
                .and_then(Option::take);
            if lm_head_mode != LmHeadMode::DeferredChunked {
                if let Some(k) = entry.prompt_logprobs {
                    let chunk_rows = bridge.read_target_logits_slice(
                        row_cursor,
                        chunk_len,
                        report.lm_head_rows,
                        all_gathered,
                    )?;
                    if let Some(seq) = self.scheduler.running_seq_mut(entry.seq_id) {
                        Self::accumulate_prompt_logprobs_slice(
                            seq,
                            &chunk_rows,
                            &entry.token_ids,
                            entry.prompt_len,
                            entry.start_pos == 0,
                            k,
                        )?;
                        let last = chunk_rows.last().cloned();
                        if entry.is_prefill_final {
                            last_row_logits_opt = last;
                        } else {
                            seq.prev_chunk_last_logits = last;
                        }
                    }
                }
            }

            if !entry.is_prefill_final {
                if !entry.prefill_swa_captures.is_empty() {
                    bridge.capture_swa_pages(&entry.prefill_swa_captures)?;
                }
                row_cursor += chunk_len;
                continue;
            }

            self.emit_prefill_final_swa_and_callback(entry, bridge)?;

            let last_lm_row = if lm_head_mode == LmHeadMode::LastRowOnly {
                0
            } else {
                row_cursor + chunk_len - 1
            };
            let (tok, lp_opt, top_lps) = self.sample_prefill_final_live(
                entry,
                report,
                last_row_logits_opt,
                last_lm_row,
                all_gathered,
                bridge,
            )?;

            let prompt_lp = self
                .scheduler
                .running_seq_mut(entry.seq_id)
                .and_then(|s| s.accumulated_prompt_logprobs.take());

            let outcome = self.emit_token(entry.seq_id, tok, eos_id, lp_opt, top_lps, prompt_lp)?;
            self.record_emit_outcome(entry.seq_id, outcome, true);
            row_cursor += chunk_len;
        }
        Ok(())
    }

    fn accumulate_prompt_logprobs_slice(
        seq: &mut SequenceState,
        chunk_rows: &[Vec<f32>],
        token_ids: &[u32],
        prompt_len: usize,
        is_very_first: bool,
        k: usize,
    ) -> Result<()> {
        let acc = seq
            .accumulated_prompt_logprobs
            .get_or_insert_with(|| Vec::with_capacity(prompt_len));
        if is_very_first {
            acc.clear();
            acc.push(None);
        } else if let Some(prev_last) = seq.prev_chunk_last_logits.take() {
            let entries = extract_prompt_logprobs_pos(&prev_last, token_ids[0], k)?;
            acc.push(Some(entries));
        } else {
            acc.push(None);
        }
        for i in 1..token_ids.len() {
            let entries = extract_prompt_logprobs_pos(&chunk_rows[i - 1], token_ids[i], k)?;
            acc.push(Some(entries));
        }
        Ok(())
    }

    fn emit_prefill_final_swa_and_callback(
        &self,
        entry: &StepSeqEntry,
        bridge: &dyn LiveGpuBridge,
    ) -> Result<()> {
        let skip_swa_snapshot = self
            .scheduler
            .running_seq(entry.seq_id)
            .and_then(|s| s.req.cache_salt.as_deref())
            .is_some_and(|s| s.starts_with("nocache-"));
        let last_block_hash = if skip_swa_snapshot {
            None
        } else {
            self.scheduler
                .kv_cache()
                .seq_state(entry.seq_id)
                .filter(|kv| kv.hashed_blocks > 0)
                .map(|kv| kv.last_block_hash.0)
        };
        if !entry.prefill_swa_captures.is_empty() {
            bridge.capture_swa_pages(&entry.prefill_swa_captures)?;
        }
        bridge.on_prefill_final(entry, last_block_hash)
    }

    fn sample_prefill_final_live(
        &self,
        entry: &StepSeqEntry,
        report: &ForwardStepReport,
        last_row_logits_opt: Option<Vec<f32>>,
        last_lm_row: usize,
        all_gathered: bool,
        bridge: &dyn LiveGpuBridge,
    ) -> Result<(u32, Option<f32>, Vec<TopLogprobEntry>)> {
        if report.used_rank_local_argmax && last_row_logits_opt.is_none() {
            let ids = bridge.read_target_argmax_slice(last_lm_row, 1)?;
            return Ok((ids[0], None, Vec::new()));
        }
        let last_logits = match last_row_logits_opt {
            Some(v) => v,
            None => bridge
                .read_target_logits_slice(last_lm_row, 1, report.lm_head_rows, all_gathered)?
                .into_iter()
                .next()
                .ok_or_else(|| EngineError::TensorMismatch {
                    tensor: "prefill_logits".to_owned(),
                    reason: "empty GPU logits readback".to_owned(),
                })?,
        };
        let tok = if entry.generated_so_far < entry.min_tokens
            && (self.tokenizer.eos_token_id() as usize) < last_logits.len()
        {
            let mut masked = last_logits.to_vec();
            masked[self.tokenizer.eos_token_id() as usize] = f32::NEG_INFINITY;
            sample_one_token(
                &masked,
                entry.temperature,
                entry.seed.unwrap_or(0),
                entry.prompt_len,
            )?
        } else {
            sample_one_token(
                &last_logits,
                entry.temperature,
                entry.seed.unwrap_or(0),
                entry.prompt_len,
            )?
        };
        let return_as_ids = self
            .scheduler
            .running_seq(entry.seq_id)
            .map(|s| s.req.return_tokens_as_token_ids)
            .unwrap_or(false);
        let (lp_opt, top_lps) = self.extract_logprobs_if_needed(
            &last_logits,
            tok,
            entry.logprobs,
            entry.top_logprobs,
            return_as_ids,
        )?;
        Ok((tok, lp_opt, top_lps))
    }

    /// Phase 1 (fast pre-draft): synchronizes target readback, performs rejection sampling,
    /// pushes accepted/bonus token IDs, and updates EMA acceptance so `DraftPlan` can broadcast
    /// and launch the async `DraftStep` CUDA graph immediately while detokenization, SSE emission,
    /// logprobs, and KV commit/truncate execute in Phase 2 (`flush_deferred_decode_verify_live`).
    fn prepare_decode_verify_step_live(
        &mut self,
        plan: &StepPlan,
        report: &ForwardStepReport,
        bridge: &dyn LiveGpuBridge,
    ) -> Result<DeferredDecodeVerify> {
        let eos_id = self.tokenizer.eos_token_id();
        let max_model_len = self.pipeline.engine_cfg().max_model_len;
        let active_rows = plan.total_active_tokens();
        let all_gathered = self.tp_channel.tp_size() > 1;
        let (argmax_all, logits_all) =
            Self::read_decode_verify_outputs(report, active_rows, all_gathered, bridge)?;

        let mut deferred_entries = Vec::with_capacity(plan.entries.len());
        let mut row_cursor = 0usize;
        for entry in &plan.entries {
            let entry_rows = entry.token_ids.len();
            let (spec_res, emitted, row_indices) = if let Some(ref ids) = argmax_all {
                if self.scheduler.running_seq(entry.seq_id).is_none() {
                    row_cursor += entry_rows;
                    continue;
                }
                let entry_ids = &ids[row_cursor..row_cursor + entry_rows];
                if !entry.draft_tokens.is_empty() {
                    let res = rejection_sample_greedy_ids(
                        entry_ids,
                        &entry.draft_tokens,
                        entry.verify_cap,
                    )?;
                    let toks = res.emitted_tokens.clone();
                    let idxs = res.emitted_row_indices.clone();
                    (Some(res), toks, idxs)
                } else {
                    (None, vec![entry_ids[0]], vec![0usize])
                }
            } else {
                let Some(seq) = self.scheduler.running_seq(entry.seq_id) else {
                    row_cursor += entry_rows;
                    continue;
                };
                let rows_slice =
                    &logits_all.as_ref().expect("logits_all")[row_cursor..row_cursor + entry_rows];
                let target_refs: Vec<&[f32]> = rows_slice.iter().map(Vec::as_slice).collect();
                let draft_refs: Vec<&[f32]> = seq
                    .pending_draft_logits
                    .iter()
                    .map(Vec::as_slice)
                    .collect();
                Self::sample_or_reject_decode_logits(entry, &target_refs, &draft_refs, eos_id)?
            };

            let Some(seq) = self.scheduler.running_seq_mut(entry.seq_id) else {
                row_cursor += entry_rows;
                continue;
            };
            let return_as_ids = seq.req.return_tokens_as_token_ids;
            let skip_swa_snapshot = seq
                .req
                .cache_salt
                .as_deref()
                .is_some_and(|s| s.starts_with("nocache-"));
            let (deferred_tokens, outcome) =
                Self::build_deferred_tokens_for_seq(seq, emitted, row_indices, eos_id, max_model_len);

            if let Some(ref res) = spec_res {
                seq.record_acceptance(res.accepted_drafts, res.verified_drafts);
            }
            if outcome == EmitOutcome::Continue {
                seq.pending_drafts.clear();
                seq.pending_draft_logits.clear();
                if spec_res.is_none() {
                    seq.pending_draft_log_q_max.clear();
                }
            }
            let computed_len = seq.tokens.len().saturating_sub(1);
            if let Some(ref res) = spec_res {
                self.record_conf_log_and_acceptance(
                    entry.seq_id,
                    plan.entries.len() == 1,
                    res,
                    false,
                );
            }

            deferred_entries.push(DeferredVerifyEntry {
                seq_id: entry.seq_id,
                swa_ring_slot: entry.swa_ring_slot,
                row_cursor,
                want_logprobs: entry.logprobs,
                top_logprobs: entry.top_logprobs,
                return_as_ids,
                skip_swa_snapshot,
                computed_len,
                spec_res,
                outcome,
                tokens: deferred_tokens,
            });
            row_cursor += entry_rows;
        }

        Ok(DeferredDecodeVerify {
            logits_all,
            entries: deferred_entries,
        })
    }

    fn read_decode_verify_outputs(
        report: &ForwardStepReport,
        active_rows: usize,
        all_gathered: bool,
        bridge: &dyn LiveGpuBridge,
    ) -> Result<(Option<Vec<u32>>, Option<Vec<Vec<f32>>>)> {
        if report.used_rank_local_argmax {
            Ok((Some(bridge.read_target_argmax_slice(0, active_rows)?), None))
        } else {
            Ok((
                None,
                Some(bridge.read_target_logits_slice(
                    0,
                    active_rows,
                    report.lm_head_rows,
                    all_gathered,
                )?),
            ))
        }
    }

    fn build_deferred_tokens_for_seq(
        seq: &mut SequenceState,
        emitted: Vec<u32>,
        row_indices: Vec<usize>,
        eos_id: u32,
        max_model_len: usize,
    ) -> (Vec<DeferredEmitToken>, EmitOutcome) {
        if seq.tx.is_closed() {
            return (Vec::new(), EmitOutcome::Disconnected);
        }
        let enable_thinking = seq.req.enable_thinking;
        let prompt_tokens = seq.prompt_len();
        let cached_tokens = seq.cached_tokens;
        let mut deferred_tokens = Vec::with_capacity(emitted.len());
        let mut outcome = EmitOutcome::Continue;

        for (tok, row_idx) in emitted.into_iter().zip(row_indices.into_iter()) {
            seq.tokens.push(tok);
            seq.generated_tokens += 1;
            let hit_eos =
                !seq.req.ignore_eos && seq.generated_tokens > seq.req.min_tokens && tok == eos_id;
            let hit_len = seq.generated_tokens >= seq.req.max_tokens;
            let hit_ctx = seq.tokens.len() >= max_model_len;
            let finish_reason = if hit_eos {
                Some("stop".to_owned())
            } else if hit_len || hit_ctx {
                Some("length".to_owned())
            } else {
                None
            };
            let is_finished = finish_reason.is_some();
            deferred_tokens.push(DeferredEmitToken {
                tok,
                row_idx,
                hit_eos,
                finish_reason,
                enable_thinking,
                prompt_tokens,
                cached_tokens,
                completion_tokens: seq.generated_tokens,
            });
            if is_finished {
                outcome = EmitOutcome::Finished;
                break;
            }
        }
        (deferred_tokens, outcome)
    }

    /// Phase 2 (overlapped behind async `DraftStep`): executes detokenization, `ThinkingFilter`,
    /// SSE channel sends, optional logprobs, zero-clone KV block commit/truncation, SWA page
    /// capture, and finished/disconnected sequence cleanup while the GPU runs `DraftStep`.
    fn flush_deferred_decode_verify_live(
        &mut self,
        deferred: DeferredDecodeVerify,
        bridge: &dyn LiveGpuBridge,
    ) -> Result<()> {
        let tp_size = self.tp_channel.tp_size();
        for d_entry in deferred.entries {
            let mut actually_emitted = 0usize;
            let mut outcome = d_entry.outcome;
            for dtok in d_entry.tokens {
                let (lp_opt, top_lps) = if let Some(ref all_rows) = deferred.logits_all {
                    self.extract_logprobs_if_needed(
                        &all_rows[d_entry.row_cursor + dtok.row_idx],
                        dtok.tok,
                        d_entry.want_logprobs,
                        d_entry.top_logprobs,
                        d_entry.return_as_ids,
                    )?
                } else {
                    (None, Vec::new())
                };
                outcome = self.emit_decoded_token_delta(
                    d_entry.seq_id,
                    dtok.tok,
                    dtok.hit_eos,
                    dtok.finish_reason,
                    dtok.enable_thinking,
                    dtok.prompt_tokens,
                    dtok.cached_tokens,
                    dtok.completion_tokens,
                    lp_opt,
                    top_lps,
                    None,
                )?;
                if outcome != EmitOutcome::Disconnected {
                    actually_emitted += 1;
                }
                if outcome != EmitOutcome::Continue {
                    break;
                }
            }

            if let Some(ref res) = d_entry.spec_res {
                record_spec_decode_metrics(&self.metrics, res, actually_emitted);
            } else if actually_emitted > 0 {
                self.metrics
                    .generation_tokens_total
                    .fetch_add(actually_emitted as u64, Ordering::Relaxed);
            }

            match outcome {
                EmitOutcome::Finished => {
                    if d_entry.computed_len > 0 {
                        if let Ok(Some((newly_sealed, _))) = self
                            .scheduler
                            .commit_and_truncate_seq_kv(d_entry.seq_id, d_entry.computed_len, false)
                        {
                            if !d_entry.skip_swa_snapshot && !newly_sealed.is_empty() {
                                self.capture_and_record_swa_pages(
                                    d_entry.swa_ring_slot,
                                    newly_sealed,
                                    bridge,
                                    tp_size,
                                )?;
                            }
                        }
                    }
                    self.record_emit_outcome(d_entry.seq_id, EmitOutcome::Finished, false);
                }
                EmitOutcome::Disconnected => {
                    self.record_emit_outcome(d_entry.seq_id, EmitOutcome::Disconnected, false);
                }
                EmitOutcome::Continue => {
                    match self.scheduler.commit_and_truncate_seq_kv(
                        d_entry.seq_id,
                        d_entry.computed_len,
                        true,
                    ) {
                        Ok(Some((newly_sealed, cow_opt))) => {
                            if !d_entry.skip_swa_snapshot && !newly_sealed.is_empty() {
                                self.capture_and_record_swa_pages(
                                    d_entry.swa_ring_slot,
                                    newly_sealed,
                                    bridge,
                                    tp_size,
                                )?;
                            }
                            if let Some(cow_copy) = cow_opt {
                                self.scheduler.push_cow_copy(cow_copy);
                            }
                        }
                        Ok(None) => {}
                        Err(err) => {
                            self.scheduler.fail_sequence(d_entry.seq_id, err.to_string());
                            self.cleanup_seq_state(d_entry.seq_id);
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn capture_and_record_swa_pages(
        &mut self,
        swa_ring_slot: usize,
        newly_sealed: Vec<(usize, crate::kv_cache::BlockId, crate::kv_cache::BlockHash)>,
        bridge: &dyn LiveGpuBridge,
        tp_size: usize,
    ) -> Result<()> {
        let caps: Vec<SwaPageCapture> = newly_sealed
            .into_iter()
            .map(|(logical_block, phys_id, hash)| SwaPageCapture {
                swa_ring_slot,
                logical_block,
                phys_block: phys_id.0,
                block_hash: hash.0,
            })
            .collect();
        bridge.capture_swa_pages(&caps)?;
        if tp_size > 1 {
            for cap in caps {
                self.scheduler.push_swa_capture(cap);
            }
        }
        Ok(())
    }

    fn execute_lockstep_draft_step_live(
        &mut self,
        agreed_plan: &[DraftSeqInput],
        bridge: &dyn LiveGpuBridge,
        prof_enabled: bool,
        deferred_verify: &mut Option<DeferredDecodeVerify>,
    ) -> Result<u64> {
        let (n_spec, mask_token_id) = match self.drafter.as_ref() {
            Some(d) => (d.num_spec_tokens(), d.mask_token_id()),
            None => return Ok(0),
        };
        let max_verify_rows = self.scheduler.config().max_verify_rows;
        let num_reqs = agreed_plan.len();
        let eff_width = |e: &DraftSeqInput| -> usize {
            if e.draft_width > 0 {
                e.draft_width.min(n_spec)
            } else {
                n_spec
            }
        };
        let total_draft_rows: usize = agreed_plan.iter().map(eff_width).sum();
        if total_draft_rows == 0 {
            if self.tp_channel.tp_rank() == 0 {
                self.clear_pending_drafts_on_rank0(agreed_plan);
            }
            return Ok(0);
        }
        let max_n_spec = agreed_plan
            .iter()
            .map(eff_width)
            .max()
            .unwrap_or(n_spec)
            .max(1);
        let is_ragged = agreed_plan.iter().any(|e| eff_width(e) != max_n_spec);
        let all_greedy = agreed_plan.iter().all(|e| e.temperature <= 0.0);
        let bucket_rows = self
            .pipeline
            .graph_runner()
            .select_bucket(total_draft_rows)
            .unwrap_or(total_draft_rows);

        bridge.stage_draft_inputs(agreed_plan, bucket_rows, mask_token_id, max_n_spec)?;
        if prof_enabled {
            bridge.profile_mark_draft_start();
        }
        let draft_report = self.run_drafter_step(
            num_reqs,
            total_draft_rows,
            max_n_spec,
            is_ragged,
            all_greedy,
            max_verify_rows,
            n_spec,
        )?;

        // Overlap deferred Phase 2 decode host work while the GPU runs the async `DraftStep` CUDA graph.
        if let Some(dv) = deferred_verify.take() {
            self.flush_deferred_decode_verify_live(dv, bridge)?;
        }

        if prof_enabled {
            let draft_graph_hit = matches!(
                draft_report.execution_mode,
                ExecutionMode::GraphReplayed { .. }
            );
            bridge.profile_mark_draft_fwd_end(draft_graph_hit);
        }
        let confgate = self.drafter.as_ref().expect("drafter checked above").confgate();
        let results = if draft_report.used_persistent_markov {
            bridge.finish_persistent_draft_proposals(
                agreed_plan,
                max_n_spec,
                confgate,
                max_verify_rows,
            )?
        } else {
            bridge.finish_draft_proposals_budgeted(
                agreed_plan,
                max_n_spec,
                confgate,
                max_verify_rows,
            )?
        };

        let (agreed_caps, mismatches) = if draft_report.used_persistent_markov {
            let caps: Vec<i32> = results.iter().map(|(_, cap)| *cap).collect();
            (caps, 0u64)
        } else {
            let local_caps: Vec<i32> = results.iter().map(|(_, cap)| *cap).collect();
            self.tp_channel.broadcast_caps(&local_caps)?
        };
        self.tp_cap_mismatches_total += mismatches;

        if self.tp_channel.tp_rank() == 0 {
            let proposals = results.into_iter().map(|(p, _)| p).collect();
            self.store_pending_draft_proposals(
                agreed_plan.iter().map(|e| e.seq_id),
                proposals,
                &agreed_caps,
                n_spec,
            );
        }
        Ok(mismatches)
    }

    fn clear_pending_drafts_on_rank0(&mut self, agreed_plan: &[DraftSeqInput]) {
        for entry in agreed_plan {
            if let Some(seq) = self.scheduler.running_seq_mut(entry.seq_id) {
                seq.pending_drafts.clear();
                seq.pending_draft_logits.clear();
                seq.pending_draft_log_q_max.clear();
                seq.pending_verify_cap = 0;
            }
        }
    }
}

fn rejection_sample_greedy_ids(
    target_argmax_ids: &[u32],
    draft_tokens: &[u32],
    cap: usize,
) -> Result<RejectionResult> {
    let eff_cap = cap.min(draft_tokens.len());
    if target_argmax_ids.len() <= eff_cap {
        return Err(EngineError::TensorMismatch {
            tensor: "target_argmax_ids".to_owned(),
            reason: format!(
                "need at least {} argmax ids for cap {eff_cap}, got {}",
                eff_cap + 1,
                target_argmax_ids.len()
            ),
        });
    }
    let mut emitted_tokens = Vec::with_capacity(eff_cap + 1);
    let mut emitted_row_indices = Vec::with_capacity(eff_cap + 1);
    let mut accepted = 0usize;
    for i in 0..eff_cap {
        let target_tok = target_argmax_ids[i];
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
    emitted_tokens.push(target_argmax_ids[eff_cap]);
    emitted_row_indices.push(eff_cap);
    Ok(RejectionResult {
        emitted_tokens,
        emitted_row_indices,
        verified_drafts: eff_cap,
        accepted_drafts: accepted,
    })
}

fn sample_one_token(logits: &[f32], temperature: f32, seed: u64, pos: usize) -> Result<u32> {
    if temperature <= 0.0 {
        Ok(fused_markov_step_reduce(logits)?.argmax_id)
    } else {
        let probs = softmax_with_temperature(logits, temperature)?;
        let mut rng = StepRng::new(seed, pos, 0x5A11E);
        Ok(sample_categorical(&probs, rng.next_f64()))
    }
}

enum RuntimeCmd {
    Submit {
        req: GenerateRequest,
        tx: mpsc::UnboundedSender<Result<TokenDelta>>,
    },
    Shutdown,
}

struct AliveDropGuard(Arc<AtomicBool>);

impl Drop for AliveDropGuard {
    fn drop(&mut self) {
        self.0.store(false, Ordering::Release);
    }
}

/// Async `InferenceRuntime` facade driving `Dsv4Engine` on a dedicated Tokio worker task
/// (or a dedicated OS thread for live GPU execution, joined cleanly on `shutdown()`).
pub struct Dsv4Runtime {
    model_cfg: ModelConfig,
    engine_cfg: EngineConfig,
    metrics: Arc<MetricsRegistry>,
    tokenizer: Arc<dyn ChatTokenizer>,
    raw_encoder: Option<RawEncoderFn>,
    cmd_tx: mpsc::UnboundedSender<RuntimeCmd>,
    wake: Arc<Notify>,
    max_logprobs: usize,
    alive: Arc<AtomicBool>,
    engine_thread: std::sync::Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl Dsv4Runtime {
    /// Start the continuous-batching engine loop, propagating live OS thread spawn failures.
    pub fn try_start(engine: Dsv4Engine, max_logprobs: usize) -> Result<Self> {
        let model_cfg = engine.pipeline.model_cfg().clone();
        let engine_cfg = engine.pipeline.engine_cfg().clone();
        let metrics = Arc::clone(&engine.metrics);
        let tokenizer = Arc::clone(&engine.tokenizer);
        let raw_encoder = engine.raw_encoder.clone();
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel::<RuntimeCmd>();
        let wake = Arc::new(Notify::new());
        let wake_worker = Arc::clone(&wake);
        let alive = Arc::new(AtomicBool::new(true));
        let alive_worker = Arc::clone(&alive);

        let engine_thread = if engine.is_live() {
            let handle = std::thread::Builder::new()
                .name("dsv4-engine-loop".to_owned())
                .spawn(move || run_live_engine_loop(engine, cmd_rx, alive_worker))
                .map_err(|e| EngineError::Io {
                    path: "dsv4-engine-loop".to_owned(),
                    reason: format!("failed to spawn engine thread: {e}"),
                })?;
            Some(handle)
        } else {
            tokio::spawn(run_async_engine_loop(engine, cmd_rx, wake_worker, alive_worker));
            None
        };

        Ok(Self {
            model_cfg,
            engine_cfg,
            metrics,
            tokenizer,
            raw_encoder,
            cmd_tx,
            wake,
            max_logprobs,
            alive,
            engine_thread: std::sync::Mutex::new(engine_thread),
        })
    }

    /// Start the continuous-batching engine loop on the current Tokio runtime.
    pub fn start(engine: Dsv4Engine, max_logprobs: usize) -> Self {
        Self::try_start(engine, max_logprobs).expect("dsv4 engine thread spawn failed")
    }

    pub fn shutdown(&self) {
        self.alive.store(false, Ordering::Release);
        let _ = self.cmd_tx.send(RuntimeCmd::Shutdown);
        self.wake.notify_one();
        if let Ok(mut guard) = self.engine_thread.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
    }
}

impl Drop for Dsv4Runtime {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn enqueue_runtime_submit(
    engine: &mut Dsv4Engine,
    req: GenerateRequest,
    tx: mpsc::UnboundedSender<Result<TokenDelta>>,
) -> bool {
    let is_long = req.prompt_tokens.len() >= 1024;
    if let Err(err) = engine.enqueue(req, tx.clone()) {
        let _ = tx.send(Err(err));
    }
    is_long
}

fn drain_pending_cmds(
    engine: &mut Dsv4Engine,
    cmd_rx: &mut mpsc::UnboundedReceiver<RuntimeCmd>,
) -> (bool, bool) {
    let mut shutdown = false;
    let mut saw_long_submit = false;
    while let Ok(cmd) = cmd_rx.try_recv() {
        match cmd {
            RuntimeCmd::Submit { req, tx } => {
                saw_long_submit |= enqueue_runtime_submit(engine, req, tx);
            }
            RuntimeCmd::Shutdown => shutdown = true,
        }
    }
    (shutdown, saw_long_submit)
}

fn coalesce_idle_arrivals(
    engine: &mut Dsv4Engine,
    cmd_rx: &mut mpsc::UnboundedReceiver<RuntimeCmd>,
    shutdown: &mut bool,
) {
    if !engine.scheduler.config().batch_prefill_enabled {
        return;
    }
    let mut elapsed_ms = 0u64;
    let mut slice_ms = 12u64;
    while elapsed_ms < 25 {
        let wait_ms = slice_ms.min(25 - elapsed_ms);
        std::thread::sleep(std::time::Duration::from_millis(wait_ms));
        elapsed_ms += wait_ms;
        let mut got_new = false;
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                RuntimeCmd::Submit { req, tx } => {
                    got_new = true;
                    enqueue_runtime_submit(engine, req, tx);
                }
                RuntimeCmd::Shutdown => *shutdown = true,
            }
        }
        if *shutdown || !got_new {
            break;
        }
        slice_ms = 5;
    }
}

fn shutdown_live_engine(engine: &Dsv4Engine) {
    let _ = engine.signal_tp_shutdown();
    if let Some(ref b) = engine.live_bridge {
        let _ = b.synchronize();
    }
}

fn run_live_engine_loop(
    mut engine: Dsv4Engine,
    mut cmd_rx: mpsc::UnboundedReceiver<RuntimeCmd>,
    alive: Arc<AtomicBool>,
) {
    let _alive_guard = AliveDropGuard(alive);
    loop {
        let was_idle = !engine.scheduler.has_pending_work();
        let (mut shutdown, saw_long_submit) = drain_pending_cmds(&mut engine, &mut cmd_rx);
        if !shutdown && was_idle && saw_long_submit {
            coalesce_idle_arrivals(&mut engine, &mut cmd_rx, &mut shutdown);
        }
        if shutdown {
            shutdown_live_engine(&engine);
            break;
        }
        if engine.scheduler.has_pending_work() {
            if let Err(err) = engine.step_once() {
                tracing::error!(error = %err, "dsv4 live GPU step failed; failing active requests");
                engine.fail_all_running(&err.to_string());
            }
            continue;
        }
        engine.reap_cancelled();
        match cmd_rx.blocking_recv() {
            Some(RuntimeCmd::Submit { req, tx }) => {
                if enqueue_runtime_submit(&mut engine, req, tx) {
                    coalesce_idle_arrivals(&mut engine, &mut cmd_rx, &mut shutdown);
                    if shutdown {
                        shutdown_live_engine(&engine);
                        break;
                    }
                }
            }
            Some(RuntimeCmd::Shutdown) | None => {
                shutdown_live_engine(&engine);
                break;
            }
        }
    }
}

async fn run_async_engine_loop(
    mut engine: Dsv4Engine,
    mut cmd_rx: mpsc::UnboundedReceiver<RuntimeCmd>,
    wake_worker: Arc<Notify>,
    alive: Arc<AtomicBool>,
) {
    let _alive_guard = AliveDropGuard(alive);
    loop {
        let (shutdown, _) = drain_pending_cmds(&mut engine, &mut cmd_rx);
        if shutdown {
            let _ = engine.signal_tp_shutdown();
            break;
        }

        if engine.scheduler.has_pending_work() {
            if let Err(err) = engine.step_once() {
                tracing::error!(error = %err, "dsv4 engine step failed; failing active requests");
                engine.fail_all_running(&err.to_string());
            }
            tokio::task::yield_now().await;
        } else {
            engine.reap_cancelled();
            tokio::select! {
                maybe_cmd = cmd_rx.recv() => {
                    match maybe_cmd {
                        Some(RuntimeCmd::Submit { req, tx }) => {
                            enqueue_runtime_submit(&mut engine, req, tx);
                        }
                        Some(RuntimeCmd::Shutdown) | None => {
                            let _ = engine.signal_tp_shutdown();
                            break;
                        }
                    }
                }
                _ = wake_worker.notified() => {}
            }
        }
    }
}

impl InferenceRuntime for Dsv4Runtime {
    fn model_config(&self) -> &ModelConfig {
        &self.model_cfg
    }

    fn engine_config(&self) -> &EngineConfig {
        &self.engine_cfg
    }

    fn metrics(&self) -> &Arc<MetricsRegistry> {
        &self.metrics
    }

    fn submit(&self, req: GenerateRequest) -> Result<mpsc::UnboundedReceiver<Result<TokenDelta>>> {
        if req.prompt_tokens.is_empty() {
            return Err(EngineError::Config {
                field: "prompt_tokens".to_owned(),
                reason: "prompt_tokens must be non-empty".to_owned(),
            });
        }
        if req.prompt_tokens.len() > self.engine_cfg.max_model_len {
            return Err(EngineError::Capacity(format!(
                "prompt length {} exceeds max_model_len {}",
                req.prompt_tokens.len(),
                self.engine_cfg.max_model_len
            )));
        }
        if req.top_logprobs > self.max_logprobs {
            return Err(EngineError::Config {
                field: "top_logprobs".to_owned(),
                reason: format!(
                    "{} exceeds server max_logprobs {}",
                    req.top_logprobs, self.max_logprobs
                ),
            });
        }
        let (tx, rx) = mpsc::unbounded_channel();
        self.cmd_tx
            .send(RuntimeCmd::Submit { req, tx })
            .map_err(|_| EngineError::Capacity("dsv4 runtime worker is shut down".to_owned()))?;
        self.wake.notify_one();
        Ok(rx)
    }

    fn tokenizer(&self) -> Option<&dyn ChatTokenizer> {
        Some(self.tokenizer.as_ref())
    }

    fn encode_raw(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        match self.raw_encoder {
            Some(ref f) => f(text, add_special_tokens),
            None => self.tokenizer.encode_raw(text, add_special_tokens),
        }
    }

    fn max_logprobs(&self) -> usize {
        self.max_logprobs
    }

    fn is_ready(&self) -> bool {
        self.alive.load(Ordering::Acquire) && !self.cmd_tx.is_closed()
    }
}
