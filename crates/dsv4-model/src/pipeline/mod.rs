// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! DeepSeek V4 Flash target forward pipeline with CUDA Graph capture/replay,
//! overlapped drafter context projection, and opt-in `LossyFlags`.

mod attention;
mod compressor;
mod head;
mod helpers;
mod mhc_step;
mod moe;
mod profiler;
mod step;

pub(crate) use helpers::{
    env_flag, launch_mhc_mixes_step, run_all_reduce_mhc_post_update, run_dense_linear,
    run_grouped_wq_a_wkv_and_norms, run_mhc_head_collapse_and_norm, run_shared_expert_ffn,
    run_wo_a_batched, MhcParams, MhcPingPong,
};
pub use profiler::profile_timing_enabled;

use crate::arena::{ScratchArena, NUM_AUX_TAPS};
use crate::cuda_graph::{CudaGraphRunner, ExecutionMode, GraphKind};
use crate::weights::ModelWeights;
use dsv4_attn::AttentionKernels;
use dsv4_comm::CommBackend;
use dsv4_core::{EngineConfig, EngineError, ModelConfig, Result};
use dsv4_cuda::CudaEvent;
use dsv4_exl3::Exl3Kernels;
use profiler::{EagerPhaseProfiler, StepProfiler};
use std::collections::BTreeMap;
use std::sync::Arc;
use step::ForwardStepCtx;

/// Row chunk size used when all-gathering full BF16 `lm_head` logits across TP ranks
/// so each `all_gather_bytes` stays comfortably within `RoceConfig::DEFAULT_MAX_GATHER_BYTES` (16 MiB).
pub const LM_HEAD_AG_CHUNK_ROWS: usize = crate::arena::DEFAULT_LM_HEAD_MAX_ROWS;

/// Selects which final hidden rows are projected through `lm_head` at the end of a forward pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum LmHeadMode {
    /// Project all `final_rows` (decode/verify steps; full logits require `<= arena.dims.lm_head_max_rows`).
    AllRows,
    /// Project only the last row (`final_rows - 1`) into slot `0` of `lm_head_logits` / `argmax_out`
    /// (standard final prefill chunks without `prompt_logprobs`).
    LastRowOnly,
    /// Skip `lm_head` completely (non-final prefill chunks without `prompt_logprobs`).
    Skip,
    /// Skip `lm_head` inside `forward_step` so all `active_rows` remain in `arena.head.final_hidden`
    /// for lockstep 64-row streaming `prompt_logprobs` evaluation.
    DeferredChunked,
}

/// Step inputs prepared on CPU before launching the target forward pass.
#[derive(Debug, Clone)]
pub struct ForwardStepInput {
    pub token_ids: Vec<u32>,
    /// Token positions (`I64` matching `dsv4-attn` CUDA kernels).
    pub positions: Vec<i64>,
    pub num_reqs: usize,
    pub is_causal: bool,
    pub is_verify: bool,
    /// Per-row padding mask (`1` = skip routed MoE, `0` = live).
    pub padding_mask: Vec<u8>,
    /// Use rank-local greedy argmax fast path (all requests greedy and no logprobs requested).
    pub use_rank_local_argmax: bool,
    /// Overlap drafter `main_proj` + `main_norm` + context KV precompute beside `lm_head`.
    pub overlap_drafter_context: bool,
    /// Allow CUDA Graph capture/replay when `rows <= max_graph_bucket`.
    pub allow_cuda_graph: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForwardStepReport {
    pub execution_mode: ExecutionMode,
    pub effective_rows: usize,
    pub active_rows: usize,
    pub lm_head_rows: usize,
    pub overlapped_drafter_context: bool,
    pub used_rank_local_argmax: bool,
    pub applied_union_top5: bool,
    pub applied_coschedule_side_stream: bool,
}

/// Apply `arch-topk-union` (`ua2`) mask in-place on router outputs (`[rows, topk]`, `topk == 6`):
/// on verify steps with `rows <= 8`, drops the 6th expert slot (`col == topk - 1`) on rows where
/// that expert is not selected as the 6th expert by at least 2 rows, renormalizing remaining weights.
pub fn apply_union_top5_ua2(
    expert_ids: &mut [i32],
    expert_weights: &mut [f32],
    rows: usize,
    topk: usize,
    routed_scaling_factor: f32,
) {
    if rows == 0
        || rows > 8
        || topk < 2
        || expert_ids.len() < rows * topk
        || expert_weights.len() < rows * topk
    {
        return;
    }
    let last_col = topk - 1;
    let mut sixth_counts = BTreeMap::<i32, usize>::new();
    for r in 0..rows {
        let id = expert_ids[r * topk + last_col];
        if id >= 0 {
            *sixth_counts.entry(id).or_insert(0) += 1;
        }
    }
    for r in 0..rows {
        let base = r * topk;
        let id6 = expert_ids[base + last_col];
        if id6 >= 0 && sixth_counts.get(&id6).copied().unwrap_or(0) < 2 {
            expert_ids[base + last_col] = -1;
            expert_weights[base + last_col] = 0.0;
            let sum: f32 = expert_weights[base..base + last_col].iter().sum();
            if sum > 0.0 {
                let scale = routed_scaling_factor / sum;
                for w in &mut expert_weights[base..base + last_col] {
                    *w *= scale;
                }
            }
        }
    }
}

/// Complete DeepSeek V4 Flash execution pipeline bound to frozen crate traits.
pub struct Dsv4Pipeline {
    model_cfg: ModelConfig,
    engine_cfg: EngineConfig,
    weights: Arc<ModelWeights>,
    arena: ScratchArena,
    exl3: Arc<dyn Exl3Kernels>,
    attn: Arc<dyn AttentionKernels>,
    comm: Arc<dyn CommBackend>,
    graph_runner: CudaGraphRunner,
    /// Reusable CUDA-graph-capturable events for side-stream overlap.
    cosched_fork_event: CudaEvent,
    cosched_join_event: CudaEvent,
    /// Enables 16-SM Green Context `side_stream` co-scheduling on captured decode/verify graphs
    /// (default `true`; opt out via `--no-coschedule-side-stream`; automatically disabled on
    /// eager prefill so full prefill keeps all SMs).
    coschedule_side_stream: bool,
    /// Optional explicit `dspark_target_layer_ids` from `config.json`.
    dspark_target_layer_ids: Option<[usize; NUM_AUX_TAPS]>,
    /// Opt-in eager prefill CUDA-event phase profiler (enabled ONLY via `with_profile_timing(true)`).
    eager_profiler: Option<EagerPhaseProfiler>,
    eos_token_id: Option<usize>,
}

impl Dsv4Pipeline {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_cfg: ModelConfig,
        engine_cfg: EngineConfig,
        weights: Arc<ModelWeights>,
        arena: ScratchArena,
        exl3: Arc<dyn Exl3Kernels>,
        attn: Arc<dyn AttentionKernels>,
        comm: Arc<dyn CommBackend>,
        graph_runner: CudaGraphRunner,
    ) -> Result<Self> {
        model_cfg.validate()?;
        if weights.layers.len() != model_cfg.num_hidden_layers {
            return Err(EngineError::Config {
                field: "weights.layers".to_owned(),
                reason: format!(
                    "expected {} layers, got {}",
                    model_cfg.num_hidden_layers,
                    weights.layers.len()
                ),
            });
        }
        let cosched_fork_event = graph_runner.ops().create_event()?;
        let cosched_join_event = graph_runner.ops().create_event()?;

        Ok(Self {
            model_cfg,
            engine_cfg,
            weights,
            arena,
            exl3,
            attn,
            comm,
            graph_runner,
            cosched_fork_event,
            cosched_join_event,
            coschedule_side_stream: true,
            dspark_target_layer_ids: None,
            eager_profiler: None,
            eos_token_id: None,
        })
    }

    /// Configure explicit `dspark_target_layer_ids` from `config.json`.
    /// V4 Flash taps post-FFN of `target_layer_ids` directly (`0..num_hidden_layers`).
    pub fn with_dspark_target_layer_ids(mut self, target_layer_ids: &[usize]) -> Result<Self> {
        if target_layer_ids.is_empty() {
            self.dspark_target_layer_ids = None;
            return Ok(self);
        }
        if target_layer_ids.len() != NUM_AUX_TAPS {
            return Err(EngineError::Config {
                field: "dspark_target_layer_ids".to_owned(),
                reason: format!(
                    "expected {} DSpark aux target layer IDs, got {:?}",
                    NUM_AUX_TAPS, target_layer_ids
                ),
            });
        }
        let n = self.model_cfg.num_hidden_layers;
        let mut arr = [0usize; NUM_AUX_TAPS];
        for (i, &tid) in target_layer_ids.iter().enumerate() {
            if tid >= n {
                return Err(EngineError::Config {
                    field: "dspark_target_layer_ids".to_owned(),
                    reason: format!("target layer id {tid} out of range 0..{n}"),
                });
            }
            arr[i] = tid;
        }
        self.dspark_target_layer_ids = Some(arr);
        Ok(self)
    }

    /// Enable or disable decode/verify `side_stream` co-scheduling (default ON; opt out via
    /// `--no-coschedule-side-stream`).
    pub fn with_coschedule_side_stream(mut self, enabled: bool) -> Self {
        self.coschedule_side_stream = enabled;
        self
    }

    pub fn coschedule_side_stream(&self) -> bool {
        self.coschedule_side_stream
    }

    /// Enable opt-in CUDA-event sub-phase profiling on eager prefill steps (never active inside
    /// CUDA Graph capture; zero overhead when `false`). Only enable with real CUDA streams.
    pub fn with_profile_timing(mut self, enabled: bool) -> Self {
        self.eager_profiler = enabled.then(EagerPhaseProfiler::default);
        self
    }

    pub fn with_eos_token_id(mut self, eos_token_id: Option<usize>) -> Self {
        self.eos_token_id = eos_token_id;
        self
    }

    /// Flush the most recent eager prefill phase breakdown log (called right after
    /// `ev_fwd_end.sync()` when `DSV4_PROFILE_TIMING=1` so zero extra GPU sync is needed).
    pub fn flush_eager_profile_log(&mut self, step_id: u64, tp_rank: usize, sync_if_needed: bool) {
        if let Some(ref mut prof) = self.eager_profiler {
            prof.flush_log(step_id, tp_rank, sync_if_needed);
        }
    }

    pub fn model_cfg(&self) -> &ModelConfig {
        &self.model_cfg
    }

    pub fn engine_cfg(&self) -> &EngineConfig {
        &self.engine_cfg
    }

    pub fn arena(&self) -> &ScratchArena {
        &self.arena
    }

    pub fn weights(&self) -> &Arc<ModelWeights> {
        &self.weights
    }

    pub fn graph_runner(&self) -> &CudaGraphRunner {
        &self.graph_runner
    }

    pub fn graph_runner_mut(&mut self) -> &mut CudaGraphRunner {
        &mut self.graph_runner
    }

    /// Layer IDs whose post-FFN residual stream (`res_cur.mean(dim=1)`) feeds the DSpark
    /// drafter's `main_proj` (`[40, 41, 42]` on 43-layer V4 Flash).
    pub fn aux_tap_layer_ids(&self) -> [usize; NUM_AUX_TAPS] {
        if let Some(targets) = self.dspark_target_layer_ids {
            return targets;
        }
        let n = self.model_cfg.num_hidden_layers;
        let last = n.saturating_sub(1);
        [last.saturating_sub(2), last.saturating_sub(1), last]
    }

    /// Execute one full target forward pass (CUDA graph capture/replay or eager fallback),
    /// projecting all active rows through `lm_head`.
    pub fn forward_step(&mut self, step: &ForwardStepInput) -> Result<ForwardStepReport> {
        self.forward_step_with_lm_head(step, LmHeadMode::AllRows)
    }

    /// Execute one full target forward pass with explicit `LmHeadMode` row selection so
    /// prefill chunks avoid projecting unused tokens or allocating `[chunk_size, vocab]` logits.
    pub fn forward_step_with_lm_head(
        &mut self,
        step: &ForwardStepInput,
        lm_head_mode: LmHeadMode,
    ) -> Result<ForwardStepReport> {
        self.forward_step_with_lm_head_and_ranges(step, lm_head_mode, &[])
    }

    /// Execute one full target forward pass with explicit `LmHeadMode` and multi-sequence
    /// prefill row ranges.
    pub fn forward_step_with_lm_head_and_ranges(
        &mut self,
        step: &ForwardStepInput,
        lm_head_mode: LmHeadMode,
        prefill_seq_ranges: &[(usize, usize)],
    ) -> Result<ForwardStepReport> {
        let active_rows = step.token_ids.len();
        if active_rows == 0 {
            return Err(EngineError::Config {
                field: "token_ids".to_owned(),
                reason: "forward_step requires at least 1 token".to_owned(),
            });
        }
        if step.positions.len() != active_rows {
            return Err(EngineError::Config {
                field: "positions".to_owned(),
                reason: format!(
                    "positions len {} != token_ids len {active_rows}",
                    step.positions.len()
                ),
            });
        }

        let will_use_graph = step.allow_cuda_graph
            && lm_head_mode == LmHeadMode::AllRows
            && self.graph_runner.select_bucket(active_rows).is_some();
        let max_needed_rows = if will_use_graph {
            self.graph_runner
                .select_bucket(active_rows)
                .unwrap_or(active_rows)
        } else {
            active_rows
        };
        if max_needed_rows > self.arena.dims.max_rows {
            return Err(EngineError::Capacity(format!(
                "forward_step rows ({max_needed_rows}) exceeds ScratchArena capacity ({})",
                self.arena.dims.max_rows
            )));
        }

        let aux_taps = self.aux_tap_layer_ids();
        let ops = Arc::clone(self.graph_runner.ops());
        let mut eager_prof = self.eager_profiler.take();
        let profile_eager = eager_prof.is_some() && !will_use_graph;
        let ctx = ForwardStepCtx::new(
            &self.model_cfg,
            &self.engine_cfg,
            &self.weights,
            &self.arena,
            self.exl3.as_ref(),
            self.attn.as_ref(),
            self.comm.as_ref(),
            ops.as_ref(),
            self.cosched_fork_event,
            self.cosched_join_event,
            self.coschedule_side_stream,
            aux_taps,
            step,
            lm_head_mode,
            prefill_seq_ranges,
            will_use_graph,
            self.eos_token_id,
        )?;
        let graph_kind = GraphKind::DecodeVerifyShape {
            is_causal: step.is_causal,
            is_verify: step.is_verify,
            use_argmax: step.use_rank_local_argmax,
            overlap_draft: step.overlap_drafter_context && self.weights.drafter.is_some(),
            seq_bucket: ctx.seq_bucket,
        };

        let mut applied_union_top5 = false;
        let mut overlapped_drafter_context = false;
        let mut effective_rows_out = active_rows;
        let mut lm_head_rows_out = active_rows;

        let run_res = self.graph_runner.run_step(
            graph_kind,
            active_rows,
            will_use_graph,
            |rows, main_stream| {
                let mut prof = StepProfiler::new(&mut eager_prof, profile_eager, main_stream)?;
                effective_rows_out = rows;

                let step_meta = ctx.build_step_meta(rows);
                ctx.attn.build_batched_swa_metadata(main_stream, &step_meta)?;

                let mut pending_side_attn_mhc =
                    ctx.run_entry_embed_mhc(main_stream, rows, &mut prof)?;
                let mut mhc = MhcPingPong::from_arena(ctx.arena);
                let mut cur_layer_in = ctx.arena.backbone.layer_input;

                for layer in &ctx.weights.layers {
                    let lid = layer.layer_id;
                    let cr = ctx.model_cfg.compress_ratio(lid);

                    ctx.run_layer_attention(
                        main_stream,
                        layer,
                        cr,
                        cur_layer_in,
                        &step_meta,
                        &mut pending_side_attn_mhc,
                        &mut prof,
                    )?;
                    let defer_v4_ffn_post_res = ctx.run_attn_to_ffn_mhc(
                        main_stream,
                        layer,
                        &mut mhc,
                        rows,
                        pending_side_attn_mhc,
                        &mut prof,
                    )?;
                    let pending_side_ffn_mhc = ctx.run_layer_moe(
                        main_stream,
                        layer,
                        &mhc,
                        rows,
                        defer_v4_ffn_post_res,
                        &mut applied_union_top5,
                        &mut prof,
                    )?;
                    let (out_target, next_side_attn) = ctx.run_ffn_exit_mhc_and_taps(
                        main_stream,
                        lid,
                        &mut mhc,
                        rows,
                        pending_side_ffn_mhc,
                        &mut prof,
                    )?;
                    pending_side_attn_mhc = next_side_attn;
                    cur_layer_in = out_target;
                }
                if pending_side_attn_mhc {
                    ctx.ops
                        .stream_wait_event(main_stream, ctx.cosched_join_event)?;
                }

                if step.overlap_drafter_context {
                    if let Some(ref drafter) = ctx.weights.drafter {
                        overlapped_drafter_context = true;
                        ctx.run_drafter_context_precompute(
                            main_stream,
                            drafter,
                            &step_meta,
                            rows,
                            &mut prof,
                        )?;
                    }
                }

                lm_head_rows_out =
                    ctx.run_lm_head(main_stream, cur_layer_in, rows, &mut prof)?;
                prof.finish(active_rows, rows, lm_head_mode);
                Ok(())
            },
        );
        self.eager_profiler = eager_prof;
        let execution_mode = run_res?;

        if let ExecutionMode::GraphReplayed { bucket_rows } = execution_mode {
            effective_rows_out = bucket_rows;
            lm_head_rows_out = match lm_head_mode {
                LmHeadMode::Skip | LmHeadMode::DeferredChunked => 0,
                LmHeadMode::LastRowOnly => 1,
                LmHeadMode::AllRows => bucket_rows,
            };
            overlapped_drafter_context =
                step.overlap_drafter_context && self.weights.drafter.is_some();
            let v4_ua2 = env_flag("DSV4_UNION_TOP5", true);
            applied_union_top5 = (self.engine_cfg.lossy.union_top5 || v4_ua2)
                && step.is_verify
                && bucket_rows <= 8
                && self.model_cfg.num_experts_per_tok == 6;
        }

        Ok(ForwardStepReport {
            execution_mode,
            effective_rows: effective_rows_out,
            active_rows,
            lm_head_rows: lm_head_rows_out,
            overlapped_drafter_context,
            used_rank_local_argmax: step.use_rank_local_argmax && lm_head_rows_out > 0,
            applied_union_top5,
            applied_coschedule_side_stream: ctx.use_cosched,
        })
    }
}
