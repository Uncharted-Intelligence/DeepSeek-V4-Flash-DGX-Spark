// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! 3-layer DSpark MTP speculative drafter, Confidence Depth Gate (`confgate`),
//! fused Markov step reduction, and exact lossless rejection sampling.

mod confgate;
mod sampling;
mod step;

pub use confgate::{
    allocate_edgeagent_draft_widths, build_verify_padding_mask, parse_confgate_coef,
    parse_confgate_costs, select_verify_graph_bucket, ConfGateConfig, ConfGateMode,
    DEFAULT_DSV4_GRAPH_BUCKETS, DEFAULT_DSV4_MULTI_ROW_SCALE, DEFAULT_DSV4_PAD_ROW_FRAC,
    DEFAULT_DSV4_RX_CLIFF_MS, DEFAULT_V4_FLASH_COEF, DEFAULT_V4_FLASH_TP2_COST_MS,
};
pub use sampling::{
    combine_tp_markov_reduce, extract_prompt_logprobs_pos, extract_top_logprobs,
    fused_markov_step_reduce, record_spec_decode_metrics, rejection_sample_greedy,
    rejection_sample_stochastic, sample_categorical, softmax_with_temperature,
    softmax_with_temperature_and_log_q_max, MarkovShardReduce, MarkovStepReduce, RejectionResult,
    StepRng,
};

use crate::arena::ScratchArena;
use crate::cuda_graph::{CudaGraphRunner, ExecutionMode, GraphKind};
use crate::pipeline::MhcPingPong;
use crate::weights::ModelWeights;
use dsv4_attn::{AttentionKernels, StepAttnMetadata};
use dsv4_comm::CommBackend;
use dsv4_core::{DevicePtr, EngineConfig, EngineError, ModelConfig, Result};
use dsv4_cuda::CudaEvent;
use dsv4_exl3::Exl3Kernels;
use std::sync::Arc;
use step::DraftStepCtx;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DraftStepReport {
    pub execution_mode: ExecutionMode,
    pub num_reqs: usize,
    pub num_spec_tokens: usize,
    pub markov_step0_overlapped: bool,
    pub cap_broadcasted: bool,
    /// `true` when `CommBackend::markov_walk_greedy` executed the entire greedy Markov
    /// walk + distributed 16 B/req RoCE AG inside the step (zero host sync loop, zero TCP cap bcast).
    pub used_persistent_markov: bool,
}

/// Device-level 3-layer DSpark MTP drafter execution coordinator.
pub struct DsparkDrafter {
    pub(super) model_cfg: ModelConfig,
    pub(super) engine_cfg: EngineConfig,
    pub(super) confgate: ConfGateConfig,
    pub(super) weights: Arc<ModelWeights>,
    pub(super) arena: ScratchArena,
    pub(super) exl3: Arc<dyn Exl3Kernels>,
    pub(super) attn: Arc<dyn AttentionKernels>,
    pub(super) comm: Arc<dyn CommBackend>,
    pub(super) markov_step0_event: CudaEvent,
    pub(super) head_ready_event: CudaEvent,
    pub(super) mhc_fork_event: CudaEvent,
    pub(super) mhc_join_event: CudaEvent,
    /// When `true` (live GPU bridge), `run_draft_step` executes overlapped step-0 Markov GEMV
    /// inside the graph and defers sequential steps `1..n_spec` to `LiveGpuBridge::finish_draft_proposals`.
    pub(super) defer_sequential_markov: bool,
}

impl DsparkDrafter {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        model_cfg: ModelConfig,
        engine_cfg: EngineConfig,
        confgate: ConfGateConfig,
        weights: Arc<ModelWeights>,
        arena: ScratchArena,
        exl3: Arc<dyn Exl3Kernels>,
        attn: Arc<dyn AttentionKernels>,
        comm: Arc<dyn CommBackend>,
        graph_runner: &CudaGraphRunner,
    ) -> Result<Self> {
        confgate.validate()?;
        let markov_step0_event = graph_runner.ops().create_event()?;
        let head_ready_event = graph_runner.ops().create_event()?;
        let mhc_fork_event = graph_runner.ops().create_event()?;
        let mhc_join_event = graph_runner.ops().create_event()?;
        Ok(Self {
            model_cfg,
            engine_cfg,
            confgate,
            weights,
            arena,
            exl3,
            attn,
            comm,
            markov_step0_event,
            head_ready_event,
            mhc_fork_event,
            mhc_join_event,
            defer_sequential_markov: false,
        })
    }

    pub fn with_defer_sequential_markov(mut self, defer: bool) -> Self {
        self.defer_sequential_markov = defer;
        self
    }

    pub fn mask_token_id(&self) -> u32 {
        self.weights
            .drafter
            .as_ref()
            .map(|d| d.mask_token_id)
            .unwrap_or(0)
    }

    pub fn confgate(&self) -> &ConfGateConfig {
        &self.confgate
    }

    pub fn num_spec_tokens(&self) -> usize {
        self.confgate.num_spec_tokens
    }

    /// Execute the `[anchor, mask x (k-1)]` 3-layer MTP forward + side-stream Markov step 0
    /// + sequential 256-rank Markov head + rank-0 confgate cap all-gather inside CUDA Graph.
    pub fn run_draft_step(
        &self,
        graph_runner: &mut CudaGraphRunner,
        num_reqs: usize,
        allow_cuda_graph: bool,
    ) -> Result<DraftStepReport> {
        let n_spec = self.confgate.num_spec_tokens;
        self.run_draft_step_configured(
            graph_runner,
            num_reqs,
            num_reqs * n_spec,
            n_spec,
            false,
            false,
            self.arena.dims.draft_max_rows.max(24),
            allow_cuda_graph,
        )
    }

    /// Extended drafter step supporting `EdgeAgent` ragged per-request draft widths (`sum_r k_r`)
    /// and single-launch persistent GPU Markov walk (`CommBackend::markov_walk_greedy` when
    /// `all_greedy && comm.supports_markov_walk_greedy()`).
    #[allow(clippy::too_many_arguments)]
    pub fn run_draft_step_configured(
        &self,
        graph_runner: &mut CudaGraphRunner,
        num_reqs: usize,
        total_draft_rows: usize,
        max_n_spec: usize,
        is_ragged: bool,
        all_greedy: bool,
        max_total_verify_rows: usize,
        allow_cuda_graph: bool,
    ) -> Result<DraftStepReport> {
        let Some(ref drafter) = self.weights.drafter else {
            return Err(EngineError::Config {
                field: "weights.drafter".to_owned(),
                reason: "DSpark drafter weights not loaded".to_owned(),
            });
        };
        if self.model_cfg.dspark_n_routed_experts == 0 {
            return Err(EngineError::MissingField {
                field: "dspark_n_routed_experts".to_owned(),
            });
        }
        if self.model_cfg.dspark_num_experts_per_tok == 0 {
            return Err(EngineError::MissingField {
                field: "dspark_num_experts_per_tok".to_owned(),
            });
        }
        let n_spec = self.confgate.num_spec_tokens;
        let step_max_spec = max_n_spec.min(n_spec).max(1);
        let query_rows = total_draft_rows.max(1);
        let effective_rows = if allow_cuda_graph {
            graph_runner.select_bucket(query_rows).unwrap_or(query_rows)
        } else {
            query_rows
        };
        if effective_rows > self.arena.dims.draft_max_rows || effective_rows > self.arena.dims.max_rows {
            return Err(EngineError::Capacity(format!(
                "draft step rows ({effective_rows}) exceeds ScratchArena draft_max_rows ({})",
                self.arena.dims.draft_max_rows
            )));
        }

        let ops = Arc::clone(graph_runner.ops());
        let ctx = DraftStepCtx::new(
            self,
            ops.as_ref(),
            drafter,
            num_reqs,
            step_max_spec,
            is_ragged,
            all_greedy,
            max_total_verify_rows,
        )?;
        let graph_kind = if ctx.use_persistent_markov || is_ragged || step_max_spec != n_spec {
            GraphKind::DraftStepRagged {
                num_reqs,
                max_n_spec: step_max_spec,
                is_ragged,
                inline_markov: ctx.use_persistent_markov,
            }
        } else if num_reqs <= 1 {
            GraphKind::DraftStep
        } else {
            GraphKind::DraftStepShape { num_reqs }
        };

        let execution_mode = graph_runner.run_step(
            graph_kind,
            query_rows,
            allow_cuda_graph,
            |rows, main_stream| {
                let draft_meta = StepAttnMetadata {
                    num_tokens: rows,
                    num_reqs: num_reqs.max(1),
                    is_causal: false,
                    cu_seqlens_q: ctx.arena.inputs.cu_seqlens_q,
                    seq_lens: ctx.arena.inputs.seq_lens,
                    block_tables: ctx.arena.inputs.block_tables,
                    slot_mapping: ctx.arena.inputs.slot_mapping,
                    candidate_blocks: DevicePtr::NULL,
                };
                ctx.attn.build_batched_swa_metadata(main_stream, &draft_meta)?;

                let mut mhc = MhcPingPong::from_arena(ctx.arena);
                let mut pending_side_mhc = false;
                for (idx, d_layer) in drafter.layers.iter().enumerate() {
                    if idx == 0 {
                        pending_side_mhc = ctx.run_entry_mhc(main_stream, d_layer, &mhc, rows)?;
                    }
                    ctx.run_layer_attention(main_stream, d_layer, &draft_meta, rows)?;
                    ctx.run_attn_to_ffn_mhc(
                        main_stream,
                        d_layer,
                        &mut mhc,
                        &mut pending_side_mhc,
                        rows,
                    )?;
                    ctx.run_layer_moe(main_stream, d_layer, rows)?;
                    ctx.run_ffn_exit_mhc(
                        main_stream,
                        drafter.layers.get(idx + 1),
                        &mut mhc,
                        rows,
                    )?;
                }
                ctx.run_head_and_markov(main_stream, rows)
            },
        )?;

        Ok(DraftStepReport {
            execution_mode,
            num_reqs,
            num_spec_tokens: step_max_spec,
            markov_step0_overlapped: !ctx.use_persistent_markov,
            cap_broadcasted: ctx.cap_broadcasted,
            used_persistent_markov: ctx.use_persistent_markov,
        })
    }
}
