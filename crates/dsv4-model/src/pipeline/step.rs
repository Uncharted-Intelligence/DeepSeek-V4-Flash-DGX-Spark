// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Per-step execution context for the DeepSeek V4 Flash target forward pass.

use super::helpers::{env_flag, launch_mhc_mixes_step, MhcParams};
use super::profiler::{PrefillPhase, StepProfiler};
use super::{ForwardStepInput, LmHeadMode};
use crate::arena::{ScratchArena, NUM_AUX_TAPS};
use crate::cuda_graph::CudaGraphOps;
use crate::weights::ModelWeights;
use dsv4_attn::{AttentionKernels, StepAttnMetadata};
use dsv4_comm::CommBackend;
use dsv4_core::{EngineConfig, ModelConfig, Result, SWA_PAGE_TOKENS};
use dsv4_cuda::{CudaEvent, CudaStream};
use dsv4_exl3::Exl3Kernels;

pub(super) struct ForwardStepCtx<'a> {
    pub(super) model_cfg: &'a ModelConfig,
    pub(super) engine_cfg: &'a EngineConfig,
    pub(super) weights: &'a ModelWeights,
    pub(super) arena: &'a ScratchArena,
    pub(super) exl3: &'a dyn Exl3Kernels,
    pub(super) attn: &'a dyn AttentionKernels,
    pub(super) comm: &'a dyn CommBackend,
    pub(super) ops: &'a dyn CudaGraphOps,
    pub(super) cosched_fork_event: CudaEvent,
    pub(super) cosched_join_event: CudaEvent,
    pub(super) use_cosched: bool,
    pub(super) aux_taps: [usize; NUM_AUX_TAPS],
    pub(super) mhc: MhcParams,
    pub(super) tp_size: usize,
    pub(super) tp_rank: usize,
    pub(super) local_heads: usize,
    pub(super) local_o_groups: usize,
    pub(super) heads_per_group: usize,
    pub(super) local_vocab: usize,
    pub(super) vocab_offset: usize,
    pub(super) max_step_seq_len: usize,
    pub(super) seq_bucket: usize,
    pub(super) will_use_graph: bool,
    pub(super) step: &'a ForwardStepInput,
    pub(super) lm_head_mode: LmHeadMode,
    pub(super) draft_slices: Vec<(usize, usize, usize)>,
    pub(super) draft_packed_rows: usize,
    pub(super) c128_bt_stride: usize,
    pub(super) overlap_comp: bool,
    pub(super) overlap_comp_ag: bool,
    pub(super) side_comp_ag: bool,
    pub(super) split_mhc: bool,
    pub(super) wide_down: bool,
    pub(super) overlap_ffn: bool,
    pub(super) eos_token_id: Option<usize>,
}

impl<'a> ForwardStepCtx<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        model_cfg: &'a ModelConfig,
        engine_cfg: &'a EngineConfig,
        weights: &'a ModelWeights,
        arena: &'a ScratchArena,
        exl3: &'a dyn Exl3Kernels,
        attn: &'a dyn AttentionKernels,
        comm: &'a dyn CommBackend,
        ops: &'a dyn CudaGraphOps,
        cosched_fork_event: CudaEvent,
        cosched_join_event: CudaEvent,
        coschedule_side_stream: bool,
        aux_taps: [usize; NUM_AUX_TAPS],
        step: &'a ForwardStepInput,
        lm_head_mode: LmHeadMode,
        prefill_seq_ranges: &[(usize, usize)],
        will_use_graph: bool,
        eos_token_id: Option<usize>,
    ) -> Result<Self> {
        let tp_size = comm.tp_size();
        let tp_rank = comm.tp_rank();
        let local_heads = model_cfg.local_attention_heads(tp_size)?;
        let local_o_groups = model_cfg.local_o_groups(tp_size)?;
        let heads_per_group = model_cfg.num_attention_heads / model_cfg.o_groups;
        let local_vocab = model_cfg.vocab_size.div_ceil(tp_size);
        let vocab_offset = tp_rank * local_vocab;
        let max_step_seq_len = step
            .positions
            .iter()
            .copied()
            .max()
            .map(|p| p.max(0) as usize + 1)
            .unwrap_or(1);
        let seq_bucket = quantize_indexer_seq_bucket(
            max_step_seq_len,
            model_cfg.index_topk,
            engine_cfg.max_model_len,
        );
        let use_cosched = coschedule_side_stream && will_use_graph;
        let (draft_slices, draft_packed_rows) = if !will_use_graph
            && !step.is_verify
            && prefill_seq_ranges.len() > 1
            && step.overlap_drafter_context
            && weights.drafter.is_some()
        {
            Self::compute_draft_slices(
                prefill_seq_ranges,
                model_cfg.sliding_window.max(1),
                arena.dims.aux_max_rows,
            )
        } else {
            (Vec::new(), 0)
        };
        let overlap_comp = env_flag("DSV4_OVERLAP_COMP", true);
        let overlap_comp_ag = overlap_comp && env_flag("DSV4_OVERLAP_COMP_AG", false);
        let side_comp_ag =
            overlap_comp && !overlap_comp_ag && env_flag("DSV4_SIDE_COMP_AG", false);

        Ok(Self {
            model_cfg,
            engine_cfg,
            weights,
            arena,
            exl3,
            attn,
            comm,
            ops,
            cosched_fork_event,
            cosched_join_event,
            use_cosched,
            aux_taps,
            mhc: MhcParams::from_config(model_cfg),
            tp_size,
            tp_rank,
            local_heads,
            local_o_groups,
            heads_per_group,
            local_vocab,
            vocab_offset,
            max_step_seq_len,
            seq_bucket,
            will_use_graph,
            step,
            lm_head_mode,
            draft_slices,
            draft_packed_rows,
            c128_bt_stride: (engine_cfg.max_model_len.div_ceil(SWA_PAGE_TOKENS) / 2).max(1),
            overlap_comp,
            overlap_comp_ag,
            side_comp_ag,
            split_mhc: env_flag("DSV4_SPLIT_MHC", false),
            wide_down: engine_cfg.lossy.wide_down_tile || env_flag("DSV4_WIDE_DOWN", false),
            overlap_ffn: env_flag("DSV4_OVERLAP_FFN", true),
            eos_token_id,
        })
    }

    fn compute_draft_slices(
        prefill_seq_ranges: &[(usize, usize)],
        swa_win: usize,
        aux_max_rows: usize,
    ) -> (Vec<(usize, usize, usize)>, usize) {
        let mut slices = Vec::new();
        let mut packed_rows = 0usize;
        for &(seq_start, seq_len) in prefill_seq_ranges {
            let take = seq_len.min(swa_win);
            let avail = aux_max_rows.saturating_sub(packed_rows);
            let len = take.min(avail);
            if len > 0 {
                slices.push((seq_start + seq_len - len, packed_rows, len));
                packed_rows += len;
            }
        }
        (slices, packed_rows)
    }

    pub(super) fn build_step_meta(&self, rows: usize) -> StepAttnMetadata {
        StepAttnMetadata {
            num_tokens: rows,
            // Inside captured CUDA graphs, `cu_seqlens_q` is padded to `arena.dims.max_reqs + 1`
            // so one captured graph per row bucket serves any `1..=max_reqs` batch cleanly.
            num_reqs: if self.will_use_graph {
                self.arena.dims.max_reqs.max(1)
            } else {
                self.step.num_reqs.max(1)
            },
            is_causal: self.step.is_causal,
            cu_seqlens_q: self.arena.inputs.cu_seqlens_q,
            seq_lens: self.arena.inputs.seq_lens,
            block_tables: self.arena.inputs.block_tables,
            slot_mapping: self.arena.inputs.slot_mapping,
            candidate_blocks: self.arena.inputs.candidate_blocks,
        }
    }

    pub(super) fn run_entry_embed_mhc(
        &self,
        main_stream: CudaStream,
        rows: usize,
        prof: &mut StepProfiler<'_>,
    ) -> Result<bool> {
        let l0 = &self.weights.layers[0];
        self.exl3.embed_lookup_i64(
            main_stream,
            self.arena.inputs.input_ids,
            self.weights.embed_tokens,
            self.arena.backbone.embed_out,
            rows,
            self.model_cfg.vocab_size,
            self.mhc.hidden,
        )?;
        self.exl3.mhc_broadcast_input(
            main_stream,
            self.arena.backbone.embed_out,
            self.arena.backbone.residual_hc_a,
            rows,
            self.mhc.hc_mult,
            self.mhc.hidden,
        )?;
        self.exl3.rms_norm(
            main_stream,
            self.arena.backbone.embed_out,
            l0.attn_mhc.norm_w,
            self.arena.backbone.layer_input,
            rows,
            self.mhc.hidden,
            self.mhc.eps,
        )?;
        let (_pb0, side0) = launch_mhc_mixes_step(
            self.ops,
            self.exl3,
            self.comm,
            main_stream,
            self.ops.side_stream(),
            self.cosched_fork_event,
            self.cosched_join_event,
            self.use_cosched,
            false,
            self.arena.backbone.residual_hc_a,
            l0.attn_mhc,
            self.arena.backbone.mhc_part,
            self.arena.backbone.mhc_pre,
            self.arena.backbone.mhc_post,
            self.arena.backbone.mhc_comb,
            rows,
            self.mhc.hidden,
            self.mhc.hc_mult,
            self.mhc.eps,
            self.mhc.hc_eps,
            self.mhc.hc_post_alpha,
            self.mhc.sinkhorn_iters,
        )?;
        prof.mark(PrefillPhase::EmbedMhc, main_stream)?;
        Ok(side0)
    }
}

fn quantize_indexer_seq_bucket(
    max_step_seq_len: usize,
    index_topk: usize,
    max_model_len: usize,
) -> usize {
    if max_step_seq_len <= index_topk {
        return index_topk;
    }
    let mut b = (index_topk * 2).max(1024);
    while b < max_step_seq_len && b < max_model_len {
        b = b.saturating_mul(2);
    }
    b.min(max_model_len)
}
