// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Per-step execution context for the 3-layer DSpark MTP drafter.

use super::confgate::ConfGateMode;
use super::DsparkDrafter;
use crate::arena::{ScratchArena, MARKOV_RANK};
use crate::cuda_graph::CudaGraphOps;
use crate::pipeline::{
    env_flag, launch_mhc_mixes_step, run_all_reduce_mhc_post_update, run_dense_linear,
    run_grouped_wq_a_wkv_and_norms, run_mhc_head_collapse_and_norm, run_shared_expert_ffn,
    run_wo_a_batched, MhcParams, MhcPingPong,
};
use crate::weights::{DrafterLayerWeights, DrafterWeights};
use dsv4_attn::{AttentionKernels, StepAttnMetadata};
use dsv4_comm::{CommBackend, MarkovWalkArgs};
use dsv4_core::{DType, DevicePtr, ModelConfig, Result};
use dsv4_cuda::{CudaEvent, CudaStream};
use dsv4_exl3::Exl3Kernels;
use std::sync::OnceLock;

pub(super) struct DraftStepCtx<'a> {
    model_cfg: &'a ModelConfig,
    pub(super) arena: &'a ScratchArena,
    exl3: &'a dyn Exl3Kernels,
    pub(super) attn: &'a dyn AttentionKernels,
    comm: &'a dyn CommBackend,
    ops: &'a dyn CudaGraphOps,
    drafter: &'a DrafterWeights,
    embed_tokens: DevicePtr,
    mhc: MhcParams,
    tp_size: usize,
    local_heads: usize,
    local_o_groups: usize,
    heads_per_group: usize,
    local_vocab: usize,
    vocab_offset: usize,
    inter_local: usize,
    wide_down_tile: bool,
    markov_step0_event: CudaEvent,
    head_ready_event: CudaEvent,
    mhc_fork_event: CudaEvent,
    mhc_join_event: CudaEvent,
    defer_sequential_markov: bool,
    pub(super) cap_broadcasted: bool,
    pub(super) use_persistent_markov: bool,
    num_reqs: usize,
    step_max_spec: usize,
    is_ragged: bool,
    max_total_verify_rows: usize,
}

impl<'a> DraftStepCtx<'a> {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        runner: &'a DsparkDrafter,
        ops: &'a dyn CudaGraphOps,
        drafter: &'a DrafterWeights,
        num_reqs: usize,
        step_max_spec: usize,
        is_ragged: bool,
        all_greedy: bool,
        max_total_verify_rows: usize,
    ) -> Result<Self> {
        let tp_size = runner.comm.tp_size();
        let tp_rank = runner.comm.tp_rank();
        let local_heads = runner.model_cfg.local_attention_heads(tp_size)?;
        let local_o_groups = runner.model_cfg.local_o_groups(tp_size)?;
        let heads_per_group = runner.model_cfg.num_attention_heads / runner.model_cfg.o_groups;
        let local_vocab = runner.model_cfg.vocab_size.div_ceil(tp_size);
        let use_persistent_markov = all_greedy
            && runner.comm.supports_markov_walk_greedy()
            && !drafter.markov_embed_bf16.is_null()
            && !drafter.markov_head_fp8.is_null()
            && !drafter.markov_head_scales.is_null()
            && num_reqs > 0;
        Ok(Self {
            model_cfg: &runner.model_cfg,
            arena: &runner.arena,
            exl3: runner.exl3.as_ref(),
            attn: runner.attn.as_ref(),
            comm: runner.comm.as_ref(),
            ops,
            drafter,
            embed_tokens: runner.weights.embed_tokens,
            mhc: MhcParams::from_config(&runner.model_cfg),
            tp_size,
            local_heads,
            local_o_groups,
            heads_per_group,
            local_vocab,
            vocab_offset: tp_rank * local_vocab,
            inter_local: runner.model_cfg.moe_intermediate_size.div_ceil(tp_size),
            wide_down_tile: runner.engine_cfg.lossy.wide_down_tile,
            markov_step0_event: runner.markov_step0_event,
            head_ready_event: runner.head_ready_event,
            mhc_fork_event: runner.mhc_fork_event,
            mhc_join_event: runner.mhc_join_event,
            defer_sequential_markov: runner.defer_sequential_markov,
            cap_broadcasted: tp_size > 1 && runner.confgate.mode == ConfGateMode::On,
            use_persistent_markov,
            num_reqs,
            step_max_spec,
            is_ragged,
            max_total_verify_rows,
        })
    }

    pub(super) fn run_entry_mhc(
        &self,
        main_stream: CudaStream,
        d_layer: &DrafterLayerWeights,
        mhc: &MhcPingPong,
        rows: usize,
    ) -> Result<bool> {
        self.exl3.embed_lookup_i64(
            main_stream,
            self.arena.inputs.input_ids,
            self.embed_tokens,
            self.arena.backbone.embed_out,
            rows,
            self.model_cfg.vocab_size,
            self.mhc.hidden,
        )?;
        self.exl3.mhc_broadcast_input(
            main_stream,
            self.arena.backbone.embed_out,
            mhc.res_cur,
            rows,
            self.mhc.hc_mult,
            self.mhc.hidden,
        )?;
        self.exl3.rms_norm(
            main_stream,
            self.arena.backbone.embed_out,
            d_layer.attn_mhc.norm_w,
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
            self.mhc_fork_event,
            self.mhc_join_event,
            true,
            false,
            mhc.res_cur,
            d_layer.attn_mhc,
            self.arena.backbone.mhc_part,
            mhc.pre_cur,
            mhc.post_cur,
            mhc.comb_cur,
            rows,
            self.mhc.hidden,
            self.mhc.hc_mult,
            self.mhc.eps,
            self.mhc.hc_eps,
            self.mhc.hc_post_alpha,
            self.mhc.sinkhorn_iters,
        )?;
        Ok(side0)
    }

    pub(super) fn run_layer_attention(
        &self,
        main_stream: CudaStream,
        d_layer: &DrafterLayerWeights,
        draft_meta: &StepAttnMetadata,
        rows: usize,
    ) -> Result<()> {
        run_grouped_wq_a_wkv_and_norms(
            self.exl3,
            main_stream,
            self.arena.backbone.layer_input,
            &d_layer.wq_a,
            &d_layer.wkv,
            d_layer.wq_a_wkv.as_ref(),
            d_layer.q_norm_w,
            d_layer.kv_norm_w,
            self.arena,
            rows,
            self.model_cfg.q_lora_rank,
            self.model_cfg.head_dim,
            self.mhc.eps,
            DevicePtr::NULL,
            0,
        )?;
        run_dense_linear(
            self.exl3,
            main_stream,
            self.arena.attn.qr_normed,
            &d_layer.wq_b,
            self.arena.attn.q,
            rows,
        )?;
        self.attn.rope_and_quant_swa_kv_with_q_norm(
            main_stream,
            self.arena.attn.q,
            self.arena.attn.kv_normed,
            self.arena.inputs.positions,
            d_layer.swa_kv_cache,
            draft_meta,
            0,
            true,
            self.mhc.eps,
        )?;
        self.attn.sparse_mla_decode_with_inv_rope(
            main_stream,
            self.arena.attn.q,
            d_layer.swa_kv_cache,
            DevicePtr::NULL,
            DevicePtr::NULL,
            d_layer.attn_sink,
            self.arena.attn.o,
            self.arena.attn.o_rot,
            self.arena.inputs.positions,
            draft_meta,
            self.local_heads,
            self.local_o_groups,
            self.heads_per_group,
            0,
            false,
        )?;
        run_wo_a_batched(
            self.exl3,
            main_stream,
            d_layer.wo_a_wfmt_batched,
            d_layer.wo_a_fp8_batched,
            self.arena.attn.o_rot,
            self.arena.attn.wo_a_out,
            rows,
            || format!("drafter.layer.{}.wo_a", d_layer.layer_id),
            "missing batched wo_a weight for V4 Flash drafter",
        )?;
        run_dense_linear(
            self.exl3,
            main_stream,
            self.arena.attn.wo_a_out,
            &d_layer.wo_b,
            self.arena.backbone.sublayer_out,
            rows,
        )
    }

    pub(super) fn run_attn_to_ffn_mhc(
        &self,
        main_stream: CudaStream,
        d_layer: &DrafterLayerWeights,
        mhc: &mut MhcPingPong,
        pending_side_mhc: &mut bool,
        rows: usize,
    ) -> Result<()> {
        if *pending_side_mhc {
            self.ops
                .stream_wait_event(main_stream, self.mhc_join_event)?;
            *pending_side_mhc = false;
        }
        run_all_reduce_mhc_post_update(
            self.exl3,
            self.comm,
            main_stream,
            self.arena.backbone.sublayer_out,
            mhc,
            rows,
            self.mhc,
            || Ok(()),
        )?;
        let _ = launch_mhc_mixes_step(
            self.ops,
            self.exl3,
            self.comm,
            main_stream,
            self.ops.side_stream(),
            self.mhc_fork_event,
            self.mhc_join_event,
            false,
            false,
            mhc.res_next,
            d_layer.ffn_mhc,
            self.arena.backbone.mhc_part,
            mhc.pre_next,
            mhc.post_next,
            mhc.comb_next,
            rows,
            self.mhc.hidden,
            self.mhc.hc_mult,
            self.mhc.eps,
            self.mhc.hc_eps,
            self.mhc.hc_post_alpha,
            self.mhc.sinkhorn_iters,
        )?;
        self.exl3.mhc_collapse_norm(
            main_stream,
            mhc.res_next,
            mhc.pre_next,
            d_layer.ffn_mhc.norm_w,
            self.arena.backbone.layer_input,
            rows,
            self.mhc.hidden,
            self.mhc.hc_mult,
            self.mhc.eps,
        )?;
        mhc.swap_all();
        Ok(())
    }

    fn resolve_drafter_union_mode(d_topk: usize, rows: usize) -> i32 {
        if d_topk == 6 && rows <= 8 {
            static DRAFTER_UNION: OnceLock<i32> = OnceLock::new();
            *DRAFTER_UNION.get_or_init(|| {
                let mode = std::env::var("DSV4_DRAFTER_UNION_MODE")
                    .ok()
                    .and_then(|v| v.parse::<i32>().ok())
                    .unwrap_or(1);
                if (3..8).contains(&mode) { mode | 8 } else { mode }
            })
        } else {
            0
        }
    }

    pub(super) fn run_layer_moe(
        &self,
        main_stream: CudaStream,
        d_layer: &DrafterLayerWeights,
        rows: usize,
    ) -> Result<()> {
        let side_stream = self.ops.side_stream();
        let d_topk = self.model_cfg.dspark_num_experts_per_tok;
        let v4_wide_down = self.wide_down_tile || env_flag("DSV4_WIDE_DOWN", false);
        let drafter_union_mode = Self::resolve_drafter_union_mode(d_topk, rows);
        let overlap_v4_ffn = side_stream.as_raw() != 0
            && rows <= 8
            && d_layer.shared_experts.is_some()
            && env_flag("DSV4_OVERLAP_FFN", true);

        if overlap_v4_ffn {
            self.run_layer_moe_overlapped(main_stream, d_layer, rows, v4_wide_down, drafter_union_mode)
        } else {
            self.run_layer_moe_sequential(main_stream, d_layer, rows, v4_wide_down, drafter_union_mode)
        }
    }

    fn run_layer_moe_overlapped(
        &self,
        main_stream: CudaStream,
        d_layer: &DrafterLayerWeights,
        rows: usize,
        v4_wide_down: bool,
        drafter_union_mode: i32,
    ) -> Result<()> {
        let side_stream = self.ops.side_stream();
        let d_experts = self.model_cfg.dspark_n_routed_experts;
        let d_topk = self.model_cfg.dspark_num_experts_per_tok;
        let swiglu_limit = self.model_cfg.swiglu_limit;
        let routed_scale = self.model_cfg.routed_scaling_factor;
        static HOIST_ROT: OnceLock<bool> = OnceLock::new();
        let hoist_rot = *HOIST_ROT.get_or_init(|| env_flag("DSV4_HOIST_ROT", true));

        self.ops.record_event(self.mhc_fork_event, main_stream)?;
        self.ops
            .stream_wait_event(side_stream, self.mhc_fork_event)?;
        self.exl3.router_topk(
            side_stream,
            self.arena.backbone.layer_input,
            d_layer.router_w_bf16,
            d_layer.router_bias_f32,
            d_layer.router_bias_vl_f32,
            self.arena.inputs.input_ids,
            self.arena.moe.router_ids,
            self.arena.moe.router_weights,
            rows,
            d_experts,
            self.mhc.hidden,
            d_topk,
            routed_scale,
        )?;
        if hoist_rot {
            self.exl3.moe_prep_and_grouped_pipe_v4_staged(
                side_stream,
                self.arena.backbone.layer_input,
                self.arena.moe.router_ids,
                self.arena.moe.router_weights,
                self.arena.inputs.padding_mask,
                &d_layer.moe_bank,
                self.arena.backbone.sublayer_out,
                DevicePtr::NULL,
                rows,
                d_topk,
                swiglu_limit,
                v4_wide_down,
                drafter_union_mode,
                1,
                d_layer.moe_codebook,
            )?;
        }
        self.ops.record_event(self.mhc_join_event, side_stream)?;
        let se = d_layer.shared_experts.as_ref().expect("checked is_some");
        run_shared_expert_ffn(
            self.exl3,
            main_stream,
            self.arena,
            se,
            rows,
            self.inter_local,
            swiglu_limit,
            None,
        )?;
        self.ops
            .stream_wait_event(main_stream, self.mhc_join_event)?;
        self.exl3.moe_prep_and_grouped_pipe_v4_staged(
            main_stream,
            self.arena.backbone.layer_input,
            self.arena.moe.router_ids,
            self.arena.moe.router_weights,
            self.arena.inputs.padding_mask,
            &d_layer.moe_bank,
            self.arena.backbone.sublayer_out,
            self.arena.moe.shared_gate_up_bf16,
            rows,
            d_topk,
            swiglu_limit,
            v4_wide_down,
            drafter_union_mode,
            if hoist_rot { 2 } else { 0 },
            d_layer.moe_codebook,
        )
    }

    fn run_layer_moe_sequential(
        &self,
        main_stream: CudaStream,
        d_layer: &DrafterLayerWeights,
        rows: usize,
        v4_wide_down: bool,
        drafter_union_mode: i32,
    ) -> Result<()> {
        let d_experts = self.model_cfg.dspark_n_routed_experts;
        let d_topk = self.model_cfg.dspark_num_experts_per_tok;
        let swiglu_limit = self.model_cfg.swiglu_limit;
        self.exl3.router_topk(
            main_stream,
            self.arena.backbone.layer_input,
            d_layer.router_w_bf16,
            d_layer.router_bias_f32,
            d_layer.router_bias_vl_f32,
            self.arena.inputs.input_ids,
            self.arena.moe.router_ids,
            self.arena.moe.router_weights,
            rows,
            d_experts,
            self.mhc.hidden,
            d_topk,
            self.model_cfg.routed_scaling_factor,
        )?;
        self.exl3.moe_prep_and_grouped_pipe_v4(
            main_stream,
            self.arena.backbone.layer_input,
            self.arena.moe.router_ids,
            self.arena.moe.router_weights,
            self.arena.inputs.padding_mask,
            &d_layer.moe_bank,
            self.arena.backbone.sublayer_out,
            DevicePtr::NULL,
            rows,
            d_topk,
            swiglu_limit,
            v4_wide_down,
            drafter_union_mode,
            d_layer.moe_codebook,
        )?;
        if let Some(ref se) = d_layer.shared_experts {
            run_shared_expert_ffn(
                self.exl3,
                main_stream,
                self.arena,
                se,
                rows,
                self.inter_local,
                swiglu_limit,
                Some(rows * self.mhc.hidden),
            )?;
        }
        Ok(())
    }

    pub(super) fn run_ffn_exit_mhc(
        &self,
        main_stream: CudaStream,
        next_layer: Option<&DrafterLayerWeights>,
        mhc: &mut MhcPingPong,
        rows: usize,
    ) -> Result<()> {
        let next_norm = next_layer
            .map(|l| l.attn_mhc.norm_w)
            .unwrap_or(self.drafter.final_norm_w);
        let next_out = if next_layer.is_some() {
            self.arena.backbone.layer_input
        } else {
            self.arena.draft.head_hidden
        };
        if let Some(nl) = next_layer {
            self.run_ffn_to_next_layer_mhc(main_stream, nl, next_norm, next_out, mhc, rows)
        } else {
            self.run_ffn_final_exit_mhc(main_stream, next_norm, next_out, mhc, rows)
        }
    }

    fn run_ffn_to_next_layer_mhc(
        &self,
        main_stream: CudaStream,
        nl: &DrafterLayerWeights,
        next_norm: DevicePtr,
        next_out: DevicePtr,
        mhc: &mut MhcPingPong,
        rows: usize,
    ) -> Result<()> {
        run_all_reduce_mhc_post_update(
            self.exl3,
            self.comm,
            main_stream,
            self.arena.backbone.sublayer_out,
            mhc,
            rows,
            self.mhc,
            || Ok(()),
        )?;
        let _ = launch_mhc_mixes_step(
            self.ops,
            self.exl3,
            self.comm,
            main_stream,
            self.ops.side_stream(),
            self.mhc_fork_event,
            self.mhc_join_event,
            false,
            false,
            mhc.res_next,
            nl.attn_mhc,
            self.arena.backbone.mhc_part,
            mhc.pre_next,
            mhc.post_next,
            mhc.comb_next,
            rows,
            self.mhc.hidden,
            self.mhc.hc_mult,
            self.mhc.eps,
            self.mhc.hc_eps,
            self.mhc.hc_post_alpha,
            self.mhc.sinkhorn_iters,
        )?;
        self.exl3.mhc_collapse_norm(
            main_stream,
            mhc.res_next,
            mhc.pre_next,
            next_norm,
            next_out,
            rows,
            self.mhc.hidden,
            self.mhc.hc_mult,
            self.mhc.eps,
        )?;
        mhc.swap_all();
        Ok(())
    }

    fn run_ffn_final_exit_mhc(
        &self,
        main_stream: CudaStream,
        next_norm: DevicePtr,
        next_out: DevicePtr,
        mhc: &mut MhcPingPong,
        rows: usize,
    ) -> Result<()> {
        if let Some(hc_head) = self.drafter.hc_head {
            run_all_reduce_mhc_post_update(
                self.exl3,
                self.comm,
                main_stream,
                self.arena.backbone.sublayer_out,
                mhc,
                rows,
                self.mhc,
                || Ok(()),
            )?;
            mhc.swap_res();
            return run_mhc_head_collapse_and_norm(
                self.exl3,
                main_stream,
                mhc.res_cur,
                hc_head,
                self.arena.backbone.sublayer_out,
                self.drafter.final_norm_w,
                next_out,
                rows,
                self.mhc,
            );
        }
        if self.tp_size > 1 {
            self.comm.all_reduce_inplace(
                main_stream,
                self.arena.backbone.sublayer_out,
                rows * self.mhc.hidden,
                DType::Bf16,
            )?;
        }
        self.exl3.mhc_post_collapse_norm(
            main_stream,
            self.arena.backbone.sublayer_out,
            mhc.res_cur,
            mhc.comb_cur,
            mhc.post_cur,
            mhc.pre_cur,
            next_norm,
            mhc.res_next,
            next_out,
            rows,
            self.mhc.hidden,
            self.mhc.eps,
        )?;
        mhc.swap_res();
        Ok(())
    }

    pub(super) fn run_head_and_markov(&self, main_stream: CudaStream, rows: usize) -> Result<()> {
        let side_stream = self.ops.side_stream();
        if !self.use_persistent_markov {
            self.ops.record_event(self.head_ready_event, main_stream)?;
            self.ops
                .stream_wait_event(side_stream, self.head_ready_event)?;
            self.exl3.bf16_row_gemv(
                side_stream,
                self.arena.draft.markov_embed,
                self.drafter.markov_head_bf16,
                self.arena.draft.markov_bias,
                self.num_reqs,
                MARKOV_RANK,
                self.local_vocab,
                false,
            )?;
            self.ops
                .record_event(self.markov_step0_event, side_stream)?;
        }

        run_dense_linear(
            self.exl3,
            main_stream,
            self.arena.draft.head_hidden,
            &self.drafter.head,
            self.arena.draft.base_logits,
            rows,
        )?;

        if self.use_persistent_markov {
            self.comm.markov_walk_greedy(
                main_stream,
                &MarkovWalkArgs {
                    base_logits_bf16: self.arena.draft.base_logits,
                    step0_bias_bf16: DevicePtr::NULL,
                    anchor_tokens_dev: self.arena.draft.anchor_tokens,
                    markov_embed_bf16: self.drafter.markov_embed_bf16,
                    markov_head_weights: self.drafter.markov_head_fp8,
                    markov_head_scales: self.drafter.markov_head_scales,
                    markov_head_int4: self.drafter.markov_head_is_int4,
                    req_n_spec_dev: if self.is_ragged {
                        self.arena.draft.req_n_spec
                    } else {
                        DevicePtr::NULL
                    },
                    req_row_offsets_dev: if self.is_ragged {
                        self.arena.draft.req_row_offsets
                    } else {
                        DevicePtr::NULL
                    },
                    out_tokens_dev: self.arena.draft.out_tokens,
                    out_log_q_max_dev: self.arena.draft.out_log_q_max,
                    num_reqs: self.num_reqs,
                    max_n_spec: self.step_max_spec,
                    markov_rank: MARKOV_RANK,
                    vocab_size: self.model_cfg.vocab_size,
                    vocab_offset: self.vocab_offset,
                    local_vocab: self.local_vocab,
                    max_total_verify_rows: self.max_total_verify_rows as i32,
                },
            )?;
        } else {
            self.ops
                .stream_wait_event(main_stream, self.markov_step0_event)?;
            if !self.defer_sequential_markov {
                for _step_idx in 1..self.step_max_spec {
                    self.exl3.bf16_row_gemv(
                        main_stream,
                        self.arena.draft.markov_embed,
                        self.drafter.markov_head_bf16,
                        self.arena.draft.markov_bias,
                        self.num_reqs,
                        MARKOV_RANK,
                        self.local_vocab,
                        false,
                    )?;
                }
                if self.cap_broadcasted {
                    self.comm.all_gather_bytes(
                        main_stream,
                        self.arena.draft.cap_local,
                        self.arena.draft.cap_gather,
                        self.num_reqs * DType::I32.byte_size(),
                    )?;
                }
            }
        }
        Ok(())
    }
}
