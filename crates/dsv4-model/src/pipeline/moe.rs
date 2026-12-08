// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Routed MoE and shared-expert FFN stages for `ForwardStepCtx`.

use super::helpers::{env_flag, run_mhc_mixes_stage, run_shared_expert_ffn, MhcPingPong};
use super::profiler::{PrefillPhase, StepProfiler};
use super::step::ForwardStepCtx;
use crate::weights::BackboneLayerWeights;
use dsv4_core::{DevicePtr, Result};
use dsv4_cuda::CudaStream;
use std::sync::OnceLock;

impl<'a> ForwardStepCtx<'a> {
    fn resolve_v4_union_mode(&self, lid: usize, rows: usize) -> (bool, i32) {
        static V4_UA2: OnceLock<bool> = OnceLock::new();
        let v4_ua2 = *V4_UA2.get_or_init(|| env_flag("DSV4_UNION_TOP5", true));
        let use_union_top5 = (self.engine_cfg.lossy.union_top5 || v4_ua2)
            && self.step.is_verify
            && rows <= 8
            && self.model_cfg.num_experts_per_tok == 6;
        if !use_union_top5 {
            return (false, 0);
        }
        static V4_UNION_CFG: OnceLock<(i32, usize, i32, Option<bool>)> = OnceLock::new();
        let &(base_mode, top4_start, top4_mode, renorm_override) = V4_UNION_CFG.get_or_init(|| {
            let base_mode = std::env::var("DSV4_UNION_MODE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1);
            let top4_start = std::env::var("DSV4_UNION_TOP4_START_LAYER")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(43);
            let top4_mode = std::env::var("DSV4_UNION_TOP4_MODE")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4);
            let renorm_override = std::env::var("DSV4_UA_RENORM").ok().map(|v| v == "1");
            (base_mode, top4_start, top4_mode, renorm_override)
        });
        let mode = if lid >= top4_start { top4_mode } else { base_mode };
        let use_renorm = renorm_override.unwrap_or(mode >= 3);
        let packed = if mode > 0 {
            if use_renorm { mode | 8 } else { mode }
        } else {
            0
        };
        (true, packed)
    }

    fn launch_layer_router(
        &self,
        stream: CudaStream,
        layer: &BackboneLayerWeights,
        rows: usize,
        router_topk: usize,
    ) -> Result<()> {
        if !layer.tid2eid_i32.is_null() {
            self.exl3.router_hash_gather(
                stream,
                self.arena.backbone.layer_input,
                layer.router_w_bf16,
                self.arena.inputs.input_ids,
                layer.tid2eid_i32,
                rows,
                self.mhc.hidden,
                self.model_cfg.vocab_size,
                self.model_cfg.n_routed_experts,
                router_topk,
                self.model_cfg.routed_scaling_factor,
                self.arena.moe.router_ids,
                self.arena.moe.router_weights,
            )
        } else {
            self.exl3.router_topk(
                stream,
                self.arena.backbone.layer_input,
                layer.router_w_bf16,
                layer.router_bias_f32,
                layer.router_bias_vl_f32,
                self.arena.inputs.input_ids,
                self.arena.moe.router_ids,
                self.arena.moe.router_weights,
                rows,
                self.model_cfg.n_routed_experts,
                self.mhc.hidden,
                router_topk,
                self.model_cfg.routed_scaling_factor,
            )
        }
    }

    fn launch_deferred_ffn_mhc_stage2(
        &self,
        side_stream: CudaStream,
        layer: &BackboneLayerWeights,
        mhc: &MhcPingPong,
        rows: usize,
    ) -> Result<()> {
        run_mhc_mixes_stage(
            self.exl3,
            side_stream,
            2,
            mhc.res_cur,
            layer.ffn_mhc,
            mhc.pre_cur,
            mhc.post_cur,
            mhc.comb_cur,
            rows,
            self.mhc,
        )?;
        self.ops.record_event(self.cosched_join_event, side_stream)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_moe_overlapped(
        &self,
        main_stream: CudaStream,
        layer: &BackboneLayerWeights,
        mhc: &MhcPingPong,
        rows: usize,
        router_topk: usize,
        inter_local: usize,
        v4_union_mode: i32,
        defer_v4_ffn_post_res: bool,
    ) -> Result<bool> {
        let side_stream = self.ops.side_stream();
        static HOIST_ROT: OnceLock<bool> = OnceLock::new();
        let hoist_rot = *HOIST_ROT.get_or_init(|| env_flag("DSV4_HOIST_ROT", true)) && rows <= 8;

        self.ops
            .record_event(self.cosched_fork_event, main_stream)?;
        self.ops
            .stream_wait_event(side_stream, self.cosched_fork_event)?;
        self.launch_layer_router(side_stream, layer, rows, router_topk)?;
        if hoist_rot {
            self.exl3.moe_prep_and_grouped_pipe_v4_staged(
                side_stream,
                self.arena.backbone.layer_input,
                self.arena.moe.router_ids,
                self.arena.moe.router_weights,
                self.arena.inputs.padding_mask,
                &layer.moe_bank,
                self.arena.backbone.sublayer_out,
                DevicePtr::NULL,
                rows,
                router_topk,
                self.model_cfg.swiglu_limit,
                self.wide_down,
                v4_union_mode,
                1,
                layer.moe_codebook,
            )?;
        }
        self.ops
            .record_event(self.cosched_join_event, side_stream)?;

        let se = layer.shared_experts.as_ref().expect("checked is_some");
        run_shared_expert_ffn(
            self.exl3,
            main_stream,
            self.arena,
            se,
            rows,
            inter_local,
            self.model_cfg.swiglu_limit,
            None,
        )?;
        self.ops
            .stream_wait_event(main_stream, self.cosched_join_event)?;

        let mut pending_side_ffn_mhc = false;
        if defer_v4_ffn_post_res {
            self.launch_deferred_ffn_mhc_stage2(side_stream, layer, mhc, rows)?;
            pending_side_ffn_mhc = true;
        }
        self.exl3.moe_prep_and_grouped_pipe_v4_staged(
            main_stream,
            self.arena.backbone.layer_input,
            self.arena.moe.router_ids,
            self.arena.moe.router_weights,
            self.arena.inputs.padding_mask,
            &layer.moe_bank,
            self.arena.backbone.sublayer_out,
            self.arena.moe.shared_gate_up_bf16,
            rows,
            router_topk,
            self.model_cfg.swiglu_limit,
            self.wide_down,
            v4_union_mode,
            if hoist_rot { 2 } else { 0 },
            layer.moe_codebook,
        )?;
        Ok(pending_side_ffn_mhc)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_layer_moe_sequential(
        &self,
        main_stream: CudaStream,
        layer: &BackboneLayerWeights,
        mhc: &MhcPingPong,
        rows: usize,
        router_topk: usize,
        inter_local: usize,
        v4_union_mode: i32,
        defer_v4_ffn_post_res: bool,
    ) -> Result<bool> {
        let side_stream = self.ops.side_stream();
        let mut pending_side_ffn_mhc = false;
        if defer_v4_ffn_post_res {
            self.ops
                .record_event(self.cosched_fork_event, main_stream)?;
            self.ops
                .stream_wait_event(side_stream, self.cosched_fork_event)?;
            self.launch_deferred_ffn_mhc_stage2(side_stream, layer, mhc, rows)?;
            pending_side_ffn_mhc = true;
        }
        self.launch_layer_router(main_stream, layer, rows, router_topk)?;
        self.exl3.moe_prep_and_grouped_pipe_v4(
            main_stream,
            self.arena.backbone.layer_input,
            self.arena.moe.router_ids,
            self.arena.moe.router_weights,
            self.arena.inputs.padding_mask,
            &layer.moe_bank,
            self.arena.backbone.sublayer_out,
            DevicePtr::NULL,
            rows,
            router_topk,
            self.model_cfg.swiglu_limit,
            self.wide_down,
            v4_union_mode,
            layer.moe_codebook,
        )?;
        if let Some(ref se) = layer.shared_experts {
            run_shared_expert_ffn(
                self.exl3,
                main_stream,
                self.arena,
                se,
                rows,
                inter_local,
                self.model_cfg.swiglu_limit,
                Some(rows * self.mhc.hidden),
            )?;
        }
        Ok(pending_side_ffn_mhc)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_layer_moe(
        &self,
        main_stream: CudaStream,
        layer: &BackboneLayerWeights,
        mhc: &MhcPingPong,
        rows: usize,
        defer_v4_ffn_post_res: bool,
        applied_union_top5: &mut bool,
        prof: &mut StepProfiler<'_>,
    ) -> Result<bool> {
        let router_topk = self.model_cfg.num_experts_per_tok;
        let (use_union, v4_union_mode) = self.resolve_v4_union_mode(layer.layer_id, rows);
        if use_union {
            *applied_union_top5 = true;
        }
        let overlap_v4_ffn =
            self.use_cosched && rows <= 8 && layer.shared_experts.is_some() && self.overlap_ffn;
        let inter_local = self.model_cfg.moe_intermediate_size.div_ceil(self.tp_size);
        let pending_side_ffn_mhc = if overlap_v4_ffn {
            self.run_layer_moe_overlapped(
                main_stream,
                layer,
                mhc,
                rows,
                router_topk,
                inter_local,
                v4_union_mode,
                defer_v4_ffn_post_res,
            )?
        } else {
            self.run_layer_moe_sequential(
                main_stream,
                layer,
                mhc,
                rows,
                router_topk,
                inter_local,
                v4_union_mode,
                defer_v4_ffn_post_res,
            )?
        };
        prof.mark(PrefillPhase::Moe, main_stream)?;
        Ok(pending_side_ffn_mhc)
    }
}
