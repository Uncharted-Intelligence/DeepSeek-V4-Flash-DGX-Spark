// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Shifted mHC residual-boundary and DSpark aux-tap stages for `ForwardStepCtx`.

use super::helpers::{
    launch_mhc_mixes_step, run_all_reduce_mhc_post_update, run_mhc_head_collapse_and_norm,
    run_mhc_mixes_stage, MhcPingPong,
};
use super::profiler::{PrefillPhase, StepProfiler};
use super::step::ForwardStepCtx;
use crate::arena::NUM_AUX_TAPS;
use crate::weights::{BackboneLayerWeights, MhcWeights};
use dsv4_core::{DType, DevicePtr, Result};
use dsv4_cuda::CudaStream;

impl<'a> ForwardStepCtx<'a> {
    pub(super) fn run_attn_to_ffn_mhc(
        &self,
        main_stream: CudaStream,
        layer: &BackboneLayerWeights,
        mhc: &mut MhcPingPong,
        rows: usize,
        pending_side_attn_mhc: bool,
        prof: &mut StepProfiler<'_>,
    ) -> Result<bool> {
        let split_v4_mhc = self.use_cosched && rows <= 32 && self.mhc.hc_mult == 4 && self.split_mhc;
        if pending_side_attn_mhc {
            self.ops
                .stream_wait_event(main_stream, self.cosched_join_event)?;
        }
        let defer_v4_ffn_post_res = if self.can_fuse_post_update_and_mixes_fp8(&layer.ffn_mhc, rows)
        {
            self.run_fused_post_update_and_mixes_fp8(main_stream, mhc, layer.ffn_mhc, rows, || {
                prof.mark(PrefillPhase::RoceAttn, main_stream)
            })?;
            false
        } else {
            run_all_reduce_mhc_post_update(
                self.exl3,
                self.comm,
                main_stream,
                self.arena.backbone.sublayer_out,
                mhc,
                rows,
                self.mhc,
                || prof.mark(PrefillPhase::RoceAttn, main_stream),
            )?;

            if split_v4_mhc
                && (layer.ffn_mhc.fn_is_bf16 || !layer.ffn_mhc.fn_scale.is_null())
                && !layer.ffn_mhc.fn_tp_sharded
            {
                run_mhc_mixes_stage(
                    self.exl3,
                    main_stream,
                    1,
                    mhc.res_next,
                    layer.ffn_mhc,
                    mhc.pre_next,
                    mhc.post_next,
                    mhc.comb_next,
                    rows,
                    self.mhc,
                )?;
                true
            } else {
                let _ = launch_mhc_mixes_step(
                    self.ops,
                    self.exl3,
                    self.comm,
                    main_stream,
                    self.ops.side_stream(),
                    self.cosched_fork_event,
                    self.cosched_join_event,
                    false,
                    true,
                    mhc.res_next,
                    layer.ffn_mhc,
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
                false
            }
        };

        self.exl3.mhc_collapse_norm(
            main_stream,
            mhc.res_next,
            mhc.pre_next,
            layer.ffn_mhc.norm_w,
            self.arena.backbone.layer_input,
            rows,
            self.mhc.hidden,
            self.mhc.hc_mult,
            self.mhc.eps,
        )?;
        mhc.swap_all();
        prof.mark(PrefillPhase::Mhc, main_stream)?;
        Ok(defer_v4_ffn_post_res)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_ffn_to_next_layer_mhc(
        &self,
        main_stream: CudaStream,
        nl: &BackboneLayerWeights,
        next_norm_w: DevicePtr,
        out_target: DevicePtr,
        mhc: &mut MhcPingPong,
        rows: usize,
        prof: &mut StepProfiler<'_>,
    ) -> Result<bool> {
        let side_stream = self.ops.side_stream();
        let split_v4_mhc = self.use_cosched && rows <= 32 && self.mhc.hc_mult == 4 && self.split_mhc;
        let mut next_side_attn_mhc = false;
        if self.can_fuse_post_update_and_mixes_fp8(&nl.attn_mhc, rows) {
            self.run_fused_post_update_and_mixes_fp8(main_stream, mhc, nl.attn_mhc, rows, || {
                prof.mark(PrefillPhase::RoceMoe, main_stream)
            })?;
            self.exl3.mhc_collapse_norm(
                main_stream,
                mhc.res_next,
                mhc.pre_next,
                next_norm_w,
                out_target,
                rows,
                self.mhc.hidden,
                self.mhc.hc_mult,
                self.mhc.eps,
            )?;
        } else {
            run_all_reduce_mhc_post_update(
                self.exl3,
                self.comm,
                main_stream,
                self.arena.backbone.sublayer_out,
                mhc,
                rows,
                self.mhc,
                || prof.mark(PrefillPhase::RoceMoe, main_stream),
            )?;

            if split_v4_mhc
                && (nl.attn_mhc.fn_is_bf16 || !nl.attn_mhc.fn_scale.is_null())
                && !nl.attn_mhc.fn_tp_sharded
            {
                run_mhc_mixes_stage(
                    self.exl3,
                    main_stream,
                    1,
                    mhc.res_next,
                    nl.attn_mhc,
                    mhc.pre_next,
                    mhc.post_next,
                    mhc.comb_next,
                    rows,
                    self.mhc,
                )?;
                self.exl3.mhc_collapse_norm(
                    main_stream,
                    mhc.res_next,
                    mhc.pre_next,
                    next_norm_w,
                    out_target,
                    rows,
                    self.mhc.hidden,
                    self.mhc.hc_mult,
                    self.mhc.eps,
                )?;
                self.ops
                    .record_event(self.cosched_fork_event, main_stream)?;
                self.ops
                    .stream_wait_event(side_stream, self.cosched_fork_event)?;
                run_mhc_mixes_stage(
                    self.exl3,
                    side_stream,
                    2,
                    mhc.res_next,
                    nl.attn_mhc,
                    mhc.pre_next,
                    mhc.post_next,
                    mhc.comb_next,
                    rows,
                    self.mhc,
                )?;
                self.ops
                    .record_event(self.cosched_join_event, side_stream)?;
                next_side_attn_mhc = true;
            } else {
                let _ = launch_mhc_mixes_step(
                    self.ops,
                    self.exl3,
                    self.comm,
                    main_stream,
                    side_stream,
                    self.cosched_fork_event,
                    self.cosched_join_event,
                    false,
                    true,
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
                    next_norm_w,
                    out_target,
                    rows,
                    self.mhc.hidden,
                    self.mhc.hc_mult,
                    self.mhc.eps,
                )?;
            }
        }
        mhc.swap_all();
        Ok(next_side_attn_mhc)
    }

    fn can_fuse_post_update_and_mixes_fp8(&self, mhc_w: &MhcWeights, rows: usize) -> bool {
        rows > 32
            && self.mhc.hc_mult == 4
            && !mhc_w.fn_scale.is_null()
            && !mhc_w.fn_tp_sharded
            && (self.comm.tp_size() <= 1
                || !self
                    .comm
                    .supports_fused_all_reduce_mhc(rows, self.mhc.hidden, self.mhc.hc_mult))
    }

    fn run_fused_post_update_and_mixes_fp8(
        &self,
        stream: CudaStream,
        mhc: &MhcPingPong,
        mhc_w: MhcWeights,
        rows: usize,
        mut on_roce: impl FnMut() -> Result<()>,
    ) -> Result<()> {
        if self.comm.tp_size() > 1 {
            self.comm.all_reduce_inplace(
                stream,
                self.arena.backbone.sublayer_out,
                rows * self.mhc.hidden,
                DType::Bf16,
            )?;
            on_roce()?;
        }
        self.exl3.mhc_post_update_and_mixes_fp8(
            stream,
            self.arena.backbone.sublayer_out,
            mhc.res_cur,
            mhc.comb_cur,
            mhc.post_cur,
            mhc.res_next,
            mhc_w.fn_w,
            mhc_w.fn_scale,
            mhc_w.scale,
            mhc_w.base,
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
        )
    }

    fn run_ffn_final_exit_mhc(
        &self,
        main_stream: CudaStream,
        next_norm_w: DevicePtr,
        out_target: DevicePtr,
        mhc: &mut MhcPingPong,
        rows: usize,
        prof: &mut StepProfiler<'_>,
    ) -> Result<()> {
        if self.weights.hc_head.is_some() {
            run_all_reduce_mhc_post_update(
                self.exl3,
                self.comm,
                main_stream,
                self.arena.backbone.sublayer_out,
                mhc,
                rows,
                self.mhc,
                || prof.mark(PrefillPhase::RoceMoe, main_stream),
            )?;
            mhc.swap_res();
            return Ok(());
        }
        if self.tp_size > 1 {
            self.comm.all_reduce_inplace(
                main_stream,
                self.arena.backbone.sublayer_out,
                rows * self.mhc.hidden,
                DType::Bf16,
            )?;
            prof.mark(PrefillPhase::RoceMoe, main_stream)?;
        }
        self.exl3.mhc_post_collapse_norm(
            main_stream,
            self.arena.backbone.sublayer_out,
            mhc.res_cur,
            mhc.comb_cur,
            mhc.post_cur,
            mhc.pre_cur,
            next_norm_w,
            mhc.res_next,
            out_target,
            rows,
            self.mhc.hidden,
            self.mhc.eps,
        )?;
        mhc.swap_res();
        Ok(())
    }

    pub(super) fn run_ffn_exit_mhc_and_taps(
        &self,
        main_stream: CudaStream,
        lid: usize,
        mhc: &mut MhcPingPong,
        rows: usize,
        pending_side_ffn_mhc: bool,
        prof: &mut StepProfiler<'_>,
    ) -> Result<(DevicePtr, bool)> {
        let next_layer = self.weights.layers.get(lid + 1);
        let next_norm_w = next_layer
            .map(|l| l.attn_mhc.norm_w)
            .unwrap_or(self.weights.final_norm_w);
        let out_target = if next_layer.is_some() {
            self.arena.backbone.layer_input
        } else {
            self.arena.head.final_hidden
        };

        if pending_side_ffn_mhc {
            self.ops
                .stream_wait_event(main_stream, self.cosched_join_event)?;
        }
        let next_side_attn_mhc = if let Some(nl) = next_layer {
            self.run_ffn_to_next_layer_mhc(
                main_stream,
                nl,
                next_norm_w,
                out_target,
                mhc,
                rows,
                prof,
            )?
        } else {
            self.run_ffn_final_exit_mhc(main_stream, next_norm_w, out_target, mhc, rows, prof)?;
            false
        };

        if self.step.overlap_drafter_context && self.weights.drafter.is_some() {
            self.pack_aux_hidden_taps(main_stream, lid, mhc.res_cur, rows)?;
        }
        if next_layer.is_none() {
            if let Some(hc_head) = self.weights.hc_head {
                run_mhc_head_collapse_and_norm(
                    self.exl3,
                    main_stream,
                    mhc.res_cur,
                    hc_head,
                    self.arena.backbone.sublayer_out,
                    self.weights.final_norm_w,
                    out_target,
                    rows,
                    self.mhc,
                )?;
            }
        }
        prof.mark(PrefillPhase::Mhc, main_stream)?;
        Ok((out_target, next_side_attn_mhc))
    }

    fn pack_aux_hidden_taps(
        &self,
        main_stream: CudaStream,
        lid: usize,
        res_cur: DevicePtr,
        rows: usize,
    ) -> Result<()> {
        let bf16 = DType::Bf16.byte_size();
        if !self.draft_slices.is_empty() {
            for &(src_off, dst_off, len) in &self.draft_slices {
                let aux_res_src =
                    res_cur.offset_bytes(src_off * self.mhc.hc_mult * self.mhc.hidden * bf16);
                let aux_dst = self
                    .arena
                    .head
                    .aux_hidden_concat
                    .offset_bytes(dst_off * NUM_AUX_TAPS * self.mhc.hidden * bf16);
                self.pack_aux_tap_slots(main_stream, lid, aux_res_src, aux_dst, len)?;
            }
        } else {
            let aux_pack_rows = rows.min(self.arena.dims.aux_max_rows);
            let aux_rel_off = rows - aux_pack_rows;
            let aux_res_src =
                res_cur.offset_bytes(aux_rel_off * self.mhc.hc_mult * self.mhc.hidden * bf16);
            self.pack_aux_tap_slots(
                main_stream,
                lid,
                aux_res_src,
                self.arena.head.aux_hidden_concat,
                aux_pack_rows,
            )?;
        }
        Ok(())
    }

    fn pack_aux_tap_slots(
        &self,
        main_stream: CudaStream,
        lid: usize,
        aux_res_src: DevicePtr,
        aux_dst: DevicePtr,
        rows: usize,
    ) -> Result<()> {
        for (slot, &tap_lid) in self.aux_taps.iter().enumerate() {
            if tap_lid == lid {
                self.exl3.mhc_stream_mean_pack(
                    main_stream,
                    aux_res_src,
                    aux_dst,
                    rows,
                    self.mhc.hc_mult,
                    self.mhc.hidden,
                    slot,
                    NUM_AUX_TAPS,
                )?;
            }
        }
        Ok(())
    }
}
