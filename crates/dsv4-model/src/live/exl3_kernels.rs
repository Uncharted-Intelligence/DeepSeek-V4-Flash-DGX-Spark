// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use dsv4_core::{Codebook, DevicePtr, ModelConfig, Result};
use dsv4_cuda::CudaStream;
use dsv4_exl3::{CudaExl3Kernels, Exl3Kernels, MoeBankView};
use std::sync::Arc;

/// Stream-isolated `Exl3Kernels` wrapper giving `side_stream` its own tiny `dense_ws`/`dense_ctr`
/// so overlapped drafter `wkv` projections on `side_stream` never race with `lm_head` on `main_stream`.
pub(super) struct LiveExl3Kernels {
    main: Arc<CudaExl3Kernels>,
    side: CudaExl3Kernels,
    side_stream: CudaStream,
}

impl LiveExl3Kernels {
    pub(super) fn new(
        device: i32,
        model_cfg: &ModelConfig,
        max_rows: usize,
        tp_size: usize,
        side_stream: CudaStream,
    ) -> Result<Self> {
        let main = CudaExl3Kernels::for_model_config(device, model_cfg, max_rows, tp_size)?;
        // Minimal 128-aligned side-stream workspace for drafter `d_layer.wkv` (`N = head_dim`)
        // overlapped beside `lm_head` (side stream never executes MoE, only dense `wkv`):
        // Wave 2 96-CTA `pick_ns_wave` selects `ns = 20` splits (`20 * head_dim` floats/row), so
        // `20 * 32 * head_dim` floats (`1.25 MiB` at `head_dim = 512`) keeps full 20-way K-split
        // across all verify buckets `1..=32`.
        const SIDE_STREAM_MIN_INTER_ALIGN: usize = 128;
        let side_dense_ws_floats = 20 * 32 * model_cfg.head_dim;
        let side = CudaExl3Kernels::with_workspace(
            device,
            model_cfg.hidden_size,
            SIDE_STREAM_MIN_INTER_ALIGN,
            side_dense_ws_floats,
            model_cfg.image_token_id,
        )?;
        Ok(Self {
            main: Arc::new(main),
            side,
            side_stream,
        })
    }

    #[inline]
    fn select(&self, stream: CudaStream) -> &CudaExl3Kernels {
        if stream == self.side_stream {
            &self.side
        } else {
            &self.main
        }
    }

    pub(super) fn main_cuda(&self) -> Arc<CudaExl3Kernels> {
        Arc::clone(&self.main)
    }
}

impl Exl3Kernels for LiveExl3Kernels {
    fn mhc_post_collapse_norm(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        residual_bf16: DevicePtr,
        comb: DevicePtr,
        post: DevicePtr,
        pre: DevicePtr,
        norm_w: DevicePtr,
        residual_out: DevicePtr,
        layer_input: DevicePtr,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<()> {
        self.select(stream).mhc_post_collapse_norm(
            stream,
            x_bf16,
            residual_bf16,
            comb,
            post,
            pre,
            norm_w,
            residual_out,
            layer_input,
            rows,
            hidden,
            eps,
        )
    }

    fn moe_prep_and_grouped_pipe(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        expert_ids: DevicePtr,
        expert_weights: DevicePtr,
        padding_mask: DevicePtr,
        bank: &MoeBankView,
        out_bf16: DevicePtr,
        rows: usize,
        topk: usize,
        swiglu_limit: f32,
        wide_down_tile: bool,
    ) -> Result<()> {
        self.select(stream).moe_prep_and_grouped_pipe(
            stream,
            x_bf16,
            expert_ids,
            expert_weights,
            padding_mask,
            bank,
            out_bf16,
            rows,
            topk,
            swiglu_limit,
            wide_down_tile,
        )
    }

    fn moe_prep_and_grouped_pipe_ext(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        expert_ids: DevicePtr,
        expert_weights: DevicePtr,
        padding_mask: DevicePtr,
        bank: &MoeBankView,
        out_bf16: DevicePtr,
        rows: usize,
        topk: usize,
        swiglu_limit: f32,
        wide_down_tile: bool,
        union_top5: bool,
    ) -> Result<()> {
        self.select(stream).moe_prep_and_grouped_pipe_ext(
            stream,
            x_bf16,
            expert_ids,
            expert_weights,
            padding_mask,
            bank,
            out_bf16,
            rows,
            topk,
            swiglu_limit,
            wide_down_tile,
            union_top5,
        )
    }

    fn router_topk(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        w_bf16: DevicePtr,
        bias_f32: DevicePtr,
        bias_vl_f32: DevicePtr,
        token_ids: DevicePtr,
        out_ids: DevicePtr,
        out_weights: DevicePtr,
        rows: usize,
        num_experts: usize,
        hidden: usize,
        topk: usize,
        routed_scaling_factor: f32,
    ) -> Result<()> {
        self.select(stream).router_topk(
            stream,
            x_bf16,
            w_bf16,
            bias_f32,
            bias_vl_f32,
            token_ids,
            out_ids,
            out_weights,
            rows,
            num_experts,
            hidden,
            topk,
            routed_scaling_factor,
        )
    }

    fn bf16_row_gemv(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        w_bf16: DevicePtr,
        out_ptr: DevicePtr,
        rows: usize,
        k: usize,
        n: usize,
        out_f32: bool,
    ) -> Result<()> {
        self.select(stream)
            .bf16_row_gemv(stream, x_bf16, w_bf16, out_ptr, rows, k, n, out_f32)
    }

    fn bf16_mask_token_rows(
        &self,
        stream: CudaStream,
        logits_bf16: DevicePtr,
        mask_u8: DevicePtr,
        rows: usize,
        local_vocab: usize,
        local_tok_col: usize,
    ) -> Result<()> {
        self.select(stream).bf16_mask_token_rows(
            stream,
            logits_bf16,
            mask_u8,
            rows,
            local_vocab,
            local_tok_col,
        )
    }

    fn mxfp8_gemv(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        w_fp8: DevicePtr,
        w_scale_ue8m0: DevicePtr,
        out_bf16: DevicePtr,
        rows: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        self.select(stream)
            .mxfp8_gemv(stream, x_bf16, w_fp8, w_scale_ue8m0, out_bf16, rows, k, n)
    }

    fn mxfp8_bmm(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        w_fp8: DevicePtr,
        w_scale_ue8m0: DevicePtr,
        out_bf16: DevicePtr,
        rows: usize,
        groups: usize,
        k: usize,
        n: usize,
    ) -> Result<()> {
        self.select(stream).mxfp8_bmm(
            stream,
            x_bf16,
            w_fp8,
            w_scale_ue8m0,
            out_bf16,
            rows,
            groups,
            k,
            n,
        )
    }

    fn embed_lookup_i64(
        &self,
        stream: CudaStream,
        token_ids_i64: DevicePtr,
        table_bf16: DevicePtr,
        out_bf16: DevicePtr,
        rows: usize,
        vocab_size: usize,
        hidden: usize,
    ) -> Result<()> {
        self.select(stream).embed_lookup_i64(
            stream,
            token_ids_i64,
            table_bf16,
            out_bf16,
            rows,
            vocab_size,
            hidden,
        )
    }

    fn rms_norm(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        w_bf16: DevicePtr,
        out_bf16: DevicePtr,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<()> {
        self.select(stream)
            .rms_norm(stream, x_bf16, w_bf16, out_bf16, rows, hidden, eps)
    }

    fn rms_norm_split_pair(
        &self,
        stream: CudaStream,
        packed_bf16: DevicePtr,
        packed_stride: usize,
        w0_bf16: DevicePtr,
        out0_bf16: DevicePtr,
        d0: usize,
        w1_bf16: DevicePtr,
        out1_bf16: DevicePtr,
        d1: usize,
        rows: usize,
        eps: f32,
    ) -> Result<()> {
        self.select(stream).rms_norm_split_pair(
            stream,
            packed_bf16,
            packed_stride,
            w0_bf16,
            out0_bf16,
            d0,
            w1_bf16,
            out1_bf16,
            d1,
            rows,
            eps,
        )
    }

    fn rms_norm_split_pair_tail(
        &self,
        stream: CudaStream,
        packed_bf16: DevicePtr,
        packed_stride: usize,
        w0_bf16: DevicePtr,
        out0_bf16: DevicePtr,
        d0: usize,
        w1_bf16: DevicePtr,
        out1_bf16: DevicePtr,
        d1: usize,
        out2_bf16: DevicePtr,
        d2: usize,
        rows: usize,
        eps: f32,
    ) -> Result<()> {
        self.select(stream).rms_norm_split_pair_tail(
            stream,
            packed_bf16,
            packed_stride,
            w0_bf16,
            out0_bf16,
            d0,
            w1_bf16,
            out1_bf16,
            d1,
            out2_bf16,
            d2,
            rows,
            eps,
        )
    }

    fn mhc_compute_mixes(
        &self,
        stream: CudaStream,
        residual_bf16: DevicePtr,
        hc_fn_f32: DevicePtr,
        hc_scale_f32: DevicePtr,
        hc_base_f32: DevicePtr,
        out_pre_f32: DevicePtr,
        out_post_f32: DevicePtr,
        out_comb_f32: DevicePtr,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
        rms_eps: f32,
        hc_eps: f32,
        hc_post_alpha: f32,
        sinkhorn_iters: usize,
    ) -> Result<()> {
        self.select(stream).mhc_compute_mixes(
            stream,
            residual_bf16,
            hc_fn_f32,
            hc_scale_f32,
            hc_base_f32,
            out_pre_f32,
            out_post_f32,
            out_comb_f32,
            rows,
            hidden,
            hc_mult,
            rms_eps,
            hc_eps,
            hc_post_alpha,
            sinkhorn_iters,
        )
    }

    fn mhc_compute_mixes_bf16(
        &self,
        stream: CudaStream,
        residual_bf16: DevicePtr,
        hc_fn_bf16: DevicePtr,
        hc_scale_f32: DevicePtr,
        hc_base_f32: DevicePtr,
        out_pre_f32: DevicePtr,
        out_post_f32: DevicePtr,
        out_comb_f32: DevicePtr,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
        rms_eps: f32,
        hc_eps: f32,
        hc_post_alpha: f32,
        sinkhorn_iters: usize,
    ) -> Result<()> {
        self.select(stream).mhc_compute_mixes_bf16(
            stream,
            residual_bf16,
            hc_fn_bf16,
            hc_scale_f32,
            hc_base_f32,
            out_pre_f32,
            out_post_f32,
            out_comb_f32,
            rows,
            hidden,
            hc_mult,
            rms_eps,
            hc_eps,
            hc_post_alpha,
            sinkhorn_iters,
        )
    }

    fn mhc_compute_mixes_bf16_stage(
        &self,
        stream: CudaStream,
        stage: i32,
        residual_bf16: DevicePtr,
        hc_fn_bf16: DevicePtr,
        hc_scale_f32: DevicePtr,
        hc_base_f32: DevicePtr,
        out_pre_f32: DevicePtr,
        out_post_f32: DevicePtr,
        out_comb_f32: DevicePtr,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
        rms_eps: f32,
        hc_eps: f32,
        hc_post_alpha: f32,
        sinkhorn_iters: usize,
    ) -> Result<()> {
        self.select(stream).mhc_compute_mixes_bf16_stage(
            stream,
            stage,
            residual_bf16,
            hc_fn_bf16,
            hc_scale_f32,
            hc_base_f32,
            out_pre_f32,
            out_post_f32,
            out_comb_f32,
            rows,
            hidden,
            hc_mult,
            rms_eps,
            hc_eps,
            hc_post_alpha,
            sinkhorn_iters,
        )
    }

    fn mhc_compute_mixes_fp8_stage(
        &self,
        stream: CudaStream,
        stage: i32,
        residual_bf16: DevicePtr,
        hc_fn_fp8: DevicePtr,
        hc_fn_scale_f32: DevicePtr,
        hc_scale_f32: DevicePtr,
        hc_base_f32: DevicePtr,
        out_pre_f32: DevicePtr,
        out_post_f32: DevicePtr,
        out_comb_f32: DevicePtr,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
        rms_eps: f32,
        hc_eps: f32,
        hc_post_alpha: f32,
        sinkhorn_iters: usize,
    ) -> Result<()> {
        self.select(stream).mhc_compute_mixes_fp8_stage(
            stream,
            stage,
            residual_bf16,
            hc_fn_fp8,
            hc_fn_scale_f32,
            hc_scale_f32,
            hc_base_f32,
            out_pre_f32,
            out_post_f32,
            out_comb_f32,
            rows,
            hidden,
            hc_mult,
            rms_eps,
            hc_eps,
            hc_post_alpha,
            sinkhorn_iters,
        )
    }

    fn mhc_broadcast_input(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        residual_bf16: DevicePtr,
        rows: usize,
        hc_mult: usize,
        hidden: usize,
    ) -> Result<()> {
        self.select(stream)
            .mhc_broadcast_input(stream, x_bf16, residual_bf16, rows, hc_mult, hidden)
    }

    fn mhc_post_update(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        residual_bf16: DevicePtr,
        comb_f32: DevicePtr,
        post_f32: DevicePtr,
        residual_out_bf16: DevicePtr,
        rows: usize,
        hc_mult: usize,
        hidden: usize,
    ) -> Result<()> {
        self.select(stream).mhc_post_update(
            stream,
            x_bf16,
            residual_bf16,
            comb_f32,
            post_f32,
            residual_out_bf16,
            rows,
            hc_mult,
            hidden,
        )
    }

    fn mhc_post_update_and_mixes_fp8(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        residual_bf16: DevicePtr,
        comb_f32: DevicePtr,
        post_f32: DevicePtr,
        residual_out_bf16: DevicePtr,
        hc_fn_fp8: DevicePtr,
        hc_fn_scale_f32: DevicePtr,
        hc_scale_f32: DevicePtr,
        hc_base_f32: DevicePtr,
        out_pre_f32: DevicePtr,
        out_post_f32: DevicePtr,
        out_comb_f32: DevicePtr,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
        rms_eps: f32,
        hc_eps: f32,
        hc_post_alpha: f32,
        sinkhorn_iters: usize,
    ) -> Result<()> {
        self.select(stream).mhc_post_update_and_mixes_fp8(
            stream,
            x_bf16,
            residual_bf16,
            comb_f32,
            post_f32,
            residual_out_bf16,
            hc_fn_fp8,
            hc_fn_scale_f32,
            hc_scale_f32,
            hc_base_f32,
            out_pre_f32,
            out_post_f32,
            out_comb_f32,
            rows,
            hidden,
            hc_mult,
            rms_eps,
            hc_eps,
            hc_post_alpha,
            sinkhorn_iters,
        )
    }

    fn bf16_add_inplace(
        &self,
        stream: CudaStream,
        dst_bf16: DevicePtr,
        src_bf16: DevicePtr,
        num_elems: usize,
    ) -> Result<()> {
        self.select(stream)
            .bf16_add_inplace(stream, dst_bf16, src_bf16, num_elems)
    }

    fn mhc_stream_mean_pack(
        &self,
        stream: CudaStream,
        res_bf16: DevicePtr,
        dst_concat_bf16: DevicePtr,
        rows: usize,
        hc_mult: usize,
        hidden: usize,
        tap_idx: usize,
        num_taps: usize,
    ) -> Result<()> {
        self.select(stream).mhc_stream_mean_pack(
            stream,
            res_bf16,
            dst_concat_bf16,
            rows,
            hc_mult,
            hidden,
            tap_idx,
            num_taps,
        )
    }

    fn bf16_add_row_reduce_lse(
        &self,
        stream: CudaStream,
        base_bf16: DevicePtr,
        bias_bf16: DevicePtr,
        out_argmax_i32: DevicePtr,
        out_max_f32: DevicePtr,
        out_lse_f32: DevicePtr,
        rows: usize,
        cols: usize,
        vocab_offset: usize,
    ) -> Result<()> {
        self.select(stream).bf16_add_row_reduce_lse(
            stream,
            base_bf16,
            bias_bf16,
            out_argmax_i32,
            out_max_f32,
            out_lse_f32,
            rows,
            cols,
            vocab_offset,
        )
    }

    fn mhc_post_collapse_norm_and_mixes(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        residual_bf16: DevicePtr,
        comb: DevicePtr,
        post: DevicePtr,
        pre: DevicePtr,
        norm_w: DevicePtr,
        residual_out: DevicePtr,
        layer_input: DevicePtr,
        hc_fn_f32: DevicePtr,
        hc_scale_f32: DevicePtr,
        hc_base_f32: DevicePtr,
        out_pre_f32: DevicePtr,
        out_post_f32: DevicePtr,
        out_comb_f32: DevicePtr,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
        rms_eps: f32,
        hc_eps: f32,
        hc_post_alpha: f32,
        sinkhorn_iters: usize,
    ) -> Result<()> {
        self.select(stream).mhc_post_collapse_norm_and_mixes(
            stream,
            x_bf16,
            residual_bf16,
            comb,
            post,
            pre,
            norm_w,
            residual_out,
            layer_input,
            hc_fn_f32,
            hc_scale_f32,
            hc_base_f32,
            out_pre_f32,
            out_post_f32,
            out_comb_f32,
            rows,
            hidden,
            hc_mult,
            rms_eps,
            hc_eps,
            hc_post_alpha,
            sinkhorn_iters,
        )
    }

    fn mhc_compute_mixes_tp2_part(
        &self,
        stream: CudaStream,
        residual_bf16: DevicePtr,
        hc_fn_local_f32: DevicePtr,
        out_part_f32: DevicePtr,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
        tp_rank: usize,
    ) -> Result<()> {
        self.select(stream).mhc_compute_mixes_tp2_part(
            stream,
            residual_bf16,
            hc_fn_local_f32,
            out_part_f32,
            rows,
            hidden,
            hc_mult,
            tp_rank,
        )
    }

    fn mhc_sinkhorn_finalize_hc4(
        &self,
        stream: CudaStream,
        reduced_part_f32: DevicePtr,
        hc_scale_f32: DevicePtr,
        hc_base_f32: DevicePtr,
        out_pre_f32: DevicePtr,
        out_post_f32: DevicePtr,
        out_comb_f32: DevicePtr,
        rows: usize,
        hidden: usize,
        rms_eps: f32,
        hc_eps: f32,
        hc_post_alpha: f32,
        sinkhorn_iters: usize,
    ) -> Result<()> {
        self.select(stream).mhc_sinkhorn_finalize_hc4(
            stream,
            reduced_part_f32,
            hc_scale_f32,
            hc_base_f32,
            out_pre_f32,
            out_post_f32,
            out_comb_f32,
            rows,
            hidden,
            rms_eps,
            hc_eps,
            hc_post_alpha,
            sinkhorn_iters,
        )
    }

    fn mhc_post_collapse_norm_and_mixes_tp2_part(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        residual_bf16: DevicePtr,
        comb: DevicePtr,
        post: DevicePtr,
        pre: DevicePtr,
        norm_w: DevicePtr,
        residual_out: DevicePtr,
        layer_input: DevicePtr,
        hc_fn_local_f32: DevicePtr,
        out_part_f32: DevicePtr,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
        tp_rank: usize,
        rms_eps: f32,
    ) -> Result<()> {
        self.select(stream).mhc_post_collapse_norm_and_mixes_tp2_part(
            stream,
            x_bf16,
            residual_bf16,
            comb,
            post,
            pre,
            norm_w,
            residual_out,
            layer_input,
            hc_fn_local_f32,
            out_part_f32,
            rows,
            hidden,
            hc_mult,
            tp_rank,
            rms_eps,
        )
    }

    fn moe_prep_and_grouped_pipe_with_codebook(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        expert_ids: DevicePtr,
        expert_weights: DevicePtr,
        padding_mask: DevicePtr,
        bank: &MoeBankView,
        out_bf16: DevicePtr,
        rows: usize,
        topk: usize,
        swiglu_limit: f32,
        wide_down_tile: bool,
        union_top5: bool,
        codebook: Codebook,
    ) -> Result<()> {
        Exl3Kernels::moe_prep_and_grouped_pipe_with_codebook(
            self.select(stream),
            stream,
            x_bf16,
            expert_ids,
            expert_weights,
            padding_mask,
            bank,
            out_bf16,
            rows,
            topk,
            swiglu_limit,
            wide_down_tile,
            union_top5,
            codebook,
        )
    }

    fn moe_prep_and_grouped_pipe_v4(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        expert_ids: DevicePtr,
        expert_weights: DevicePtr,
        padding_mask: DevicePtr,
        bank: &MoeBankView,
        out_bf16: DevicePtr,
        add_in_bf16: DevicePtr,
        rows: usize,
        topk: usize,
        swiglu_limit: f32,
        wide_down_tile: bool,
        union_mode: i32,
        codebook: Codebook,
    ) -> Result<()> {
        Exl3Kernels::moe_prep_and_grouped_pipe_v4(
            self.select(stream),
            stream,
            x_bf16,
            expert_ids,
            expert_weights,
            padding_mask,
            bank,
            out_bf16,
            add_in_bf16,
            rows,
            topk,
            swiglu_limit,
            wide_down_tile,
            union_mode,
            codebook,
        )
    }

    fn moe_prep_and_grouped_pipe_v4_staged(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        expert_ids: DevicePtr,
        expert_weights: DevicePtr,
        padding_mask: DevicePtr,
        bank: &MoeBankView,
        out_bf16: DevicePtr,
        add_in_bf16: DevicePtr,
        rows: usize,
        topk: usize,
        swiglu_limit: f32,
        wide_down_tile: bool,
        union_mode: i32,
        decode_stage: i32,
        codebook: Codebook,
    ) -> Result<()> {
        let target = if decode_stage == 1 {
            &self.main
        } else {
            self.select(stream)
        };
        Exl3Kernels::moe_prep_and_grouped_pipe_v4_staged(
            target,
            stream,
            x_bf16,
            expert_ids,
            expert_weights,
            padding_mask,
            bank,
            out_bf16,
            add_in_bf16,
            rows,
            topk,
            swiglu_limit,
            wide_down_tile,
            union_mode,
            decode_stage,
            codebook,
        )
    }

    fn moe_decode_stage(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        expert_ids: DevicePtr,
        expert_weights: DevicePtr,
        padding_mask: DevicePtr,
        bank: &MoeBankView,
        out_bf16: DevicePtr,
        rows: usize,
        topk: usize,
        swiglu_limit: f32,
        wide_down_tile: bool,
        union_top5: bool,
        codebook: Codebook,
        decode_stage: i32,
    ) -> Result<()> {
        Exl3Kernels::moe_decode_stage(
            self.main.as_ref(),
            stream,
            x_bf16,
            expert_ids,
            expert_weights,
            padding_mask,
            bank,
            out_bf16,
            rows,
            topk,
            swiglu_limit,
            wide_down_tile,
            union_top5,
            codebook,
            decode_stage,
        )
    }

    fn mhc_head_collapse(
        &self,
        stream: CudaStream,
        residual_bf16: DevicePtr,
        hc_head_fn_f32: DevicePtr,
        hc_head_scale_f32: DevicePtr,
        hc_head_base_f32: DevicePtr,
        out_bf16: DevicePtr,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
        rms_eps: f32,
        hc_eps: f32,
    ) -> Result<()> {
        self.select(stream).mhc_head_collapse(
            stream,
            residual_bf16,
            hc_head_fn_f32,
            hc_head_scale_f32,
            hc_head_base_f32,
            out_bf16,
            rows,
            hidden,
            hc_mult,
            rms_eps,
            hc_eps,
        )
    }

    fn wfmt_dense_linear(
        &self,
        stream: CudaStream,
        fmt: i32,
        weight_ptr: DevicePtr,
        shift_ptr: DevicePtr,
        marlin_scales_ptr: DevicePtr,
        raw_e8m0_ptr: DevicePtr,
        x_bf16: DevicePtr,
        y_bf16: DevicePtr,
        m: usize,
        n: usize,
        k: usize,
        scratch_ptr: DevicePtr,
    ) -> Result<()> {
        self.select(stream).wfmt_dense_linear(
            stream,
            fmt,
            weight_ptr,
            shift_ptr,
            marlin_scales_ptr,
            raw_e8m0_ptr,
            x_bf16,
            y_bf16,
            m,
            n,
            k,
            scratch_ptr,
        )
    }

    fn fp8_block128_batched_linear(
        &self,
        stream: CudaStream,
        wgemm_fp8_ptr: DevicePtr,
        raw_fp8_ptr: DevicePtr,
        marlin_scales_ptr: DevicePtr,
        raw_e8m0_ptr: DevicePtr,
        x_bf16: DevicePtr,
        y_bf16: DevicePtr,
        m: usize,
        groups: usize,
        n_per_group: usize,
        k: usize,
        scratch_ptr: DevicePtr,
    ) -> Result<()> {
        self.select(stream).fp8_block128_batched_linear(
            stream,
            wgemm_fp8_ptr,
            raw_fp8_ptr,
            marlin_scales_ptr,
            raw_e8m0_ptr,
            x_bf16,
            y_bf16,
            m,
            groups,
            n_per_group,
            k,
            scratch_ptr,
        )
    }

    fn wfmt_batched_linear_fmt(
        &self,
        stream: CudaStream,
        fmt: i32,
        wgemm_codes_ptr: DevicePtr,
        wgemm_shifts_ptr: DevicePtr,
        marlin_scales_ptr: DevicePtr,
        raw_e8m0_ptr: DevicePtr,
        x_bf16: DevicePtr,
        y_bf16: DevicePtr,
        m: usize,
        groups: usize,
        n_per_group: usize,
        k: usize,
        scratch_ptr: DevicePtr,
    ) -> Result<()> {
        self.select(stream).wfmt_batched_linear_fmt(
            stream,
            fmt,
            wgemm_codes_ptr,
            wgemm_shifts_ptr,
            marlin_scales_ptr,
            raw_e8m0_ptr,
            x_bf16,
            y_bf16,
            m,
            groups,
            n_per_group,
            k,
            scratch_ptr,
        )
    }

    fn wfmt_batched_linear(
        &self,
        stream: CudaStream,
        wgemm_codes_ptr: DevicePtr,
        wgemm_shifts_ptr: DevicePtr,
        marlin_scales_ptr: DevicePtr,
        raw_e8m0_ptr: DevicePtr,
        x_bf16: DevicePtr,
        y_bf16: DevicePtr,
        m: usize,
        groups: usize,
        n_per_group: usize,
        k: usize,
        scratch_ptr: DevicePtr,
    ) -> Result<()> {
        self.select(stream).wfmt_batched_linear(
            stream,
            wgemm_codes_ptr,
            wgemm_shifts_ptr,
            marlin_scales_ptr,
            raw_e8m0_ptr,
            x_bf16,
            y_bf16,
            m,
            groups,
            n_per_group,
            k,
            scratch_ptr,
        )
    }

    fn router_hash_gather(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        gate_w_bf16: DevicePtr,
        input_ids_i64: DevicePtr,
        tid2eid_i32: DevicePtr,
        rows: usize,
        hidden: usize,
        vocab_size: usize,
        num_experts: usize,
        top_k: usize,
        routed_scaling_factor: f32,
        out_ids_i32: DevicePtr,
        out_weights_f32: DevicePtr,
    ) -> Result<()> {
        self.select(stream).router_hash_gather(
            stream,
            x_bf16,
            gate_w_bf16,
            input_ids_i64,
            tid2eid_i32,
            rows,
            hidden,
            vocab_size,
            num_experts,
            top_k,
            routed_scaling_factor,
            out_ids_i32,
            out_weights_f32,
        )
    }

    fn mhc_collapse_norm(
        &self,
        stream: CudaStream,
        residual_bf16: DevicePtr,
        pre_f32: DevicePtr,
        norm_w_bf16: DevicePtr,
        layer_input_bf16: DevicePtr,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
        eps: f32,
    ) -> Result<()> {
        self.select(stream).mhc_collapse_norm(
            stream,
            residual_bf16,
            pre_f32,
            norm_w_bf16,
            layer_input_bf16,
            rows,
            hidden,
            hc_mult,
            eps,
        )
    }

    fn swiglu_clamp(
        &self,
        stream: CudaStream,
        gate_up_bf16: DevicePtr,
        out_bf16: DevicePtr,
        rows: usize,
        inter: usize,
        limit: f32,
    ) -> Result<()> {
        self.select(stream)
            .swiglu_clamp(stream, gate_up_bf16, out_bf16, rows, inter, limit)
    }
}
