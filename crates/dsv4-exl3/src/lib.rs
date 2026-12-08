// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

pub mod cpu_ref;
pub mod ffi;

use dsv4_core::{Codebook, DevicePtr, EngineError, ModelConfig, Result};
use dsv4_cuda::{sm_count, CudaStream, DeviceBuffer};

/// FP32 row stride of TP=2 partial mHC mix outputs: 24 raw dot mixes + 1 partial sqrsum
/// + 3 zero-pad floats = 28 FP32 (`112` bytes = `7` x 16-byte packs for RoCE piggybacking).
pub const MHC_TP2_PART_STRIDE: usize = 28;

/// Execution strategy for routed MoE prefill (`UnifiedTma` default vs `HybridTwoBandCa` / `Tc` / `Legacy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(i32)]
pub enum MoePrefillMode {
    /// Default prefill MoE strategy (`UnifiedTma`: unified 8-warp `256`-thread `2 CTAs/SM` 1-stage-lag TMA + branch-free `M_TILES in {1..4}` at `TC_HS_BATCH = 20` + banded `y_acc <= 21 MiB`).
    #[default]
    Auto = 0,
    /// Persistent 2-CTA/SM (`<= 128` regs, `<= 42 KiB` SMEM) 64-row EXL3 Tensor-Core prefill MoE (1-band down, `ld.global.cs` xrot).
    Tc = 1,
    /// Legacy 48-row batched prefill MoE (`smoe_prefill_{gu,down}`), kept for A/B comparison.
    Legacy = 2,
    /// `Tc` 1-band down with L2-caching `ld.global.ca` in `smoe_prefill_tc_xrot_kernel` (isolates xrot cache hint).
    TcXrotCa = 3,
    /// Hybrid L2-hot banded down (`smoe_prefill_tc_down_band` on `nr>48` + `smoe_prefill_down_band` on `nr<=48`, `y_acc <= 21 MiB`) with `ld.global.cs` xrot.
    HybridTwoBand = 4,
    /// Combined hybrid L2-hot banded down (`nr>48` Tc + `nr<=48` 96-reg) + `ld.global.ca` xrot (`v21` baseline).
    HybridTwoBandCa = 5,
    /// Unified 8-warp `256`-thread `2 CTAs/SM` 1-stage-lag TMA (`M_TILES in {1..4}`) at `TC_HS_BATCH = 20` + banded `y_acc <= 21 MiB` (default).
    UnifiedTma = 6,
}

/// Device pointers for one K-sorted MoE expert bank on a TP rank.
///
/// Layout contract:
/// - `off1`, `off3`, `off2`: `i64` byte offsets into `w13_trellis`/`w2_trellis`
/// - `k_gu`, `k_d`: `i32` integer bitrates (`2..=6`)
/// - `gu_suh`: `F16 [E (+1 if has_shared_slot), 2, hidden]`
/// - `gu_svh`: `F16 [E (+1 if has_shared_slot), 2, inter_local]`
/// - `d_suh`:  `F16 [E (+1 if has_shared_slot), inter_local]`
/// - `d_svh`:  `F16 [E (+1 if has_shared_slot), hidden]`
/// - `perm`:   optional `i64 [num_experts]` mapping `logical_expert_id -> physical_slot`
///             (`DevicePtr::NULL` means identity mapping `p = id`).
/// - When `has_shared_slot == true`, physical slot `num_experts` is fused with weight `1.0`.
#[derive(Debug, Clone, Copy)]
pub struct MoeBankView {
    pub w13_trellis: DevicePtr,
    pub w2_trellis: DevicePtr,
    pub off1: DevicePtr,
    pub off3: DevicePtr,
    pub off2: DevicePtr,
    pub k_gu: DevicePtr,
    pub k_d: DevicePtr,
    pub gu_suh: DevicePtr,
    pub gu_svh: DevicePtr,
    pub d_suh: DevicePtr,
    pub d_svh: DevicePtr,
    pub perm: DevicePtr,
    pub num_experts: usize,
    pub hidden: usize,
    pub inter_local: usize,
    pub has_shared_slot: bool,
}

/// Core DeepSeek V4 Flash WFMT dense, batched, MoE, mHC, and router kernel interface (`sm_121a`).
pub trait Exl3Kernels: Send + Sync {
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<()>;
    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<()>;

    /// Extended routed MoE entry point adding opt-in `union_top5` (`ua2`) masking while keeping `topk=6`.
    #[allow(clippy::too_many_arguments)]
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
        _union_top5: bool,
    ) -> Result<()> {
        self.moe_prep_and_grouped_pipe(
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

    /// Routed MoE pipeline with explicit `Codebook` (`Mcg` for V4 Flash, `Mul1` for legacy).
    #[allow(clippy::too_many_arguments)]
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
        if codebook == Codebook::Mul1 {
            self.moe_prep_and_grouped_pipe_ext(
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
        } else {
            Err(EngineError::Unimplemented(
                "Exl3Kernels::moe_prep_and_grouped_pipe_with_codebook",
            ))
        }
    }

    /// V4 Flash routed MoE pipeline with explicit `union_mode` (`0=off, 1=ua2, 2=ua, 3=ua4_shared, 4=ua4_core`)
    /// and optional fused `add_in_bf16` epilogue addition (`DevicePtr::NULL` to disable).
    #[allow(clippy::too_many_arguments)]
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
        let _ = add_in_bf16;
        self.moe_prep_and_grouped_pipe_with_codebook(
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
            union_mode != 0,
            codebook,
        )
    }

    #[allow(clippy::too_many_arguments)]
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
        if decode_stage == 1 {
            return Ok(());
        }
        self.moe_prep_and_grouped_pipe_v4(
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

    /// Split decode MoE stage (`1` = `smoe_decode_rot` only, `2` = `smoe_decode_gu + down` only)
    /// for side-stream overlap of `router + rot` with `shared_experts`.
    #[allow(clippy::too_many_arguments)]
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
        _decode_stage: i32,
    ) -> Result<()> {
        if _decode_stage == 1 {
            return Ok(());
        }
        self.moe_prep_and_grouped_pipe_with_codebook(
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

    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<()>;

    fn bf16_mask_token_rows(
        &self,
        _stream: CudaStream,
        _logits_bf16: DevicePtr,
        _mask_u8: DevicePtr,
        _rows: usize,
        _local_vocab: usize,
        _local_tok_col: usize,
    ) -> Result<()> {
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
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
    ) -> Result<()>;

    #[allow(clippy::too_many_arguments)]
    fn mxfp8_bmm(
        &self,
        _stream: CudaStream,
        _x_bf16: DevicePtr,
        _w_fp8: DevicePtr,
        _w_scale_ue8m0: DevicePtr,
        _out_bf16: DevicePtr,
        _rows: usize,
        _groups: usize,
        _k: usize,
        _n: usize,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("Exl3Kernels::mxfp8_bmm"))
    }

    #[allow(clippy::too_many_arguments)]
    fn embed_lookup_i64(
        &self,
        _stream: CudaStream,
        _token_ids_i64: DevicePtr,
        _table_bf16: DevicePtr,
        _out_bf16: DevicePtr,
        _rows: usize,
        _vocab_size: usize,
        _hidden: usize,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("Exl3Kernels::embed_lookup_i64"))
    }

    #[allow(clippy::too_many_arguments)]
    fn rms_norm(
        &self,
        _stream: CudaStream,
        _x_bf16: DevicePtr,
        _w_bf16: DevicePtr,
        _out_bf16: DevicePtr,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("Exl3Kernels::rms_norm"))
    }

    /// Single-launch fused split-pair RMSNorm for grouped `wq_a + wkv` (`packed [rows, packed_stride]`
    /// -> `out0 [rows, d0]` with `w0` and `out1 [rows, d1]` with `w1`).
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_split_pair(
        &self,
        _stream: CudaStream,
        _packed_bf16: DevicePtr,
        _packed_stride: usize,
        _w0_bf16: DevicePtr,
        _out0_bf16: DevicePtr,
        _d0: usize,
        _w1_bf16: DevicePtr,
        _out1_bf16: DevicePtr,
        _d1: usize,
        _rows: usize,
        _eps: f32,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("Exl3Kernels::rms_norm_split_pair"))
    }

    /// Single-launch fused split-pair RMSNorm + unnormed tail extraction (`out2 [rows, d2]`).
    #[allow(clippy::too_many_arguments)]
    fn rms_norm_split_pair_tail(
        &self,
        _stream: CudaStream,
        _packed_bf16: DevicePtr,
        _packed_stride: usize,
        _w0_bf16: DevicePtr,
        _out0_bf16: DevicePtr,
        _d0: usize,
        _w1_bf16: DevicePtr,
        _out1_bf16: DevicePtr,
        _d1: usize,
        _out2_bf16: DevicePtr,
        _d2: usize,
        _rows: usize,
        _eps: f32,
    ) -> Result<()> {
        Err(EngineError::Unimplemented(
            "Exl3Kernels::rms_norm_split_pair_tail",
        ))
    }

    #[allow(clippy::too_many_arguments)]
    fn mhc_compute_mixes(
        &self,
        _stream: CudaStream,
        _residual_bf16: DevicePtr,
        _hc_fn_f32: DevicePtr,
        _hc_scale_f32: DevicePtr,
        _hc_base_f32: DevicePtr,
        _out_pre_f32: DevicePtr,
        _out_post_f32: DevicePtr,
        _out_comb_f32: DevicePtr,
        _rows: usize,
        _hidden: usize,
        _hc_mult: usize,
        _rms_eps: f32,
        _hc_eps: f32,
        _hc_post_alpha: f32,
        _sinkhorn_iters: usize,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("Exl3Kernels::mhc_compute_mixes"))
    }

    /// BF16 `hc_fn` variant of `mhc_compute_mixes` (`-50%` `hc_fn` DRAM reads on V4 Flash).
    #[allow(clippy::too_many_arguments)]
    fn mhc_compute_mixes_bf16(
        &self,
        _stream: CudaStream,
        _residual_bf16: DevicePtr,
        _hc_fn_bf16: DevicePtr,
        _hc_scale_f32: DevicePtr,
        _hc_base_f32: DevicePtr,
        _out_pre_f32: DevicePtr,
        _out_post_f32: DevicePtr,
        _out_comb_f32: DevicePtr,
        _rows: usize,
        _hidden: usize,
        _hc_mult: usize,
        _rms_eps: f32,
        _hc_eps: f32,
        _hc_post_alpha: f32,
        _sinkhorn_iters: usize,
    ) -> Result<()> {
        Err(EngineError::Unimplemented(
            "Exl3Kernels::mhc_compute_mixes_bf16",
        ))
    }

    /// Staged BF16 `hc_fn` mHC mixes (`stage=0`: full, `stage=1`: `H_pre` only, `stage=2`: `H_post+H_res`+Sinkhorn).
    #[allow(clippy::too_many_arguments)]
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
        if stage == 2 {
            return Ok(());
        }
        self.mhc_compute_mixes_bf16(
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

    /// Staged per-row FP8 E4M3 `hc_fn` mHC mixes (`stage=0`: full, `stage=1`: `H_pre` only, `stage=2`: `H_post+H_res`+Sinkhorn).
    #[allow(clippy::too_many_arguments)]
    fn mhc_compute_mixes_fp8_stage(
        &self,
        _stream: CudaStream,
        _stage: i32,
        _residual_bf16: DevicePtr,
        _hc_fn_fp8: DevicePtr,
        _hc_fn_scale_f32: DevicePtr,
        _hc_scale_f32: DevicePtr,
        _hc_base_f32: DevicePtr,
        _out_pre_f32: DevicePtr,
        _out_post_f32: DevicePtr,
        _out_comb_f32: DevicePtr,
        _rows: usize,
        _hidden: usize,
        _hc_mult: usize,
        _rms_eps: f32,
        _hc_eps: f32,
        _hc_post_alpha: f32,
        _sinkhorn_iters: usize,
    ) -> Result<()> {
        Err(EngineError::Unimplemented(
            "Exl3Kernels::mhc_compute_mixes_fp8_stage",
        ))
    }

    /// Fused prefill mHC boundary (`mhc_post_collapse_norm` + next sublayer's `mhc_compute_mixes`)
    /// eliminating the `[rows, 4, hidden]` DRAM re-read of `residual_out` (`335.5 MB` at `T=8192`).
    #[allow(clippy::too_many_arguments)]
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
        self.mhc_post_collapse_norm(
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
            rms_eps,
        )?;
        let mix_res = if residual_out.is_null() {
            residual_bf16
        } else {
            residual_out
        };
        self.mhc_compute_mixes(
            stream,
            mix_res,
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

    /// Half-width TP=2 partial mHC mix projection (`hc_mult == 4`, `hc_fn_local_f32` shaped
    /// `[24, 2 * hidden]` FP32 for `tp_rank in {0, 1}`). Writes `[rows, MHC_TP2_PART_STRIDE]`
    /// FP32 (`[0..23]` partial dots, `[24]` partial sqrsum, `[25..27] = 0.0f`).
    #[allow(clippy::too_many_arguments)]
    fn mhc_compute_mixes_tp2_part(
        &self,
        _stream: CudaStream,
        _residual_bf16: DevicePtr,
        _hc_fn_local_f32: DevicePtr,
        _out_part_f32: DevicePtr,
        _rows: usize,
        _hidden: usize,
        _hc_mult: usize,
        _tp_rank: usize,
    ) -> Result<()> {
        Err(EngineError::Unimplemented(
            "Exl3Kernels::mhc_compute_mixes_tp2_part",
        ))
    }

    /// Standalone 16-lane warp-parallel Sinkhorn-Knopp finalize for `hc == 4` from TP-reduced
    /// `[rows, MHC_TP2_PART_STRIDE]` FP32 partial mixes.
    #[allow(clippy::too_many_arguments)]
    fn mhc_sinkhorn_finalize_hc4(
        &self,
        _stream: CudaStream,
        _reduced_part_f32: DevicePtr,
        _hc_scale_f32: DevicePtr,
        _hc_base_f32: DevicePtr,
        _out_pre_f32: DevicePtr,
        _out_post_f32: DevicePtr,
        _out_comb_f32: DevicePtr,
        _rows: usize,
        _hidden: usize,
        _rms_eps: f32,
        _hc_eps: f32,
        _hc_post_alpha: f32,
        _sinkhorn_iters: usize,
    ) -> Result<()> {
        Err(EngineError::Unimplemented(
            "Exl3Kernels::mhc_sinkhorn_finalize_hc4",
        ))
    }

    /// Fused prefill mHC boundary + half-width TP=2 partial mixes (`[rows, MHC_TP2_PART_STRIDE]`
    /// FP32), keeping zero DRAM re-read of `residual_out` while reading only half of `hc_fn`.
    #[allow(clippy::too_many_arguments)]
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
        self.mhc_post_collapse_norm(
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
            rms_eps,
        )?;
        let mix_res = if residual_out.is_null() {
            residual_bf16
        } else {
            residual_out
        };
        self.mhc_compute_mixes_tp2_part(
            stream,
            mix_res,
            hc_fn_local_f32,
            out_part_f32,
            rows,
            hidden,
            hc_mult,
            tp_rank,
        )
    }

    fn mhc_broadcast_input(
        &self,
        _stream: CudaStream,
        _x_bf16: DevicePtr,
        _residual_bf16: DevicePtr,
        _rows: usize,
        _hc_mult: usize,
        _hidden: usize,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("Exl3Kernels::mhc_broadcast_input"))
    }

    #[allow(clippy::too_many_arguments)]
    fn mhc_post_update(
        &self,
        _stream: CudaStream,
        _x_bf16: DevicePtr,
        _residual_bf16: DevicePtr,
        _comb_f32: DevicePtr,
        _post_f32: DevicePtr,
        _residual_out_bf16: DevicePtr,
        _rows: usize,
        _hc_mult: usize,
        _hidden: usize,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("Exl3Kernels::mhc_post_update"))
    }

    /// Fused prefill `mhc_post_update` + FP8 `mhc_compute_mixes`.
    #[allow(clippy::too_many_arguments)]
    fn mhc_post_update_and_mixes_fp8(
        &self,
        _stream: CudaStream,
        _x_bf16: DevicePtr,
        _residual_bf16: DevicePtr,
        _comb_f32: DevicePtr,
        _post_f32: DevicePtr,
        _residual_out_bf16: DevicePtr,
        _hc_fn_fp8: DevicePtr,
        _hc_fn_scale_f32: DevicePtr,
        _hc_scale_f32: DevicePtr,
        _hc_base_f32: DevicePtr,
        _out_pre_f32: DevicePtr,
        _out_post_f32: DevicePtr,
        _out_comb_f32: DevicePtr,
        _rows: usize,
        _hidden: usize,
        _hc_mult: usize,
        _rms_eps: f32,
        _hc_eps: f32,
        _hc_post_alpha: f32,
        _sinkhorn_iters: usize,
    ) -> Result<()> {
        Err(EngineError::Unimplemented(
            "Exl3Kernels::mhc_post_update_and_mixes_fp8",
        ))
    }

    /// In-place elementwise BF16 add: `dst[i] = bf16(dst[i] + src[i])`.
    fn bf16_add_inplace(
        &self,
        _stream: CudaStream,
        _dst_bf16: DevicePtr,
        _src_bf16: DevicePtr,
        _num_elems: usize,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("Exl3Kernels::bf16_add_inplace"))
    }

    /// Computes `mean_m(res[r, m, c])` across `hc_mult` mHC streams and packs BF16 into
    /// `dst_concat[r, tap_idx * hidden + c]` for aux hidden taps.
    #[allow(clippy::too_many_arguments)]
    fn mhc_stream_mean_pack(
        &self,
        _stream: CudaStream,
        _res_bf16: DevicePtr,
        _dst_concat_bf16: DevicePtr,
        _rows: usize,
        _hc_mult: usize,
        _hidden: usize,
        _tap_idx: usize,
        _num_taps: usize,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("Exl3Kernels::mhc_stream_mean_pack"))
    }

    /// Single-pass `base + bias` (`bias` may be `DevicePtr::NULL`) -> `(argmax + vocab_offset, max_logit, logsumexp)`.
    #[allow(clippy::too_many_arguments)]
    fn bf16_add_row_reduce_lse(
        &self,
        _stream: CudaStream,
        _base_bf16: DevicePtr,
        _bias_bf16: DevicePtr,
        _out_argmax_i32: DevicePtr,
        _out_max_f32: DevicePtr,
        _out_lse_f32: DevicePtr,
        _rows: usize,
        _cols: usize,
        _vocab_offset: usize,
    ) -> Result<()> {
        Err(EngineError::Unimplemented(
            "Exl3Kernels::bf16_add_row_reduce_lse",
        ))
    }

    /// Final-layer mHC collapse (`hc_head_{fn,scale,base}`) before final `rms_norm` & `lm_head`.
    #[allow(clippy::too_many_arguments)]
    fn mhc_head_collapse(
        &self,
        _stream: CudaStream,
        _residual_bf16: DevicePtr,
        _hc_head_fn_f32: DevicePtr,
        _hc_head_scale_f32: DevicePtr,
        _hc_head_base_f32: DevicePtr,
        _out_bf16: DevicePtr,
        _rows: usize,
        _hidden: usize,
        _hc_mult: usize,
        _rms_eps: f32,
        _hc_eps: f32,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("Exl3Kernels::mhc_head_collapse"))
    }
    /// V4 Flash (`0731`) dense linear (`fmt=0` FP8-128, `fmt=1` `e2m3rel32`).
    #[allow(clippy::too_many_arguments)]
    fn wfmt_dense_linear(
        &self,
        _stream: CudaStream,
        _fmt: i32,
        _weight_ptr: DevicePtr,
        _shift_ptr: DevicePtr,
        _marlin_scales_ptr: DevicePtr,
        _raw_e8m0_ptr: DevicePtr,
        _x_bf16: DevicePtr,
        _y_bf16: DevicePtr,
        _m: usize,
        _n: usize,
        _k: usize,
        _scratch_ptr: DevicePtr,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("Exl3Kernels::wfmt_dense_linear"))
    }

    /// V4 Flash (`0731`) batched `wo_a` FP8 block-128x128 projection.
    #[allow(clippy::too_many_arguments)]
    fn fp8_block128_batched_linear(
        &self,
        _stream: CudaStream,
        _wgemm_fp8_ptr: DevicePtr,
        _raw_fp8_ptr: DevicePtr,
        _marlin_scales_ptr: DevicePtr,
        _raw_e8m0_ptr: DevicePtr,
        _x_bf16: DevicePtr,
        _y_bf16: DevicePtr,
        _m: usize,
        _groups: usize,
        _n_per_group: usize,
        _k: usize,
        _scratch_ptr: DevicePtr,
    ) -> Result<()> {
        Err(EngineError::Unimplemented(
            "Exl3Kernels::fp8_block128_batched_linear",
        ))
    }

    /// V4 Flash (`0731`) batched `wo_a` `wfmt` projection (`fmt=1` e2m3rel32, `fmt=3` e2m2rel32, `fmt=2` e2m1rel32).
    #[allow(clippy::too_many_arguments)]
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
        if fmt == 1 {
            return self.wfmt_batched_linear(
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
            );
        }
        Err(EngineError::Unimplemented(
            "Exl3Kernels::wfmt_batched_linear_fmt",
        ))
    }

    /// V4 Flash (`0731`) batched `wo_a` `e2m3rel32` (`6.25 bpw`) projection.
    #[allow(clippy::too_many_arguments)]
    fn wfmt_batched_linear(
        &self,
        _stream: CudaStream,
        _wgemm_codes_ptr: DevicePtr,
        _wgemm_shifts_ptr: DevicePtr,
        _marlin_scales_ptr: DevicePtr,
        _raw_e8m0_ptr: DevicePtr,
        _x_bf16: DevicePtr,
        _y_bf16: DevicePtr,
        _m: usize,
        _groups: usize,
        _n_per_group: usize,
        _k: usize,
        _scratch_ptr: DevicePtr,
    ) -> Result<()> {
        Err(EngineError::Unimplemented(
            "Exl3Kernels::wfmt_batched_linear",
        ))
    }

    /// V4 Flash (`0731`) hash MoE router.
    #[allow(clippy::too_many_arguments)]
    fn router_hash_gather(
        &self,
        _stream: CudaStream,
        _x_bf16: DevicePtr,
        _gate_w_bf16: DevicePtr,
        _input_ids_i64: DevicePtr,
        _tid2eid_i32: DevicePtr,
        _rows: usize,
        _hidden: usize,
        _vocab_size: usize,
        _num_experts: usize,
        _top_k: usize,
        _routed_scaling_factor: f32,
        _out_ids_i32: DevicePtr,
        _out_weights_f32: DevicePtr,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("Exl3Kernels::router_hash_gather"))
    }

    /// Standalone clamped SwiGLU: `gate_up [rows, 2*inter]` bf16 -> `out [rows, inter]` bf16.
    fn swiglu_clamp(
        &self,
        _stream: CudaStream,
        _gate_up_bf16: DevicePtr,
        _out_bf16: DevicePtr,
        _rows: usize,
        _inter: usize,
        _limit: f32,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("Exl3Kernels::swiglu_clamp"))
    }

    /// Unshifted mHC stream collapse + RMSNorm: `layer_input = rms_norm(pre @ residual, norm_w)`.
    #[allow(clippy::too_many_arguments)]
    fn mhc_collapse_norm(
        &self,
        _stream: CudaStream,
        _residual_bf16: DevicePtr,
        _pre_f32: DevicePtr,
        _norm_w_bf16: DevicePtr,
        _layer_input_bf16: DevicePtr,
        _rows: usize,
        _hidden: usize,
        _hc_mult: usize,
        _eps: f32,
    ) -> Result<()> {
        Err(EngineError::Unimplemented("Exl3Kernels::mhc_collapse_norm"))
    }
}

pub fn stub_unimplemented() -> EngineError {
    EngineError::Unimplemented("dsv4-exl3")
}

/// Default DeepSeek-V4-Flash image sentinel start token ID (`image_token_id..image_token_id+5`).
pub const DEFAULT_IMAGE_SENTINEL_LO: i64 = 129_264;

/// Static CUDA-graph-safe scratch arenas & `sm_121a` kernel runner implementing `Exl3Kernels`.
pub type Exl3Backend = CudaExl3Kernels;

#[derive(Debug)]
pub struct CudaExl3Kernels {
    sm_count: usize,
    max_hidden: usize,
    max_inter_local: usize,
    image_sentinel_lo: i64,
    // Dense k-split / L2-tiled dequant workspace & self-resetting atomic counters
    dense_ws: DeviceBuffer,
    dense_ws_floats: usize,
    dense_ctr: DeviceBuffer,
    #[allow(dead_code)]
    dense_ctr_ints: usize,
    // Routed MoE scratch (decode + prefill chunks, self-resetting `ctr`)
    moe_hs: DeviceBuffer,
    moe_act: DeviceBuffer,
    moe_ys: DeviceBuffer,
    moe_rt: DeviceBuffer,
    moe_ctr: DeviceBuffer,
    // Router fused top-k workspace & self-resetting counter
    router_ws: DeviceBuffer,
    router_ws_floats: usize,
    router_ctr: DeviceBuffer,
    // Small-N BF16 split-K workspace & self-resetting counters (separate from router_ws)
    bf16_ws: DeviceBuffer,
    bf16_ws_floats: usize,
    bf16_ctr: DeviceBuffer,
    bf16_ctr_ints: usize,
    // mHC post+collapse+norm partial sum-of-squares & self-resetting per-token counter
    mhc_part: DeviceBuffer,
    mhc_ctr: DeviceBuffer,
    // Dedicated mHC split-K mixes workspace & counter (safe for concurrent GreenCtx side-stream overlap)
    mhc_mix_part: DeviceBuffer,
    mhc_mix_ctr: DeviceBuffer,
    // Pre-initialized cuBLAS handle + preallocated 32 MiB workspace (100% CUDA-graph safe, CUBLAS_COMPUTE_32F only)
    cublas_handle: u64,
    _cublas_ws: DeviceBuffer,
}

impl Drop for CudaExl3Kernels {
    fn drop(&mut self) {
        if self.cublas_handle != 0 {
            unsafe {
                let _ = ffi::dsv4_exl3_cublas_destroy(self.cublas_handle);
            }
            self.cublas_handle = 0;
        }
    }
}

impl CudaExl3Kernels {
    /// Allocates static scratch arenas for a model with `max_hidden` and `max_inter_local`
    /// (zero runtime allocations during decode or CUDA graph capture/replay).
    pub fn new(device: i32, max_hidden: usize, max_inter_local: usize) -> Result<Self> {
        Self::with_workspace(
            device,
            max_hidden,
            max_inter_local,
            (5 * 32 * max_hidden.max(16_384)).max(4 * 1024 * 1024),
            DEFAULT_IMAGE_SENTINEL_LO,
        )
    }

    /// Computes the dense/shared scratch float capacity required for both decode k-split `lm_head`
    /// (`5 * 32 * ceil(vocab_size / tp)`) and single-pass prefill shared-expert / L2-tiled dense
    /// projections (capped at the 2048-row MoE prefill sub-chunk limit).
    pub fn dense_workspace_floats(
        hidden_size: usize,
        inter_local: usize,
        vocab_size: usize,
        max_rows: usize,
        tp_size: usize,
    ) -> usize {
        let tp = tp_size.max(1);
        let lm_head_n = vocab_size.div_ceil(tp);
        let decode_ksplit_floats = 5usize.saturating_mul(32).saturating_mul(lm_head_n);

        // Mirrors `shared_expert_cublas_ws_bytes(H, I, m_chunk)` in `csrc/exl3_moe.cu`
        // (`MAX_PREFILL_YACC_ROWS = 2048`).
        let prefill_rows = max_rows.clamp(32, 2048);
        let w_b = align256(hidden_size.saturating_mul(inter_local).saturating_mul(2));
        let x_b = align256(prefill_rows.saturating_mul(hidden_size).saturating_mul(2));
        let a_b = align256(prefill_rows.saturating_mul(inter_local).saturating_mul(2));
        let z_b = align256(prefill_rows.saturating_mul(inter_local).saturating_mul(4));
        let ytmp_b = align256(prefill_rows.saturating_mul(hidden_size).saturating_mul(4));
        let p1 = w_b.saturating_add(x_b).saturating_add(z_b.saturating_mul(2));
        let p2 = w_b.saturating_add(a_b).saturating_add(ytmp_b);
        let prefill_floats = p1.max(p2).div_ceil(std::mem::size_of::<f32>());

        decode_ksplit_floats
            .max(prefill_floats)
            .max(4 * 1024 * 1024)
    }

    /// Preallocates scratch arenas sized directly from explicit model dimensions and TP degree.
    pub fn for_model_dims(
        device: i32,
        hidden_size: usize,
        moe_intermediate_size: usize,
        vocab_size: usize,
        max_rows: usize,
        tp_size: usize,
        image_sentinel_lo: i64,
    ) -> Result<Self> {
        let (inter_local, dense_ws_floats) = resolve_model_workspace(
            hidden_size,
            moe_intermediate_size,
            vocab_size,
            max_rows,
            tp_size,
        )?;
        Self::with_workspace(
            device,
            hidden_size,
            inter_local,
            dense_ws_floats,
            image_sentinel_lo,
        )
    }

    /// Preallocates scratch arenas derived from `ModelConfig` (`hidden_size`,
    /// `moe_intermediate_size`, `vocab_size`, `image_token_id`) for the requested `max_rows`
    /// prefill chunk size and tensor-parallel world size `tp_size`.
    pub fn for_model_config(
        device: i32,
        cfg: &ModelConfig,
        max_rows: usize,
        tp_size: usize,
    ) -> Result<Self> {
        Self::for_model_dims(
            device,
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            cfg.vocab_size,
            max_rows,
            tp_size,
            cfg.image_token_id,
        )
    }

    /// Preallocates full DeepSeek-V4-Flash scratch arenas sized for `lm_head` (`129280 / tp_size`),
    /// `hidden = 5120`, and `inter_local = 2304 / tp_size`.
    pub fn for_dsv4_flash(device: i32, tp_size: usize) -> Result<Self> {
        Self::for_model_dims(
            device,
            5120,
            2304,
            129_280,
            2048,
            tp_size,
            DEFAULT_IMAGE_SENTINEL_LO,
        )
    }

    /// Allocates scratch arenas with explicit dense k-split float capacity and image sentinel ID.
    pub fn with_workspace(
        device: i32,
        max_hidden: usize,
        max_inter_local: usize,
        dense_ws_floats: usize,
        image_sentinel_lo: i64,
    ) -> Result<Self> {
        if max_hidden == 0
            || max_hidden % 128 != 0
            || max_inter_local == 0
            || max_inter_local % 128 != 0
        {
            return Err(EngineError::Config {
                field: "CudaExl3Kernels".to_owned(),
                reason: format!(
                    "max_hidden ({max_hidden}) and max_inter_local ({max_inter_local}) must be positive multiples of 128"
                ),
            });
        }
        dsv4_cuda::set_device(device)?;
        // Configure CUDA kernel attributes (100 KB SMEM carveout + max dynamic SMEM) at most once
        // per device so concurrent `CudaExl3Kernels` construction never calls `cudaFuncSetAttribute`
        // while another thread is inside CUDA graph capture.
        static KERNELS_INIT_MASK: std::sync::Mutex<u64> = std::sync::Mutex::new(0);
        {
            let bit = 1u64 << ((device as u32) & 63);
            let mut mask = KERNELS_INIT_MASK.lock().unwrap_or_else(|e| e.into_inner());
            if (*mask & bit) == 0 {
                unsafe {
                    ffi::dsv4_exl3_moe_init_kernels();
                    ffi::dsv4_exl3_ops_init_kernels();
                    ffi::dsv4_exl3_wfmt_init_kernels();
                }
                *mask |= bit;
            }
        }
        let sms = sm_count(device)?;

        let dense_ctr_ints = 65_536usize;
        let dense_ws = DeviceBuffer::alloc(dense_ws_floats * std::mem::size_of::<f32>())?;
        let dense_ctr = DeviceBuffer::alloc_zeroed(dense_ctr_ints * std::mem::size_of::<i32>())?;

        let (mut n_hs, mut n_act, mut n_ys, mut n_rt, mut n_ctr) = (0, 0, 0, 0, 0);
        unsafe {
            ffi::dsv4_exl3_moe_scratch_elems(
                max_hidden as i32,
                max_inter_local as i32,
                &mut n_hs,
                &mut n_act,
                &mut n_ys,
                &mut n_rt,
                &mut n_ctr,
            );
        }
        let moe_hs = DeviceBuffer::alloc(n_hs * 2)?;
        let moe_act = DeviceBuffer::alloc(n_act * 2)?;
        let moe_ys = DeviceBuffer::alloc(n_ys * 4)?;
        let moe_rt = DeviceBuffer::alloc_zeroed(n_rt * 4)?;
        let moe_ctr = DeviceBuffer::alloc_zeroed(n_ctr * 4)?;

        let router_ws_floats = 2048 * 512usize;
        let router_ws = DeviceBuffer::alloc(router_ws_floats * 4)?;
        let router_ctr = DeviceBuffer::alloc_zeroed(4)?;

        let bf16_ws_floats = 16 * 32 * 256usize;
        let bf16_ws = DeviceBuffer::alloc(bf16_ws_floats * 4)?;
        let bf16_ctr_ints = 4096usize;
        let bf16_ctr = DeviceBuffer::alloc_zeroed(bf16_ctr_ints * 4)?;

        let mhc_part = DeviceBuffer::alloc(256 * 64 * 4)?;
        let mhc_ctr = DeviceBuffer::alloc_zeroed(256 * 4)?;

        let mhc_mix_part = DeviceBuffer::alloc(32 * 32 * 25 * 4)?;
        let mhc_mix_ctr = DeviceBuffer::alloc_zeroed(4)?;

        let cublas_ws_bytes = 32 * 1024 * 1024usize;
        let cublas_ws = DeviceBuffer::alloc(cublas_ws_bytes)?;
        let mut cublas_handle = 0u64;
        let cb_code = unsafe {
            ffi::dsv4_exl3_cublas_create(
                &mut cublas_handle,
                cublas_ws.as_ptr().0,
                cublas_ws_bytes,
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_cublas_create", cb_code)?;

        Ok(Self {
            sm_count: sms,
            max_hidden,
            max_inter_local,
            image_sentinel_lo,
            dense_ws,
            dense_ws_floats,
            dense_ctr,
            dense_ctr_ints,
            moe_hs,
            moe_act,
            moe_ys,
            moe_rt,
            moe_ctr,
            router_ws,
            router_ws_floats,
            router_ctr,
            bf16_ws,
            bf16_ws_floats,
            bf16_ctr,
            bf16_ctr_ints,
            mhc_part,
            mhc_ctr,
            mhc_mix_part,
            mhc_mix_ctr,
            cublas_handle,
            _cublas_ws: cublas_ws,
        })
    }

    pub fn set_image_sentinel_lo(&mut self, sentinel_lo: i64) {
        self.image_sentinel_lo = sentinel_lo;
    }

    fn moe_scratch_desc(&self) -> ffi::MoeScratchDesc {
        ffi::MoeScratchDesc {
            hs: self.moe_hs.as_ptr().0,
            act: self.moe_act.as_ptr().0,
            ys: self.moe_ys.as_ptr().0,
            rt: self.moe_rt.as_ptr().0,
            ctr: self.moe_ctr.as_ptr().0,
        }
    }

    /// Standalone single-launch `moe_prep` (fp16 cast, `perm[ids]`, padding mask, opt-in `union_top5`, `rw16`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_prep(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        expert_ids_i32: DevicePtr,
        expert_weights_f32: DevicePtr,
        perm_i64: DevicePtr,
        padding_mask_u8: DevicePtr,
        rows: usize,
        hidden: usize,
        topk: usize,
        num_experts: usize,
        union_top5: bool,
        out_x16: DevicePtr,
        out_sel_i32: DevicePtr,
        out_rw16: DevicePtr,
    ) -> Result<()> {
        let code = unsafe {
            ffi::dsv4_exl3_moe_prep_launch(
                x_bf16.0,
                hidden as i32,
                expert_ids_i32.0,
                topk as i32,
                expert_weights_f32.0,
                topk as i32,
                perm_i64.0,
                padding_mask_u8.0,
                rows as i32,
                hidden as i32,
                topk as i32,
                num_experts as i32,
                i32::from(union_top5),
                out_x16.0,
                out_sel_i32.0,
                out_rw16.0,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_moe_prep_launch", code)
    }

    /// Full-control routed MoE entry point supporting explicit logical->physical `perm` override
    /// (falls back to `bank.perm` when `DevicePtr::NULL`), opt-in `union_top5` (`ua2`), opt-in
    /// `wide_down_tile`, and `WidthSets` bitmasks (`k_gu_mask`, `k_d_mask`; pass `0` for any K in `2..=6`).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_prep_and_grouped_pipe_full(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        expert_ids: DevicePtr,
        expert_weights: DevicePtr,
        perm_i64: DevicePtr,
        padding_mask: DevicePtr,
        bank: &MoeBankView,
        out_bf16: DevicePtr,
        rows: usize,
        topk: usize,
        swiglu_limit: f32,
        wide_down_tile: bool,
        union_top5: bool,
        k_gu_mask: u32,
        k_d_mask: u32,
    ) -> Result<()> {
        self.moe_prep_and_grouped_pipe_with_prefill_mode(
            stream,
            x_bf16,
            expert_ids,
            expert_weights,
            perm_i64,
            padding_mask,
            bank,
            out_bf16,
            rows,
            topk,
            swiglu_limit,
            wide_down_tile,
            union_top5,
            k_gu_mask,
            k_d_mask,
            MoePrefillMode::Auto,
        )
    }

    /// Query `[num_regs, local_bytes, static_smem, dyn_smem, active_ctas_per_sm]` for prefill MoE
    /// kernels (`set_idx` in `0..=3`, `variant`: `0=prefill_gu`, `1=prefill_down`,
    /// `2=prefill_down_band`, `3=prefill_tc_down`, `4=prefill_tc_down_band`, `obi` in `{1, 2}`).
    pub fn moe_prefill_query_occupancy(
        set_idx: usize,
        variant: usize,
        obi: usize,
    ) -> Result<[i32; 5]> {
        let mut out = [0i32; 5];
        let code = unsafe {
            ffi::dsv4_exl3_moe_prefill_query_occupancy(
                set_idx as i32,
                variant as i32,
                obi as i32,
                out.as_mut_ptr(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_moe_prefill_query_occupancy", code)?;
        Ok(out)
    }

    /// Routed MoE entry point with explicit prefill mode override.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_prep_and_grouped_pipe_with_prefill_mode(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        expert_ids: DevicePtr,
        expert_weights: DevicePtr,
        perm_i64: DevicePtr,
        padding_mask: DevicePtr,
        bank: &MoeBankView,
        out_bf16: DevicePtr,
        rows: usize,
        topk: usize,
        swiglu_limit: f32,
        wide_down_tile: bool,
        union_top5: bool,
        k_gu_mask: u32,
        k_d_mask: u32,
        prefill_mode: MoePrefillMode,
    ) -> Result<()> {
        self.moe_prep_and_grouped_pipe_with_codebook(
            stream,
            x_bf16,
            expert_ids,
            expert_weights,
            perm_i64,
            padding_mask,
            bank,
            out_bf16,
            rows,
            topk,
            swiglu_limit,
            wide_down_tile,
            union_top5,
            k_gu_mask,
            k_d_mask,
            prefill_mode,
            Codebook::Mul1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_prep_and_grouped_pipe_with_codebook(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        expert_ids: DevicePtr,
        expert_weights: DevicePtr,
        perm_i64: DevicePtr,
        padding_mask: DevicePtr,
        bank: &MoeBankView,
        out_bf16: DevicePtr,
        rows: usize,
        topk: usize,
        swiglu_limit: f32,
        wide_down_tile: bool,
        union_top5: bool,
        k_gu_mask: u32,
        k_d_mask: u32,
        prefill_mode: MoePrefillMode,
        codebook: Codebook,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if bank.hidden > self.max_hidden || bank.inter_local > self.max_inter_local {
            return Err(EngineError::Capacity(format!(
                "MoE bank ({}, {}) exceeds CudaExl3Kernels scratch ({}, {})",
                bank.hidden, bank.inter_local, self.max_hidden, self.max_inter_local
            )));
        }

        let effective_perm = if perm_i64.is_null() { bank.perm } else { perm_i64 };

        let desc = ffi::MoeBankDesc {
            w13_trellis: bank.w13_trellis.0,
            w2_trellis: bank.w2_trellis.0,
            off1: bank.off1.0,
            off3: bank.off3.0,
            off2: bank.off2.0,
            k_gu: bank.k_gu.0,
            k_d: bank.k_d.0,
            gu_suh: bank.gu_suh.0,
            gu_svh: bank.gu_svh.0,
            d_suh: bank.d_suh.0,
            d_svh: bank.d_svh.0,
            num_experts: bank.num_experts as i32,
            hidden: bank.hidden as i32,
            inter_local: bank.inter_local as i32,
            has_shared_slot: i32::from(bank.has_shared_slot),
            k_gu_mask,
            k_d_mask,
            codebook: codebook.kernel_id(),
        };

        let sc = self.moe_scratch_desc();
        let code = unsafe {
            ffi::dsv4_exl3_moe_grouped_pipe_run_modes(
                &desc,
                &sc,
                x_bf16.0,
                bank.hidden as i32,
                expert_ids.0,
                topk as i32,
                expert_weights.0,
                topk as i32,
                effective_perm.0,
                padding_mask.0,
                out_bf16.0,
                bank.hidden as i32,
                rows as i32,
                topk as i32,
                swiglu_limit,
                i32::from(wide_down_tile),
                i32::from(union_top5),
                prefill_mode as i32,
                self.dense_ws.as_ptr().0,
                self.dense_ws_floats * std::mem::size_of::<f32>(),
                self.cublas_handle,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_moe_grouped_pipe_run_modes", code)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_prep_and_grouped_pipe_v4_staged(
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
        if rows == 0 {
            return Ok(());
        }
        if bank.hidden > self.max_hidden || bank.inter_local > self.max_inter_local {
            return Err(EngineError::Capacity(format!(
                "MoE bank ({}, {}) exceeds CudaExl3Kernels scratch ({}, {})",
                bank.hidden, bank.inter_local, self.max_hidden, self.max_inter_local
            )));
        }
        let desc = ffi::MoeBankDesc {
            w13_trellis: bank.w13_trellis.0,
            w2_trellis: bank.w2_trellis.0,
            off1: bank.off1.0,
            off3: bank.off3.0,
            off2: bank.off2.0,
            k_gu: bank.k_gu.0,
            k_d: bank.k_d.0,
            gu_suh: bank.gu_suh.0,
            gu_svh: bank.gu_svh.0,
            d_suh: bank.d_suh.0,
            d_svh: bank.d_svh.0,
            num_experts: bank.num_experts as i32,
            hidden: bank.hidden as i32,
            inter_local: bank.inter_local as i32,
            has_shared_slot: i32::from(bank.has_shared_slot),
            k_gu_mask: 1u32 << 2,
            k_d_mask: 1u32 << 2,
            codebook: codebook.kernel_id(),
        };
        let sc = self.moe_scratch_desc();
        let code = unsafe {
            ffi::dsv4_exl3_moe_grouped_pipe_run_v4_staged(
                &desc,
                &sc,
                x_bf16.0,
                bank.hidden as i32,
                expert_ids.0,
                topk as i32,
                expert_weights.0,
                topk as i32,
                bank.perm.0,
                padding_mask.0,
                out_bf16.0,
                bank.hidden as i32,
                add_in_bf16.0,
                rows as i32,
                topk as i32,
                swiglu_limit,
                i32::from(wide_down_tile),
                union_mode,
                decode_stage,
                self.dense_ws.as_ptr().0,
                self.dense_ws_floats * std::mem::size_of::<f32>(),
                self.cublas_handle,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_moe_grouped_pipe_run_v4_staged", code)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_prep_and_grouped_pipe_v4(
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
        if rows == 0 {
            return Ok(());
        }
        if bank.hidden > self.max_hidden || bank.inter_local > self.max_inter_local {
            return Err(EngineError::Capacity(format!(
                "MoE bank ({}, {}) exceeds CudaExl3Kernels scratch ({}, {})",
                bank.hidden, bank.inter_local, self.max_hidden, self.max_inter_local
            )));
        }
        let desc = ffi::MoeBankDesc {
            w13_trellis: bank.w13_trellis.0,
            w2_trellis: bank.w2_trellis.0,
            off1: bank.off1.0,
            off3: bank.off3.0,
            off2: bank.off2.0,
            k_gu: bank.k_gu.0,
            k_d: bank.k_d.0,
            gu_suh: bank.gu_suh.0,
            gu_svh: bank.gu_svh.0,
            d_suh: bank.d_suh.0,
            d_svh: bank.d_svh.0,
            num_experts: bank.num_experts as i32,
            hidden: bank.hidden as i32,
            inter_local: bank.inter_local as i32,
            has_shared_slot: i32::from(bank.has_shared_slot),
            k_gu_mask: 1u32 << 2,
            k_d_mask: 1u32 << 2,
            codebook: codebook.kernel_id(),
        };
        let sc = self.moe_scratch_desc();
        let code = unsafe {
            ffi::dsv4_exl3_moe_grouped_pipe_run_v4(
                &desc,
                &sc,
                x_bf16.0,
                bank.hidden as i32,
                expert_ids.0,
                topk as i32,
                expert_weights.0,
                topk as i32,
                bank.perm.0,
                padding_mask.0,
                out_bf16.0,
                bank.hidden as i32,
                add_in_bf16.0,
                rows as i32,
                topk as i32,
                swiglu_limit,
                i32::from(wide_down_tile),
                union_mode,
                self.dense_ws.as_ptr().0,
                self.dense_ws_floats * std::mem::size_of::<f32>(),
                self.cublas_handle,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_moe_grouped_pipe_run_v4", code)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn moe_decode_stage(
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
        if rows == 0 {
            return Ok(());
        }
        if bank.hidden > self.max_hidden || bank.inter_local > self.max_inter_local {
            return Err(EngineError::Capacity(format!(
                "MoE bank ({}, {}) exceeds CudaExl3Kernels scratch ({}, {})",
                bank.hidden, bank.inter_local, self.max_hidden, self.max_inter_local
            )));
        }
        let desc = ffi::MoeBankDesc {
            w13_trellis: bank.w13_trellis.0,
            w2_trellis: bank.w2_trellis.0,
            off1: bank.off1.0,
            off3: bank.off3.0,
            off2: bank.off2.0,
            k_gu: bank.k_gu.0,
            k_d: bank.k_d.0,
            gu_suh: bank.gu_suh.0,
            gu_svh: bank.gu_svh.0,
            d_suh: bank.d_suh.0,
            d_svh: bank.d_svh.0,
            num_experts: bank.num_experts as i32,
            hidden: bank.hidden as i32,
            inter_local: bank.inter_local as i32,
            has_shared_slot: i32::from(bank.has_shared_slot),
            k_gu_mask: 1u32 << 2,
            k_d_mask: 1u32 << 2,
            codebook: codebook.kernel_id(),
        };
        let sc = self.moe_scratch_desc();
        let code = unsafe {
            ffi::dsv4_exl3_moe_decode_stage(
                &desc,
                &sc,
                x_bf16.0,
                bank.hidden as i32,
                expert_ids.0,
                topk as i32,
                expert_weights.0,
                topk as i32,
                bank.perm.0,
                padding_mask.0,
                out_bf16.0,
                bank.hidden as i32,
                rows as i32,
                topk as i32,
                swiglu_limit,
                i32::from(wide_down_tile),
                i32::from(union_top5),
                decode_stage,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_moe_decode_stage", code)
    }

    /// V4 Flash (`0731`) dense `wfmt` linear projection (`Y[M, N] = X[M, K] . W[N, K]^T`):
    /// - `fmt == 0`: Block-128x128 FP8 (`F8_E4M3` + `F8_E8M0`)
    /// - `fmt == 1`: `e2m3rel32` 6-bit codes + shifts + scales
    /// Dispatches `wgemm` (`M <= 8`), `wgemm_mrow` (`M = 9..48`), or L2-tiled dequant + `cublasGemmEx` (`M > 48`).
    #[allow(clippy::too_many_arguments)]
    pub fn wfmt_dense_linear(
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
        if m == 0 {
            return Ok(());
        }
        let (eff_scratch, eff_bytes) = if scratch_ptr.is_null() {
            (
                self.dense_ws.as_ptr().0,
                self.dense_ws_floats * std::mem::size_of::<f32>(),
            )
        } else {
            (scratch_ptr.0, 14 * 1024 * 1024)
        };
        let code = unsafe {
            ffi::dsv4_exl3_wfmt_dense_linear(
                fmt,
                weight_ptr.0,
                shift_ptr.0,
                marlin_scales_ptr.0,
                raw_e8m0_ptr.0,
                x_bf16.0,
                y_bf16.0,
                m as i32,
                n as i32,
                k as i32,
                eff_scratch,
                eff_bytes,
                self.dense_ctr.as_ptr().0,
                self.cublas_handle,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_wfmt_dense_linear", code)
    }

    /// V4 Flash (`0731`) batched `wo_a` FP8 block-128x128 projection:
    /// `x [M, groups, K]` bf16 x `w [groups, N_per_group, K]` -> `y [M, groups, N_per_group]` bf16.
    #[allow(clippy::too_many_arguments)]
    pub fn fp8_block128_batched_linear(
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
        if m == 0 {
            return Ok(());
        }
        let (eff_scratch, eff_bytes) = if scratch_ptr.is_null() {
            (
                self.dense_ws.as_ptr().0,
                self.dense_ws_floats * std::mem::size_of::<f32>(),
            )
        } else {
            (scratch_ptr.0, 14 * 1024 * 1024)
        };
        let code = unsafe {
            ffi::dsv4_exl3_fp8_block128_batched_linear(
                wgemm_fp8_ptr.0,
                raw_fp8_ptr.0,
                marlin_scales_ptr.0,
                raw_e8m0_ptr.0,
                x_bf16.0,
                y_bf16.0,
                m as i32,
                groups as i32,
                n_per_group as i32,
                k as i32,
                eff_scratch,
                eff_bytes,
                self.dense_ctr.as_ptr().0,
                self.cublas_handle,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_fp8_block128_batched_linear", code)
    }

    /// V4 Flash (`0731`) batched `wo_a` `wfmt` projection (`fmt=1` e2m3rel32, `fmt=3` e2m2rel32, `fmt=2` e2m1rel32).
    #[allow(clippy::too_many_arguments)]
    pub fn wfmt_batched_linear_fmt(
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
        if m == 0 {
            return Ok(());
        }
        let (eff_scratch, eff_bytes) = if scratch_ptr.is_null() {
            (
                self.dense_ws.as_ptr().0,
                self.dense_ws_floats * std::mem::size_of::<f32>(),
            )
        } else {
            (scratch_ptr.0, 14 * 1024 * 1024)
        };
        let code = unsafe {
            ffi::dsv4_exl3_wfmt_batched_linear_fmt(
                fmt,
                wgemm_codes_ptr.0,
                wgemm_shifts_ptr.0,
                marlin_scales_ptr.0,
                raw_e8m0_ptr.0,
                x_bf16.0,
                y_bf16.0,
                m as i32,
                groups as i32,
                n_per_group as i32,
                k as i32,
                eff_scratch,
                eff_bytes,
                self.dense_ctr.as_ptr().0,
                self.cublas_handle,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_wfmt_batched_linear_fmt", code)
    }

    /// V4 Flash (`0731`) batched `wo_a` `e2m3rel32` (`6.25 bpw`) projection.
    #[allow(clippy::too_many_arguments)]
    pub fn wfmt_batched_linear(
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
        if m == 0 {
            return Ok(());
        }
        let (eff_scratch, eff_bytes) = if scratch_ptr.is_null() {
            (
                self.dense_ws.as_ptr().0,
                self.dense_ws_floats * std::mem::size_of::<f32>(),
            )
        } else {
            (scratch_ptr.0, 14 * 1024 * 1024)
        };
        let code = unsafe {
            ffi::dsv4_exl3_wfmt_batched_linear(
                wgemm_codes_ptr.0,
                wgemm_shifts_ptr.0,
                marlin_scales_ptr.0,
                raw_e8m0_ptr.0,
                x_bf16.0,
                y_bf16.0,
                m as i32,
                groups as i32,
                n_per_group as i32,
                k as i32,
                eff_scratch,
                eff_bytes,
                self.dense_ctr.as_ptr().0,
                self.cublas_handle,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_wfmt_batched_linear", code)
    }

    /// DeepSeek-V4 `router_topk` with explicit `sentinel_lo` for `bias_vl` image-sentinel routing.
    #[allow(clippy::too_many_arguments)]
    pub fn router_topk_with_sentinel(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        w_bf16: DevicePtr,
        bias_f32: DevicePtr,
        bias_vl_f32: DevicePtr,
        token_ids: DevicePtr,
        sentinel_lo: i64,
        out_ids: DevicePtr,
        out_weights: DevicePtr,
        rows: usize,
        num_experts: usize,
        hidden: usize,
        topk: usize,
        routed_scaling_factor: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_router_topk_ex(
                x_bf16.0,
                w_bf16.0,
                bias_f32.0,
                bias_vl_f32.0,
                token_ids.0,
                sentinel_lo,
                out_ids.0,
                out_weights.0,
                self.router_ws.as_ptr().0,
                self.router_ws_floats,
                self.router_ctr.as_ptr().0,
                rows as i32,
                num_experts as i32,
                hidden as i32,
                topk as i32,
                routed_scaling_factor,
                self.cublas_handle,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_router_topk_ex", code)
    }

    /// V4 Flash (`0731`) hash MoE router:
    /// Looks up `eid = tid2eid[input_ids[m] * top_k + j]`, computes `logit = dot(x[m], gate_w[eid])` in FP32,
    /// applies `w = sqrt(softplus(logit))`, L1-normalizes across `j in 0..top_k`, and scales by `routed_scaling_factor`.
    #[allow(clippy::too_many_arguments)]
    pub fn router_hash_gather(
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_router_hash_gather(
                x_bf16.0,
                gate_w_bf16.0,
                input_ids_i64.0,
                tid2eid_i32.0,
                rows as i32,
                hidden as i32,
                vocab_size as i32,
                num_experts as i32,
                top_k as i32,
                routed_scaling_factor,
                out_ids_i32.0,
                out_weights_f32.0,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_router_hash_gather", code)
    }

    /// Query `[num_regs, local_bytes, static_smem, dyn_smem, active_ctas_per_sm]` for production
    /// low-row router kernels (`kind`: `0`=k1 fallback, `1`=k2 `SPLIT_RAW`, `2`=`dsv4_topk_split<6>`,
    /// `3`=`dsv4_topk_split<3>`; `m_rows` in `{8, 16}`).
    pub fn router_query_occupancy(kind: i32, m_rows: usize) -> Result<[i32; 5]> {
        let mut out = [0i32; 5];
        let code = unsafe {
            ffi::dsv4_exl3_router_query_occupancy(kind, m_rows as i32, out.as_mut_ptr())
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_router_query_occupancy", code)?;
        Ok(out)
    }

    /// Batched MXFP8 GEMV/GEMM using the 2D `[32, 32]` block-scaled layout:
    /// `x [rows, groups, k]` bf16 x `w [groups*n, k]` e4m3 + `w_scale [(groups*n)/32, k/32]` e8m0
    /// -> `[rows, groups, n]` bf16.
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_bmm(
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
        self.mxfp8_bmm_with_scale_block(
            stream,
            x_bf16,
            w_fp8,
            w_scale_ue8m0,
            out_bf16,
            rows,
            groups,
            k,
            n,
            32,
        )
    }

    /// Batched MXFP8 GEMV/GEMM with explicit row scale block size (`32` for 2D `[N/32, K/32]`,
    /// or `1` for 1D rowwise `[N, K/32]`).
    #[allow(clippy::too_many_arguments)]
    pub fn mxfp8_bmm_with_scale_block(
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
        scale_row_block: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_mxfp8_bmm_ex(
                x_bf16.0,
                (groups * k) as i32,
                k as i32,
                w_fp8.0,
                w_scale_ue8m0.0,
                out_bf16.0,
                (groups * n) as i32,
                n as i32,
                rows as i32,
                groups as i32,
                k as i32,
                n as i32,
                scale_row_block as i32,
                self.dense_ws.as_ptr().0,
                self.dense_ws_floats * std::mem::size_of::<f32>(),
                self.cublas_handle,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_mxfp8_bmm_ex", code)
    }

    /// Exact mHC mix projection + 20-iter Sinkhorn-Knopp (`hc_post_alpha=2.0`, `hc_eps=1e-6`).
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_compute_mixes(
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_mhc_compute_mixes_fast(
                residual_bf16.0,
                hc_fn_f32.0,
                hc_scale_f32.0,
                hc_base_f32.0,
                out_pre_f32.0,
                out_post_f32.0,
                out_comb_f32.0,
                self.mhc_mix_part.as_ptr().0,
                self.mhc_mix_ctr.as_ptr().0,
                rows as i32,
                hidden as i32,
                hc_mult as i32,
                rms_eps,
                hc_eps,
                hc_post_alpha,
                sinkhorn_iters as i32,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_mhc_compute_mixes_fast", code)
    }

    /// BF16 `hc_fn` mHC mix projection + 20-iter Sinkhorn-Knopp (`-50%` `hc_fn` DRAM reads).
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_compute_mixes_bf16(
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_mhc_compute_mixes_bf16(
                residual_bf16.0,
                hc_fn_bf16.0,
                hc_scale_f32.0,
                hc_base_f32.0,
                out_pre_f32.0,
                out_post_f32.0,
                out_comb_f32.0,
                self.mhc_mix_part.as_ptr().0,
                self.mhc_mix_ctr.as_ptr().0,
                rows as i32,
                hidden as i32,
                hc_mult as i32,
                rms_eps,
                hc_eps,
                hc_post_alpha,
                sinkhorn_iters as i32,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_mhc_compute_mixes_bf16", code)
    }

    /// Staged BF16 `hc_fn` mHC mixes (`stage=0`: full, `stage=1`: `H_pre` only, `stage=2`: `H_post+H_res`+Sinkhorn).
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_compute_mixes_bf16_stage(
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_mhc_compute_mixes_bf16_stage(
                stage,
                residual_bf16.0,
                hc_fn_bf16.0,
                hc_scale_f32.0,
                hc_base_f32.0,
                out_pre_f32.0,
                out_post_f32.0,
                out_comb_f32.0,
                self.mhc_mix_part.as_ptr().0,
                self.mhc_mix_ctr.as_ptr().0,
                rows as i32,
                hidden as i32,
                hc_mult as i32,
                rms_eps,
                hc_eps,
                hc_post_alpha,
                sinkhorn_iters as i32,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_mhc_compute_mixes_bf16_stage", code)
    }

    /// Staged per-row FP8 E4M3 `hc_fn` mHC mixes (`stage=0`: full, `stage=1`: `H_pre` only, `stage=2`: `H_post+H_res`+Sinkhorn).
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_compute_mixes_fp8_stage(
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_mhc_compute_mixes_fp8_stage(
                stage,
                residual_bf16.0,
                hc_fn_fp8.0,
                hc_fn_scale_f32.0,
                hc_scale_f32.0,
                hc_base_f32.0,
                out_pre_f32.0,
                out_post_f32.0,
                out_comb_f32.0,
                self.mhc_mix_part.as_ptr().0,
                self.mhc_mix_ctr.as_ptr().0,
                rows as i32,
                hidden as i32,
                hc_mult as i32,
                rms_eps,
                hc_eps,
                hc_post_alpha,
                sinkhorn_iters as i32,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_mhc_compute_mixes_fp8_stage", code)
    }

    /// Fused prefill mHC boundary (`mhc_post_collapse_norm` + next sublayer's `mhc_compute_mixes`)
    /// eliminating the `[rows, 4, hidden]` DRAM re-read of `residual_out` (`335.5 MB` at `T=8192`).
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_post_collapse_norm_and_mixes(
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_mhc_post_collapse_norm_and_mixes(
                x_bf16.0,
                residual_bf16.0,
                comb.0,
                post.0,
                pre.0,
                norm_w.0,
                residual_out.0,
                layer_input.0,
                hc_fn_f32.0,
                hc_scale_f32.0,
                hc_base_f32.0,
                out_pre_f32.0,
                out_post_f32.0,
                out_comb_f32.0,
                self.mhc_part.as_ptr().0,
                self.mhc_ctr.as_ptr().0,
                self.mhc_mix_part.as_ptr().0,
                self.mhc_mix_ctr.as_ptr().0,
                rows as i32,
                hidden as i32,
                hc_mult as i32,
                rms_eps,
                hc_eps,
                hc_post_alpha,
                sinkhorn_iters as i32,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_mhc_post_collapse_norm_and_mixes", code)
    }

    /// Half-width TP=2 partial mHC mix projection (`[rows, MHC_TP2_PART_STRIDE]` FP32).
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_compute_mixes_tp2_part(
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_mhc_compute_mixes_tp2_part(
                residual_bf16.0,
                hc_fn_local_f32.0,
                out_part_f32.0,
                self.mhc_mix_part.as_ptr().0,
                self.mhc_mix_ctr.as_ptr().0,
                rows as i32,
                hidden as i32,
                hc_mult as i32,
                tp_rank as i32,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_mhc_compute_mixes_tp2_part", code)
    }

    /// Standalone 16-lane warp-parallel Sinkhorn-Knopp finalize for `hc == 4` from reduced `[rows, 28]` partials.
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_sinkhorn_finalize_hc4(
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_mhc_sinkhorn_finalize_hc4(
                reduced_part_f32.0,
                hc_scale_f32.0,
                hc_base_f32.0,
                out_pre_f32.0,
                out_post_f32.0,
                out_comb_f32.0,
                rows as i32,
                hidden as i32,
                rms_eps,
                hc_eps,
                hc_post_alpha,
                sinkhorn_iters as i32,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_mhc_sinkhorn_finalize_hc4", code)
    }

    /// Fused prefill mHC boundary + half-width TP=2 partial mixes (`[rows, MHC_TP2_PART_STRIDE]` FP32).
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_post_collapse_norm_and_mixes_tp2_part(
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_mhc_post_collapse_norm_and_mixes_tp2_part(
                x_bf16.0,
                residual_bf16.0,
                comb.0,
                post.0,
                pre.0,
                norm_w.0,
                residual_out.0,
                layer_input.0,
                hc_fn_local_f32.0,
                out_part_f32.0,
                self.mhc_part.as_ptr().0,
                self.mhc_ctr.as_ptr().0,
                self.mhc_mix_part.as_ptr().0,
                self.mhc_mix_ctr.as_ptr().0,
                rows as i32,
                hidden as i32,
                hc_mult as i32,
                tp_rank as i32,
                rms_eps,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_mhc_post_collapse_norm_and_mixes_tp2_part", code)
    }

    /// Final-layer mHC collapse (`hc_head_{fn,scale,base}`) before final `rms_norm` & `lm_head`.
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_head_collapse(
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_mhc_head_collapse(
                residual_bf16.0,
                hc_head_fn_f32.0,
                hc_head_scale_f32.0,
                hc_head_base_f32.0,
                out_bf16.0,
                rows as i32,
                hidden as i32,
                hc_mult as i32,
                rms_eps,
                hc_eps,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_mhc_head_collapse", code)
    }

    /// L0 mHC broadcast: replicates `x [rows, hidden]` across `hc_mult` streams `[rows, hc_mult, hidden]`.
    pub fn mhc_broadcast_input(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        residual_bf16: DevicePtr,
        rows: usize,
        hc_mult: usize,
        hidden: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_mhc_broadcast_input(
                x_bf16.0,
                residual_bf16.0,
                rows as i32,
                hc_mult as i32,
                hidden as i32,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_mhc_broadcast_input", code)
    }

    /// Standalone mHC post update (`residual_out[t, o, c] = bf16(post[t, o]*x + sum_i comb[t, i, o]*res[t, i])`).
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_post_update(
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_mhc_post_update(
                x_bf16.0,
                residual_bf16.0,
                comb_f32.0,
                post_f32.0,
                residual_out_bf16.0,
                rows as i32,
                hc_mult as i32,
                hidden as i32,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_mhc_post_update", code)
    }

    /// Fused prefill `mhc_post_update` + FP8 `mhc_compute_mixes`.
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_post_update_and_mixes_fp8(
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_mhc_post_update_and_mixes_fp8(
                x_bf16.0,
                residual_bf16.0,
                comb_f32.0,
                post_f32.0,
                residual_out_bf16.0,
                hc_fn_fp8.0,
                hc_fn_scale_f32.0,
                hc_scale_f32.0,
                hc_base_f32.0,
                out_pre_f32.0,
                out_post_f32.0,
                out_comb_f32.0,
                rows as i32,
                hidden as i32,
                hc_mult as i32,
                rms_eps,
                hc_eps,
                hc_post_alpha,
                sinkhorn_iters as i32,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_mhc_post_update_and_mixes_fp8", code)
    }

    /// BF16 RMSNorm (`eps = 1e-20` for DeepSeek-V4-Flash).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        w_bf16: DevicePtr,
        out_bf16: DevicePtr,
        rows: usize,
        hidden: usize,
        eps: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_rms_norm(
                x_bf16.0,
                w_bf16.0,
                out_bf16.0,
                rows as i32,
                hidden as i32,
                eps,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_rms_norm", code)
    }

    /// Single-launch fused split-pair RMSNorm for grouped `wq_a + wkv` (`packed [rows, packed_stride]`
    /// -> `out0 [rows, d0]` with `w0` and `out1 [rows, d1]` with `w1`).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_split_pair(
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_rms_norm_split_pair(
                packed_bf16.0,
                packed_stride as i32,
                w0_bf16.0,
                out0_bf16.0,
                d0 as i32,
                w1_bf16.0,
                out1_bf16.0,
                d1 as i32,
                rows as i32,
                eps,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_rms_norm_split_pair", code)
    }

    /// Single-launch fused split-pair RMSNorm + unnormed tail extraction (`out2 [rows, d2]`).
    #[allow(clippy::too_many_arguments)]
    pub fn rms_norm_split_pair_tail(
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_rms_norm_split_pair_tail(
                packed_bf16.0,
                packed_stride as i32,
                w0_bf16.0,
                out0_bf16.0,
                d0 as i32,
                w1_bf16.0,
                out1_bf16.0,
                d1 as i32,
                out2_bf16.0,
                d2 as i32,
                rows as i32,
                eps,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_rms_norm_split_pair_tail", code)
    }

    /// BF16 embedding table lookup for `i32` token IDs.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup_i32(
        &self,
        stream: CudaStream,
        token_ids_i32: DevicePtr,
        table_bf16: DevicePtr,
        out_bf16: DevicePtr,
        rows: usize,
        vocab_size: usize,
        hidden: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_embed_lookup(
                token_ids_i32.0,
                0,
                table_bf16.0,
                out_bf16.0,
                rows as i32,
                vocab_size as i32,
                hidden as i32,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_embed_lookup(i32)", code)
    }

    /// BF16 embedding table lookup for `i64` token IDs.
    #[allow(clippy::too_many_arguments)]
    pub fn embed_lookup_i64(
        &self,
        stream: CudaStream,
        token_ids_i64: DevicePtr,
        table_bf16: DevicePtr,
        out_bf16: DevicePtr,
        rows: usize,
        vocab_size: usize,
        hidden: usize,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_embed_lookup(
                token_ids_i64.0,
                1,
                table_bf16.0,
                out_bf16.0,
                rows as i32,
                vocab_size as i32,
                hidden as i32,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_embed_lookup(i64)", code)
    }

    /// Standalone clamped SwiGLU: `gate_up [rows, 2*inter]` bf16 -> `out [rows, inter]` bf16.
    pub fn swiglu_clamp(
        &self,
        stream: CudaStream,
        gate_up_bf16: DevicePtr,
        out_bf16: DevicePtr,
        rows: usize,
        inter: usize,
        limit: f32,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_swiglu_clamp(
                gate_up_bf16.0,
                out_bf16.0,
                rows as i32,
                inter as i32,
                limit,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_swiglu_clamp", code)
    }

    /// In-place elementwise BF16 add: `dst[i] = bf16(dst[i] + src[i])`.
    pub fn bf16_add_inplace(
        &self,
        stream: CudaStream,
        dst_bf16: DevicePtr,
        src_bf16: DevicePtr,
        num_elems: usize,
    ) -> Result<()> {
        if num_elems == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_bf16_add_inplace(dst_bf16.0, src_bf16.0, num_elems, stream.as_raw())
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_bf16_add_inplace", code)
    }

    /// Computes `mean_m(res[r, m, c])` across `hc_mult` mHC streams and packs BF16 into
    /// `dst_concat[r, tap_idx * hidden + c]` for aux hidden taps.
    #[allow(clippy::too_many_arguments)]
    pub fn mhc_stream_mean_pack(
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_mhc_stream_mean_pack(
                res_bf16.0,
                dst_concat_bf16.0,
                rows as i32,
                hc_mult as i32,
                hidden as i32,
                tap_idx as i32,
                num_taps as i32,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_mhc_stream_mean_pack", code)
    }

    /// Single-pass `base + bias` (`bias` may be `DevicePtr::NULL`) -> `(argmax + vocab_offset, max_logit, logsumexp)`.
    #[allow(clippy::too_many_arguments)]
    pub fn bf16_add_row_reduce_lse(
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_bf16_add_row_reduce_lse(
                base_bf16.0,
                bias_bf16.0,
                out_argmax_i32.0,
                out_max_f32.0,
                out_lse_f32.0,
                rows as i32,
                cols as i32,
                vocab_offset as i32,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_bf16_add_row_reduce_lse", code)
    }
}

impl Exl3Kernels for CudaExl3Kernels {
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_mhc_post_collapse_norm(
                x_bf16.0,
                residual_bf16.0,
                comb.0,
                post.0,
                pre.0,
                norm_w.0,
                residual_out.0,
                layer_input.0,
                self.mhc_part.as_ptr().0,
                self.mhc_ctr.as_ptr().0,
                rows as i32,
                hidden as i32,
                eps,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_mhc_post_collapse_norm", code)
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
        self.moe_prep_and_grouped_pipe_full(
            stream,
            x_bf16,
            expert_ids,
            expert_weights,
            bank.perm,
            padding_mask,
            bank,
            out_bf16,
            rows,
            topk,
            swiglu_limit,
            wide_down_tile,
            false,
            0,
            0,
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
        self.moe_prep_and_grouped_pipe_full(
            stream,
            x_bf16,
            expert_ids,
            expert_weights,
            bank.perm,
            padding_mask,
            bank,
            out_bf16,
            rows,
            topk,
            swiglu_limit,
            wide_down_tile,
            union_top5,
            0,
            0,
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
        CudaExl3Kernels::moe_prep_and_grouped_pipe_with_codebook(
            self,
            stream,
            x_bf16,
            expert_ids,
            expert_weights,
            bank.perm,
            padding_mask,
            bank,
            out_bf16,
            rows,
            topk,
            swiglu_limit,
            wide_down_tile,
            union_top5,
            1u32 << 2,
            1u32 << 2,
            MoePrefillMode::Auto,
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
        CudaExl3Kernels::moe_prep_and_grouped_pipe_v4(
            self,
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
        CudaExl3Kernels::moe_prep_and_grouped_pipe_v4_staged(
            self,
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
        CudaExl3Kernels::moe_decode_stage(
            self,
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
        CudaExl3Kernels::wfmt_dense_linear(
            self,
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
        CudaExl3Kernels::fp8_block128_batched_linear(
            self,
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
        CudaExl3Kernels::wfmt_batched_linear_fmt(
            self,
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
        CudaExl3Kernels::wfmt_batched_linear(
            self,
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
        self.router_topk_with_sentinel(
            stream,
            x_bf16,
            w_bf16,
            bias_f32,
            bias_vl_f32,
            token_ids,
            self.image_sentinel_lo,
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_bf16_row_gemv_cublas(
                x_bf16.0,
                w_bf16.0,
                out_ptr.0,
                rows as i32,
                k as i32,
                n as i32,
                i32::from(out_f32),
                self.bf16_ws.as_ptr().0,
                self.bf16_ws_floats,
                self.bf16_ctr.as_ptr().0,
                self.bf16_ctr_ints,
                self.sm_count as i32,
                self.cublas_handle,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_bf16_row_gemv_cublas", code)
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
        if rows == 0 || local_tok_col >= local_vocab {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_bf16_mask_token_rows(
                logits_bf16.0,
                mask_u8.0,
                rows as i32,
                local_vocab as i32,
                local_tok_col as i32,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_bf16_mask_token_rows", code)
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
        CudaExl3Kernels::mxfp8_bmm(
            self,
            stream,
            x_bf16,
            w_fp8,
            w_scale_ue8m0,
            out_bf16,
            rows,
            1,
            k,
            n,
        )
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
        CudaExl3Kernels::mxfp8_bmm(
            self,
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
        CudaExl3Kernels::embed_lookup_i64(
            self,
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
        CudaExl3Kernels::rms_norm(self, stream, x_bf16, w_bf16, out_bf16, rows, hidden, eps)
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
        CudaExl3Kernels::rms_norm_split_pair(
            self,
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
        CudaExl3Kernels::rms_norm_split_pair_tail(
            self,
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
        CudaExl3Kernels::mhc_compute_mixes(
            self,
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
        CudaExl3Kernels::mhc_compute_mixes_bf16(
            self,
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
        CudaExl3Kernels::mhc_compute_mixes_bf16_stage(
            self,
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
        CudaExl3Kernels::mhc_compute_mixes_fp8_stage(
            self,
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
        CudaExl3Kernels::mhc_post_collapse_norm_and_mixes(
            self,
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
        CudaExl3Kernels::mhc_compute_mixes_tp2_part(
            self,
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
        CudaExl3Kernels::mhc_sinkhorn_finalize_hc4(
            self,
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
        CudaExl3Kernels::mhc_post_collapse_norm_and_mixes_tp2_part(
            self,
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

    fn mhc_broadcast_input(
        &self,
        stream: CudaStream,
        x_bf16: DevicePtr,
        residual_bf16: DevicePtr,
        rows: usize,
        hc_mult: usize,
        hidden: usize,
    ) -> Result<()> {
        CudaExl3Kernels::mhc_broadcast_input(
            self,
            stream,
            x_bf16,
            residual_bf16,
            rows,
            hc_mult,
            hidden,
        )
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
        CudaExl3Kernels::mhc_post_update(
            self,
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
        CudaExl3Kernels::mhc_post_update_and_mixes_fp8(
            self,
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
        CudaExl3Kernels::bf16_add_inplace(self, stream, dst_bf16, src_bf16, num_elems)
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
        CudaExl3Kernels::mhc_stream_mean_pack(
            self,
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
        CudaExl3Kernels::bf16_add_row_reduce_lse(
            self,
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
        CudaExl3Kernels::mhc_head_collapse(
            self,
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
        CudaExl3Kernels::router_hash_gather(
            self,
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

    fn swiglu_clamp(
        &self,
        stream: CudaStream,
        gate_up_bf16: DevicePtr,
        out_bf16: DevicePtr,
        rows: usize,
        inter: usize,
        limit: f32,
    ) -> Result<()> {
        CudaExl3Kernels::swiglu_clamp(self, stream, gate_up_bf16, out_bf16, rows, inter, limit)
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
        if rows == 0 {
            return Ok(());
        }
        let code = unsafe {
            ffi::dsv4_exl3_mhc_collapse_norm(
                residual_bf16.0,
                pre_f32.0,
                norm_w_bf16.0,
                layer_input_bf16.0,
                rows as i32,
                hidden as i32,
                hc_mult as i32,
                eps,
                stream.as_raw(),
            )
        };
        dsv4_cuda::ffi::check_cuda("dsv4_exl3_mhc_collapse_norm", code)
    }
}

#[inline]
fn align256(n: usize) -> usize {
    n.saturating_add(255) & !255usize
}

fn resolve_model_workspace(
    hidden_size: usize,
    moe_intermediate_size: usize,
    vocab_size: usize,
    max_rows: usize,
    tp_size: usize,
) -> Result<(usize, usize)> {
    let tp = tp_size.max(1);
    if hidden_size == 0 || hidden_size % 128 != 0 {
        return Err(EngineError::Config {
            field: "hidden_size".to_owned(),
            reason: format!("hidden_size ({hidden_size}) must be a positive multiple of 128"),
        });
    }
    if moe_intermediate_size == 0 || moe_intermediate_size % tp != 0 {
        return Err(EngineError::Config {
            field: "moe_intermediate_size".to_owned(),
            reason: format!(
                "moe_intermediate_size ({moe_intermediate_size}) must be a positive multiple of tp_size ({tp})"
            ),
        });
    }
    let inter_local = moe_intermediate_size / tp;
    if inter_local == 0 || inter_local % 128 != 0 {
        return Err(EngineError::Config {
            field: "moe_intermediate_size".to_owned(),
            reason: format!(
                "moe_intermediate_size / tp_size ({inter_local}) must be a positive multiple of 128"
            ),
        });
    }
    if vocab_size == 0 {
        return Err(EngineError::Config {
            field: "vocab_size".to_owned(),
            reason: "vocab_size must be positive".to_owned(),
        });
    }
    let dense_ws_floats =
        CudaExl3Kernels::dense_workspace_floats(hidden_size, inter_local, vocab_size, max_rows, tp);
    Ok((inter_local, dense_ws_floats))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_workspace_floats_matches_dsv4_flash_tp1_and_tp2() {
        let (inter_tp2, ws_tp2) = resolve_model_workspace(5120, 2304, 129_280, 2048, 2).unwrap();
        assert_eq!(inter_tp2, 1152);
        // Exact `shared_expert_cublas_ws_bytes(5120, 1152, 2048) / 4` = 58_458_112 / 4 = 14_614_528.
        assert_eq!(ws_tp2, 14_614_528);
        assert!(ws_tp2 >= 5 * 32 * 64_640);

        let (inter_tp1, ws_tp1) = resolve_model_workspace(5120, 2304, 129_280, 2048, 1).unwrap();
        assert_eq!(inter_tp1, 2304);
        // Dominated by `lm_head` decode k-split: 5 * 32 * 129_280 = 20_684_800.
        assert_eq!(ws_tp1, 20_684_800);

        // `tp_size = 0` clamps to 1 and `max_rows > 2048` clamps to 2048.
        assert_eq!(
            resolve_model_workspace(5120, 2304, 129_280, 4096, 0).unwrap(),
            (inter_tp1, ws_tp1)
        );
    }

    #[test]
    fn dense_workspace_floats_scales_for_other_models_and_respects_floor() {
        let (inter, ws) = resolve_model_workspace(2048, 1024, 32_000, 512, 1).unwrap();
        assert_eq!(inter, 1024);
        assert_eq!(ws, 5 * 32 * 32_000);

        let (tiny_inter, tiny_ws) = resolve_model_workspace(512, 256, 8192, 64, 1).unwrap();
        assert_eq!(tiny_inter, 256);
        assert_eq!(tiny_ws, 4 * 1024 * 1024);
    }

    #[test]
    fn resolve_model_workspace_rejects_invalid_dims() {
        assert!(matches!(
            resolve_model_workspace(5000, 2304, 129_280, 2048, 2),
            Err(EngineError::Config { .. })
        ));
        assert!(matches!(
            resolve_model_workspace(5120, 2304, 129_280, 2048, 5),
            Err(EngineError::Config { .. })
        ));
        assert!(matches!(
            resolve_model_workspace(5120, 256, 129_280, 2048, 4),
            Err(EngineError::Config { .. })
        ));
        assert!(matches!(
            resolve_model_workspace(5120, 2304, 0, 2048, 2),
            Err(EngineError::Config { .. })
        ));
    }
}
