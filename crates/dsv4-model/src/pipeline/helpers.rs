// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

//! Shared kernel, mHC residual-stream, and dense/batched linear dispatch helpers
//! used by both the target pipeline and the DSpark drafter.

use crate::arena::ScratchArena;
use crate::cuda_graph::CudaGraphOps;
use crate::weights::{
    Fp8Block128BatchedView, HcHeadWeights, LinearWeight, MhcWeights, SharedExpertDenseWeights,
    WfmtE2m3BatchedView,
};
use dsv4_comm::{AllReduceMhcPostUpdateArgs, CommBackend};
use dsv4_core::{DType, DevicePtr, EngineError, ModelConfig, Result};
use dsv4_cuda::{CudaEvent, CudaStream};
use dsv4_exl3::Exl3Kernels;

#[allow(clippy::too_many_arguments)]
fn launch_mhc_compute_mixes(
    exl3: &dyn Exl3Kernels,
    stream: CudaStream,
    residual_bf16: DevicePtr,
    mhc: MhcWeights,
    out_pre: DevicePtr,
    out_post: DevicePtr,
    out_comb: DevicePtr,
    rows: usize,
    hidden: usize,
    hc_mult: usize,
    rms_eps: f32,
    hc_eps: f32,
    hc_post_alpha: f32,
    sinkhorn_iters: usize,
) -> Result<()> {
    if !mhc.fn_scale.is_null() {
        exl3.mhc_compute_mixes_fp8_stage(
            stream,
            0,
            residual_bf16,
            mhc.fn_w,
            mhc.fn_scale,
            mhc.scale,
            mhc.base,
            out_pre,
            out_post,
            out_comb,
            rows,
            hidden,
            hc_mult,
            rms_eps,
            hc_eps,
            hc_post_alpha,
            sinkhorn_iters,
        )
    } else if mhc.fn_is_bf16 {
        exl3.mhc_compute_mixes_bf16(
            stream,
            residual_bf16,
            mhc.fn_w,
            mhc.scale,
            mhc.base,
            out_pre,
            out_post,
            out_comb,
            rows,
            hidden,
            hc_mult,
            rms_eps,
            hc_eps,
            hc_post_alpha,
            sinkhorn_iters,
        )
    } else {
        exl3.mhc_compute_mixes(
            stream,
            residual_bf16,
            mhc.fn_w,
            mhc.scale,
            mhc.base,
            out_pre,
            out_post,
            out_comb,
            rows,
            hidden,
            hc_mult,
            rms_eps,
            hc_eps,
            hc_post_alpha,
            sinkhorn_iters,
        )
    }
}

/// Computes mHC mixes for `mhc` across all three dispatch regimes:
/// - **Case A (TP=2 RoCE piggyback)**: half-width `mhc_compute_mixes_tp2_part` into `mhc_part`
///   (overlapped on `side_stream` when `use_side_stream` is true), returning `Ok((Some(mhc), side_pending))`.
/// - **Case B (TP=2 sharded non-piggyback fallback)**: `mhc_compute_mixes_tp2_part` + `all_reduce_inplace(F32)`
///   + `mhc_sinkhorn_finalize_hc4` on `main_stream`, returning `Ok((None, false))`.
/// - **Case C (replicated `fn_w`: `tp_size == 1` or unsharded mock)**: full `mhc_compute_mixes`
///   (on `side_stream` when `use_side_stream`), returning `Ok((None, side_pending))`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_mhc_mixes_step(
    ops: &dyn CudaGraphOps,
    exl3: &dyn Exl3Kernels,
    comm: &dyn CommBackend,
    main_stream: CudaStream,
    side_stream: CudaStream,
    fork_event: CudaEvent,
    join_event: CudaEvent,
    use_side_stream: bool,
    consumer_can_piggyback: bool,
    residual_bf16: DevicePtr,
    mhc: MhcWeights,
    mhc_part: DevicePtr,
    out_pre: DevicePtr,
    out_post: DevicePtr,
    out_comb: DevicePtr,
    rows: usize,
    hidden: usize,
    hc_mult: usize,
    rms_eps: f32,
    hc_eps: f32,
    hc_post_alpha: f32,
    sinkhorn_iters: usize,
) -> Result<(Option<MhcWeights>, bool)> {
    let tp_size = comm.tp_size();
    let tp_rank = comm.tp_rank();
    if mhc.fn_tp_sharded && tp_size == 2 && hc_mult == 4 {
        if consumer_can_piggyback
            && comm.supports_fused_all_reduce_mhc_piggyback(rows, hidden, hc_mult)
        {
            if use_side_stream {
                ops.record_event(fork_event, main_stream)?;
                ops.stream_wait_event(side_stream, fork_event)?;
                exl3.mhc_compute_mixes_tp2_part(
                    side_stream,
                    residual_bf16,
                    mhc.fn_w,
                    mhc_part,
                    rows,
                    hidden,
                    hc_mult,
                    tp_rank,
                )?;
                ops.record_event(join_event, side_stream)?;
                Ok((Some(mhc), true))
            } else {
                exl3.mhc_compute_mixes_tp2_part(
                    main_stream,
                    residual_bf16,
                    mhc.fn_w,
                    mhc_part,
                    rows,
                    hidden,
                    hc_mult,
                    tp_rank,
                )?;
                Ok((Some(mhc), false))
            }
        } else {
            exl3.mhc_compute_mixes_tp2_part(
                main_stream,
                residual_bf16,
                mhc.fn_w,
                mhc_part,
                rows,
                hidden,
                hc_mult,
                tp_rank,
            )?;
            comm.all_reduce_inplace(
                main_stream,
                mhc_part,
                rows * dsv4_exl3::MHC_TP2_PART_STRIDE,
                DType::F32,
            )?;
            exl3.mhc_sinkhorn_finalize_hc4(
                main_stream,
                mhc_part,
                mhc.scale,
                mhc.base,
                out_pre,
                out_post,
                out_comb,
                rows,
                hidden,
                rms_eps,
                hc_eps,
                hc_post_alpha,
                sinkhorn_iters,
            )?;
            Ok((None, false))
        }
    } else if use_side_stream {
        ops.record_event(fork_event, main_stream)?;
        ops.stream_wait_event(side_stream, fork_event)?;
        launch_mhc_compute_mixes(
            exl3,
            side_stream,
            residual_bf16,
            mhc,
            out_pre,
            out_post,
            out_comb,
            rows,
            hidden,
            hc_mult,
            rms_eps,
            hc_eps,
            hc_post_alpha,
            sinkhorn_iters,
        )?;
        ops.record_event(join_event, side_stream)?;
        Ok((None, true))
    } else {
        launch_mhc_compute_mixes(
            exl3,
            main_stream,
            residual_bf16,
            mhc,
            out_pre,
            out_post,
            out_comb,
            rows,
            hidden,
            hc_mult,
            rms_eps,
            hc_eps,
            hc_post_alpha,
            sinkhorn_iters,
        )?;
        Ok((None, false))
    }
}

/// Shared mHC hyperparameters extracted once per forward/draft step.
#[derive(Clone, Copy)]
pub(crate) struct MhcParams {
    pub hidden: usize,
    pub hc_mult: usize,
    pub eps: f32,
    pub hc_eps: f32,
    pub hc_post_alpha: f32,
    pub sinkhorn_iters: usize,
}

impl MhcParams {
    pub(crate) fn from_config(cfg: &ModelConfig) -> Self {
        Self {
            hidden: cfg.hidden_size,
            hc_mult: cfg.hc_mult,
            eps: cfg.rms_norm_eps as f32,
            hc_eps: cfg.hc_eps as f32,
            hc_post_alpha: cfg.hc_post_alpha,
            sinkhorn_iters: cfg.hc_sinkhorn_iters,
        }
    }
}

/// Ping-pong device pointers for the shifted mHC residual stream and mix coefficients.
pub(crate) struct MhcPingPong {
    pub res_cur: DevicePtr,
    pub res_next: DevicePtr,
    pub comb_cur: DevicePtr,
    pub comb_next: DevicePtr,
    pub post_cur: DevicePtr,
    pub post_next: DevicePtr,
    pub pre_cur: DevicePtr,
    pub pre_next: DevicePtr,
}

impl MhcPingPong {
    pub(crate) fn from_arena(arena: &ScratchArena) -> Self {
        Self {
            res_cur: arena.backbone.residual_hc_a,
            res_next: arena.backbone.residual_hc_b,
            comb_cur: arena.backbone.mhc_comb,
            comb_next: arena.backbone.mhc_comb_next,
            post_cur: arena.backbone.mhc_post,
            post_next: arena.backbone.mhc_post_next,
            pre_cur: arena.backbone.mhc_pre,
            pre_next: arena.backbone.mhc_pre_next,
        }
    }

    pub(crate) fn swap_all(&mut self) {
        std::mem::swap(&mut self.res_cur, &mut self.res_next);
        std::mem::swap(&mut self.comb_cur, &mut self.comb_next);
        std::mem::swap(&mut self.post_cur, &mut self.post_next);
        std::mem::swap(&mut self.pre_cur, &mut self.pre_next);
    }

    pub(crate) fn swap_res(&mut self) {
        std::mem::swap(&mut self.res_cur, &mut self.res_next);
    }
}

pub(crate) fn parse_env_flag(raw: Option<&str>, default: bool) -> bool {
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return default;
    };
    match val.to_ascii_lowercase().as_str() {
        "0" | "false" | "off" | "no" => false,
        "1" | "true" | "on" | "yes" => true,
        _ => default,
    }
}

pub(crate) fn env_flag(name: &str, default: bool) -> bool {
    parse_env_flag(std::env::var(name).ok().as_deref(), default)
}

/// Fused RoCE all-reduce + mHC post-update when supported, falling back to `all_reduce_inplace` + `mhc_post_update`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_all_reduce_mhc_post_update(
    exl3: &dyn Exl3Kernels,
    comm: &dyn CommBackend,
    stream: CudaStream,
    sublayer_out: DevicePtr,
    mhc: &MhcPingPong,
    rows: usize,
    params: MhcParams,
    mut on_roce: impl FnMut() -> Result<()>,
) -> Result<()> {
    let tp_size = comm.tp_size();
    if tp_size > 1 && comm.supports_fused_all_reduce_mhc(rows, params.hidden, params.hc_mult) {
        comm.all_reduce_mhc_post_update(
            stream,
            &AllReduceMhcPostUpdateArgs {
                x_bf16: sublayer_out,
                residual_bf16: mhc.res_cur,
                comb_f32: mhc.comb_cur,
                post_f32: mhc.post_cur,
                residual_out_bf16: mhc.res_next,
                rows,
                hidden: params.hidden,
                hc_mult: params.hc_mult,
            },
        )?;
        on_roce()?;
    } else {
        if tp_size > 1 {
            comm.all_reduce_inplace(stream, sublayer_out, rows * params.hidden, DType::Bf16)?;
            on_roce()?;
        }
        exl3.mhc_post_update(
            stream,
            sublayer_out,
            mhc.res_cur,
            mhc.comb_cur,
            mhc.post_cur,
            mhc.res_next,
            rows,
            params.hc_mult,
            params.hidden,
        )?;
    }
    Ok(())
}

/// Dispatches batched `wo_a` projection (`wfmt` FP6 or FP8 block-128).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_wo_a_batched(
    exl3: &dyn Exl3Kernels,
    stream: CudaStream,
    wo_a_wfmt: Option<WfmtE2m3BatchedView>,
    wo_a_fp8: Option<Fp8Block128BatchedView>,
    o_rot: DevicePtr,
    wo_a_out: DevicePtr,
    rows: usize,
    err_field: impl FnOnce() -> String,
    err_reason: &str,
) -> Result<()> {
    if let Some(wo_a) = wo_a_wfmt {
        exl3.wfmt_batched_linear_fmt(
            stream,
            wo_a.fmt,
            wo_a.wgemm_codes,
            wo_a.wgemm_shifts,
            wo_a.marlin_scales_bf16,
            wo_a.raw_e8m0,
            o_rot,
            wo_a_out,
            rows,
            wo_a.groups,
            wo_a.n_per_group,
            wo_a.k,
            DevicePtr::NULL,
        )
    } else if let Some(wo_a) = wo_a_fp8 {
        exl3.fp8_block128_batched_linear(
            stream,
            wo_a.wgemm_fp8,
            wo_a.raw_fp8,
            wo_a.marlin_scales_bf16,
            wo_a.raw_e8m0,
            o_rot,
            wo_a_out,
            rows,
            wo_a.groups,
            wo_a.n_per_group,
            wo_a.k,
            DevicePtr::NULL,
        )
    } else {
        Err(EngineError::Config {
            field: err_field(),
            reason: err_reason.to_owned(),
        })
    }
}

/// Runs `shared_experts` (`w13` -> `swiglu_clamp` -> `w2`) and optionally accumulates onto `sublayer_out`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_shared_expert_ffn(
    exl3: &dyn Exl3Kernels,
    stream: CudaStream,
    arena: &ScratchArena,
    se: &SharedExpertDenseWeights,
    rows: usize,
    inter_local: usize,
    swiglu_limit: f32,
    add_elems: Option<usize>,
) -> Result<()> {
    run_dense_linear(
        exl3,
        stream,
        arena.backbone.layer_input,
        &se.w13,
        arena.moe.shared_gate_up_bf16,
        rows,
    )?;
    exl3.swiglu_clamp(
        stream,
        arena.moe.shared_gate_up_bf16,
        arena.moe.shared_out_bf16,
        rows,
        inter_local,
        swiglu_limit,
    )?;
    run_dense_linear(
        exl3,
        stream,
        arena.moe.shared_out_bf16,
        &se.w2,
        arena.moe.shared_gate_up_bf16,
        rows,
    )?;
    if let Some(elems) = add_elems {
        exl3.bf16_add_inplace(
            stream,
            arena.backbone.sublayer_out,
            arena.moe.shared_gate_up_bf16,
            elems,
        )?;
    }
    Ok(())
}

/// Runs one split mHC mix stage (`stage = 1` or `2`) for FP8 or BF16 `fn_w`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_mhc_mixes_stage(
    exl3: &dyn Exl3Kernels,
    stream: CudaStream,
    stage: i32,
    res: DevicePtr,
    mhc: MhcWeights,
    pre: DevicePtr,
    post: DevicePtr,
    comb: DevicePtr,
    rows: usize,
    params: MhcParams,
) -> Result<()> {
    if !mhc.fn_scale.is_null() {
        exl3.mhc_compute_mixes_fp8_stage(
            stream,
            stage,
            res,
            mhc.fn_w,
            mhc.fn_scale,
            mhc.scale,
            mhc.base,
            pre,
            post,
            comb,
            rows,
            params.hidden,
            params.hc_mult,
            params.eps,
            params.hc_eps,
            params.hc_post_alpha,
            params.sinkhorn_iters,
        )
    } else {
        exl3.mhc_compute_mixes_bf16_stage(
            stream,
            stage,
            res,
            mhc.fn_w,
            mhc.scale,
            mhc.base,
            pre,
            post,
            comb,
            rows,
            params.hidden,
            params.hc_mult,
            params.eps,
            params.hc_eps,
            params.hc_post_alpha,
            params.sinkhorn_iters,
        )
    }
}

/// Runs final `mhc_head_collapse` followed by `rms_norm` into `out_target`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_mhc_head_collapse_and_norm(
    exl3: &dyn Exl3Kernels,
    stream: CudaStream,
    res_cur: DevicePtr,
    hc_head: HcHeadWeights,
    sublayer_out: DevicePtr,
    final_norm_w: DevicePtr,
    out_target: DevicePtr,
    rows: usize,
    params: MhcParams,
) -> Result<()> {
    exl3.mhc_head_collapse(
        stream,
        res_cur,
        hc_head.fn_w,
        hc_head.scale,
        hc_head.base,
        sublayer_out,
        rows,
        params.hidden,
        params.hc_mult,
        params.eps,
        params.hc_eps,
    )?;
    exl3.rms_norm(
        stream,
        sublayer_out,
        final_norm_w,
        out_target,
        rows,
        params.hidden,
        params.eps,
    )
}

pub(crate) fn run_dense_linear(
    exl3: &dyn Exl3Kernels,
    stream: CudaStream,
    x: DevicePtr,
    w: &LinearWeight,
    out: DevicePtr,
    rows: usize,
) -> Result<()> {
    match *w {
        LinearWeight::Fp8Block128(v) => {
            let w_ptr = if rows <= 48 { v.wgemm_fp8 } else { v.raw_fp8 };
            exl3.wfmt_dense_linear(
                stream,
                0,
                w_ptr,
                DevicePtr::NULL,
                v.marlin_scales_bf16,
                v.raw_e8m0,
                x,
                out,
                rows,
                v.out_features,
                v.in_features,
                DevicePtr::NULL,
            )
        }
        LinearWeight::WfmtE2m3(v) => exl3.wfmt_dense_linear(
            stream,
            v.fmt,
            v.wgemm_codes,
            v.wgemm_shifts,
            v.marlin_scales_bf16,
            v.raw_e8m0,
            x,
            out,
            rows,
            v.out_features,
            v.in_features,
            DevicePtr::NULL,
        ),
        LinearWeight::Bf16 {
            ptr,
            in_features,
            out_features,
        } => exl3.bf16_row_gemv(stream, x, ptr, out, rows, in_features, out_features, false),
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_grouped_wq_a_wkv_and_norms(
    exl3: &dyn Exl3Kernels,
    stream: CudaStream,
    x_in: DevicePtr,
    wq_a: &LinearWeight,
    wkv: &LinearWeight,
    wq_a_wkv: Option<&LinearWeight>,
    q_norm_w: DevicePtr,
    kv_norm_w: DevicePtr,
    arena: &ScratchArena,
    rows: usize,
    q_lora_rank: usize,
    head_dim: usize,
    eps: f32,
    comp_tail_out: DevicePtr,
    comp_tail_cols: usize,
) -> Result<()> {
    if let Some(fused) = wq_a_wkv {
        run_dense_linear(exl3, stream, x_in, fused, arena.attn.qkv_packed, rows)?;
        if comp_tail_cols > 0 && !comp_tail_out.is_null() {
            exl3.rms_norm_split_pair_tail(
                stream,
                arena.attn.qkv_packed,
                q_lora_rank + head_dim + comp_tail_cols,
                q_norm_w,
                arena.attn.qr_normed,
                q_lora_rank,
                kv_norm_w,
                arena.attn.kv_normed,
                head_dim,
                comp_tail_out,
                comp_tail_cols,
                rows,
                eps,
            )?;
        } else {
            exl3.rms_norm_split_pair(
                stream,
                arena.attn.qkv_packed,
                q_lora_rank + head_dim,
                q_norm_w,
                arena.attn.qr_normed,
                q_lora_rank,
                kv_norm_w,
                arena.attn.kv_normed,
                head_dim,
                rows,
                eps,
            )?;
        }
        return Ok(());
    }
    run_dense_linear(exl3, stream, x_in, wq_a, arena.attn.qr, rows)?;
    run_dense_linear(exl3, stream, x_in, wkv, arena.attn.kv_latent, rows)?;
    exl3.rms_norm(
        stream,
        arena.attn.qr,
        q_norm_w,
        arena.attn.qr_normed,
        rows,
        q_lora_rank,
        eps,
    )?;
    exl3.rms_norm(
        stream,
        arena.attn.kv_latent,
        kv_norm_w,
        arena.attn.kv_normed,
        rows,
        head_dim,
        eps,
    )?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::parse_env_flag;

    #[test]
    fn parse_env_flag_handles_off_false_zero_and_defaults() {
        for off in ["0", "false", "FALSE", "off", "OFF", "no", " No ", " off "] {
            assert!(!parse_env_flag(Some(off), true), "expected false for {off:?}");
            assert!(!parse_env_flag(Some(off), false), "expected false for {off:?}");
        }
        for on in ["1", "true", "TRUE", "on", "ON", "yes", " Yes ", " on "] {
            assert!(parse_env_flag(Some(on), true), "expected true for {on:?}");
            assert!(parse_env_flag(Some(on), false), "expected true for {on:?}");
        }
        assert!(parse_env_flag(None, true));
        assert!(!parse_env_flag(None, false));
        assert!(parse_env_flag(Some(""), true));
        assert!(!parse_env_flag(Some("   "), false));
        assert!(parse_env_flag(Some("unexpected"), true));
        assert!(!parse_env_flag(Some("unexpected"), false));
    }
}
