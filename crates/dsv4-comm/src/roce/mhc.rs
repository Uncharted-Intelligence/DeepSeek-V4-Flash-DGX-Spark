// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use super::{
    fused_prefill_mhc_chunk_rows, is_supported_fused_mhc_hidden, RoceOneshotComm,
    FUSED_MHC_HC, FUSED_MHC_MAX_ROWS, FUSED_MHC_PART_BYTES_PER_ROW,
    FUSED_PREFILL_MHC_MIN_SLOT_BYTES,
};
use crate::ffi;
use dsv4_core::{DevicePtr, EngineError, Result};
use dsv4_cuda::CudaStream;

fn validate_mhc_shape(
    field: &str,
    label: &str,
    rows: usize,
    hidden: usize,
    hc_mult: usize,
    max_rows: Option<usize>,
) -> Result<()> {
    let bad_rows = max_rows.is_some_and(|m| rows > m);
    if bad_rows || !is_supported_fused_mhc_hidden(hidden) || hc_mult != FUSED_MHC_HC {
        let rows_clause = max_rows
            .map(|m| format!("1<=rows<={m}, "))
            .unwrap_or_default();
        return Err(EngineError::Config {
            field: field.to_owned(),
            reason: format!(
                "{label} requires {rows_clause}hidden in {{4096, 5120}}, hc_mult={FUSED_MHC_HC}; got rows={rows}, hidden={hidden}, hc_mult={hc_mult}"
            ),
        });
    }
    Ok(())
}

fn require_non_null(field: &str, ptrs: &[DevicePtr]) -> Result<()> {
    if ptrs.iter().any(|p| p.is_null()) {
        return Err(EngineError::MissingField {
            field: field.to_owned(),
        });
    }
    Ok(())
}

fn require_no_alias(field: &str, a: DevicePtr, b: DevicePtr) -> Result<()> {
    if a == b {
        return Err(EngineError::Config {
            field: field.to_owned(),
            reason: "residual_bf16 and residual_out_bf16 must not alias".to_owned(),
        });
    }
    Ok(())
}

fn require_aligned(
    field: &str,
    reason: &str,
    ptrs16: &[DevicePtr],
    ptrs4: &[DevicePtr],
) -> Result<()> {
    if ptrs16.iter().any(|p| (p.0 & 15) != 0) || ptrs4.iter().any(|p| (p.0 & 3) != 0) {
        return Err(EngineError::Config {
            field: field.to_owned(),
            reason: reason.to_owned(),
        });
    }
    Ok(())
}

impl RoceOneshotComm {
    pub fn supports_fused_all_reduce_mhc_impl(
        &self,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
    ) -> bool {
        self.tp_size > 1
            && (1..=FUSED_MHC_MAX_ROWS).contains(&rows)
            && is_supported_fused_mhc_hidden(hidden)
            && hc_mult == FUSED_MHC_HC
            && rows.saturating_mul(hidden).saturating_mul(2) <= self.slot_bytes
    }

    /// Single-launch fused BF16 one-shot RoCE all-reduce + mHC post+collapse+RMSNorm
    /// (`H in {4096, 5120}`, `hc_mult == 4`, `1 <= rows <= 32`), overlapping `residual`/`comb`/`post`/`pre`/`norm_w`
    /// loads behind the RDMA wire transfer and emitting PDL `griddep_launch()`.
    pub fn all_reduce_mhc_post_collapse_norm_impl(
        &self,
        stream: CudaStream,
        args: &crate::AllReduceMhcArgs,
    ) -> Result<()> {
        if args.rows == 0 {
            return Ok(());
        }
        validate_mhc_shape(
            "AllReduceMhcArgs",
            "fused RoCE+mHC",
            args.rows,
            args.hidden,
            args.hc_mult,
            Some(FUSED_MHC_MAX_ROWS),
        )?;
        let nbytes = args.rows * args.hidden * 2;
        if nbytes > self.slot_bytes {
            return Err(EngineError::Capacity(format!(
                "fused RoCE+mHC {nbytes} bytes exceeds slot_bytes {}",
                self.slot_bytes
            )));
        }
        require_non_null(
            "AllReduceMhcArgs required device pointer is NULL",
            &[
                args.x_bf16,
                args.residual_bf16,
                args.comb_f32,
                args.post_f32,
                args.pre_f32,
                args.norm_w_bf16,
                args.residual_out_bf16,
                args.layer_input_bf16,
            ],
        )?;
        require_no_alias("AllReduceMhcArgs", args.residual_bf16, args.residual_out_bf16)?;
        require_aligned(
            "AllReduceMhcArgs",
            "fused RoCE+mHC requires 16B-aligned BF16 buffers and 4B-aligned FP32 mix buffers",
            &[
                args.x_bf16,
                args.residual_bf16,
                args.norm_w_bf16,
                args.residual_out_bf16,
                args.layer_input_bf16,
            ],
            &[args.comb_f32, args.post_f32, args.pre_f32],
        )?;

        let (mut st, capturing) = self.order_and_begin(stream)?;
        let rows_u32 = args.rows as u32;
        let (stage_c, tail_c) = self.fused_mhc_counter_addrs(rows_u32);
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_comm_launch_allreduce_mhc_post_collapse_norm(
                    args.x_bf16.0,
                    args.residual_bf16.0,
                    args.comb_f32.0,
                    args.post_f32.0,
                    args.pre_f32.0,
                    args.norm_w_bf16.0,
                    args.residual_out_bf16.0,
                    args.layer_input_bf16.0,
                    args.eps,
                    rows_u32,
                    nbytes as u32,
                    self.tp_size as i32,
                    self.tp_rank as i32,
                    self.hca_names.len() as i32,
                    self.recv_base(),
                    self.flag_base(),
                    self.send_base(),
                    self.ctrl_base(),
                    self.slot_bytes as u64,
                    self.epoch_addr(),
                    stage_c,
                    tail_c,
                    self.poison_addr(),
                    self.spin_limit,
                    stream.0,
                )
            },
            "dsv4_comm_launch_allreduce_mhc_post_collapse_norm",
        )?;
        Self::finish_order(&mut st, stream, capturing, 1)
    }

    /// Single-launch fused BF16 one-shot RoCE all-reduce + unshifted mHC post residual update.
    pub fn all_reduce_mhc_post_update_impl(
        &self,
        stream: CudaStream,
        args: &crate::AllReduceMhcPostUpdateArgs,
    ) -> Result<()> {
        if args.rows == 0 {
            return Ok(());
        }
        validate_mhc_shape(
            "AllReduceMhcPostUpdateArgs",
            "fused RoCE+mHC post_update",
            args.rows,
            args.hidden,
            args.hc_mult,
            Some(FUSED_MHC_MAX_ROWS),
        )?;
        let nbytes = args.rows * args.hidden * 2;
        if nbytes > self.slot_bytes {
            return Err(EngineError::Capacity(format!(
                "fused RoCE+mHC post_update {nbytes} bytes exceeds slot_bytes {}",
                self.slot_bytes
            )));
        }
        require_non_null(
            "AllReduceMhcPostUpdateArgs required device pointer is NULL",
            &[
                args.x_bf16,
                args.residual_bf16,
                args.comb_f32,
                args.post_f32,
                args.residual_out_bf16,
            ],
        )?;
        require_no_alias(
            "AllReduceMhcPostUpdateArgs",
            args.residual_bf16,
            args.residual_out_bf16,
        )?;
        require_aligned(
            "AllReduceMhcPostUpdateArgs",
            "fused RoCE+mHC requires 16B-aligned BF16 buffers and 4B-aligned FP32 mix buffers",
            &[args.x_bf16, args.residual_bf16, args.residual_out_bf16],
            &[args.comb_f32, args.post_f32],
        )?;

        let (mut st, capturing) = self.order_and_begin(stream)?;
        let rows_u32 = args.rows as u32;
        let (stage_c, tail_c) = self.fused_mhc_counter_addrs(rows_u32);
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_comm_launch_allreduce_mhc_post_update(
                    args.x_bf16.0,
                    args.residual_bf16.0,
                    args.comb_f32.0,
                    args.post_f32.0,
                    args.residual_out_bf16.0,
                    rows_u32,
                    nbytes as u32,
                    self.tp_size as i32,
                    self.tp_rank as i32,
                    self.hca_names.len() as i32,
                    self.recv_base(),
                    self.flag_base(),
                    self.send_base(),
                    self.ctrl_base(),
                    self.slot_bytes as u64,
                    self.epoch_addr(),
                    stage_c,
                    tail_c,
                    self.poison_addr(),
                    self.spin_limit,
                    stream.0,
                )
            },
            "dsv4_comm_launch_allreduce_mhc_post_update",
        )?;
        Self::finish_order(&mut st, stream, capturing, 1)
    }

    /// Returns `true` when `all_reduce_mhc_piggyback_post_collapse_norm_impl` can piggyback TP=2
    /// `[rows, 28]` FP32 partial mHC mixes onto the one-shot BF16 sublayer all-reduce.
    pub fn supports_fused_all_reduce_mhc_piggyback_impl(
        &self,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
    ) -> bool {
        self.tp_size == 2
            && (1..=FUSED_MHC_MAX_ROWS).contains(&rows)
            && is_supported_fused_mhc_hidden(hidden)
            && hc_mult == FUSED_MHC_HC
            && rows.saturating_mul(hidden * 2 + FUSED_MHC_PART_BYTES_PER_ROW) <= self.slot_bytes
    }

    /// Single-launch fused BF16 one-shot RoCE all-reduce + piggybacked partial-mHC reduction
    /// + in-SMEM 16-lane Sinkhorn-Knopp finalize + mHC post+collapse+RMSNorm.
    pub fn all_reduce_mhc_piggyback_post_collapse_norm_impl(
        &self,
        stream: CudaStream,
        args: &crate::AllReduceMhcPiggybackArgs,
    ) -> Result<()> {
        if args.rows == 0 {
            return Ok(());
        }
        validate_mhc_shape(
            "AllReduceMhcPiggybackArgs",
            "fused piggyback RoCE+mHC",
            args.rows,
            args.hidden,
            args.hc_mult,
            Some(FUSED_MHC_MAX_ROWS),
        )?;
        if args.sinkhorn_iters == 0 {
            return Err(EngineError::Config {
                field: "AllReduceMhcPiggybackArgs".to_owned(),
                reason: "fused piggyback RoCE+mHC requires sinkhorn_iters >= 1".to_owned(),
            });
        }
        let nbytes = args.rows * (args.hidden * 2 + FUSED_MHC_PART_BYTES_PER_ROW);
        if nbytes > self.slot_bytes {
            return Err(EngineError::Capacity(format!(
                "fused piggyback RoCE+mHC {nbytes} bytes exceeds slot_bytes {}",
                self.slot_bytes
            )));
        }
        require_non_null(
            "AllReduceMhcPiggybackArgs required device pointer is NULL",
            &[
                args.x_bf16,
                args.residual_bf16,
                args.mhc_part_f32,
                args.hc_scale_f32,
                args.hc_base_f32,
                args.norm_w_bf16,
                args.residual_out_bf16,
                args.layer_input_bf16,
            ],
        )?;
        require_no_alias(
            "AllReduceMhcPiggybackArgs",
            args.residual_bf16,
            args.residual_out_bf16,
        )?;
        require_aligned(
            "AllReduceMhcPiggybackArgs",
            "fused piggyback RoCE+mHC requires 16B-aligned BF16/mhc_part buffers and 4B-aligned scale/base",
            &[
                args.x_bf16,
                args.residual_bf16,
                args.mhc_part_f32,
                args.norm_w_bf16,
                args.residual_out_bf16,
                args.layer_input_bf16,
            ],
            &[args.hc_scale_f32, args.hc_base_f32],
        )?;

        let (mut st, capturing) = self.order_and_begin(stream)?;
        let rows_u32 = args.rows as u32;
        let (stage_c, tail_c) = self.fused_mhc_counter_addrs(rows_u32);
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_comm_launch_allreduce_mhc_piggyback_post_collapse_norm(
                    args.x_bf16.0,
                    args.residual_bf16.0,
                    args.mhc_part_f32.0,
                    args.hc_scale_f32.0,
                    args.hc_base_f32.0,
                    args.norm_w_bf16.0,
                    args.residual_out_bf16.0,
                    args.layer_input_bf16.0,
                    args.eps,
                    args.rms_eps,
                    args.hc_eps,
                    args.hc_post_alpha,
                    args.sinkhorn_iters as i32,
                    rows_u32,
                    nbytes as u32,
                    self.tp_size as i32,
                    self.tp_rank as i32,
                    self.hca_names.len() as i32,
                    self.recv_base(),
                    self.flag_base(),
                    self.send_base(),
                    self.ctrl_base(),
                    self.slot_bytes as u64,
                    self.epoch_addr(),
                    stage_c,
                    tail_c,
                    self.poison_addr(),
                    self.spin_limit,
                    stream.0,
                )
            },
            "dsv4_comm_launch_allreduce_mhc_piggyback_post_collapse_norm",
        )?;
        Self::finish_order(&mut st, stream, capturing, 1)
    }

    pub fn supports_fused_prefill_all_reduce_mhc_impl(
        &self,
        rows: usize,
        hidden: usize,
        hc_mult: usize,
    ) -> bool {
        self.tp_size > 1
            && rows > FUSED_MHC_MAX_ROWS
            && is_supported_fused_mhc_hidden(hidden)
            && hc_mult == FUSED_MHC_HC
            && self.slot_bytes >= FUSED_PREFILL_MHC_MIN_SLOT_BYTES
    }

    fn validate_prefill_next_mix(&self, args: &crate::AllReduceMhcPrefillArgs) -> Result<()> {
        if args.hc_fn_f32.is_null() {
            if args.fn_tp_sharded {
                return Err(EngineError::Config {
                    field: "AllReduceMhcPrefillArgs::fn_tp_sharded".to_owned(),
                    reason: "fn_tp_sharded requires non-null hc_fn_f32".to_owned(),
                });
            }
            return Ok(());
        }
        require_aligned(
            "AllReduceMhcPrefillArgs::hc_fn_f32",
            "hc_fn_f32 must be 16B-aligned",
            &[args.hc_fn_f32],
            &[],
        )?;
        if args.fn_tp_sharded {
            if self.tp_size != 2 {
                return Err(EngineError::Topology {
                    tp_size: self.tp_size,
                    tp_rank: self.tp_rank,
                    reason: "fused prefill RoCE+mHC fn_tp_sharded requires tp_size == 2".to_owned(),
                });
            }
            if args.out_mhc_part_f32.is_null() || (args.out_mhc_part_f32.0 & 15) != 0 {
                return Err(EngineError::Config {
                    field: "AllReduceMhcPrefillArgs::out_mhc_part_f32".to_owned(),
                    reason: "fn_tp_sharded requires non-null 16B-aligned out_mhc_part_f32"
                        .to_owned(),
                });
            }
            return Ok(());
        }
        if args.sinkhorn_iters == 0 {
            return Err(EngineError::Config {
                field: "AllReduceMhcPrefillArgs::sinkhorn_iters".to_owned(),
                reason: "sinkhorn_iters must be > 0 when hc_fn_f32 is non-null".to_owned(),
            });
        }
        require_non_null(
            "AllReduceMhcPrefillArgs next-mix pointer is NULL",
            &[
                args.hc_scale_f32,
                args.hc_base_f32,
                args.out_pre_f32,
                args.out_post_f32,
                args.out_comb_f32,
            ],
        )?;
        require_aligned(
            "AllReduceMhcPrefillArgs",
            "next-mix scale/base/output pointers must be 4B-aligned",
            &[],
            &[
                args.hc_scale_f32,
                args.hc_base_f32,
                args.out_pre_f32,
                args.out_post_f32,
                args.out_comb_f32,
            ],
        )
    }

    /// Single-launch 4-slot 2-in-flight pipelined prefill RoCE BF16 all-reduce + mHC
    /// post+collapse+RMSNorm (+ optional next-sublayer mixes: replicated Sinkhorn or
    /// TP=2 sharded `[24, 2*H]` `hc_fn` emitting `[rows, 28]` FP32 `out_mhc_part_f32`).
    pub fn all_reduce_mhc_post_collapse_norm_and_mixes_prefill_impl(
        &self,
        stream: CudaStream,
        args: &crate::AllReduceMhcPrefillArgs,
    ) -> Result<()> {
        if args.rows == 0 {
            return Ok(());
        }
        validate_mhc_shape(
            "AllReduceMhcPrefillArgs",
            "fused prefill RoCE+mHC",
            args.rows,
            args.hidden,
            args.hc_mult,
            None,
        )?;
        if self.slot_bytes < FUSED_PREFILL_MHC_MIN_SLOT_BYTES {
            return Err(EngineError::Capacity(format!(
                "fused prefill RoCE+mHC requires slot_bytes >= {FUSED_PREFILL_MHC_MIN_SLOT_BYTES}, got {}",
                self.slot_bytes
            )));
        }
        require_non_null(
            "AllReduceMhcPrefillArgs required device pointer is NULL",
            &[
                args.x_bf16,
                args.residual_bf16,
                args.comb_f32,
                args.post_f32,
                args.pre_f32,
                args.norm_w_bf16,
                args.residual_out_bf16,
                args.layer_input_bf16,
            ],
        )?;
        require_no_alias(
            "AllReduceMhcPrefillArgs",
            args.residual_bf16,
            args.residual_out_bf16,
        )?;
        require_aligned(
            "AllReduceMhcPrefillArgs",
            "fused prefill RoCE+mHC requires 16B-aligned BF16 buffers and 4B-aligned FP32 mix buffers",
            &[
                args.x_bf16,
                args.residual_bf16,
                args.norm_w_bf16,
                args.residual_out_bf16,
                args.layer_input_bf16,
            ],
            &[args.comb_f32, args.post_f32, args.pre_f32],
        )?;
        self.validate_prefill_next_mix(args)?;

        let rows_u32 = u32::try_from(args.rows).map_err(|_| {
            EngineError::Capacity(format!("fused prefill RoCE+mHC rows {} overflows u32", args.rows))
        })?;
        let chunk_rows = fused_prefill_mhc_chunk_rows(args.hidden);
        let num_chunks = u32::try_from(args.rows.div_ceil(chunk_rows)).map_err(|_| {
            EngineError::Capacity(format!(
                "fused prefill RoCE+mHC chunks for rows {} overflow u32",
                args.rows
            ))
        })?;
        let (mut st, capturing) = self.order_and_begin(stream)?;
        let (stage_c, tail_c, tile_c) = self.prefill_mhc_counter_addrs();
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_comm_launch_pipelined_allreduce_mhc_prefill(
                    args.x_bf16.0,
                    args.residual_bf16.0,
                    args.comb_f32.0,
                    args.post_f32.0,
                    args.pre_f32.0,
                    args.norm_w_bf16.0,
                    args.residual_out_bf16.0,
                    args.layer_input_bf16.0,
                    args.hc_fn_f32.0,
                    args.hc_scale_f32.0,
                    args.hc_base_f32.0,
                    args.out_pre_f32.0,
                    args.out_post_f32.0,
                    args.out_comb_f32.0,
                    args.out_mhc_part_f32.0,
                    i32::from(args.fn_tp_sharded),
                    rows_u32,
                    args.hidden as i32,
                    args.rms_eps,
                    args.hc_eps,
                    args.hc_post_alpha,
                    args.sinkhorn_iters as i32,
                    self.tp_size as i32,
                    self.tp_rank as i32,
                    self.hca_names.len() as i32,
                    self.recv_base(),
                    self.flag_base(),
                    self.send_base(),
                    self.ctrl_base(),
                    self.slot_bytes as u64,
                    self.epoch_addr(),
                    stage_c,
                    tail_c,
                    tile_c,
                    self.prefill_mhc_kpart_dev,
                    self.poison_addr(),
                    self.spin_limit,
                    stream.0,
                )
            },
            "dsv4_comm_launch_pipelined_allreduce_mhc_prefill",
        )?;
        Self::finish_order(&mut st, stream, capturing, num_chunks)
    }
}
