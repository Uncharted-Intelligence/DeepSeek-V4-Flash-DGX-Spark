// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use crate::types::{
    AllReduceMhcArgs, AllReduceMhcPiggybackArgs, AllReduceMhcPostUpdateArgs,
    AllReduceMhcPrefillArgs, MarkovWalkArgs,
};
use dsv4_core::{DType, DevicePtr, EngineError, Result};
use dsv4_cuda::CudaStream;

/// Tensor-parallel collective abstraction (`tp_size >= 1`).
/// At `tp_size == 1`, `NoopComm` makes collectives zero-cost no-ops.
/// At `tp_size >= 2`, `RoceOneshotComm` runs dual-rail `libibverbs` + GPU one-shot AR/AG.
pub trait CommBackend: Send + Sync {
    fn tp_size(&self) -> usize;
    fn tp_rank(&self) -> usize;

    fn all_reduce_inplace(
        &self,
        stream: CudaStream,
        buf: DevicePtr,
        num_elems: usize,
        dtype: DType,
    ) -> Result<()>;

    fn all_gather_bytes(
        &self,
        stream: CudaStream,
        send_buf: DevicePtr,
        recv_buf: DevicePtr,
        send_bytes: usize,
    ) -> Result<()>;

    /// Strided last-dim all-gather: each rank contributes `rows = send_bytes / row_bytes` rows of
    /// `row_bytes` bytes (`[rows, row_bytes]`) and receives row-major `[rows, tp_size * row_bytes]`.
    /// When `row_bytes == send_bytes` (or `tp_size <= 1`), equivalent to contiguous `all_gather_bytes`.
    fn all_gather_strided(
        &self,
        stream: CudaStream,
        send_buf: DevicePtr,
        recv_buf: DevicePtr,
        send_bytes: usize,
        row_bytes: usize,
    ) -> Result<()> {
        if send_bytes == 0 || row_bytes == send_bytes || self.tp_size() <= 1 {
            self.all_gather_bytes(stream, send_buf, recv_buf, send_bytes)
        } else {
            Err(EngineError::Unimplemented(
                "CommBackend::all_gather_strided",
            ))
        }
    }

    /// Rank-local greedy argmax: all-gathers `(f32 val, i32 global_id)` per row instead of vocab logits.
    fn greedy_argmax(
        &self,
        stream: CudaStream,
        local_logits: DevicePtr,
        vocab_offset: usize,
        local_vocab: usize,
        rows: usize,
        out_token_ids: DevicePtr,
    ) -> Result<()>;

    /// Broadcast `count` `i32` elements from `root_rank` (used e.g. for rank-0 `confgate` cap).
    fn broadcast_i32(
        &self,
        _stream: CudaStream,
        _buf: DevicePtr,
        _count: usize,
        root_rank: usize,
    ) -> Result<()> {
        if self.tp_size() <= 1 {
            if root_rank != 0 {
                return Err(EngineError::Topology {
                    tp_size: self.tp_size(),
                    tp_rank: root_rank,
                    reason: "broadcast root_rank must be 0 when tp_size == 1".to_owned(),
                });
            }
            Ok(())
        } else {
            Err(EngineError::Unimplemented("CommBackend::broadcast_i32"))
        }
    }

    /// Typed variant of `greedy_argmax` supporting `Bf16`, `F16`, and `F32` logits.
    fn greedy_argmax_dtype(
        &self,
        stream: CudaStream,
        local_logits: DevicePtr,
        vocab_offset: usize,
        local_vocab: usize,
        rows: usize,
        out_token_ids: DevicePtr,
        dtype: DType,
    ) -> Result<()> {
        if dtype == DType::Bf16 {
            self.greedy_argmax(
                stream,
                local_logits,
                vocab_offset,
                local_vocab,
                rows,
                out_token_ids,
            )
        } else {
            Err(EngineError::Unimplemented(
                "CommBackend::greedy_argmax_dtype",
            ))
        }
    }

    /// Returns `true` when `markov_walk_greedy` is implemented so callers can select the
    /// persistent GPU Markov path before CUDA Graph capture without catching `Unimplemented`.
    fn supports_markov_walk_greedy(&self) -> bool {
        false
    }

    /// Single-launch persistent TP-sharded greedy DSV4 Markov walk + distributed 16 B/req
    /// `(argmax, LSE)` reduction (bit-identical `out_tokens_dev` and `out_log_q_max_dev` on all ranks).
    fn markov_walk_greedy(&self, _stream: CudaStream, _args: &MarkovWalkArgs) -> Result<()> {
        Err(EngineError::Unimplemented(
            "CommBackend::markov_walk_greedy",
        ))
    }

    /// Returns `true` when `all_reduce_mhc_post_collapse_norm` can fuse BF16 TP all-reduce +
    /// `mhc_post_collapse_norm` in a single RDMA-overlapped GPU kernel for `(rows, hidden, hc_mult)`.
    fn supports_fused_all_reduce_mhc(&self, _rows: usize, _hidden: usize, _hc_mult: usize) -> bool {
        false
    }

    /// Single-launch fused BF16 TP all-reduce + mHC post+collapse+RMSNorm (preloads `residual`,
    /// `comb/post/pre`, and `norm_w` during RDMA wire flight; triggers PDL `griddep_launch()`).
    fn all_reduce_mhc_post_collapse_norm(
        &self,
        _stream: CudaStream,
        _args: &AllReduceMhcArgs,
    ) -> Result<()> {
        Err(EngineError::Unimplemented(
            "CommBackend::all_reduce_mhc_post_collapse_norm",
        ))
    }

    /// Single-launch fused BF16 TP all-reduce + unshifted mHC post residual update.
    fn all_reduce_mhc_post_update(
        &self,
        _stream: CudaStream,
        _args: &AllReduceMhcPostUpdateArgs,
    ) -> Result<()> {
        Err(EngineError::Unimplemented(
            "CommBackend::all_reduce_mhc_post_update",
        ))
    }

    /// Returns `true` when `all_reduce_mhc_piggyback_post_collapse_norm` can piggyback TP=2
    /// `[rows, 28]` FP32 partial mHC mixes onto the BF16 sublayer all-reduce and run Sinkhorn
    /// finalize + mHC post+collapse+RMSNorm in a single RDMA-overlapped GPU kernel.
    fn supports_fused_all_reduce_mhc_piggyback(
        &self,
        _rows: usize,
        _hidden: usize,
        _hc_mult: usize,
    ) -> bool {
        false
    }

    /// Single-launch fused BF16 TP=2 all-reduce + piggybacked partial-mHC reduction + in-SMEM
    /// 16-lane Sinkhorn-Knopp finalize + mHC post+collapse+RMSNorm (`griddep_launch()`).
    fn all_reduce_mhc_piggyback_post_collapse_norm(
        &self,
        _stream: CudaStream,
        _args: &AllReduceMhcPiggybackArgs,
    ) -> Result<()> {
        Err(EngineError::Unimplemented(
            "CommBackend::all_reduce_mhc_piggyback_post_collapse_norm",
        ))
    }

    /// Returns `true` when this backend supports single-launch 4-slot 2-in-flight pipelined
    /// prefill RoCE BF16 all-reduce + mHC post+collapse+RMSNorm (+ optional next mixes).
    fn supports_fused_prefill_all_reduce_mhc(
        &self,
        _rows: usize,
        _hidden: usize,
        _hc_mult: usize,
    ) -> bool {
        false
    }

    /// Single-launch 4-slot 2-in-flight pipelined prefill RoCE BF16 all-reduce + mHC
    /// post+collapse+RMSNorm (+ optional next mixes, replicated or TP=2 sharded).
    fn all_reduce_mhc_post_collapse_norm_and_mixes_prefill(
        &self,
        _stream: CudaStream,
        _args: &AllReduceMhcPrefillArgs,
    ) -> Result<()> {
        Err(EngineError::Unimplemented(
            "CommBackend::all_reduce_mhc_post_collapse_norm_and_mixes_prefill",
        ))
    }
}
