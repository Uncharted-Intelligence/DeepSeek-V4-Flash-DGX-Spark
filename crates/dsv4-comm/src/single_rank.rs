// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use crate::backend::CommBackend;
use crate::ffi;
use crate::types::{markov_head_mode, validate_markov_walk_args, MarkovWalkArgs};
use dsv4_core::{DType, DevicePtr, Result};
use dsv4_cuda::CudaStream;

/// Zero-cost TP=1 communicator.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopComm;

impl CommBackend for NoopComm {
    fn tp_size(&self) -> usize {
        1
    }

    fn tp_rank(&self) -> usize {
        0
    }

    fn all_reduce_inplace(
        &self,
        _stream: CudaStream,
        _buf: DevicePtr,
        _num_elems: usize,
        _dtype: DType,
    ) -> Result<()> {
        Ok(())
    }

    fn all_gather_bytes(
        &self,
        stream: CudaStream,
        send_buf: DevicePtr,
        recv_buf: DevicePtr,
        send_bytes: usize,
    ) -> Result<()> {
        if send_bytes == 0 || send_buf == recv_buf {
            return Ok(());
        }
        ffi::cuda_check(
            unsafe { ffi::dsv4_comm_memcpy_d2d_async(recv_buf.0, send_buf.0, send_bytes, stream.0) },
            "NoopComm::all_gather_bytes",
        )
    }

    fn greedy_argmax(
        &self,
        stream: CudaStream,
        local_logits: DevicePtr,
        vocab_offset: usize,
        local_vocab: usize,
        rows: usize,
        out_token_ids: DevicePtr,
    ) -> Result<()> {
        self.greedy_argmax_dtype(
            stream,
            local_logits,
            vocab_offset,
            local_vocab,
            rows,
            out_token_ids,
            DType::Bf16,
        )
    }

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
        if rows == 0 {
            return Ok(());
        }
        let tag = ffi::dtype_to_tag(dtype)?;
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_comm_local_greedy_argmax(
                    tag,
                    local_logits.0,
                    vocab_offset as u64,
                    local_vocab as u64,
                    rows as u64,
                    0,
                    out_token_ids.0,
                    stream.0,
                )
            },
            "NoopComm::greedy_argmax",
        )
    }

    fn supports_markov_walk_greedy(&self) -> bool {
        true
    }

    fn markov_walk_greedy(&self, stream: CudaStream, args: &MarkovWalkArgs) -> Result<()> {
        if args.num_reqs == 0 || args.max_n_spec == 0 {
            return Ok(());
        }
        validate_markov_walk_args(args)?;
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_comm_launch_markov_walk_greedy(
                    args.base_logits_bf16.0,
                    args.step0_bias_bf16.0,
                    args.anchor_tokens_dev.0,
                    args.markov_embed_bf16.0,
                    args.markov_head_weights.0,
                    args.markov_head_scales.0,
                    args.req_n_spec_dev.0,
                    args.req_row_offsets_dev.0,
                    args.out_tokens_dev.0,
                    args.out_log_q_max_dev.0,
                    0, // Uses static capture-safe `g_noop_markov_scratch`.
                    args.num_reqs as i32,
                    args.max_n_spec as i32,
                    args.markov_rank as i32,
                    args.vocab_size as i32,
                    args.vocab_offset as i32,
                    args.local_vocab as i32,
                    markov_head_mode(args),
                    std::ptr::null(),
                    stream.0,
                )
            },
            "NoopComm::markov_walk_greedy",
        )
    }
}
