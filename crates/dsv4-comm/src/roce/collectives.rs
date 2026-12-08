// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use super::{align_up, grid_blocks, RoceOneshotComm};
use crate::ffi::{self, PACK_BYTES};
use dsv4_core::{DType, DevicePtr, EngineError, Result};
use dsv4_cuda::CudaStream;

fn memcpy_d2d(dst: u64, src: u64, bytes: usize, stream: CudaStream, label: &str) -> Result<()> {
    ffi::cuda_check(
        unsafe { ffi::dsv4_comm_memcpy_d2d_async(dst, src, bytes, stream.0) },
        label,
    )
}

fn check_unaligned_strided(send_bytes: usize, row_bytes: usize) -> Result<()> {
    if row_bytes != send_bytes {
        return Err(EngineError::Comm {
            op: "all_gather_strided".to_owned(),
            reason: "unaligned strided last-dim gather requires 16B-aligned row_bytes".to_owned(),
        });
    }
    Ok(())
}

impl RoceOneshotComm {
    /// Execute one-shot all-reduce reading local data directly from `send[slot]`
    /// (epilogue mailbox path) and writing reduced output to `out_buf`.
    pub fn all_reduce_from_mailbox(
        &self,
        stream: CudaStream,
        out_buf: DevicePtr,
        num_elems: usize,
        dtype: DType,
    ) -> Result<()> {
        self.all_reduce_impl(stream, out_buf, out_buf, num_elems, dtype, true)
    }

    pub fn all_reduce_out(
        &self,
        stream: CudaStream,
        in_buf: DevicePtr,
        out_buf: DevicePtr,
        num_elems: usize,
        dtype: DType,
    ) -> Result<()> {
        self.all_reduce_impl(stream, in_buf, out_buf, num_elems, dtype, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_allreduce_kernel(
        &self,
        stream: CudaStream,
        tag: i32,
        src_addr: u64,
        dst_addr: u64,
        size_packs: u32,
        padded_bytes: u32,
        use_skip: i32,
        label: &str,
    ) -> Result<()> {
        let blocks = grid_blocks(size_packs as usize, self.threads, self.max_blocks);
        let (stage_c, tail_c) = self.counter_addrs(blocks);
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_comm_launch_allreduce(
                    tag,
                    src_addr,
                    dst_addr,
                    size_packs,
                    padded_bytes,
                    self.tp_size as i32,
                    self.tp_rank as i32,
                    self.hca_names.len() as i32,
                    use_skip,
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
                    blocks,
                    self.threads,
                    stream.0,
                )
            },
            label,
        )
    }

    fn all_reduce_pipelined(
        &self,
        stream: CudaStream,
        tag: i32,
        in_buf: DevicePtr,
        out_buf: DevicePtr,
        raw_bytes: usize,
    ) -> Result<u32> {
        let total_packs = raw_bytes / PACK_BYTES;
        let total_packs_u32 = u32::try_from(total_packs).map_err(|_| {
            EngineError::Capacity(format!("all_reduce {raw_bytes} bytes overflows u32 packs"))
        })?;
        let slot_packs = self.slot_bytes / PACK_BYTES;
        let num_chunks = ((total_packs + slot_packs - 1) / slot_packs) as u32;
        let blocks = grid_blocks(slot_packs, self.threads, self.max_blocks);
        let (stage_c, tail_c) = self.counter_addrs(blocks);
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_comm_launch_pipelined_allreduce(
                    tag,
                    in_buf.0,
                    out_buf.0,
                    total_packs_u32,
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
                    blocks,
                    self.threads,
                    stream.0,
                )
            },
            "dsv4_comm_launch_pipelined_allreduce",
        )?;
        Ok(num_chunks)
    }

    fn all_reduce_unaligned_chunked(
        &self,
        stream: CudaStream,
        tag: i32,
        in_buf: DevicePtr,
        out_buf: DevicePtr,
        raw_bytes: usize,
        elem_bytes: usize,
    ) -> Result<u32> {
        let max_chunk_bytes = (self.slot_bytes / elem_bytes) * elem_bytes;
        let mut off = 0usize;
        let mut ops = 0u32;
        while off < raw_bytes {
            let c_raw = (raw_bytes - off).min(max_chunk_bytes);
            let c_pad = align_up(c_raw, PACK_BYTES);
            let c_packs = (c_pad / PACK_BYTES) as u32;
            memcpy_d2d(
                self.align_scratch_in,
                in_buf.0 + off as u64,
                c_raw,
                stream,
                "memcpy_d2d(align_in_chunk)",
            )?;
            self.launch_allreduce_kernel(
                stream,
                tag,
                self.align_scratch_in,
                self.align_scratch_out,
                c_packs,
                c_pad as u32,
                0,
                "dsv4_comm_launch_allreduce(unaligned_chunk)",
            )?;
            memcpy_d2d(
                out_buf.0 + off as u64,
                self.align_scratch_out,
                c_raw,
                stream,
                "memcpy_d2d(align_out_chunk)",
            )?;
            off += c_raw;
            ops += 1;
        }
        Ok(ops)
    }

    pub(super) fn all_reduce_impl(
        &self,
        stream: CudaStream,
        in_buf: DevicePtr,
        out_buf: DevicePtr,
        num_elems: usize,
        dtype: DType,
        skip_stage: bool,
    ) -> Result<()> {
        if num_elems == 0 {
            return Ok(());
        }
        let tag = ffi::dtype_to_tag(dtype)?;
        let raw_bytes = num_elems * dtype.byte_size();
        let padded_bytes = align_up(raw_bytes, PACK_BYTES);

        if skip_stage {
            if padded_bytes > self.slot_bytes {
                return Err(EngineError::Capacity(format!(
                    "mailbox all_reduce {raw_bytes} bytes exceeds slot_bytes {}",
                    self.slot_bytes
                )));
            }
            if raw_bytes % PACK_BYTES != 0 || out_buf.0 % PACK_BYTES as u64 != 0 {
                return Err(EngineError::Comm {
                    op: "all_reduce_from_mailbox".to_owned(),
                    reason: "mailbox all-reduce requires 16-byte aligned size and output".to_owned(),
                });
            }
        }

        let (mut st, capturing) = self.order_and_begin(stream)?;
        let direct = !skip_stage
            && (raw_bytes % PACK_BYTES == 0)
            && (in_buf.0 % PACK_BYTES as u64 == 0)
            && (out_buf.0 % PACK_BYTES as u64 == 0);

        if !skip_stage && padded_bytes > self.slot_bytes {
            let ops = if direct {
                self.all_reduce_pipelined(stream, tag, in_buf, out_buf, raw_bytes)?
            } else {
                self.all_reduce_unaligned_chunked(
                    stream,
                    tag,
                    in_buf,
                    out_buf,
                    raw_bytes,
                    dtype.byte_size(),
                )?
            };
            return Self::finish_order(&mut st, stream, capturing, ops);
        }

        let (src_addr, dst_addr, use_skip) = if skip_stage {
            (0u64, out_buf.0, 1i32)
        } else if direct {
            (in_buf.0, out_buf.0, 0i32)
        } else {
            memcpy_d2d(
                self.align_scratch_in,
                in_buf.0,
                raw_bytes,
                stream,
                "memcpy_d2d(align_in)",
            )?;
            (self.align_scratch_in, self.align_scratch_out, 0i32)
        };

        self.launch_allreduce_kernel(
            stream,
            tag,
            src_addr,
            dst_addr,
            (padded_bytes / PACK_BYTES) as u32,
            padded_bytes as u32,
            use_skip,
            "dsv4_comm_launch_allreduce",
        )?;

        if !direct && !skip_stage {
            memcpy_d2d(
                out_buf.0,
                self.align_scratch_out,
                raw_bytes,
                stream,
                "memcpy_d2d(align_out)",
            )?;
        }
        Self::finish_order(&mut st, stream, capturing, 1)
    }

    fn all_gather_pipelined(
        &self,
        stream: CudaStream,
        send_buf: DevicePtr,
        recv_buf: DevicePtr,
        send_bytes: usize,
        row_bytes: usize,
        direct: bool,
    ) -> Result<u32> {
        let num_chunks = ((send_bytes + self.slot_bytes - 1) / self.slot_bytes) as u32;
        let blocks = grid_blocks(self.slot_bytes / PACK_BYTES, self.threads, self.max_blocks);
        let (stage_c, tail_c) = self.counter_addrs(blocks);
        if direct {
            let shard_packs = u32::try_from(send_bytes / PACK_BYTES).map_err(|_| {
                EngineError::Capacity(format!("all_gather {send_bytes} bytes overflows u32 packs"))
            })?;
            let row_packs = (row_bytes / PACK_BYTES) as u32;
            ffi::cuda_check(
                unsafe {
                    ffi::dsv4_comm_launch_pipelined_allgather(
                        send_buf.0,
                        recv_buf.0,
                        shard_packs,
                        row_packs,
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
                        blocks,
                        self.threads,
                        stream.0,
                    )
                },
                "dsv4_comm_launch_pipelined_allgather",
            )?;
        } else {
            check_unaligned_strided(send_bytes, row_bytes)?;
            ffi::cuda_check(
                unsafe {
                    ffi::dsv4_comm_launch_pipelined_allgather_bytes(
                        send_buf.0,
                        recv_buf.0,
                        send_bytes as u64,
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
                        blocks,
                        self.threads,
                        stream.0,
                    )
                },
                "dsv4_comm_launch_pipelined_allgather_bytes",
            )?;
        }
        Ok(num_chunks)
    }

    fn all_gather_oneshot(
        &self,
        stream: CudaStream,
        send_buf: DevicePtr,
        recv_buf: DevicePtr,
        send_bytes: usize,
        row_bytes: usize,
        padded: usize,
        direct: bool,
    ) -> Result<()> {
        if direct {
            let shard_packs = (send_bytes / PACK_BYTES) as u32;
            let row_packs = (row_bytes / PACK_BYTES) as u32;
            let blocks = grid_blocks(shard_packs as usize, self.threads, self.max_blocks);
            let (stage_c, tail_c) = self.counter_addrs(blocks);
            ffi::cuda_check(
                unsafe {
                    ffi::dsv4_comm_launch_allgather(
                        send_buf.0,
                        recv_buf.0,
                        shard_packs,
                        send_bytes as u32,
                        row_packs,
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
                        blocks,
                        self.threads,
                        stream.0,
                    )
                },
                "dsv4_comm_launch_allgather(direct)",
            )
        } else {
            check_unaligned_strided(send_bytes, row_bytes)?;
            let shard_packs = (padded / PACK_BYTES) as u32;
            let blocks = grid_blocks(shard_packs as usize, self.threads, self.max_blocks);
            let (stage_c, tail_c) = self.counter_addrs(blocks);
            ffi::cuda_check(
                unsafe {
                    ffi::dsv4_comm_launch_allgather_bytes(
                        send_buf.0,
                        recv_buf.0,
                        send_bytes as u32,
                        padded as u32,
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
                        blocks,
                        self.threads,
                        stream.0,
                    )
                },
                "dsv4_comm_launch_allgather_bytes",
            )
        }
    }

    /// Payloads larger than `slot_bytes` automatically use the 4-slot pipelined chunked kernel.
    pub fn all_gather_strided(
        &self,
        stream: CudaStream,
        send_buf: DevicePtr,
        recv_buf: DevicePtr,
        send_bytes: usize,
        row_bytes: usize,
    ) -> Result<()> {
        if send_bytes == 0 {
            return Ok(());
        }
        let padded = align_up(send_bytes, PACK_BYTES);
        let (mut st, capturing) = self.order_and_begin(stream)?;
        let direct = (send_bytes % PACK_BYTES == 0)
            && row_bytes > 0
            && (row_bytes % PACK_BYTES == 0)
            && (send_bytes % row_bytes == 0)
            && (send_buf.0 % PACK_BYTES as u64 == 0)
            && (recv_buf.0 % PACK_BYTES as u64 == 0);

        if padded > self.slot_bytes {
            let num_chunks = self.all_gather_pipelined(
                stream, send_buf, recv_buf, send_bytes, row_bytes, direct,
            )?;
            return Self::finish_order(&mut st, stream, capturing, num_chunks);
        }

        self.all_gather_oneshot(
            stream, send_buf, recv_buf, send_bytes, row_bytes, padded, direct,
        )?;
        Self::finish_order(&mut st, stream, capturing, 1)
    }

    /// Broadcast `count` `i32` values from `root_rank` (e.g., rank-0 `confgate` verify cap)
    /// in lockstep over the 2-slot RoCE ring (CUDA-graph safe).
    pub fn broadcast_i32_impl(
        &self,
        stream: CudaStream,
        buf: DevicePtr,
        count: usize,
        root_rank: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        if root_rank >= self.tp_size {
            return Err(EngineError::Topology {
                tp_size: self.tp_size,
                tp_rank: root_rank,
                reason: "broadcast root_rank out of bounds".to_owned(),
            });
        }
        let padded_bytes = align_up(count * 4, PACK_BYTES);
        if padded_bytes > self.slot_bytes {
            return Err(EngineError::Capacity(format!(
                "broadcast_i32 {padded_bytes} bytes exceeds slot_bytes {}",
                self.slot_bytes
            )));
        }
        let (mut st, capturing) = self.order_and_begin(stream)?;
        let blocks = grid_blocks(padded_bytes / PACK_BYTES, self.threads, self.max_blocks);
        let (stage_c, tail_c) = self.counter_addrs(blocks);
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_comm_launch_broadcast_i32(
                    buf.0,
                    count as u32,
                    padded_bytes as u32,
                    root_rank as i32,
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
                    blocks,
                    self.threads,
                    stream.0,
                )
            },
            "dsv4_comm_launch_broadcast_i32",
        )?;
        Self::finish_order(&mut st, stream, capturing, 1)
    }

    /// Rank-local greedy argmax for BF16/F16/F32 logits:
    /// 1. Multi-CTA split-V vectorized 128-bit scan across up to 48 SMs -> local partials.
    /// 2. Fused single-CTA RoCE one-shot reduce + 8B/row inline RDMA exchange + cross-rank merge
    ///    straight into `out_token_ids` (2 launches total, exact lowest-ID tie-break).
    pub fn greedy_argmax_typed(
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
        let padded_bytes = align_up(rows * 8, PACK_BYTES);
        if rows > self.argmax_max_rows || padded_bytes > self.slot_bytes {
            return Err(EngineError::Capacity(format!(
                "greedy_argmax rows={rows} ({padded_bytes} B) exceeds limit (argmax_max_rows={}, slot_bytes={})",
                self.argmax_max_rows, self.slot_bytes
            )));
        }
        let tag = ffi::dtype_to_tag(dtype)?;
        let max_splits_by_buf = (self.argmax_partials_cap / rows).max(1);
        let target_splits = if local_vocab < 2048 {
            1
        } else {
            (48 / rows).clamp(1, 32)
        };
        let splits = target_splits.min(max_splits_by_buf).max(1) as u32;

        let (mut st, capturing) = self.order_and_begin(stream)?;
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_comm_local_greedy_argmax_split(
                    tag,
                    local_logits.0,
                    vocab_offset as u64,
                    local_vocab as u64,
                    rows as u64,
                    splits,
                    self.argmax_pairs_dev,
                    stream.0,
                )
            },
            "dsv4_comm_local_greedy_argmax_split",
        )?;

        let (stage_c, tail_c) = self.counter_addrs(1);
        ffi::cuda_check(
            unsafe {
                ffi::dsv4_comm_launch_oneshot_argmax(
                    self.argmax_pairs_dev,
                    rows as u32,
                    splits,
                    padded_bytes as u32,
                    vocab_offset as i32,
                    out_token_ids.0,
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
            "dsv4_comm_launch_oneshot_argmax",
        )?;
        Self::finish_order(&mut st, stream, capturing, 1)
    }

    pub(crate) fn device_desc(&self) -> ffi::Dsv4RoceDeviceDesc {
        ffi::Dsv4RoceDeviceDesc {
            recv_base: self.recv_base(),
            flag_base: self.flag_base(),
            send_base: self.send_base(),
            ctrl_base: self.ctrl_base(),
            slot_bytes: self.slot_bytes as u64,
            epoch_addr: self.epoch_addr(),
            poison_addr: self.poison_addr(),
            spin_limit: self.spin_limit as u64,
            world_size: self.tp_size as u32,
            rank: self.tp_rank as u32,
            hca_count: self.hca_names.len() as u32,
            reserved: 0,
        }
    }

    /// Single-launch persistent TP-sharded greedy DSV4 Markov walk with inline 16 B/req RoCE AG.
    pub fn markov_walk_greedy_impl(
        &self,
        stream: CudaStream,
        args: &crate::MarkovWalkArgs,
    ) -> Result<()> {
        if args.num_reqs == 0 || args.max_n_spec == 0 {
            return Ok(());
        }
        crate::validate_markov_walk_args(args)?;
        let wire_bytes = args.num_reqs * 16;
        if wire_bytes > self.slot_bytes {
            return Err(EngineError::Capacity(format!(
                "markov_walk_greedy wire payload {wire_bytes} B exceeds slot_bytes {}",
                self.slot_bytes
            )));
        }
        let (mut st, capturing) = self.order_and_begin(stream)?;
        let desc = self.device_desc();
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
                    self.markov_scratch_dev,
                    args.num_reqs as i32,
                    args.max_n_spec as i32,
                    args.markov_rank as i32,
                    args.vocab_size as i32,
                    args.vocab_offset as i32,
                    args.local_vocab as i32,
                    crate::markov_head_mode(args),
                    &desc,
                    stream.0,
                )
            },
            "dsv4_comm_launch_markov_walk_greedy",
        )?;
        Self::finish_order(&mut st, stream, capturing, args.max_n_spec as u32)
    }
}
