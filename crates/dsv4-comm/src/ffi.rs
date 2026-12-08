// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use dsv4_core::{DType, EngineError, Result};
use std::ffi::{c_char, c_int, c_void, CStr};

pub const ROCE_ABI_VERSION: i32 = 5;
pub const ROCE_SLOTS: usize = 4;
pub const PACK_BYTES: usize = 16;
pub const MARKOV_MAX_REQS: usize = 32;
pub const MARKOV_SCRATCH_BYTES: usize = 65536;
pub const ROCE_HCTRL_SLOT_BYTES: usize = 65536;
pub const ROCE_HCTRL_FALLBACK_LEN: u32 = u32::MAX;

pub const DTYPE_BF16: c_int = 0;
pub const DTYPE_F16: c_int = 1;
pub const DTYPE_F32: c_int = 2;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Dsv4RoceDeviceDesc {
    pub recv_base: u64,
    pub flag_base: u64,
    pub send_base: u64,
    pub ctrl_base: u64,
    pub slot_bytes: u64,
    pub epoch_addr: u64,
    pub poison_addr: u64,
    pub spin_limit: u64,
    pub world_size: u32,
    pub rank: u32,
    pub hca_count: u32,
    pub reserved: u32,
}

#[repr(C)]
pub struct Dsv4RoceCtx {
    _private: [u8; 0],
}

extern "C" {
    // RDMA proxy (csrc/roce_proxy.c)
    pub fn dsv4_roce_abi_version() -> c_int;
    pub fn dsv4_roce_blob_bytes() -> u64;
    pub fn dsv4_roce_layout(world: c_int, slot_bytes: u64, out: *mut u64) -> c_int;
    pub fn dsv4_roce_create(
        world: c_int,
        rank: c_int,
        hca_names: *const *const c_char,
        n_hca: c_int,
        gid_index: c_int,
        pinned_cpu: c_int,
        region: *mut c_void,
        region_bytes: u64,
        slot_bytes: u64,
        err: *mut c_char,
        err_len: u64,
    ) -> *mut Dsv4RoceCtx;
    pub fn dsv4_roce_local_blob(c: *mut Dsv4RoceCtx, out: *mut c_void, out_len: u64) -> c_int;
    pub fn dsv4_roce_connect(c: *mut Dsv4RoceCtx, blobs: *const c_void, blobs_len: u64) -> c_int;
    pub fn dsv4_roce_start(c: *mut Dsv4RoceCtx) -> c_int;
    pub fn dsv4_roce_park_quiescent(c: *mut Dsv4RoceCtx);
    pub fn dsv4_roce_wake_quiescent(c: *mut Dsv4RoceCtx);
    pub fn dsv4_roce_is_parked(c: *mut Dsv4RoceCtx) -> c_int;
    pub fn dsv4_roce_failed(c: *mut Dsv4RoceCtx) -> c_int;
    pub fn dsv4_roce_error(c: *mut Dsv4RoceCtx) -> *const c_char;
    pub fn dsv4_roce_stat(c: *mut Dsv4RoceCtx, which: c_int) -> u64;
    pub fn dsv4_roce_hca_stat(c: *mut Dsv4RoceCtx, hca: c_int, which: c_int) -> u64;
    pub fn dsv4_roce_hctrl_send(
        c: *mut Dsv4RoceCtx,
        data: *const c_void,
        len: u32,
        seq: u32,
    ) -> c_int;
    pub fn dsv4_roce_hctrl_try_recv(
        c: *mut Dsv4RoceCtx,
        expected_seq: u32,
        out_buf: *mut c_void,
        out_cap: u32,
        out_len: *mut u32,
    ) -> c_int;
    pub fn dsv4_roce_destroy(c: *mut Dsv4RoceCtx);

    // CUDA kernels & runtime wrappers (csrc/roce_*.cu, comm_cuda_rt.cu, markov_walk.cu)
    pub fn dsv4_comm_launch_allreduce(
        dtype: c_int,
        input_addr: u64,
        output_addr: u64,
        size_packs: u32,
        nbytes: u32,
        world_size: c_int,
        rank: c_int,
        hca_count: c_int,
        skip_stage: c_int,
        recv_base: u64,
        flag_base: u64,
        send_base: u64,
        ctrl_base: u64,
        slot_bytes: u64,
        epoch_addr: u64,
        stage_counter_addr: u64,
        tail_counter_addr: u64,
        poison_addr: u64,
        spin_limit: u32,
        grid_blocks: u32,
        threads: u32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_comm_launch_allreduce_mhc_post_collapse_norm(
        x_bf16_addr: u64,
        residual_bf16_addr: u64,
        comb_f32_addr: u64,
        post_f32_addr: u64,
        pre_f32_addr: u64,
        norm_w_bf16_addr: u64,
        residual_out_bf16_addr: u64,
        layer_input_bf16_addr: u64,
        eps: f32,
        rows: u32,
        nbytes: u32,
        world_size: c_int,
        rank: c_int,
        hca_count: c_int,
        recv_base: u64,
        flag_base: u64,
        send_base: u64,
        ctrl_base: u64,
        slot_bytes: u64,
        epoch_addr: u64,
        stage_counter_addr: u64,
        tail_counter_addr: u64,
        poison_addr: u64,
        spin_limit: u32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_comm_launch_allreduce_mhc_post_update(
        x_bf16_addr: u64,
        residual_bf16_addr: u64,
        comb_f32_addr: u64,
        post_f32_addr: u64,
        residual_out_bf16_addr: u64,
        rows: u32,
        nbytes: u32,
        world_size: c_int,
        rank: c_int,
        hca_count: c_int,
        recv_base: u64,
        flag_base: u64,
        send_base: u64,
        ctrl_base: u64,
        slot_bytes: u64,
        epoch_addr: u64,
        stage_counter_addr: u64,
        tail_counter_addr: u64,
        poison_addr: u64,
        spin_limit: u32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_comm_launch_allreduce_mhc_piggyback_post_collapse_norm(
        x_bf16_addr: u64,
        residual_bf16_addr: u64,
        mhc_part_f32_addr: u64,
        hc_scale_f32_addr: u64,
        hc_base_f32_addr: u64,
        norm_w_bf16_addr: u64,
        residual_out_bf16_addr: u64,
        layer_input_bf16_addr: u64,
        eps: f32,
        rms_eps: f32,
        hc_eps: f32,
        hc_post_alpha: f32,
        sinkhorn_iters: c_int,
        rows: u32,
        nbytes: u32,
        world_size: c_int,
        rank: c_int,
        hca_count: c_int,
        recv_base: u64,
        flag_base: u64,
        send_base: u64,
        ctrl_base: u64,
        slot_bytes: u64,
        epoch_addr: u64,
        stage_counter_addr: u64,
        tail_counter_addr: u64,
        poison_addr: u64,
        spin_limit: u32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_comm_launch_pipelined_allreduce_mhc_prefill(
        x_bf16_addr: u64,
        residual_bf16_addr: u64,
        comb_f32_addr: u64,
        post_f32_addr: u64,
        pre_f32_addr: u64,
        norm_w_bf16_addr: u64,
        residual_out_bf16_addr: u64,
        layer_input_bf16_addr: u64,
        hc_fn_f32_addr: u64,
        hc_scale_f32_addr: u64,
        hc_base_f32_addr: u64,
        out_pre_f32_addr: u64,
        out_post_f32_addr: u64,
        out_comb_f32_addr: u64,
        out_mhc_part_f32_addr: u64,
        fn_tp_sharded: c_int,
        rows: u32,
        hidden: c_int,
        rms_eps: f32,
        hc_eps: f32,
        hc_post_alpha: f32,
        sinkhorn_iters: c_int,
        world_size: c_int,
        rank: c_int,
        hca_count: c_int,
        recv_base: u64,
        flag_base: u64,
        send_base: u64,
        ctrl_base: u64,
        slot_bytes: u64,
        epoch_addr: u64,
        stage_counters_base: u64,
        tail_counter_addr: u64,
        tile_counters_base: u64,
        kpart_f32_addr: u64,
        poison_addr: u64,
        spin_limit: u32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_comm_launch_allgather(
        input_addr: u64,
        output_addr: u64,
        shard_packs: u32,
        nbytes: u32,
        row_packs: u32,
        world_size: c_int,
        rank: c_int,
        hca_count: c_int,
        recv_base: u64,
        flag_base: u64,
        send_base: u64,
        ctrl_base: u64,
        slot_bytes: u64,
        epoch_addr: u64,
        stage_counter_addr: u64,
        tail_counter_addr: u64,
        poison_addr: u64,
        spin_limit: u32,
        grid_blocks: u32,
        threads: u32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_comm_launch_allgather_bytes(
        input_addr: u64,
        output_addr: u64,
        raw_bytes: u32,
        padded_bytes: u32,
        world_size: c_int,
        rank: c_int,
        hca_count: c_int,
        recv_base: u64,
        flag_base: u64,
        send_base: u64,
        ctrl_base: u64,
        slot_bytes: u64,
        epoch_addr: u64,
        stage_counter_addr: u64,
        tail_counter_addr: u64,
        poison_addr: u64,
        spin_limit: u32,
        grid_blocks: u32,
        threads: u32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_comm_launch_pipelined_allreduce(
        dtype: c_int,
        input_addr: u64,
        output_addr: u64,
        size_packs: u32,
        world_size: c_int,
        rank: c_int,
        hca_count: c_int,
        recv_base: u64,
        flag_base: u64,
        send_base: u64,
        ctrl_base: u64,
        slot_bytes: u64,
        epoch_addr: u64,
        stage_counters_base: u64,
        tail_counter_addr: u64,
        poison_addr: u64,
        spin_limit: u32,
        grid_blocks: u32,
        threads: u32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_comm_launch_pipelined_allgather(
        input_addr: u64,
        output_addr: u64,
        shard_packs: u32,
        row_packs: u32,
        world_size: c_int,
        rank: c_int,
        hca_count: c_int,
        recv_base: u64,
        flag_base: u64,
        send_base: u64,
        ctrl_base: u64,
        slot_bytes: u64,
        epoch_addr: u64,
        stage_counters_base: u64,
        tail_counter_addr: u64,
        poison_addr: u64,
        spin_limit: u32,
        grid_blocks: u32,
        threads: u32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_comm_launch_pipelined_allgather_bytes(
        input_addr: u64,
        output_addr: u64,
        raw_bytes: u64,
        world_size: c_int,
        rank: c_int,
        hca_count: c_int,
        recv_base: u64,
        flag_base: u64,
        send_base: u64,
        ctrl_base: u64,
        slot_bytes: u64,
        epoch_addr: u64,
        stage_counters_base: u64,
        tail_counter_addr: u64,
        poison_addr: u64,
        spin_limit: u32,
        grid_blocks: u32,
        threads: u32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_comm_launch_broadcast_i32(
        buf_addr: u64,
        count: u32,
        padded_bytes: u32,
        root_rank: c_int,
        world_size: c_int,
        rank: c_int,
        hca_count: c_int,
        recv_base: u64,
        flag_base: u64,
        send_base: u64,
        ctrl_base: u64,
        slot_bytes: u64,
        epoch_addr: u64,
        stage_counter_addr: u64,
        tail_counter_addr: u64,
        poison_addr: u64,
        spin_limit: u32,
        grid_blocks: u32,
        threads: u32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_comm_local_greedy_argmax(
        dtype: c_int,
        local_logits: u64,
        vocab_offset: u64,
        local_vocab: u64,
        rows: u64,
        out_pairs: u64,
        out_token_ids: u64,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_comm_local_greedy_argmax_split(
        dtype: c_int,
        local_logits: u64,
        vocab_offset: u64,
        local_vocab: u64,
        rows: u64,
        splits: u32,
        out_partials: u64,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_comm_launch_oneshot_argmax(
        partials: u64,
        rows: u32,
        splits: u32,
        padded_bytes: u32,
        vocab_offset: i32,
        out_token_ids: u64,
        world_size: c_int,
        rank: c_int,
        hca_count: c_int,
        recv_base: u64,
        flag_base: u64,
        send_base: u64,
        ctrl_base: u64,
        slot_bytes: u64,
        epoch_addr: u64,
        stage_counter_addr: u64,
        tail_counter_addr: u64,
        poison_addr: u64,
        spin_limit: u32,
        stream_raw: u64,
    ) -> c_int;

    pub fn dsv4_comm_host_alloc_uva(
        bytes: usize,
        out_host: *mut *mut c_void,
        out_dev: *mut u64,
    ) -> c_int;
    pub fn dsv4_comm_host_free(host: *mut c_void) -> c_int;
    pub fn dsv4_comm_device_malloc_zero(bytes: usize, out_dev: *mut u64) -> c_int;
    pub fn dsv4_comm_device_free(dev: u64) -> c_int;
    pub fn dsv4_comm_memcpy_d2d_async(dst: u64, src: u64, bytes: usize, stream_raw: u64) -> c_int;
    #[cfg(test)]
    pub fn dsv4_comm_memcpy_h2d(dst: u64, src: *const c_void, bytes: usize) -> c_int;
    #[cfg(test)]
    pub fn dsv4_comm_memcpy_d2h(dst: *mut c_void, src: u64, bytes: usize) -> c_int;
    #[cfg(test)]
    pub fn dsv4_comm_stream_create(out_stream: *mut u64) -> c_int;
    #[cfg(test)]
    pub fn dsv4_comm_stream_destroy(stream_raw: u64) -> c_int;
    pub fn dsv4_comm_stream_sync(stream_raw: u64) -> c_int;
    pub fn dsv4_comm_stream_capture_id(stream_raw: u64, out_id: *mut u64) -> c_int;
    pub fn dsv4_comm_event_create(out_event: *mut u64) -> c_int;
    pub fn dsv4_comm_event_destroy(event_raw: u64) -> c_int;
    pub fn dsv4_comm_event_record(event_raw: u64, stream_raw: u64) -> c_int;
    pub fn dsv4_comm_stream_wait_event(stream_raw: u64, event_raw: u64) -> c_int;
    pub fn dsv4_comm_preload_kernels() -> c_int;
    pub fn dsv4_comm_markov_walk_preload() -> c_int;
    pub fn dsv4_comm_launch_markov_walk_greedy(
        base_logits_bf16: u64,
        step0_bias_bf16: u64,
        anchor_tokens_dev: u64,
        markov_embed_bf16: u64,
        markov_head_weights: u64,
        markov_head_scales: u64,
        req_n_spec_dev: u64,
        req_row_offsets_dev: u64,
        out_tokens_dev: u64,
        out_log_q_max_dev: u64,
        scratch_dev: u64,
        num_reqs: i32,
        max_n_spec: i32,
        markov_rank: i32,
        vocab_size: i32,
        vocab_offset: i32,
        local_vocab: i32,
        head_fmt: i32,
        roce_desc: *const Dsv4RoceDeviceDesc,
        stream_raw: u64,
    ) -> c_int;
    #[cfg(test)]
    pub fn dsv4_comm_stream_begin_capture(stream_raw: u64) -> c_int;
    #[cfg(test)]
    pub fn dsv4_comm_stream_end_capture_instantiate(stream_raw: u64, out_exec: *mut u64) -> c_int;
    #[cfg(test)]
    pub fn dsv4_comm_graph_launch(exec_raw: u64, stream_raw: u64) -> c_int;
    #[cfg(test)]
    pub fn dsv4_comm_graph_destroy(exec_raw: u64) -> c_int;
    pub fn dsv4_comm_is_integrated_gpu(out_integrated: *mut c_int) -> c_int;
    pub fn dsv4_comm_cuda_err_str(code: c_int) -> *const c_char;
}

pub fn cuda_check(code: c_int, op: &str) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let msg = unsafe {
        let p = dsv4_comm_cuda_err_str(code);
        if p.is_null() {
            "unknown CUDA error".to_owned()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    Err(EngineError::Cuda {
        op: op.to_owned(),
        code,
        message: msg,
    })
}

pub fn dtype_to_tag(dtype: DType) -> Result<c_int> {
    match dtype {
        DType::Bf16 => Ok(DTYPE_BF16),
        DType::F16 => Ok(DTYPE_F16),
        DType::F32 => Ok(DTYPE_F32),
        other => Err(EngineError::Comm {
            op: "dtype_to_tag".to_owned(),
            reason: format!("unsupported collective dtype {other}"),
        }),
    }
}
