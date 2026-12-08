// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use dsv4_core::{EngineError, Result};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};

extern "C" {
    pub fn dsv4_cuda_error_string(code: c_int) -> *const c_char;
    pub fn dsv4_cuda_device_count(out_count: *mut c_int) -> c_int;
    pub fn dsv4_cuda_get_device(out_dev: *mut c_int) -> c_int;
    pub fn dsv4_cuda_set_device(dev: c_int) -> c_int;
    pub fn dsv4_cuda_device_synchronize() -> c_int;
    pub fn dsv4_cuda_sm_count(dev: c_int, out_sms: *mut c_int) -> c_int;
    pub fn dsv4_cuda_compute_capability(
        dev: c_int,
        out_major: *mut c_int,
        out_minor: *mut c_int,
    ) -> c_int;
    pub fn dsv4_cuda_mem_info(out_free: *mut usize, out_total: *mut usize) -> c_int;

    pub fn dsv4_cuda_stream_priority_range(
        out_least: *mut c_int,
        out_greatest: *mut c_int,
    ) -> c_int;
    pub fn dsv4_cuda_stream_create(out_stream: *mut u64) -> c_int;
    pub fn dsv4_cuda_stream_create_with_priority(priority: c_int, out_stream: *mut u64) -> c_int;
    pub fn dsv4_cuda_stream_destroy(stream: u64) -> c_int;
    pub fn dsv4_cuda_stream_sync(stream: u64) -> c_int;
    pub fn dsv4_cuda_stream_wait_event(stream: u64, event: u64) -> c_int;
    pub fn dsv4_cuda_stream_wait_event_external(stream: u64, event: u64) -> c_int;
    pub fn dsv4_cuda_stream_is_capturing(stream: u64, out_capturing: *mut c_int) -> c_int;
    pub fn dsv4_cuda_launch_host_func(
        stream: u64,
        func: extern "C" fn(*mut c_void),
        user_data: *mut c_void,
    ) -> c_int;

    pub fn dsv4_cuda_event_create(enable_timing: c_int, out_event: *mut u64) -> c_int;
    pub fn dsv4_cuda_event_destroy(event: u64) -> c_int;
    pub fn dsv4_cuda_event_record(event: u64, stream: u64) -> c_int;
    pub fn dsv4_cuda_event_record_external(event: u64, stream: u64) -> c_int;
    pub fn dsv4_cuda_event_sync(event: u64) -> c_int;
    pub fn dsv4_cuda_event_query(event: u64, out_done: *mut c_int) -> c_int;
    pub fn dsv4_cuda_event_elapsed_ms(
        start_event: u64,
        end_event: u64,
        out_ms: *mut f32,
    ) -> c_int;

    pub fn dsv4_cuda_malloc(bytes: usize, out_ptr: *mut u64) -> c_int;
    pub fn dsv4_cuda_free(ptr: u64) -> c_int;
    pub fn dsv4_cuda_memset_async(dst: u64, val: c_int, bytes: usize, stream: u64) -> c_int;
    pub fn dsv4_cuda_memcpy_h2d(dst: u64, src: *const c_void, bytes: usize) -> c_int;
    pub fn dsv4_cuda_memcpy_d2h(dst: *mut c_void, src: u64, bytes: usize) -> c_int;
    pub fn dsv4_cuda_memcpy_d2d(dst: u64, src: u64, bytes: usize) -> c_int;
    pub fn dsv4_cuda_memcpy_h2d_async(
        dst: u64,
        src: *const c_void,
        bytes: usize,
        stream: u64,
    ) -> c_int;
    pub fn dsv4_cuda_memcpy_d2h_async(
        dst: *mut c_void,
        src: u64,
        bytes: usize,
        stream: u64,
    ) -> c_int;
    pub fn dsv4_cuda_memcpy_d2d_async(
        dst: u64,
        src: u64,
        bytes: usize,
        stream: u64,
    ) -> c_int;
    pub fn dsv4_cuda_host_alloc_uva(
        bytes: usize,
        out_host_ptr: *mut *mut c_void,
        out_dev_ptr: *mut u64,
    ) -> c_int;
    pub fn dsv4_cuda_host_free(host_ptr: *mut c_void) -> c_int;

    pub fn dsv4_cuda_graph_capture_begin(stream: u64, relaxed: c_int) -> c_int;
    pub fn dsv4_cuda_graph_capture_end_instantiate(stream: u64, out_exec: *mut u64) -> c_int;
    pub fn dsv4_cuda_graph_launch(exec: u64, stream: u64) -> c_int;
    pub fn dsv4_cuda_graph_exec_destroy(exec: u64) -> c_int;

    pub fn dsv4_cuda_green_ctx_create(
        device: c_int,
        min_sm_count: c_uint,
        out_ctx: *mut u64,
        out_stream: *mut u64,
        out_actual_sms: *mut c_int,
        out_is_green: *mut c_int,
    ) -> c_int;
    pub fn dsv4_cuda_green_ctx_destroy(ctx: u64, stream: u64) -> c_int;

    pub fn dsv4_cuda_launch_kernel_pdl(
        func: *const c_void,
        gx: u32,
        gy: u32,
        gz: u32,
        bx: u32,
        by: u32,
        bz: u32,
        args: *mut *mut c_void,
        smem: usize,
        stream: u64,
        enable_pdl: c_int,
    ) -> c_int;

    pub fn dsv4_cuda_l2_prefetch_ranges(
        ptrs: *const u64,
        sizes: *const u64,
        count: c_int,
        chunk_bytes: c_int,
        blocks: c_int,
        delay_ns: i64,
        wave_ns: i64,
        stream: u64,
    ) -> c_int;

    pub fn dsv4_cuda_l2_cache_size(dev: c_int, out_bytes: *mut c_int) -> c_int;
    pub fn dsv4_cuda_max_persisting_l2_cache_size(dev: c_int, out_bytes: *mut c_int) -> c_int;
    pub fn dsv4_cuda_max_access_policy_window_size(dev: c_int, out_bytes: *mut c_int) -> c_int;
    pub fn dsv4_cuda_set_persisting_l2_cache_size(bytes: usize) -> c_int;
    pub fn dsv4_cuda_get_persisting_l2_cache_size(out_bytes: *mut usize) -> c_int;
    pub fn dsv4_cuda_reset_persisting_l2_cache() -> c_int;
    pub fn dsv4_cuda_stream_set_access_policy_window(
        stream: u64,
        base_ptr: u64,
        num_bytes: usize,
        hit_ratio: f32,
        hit_prop: c_int,
        miss_prop: c_int,
    ) -> c_int;
}

pub fn check_cuda(op: &str, code: c_int) -> Result<()> {
    if code == 0 {
        return Ok(());
    }
    let message = unsafe {
        let p = dsv4_cuda_error_string(code);
        if p.is_null() {
            "unknown CUDA error".to_owned()
        } else {
            CStr::from_ptr(p).to_string_lossy().into_owned()
        }
    };
    Err(EngineError::Cuda {
        op: op.to_owned(),
        code,
        message,
    })
}
