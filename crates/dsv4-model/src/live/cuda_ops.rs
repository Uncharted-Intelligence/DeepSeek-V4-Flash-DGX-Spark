// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

use super::config::DEFAULT_GREEN_CTX_SMS;
use crate::cuda_graph::CudaGraphOps;
use dsv4_core::{DevicePtr, Result};
use dsv4_cuda::{CudaEvent, CudaGraphExec, CudaStream, GreenCtx, GreenSideStream};
use std::sync::Mutex;

extern "C" {
    fn cudaMemcpy2DAsync(
        dst: *mut std::ffi::c_void,
        dpitch: usize,
        src: *const std::ffi::c_void,
        spitch: usize,
        width: usize,
        height: usize,
        kind: i32,
        stream: *mut std::ffi::c_void,
    ) -> i32;
}

/// Real CUDA stream/event/graph driver backed by `dsv4-cuda` + SM-partitioned `GreenCtx` side stream.
pub struct RealCudaGraphOps {
    main_stream: CudaStream,
    side_green: GreenSideStream,
    owned_events: Mutex<Vec<CudaEvent>>,
}

impl RealCudaGraphOps {
    pub fn new(device: i32) -> Result<Self> {
        Self::new_with_side_sms(device, DEFAULT_GREEN_CTX_SMS)
    }

    pub fn new_with_side_sms(device: i32, side_sms: u32) -> Result<Self> {
        dsv4_cuda::set_device(device)?;
        let main_stream = CudaStream::create()?;
        let side_green = GreenCtx::create_side_stream(device, side_sms)?;
        Ok(Self {
            main_stream,
            side_green,
            owned_events: Mutex::new(Vec::new()),
        })
    }

    pub fn is_green_ctx(&self) -> bool {
        self.side_green.is_green
    }

    pub fn green_ctx_sms(&self) -> usize {
        self.side_green.actual_sms
    }
}

impl CudaGraphOps for RealCudaGraphOps {
    fn main_stream(&self) -> CudaStream {
        self.main_stream
    }

    fn side_stream(&self) -> CudaStream {
        self.side_green.stream
    }

    fn begin_capture(&self, stream: CudaStream) -> Result<()> {
        stream.begin_capture_relaxed()
    }

    fn end_capture_instantiate(&self, stream: CudaStream) -> Result<CudaGraphExec> {
        stream.end_capture_instantiate()
    }

    fn launch_graph(&self, exec: CudaGraphExec, stream: CudaStream) -> Result<()> {
        exec.launch(stream)
    }

    fn destroy_graph(&self, exec: CudaGraphExec) -> Result<()> {
        exec.destroy()
    }

    fn create_event(&self) -> Result<CudaEvent> {
        let ev = CudaEvent::create()?;
        if let Ok(mut guard) = self.owned_events.lock() {
            guard.push(ev);
        }
        Ok(ev)
    }

    fn record_event(&self, event: CudaEvent, stream: CudaStream) -> Result<()> {
        event.record(stream)
    }

    fn stream_wait_event(&self, stream: CudaStream, event: CudaEvent) -> Result<()> {
        stream.wait_event(event)
    }

    fn synchronize_stream(&self, stream: CudaStream) -> Result<()> {
        stream.sync()
    }

    fn copy_d2d(
        &self,
        stream: CudaStream,
        dst: DevicePtr,
        src: DevicePtr,
        bytes: usize,
    ) -> Result<()> {
        dsv4_cuda::memcpy_d2d_async(dst, src, bytes, stream)
    }

    fn copy_d2d_2d(
        &self,
        stream: CudaStream,
        dst: DevicePtr,
        dst_pitch: usize,
        src: DevicePtr,
        src_pitch: usize,
        width_bytes: usize,
        height: usize,
    ) -> Result<()> {
        if width_bytes == 0 || height == 0 {
            return Ok(());
        }
        // `cudaMemcpyDeviceToDevice == 3`; CUDA-graph capturable single 2D copy node.
        let code = unsafe {
            cudaMemcpy2DAsync(
                dst.0 as *mut std::ffi::c_void,
                dst_pitch,
                src.0 as *const std::ffi::c_void,
                src_pitch,
                width_bytes,
                height,
                3,
                stream.0 as *mut std::ffi::c_void,
            )
        };
        dsv4_cuda::ffi::check_cuda("cudaMemcpy2DAsync(D2D)", code)
    }

    fn synchronize_event(&self, event: CudaEvent) -> Result<()> {
        event.sync()
    }
}

impl Drop for RealCudaGraphOps {
    fn drop(&mut self) {
        let _ = self.main_stream.sync();
        let _ = self.side_green.stream.sync();
        if let Ok(mut guard) = self.owned_events.lock() {
            for ev in guard.drain(..) {
                let _ = ev.destroy();
            }
        }
        let _ = self.main_stream.destroy();
    }
}
