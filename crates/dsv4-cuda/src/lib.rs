// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

pub mod ffi;
pub mod pm_qos;

pub use pm_qos::{
    PmQosGuard, PmQosStatus, DEFAULT_PM_QOS_US, PM_QOS_DEVICE_PATH, PM_QOS_ENV_VAR,
};

use dsv4_core::{DevicePtr, EngineError, Result};
use ffi::check_cuda;
use std::ffi::c_void;
use std::ptr;
use std::sync::OnceLock;

/// Opaque handle to a CUDA stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaStream(pub u64);

impl CudaStream {
    pub const DEFAULT: Self = Self(0);

    pub fn create() -> Result<Self> {
        let mut raw = 0u64;
        check_cuda("cudaStreamCreate", unsafe {
            ffi::dsv4_cuda_stream_create(&mut raw)
        })?;
        Ok(Self(raw))
    }

    pub fn create_with_priority(priority: i32) -> Result<Self> {
        let mut raw = 0u64;
        check_cuda("cudaStreamCreateWithPriority", unsafe {
            ffi::dsv4_cuda_stream_create_with_priority(priority, &mut raw)
        })?;
        Ok(Self(raw))
    }

    pub fn destroy(self) -> Result<()> {
        check_cuda("cudaStreamDestroy", unsafe {
            ffi::dsv4_cuda_stream_destroy(self.0)
        })
    }

    pub fn sync(self) -> Result<()> {
        check_cuda("cudaStreamSynchronize", unsafe {
            ffi::dsv4_cuda_stream_sync(self.0)
        })
    }

    pub fn wait_event(self, event: CudaEvent) -> Result<()> {
        check_cuda("cudaStreamWaitEvent", unsafe {
            ffi::dsv4_cuda_stream_wait_event(self.0, event.0)
        })
    }

    /// Waits on an external event (`cudaEventWaitExternal`), safe inside CUDA graph capture
    /// for cross-stream async dependencies (e.g. async side-stream completion).
    pub fn wait_event_external(self, event: CudaEvent) -> Result<()> {
        check_cuda("cudaStreamWaitEvent(External)", unsafe {
            ffi::dsv4_cuda_stream_wait_event_external(self.0, event.0)
        })
    }

    pub fn record_event(self, event: CudaEvent) -> Result<()> {
        event.record(self)
    }

    /// Records an external event (`cudaEventRecordExternal`), safe inside CUDA graph capture.
    pub fn record_event_external(self, event: CudaEvent) -> Result<()> {
        event.record_external(self)
    }

    pub fn is_capturing(self) -> Result<bool> {
        let mut cap = 0i32;
        check_cuda("cudaStreamIsCapturing", unsafe {
            ffi::dsv4_cuda_stream_is_capturing(self.0, &mut cap)
        })?;
        Ok(cap != 0)
    }

    pub fn begin_capture(self) -> Result<()> {
        check_cuda("cudaStreamBeginCapture", unsafe {
            ffi::dsv4_cuda_graph_capture_begin(self.0, 0)
        })
    }

    pub fn begin_capture_relaxed(self) -> Result<()> {
        check_cuda("cudaStreamBeginCapture(Relaxed)", unsafe {
            ffi::dsv4_cuda_graph_capture_begin(self.0, 1)
        })
    }

    pub fn end_capture_instantiate(self) -> Result<CudaGraphExec> {
        let mut exec = 0u64;
        check_cuda("cudaStreamEndCapture+Instantiate", unsafe {
            ffi::dsv4_cuda_graph_capture_end_instantiate(self.0, &mut exec)
        })?;
        Ok(CudaGraphExec(exec))
    }

    /// Enqueue a host callback via `cudaLaunchHostFunc`.
    ///
    /// # Safety
    /// `user_data` must stay valid until the callback completes on the CUDA host thread.
    pub unsafe fn launch_host_func(
        self,
        func: extern "C" fn(*mut c_void),
        user_data: *mut c_void,
    ) -> Result<()> {
        check_cuda(
            "cudaLaunchHostFunc",
            ffi::dsv4_cuda_launch_host_func(self.0, func, user_data),
        )
    }

    /// Configures a CUDA L2 `cudaAccessPolicyWindow` on this stream for asymmetric L2 pinning
    /// (e.g. persisting hot residual/scratch arenas alongside `L2::evict_first` weight streaming).
    pub fn set_access_policy_window(self, window: L2AccessPolicyWindow) -> Result<()> {
        if !(0.0..=1.0).contains(&window.hit_ratio) {
            return Err(EngineError::Config {
                field: "L2AccessPolicyWindow::hit_ratio".to_owned(),
                reason: format!("hit_ratio ({}) must be in 0.0..=1.0", window.hit_ratio),
            });
        }
        if window.num_bytes > 0 {
            if window.base_ptr.is_null() {
                return Err(EngineError::Config {
                    field: "L2AccessPolicyWindow::base_ptr".to_owned(),
                    reason: "base_ptr must be non-null when num_bytes > 0".to_owned(),
                });
            }
            if window.miss_prop == L2AccessProperty::Persisting {
                return Err(EngineError::Config {
                    field: "L2AccessPolicyWindow::miss_prop".to_owned(),
                    reason: "CUDA forbids miss_prop == Persisting when num_bytes > 0".to_owned(),
                });
            }
        }
        check_cuda("cudaStreamSetAttribute(AccessPolicyWindow)", unsafe {
            ffi::dsv4_cuda_stream_set_access_policy_window(
                self.0,
                window.base_ptr.0,
                window.num_bytes,
                window.hit_ratio,
                window.hit_prop as i32,
                window.miss_prop as i32,
            )
        })
    }

    /// Pins `[base_ptr, base_ptr + num_bytes)` in the device's persisting L2 set-aside with
    /// `hit_prop = Persisting`, `miss_prop = Normal`, and `hit_ratio` in `0.0..=1.0`.
    pub fn pin_l2_arena(self, base_ptr: DevicePtr, num_bytes: usize, hit_ratio: f32) -> Result<()> {
        self.set_access_policy_window(L2AccessPolicyWindow::persisting(
            base_ptr, num_bytes, hit_ratio,
        ))
    }

    /// Resets any active L2 `cudaAccessPolicyWindow` on this stream (`num_bytes = 0`).
    pub fn reset_access_policy_window(self) -> Result<()> {
        self.set_access_policy_window(L2AccessPolicyWindow::reset())
    }

    pub const fn as_raw(self) -> u64 {
        self.0
    }
}

/// CUDA L2 cache access property (`cudaAccessProperty`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum L2AccessProperty {
    Normal = 0,
    Streaming = 1,
    Persisting = 2,
}

/// Parameters for `cudaStreamAttributeAccessPolicyWindow` asymmetric L2 pinning.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct L2AccessPolicyWindow {
    pub base_ptr: DevicePtr,
    pub num_bytes: usize,
    pub hit_ratio: f32,
    pub hit_prop: L2AccessProperty,
    pub miss_prop: L2AccessProperty,
}

impl L2AccessPolicyWindow {
    /// Creates a persisting L2 window for a hot state arena (`hit_prop = Persisting`, `miss_prop = Normal`).
    pub const fn persisting(base_ptr: DevicePtr, num_bytes: usize, hit_ratio: f32) -> Self {
        Self {
            base_ptr,
            num_bytes,
            hit_ratio,
            hit_prop: L2AccessProperty::Persisting,
            miss_prop: L2AccessProperty::Normal,
        }
    }

    /// Creates a reset window (`num_bytes = 0`) that clears the stream's L2 access policy window.
    pub const fn reset() -> Self {
        Self {
            base_ptr: DevicePtr::NULL,
            num_bytes: 0,
            hit_ratio: 0.0,
            hit_prop: L2AccessProperty::Normal,
            miss_prop: L2AccessProperty::Normal,
        }
    }
}

/// Opaque handle to a CUDA event.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaEvent(pub u64);

impl CudaEvent {
    /// Creates a low-overhead synchronization event (`cudaEventDisableTiming`).
    pub fn create() -> Result<Self> {
        let mut raw = 0u64;
        check_cuda("cudaEventCreate", unsafe {
            ffi::dsv4_cuda_event_create(0, &mut raw)
        })?;
        Ok(Self(raw))
    }

    /// Creates a timing-capable CUDA event (`cudaEventDefault`).
    pub fn create_with_timing() -> Result<Self> {
        let mut raw = 0u64;
        check_cuda("cudaEventCreate(timing)", unsafe {
            ffi::dsv4_cuda_event_create(1, &mut raw)
        })?;
        Ok(Self(raw))
    }

    pub fn destroy(self) -> Result<()> {
        check_cuda("cudaEventDestroy", unsafe {
            ffi::dsv4_cuda_event_destroy(self.0)
        })
    }

    pub fn record(self, stream: CudaStream) -> Result<()> {
        check_cuda("cudaEventRecord", unsafe {
            ffi::dsv4_cuda_event_record(self.0, stream.0)
        })
    }

    /// Records with `cudaEventRecordExternal` for external graph dependencies.
    pub fn record_external(self, stream: CudaStream) -> Result<()> {
        check_cuda("cudaEventRecordWithFlags(External)", unsafe {
            ffi::dsv4_cuda_event_record_external(self.0, stream.0)
        })
    }

    pub fn sync(self) -> Result<()> {
        check_cuda("cudaEventSynchronize", unsafe {
            ffi::dsv4_cuda_event_sync(self.0)
        })
    }

    pub fn is_complete(self) -> Result<bool> {
        let mut done = 0i32;
        check_cuda("cudaEventQuery", unsafe {
            ffi::dsv4_cuda_event_query(self.0, &mut done)
        })?;
        Ok(done != 0)
    }

    pub fn elapsed_ms(self, end: CudaEvent) -> Result<f32> {
        let mut ms = 0.0f32;
        check_cuda("cudaEventElapsedTime", unsafe {
            ffi::dsv4_cuda_event_elapsed_ms(self.0, end.0, &mut ms)
        })?;
        Ok(ms)
    }
}

/// Opaque handle to an instantiated CUDA graph executable (`cudaGraphExec_t`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CudaGraphExec(pub u64);

impl CudaGraphExec {
    pub fn launch(self, stream: CudaStream) -> Result<()> {
        check_cuda("cudaGraphLaunch", unsafe {
            ffi::dsv4_cuda_graph_launch(self.0, stream.0)
        })
    }

    pub fn destroy(self) -> Result<()> {
        check_cuda("cudaGraphExecDestroy", unsafe {
            ffi::dsv4_cuda_graph_exec_destroy(self.0)
        })
    }
}

/// CUDA Green Context handle for SM-partitioned side-stream overlap (`cuGreenCtxCreate`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GreenCtx(pub u64);

/// RAII side-stream backed by a `CUgreenCtx` SM partition (or a non-blocking stream fallback).
#[derive(Debug)]
pub struct GreenSideStream {
    pub ctx: GreenCtx,
    pub stream: CudaStream,
    pub actual_sms: usize,
    pub is_green: bool,
}

impl GreenCtx {
    /// Creates an SM-partitioned green context + side stream on `device`, falling back cleanly
    /// to a non-blocking CUDA side stream if green contexts cannot split `min_sm_count` SMs.
    pub fn create_side_stream(device: i32, min_sm_count: u32) -> Result<GreenSideStream> {
        let mut ctx_raw = 0u64;
        let mut stream_raw = 0u64;
        let mut actual_sms = 0i32;
        let mut is_green = 0i32;
        check_cuda("cuGreenCtxCreate", unsafe {
            ffi::dsv4_cuda_green_ctx_create(
                device,
                min_sm_count,
                &mut ctx_raw,
                &mut stream_raw,
                &mut actual_sms,
                &mut is_green,
            )
        })?;
        Ok(GreenSideStream {
            ctx: GreenCtx(ctx_raw),
            stream: CudaStream(stream_raw),
            actual_sms: actual_sms.max(0) as usize,
            is_green: is_green != 0,
        })
    }

    pub fn destroy_with_stream(self, stream: CudaStream) -> Result<()> {
        check_cuda("cuGreenCtxDestroy", unsafe {
            ffi::dsv4_cuda_green_ctx_destroy(self.0, stream.0)
        })
    }
}

impl Drop for GreenSideStream {
    fn drop(&mut self) {
        if self.ctx.0 != 0 || self.stream.0 != 0 {
            let _ = unsafe { ffi::dsv4_cuda_green_ctx_destroy(self.ctx.0, self.stream.0) };
            self.ctx = GreenCtx(0);
            self.stream = CudaStream::DEFAULT;
        }
    }
}

/// Pinned host memory accessible from both CPU (DMA / RDMA / host I/O) and GPU via UVA.
#[derive(Debug)]
pub struct PinnedBuffer {
    pub host_ptr: *mut u8,
    pub device_ptr: DevicePtr,
    pub bytes: usize,
}

unsafe impl Send for PinnedBuffer {}
unsafe impl Sync for PinnedBuffer {}

impl PinnedBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self {
                host_ptr: ptr::null_mut(),
                device_ptr: DevicePtr::NULL,
                bytes: 0,
            });
        }
        let mut host_raw: *mut c_void = ptr::null_mut();
        let mut dev_raw = 0u64;
        check_cuda("cudaHostAlloc(UVA)", unsafe {
            ffi::dsv4_cuda_host_alloc_uva(bytes, &mut host_raw, &mut dev_raw)
        })?;
        Ok(Self {
            host_ptr: host_raw.cast::<u8>(),
            device_ptr: DevicePtr(dev_raw),
            bytes,
        })
    }

    pub fn alloc_zeroed(bytes: usize) -> Result<Self> {
        let mut buf = Self::alloc(bytes)?;
        if buf.bytes > 0 {
            buf.as_mut_slice().fill(0);
        }
        Ok(buf)
    }

    pub fn len(&self) -> usize {
        self.bytes
    }

    pub fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.bytes == 0 || self.host_ptr.is_null() {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.host_ptr, self.bytes) }
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.bytes == 0 || self.host_ptr.is_null() {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.host_ptr, self.bytes) }
        }
    }

    /// Reinterprets the pinned memory as `&[T]`.
    ///
    /// # Safety
    /// Caller must ensure valid initialization and alignment for `T`.
    pub unsafe fn as_slice_typed<T>(&self) -> &[T] {
        let count = self.bytes / std::mem::size_of::<T>();
        if count == 0 || self.host_ptr.is_null() {
            &[]
        } else {
            std::slice::from_raw_parts(self.host_ptr.cast::<T>(), count)
        }
    }

    /// Reinterprets the pinned memory as `&mut [T]`.
    ///
    /// # Safety
    /// Caller must ensure valid initialization and alignment for `T`.
    pub unsafe fn as_mut_slice_typed<T>(&mut self) -> &mut [T] {
        let count = self.bytes / std::mem::size_of::<T>();
        if count == 0 || self.host_ptr.is_null() {
            &mut []
        } else {
            std::slice::from_raw_parts_mut(self.host_ptr.cast::<T>(), count)
        }
    }

    /// Releases RAII ownership without freeing the underlying pinned memory.
    pub fn leak(mut self) -> (*mut u8, DevicePtr) {
        let res = (self.host_ptr, self.device_ptr);
        self.host_ptr = ptr::null_mut();
        self.device_ptr = DevicePtr::NULL;
        self.bytes = 0;
        res
    }
}

impl Drop for PinnedBuffer {
    fn drop(&mut self) {
        if !self.host_ptr.is_null() && self.bytes > 0 {
            let _ = unsafe { ffi::dsv4_cuda_host_free(self.host_ptr.cast::<c_void>()) };
            self.host_ptr = ptr::null_mut();
            self.device_ptr = DevicePtr::NULL;
            self.bytes = 0;
        }
    }
}

/// Device-side contiguous allocation (`cudaMalloc` / aligned arena slice).
#[derive(Debug)]
pub struct DeviceBuffer {
    pub ptr: DevicePtr,
    pub bytes: usize,
}

unsafe impl Send for DeviceBuffer {}
unsafe impl Sync for DeviceBuffer {}

impl DeviceBuffer {
    pub fn alloc(bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self {
                ptr: DevicePtr::NULL,
                bytes: 0,
            });
        }
        let mut raw = 0u64;
        check_cuda("cudaMalloc", unsafe {
            ffi::dsv4_cuda_malloc(bytes, &mut raw)
        })?;
        Ok(Self {
            ptr: DevicePtr(raw),
            bytes,
        })
    }

    pub fn alloc_zeroed(bytes: usize) -> Result<Self> {
        let buf = Self::alloc(bytes)?;
        if bytes > 0 {
            buf.zero_async(CudaStream::DEFAULT)?;
            CudaStream::DEFAULT.sync()?;
        }
        Ok(buf)
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        let buf = Self::alloc(data.len())?;
        if !data.is_empty() {
            buf.copy_from_host(data)?;
        }
        Ok(buf)
    }

    pub fn from_slice<T: Copy>(data: &[T]) -> Result<Self> {
        let nbytes = std::mem::size_of_val(data);
        let bytes = unsafe { std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), nbytes) };
        Self::from_bytes(bytes)
    }

    pub const fn as_ptr(&self) -> DevicePtr {
        self.ptr
    }

    pub const fn len(&self) -> usize {
        self.bytes
    }

    pub const fn is_empty(&self) -> bool {
        self.bytes == 0
    }

    pub fn memset_async(&self, value: u8, stream: CudaStream) -> Result<()> {
        if self.bytes == 0 {
            return Ok(());
        }
        check_cuda("cudaMemsetAsync", unsafe {
            ffi::dsv4_cuda_memset_async(self.ptr.0, i32::from(value), self.bytes, stream.0)
        })
    }

    pub fn zero_async(&self, stream: CudaStream) -> Result<()> {
        self.memset_async(0, stream)
    }

    pub fn copy_from_host(&self, src: &[u8]) -> Result<()> {
        if src.len() > self.bytes {
            return Err(EngineError::TensorMismatch {
                tensor: "DeviceBuffer::copy_from_host".to_owned(),
                reason: format!("src bytes ({}) > buffer bytes ({})", src.len(), self.bytes),
            });
        }
        if src.is_empty() {
            return Ok(());
        }
        check_cuda("cudaMemcpy(H2D)", unsafe {
            ffi::dsv4_cuda_memcpy_h2d(self.ptr.0, src.as_ptr().cast::<c_void>(), src.len())
        })
    }

    pub fn copy_from_host_async(&self, src: &[u8], stream: CudaStream) -> Result<()> {
        if src.len() > self.bytes {
            return Err(EngineError::TensorMismatch {
                tensor: "DeviceBuffer::copy_from_host_async".to_owned(),
                reason: format!("src bytes ({}) > buffer bytes ({})", src.len(), self.bytes),
            });
        }
        if src.is_empty() {
            return Ok(());
        }
        check_cuda("cudaMemcpyAsync(H2D)", unsafe {
            ffi::dsv4_cuda_memcpy_h2d_async(
                self.ptr.0,
                src.as_ptr().cast::<c_void>(),
                src.len(),
                stream.0,
            )
        })
    }

    pub fn copy_to_host(&self, dst: &mut [u8]) -> Result<()> {
        if dst.len() > self.bytes {
            return Err(EngineError::TensorMismatch {
                tensor: "DeviceBuffer::copy_to_host".to_owned(),
                reason: format!("dst bytes ({}) > buffer bytes ({})", dst.len(), self.bytes),
            });
        }
        if dst.is_empty() {
            return Ok(());
        }
        check_cuda("cudaMemcpy(D2H)", unsafe {
            ffi::dsv4_cuda_memcpy_d2h(dst.as_mut_ptr().cast::<c_void>(), self.ptr.0, dst.len())
        })
    }

    pub fn copy_to_host_async(&self, dst: &mut [u8], stream: CudaStream) -> Result<()> {
        if dst.len() > self.bytes {
            return Err(EngineError::TensorMismatch {
                tensor: "DeviceBuffer::copy_to_host_async".to_owned(),
                reason: format!("dst bytes ({}) > buffer bytes ({})", dst.len(), self.bytes),
            });
        }
        if dst.is_empty() {
            return Ok(());
        }
        check_cuda("cudaMemcpyAsync(D2H)", unsafe {
            ffi::dsv4_cuda_memcpy_d2h_async(
                dst.as_mut_ptr().cast::<c_void>(),
                self.ptr.0,
                dst.len(),
                stream.0,
            )
        })
    }

    pub fn copy_to_vec<T: Copy + Default>(&self, count: usize) -> Result<Vec<T>> {
        let mut out = vec![T::default(); count];
        let nbytes = std::mem::size_of_val(out.as_slice());
        let bytes = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), nbytes) };
        self.copy_to_host(bytes)?;
        Ok(out)
    }

    pub fn copy_from_device(&self, src: &DeviceBuffer, bytes: usize) -> Result<()> {
        if bytes > self.bytes || bytes > src.bytes {
            return Err(EngineError::TensorMismatch {
                tensor: "DeviceBuffer::copy_from_device".to_owned(),
                reason: format!(
                    "bytes ({bytes}) exceeds dst ({}) or src ({})",
                    self.bytes, src.bytes
                ),
            });
        }
        if bytes == 0 {
            return Ok(());
        }
        check_cuda("cudaMemcpy(D2D)", unsafe {
            ffi::dsv4_cuda_memcpy_d2d(self.ptr.0, src.ptr.0, bytes)
        })
    }

    pub fn copy_from_device_async(
        &self,
        src: &DeviceBuffer,
        bytes: usize,
        stream: CudaStream,
    ) -> Result<()> {
        if bytes > self.bytes || bytes > src.bytes {
            return Err(EngineError::TensorMismatch {
                tensor: "DeviceBuffer::copy_from_device_async".to_owned(),
                reason: format!(
                    "bytes ({bytes}) exceeds dst ({}) or src ({})",
                    self.bytes, src.bytes
                ),
            });
        }
        if bytes == 0 {
            return Ok(());
        }
        check_cuda("cudaMemcpyAsync(D2D)", unsafe {
            ffi::dsv4_cuda_memcpy_d2d_async(self.ptr.0, src.ptr.0, bytes, stream.0)
        })
    }

    /// Releases RAII ownership without freeing the underlying device allocation.
    pub fn leak(mut self) -> DevicePtr {
        let p = self.ptr;
        self.ptr = DevicePtr::NULL;
        self.bytes = 0;
        p
    }
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.bytes > 0 {
            let _ = unsafe { ffi::dsv4_cuda_free(self.ptr.0) };
            self.ptr = DevicePtr::NULL;
            self.bytes = 0;
        }
    }
}

/// Raw H2D memcpy helper for arbitrary `DevicePtr` slices.
pub fn memcpy_h2d_async(dst: DevicePtr, src: &[u8], stream: CudaStream) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    check_cuda("cudaMemcpyAsync(H2D)", unsafe {
        ffi::dsv4_cuda_memcpy_h2d_async(dst.0, src.as_ptr().cast::<c_void>(), src.len(), stream.0)
    })
}

/// Raw D2H memcpy helper for arbitrary `DevicePtr` slices.
pub fn memcpy_d2h_async(dst: &mut [u8], src: DevicePtr, stream: CudaStream) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    check_cuda("cudaMemcpyAsync(D2H)", unsafe {
        ffi::dsv4_cuda_memcpy_d2h_async(dst.as_mut_ptr().cast::<c_void>(), src.0, dst.len(), stream.0)
    })
}

/// Raw D2D memcpy helper for arbitrary `DevicePtr` slices.
pub fn memcpy_d2d_async(
    dst: DevicePtr,
    src: DevicePtr,
    bytes: usize,
    stream: CudaStream,
) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    check_cuda("cudaMemcpyAsync(D2D)", unsafe {
        ffi::dsv4_cuda_memcpy_d2d_async(dst.0, src.0, bytes, stream.0)
    })
}

/// Raw async memset helper for arbitrary `DevicePtr` ranges.
pub fn memset_async(dst: DevicePtr, value: u8, bytes: usize, stream: CudaStream) -> Result<()> {
    if bytes == 0 {
        return Ok(());
    }
    check_cuda("cudaMemsetAsync", unsafe {
        ffi::dsv4_cuda_memset_async(dst.0, i32::from(value), bytes, stream.0)
    })
}

pub fn device_count() -> Result<i32> {
    let mut n = 0i32;
    check_cuda("cudaGetDeviceCount", unsafe {
        ffi::dsv4_cuda_device_count(&mut n)
    })?;
    Ok(n)
}

pub fn get_device() -> Result<i32> {
    let mut dev = 0i32;
    check_cuda("cudaGetDevice", unsafe {
        ffi::dsv4_cuda_get_device(&mut dev)
    })?;
    Ok(dev)
}

pub fn set_device(dev: i32) -> Result<()> {
    check_cuda("cudaSetDevice", unsafe { ffi::dsv4_cuda_set_device(dev) })
}

pub fn device_synchronize() -> Result<()> {
    check_cuda("cudaDeviceSynchronize", unsafe {
        ffi::dsv4_cuda_device_synchronize()
    })
}

pub fn sm_count(dev: i32) -> Result<usize> {
    let mut sms = 0i32;
    check_cuda("cudaDeviceGetAttribute(SMCount)", unsafe {
        ffi::dsv4_cuda_sm_count(dev, &mut sms)
    })?;
    Ok(sms.max(0) as usize)
}

pub fn compute_capability(dev: i32) -> Result<(i32, i32)> {
    let (mut major, mut minor) = (0i32, 0i32);
    check_cuda("cudaDeviceGetAttribute(CC)", unsafe {
        ffi::dsv4_cuda_compute_capability(dev, &mut major, &mut minor)
    })?;
    Ok((major, minor))
}

pub fn stream_priority_range() -> Result<(i32, i32)> {
    let (mut least, mut greatest) = (0i32, 0i32);
    check_cuda("cudaDeviceGetStreamPriorityRange", unsafe {
        ffi::dsv4_cuda_stream_priority_range(&mut least, &mut greatest)
    })?;
    Ok((least, greatest))
}

/// Query total L2 cache size in bytes on `dev` (`cudaDevAttrL2CacheSize`).
pub fn l2_cache_size(dev: i32) -> Result<usize> {
    let mut bytes = 0i32;
    check_cuda("cudaDeviceGetAttribute(L2CacheSize)", unsafe {
        ffi::dsv4_cuda_l2_cache_size(dev, &mut bytes)
    })?;
    Ok(bytes.max(0) as usize)
}

/// Query maximum persisting L2 set-aside in bytes on `dev` (`cudaDevAttrMaxPersistingL2CacheSize`).
pub fn max_persisting_l2_cache_size(dev: i32) -> Result<usize> {
    let mut bytes = 0i32;
    check_cuda("cudaDeviceGetAttribute(MaxPersistingL2CacheSize)", unsafe {
        ffi::dsv4_cuda_max_persisting_l2_cache_size(dev, &mut bytes)
    })?;
    Ok(bytes.max(0) as usize)
}

/// Query maximum `cudaAccessPolicyWindow::num_bytes` on `dev` (`cudaDevAttrMaxAccessPolicyWindowSize`).
pub fn max_access_policy_window_size(dev: i32) -> Result<usize> {
    let mut bytes = 0i32;
    check_cuda("cudaDeviceGetAttribute(MaxAccessPolicyWindowSize)", unsafe {
        ffi::dsv4_cuda_max_access_policy_window_size(dev, &mut bytes)
    })?;
    Ok(bytes.max(0) as usize)
}

/// Reserves `bytes` of L2 cache as persisting set-aside (`cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes)`).
/// Pass `0` to release the persisting partition back to normal L2.
pub fn set_persisting_l2_cache_size(bytes: usize) -> Result<()> {
    check_cuda("cudaDeviceSetLimit(PersistingL2CacheSize)", unsafe {
        ffi::dsv4_cuda_set_persisting_l2_cache_size(bytes)
    })
}

/// Queries the current persisting L2 set-aside (`cudaDeviceGetLimit(cudaLimitPersistingL2CacheSize)`).
pub fn get_persisting_l2_cache_size() -> Result<usize> {
    let mut bytes = 0usize;
    check_cuda("cudaDeviceGetLimit(PersistingL2CacheSize)", unsafe {
        ffi::dsv4_cuda_get_persisting_l2_cache_size(&mut bytes)
    })?;
    Ok(bytes)
}

/// Resets all persisting L2 cache lines on the active context (`cudaCtxResetPersistingL2Cache`).
pub fn reset_persisting_l2_cache() -> Result<()> {
    check_cuda("cudaCtxResetPersistingL2Cache", unsafe {
        ffi::dsv4_cuda_reset_persisting_l2_cache()
    })
}

/// Query free and total unified/device memory in bytes (`cudaMemGetInfo`).
pub fn mem_info() -> Result<(usize, usize)> {
    let (mut free, mut total) = (0usize, 0usize);
    check_cuda("cudaMemGetInfo", unsafe {
        ffi::dsv4_cuda_mem_info(&mut free, &mut total)
    })?;
    Ok((free, total))
}

/// Whether Programmatic Dependent Launch (`cudaLaunchAttributeProgrammaticStreamSerialization`)
/// is enabled (default `true`; disable via `DSV4_EXL3_PDL=0`).
pub fn pdl_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("DSV4_EXL3_PDL")
            .map(|v| v != "0")
            .unwrap_or(true)
    })
}

/// Launches a CUDA kernel with optional `cudaLaunchAttributeProgrammaticStreamSerialization`.
///
/// # Safety
/// `func` and `args` must match the kernel's exact ABI.
#[allow(clippy::too_many_arguments)]
pub unsafe fn launch_kernel_pdl(
    func: *const c_void,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    args: &mut [*mut c_void],
    smem: usize,
    stream: CudaStream,
    enable_pdl: bool,
) -> Result<()> {
    check_cuda(
        "cudaLaunchKernelExC(PDL)",
        ffi::dsv4_cuda_launch_kernel_pdl(
            func,
            grid.0,
            grid.1,
            grid.2,
            block.0,
            block.1,
            block.2,
            args.as_mut_ptr(),
            smem,
            stream.0,
            i32::from(enable_pdl && pdl_enabled()),
        ),
    )
}

/// Issue `cp.async.bulk.prefetch.L2.global` for byte ranges during DRAM-idle windows
/// (RoCE all-reduce, norms, attention). Ranges must be 16-byte aligned and 16-byte multiples.
pub fn l2_prefetch_ranges(
    ranges: &[(DevicePtr, usize)],
    chunk_bytes: usize,
    stream: CudaStream,
) -> Result<()> {
    l2_prefetch_ranges_paced(ranges, chunk_bytes, 4, 0, 0, stream)
}

/// Paced variant of `l2_prefetch_ranges` supporting an initial `delay_ns` and per-wave `wave_ns`
/// pacing (128 chunks/wave on 1 CTA when `wave_ns > 0`).
pub fn l2_prefetch_ranges_paced(
    ranges: &[(DevicePtr, usize)],
    chunk_bytes: usize,
    blocks: usize,
    delay_ns: i64,
    wave_ns: i64,
    stream: CudaStream,
) -> Result<()> {
    if ranges.is_empty() {
        return Ok(());
    }
    if chunk_bytes < 16 || chunk_bytes % 16 != 0 || chunk_bytes > (1 << 20) || blocks == 0 {
        return Err(EngineError::Config {
            field: "l2_prefetch_ranges".to_owned(),
            reason: format!(
                "chunk_bytes ({chunk_bytes}) must be 16..=1MiB (multiple of 16), blocks ({blocks}) >= 1"
            ),
        });
    }
    let mut ptrs = Vec::with_capacity(ranges.len());
    let mut sizes = Vec::with_capacity(ranges.len());
    for &(ptr, sz) in ranges {
        if ptr.is_null() || ptr.0 % 16 != 0 || sz == 0 || sz % 16 != 0 {
            return Err(EngineError::TensorMismatch {
                tensor: "l2_prefetch_ranges".to_owned(),
                reason: format!(
                    "range (0x{:x}, {sz}) must be non-null, 16-byte aligned, non-zero multiple of 16",
                    ptr.0
                ),
            });
        }
        ptrs.push(ptr.0);
        sizes.push(sz as u64);
    }
    check_cuda("l2_prefetch_ranges", unsafe {
        ffi::dsv4_cuda_l2_prefetch_ranges(
            ptrs.as_ptr(),
            sizes.as_ptr(),
            ptrs.len() as i32,
            chunk_bytes as i32,
            blocks as i32,
            delay_ns,
            wave_ns,
            stream.0,
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn has_cuda_device() -> bool {
        device_count().unwrap_or(0) > 0
    }

    #[test]
    fn gpu_device_mem_info_and_properties() {
        if !has_cuda_device() {
            eprintln!("skipping gpu_device_mem_info_and_properties (no CUDA device)");
            return;
        }
        let count = device_count().expect("cudaGetDeviceCount");
        assert!(count >= 1, "expected at least one CUDA GPU");
        set_device(0).expect("set_device(0)");
        let (free, total) = mem_info().expect("mem_info");
        assert!(total > 0 && free <= total, "invalid mem_info ({free}, {total})");
        let sms = sm_count(0).expect("sm_count");
        let (maj, min) = compute_capability(0).expect("compute_capability");
        assert!(sms > 0);
        assert!(maj >= 8, "unexpected compute capability {maj}.{min}");
    }

    #[test]
    fn gpu_device_buffer_and_pinned_uva_roundtrip() {
        if !has_cuda_device() {
            eprintln!("skipping gpu_device_buffer_and_pinned_uva_roundtrip (no CUDA device)");
            return;
        }
        set_device(0).expect("set_device");
        let stream = CudaStream::create().expect("stream create");
        let start = CudaEvent::create_with_timing().expect("start event");
        let end = CudaEvent::create_with_timing().expect("end event");

        let host_in: Vec<u32> = (0u32..4096).map(|i| i.wrapping_mul(2_654_435_761)).collect();
        let dev_a = DeviceBuffer::from_slice(&host_in).expect("from_slice");
        let dev_b = DeviceBuffer::alloc_zeroed(dev_a.len()).expect("alloc_zeroed");

        start.record(stream).expect("record start");
        dev_b
            .copy_from_device_async(&dev_a, dev_a.len(), stream)
            .expect("d2d async");
        end.record(stream).expect("record end");
        stream.sync().expect("stream sync");

        let elapsed = start.elapsed_ms(end).expect("elapsed_ms");
        assert!(elapsed >= 0.0);
        let host_out: Vec<u32> = dev_b.copy_to_vec(host_in.len()).expect("copy_to_vec");
        assert_eq!(host_in, host_out);

        // UVA pinned buffer round-trip via D2D into DevicePtr of pinned allocation.
        let pinned = PinnedBuffer::alloc_zeroed(dev_a.len()).expect("pinned alloc");
        assert!(!pinned.device_ptr.is_null());
        memcpy_d2d_async(pinned.device_ptr, dev_b.as_ptr(), dev_b.len(), stream).expect("d2uva");
        stream.sync().expect("sync uva");
        let pinned_words: &[u32] = unsafe { pinned.as_slice_typed::<u32>() };
        assert_eq!(pinned_words, host_in.as_slice());

        start.destroy().expect("destroy start");
        end.destroy().expect("destroy end");
        stream.destroy().expect("destroy stream");
    }

    #[test]
    fn gpu_cuda_graph_capture_and_replay() {
        if !has_cuda_device() {
            eprintln!("skipping gpu_cuda_graph_capture_and_replay (no CUDA device)");
            return;
        }
        set_device(0).expect("set_device");
        let stream = CudaStream::create().expect("stream create");
        let src = DeviceBuffer::from_slice(&[0x1234_5678u32; 1024]).expect("src");
        let dst = DeviceBuffer::alloc_zeroed(src.len()).expect("dst");

        let ext_stream = CudaStream::create().expect("ext stream");
        let ext_event = CudaEvent::create().expect("ext event");
        let done_event = CudaEvent::create().expect("done event");

        stream.begin_capture().expect("begin_capture");
        assert!(stream.is_capturing().expect("is_capturing"));
        stream
            .wait_event_external(ext_event)
            .expect("wait_event_external inside capture");
        dst.copy_from_device_async(&src, src.len(), stream)
            .expect("captured d2d");
        stream
            .record_event_external(done_event)
            .expect("record_event_external inside capture");
        let exec = stream
            .end_capture_instantiate()
            .expect("end_capture_instantiate");
        assert!(!stream.is_capturing().expect("not capturing"));

        // Signal external event on side stream, replay captured graph, verify copy & done event.
        dst.zero_async(stream).expect("zero");
        ext_event.record(ext_stream).expect("record ext event");
        exec.launch(stream).expect("graph launch");
        done_event.sync().expect("sync done_event");
        stream.sync().expect("sync");
        let out: Vec<u32> = dst.copy_to_vec(1024).expect("copy_to_vec");
        assert_eq!(out, vec![0x1234_5678u32; 1024]);

        exec.destroy().expect("graph destroy");
        done_event.destroy().expect("destroy done_event");
        ext_event.destroy().expect("destroy ext_event");
        ext_stream.destroy().expect("destroy ext_stream");
        stream.destroy().expect("stream destroy");
    }

    #[test]
    fn gpu_green_ctx_and_l2_prefetch() {
        if !has_cuda_device() {
            eprintln!("skipping gpu_green_ctx_and_l2_prefetch (no CUDA device)");
            return;
        }
        set_device(0).expect("set_device");
        let green = GreenCtx::create_side_stream(0, 8).expect("green side stream");
        let buf = DeviceBuffer::alloc_zeroed(256 * 1024).expect("buf");
        let ranges = [(buf.as_ptr(), buf.len())];
        l2_prefetch_ranges(&ranges, 4096, green.stream).expect("l2_prefetch_ranges");
        l2_prefetch_ranges_paced(&ranges, 4096, 1, 0, 100, green.stream)
            .expect("l2_prefetch_ranges_paced");
        green.stream.sync().expect("green stream sync");
        eprintln!(
            "green_ctx test: is_green={}, actual_sms={}",
            green.is_green, green.actual_sms
        );
    }

    #[test]
    fn gpu_asymmetric_l2_pinning_window() {
        if !has_cuda_device() {
            eprintln!("skipping gpu_asymmetric_l2_pinning_window (no CUDA device)");
            return;
        }
        set_device(0).expect("set_device");
        let stream = CudaStream::create().expect("stream create");
        let l2_bytes = l2_cache_size(0).expect("l2_cache_size");
        let max_persist = max_persisting_l2_cache_size(0).expect("max_persisting_l2_cache_size");
        let max_window =
            max_access_policy_window_size(0).expect("max_access_policy_window_size");
        assert!(l2_bytes > 0, "expected positive L2 cache size");

        // Validation guards (before touching device state).
        assert!(stream
            .pin_l2_arena(DevicePtr::NULL, 4096, 1.0)
            .is_err());
        assert!(stream
            .set_access_policy_window(L2AccessPolicyWindow {
                base_ptr: DevicePtr(0x1000),
                num_bytes: 4096,
                hit_ratio: 1.5,
                hit_prop: L2AccessProperty::Persisting,
                miss_prop: L2AccessProperty::Normal,
            })
            .is_err());
        assert!(stream
            .set_access_policy_window(L2AccessPolicyWindow {
                base_ptr: DevicePtr(0x1000),
                num_bytes: 4096,
                hit_ratio: 1.0,
                hit_prop: L2AccessProperty::Persisting,
                miss_prop: L2AccessProperty::Persisting,
            })
            .is_err());

        if max_persist > 0 && max_window > 0 {
            let orig_persist = get_persisting_l2_cache_size().expect("get_persisting_l2_cache_size");
            let target_persist = (4 * 1024 * 1024).min(max_persist);
            set_persisting_l2_cache_size(target_persist).expect("set_persisting_l2_cache_size");
            let cur_persist = get_persisting_l2_cache_size().expect("get_persisting_l2_cache_size");
            assert!(cur_persist >= target_persist || cur_persist > 0);

            let win_bytes = (1024 * 1024).min(max_window).min(target_persist);
            let arena = DeviceBuffer::alloc_zeroed(win_bytes).expect("arena alloc");
            stream
                .pin_l2_arena(arena.as_ptr(), arena.len(), 1.0)
                .expect("pin_l2_arena");
            arena.memset_async(0x5A, stream).expect("memset_async");
            stream.sync().expect("stream sync");
            let sample: Vec<u8> = arena.copy_to_vec(64).expect("copy_to_vec");
            assert!(sample.iter().all(|&b| b == 0x5A));

            stream
                .reset_access_policy_window()
                .expect("reset_access_policy_window");
            reset_persisting_l2_cache().expect("reset_persisting_l2_cache");
            set_persisting_l2_cache_size(orig_persist).expect("restore persisting L2 limit");
        }

        stream.destroy().expect("destroy stream");
    }
}
