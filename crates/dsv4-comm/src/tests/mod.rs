// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence

mod collectives;
mod markov;
mod mhc;
mod topology;

use crate::*;
use dsv4_core::DevicePtr;
use dsv4_cuda::CudaStream;
use std::ffi::c_void;
use std::net::TcpListener;
use std::sync::Mutex;

pub(super) static LOOPBACK_LOCK: Mutex<()> = Mutex::new(());

pub(super) struct DevBuf {
    ptr: DevicePtr,
    bytes: usize,
}

impl DevBuf {
    pub(super) fn new(bytes: usize) -> Self {
        let mut ptr = 0u64;
        ffi::cuda_check(
            unsafe { ffi::dsv4_comm_device_malloc_zero(bytes.max(16), &mut ptr) },
            "test_malloc",
        )
        .unwrap();
        Self {
            ptr: DevicePtr(ptr),
            bytes,
        }
    }

    pub(super) fn upload<T: Copy>(&self, data: &[T]) {
        let nbytes = std::mem::size_of_val(data);
        assert!(nbytes <= self.bytes);
        ffi::cuda_check(
            unsafe { ffi::dsv4_comm_memcpy_h2d(self.ptr.0, data.as_ptr() as *const c_void, nbytes) },
            "test_h2d",
        )
        .unwrap();
    }

    pub(super) fn download<T: Copy + Default>(&self, len: usize) -> Vec<T> {
        let mut out = vec![T::default(); len];
        let nbytes = std::mem::size_of_val(out.as_slice());
        assert!(nbytes <= self.bytes);
        ffi::cuda_check(
            unsafe { ffi::dsv4_comm_memcpy_d2h(out.as_mut_ptr() as *mut c_void, self.ptr.0, nbytes) },
            "test_d2h",
        )
        .unwrap();
        out
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        unsafe {
            let _ = ffi::dsv4_comm_device_free(self.ptr.0);
        }
    }
}

pub(super) struct OwnedStream(CudaStream);

impl OwnedStream {
    pub(super) fn new() -> Self {
        let mut raw = 0u64;
        ffi::cuda_check(unsafe { ffi::dsv4_comm_stream_create(&mut raw) }, "stream_create")
            .unwrap();
        Self(CudaStream(raw))
    }

    pub(super) fn sync(&self) {
        ffi::cuda_check(unsafe { ffi::dsv4_comm_stream_sync(self.0 .0) }, "stream_sync")
            .unwrap();
    }
}

impl Drop for OwnedStream {
    fn drop(&mut self) {
        unsafe {
            let _ = ffi::dsv4_comm_stream_destroy(self.0 .0);
        }
    }
}

pub(super) fn free_loopback_addr() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    format!("127.0.0.1:{}", addr.port())
}
