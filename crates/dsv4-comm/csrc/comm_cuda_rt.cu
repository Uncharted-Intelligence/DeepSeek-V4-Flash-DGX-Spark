// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence
// CUDA runtime/stream/event/graph shims and eager kernel preloading for dsv4-comm.

#include <cuda_runtime.h>
#include <stdint.h>

extern "C" {

int dsv4_comm_preload_collectives(void);
int dsv4_comm_preload_mhc(void);
int dsv4_comm_preload_argmax(void);

int dsv4_comm_host_alloc_uva(size_t bytes, void **out_host, uint64_t *out_dev) {
    void *host = nullptr;
    cudaError_t err = cudaHostAlloc(&host, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (err != cudaSuccess) return (int)err;
    memset(host, 0, bytes);
    void *dev = nullptr;
    err = cudaHostGetDevicePointer(&dev, host, 0);
    if (err != cudaSuccess) {
        cudaFreeHost(host);
        return (int)err;
    }
    *out_host = host;
    *out_dev = (uint64_t)(uintptr_t)dev;
    return 0;
}

int dsv4_comm_host_free(void *host) {
    if (host == nullptr) return 0;
    return (int)cudaFreeHost(host);
}

int dsv4_comm_device_malloc_zero(size_t bytes, uint64_t *out_dev) {
    void *dev = nullptr;
    cudaError_t err = cudaMalloc(&dev, bytes);
    if (err != cudaSuccess) return (int)err;
    err = cudaMemset(dev, 0, bytes);
    if (err != cudaSuccess) {
        cudaFree(dev);
        return (int)err;
    }
    *out_dev = (uint64_t)(uintptr_t)dev;
    return 0;
}

int dsv4_comm_device_free(uint64_t dev) {
    if (dev == 0) return 0;
    return (int)cudaFree(reinterpret_cast<void *>(dev));
}

int dsv4_comm_memcpy_d2d_async(uint64_t dst, uint64_t src, size_t bytes, uint64_t stream_raw) {
    if (bytes == 0 || dst == src) return 0;
    return (int)cudaMemcpyAsync(reinterpret_cast<void *>(dst),
                                reinterpret_cast<const void *>(src),
                                bytes, cudaMemcpyDeviceToDevice,
                                reinterpret_cast<cudaStream_t>(stream_raw));
}

int dsv4_comm_memcpy_h2d(uint64_t dst, const void *src, size_t bytes) {
    if (bytes == 0) return 0;
    return (int)cudaMemcpy(reinterpret_cast<void *>(dst), src, bytes, cudaMemcpyHostToDevice);
}

int dsv4_comm_memcpy_d2h(void *dst, uint64_t src, size_t bytes) {
    if (bytes == 0) return 0;
    return (int)cudaMemcpy(dst, reinterpret_cast<const void *>(src), bytes, cudaMemcpyDeviceToHost);
}

int dsv4_comm_stream_create(uint64_t *out_stream) {
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err != cudaSuccess) return (int)err;
    *out_stream = (uint64_t)(uintptr_t)s;
    return 0;
}

int dsv4_comm_stream_destroy(uint64_t stream_raw) {
    if (stream_raw == 0) return 0;
    return (int)cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream_raw));
}

int dsv4_comm_stream_sync(uint64_t stream_raw) {
    return (int)cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream_raw));
}

int dsv4_comm_stream_capture_id(uint64_t stream_raw, uint64_t *out_id) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    unsigned long long id = 0;
    cudaError_t err = cudaStreamGetCaptureInfo(
        reinterpret_cast<cudaStream_t>(stream_raw), &status, &id);
    if (err != cudaSuccess) return (int)err;
    *out_id = (status == cudaStreamCaptureStatusActive) ? (uint64_t)id : 0ULL;
    return 0;
}

int dsv4_comm_event_create(uint64_t *out_event) {
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreateWithFlags(&ev, cudaEventDisableTiming);
    if (err != cudaSuccess) return (int)err;
    *out_event = (uint64_t)(uintptr_t)ev;
    return 0;
}

int dsv4_comm_event_create_timed(uint64_t *out_event) {
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreate(&ev);
    if (err != cudaSuccess) return (int)err;
    *out_event = (uint64_t)(uintptr_t)ev;
    return 0;
}

int dsv4_comm_event_sync(uint64_t event_raw) {
    return (int)cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(event_raw));
}

int dsv4_comm_event_elapsed_ms(uint64_t start_raw, uint64_t stop_raw, float *out_ms) {
    return (int)cudaEventElapsedTime(
        out_ms,
        reinterpret_cast<cudaEvent_t>(start_raw),
        reinterpret_cast<cudaEvent_t>(stop_raw));
}

int dsv4_comm_event_destroy(uint64_t event_raw) {
    if (event_raw == 0) return 0;
    return (int)cudaEventDestroy(reinterpret_cast<cudaEvent_t>(event_raw));
}

int dsv4_comm_event_record(uint64_t event_raw, uint64_t stream_raw) {
    return (int)cudaEventRecord(reinterpret_cast<cudaEvent_t>(event_raw),
                                reinterpret_cast<cudaStream_t>(stream_raw));
}

int dsv4_comm_stream_wait_event(uint64_t stream_raw, uint64_t event_raw) {
    return (int)cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(stream_raw),
                                    reinterpret_cast<cudaEvent_t>(event_raw), 0);
}

int dsv4_comm_preload_kernels(void) {
    int err = dsv4_comm_preload_collectives();
    if (err != 0) return err;
    err = dsv4_comm_preload_mhc();
    if (err != 0) return err;
    return dsv4_comm_preload_argmax();
}

int dsv4_comm_stream_begin_capture(uint64_t stream_raw) {
    return (int)cudaStreamBeginCapture(
        reinterpret_cast<cudaStream_t>(stream_raw), cudaStreamCaptureModeThreadLocal);
}

int dsv4_comm_stream_end_capture_instantiate(uint64_t stream_raw, uint64_t *out_exec) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(reinterpret_cast<cudaStream_t>(stream_raw), &graph);
    if (err != cudaSuccess) return (int)err;
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) return (int)err;
    *out_exec = (uint64_t)(uintptr_t)exec;
    return 0;
}

int dsv4_comm_graph_launch(uint64_t exec_raw, uint64_t stream_raw) {
    return (int)cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(exec_raw),
                                reinterpret_cast<cudaStream_t>(stream_raw));
}

int dsv4_comm_graph_destroy(uint64_t exec_raw) {
    if (exec_raw == 0) return 0;
    return (int)cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(exec_raw));
}

int dsv4_comm_is_integrated_gpu(int *out_integrated) {
    int dev = 0;
    cudaError_t err = cudaGetDevice(&dev);
    if (err != cudaSuccess) return (int)err;
    int integrated = 0;
    err = cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev);
    if (err != cudaSuccess) return (int)err;
    *out_integrated = integrated;
    return 0;
}

const char *dsv4_comm_cuda_err_str(int code) {
    return cudaGetErrorString((cudaError_t)code);
}

} // extern "C"
