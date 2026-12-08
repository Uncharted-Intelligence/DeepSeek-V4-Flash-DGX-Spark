// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence
//
// Pure CUDA Runtime + Driver FFI shims, PDL launcher, Green Context wrapper,
// and paced `cp.async.bulk.prefetch.L2.global` kernel for `dsv4-cuda` (`sm_121a`).
//
// Attribution: `dsv4_l2pf_kernel` paced `cp.async.bulk.prefetch.L2.global` pattern is
// inspired by TensorFold (Copyright 2026 TensorFold contributors, Apache-2.0; see `../../../NOTICE`).

#include <cuda.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstring>

namespace {

constexpr int kL2PfMaxRanges = 24;

struct L2PfArgs {
    const char* p[kL2PfMaxRanges];
    long long n[kL2PfMaxRanges];
    long long end[kL2PfMaxRanges];
    int count;
    int chunk;
    long long delay_ns;
    long long wave_ns;
};

__device__ __forceinline__ unsigned long long gtime_ns() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__global__ void __launch_bounds__(128) dsv4_l2pf_kernel(const __grid_constant__ L2PfArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    if (a.delay_ns > 0) {
        const unsigned long long t0 = gtime_ns();
        while (gtime_ns() - t0 < static_cast<unsigned long long>(a.delay_ns)) {
            __nanosleep(500);
        }
    }
    const long long total = a.end[a.count - 1];
    const long long stride = static_cast<long long>(gridDim.x) * blockDim.x;
    int r = 0;
    const unsigned long long t0 = gtime_ns();
    long long wave = 0;
    for (long long c = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         c - threadIdx.x < total; c += stride) {
        if (a.wave_ns > 0) {
            __syncthreads();
            if (threadIdx.x == 0) {
                while (gtime_ns() - t0 < static_cast<unsigned long long>(wave * a.wave_ns)) {
                    __nanosleep(256);
                }
            }
            __syncthreads();
            ++wave;
        }
        if (c >= total) continue;
        while (c >= a.end[r]) ++r;
        const long long off = (c - (r ? a.end[r - 1] : 0)) * a.chunk;
        const long long left = a.n[r] - off;
        const unsigned int size = static_cast<unsigned int>(left < a.chunk ? left : a.chunk);
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;"
                     :: "l"(a.p[r] + off), "r"(size) : "memory");
    }
#endif
}

std::atomic<bool> g_pdl_unsupported{false};

}  // namespace

extern "C" {

const char* dsv4_cuda_error_string(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}

const char* dsv4_cuda_driver_error_string(int code) {
    const char* s = nullptr;
    if (cuGetErrorString(static_cast<CUresult>(code), &s) == CUDA_SUCCESS && s != nullptr) {
        return s;
    }
    return "unknown CUDA driver error";
}

int dsv4_cuda_device_count(int* out_count) {
    return static_cast<int>(cudaGetDeviceCount(out_count));
}

int dsv4_cuda_get_device(int* out_dev) {
    return static_cast<int>(cudaGetDevice(out_dev));
}

int dsv4_cuda_set_device(int dev) {
    return static_cast<int>(cudaSetDevice(dev));
}

int dsv4_cuda_device_synchronize() {
    return static_cast<int>(cudaDeviceSynchronize());
}

int dsv4_cuda_sm_count(int dev, int* out_sms) {
    return static_cast<int>(cudaDeviceGetAttribute(out_sms, cudaDevAttrMultiProcessorCount, dev));
}

int dsv4_cuda_compute_capability(int dev, int* out_major, int* out_minor) {
    cudaError_t err = cudaDeviceGetAttribute(out_major, cudaDevAttrComputeCapabilityMajor, dev);
    if (err != cudaSuccess) return static_cast<int>(err);
    err = cudaDeviceGetAttribute(out_minor, cudaDevAttrComputeCapabilityMinor, dev);
    return static_cast<int>(err);
}

int dsv4_cuda_mem_info(size_t* out_free, size_t* out_total) {
    return static_cast<int>(cudaMemGetInfo(out_free, out_total));
}

int dsv4_cuda_stream_priority_range(int* out_least, int* out_greatest) {
    return static_cast<int>(cudaDeviceGetStreamPriorityRange(out_least, out_greatest));
}

int dsv4_cuda_stream_create(uint64_t* out_stream) {
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err == cudaSuccess) *out_stream = reinterpret_cast<uint64_t>(s);
    return static_cast<int>(err);
}

int dsv4_cuda_stream_create_with_priority(int priority, uint64_t* out_stream) {
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithPriority(&s, cudaStreamNonBlocking, priority);
    if (err == cudaSuccess) *out_stream = reinterpret_cast<uint64_t>(s);
    return static_cast<int>(err);
}

int dsv4_cuda_stream_destroy(uint64_t stream) {
    if (stream == 0) return static_cast<int>(cudaSuccess);
    return static_cast<int>(cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream)));
}

int dsv4_cuda_stream_sync(uint64_t stream) {
    return static_cast<int>(cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream)));
}

int dsv4_cuda_stream_wait_event(uint64_t stream, uint64_t event) {
    return static_cast<int>(
        cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(stream), reinterpret_cast<cudaEvent_t>(event), 0));
}

int dsv4_cuda_stream_wait_event_external(uint64_t stream, uint64_t event) {
    return static_cast<int>(cudaStreamWaitEvent(reinterpret_cast<cudaStream_t>(stream),
                                                reinterpret_cast<cudaEvent_t>(event), cudaEventWaitExternal));
}

int dsv4_cuda_stream_is_capturing(uint64_t stream, int* out_capturing) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    cudaError_t err = cudaStreamIsCapturing(reinterpret_cast<cudaStream_t>(stream), &st);
    if (err == cudaSuccess) {
        *out_capturing = (st == cudaStreamCaptureStatusActive) ? 1 : 0;
    }
    return static_cast<int>(err);
}

int dsv4_cuda_launch_host_func(uint64_t stream, void (*fn)(void*), void* user_data) {
    return static_cast<int>(cudaLaunchHostFunc(reinterpret_cast<cudaStream_t>(stream), fn, user_data));
}

int dsv4_cuda_event_create(int enable_timing, uint64_t* out_event) {
    cudaEvent_t ev = nullptr;
    unsigned int flags = enable_timing ? cudaEventDefault : cudaEventDisableTiming;
    cudaError_t err = cudaEventCreateWithFlags(&ev, flags);
    if (err == cudaSuccess) *out_event = reinterpret_cast<uint64_t>(ev);
    return static_cast<int>(err);
}

int dsv4_cuda_event_destroy(uint64_t event) {
    if (event == 0) return static_cast<int>(cudaSuccess);
    return static_cast<int>(cudaEventDestroy(reinterpret_cast<cudaEvent_t>(event)));
}

int dsv4_cuda_event_record(uint64_t event, uint64_t stream) {
    return static_cast<int>(
        cudaEventRecord(reinterpret_cast<cudaEvent_t>(event), reinterpret_cast<cudaStream_t>(stream)));
}

int dsv4_cuda_event_record_external(uint64_t event, uint64_t stream) {
    return static_cast<int>(cudaEventRecordWithFlags(reinterpret_cast<cudaEvent_t>(event),
                                                     reinterpret_cast<cudaStream_t>(stream),
                                                     cudaEventRecordExternal));
}

int dsv4_cuda_event_sync(uint64_t event) {
    return static_cast<int>(cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(event)));
}

int dsv4_cuda_event_query(uint64_t event, int* out_done) {
    cudaError_t err = cudaEventQuery(reinterpret_cast<cudaEvent_t>(event));
    if (err == cudaSuccess) {
        *out_done = 1;
        return static_cast<int>(cudaSuccess);
    }
    if (err == cudaErrorNotReady) {
        *out_done = 0;
        return static_cast<int>(cudaSuccess);
    }
    return static_cast<int>(err);
}

int dsv4_cuda_event_elapsed_ms(uint64_t start_event, uint64_t end_event, float* out_ms) {
    return static_cast<int>(cudaEventElapsedTime(
        out_ms, reinterpret_cast<cudaEvent_t>(start_event), reinterpret_cast<cudaEvent_t>(end_event)));
}

int dsv4_cuda_malloc(size_t bytes, uint64_t* out_ptr) {
    void* ptr = nullptr;
    cudaError_t err = cudaMalloc(&ptr, bytes);
    if (err == cudaSuccess) *out_ptr = reinterpret_cast<uint64_t>(ptr);
    return static_cast<int>(err);
}

int dsv4_cuda_free(uint64_t ptr) {
    if (ptr == 0) return static_cast<int>(cudaSuccess);
    return static_cast<int>(cudaFree(reinterpret_cast<void*>(ptr)));
}

int dsv4_cuda_memset_async(uint64_t dst, int val, size_t bytes, uint64_t stream) {
    return static_cast<int>(
        cudaMemsetAsync(reinterpret_cast<void*>(dst), val, bytes, reinterpret_cast<cudaStream_t>(stream)));
}

int dsv4_cuda_memcpy_h2d(uint64_t dst, const void* src, size_t bytes) {
    return static_cast<int>(cudaMemcpy(reinterpret_cast<void*>(dst), src, bytes, cudaMemcpyHostToDevice));
}

int dsv4_cuda_memcpy_d2h(void* dst, uint64_t src, size_t bytes) {
    return static_cast<int>(cudaMemcpy(dst, reinterpret_cast<const void*>(src), bytes, cudaMemcpyDeviceToHost));
}

int dsv4_cuda_memcpy_d2d(uint64_t dst, uint64_t src, size_t bytes) {
    return static_cast<int>(
        cudaMemcpy(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), bytes, cudaMemcpyDeviceToDevice));
}

int dsv4_cuda_memcpy_h2d_async(uint64_t dst, const void* src, size_t bytes, uint64_t stream) {
    return static_cast<int>(cudaMemcpyAsync(
        reinterpret_cast<void*>(dst), src, bytes, cudaMemcpyHostToDevice, reinterpret_cast<cudaStream_t>(stream)));
}

int dsv4_cuda_memcpy_d2h_async(void* dst, uint64_t src, size_t bytes, uint64_t stream) {
    return static_cast<int>(cudaMemcpyAsync(
        dst, reinterpret_cast<const void*>(src), bytes, cudaMemcpyDeviceToHost, reinterpret_cast<cudaStream_t>(stream)));
}

int dsv4_cuda_memcpy_d2d_async(uint64_t dst, uint64_t src, size_t bytes, uint64_t stream) {
    return static_cast<int>(cudaMemcpyAsync(reinterpret_cast<void*>(dst), reinterpret_cast<const void*>(src), bytes,
                                            cudaMemcpyDeviceToDevice, reinterpret_cast<cudaStream_t>(stream)));
}

int dsv4_cuda_host_alloc_uva(size_t bytes, void** out_host_ptr, uint64_t* out_dev_ptr) {
    void* host = nullptr;
    cudaError_t err = cudaHostAlloc(&host, bytes, cudaHostAllocMapped | cudaHostAllocPortable);
    if (err != cudaSuccess) return static_cast<int>(err);
    void* dev = nullptr;
    err = cudaHostGetDevicePointer(&dev, host, 0);
    if (err != cudaSuccess) {
        cudaFreeHost(host);
        return static_cast<int>(err);
    }
    *out_host_ptr = host;
    *out_dev_ptr = reinterpret_cast<uint64_t>(dev);
    return static_cast<int>(cudaSuccess);
}

int dsv4_cuda_host_free(void* host_ptr) {
    if (host_ptr == nullptr) return static_cast<int>(cudaSuccess);
    return static_cast<int>(cudaFreeHost(host_ptr));
}

int dsv4_cuda_graph_capture_begin(uint64_t stream, int relaxed) {
    cudaStreamCaptureMode mode = relaxed ? cudaStreamCaptureModeRelaxed : cudaStreamCaptureModeThreadLocal;
    return static_cast<int>(cudaStreamBeginCapture(reinterpret_cast<cudaStream_t>(stream), mode));
}

int dsv4_cuda_graph_capture_end_instantiate(uint64_t stream, uint64_t* out_exec) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(reinterpret_cast<cudaStream_t>(stream), &graph);
    if (err != cudaSuccess) return static_cast<int>(err);
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) return static_cast<int>(err);
    *out_exec = reinterpret_cast<uint64_t>(exec);
    return static_cast<int>(cudaSuccess);
}

int dsv4_cuda_graph_launch(uint64_t exec, uint64_t stream) {
    return static_cast<int>(
        cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(exec), reinterpret_cast<cudaStream_t>(stream)));
}

int dsv4_cuda_graph_exec_destroy(uint64_t exec) {
    if (exec == 0) return static_cast<int>(cudaSuccess);
    return static_cast<int>(cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(exec)));
}

// Create a CUDA Green Context SM partition + stream via Driver API (`cuGreenCtxCreate`),
// falling back cleanly to a non-blocking runtime side stream when unsupported or SM count
// cannot be partitioned on the active device.
int dsv4_cuda_green_ctx_create(int device, unsigned int min_sm_count, uint64_t* out_ctx,
                              uint64_t* out_stream, int* out_actual_sms, int* out_is_green) {
    *out_ctx = 0;
    *out_stream = 0;
    *out_actual_sms = 0;
    *out_is_green = 0;

    // Ensure the runtime primary context is initialized on `device`.
    cudaError_t rt_err = cudaSetDevice(device);
    if (rt_err != cudaSuccess) return static_cast<int>(rt_err);
    rt_err = cudaFree(nullptr);
    if (rt_err != cudaSuccess) return static_cast<int>(rt_err);

    const char* hp_env = std::getenv("DSV4_SIDE_HIGH_PRIO");
    const bool use_high_prio = (!hp_env || hp_env[0] != '0');
    int stream_prio = 0;
    if (use_high_prio) {
        int least_prio = 0, greatest_prio = 0;
        if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess) {
            stream_prio = greatest_prio;
        }
    }

#if defined(CUDA_VERSION) && CUDA_VERSION >= 12040
    if (min_sm_count > 0 && cuInit(0) == CUDA_SUCCESS) {
        CUdevice cu_dev = 0;
        CUdevResource sm_res{};
        if (cuDeviceGet(&cu_dev, device) == CUDA_SUCCESS &&
            cuDeviceGetDevResource(cu_dev, &sm_res, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS) {
            unsigned int nb_groups = 1;
            CUdevResource split_res{};
            CUdevResource rem_res{};
            if (cuDevSmResourceSplitByCount(&split_res, &nb_groups, &sm_res, &rem_res, 0, min_sm_count) ==
                    CUDA_SUCCESS &&
                nb_groups >= 1) {
                CUdevResourceDesc desc = nullptr;
                if (cuDevResourceGenerateDesc(&desc, &split_res, 1) == CUDA_SUCCESS) {
                    CUgreenCtx gctx = nullptr;
                    CUresult g_res = cuGreenCtxCreate(&gctx, desc, cu_dev, CU_GREEN_CTX_DEFAULT_STREAM);
                    if (g_res == CUDA_SUCCESS && gctx != nullptr) {
                        CUstream gstream = nullptr;
                        if (cuGreenCtxStreamCreate(&gstream, gctx, CU_STREAM_NON_BLOCKING, stream_prio) ==
                                CUDA_SUCCESS &&
                            gstream != nullptr) {
                            *out_ctx = reinterpret_cast<uint64_t>(gctx);
                            *out_stream = reinterpret_cast<uint64_t>(gstream);
                            *out_actual_sms = static_cast<int>(split_res.sm.smCount);
                            *out_is_green = 1;
                            return static_cast<int>(cudaSuccess);
                        }
                        cuGreenCtxDestroy(gctx);
                    }
                }
            }
        }
    }
#endif

    // Clean fallback: regular non-blocking side stream.
    cudaStream_t fallback = nullptr;
    rt_err = cudaStreamCreateWithPriority(&fallback, cudaStreamNonBlocking, stream_prio);
    if (rt_err != cudaSuccess) return static_cast<int>(rt_err);
    *out_ctx = 0;
    *out_stream = reinterpret_cast<uint64_t>(fallback);
    *out_actual_sms = 0;
    *out_is_green = 0;
    return static_cast<int>(cudaSuccess);
}

int dsv4_cuda_green_ctx_destroy(uint64_t ctx, uint64_t stream) {
    if (ctx != 0) {
#if defined(CUDA_VERSION) && CUDA_VERSION >= 12040
        if (stream != 0) {
            cuStreamDestroy(reinterpret_cast<CUstream>(stream));
        }
        CUresult res = cuGreenCtxDestroy(reinterpret_cast<CUgreenCtx>(ctx));
        return res == CUDA_SUCCESS ? static_cast<int>(cudaSuccess) : static_cast<int>(cudaErrorUnknown);
#endif
    }
    if (stream != 0) {
        return static_cast<int>(cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream)));
    }
    return static_cast<int>(cudaSuccess);
}

int dsv4_cuda_launch_kernel_pdl(const void* func, uint32_t gx, uint32_t gy, uint32_t gz, uint32_t bx, uint32_t by,
                               uint32_t bz, void** args, size_t smem, uint64_t stream, int enable_pdl) {
    dim3 grid(gx, gy, gz);
    dim3 block(bx, by, bz);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (enable_pdl && !g_pdl_unsupported.load(std::memory_order_relaxed)) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = s;
        cudaLaunchAttribute attr[1] = {};
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        cudaError_t err = cudaLaunchKernelExC(&cfg, func, args);
        if (err == cudaSuccess) return static_cast<int>(cudaSuccess);
        if (err != cudaErrorNotSupported && err != cudaErrorInvalidValue) {
            return static_cast<int>(err);
        }
        (void)cudaGetLastError();
        g_pdl_unsupported.store(true, std::memory_order_relaxed);
    }
    return static_cast<int>(cudaLaunchKernel(func, grid, block, args, smem, s));
}

int dsv4_cuda_l2_prefetch_ranges(const uint64_t* ptrs, const uint64_t* sizes, int count, int chunk_bytes, int blocks,
                                int64_t delay_ns, int64_t wave_ns, uint64_t stream) {
    if (count < 0) return static_cast<int>(cudaErrorInvalidValue);
    if (count == 0) return static_cast<int>(cudaSuccess);
    if (chunk_bytes < 16 || (chunk_bytes % 16) != 0 || chunk_bytes > (1 << 20) || blocks < 1) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    for (int offset = 0; offset < count; offset += kL2PfMaxRanges) {
        L2PfArgs a;
        std::memset(&a, 0, sizeof(a));
        int batch = count - offset;
        if (batch > kL2PfMaxRanges) batch = kL2PfMaxRanges;
        long long total_chunks = 0;
        for (int i = 0; i < batch; ++i) {
            const uint64_t ptr = ptrs[offset + i];
            const uint64_t sz = sizes[offset + i];
            if (ptr == 0 || (ptr % 16) != 0 || sz == 0 || (sz % 16) != 0) {
                return static_cast<int>(cudaErrorInvalidValue);
            }
            a.p[a.count] = reinterpret_cast<const char*>(ptr);
            a.n[a.count] = static_cast<long long>(sz);
            total_chunks += (static_cast<long long>(sz) + chunk_bytes - 1) / chunk_bytes;
            a.end[a.count] = total_chunks;
            ++a.count;
        }
        a.chunk = chunk_bytes;
        a.delay_ns = (offset == 0) ? static_cast<long long>(delay_ns) : 0;
        a.wave_ns = static_cast<long long>(wave_ns);
        if (a.count == 0 || total_chunks == 0) continue;
        const long long threads = 128;
        const long long need = (total_chunks + threads - 1) / threads;
        const unsigned int grid = (wave_ns > 0) ? 1u : static_cast<unsigned int>(need < blocks ? need : blocks);
        dsv4_l2pf_kernel<<<grid, static_cast<unsigned int>(threads), 0, s>>>(a);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    return static_cast<int>(cudaSuccess);
}

int dsv4_cuda_l2_cache_size(int dev, int* out_bytes) {
    return static_cast<int>(cudaDeviceGetAttribute(out_bytes, cudaDevAttrL2CacheSize, dev));
}

int dsv4_cuda_max_persisting_l2_cache_size(int dev, int* out_bytes) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    return static_cast<int>(cudaDeviceGetAttribute(out_bytes, cudaDevAttrMaxPersistingL2CacheSize, dev));
#else
    (void)dev;
    *out_bytes = 0;
    return static_cast<int>(cudaSuccess);
#endif
}

int dsv4_cuda_max_access_policy_window_size(int dev, int* out_bytes) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    return static_cast<int>(cudaDeviceGetAttribute(out_bytes, cudaDevAttrMaxAccessPolicyWindowSize, dev));
#else
    (void)dev;
    *out_bytes = 0;
    return static_cast<int>(cudaSuccess);
#endif
}

int dsv4_cuda_set_persisting_l2_cache_size(size_t bytes) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    return static_cast<int>(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes));
#else
    (void)bytes;
    return static_cast<int>(cudaErrorNotSupported);
#endif
}

int dsv4_cuda_get_persisting_l2_cache_size(size_t* out_bytes) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    return static_cast<int>(cudaDeviceGetLimit(out_bytes, cudaLimitPersistingL2CacheSize));
#else
    *out_bytes = 0;
    return static_cast<int>(cudaErrorNotSupported);
#endif
}

int dsv4_cuda_reset_persisting_l2_cache() {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    return static_cast<int>(cudaCtxResetPersistingL2Cache());
#else
    return static_cast<int>(cudaErrorNotSupported);
#endif
}

int dsv4_cuda_stream_set_access_policy_window(uint64_t stream, uint64_t base_ptr, size_t num_bytes, float hit_ratio,
                                             int hit_prop, int miss_prop) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    auto map_prop = [](int prop, cudaAccessProperty* out) -> bool {
        switch (prop) {
            case 0: *out = cudaAccessPropertyNormal; return true;
            case 1: *out = cudaAccessPropertyStreaming; return true;
            case 2: *out = cudaAccessPropertyPersisting; return true;
            default: return false;
        }
    };
    cudaAccessProperty hp = cudaAccessPropertyNormal;
    cudaAccessProperty mp = cudaAccessPropertyNormal;
    if (!map_prop(hit_prop, &hp) || !map_prop(miss_prop, &mp)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (!(hit_ratio >= 0.0f && hit_ratio <= 1.0f)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (num_bytes > 0 && (base_ptr == 0 || mp == cudaAccessPropertyPersisting)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    cudaStreamAttrValue attr = {};
    if (num_bytes == 0) {
        attr.accessPolicyWindow.base_ptr = nullptr;
        attr.accessPolicyWindow.num_bytes = 0;
        attr.accessPolicyWindow.hitRatio = 0.0f;
        attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
        attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    } else {
        attr.accessPolicyWindow.base_ptr = reinterpret_cast<void*>(base_ptr);
        attr.accessPolicyWindow.num_bytes = num_bytes;
        attr.accessPolicyWindow.hitRatio = hit_ratio;
        attr.accessPolicyWindow.hitProp = hp;
        attr.accessPolicyWindow.missProp = mp;
    }
    return static_cast<int>(
        cudaStreamSetAttribute(reinterpret_cast<cudaStream_t>(stream), cudaStreamAttributeAccessPolicyWindow, &attr));
#else
    (void)stream;
    (void)base_ptr;
    (void)num_bytes;
    (void)hit_ratio;
    (void)hit_prop;
    (void)miss_prop;
    return static_cast<int>(cudaErrorNotSupported);
#endif
}

}  // extern "C"
