// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence
#pragma once

// Shared PTX, doorbell, epoch, pack/unpack, and PDL launch helpers for dsv4-comm
// CUDA translation units (reusing system-scope PTX primitives from roce_device.cuh).

#include "roce_device.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace dsv4_comm_ptx {

using dsv4_comm::detail::atom_add_acq_rel_gpu_u32;
using dsv4_comm::detail::fence_sc_sys;
using dsv4_comm::detail::ld_relaxed_gpu_u32;
using dsv4_comm::detail::ld_relaxed_sys_u32;
using dsv4_comm::detail::spin_until_eq_acquire_sys;
using dsv4_comm::detail::st_relaxed_sys_u32;
using dsv4_comm::detail::st_release_gpu_u32;

constexpr uint32_t kPackBytes = 16;
constexpr int kSlots = 4;
constexpr uint32_t kSlotMask = 3u;
constexpr int kFlagStride = 128;

constexpr int kDtypeBf16 = 0;
constexpr int kDtypeF16 = 1;
constexpr int kDtypeF32 = 2;

__device__ __forceinline__ void fence_sc_gpu() {
    asm volatile("fence.sc.gpu;" ::: "memory");
}

__device__ __forceinline__ uint4 ld_global_v4_u32(uint64_t addr) {
    uint4 out;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(addr));
    return out;
}

__device__ __forceinline__ uint4 ld_relaxed_sys_v4_u32(uint64_t addr) {
    uint4 out;
    asm volatile("ld.relaxed.sys.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(addr));
    return out;
}

__device__ __forceinline__ void st_global_v4_u32(uint64_t addr, uint4 v) {
    asm volatile("st.global.v4.u32 [%0], {%1, %2, %3, %4};"
                 :
                 : "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

__device__ __forceinline__ uint4 ld_ca_v4_u32(uint64_t addr) {
    uint4 out;
    asm volatile("ld.global.ca.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
                 : "l"(addr));
    return out;
}

__device__ __forceinline__ uint2 ld_ca_u2(uint64_t addr) {
    uint2 out;
    asm volatile("ld.global.ca.v2.u32 {%0, %1}, [%2];"
                 : "=r"(out.x), "=r"(out.y)
                 : "l"(addr));
    return out;
}

__device__ __forceinline__ uint2 ld_cs_u2(uint64_t addr) {
    uint2 out;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];"
                 : "=r"(out.x), "=r"(out.y)
                 : "l"(addr));
    return out;
}

__device__ __forceinline__ uint2 ld_relaxed_sys_u2(uint64_t addr) {
    uint2 out;
    asm volatile("ld.relaxed.sys.global.v2.u32 {%0, %1}, [%2];"
                 : "=r"(out.x), "=r"(out.y)
                 : "l"(addr));
    return out;
}

__device__ __forceinline__ void st_cs_u2(uint64_t addr, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                 :
                 : "l"(addr), "r"(v.x), "r"(v.y)
                 : "memory");
}

__device__ __forceinline__ void unpack_bf16x2(uint32_t w, float &lo, float &hi) {
    asm("{\n\t"
        ".reg .b16 blo, bhi;\n\t"
        "mov.b32 {blo, bhi}, %2;\n\t"
        "cvt.f32.bf16 %0, blo;\n\t"
        "cvt.f32.bf16 %1, bhi;\n\t"
        "}"
        : "=f"(lo), "=f"(hi)
        : "r"(w));
}

__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    __nv_bfloat162 h2 = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t *>(&h2);
}

__device__ __forceinline__ void unpack_f16x2(uint32_t w, float &lo, float &hi) {
    asm("{\n\t"
        ".reg .b16 flo, fhi;\n\t"
        "mov.b32 {flo, fhi}, %2;\n\t"
        "cvt.f32.f16 %0, flo;\n\t"
        "cvt.f32.f16 %1, fhi;\n\t"
        "}"
        : "=f"(lo), "=f"(hi)
        : "r"(w));
}

__device__ __forceinline__ uint32_t pack_f16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ void ring_doorbell_only(
    uint32_t seq,
    uint64_t slot,
    uint32_t nbytes,
    uint64_t ctrl_base,
    uint64_t stage_counter_addr) {
    const int tid = threadIdx.x;
    const uint32_t gdim = gridDim.x;
    __syncthreads();
    if (tid == 0) {
        fence_sc_sys();
        bool is_last = true;
        if (gdim > 1u) {
            uint32_t prior = atom_add_acq_rel_gpu_u32(stage_counter_addr, 1u);
            is_last = ((prior + 1u) % gdim == 0u);
        }
        if (is_last) {
            st_relaxed_sys_u32(ctrl_base + 4ULL, nbytes);
            st_relaxed_sys_u32(ctrl_base + 32ULL + slot * 4ULL, nbytes);
            fence_sc_sys();
            st_relaxed_sys_u32(ctrl_base, seq);
        }
    }
}

__device__ __forceinline__ void wait_peer_flags(
    uint32_t seq,
    uint64_t slot,
    int world_size,
    int rank,
    int hca_count,
    uint64_t flag_base,
    uint64_t ctrl_base,
    uint64_t poison_addr,
    uint32_t spin_limit) {
    const int tid = threadIdx.x;
    if (tid < world_size * hca_count) {
        int peer = tid / hca_count;
        int hca = tid - peer * hca_count;
        if (peer != rank) {
            uint64_t flag_addr =
                flag_base +
                (((uint64_t)peer * kSlots + slot) * (uint64_t)hca_count + (uint64_t)hca) *
                    (uint64_t)kFlagStride;
            uint32_t timed_out = spin_until_eq_acquire_sys(flag_addr, seq, spin_limit);
            if (timed_out != 0u) {
                st_relaxed_sys_u32(ctrl_base + 12ULL, (uint32_t)peer);
                st_relaxed_sys_u32(ctrl_base + 24ULL, (uint32_t)hca);
                st_relaxed_sys_u32(ctrl_base + 8ULL, seq);
                st_release_gpu_u32(poison_addr, seq);
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void ring_doorbell_and_wait(
    uint32_t seq,
    uint64_t slot,
    uint32_t nbytes,
    int world_size,
    int rank,
    int hca_count,
    uint64_t flag_base,
    uint64_t ctrl_base,
    uint64_t stage_counter_addr,
    uint64_t poison_addr,
    uint32_t spin_limit) {
    ring_doorbell_only(seq, slot, nbytes, ctrl_base, stage_counter_addr);
    wait_peer_flags(seq, slot, world_size, rank, hca_count,
                    flag_base, ctrl_base, poison_addr, spin_limit);
}

__device__ __forceinline__ void advance_epoch(
    uint32_t seq,
    uint64_t ctrl_base,
    uint64_t tail_counter_addr,
    uint64_t epoch_addr) {
    if (gridDim.x == 1u) {
        __syncthreads();
        if (threadIdx.x == 0 && ld_relaxed_sys_u32(ctrl_base + 8ULL) == 0u) {
            st_release_gpu_u32(epoch_addr, seq);
        }
        return;
    }
    fence_sc_gpu();
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t prior = atom_add_acq_rel_gpu_u32(tail_counter_addr, 1u);
        if ((prior + 1u) % gridDim.x == 0u) {
            fence_sc_gpu();
            if (ld_relaxed_sys_u32(ctrl_base + 8ULL) == 0u) {
                st_release_gpu_u32(epoch_addr, seq);
            }
        }
    }
}

__device__ __forceinline__ void roce_griddep_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void roce_griddep_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

inline bool roce_pdl_enabled() {
    static const bool on = [] {
        const char *v = std::getenv("DSV4_EXL3_PDL");
        return !(v && std::strcmp(v, "0") == 0);
    }();
    return on;
}

template <typename... KArgs, typename... Args>
inline cudaError_t roce_launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem,
                                   cudaStream_t stream, Args &&...args) {
    static std::atomic<bool> pdl_unsupported{false};
    if (roce_pdl_enabled() && !pdl_unsupported.load(std::memory_order_relaxed)) {
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = grid;
        cfg.blockDim = block;
        cfg.dynamicSmemBytes = smem;
        cfg.stream = stream;
        cudaLaunchAttribute attr[1] = {};
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
        cudaError_t err = cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
        if (err == cudaSuccess) return err;
        if (err != cudaErrorNotSupported && err != cudaErrorInvalidValue) return err;
        (void)cudaGetLastError();
        pdl_unsupported.store(true, std::memory_order_relaxed);
    }
    kernel<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
    return cudaGetLastError();
}

inline int preload_func_list(const void *const *funcs, size_t count) {
    cudaFuncAttributes attr;
    for (size_t i = 0; i < count; ++i) {
        cudaError_t err = cudaFuncGetAttributes(&attr, funcs[i]);
        if (err != cudaSuccess) {
            return static_cast<int>(err);
        }
    }
    return 0;
}

} // namespace dsv4_comm_ptx
