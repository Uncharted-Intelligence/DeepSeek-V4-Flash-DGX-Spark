// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence
#pragma once

// Standalone device-side RoCE one-shot collective helpers for `dsv4-comm` persistent GPU kernels.
//
// Protocol-identical to `roce_proxy.c` and `roce_kernels.cu` (ZERO C proxy changes required):
// - Monotonic `seq` is loaded from `desc->epoch_addr` ONCE at kernel entry (`roce_dev_begin`),
//   incremented in registers per inline collective, and committed ONCE at kernel exit
//   (`roce_dev_commit`), preserving 100% interoperability with standalone `RoceOneshotComm`.
// - Single-CTA doorbell + single-CTA `.sys` flag polling eliminates redundant `.sys` coherence
//   traffic across resident CTAs.
// - Monotonic generation GPU-scope grid barrier (`gpu_grid_barrier`) allows standard `<<<grid, block>>>`
//   persistent launches that remain 100% CUDA-graph capturable and deadlock-free even when two
//   ranks share one GPU in loopback tests (no cooperative-launch exclusivity lock).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

typedef struct Dsv4RoceDeviceDesc {
    uint64_t recv_base;
    uint64_t flag_base;
    uint64_t send_base;
    uint64_t ctrl_base;
    uint64_t slot_bytes;
    uint64_t epoch_addr;
    uint64_t poison_addr;
    uint64_t spin_limit;
    uint32_t world_size;
    uint32_t rank;
    uint32_t hca_count;
    uint32_t reserved;
} Dsv4RoceDeviceDesc;

static_assert(sizeof(Dsv4RoceDeviceDesc) == 80, "Dsv4RoceDeviceDesc must be exactly 80 bytes");

namespace dsv4_comm {

constexpr uint32_t kRoceDevSlots = 4u;
constexpr uint32_t kRoceDevSlotMask = 3u;
constexpr uint32_t kRoceDevFlagStride = 128u;

struct RoceDeviceState {
    uint32_t seq;
    uint32_t poisoned;
};

namespace detail {

__device__ __forceinline__ uint32_t ld_relaxed_gpu_u32(uint64_t addr) {
    uint32_t val;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(addr));
    return val;
}

__device__ __forceinline__ uint32_t ld_acquire_gpu_u32(uint64_t addr) {
    uint32_t val;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(addr) : "memory");
    return val;
}

__device__ __forceinline__ uint32_t ld_relaxed_sys_u32(uint64_t addr) {
    uint32_t val;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(val) : "l"(addr));
    return val;
}

__device__ __forceinline__ uint32_t atom_add_acq_rel_gpu_u32(uint64_t addr, uint32_t v) {
    uint32_t prior;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;"
                 : "=r"(prior)
                 : "l"(addr), "r"(v)
                 : "memory");
    return prior;
}

__device__ __forceinline__ void st_relaxed_gpu_u32(uint64_t addr, uint32_t v) {
    asm volatile("st.relaxed.gpu.global.u32 [%0], %1;" : : "l"(addr), "r"(v));
}

__device__ __forceinline__ void st_release_gpu_u32(uint64_t addr, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" : : "l"(addr), "r"(v) : "memory");
}

__device__ __forceinline__ void st_relaxed_sys_u32(uint64_t addr, uint32_t v) {
    asm volatile("st.relaxed.sys.global.u32 [%0], %1;" : : "l"(addr), "r"(v));
}

__device__ __forceinline__ void st_release_sys_u32(uint64_t addr, uint32_t v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;" : : "l"(addr), "r"(v) : "memory");
}

__device__ __forceinline__ void fence_sc_sys() {
    asm volatile("fence.sc.sys;" ::: "memory");
}

__device__ __forceinline__ uint32_t spin_until_eq_acquire_sys(
    uint64_t addr, uint32_t expected, uint32_t limit) {
    uint32_t timed_out = 0;
    asm volatile(
        "{\n\t"
        ".reg .pred pending, expired;\n\t"
        ".reg .b32 seen, polls;\n\t"
        "mov.u32 polls, 0;\n\t"
        "mov.u32 %0, 0;\n\t"
        "dsv4_dev_roce_wait_%=:\n\t"
        "ld.acquire.sys.global.u32 seen, [%1];\n\t"
        "setp.ne.u32 pending, seen, %2;\n\t"
        "@!pending bra dsv4_dev_roce_done_%=;\n\t"
        "add.u32 polls, polls, 1;\n\t"
        "setp.ge.u32 expired, polls, %3;\n\t"
        "@!expired bra dsv4_dev_roce_wait_%=;\n\t"
        "mov.u32 %0, 1;\n\t"
        "dsv4_dev_roce_done_%=:\n\t"
        "}"
        : "=r"(timed_out)
        : "l"(addr), "r"(expected), "r"(limit)
        : "memory");
    return timed_out;
}

// Monotonic generation GPU-scope grid barrier (zero reset across CUDA graph replays,
// works across varying `gridDim.x` between launches, requires `gridDim.x <= max_resident_ctas`).
__device__ __forceinline__ void gpu_grid_barrier(
    uint64_t arrive_addr, uint64_t release_addr, uint32_t &gen) {
    __syncthreads();
    if (gridDim.x > 1u) {
        const uint32_t next_gen = gen + 1u;
        if (threadIdx.x == 0u) {
            const uint32_t prior = atom_add_acq_rel_gpu_u32(arrive_addr, 1u);
            if (prior + 1u == gridDim.x) {
                st_relaxed_gpu_u32(arrive_addr, 0u);
                st_release_gpu_u32(release_addr, next_gen);
            } else {
                while (ld_acquire_gpu_u32(release_addr) != next_gen) {
                    // Spin on GPU L2-coherent release generation.
                }
            }
        }
        __syncthreads();
        gen = next_gen;
    }
}

__device__ __forceinline__ void cta0_ring_doorbell(
    const Dsv4RoceDeviceDesc &desc, uint32_t seq, uint32_t nbytes) {
    const uint64_t slot = static_cast<uint64_t>(seq & kRoceDevSlotMask);
    fence_sc_sys();
    st_relaxed_sys_u32(desc.ctrl_base + 4ULL, nbytes);
    st_relaxed_sys_u32(desc.ctrl_base + 32ULL + slot * 4ULL, nbytes);
    st_release_sys_u32(desc.ctrl_base, seq);
}

// Executed strictly by CTA 0 (`blockIdx.x == 0`): only `world_size * hca_count` threads
// poll `flag[peer][slot][hca]` via `ld.acquire.sys`.
__device__ __forceinline__ void cta0_poll_peer_flags(
    const Dsv4RoceDeviceDesc &desc, uint32_t seq) {
    const uint32_t tid = threadIdx.x;
    const uint32_t total = desc.world_size * desc.hca_count;
    if (tid < total) {
        const uint32_t peer = tid / desc.hca_count;
        const uint32_t hca = tid - peer * desc.hca_count;
        if (peer != desc.rank) {
            const uint64_t slot = static_cast<uint64_t>(seq & kRoceDevSlotMask);
            const uint64_t flag_addr =
                desc.flag_base +
                ((static_cast<uint64_t>(peer) * kRoceDevSlots + slot) *
                     static_cast<uint64_t>(desc.hca_count) +
                 static_cast<uint64_t>(hca)) *
                    static_cast<uint64_t>(kRoceDevFlagStride);
            const uint32_t limit = static_cast<uint32_t>(desc.spin_limit);
            const uint32_t timed_out = spin_until_eq_acquire_sys(flag_addr, seq, limit);
            if (timed_out != 0u) {
                st_relaxed_sys_u32(desc.ctrl_base + 12ULL, peer);
                st_relaxed_sys_u32(desc.ctrl_base + 24ULL, hca);
                st_relaxed_sys_u32(desc.ctrl_base + 8ULL, seq);
                st_release_gpu_u32(desc.poison_addr, seq);
            }
        }
    }
}

} // namespace detail

__device__ __forceinline__ RoceDeviceState roce_dev_begin(const Dsv4RoceDeviceDesc &desc) {
    RoceDeviceState st{0u, 0u};
    if (desc.world_size <= 1u) {
        return st;
    }
    st.poisoned = detail::ld_relaxed_gpu_u32(desc.poison_addr);
    st.seq = detail::ld_relaxed_gpu_u32(desc.epoch_addr);
    return st;
}

__device__ __forceinline__ void roce_dev_commit_cta0(
    const Dsv4RoceDeviceDesc &desc, RoceDeviceState st) {
    if (desc.world_size <= 1u) {
        return;
    }
    if (blockIdx.x == 0u && threadIdx.x == 0u && st.poisoned == 0u &&
        detail::ld_relaxed_gpu_u32(desc.poison_addr) == 0u) {
        detail::st_release_gpu_u32(desc.epoch_addr, st.seq);
    }
}

__device__ __forceinline__ uint64_t roce_dev_send_slot(
    const Dsv4RoceDeviceDesc &desc, uint32_t seq) {
    const uint64_t slot = static_cast<uint64_t>(seq & kRoceDevSlotMask);
    return desc.send_base + slot * desc.slot_bytes;
}

__device__ __forceinline__ uint64_t roce_dev_recv_slot(
    const Dsv4RoceDeviceDesc &desc, uint32_t seq, uint32_t peer) {
    const uint64_t slot = static_cast<uint64_t>(seq & kRoceDevSlotMask);
    return desc.recv_base +
           (static_cast<uint64_t>(peer) * kRoceDevSlots + slot) * desc.slot_bytes;
}

} // namespace dsv4_comm
