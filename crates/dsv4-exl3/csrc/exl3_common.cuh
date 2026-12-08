// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence
// Pure-CUDA shared device helpers for `dsv4-exl3` (`sm_121a`, zero PyTorch/ATen headers):
// - mbarrier / TMA bulk-copy / cp.async wrappers with mandatory stage release fences
// - exact EXL3 `mul1` (`0x83DCD12D`) & `mcg` (`0xCBAC1FED`) trellis tile decode into m16n8k16 B fragments
// - mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32
// - 128-wide normalized Hadamard (`had128`, `1/sqrt(128)`)
// - Clamped SwiGLU (`swiglu_clamp`)
// - Programmatic Dependent Launch (PDL) host/device helpers
//
// Attribution (see `../../../NOTICE` and `../../../THIRD_PARTY.md`):
// - EXL3 `mul1` (`0x83DCD12D`), `mcg` (`0xCBAC1FED`), `LaneDq`, and 128-wide Hadamard
//   match ExLlamaV3 (Copyright (c) 2025 Turboderp, MIT; `../../../third_party/LICENSES/exllamav3-MIT.txt`).
// - `stage_release_fence` (`fence.proxy.async.shared::cta`) follows b12x (Apache-2.0).
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace dsv4_exl3 {

constexpr float RSQRT128 = 0.08838834764831845f;

// -----------------------------------------------------------------------------
// Shared-memory barriers, TMA bulk copies, cp.async, and release fences

__device__ __forceinline__ uint32_t smem_u32(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void mbar_init(uint64_t* bar, uint32_t count) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(smem_u32(bar)), "r"(count) : "memory");
}

__device__ __forceinline__ void mbar_inval(uint64_t* bar) {
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];\n" :: "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbar_fence_init() {
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* bar, uint32_t bytes) {
    asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
                 :: "r"(smem_u32(bar)), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx_s(uint32_t bar_s, uint32_t bytes) {
    asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n"
                 :: "r"(bar_s), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_arrive(uint64_t* bar) {
    asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}\n"
                 :: "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* bar, uint32_t parity) {
    asm volatile("{\n.reg .pred p;\nWAIT:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT;\n}\n"
                 :: "r"(smem_u32(bar)), "r"(parity) : "memory");
}

__device__ __forceinline__ void mbar_arrive_s(uint32_t bar) {
    asm volatile("{\n.reg .b64 st;\nmbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(bar) : "memory");
}

__device__ __forceinline__ void mbar_wait_s(uint32_t bar, uint32_t parity) {
    asm volatile("{\n.reg .pred p;\nWAIT:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT;\n}\n"
                 :: "r"(bar), "r"(parity) : "memory");
}

// Mandatory TMA / async-proxy stage release fence (`b12x-stage-release-race` guard):
// orders all consumer generic shared-memory loads before releasing the ring stage back to
// TMA bulk copy or cp.async refill.
__device__ __forceinline__ void stage_release_fence() {
    __syncwarp();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}

// Read-once L2::evict_first policy — strictly for once-read EXL3 trellis weights,
// NEVER for dense scratch (`ws`/`ctr`), shared activations (`c.act`), or residual buffers!
__device__ __forceinline__ uint64_t weight_evict_first_policy() {
    uint64_t pol = 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol));
#endif
    return pol;
}

__device__ __forceinline__ uint64_t moe_weight_evict_first_policy() {
    return weight_evict_first_policy();
}

__device__ __forceinline__ void cp_async16_evict_first(uint32_t dst, const void* src, uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(src), "l"(pol) : "memory");
#else
    cp_async16(dst, src);
#endif
}

__device__ __forceinline__ void cp_async_arrive_noinc(uint32_t bar) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];\n" :: "r"(bar) : "memory");
}

__device__ __forceinline__ void bulk_load(void* dst, const void* src, uint32_t bytes, uint64_t* bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(smem_u32(dst)), "l"(src), "r"(bytes), "r"(smem_u32(bar)) : "memory");
}

__device__ __forceinline__ void bulk_load_s(uint32_t dst_s, const void* src, uint32_t bytes, uint32_t bar_s) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                 :: "r"(dst_s), "l"(src), "r"(bytes), "r"(bar_s) : "memory");
}

__device__ __forceinline__ void bulk_load_evict_first_s(uint32_t dst_s, const void* src, uint32_t bytes, uint32_t bar_s,
                                                        uint64_t pol) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile(
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;\n"
        :: "r"(dst_s), "l"(src), "r"(bytes), "r"(bar_s), "l"(pol) : "memory");
#else
    bulk_load_s(dst_s, src, bytes, bar_s);
#endif
}

// -----------------------------------------------------------------------------
// PDL (Programmatic Dependent Launch) & release/acquire memory ops

__device__ __forceinline__ void griddep_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void griddep_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ int ld_acquire_gpu(const int* p) {
    int v;
    asm volatile("ld.acquire.gpu.global.s32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void red_release_gpu_add(int* p, int v) {
    asm volatile("red.release.gpu.global.add.s32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}

__device__ __forceinline__ void st_release_gpu(int* p, int v) {
    asm volatile("st.release.gpu.global.s32 [%0], %1;\n" :: "l"(p), "r"(v) : "memory");
}

inline bool pdl_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("DSV4_EXL3_PDL");
        return !(v && std::strcmp(v, "0") == 0);
    }();
    return on;
}

template <typename... KArgs, typename... Args>
inline cudaError_t launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                              Args&&... args) {
    static std::atomic<bool> pdl_unsupported{false};
    if (pdl_enabled() && !pdl_unsupported.load(std::memory_order_relaxed)) {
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

// -----------------------------------------------------------------------------
// EXL3 `mul1` (`0x83DCD12D`) tile decode straight into m16n8k16 B fragments

__device__ __forceinline__ uint32_t fshift(uint32_t b, uint32_t a, int shift) {
    uint64_t merged = (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
    return static_cast<uint32_t>(merged >> shift);
}

__device__ __forceinline__ uint32_t bfe16(uint32_t src, int pos) { return (src >> pos) & 0xffffu; }

__device__ __forceinline__ half2 mul1_2(uint32_t w0, uint32_t w1) {
    uint32_t x0 = w0 * 0x83DCD12Du;
    uint32_t x1 = w1 * 0x83DCD12Du;
    uint32_t s0 = __dp4a(x0, 0x01010101u, 0x6400u);
    uint32_t s1 = __dp4a(x1, 0x01010101u, 0x6400u);
    const half2 k_inv = __half2half2(__ushort_as_half(0x1eee));
    const half2 k_bias = __half2half2(__ushort_as_half(0xc931));
    half2 h = __halves2half2(__ushort_as_half(static_cast<unsigned short>(s0)),
                             __ushort_as_half(static_cast<unsigned short>(s1)));
    return __hfma2(h, k_inv, k_bias);
}

__device__ __forceinline__ half2 mcg_2(uint32_t w0, uint32_t w1) {
    uint32_t x0 = ((w0 * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint32_t x1 = ((w1 * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    uint32_t lo = __byte_perm(x0, x1, 0x5410);
    uint32_t hi = __byte_perm(x0, x1, 0x7632);
    return __hadd2(*reinterpret_cast<const half2*>(&lo), *reinterpret_cast<const half2*>(&hi));
}

template <int CB>
__device__ __forceinline__ half2 cb_2(uint32_t w0, uint32_t w1) {
    if constexpr (CB == 1) {
        return mcg_2(w0, w1);
    } else {
        return mul1_2(w0, w1);
    }
}

template <int K>
struct LaneDq {
    static constexpr int NW = K >= 5 ? 4 : 2;
    int idx[NW];
    int sh[2];

    __device__ __forceinline__ explicit LaneDq(int lane) {
        const int t = lane * 8;
        if constexpr (K == 2) {
            const int i1 = t >> 4;
            idx[0] = (i1 + 15) & 15;
            idx[1] = i1;
            sh[0] = ((~t) & 8) << 1;
            sh[1] = 0;
        } else if constexpr (K == 3) {
            const int b1 = (t + 257) * K;
            const int b2 = b1 + K * 7;
            const int i0 = (b1 - 16) / 32;
            const int i2 = (b2 - 1) / 32;
            idx[0] = i0 % (K * 8);
            idx[1] = i2 % (K * 8);
            sh[0] = (i2 + 1) * 32 - b2;
            sh[1] = 0;
        } else if constexpr (K == 4) {
            const int i1 = t >> 3;
            idx[0] = (i1 + 31) & 31;
            idx[1] = i1;
            sh[0] = 0;
            sh[1] = 0;
        } else {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int b0 = (t + 4 * h + 257) * K - 16;
                const int b2 = b0 + 3 * K + 16;
                const int i0 = b0 / 32;
                const int i2 = (b2 - 1) / 32;
                idx[2 * h] = i0 % (K * 8);
                idx[2 * h + 1] = i2 % (K * 8);
                sh[h] = (i2 + 1) * 32 - b2;
            }
        }
    }
};

template <int K, int CB = 0>
__device__ __forceinline__ void dq_words(const uint32_t (&w)[LaneDq<K>::NW], const LaneDq<K>& c,
                                         half2 (&f0)[2], half2 (&f1)[2]) {
    if constexpr (K == 2) {
        const uint32_t b = __funnelshift_r(w[1], w[0], c.sh[0]);
        f0[0] = cb_2<CB>(bfe16(b, 14), bfe16(b, 12));
        f0[1] = cb_2<CB>(bfe16(b, 10), bfe16(b, 8));
        f1[0] = cb_2<CB>(bfe16(b, 6), bfe16(b, 4));
        f1[1] = cb_2<CB>(bfe16(b, 2), b & 0xffffu);
    } else if constexpr (K == 3) {
        const uint32_t a = w[0], b = w[1];
        const uint32_t w7 = __funnelshift_r(b, a, c.sh[0]);
        const uint32_t w6 = w7 >> K, w5 = w6 >> K, w4 = w5 >> K;
        const uint32_t w3 = fshift(b, a, c.sh[0] + K * 4);
        const uint32_t w2 = w3 >> K, w1 = w2 >> K, w0 = w1 >> K;
        f0[0] = cb_2<CB>(w0 & 0xffffu, w1 & 0xffffu);
        f0[1] = cb_2<CB>(w2 & 0xffffu, w3 & 0xffffu);
        f1[0] = cb_2<CB>(w4 & 0xffffu, w5 & 0xffffu);
        f1[1] = cb_2<CB>(w6 & 0xffffu, w7 & 0xffffu);
    } else if constexpr (K == 4) {
        const uint32_t a = w[0], b = w[1];
        const uint32_t s = __funnelshift_r(b, a, 20);
        f0[0] = cb_2<CB>(bfe16(s, 8), bfe16(s, 4));
        f0[1] = cb_2<CB>(s & 0xffffu, bfe16(b, 16));
        f1[0] = cb_2<CB>(bfe16(b, 12), bfe16(b, 8));
        f1[1] = cb_2<CB>(bfe16(b, 4), b & 0xffffu);
    } else {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t a = w[2 * h], b = w[2 * h + 1];
            const int s2 = c.sh[h];
            const uint32_t w3 = fshift(b, a, s2) & 0xffffu;
            const uint32_t w2 = fshift(b, a, s2 + K) & 0xffffu;
            const uint32_t w1 = fshift(b, a, s2 + K * 2) & 0xffffu;
            const uint32_t w0 = fshift(b, a, s2 + K * 3) & 0xffffu;
            if (h == 0) {
                f0[0] = cb_2<CB>(w0, w1);
                f0[1] = cb_2<CB>(w2, w3);
            } else {
                f1[0] = cb_2<CB>(w0, w1);
                f1[1] = cb_2<CB>(w2, w3);
            }
        }
    }
}

template <int K, int CB = 0>
__device__ __forceinline__ void decode_tile(const uint32_t* ptr, const LaneDq<K>& c,
                                            half2 (&f0)[2], half2 (&f1)[2]) {
    uint32_t w[LaneDq<K>::NW];
#pragma unroll
    for (int j = 0; j < LaneDq<K>::NW; ++j) w[j] = ptr[c.idx[j]];
    dq_words<K, CB>(w, c, f0, f1);
}

// Coalesced CTA helper: decodes 16 output cols (`nt_abs`) x 128 input cols (`kb * 8 + 0..7`)
// of an EXL3 `mul1` matrix into row-major `[n_chunk, K_in]` FP16 (col-major `[K_in, n_chunk]`
// for `cublasGemmEx(CUBLAS_OP_T, CUBLAS_OP_N, ...)`). Expects 256 threads (8 warps).
template <int K, int CB = 0>
__device__ __forceinline__ void dequant_16x128_block_fp16(
    const unsigned char* __restrict__ trellis_bytes,
    half* __restrict__ dst_w_fp16,
    int k_in,
    int n_total,
    int strips,
    int nt_abs,
    int nt_out,
    int kb) {
    constexpr int TB = 32 * K;
    constexpr int U32_PER_TILE = 8 * K;

    __shared__ __align__(16) uint32_t tile_sm[8][48];
    __shared__ __align__(16) half2 out_sm[16][64];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gq = lane >> 2;
    const int tq = lane & 3;
    const int kt_abs = kb * 8 + warp;

    const unsigned char* src;
    if (strips) {
        const int nb = nt_abs >> 3;
        const int sub = nt_abs & 7;
        src = trellis_bytes +
              (static_cast<size_t>(nb) * (k_in / 16) + kt_abs) * (8 * TB) +
              static_cast<size_t>(sub) * TB;
    } else {
        const int tiles_n = n_total / 16;
        src = trellis_bytes + (static_cast<size_t>(kt_abs) * tiles_n + nt_abs) * TB;
    }

    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(src);
    if (lane < U32_PER_TILE) tile_sm[warp][lane] = __ldg(src_u32 + lane);
    if constexpr (U32_PER_TILE > 32) {
        if (lane + 32 < U32_PER_TILE) tile_sm[warp][lane + 32] = __ldg(src_u32 + lane + 32);
    }
    __syncwarp();

    half2 f0[2], f1[2];
    decode_tile<K, CB>(tile_sm[warp], LaneDq<K>(lane), f0, f1);
    out_sm[gq][warp * 8 + tq] = f0[0];
    out_sm[gq][warp * 8 + 4 + tq] = f0[1];
    out_sm[gq + 8][warp * 8 + tq] = f1[0];
    out_sm[gq + 8][warp * 8 + 4 + tq] = f1[1];
    __syncthreads();

    const int r = tid >> 4;   // 0..15
    const int c8 = tid & 15;  // 0..15 -> 16 x 16B = 256B contiguous burst per row
    *reinterpret_cast<uint4*>(dst_w_fp16 + static_cast<size_t>(nt_out * 16 + r) * k_in + kb * 128 + c8 * 8) =
        reinterpret_cast<const uint4*>(out_sm[r])[c8];
}

__device__ __forceinline__ void mma16816(float (&c)[4], const uint32_t (&a)[4], const half2 (&b)[2]) {
    const uint32_t* bb = reinterpret_cast<const uint32_t*>(&b);
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(bb[0]), "r"(bb[1]));
}

// Native BF16 Tensor Core MMA with exact IEEE FP32 accumulation (NO TF32!).
__device__ __forceinline__ void mma16816_bf16(float (&c)[4], const uint32_t (&a)[4], const uint32_t (&b)[2]) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

// -----------------------------------------------------------------------------
// 128-wide Sylvester Hadamard (`had128`), pack/unpack, SwiGLU

__device__ __forceinline__ void had128(float (&v)[4], int lane) {
    float a0 = v[0] + v[1], a1 = v[0] - v[1], a2 = v[2] + v[3], a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const bool upper = (lane & s) != 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = __shfl_xor_sync(0xffffffffu, v[j], s);
            v[j] = upper ? (o - v[j]) : (v[j] + o);
        }
    }
}

__device__ __forceinline__ uint2 ld_cs_u2(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 pack_h4(float a, float b, float c, float d) {
    const half2 lo = __floats2half2_rn(a, b);
    const half2 hi = __floats2half2_rn(c, d);
    uint2 r;
    r.x = *reinterpret_cast<const uint32_t*>(&lo);
    r.y = *reinterpret_cast<const uint32_t*>(&hi);
    return r;
}

__device__ __forceinline__ void unpack_h4(uint2 v, float (&f)[4]) {
    const float2 a = __half22float2(*reinterpret_cast<const half2*>(&v.x));
    const float2 b = __half22float2(*reinterpret_cast<const half2*>(&v.y));
    f[0] = a.x;
    f[1] = a.y;
    f[2] = b.x;
    f[3] = b.y;
}

__device__ __forceinline__ uint2 pack_bf4(float a, float b, float c, float d) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(a, b);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(c, d);
    uint2 r;
    r.x = *reinterpret_cast<const uint32_t*>(&lo);
    r.y = *reinterpret_cast<const uint32_t*>(&hi);
    return r;
}

__device__ __forceinline__ float swiglu_clamp_f32(float gate, float up, float limit) {
    if (limit > 0.f) {
        gate = fminf(gate, limit);
        up = fminf(fmaxf(up, -limit), limit);
    }
    return (gate / (1.f + expf(-gate))) * up;
}

// Bit-exact BF16-rounded clamped SwiGLU matching standalone `swiglu_clamp` + `dense_fill_kernel.cuh`.
__device__ __forceinline__ float swiglu_clamp_bf16_f32(float gate, float up, float limit) {
    return __bfloat162float(__float2bfloat16_rn(swiglu_clamp_f32(gate, up, limit)));
}

}  // namespace dsv4_exl3
