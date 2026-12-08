// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence
// Block-128x128 FP8 (F8_E4M3 + F8_E8M0) & wfmt FP6 (e2m3rel32) Dense + Batched Kernels
// - M <= 8:   wgemm (FMT=0 FP8, FMT=1 e2m3rel32) with Marlin FP8->BF16 bit-move & deterministic split-K
// - M = 9..48: wgemm_mrow (FMT=0 & FMT=1) single-launch multi-row with cp.async swizzled SMEM
// - M > 48:   L2-tiled dequant (v4_fp8_block128_dequant_bf16 / v4_e2m3rel32_dequant_bf16) + cublasGemmEx(F32)
// - Batched wo_a FP8 block-128 (groups=4/8, [N_per_group, K]): 1-launch decode (M<=48) + L2-tiled prefill
//
// Attribution: `marlin_fp8_dequant` is adapted from IST-DASLab/marlin & vLLM
// (`csrc/libtorch_stable/quantization/marlin/dequant.h` at vLLM `752a3a504485790a2e8491cacbb35c137339ad34`,
// Copyright (C) Marlin.2024 Elias Frantar, Apache-2.0),
// modified in `dsv4` for BF16 (`BF16_EXPONENT = 8`) output registers. See `../../../NOTICE`.

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <utility>

namespace {

__device__ __forceinline__ void wfmt_griddep_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void wfmt_griddep_launch() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

static bool use_wgemm_pdl() {
    static const bool val = []() {
        const char* s = std::getenv("DSV4_WGEMM_PDL");
        if (!s || !*s) {
            const char* p = std::getenv("DSV4_PDL");
            return !p || p[0] != '0';
        }
        return s[0] != '0';
    }();
    return val;
}

template <typename... KArgs, typename... Args>
inline cudaError_t wfmt_launch_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                                   Args&&... args) {
    static std::atomic<bool> pdl_unsupported{false};
    if (use_wgemm_pdl() && !pdl_unsupported.load(std::memory_order_relaxed)) {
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

constexpr int kThreads = 256;
constexpr int kChunkFp8 = 2048;
constexpr int kChunkE2m3 = 1536;
constexpr int kChunkE2m2 = 1280;
constexpr int kChunkE2m1 = 1024;
constexpr int kChunkShift = 64;
constexpr int kQ = 4;
constexpr int kMaxRows = 48;
constexpr int kMaxSmem = 96 * 1024;

__device__ __forceinline__ uint4 ld_stream(const void* p) {
    uint4 r;
    asm("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
        : "l"(p));
    return r;
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1) {
    const uint32_t z = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(z), "r"(a2), "r"(z), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_bf16_16(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                            uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Adapted from IST-DASLab/marlin & vLLM `csrc/libtorch_stable/quantization/marlin/dequant.h`
// at vLLM `752a3a504485790a2e8491cacbb35c137339ad34`
// (Copyright (C) Marlin.2024 Elias Frantar, Apache-2.0); modified for BF16 (`BF16_EXPONENT = 8`).
__device__ __forceinline__ void marlin_fp8_dequant(int q, uint32_t* frag_b) {
    constexpr int FP8_EXPONENT = 4, BF16_EXPONENT = 8;
    constexpr int RIGHT_SHIFT = BF16_EXPONENT - FP8_EXPONENT;
    constexpr int MASK = 0x7F007F00;
    int Out1 = (q & 0x80008000) | ((q & MASK) >> RIGHT_SHIFT);
    q <<= 8;
    int Out2 = (q & 0x80008000) | ((q & MASK) >> RIGHT_SHIFT);
    frag_b[1] = static_cast<uint32_t>(Out1);
    frag_b[0] = static_cast<uint32_t>(Out2);
}

__device__ __forceinline__ uint32_t hmul2_bits(uint32_t a, uint32_t b) {
    __half2 x = *reinterpret_cast<__half2*>(&a), y = *reinterpret_cast<__half2*>(&b);
    __half2 r = __hmul2(x, y);
    return *reinterpret_cast<uint32_t*>(&r);
}

__device__ __forceinline__ void unpack_e2m3(uint4 v0, uint4 v1, uint4 v2, uint32_t sh16, uint32_t* fw) {
    const uint32_t lo[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
    const uint32_t es[4] = {v2.x, v2.y, v2.z, v2.w};
    const int s0 = static_cast<int8_t>(sh16 & 0xFF), s1 = static_cast<int8_t>((sh16 >> 8) & 0xFF);
    uint32_t m0 = static_cast<uint32_t>(s0 + 19) << 10, m1 = static_cast<uint32_t>(s1 + 19) << 10;
    m0 |= m0 << 16;
    m1 |= m1 << 16;
    constexpr uint32_t k2p10 = 0x64006400u;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t mult = j < 8 ? m0 : m1;
        uint32_t half_bytes[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int P = 2 * j + h;
            const int i = P & 3;
            const int q = (P & 7) + ((P & 7) >= 4 ? 4 : 0);
            const uint32_t w = lo[P >> 2];
            const uint32_t a = i < 2 ? (w << (7 - 4 * i)) : (w >> (4 * i - 7));
            const uint32_t b = es[P >> 3] << (11 - q);
            uint32_t bits = (a & 0x07800780u) | (b & 0x88008800u);
            bits = hmul2_bits(hmul2_bits(bits, k2p10), mult);
            __half2_raw raw;
            raw.x = static_cast<unsigned short>(bits & 0xFFFF);
            raw.y = static_cast<unsigned short>(bits >> 16);
            half_bytes[h] = __nv_cvt_halfraw2_to_fp8x2(raw, __NV_SATFINITE, __NV_E4M3);
        }
        fw[j] = half_bytes[0] | (half_bytes[1] << 16);
    }
}

__device__ __forceinline__ float e8m0_to_f32(uint8_t e8m0) {
    if (e8m0 == 0) return 0x1.0p-127f;
    if (e8m0 == 255) return __int_as_float(0x7fc00000);
    return __uint_as_float(static_cast<uint32_t>(e8m0) << 23);
}

__device__ __forceinline__ void cp_async16_pred(uint32_t dst, const void* src, int src_bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(dst), "l"(src), "r"(src_bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait_all() { asm volatile("cp.async.wait_group 0;\n" ::: "memory"); }

__device__ __forceinline__ uint4 lds128(uint32_t addr) {
    uint4 r;
    asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "r"(addr));
    return r;
}

// -----------------------------------------------------------------------------
// M <= 8: wgemm_kernel<FMT, MINB> (supports dense groups=1 and batched groups>1)

template <int FMT>
struct Raw {
    uint4 w[FMT == 0 ? 4 : (FMT == 1 ? 3 : 2)];
    uint2 sg;
    uint32_t sh;
    uint32_t sc;
};

template <int FMT>
__device__ __forceinline__ void load_chunk(Raw<FMT>& r, const uint8_t* __restrict__ W, const uint8_t* __restrict__ SH,
                                           const uint16_t* __restrict__ S, size_t chunk_id, int c, int n, int K,
                                           int lane) {
    const int g = lane >> 2, t = lane & 3;
    if constexpr (FMT == 0) {
        const uint8_t* p = W + chunk_id * kChunkFp8 + lane * 16;
#pragma unroll
        for (int pl = 0; pl < 4; ++pl) r.w[pl] = ld_stream(p + pl * 512);
        r.sg = make_uint2(0, 0);
        r.sh = 0;
    } else if constexpr (FMT == 1) {
        const uint8_t* p = W + chunk_id * kChunkE2m3 + lane * 16;
#pragma unroll
        for (int pl = 0; pl < 3; ++pl) r.w[pl] = ld_stream(p + pl * 512);
        r.sg = make_uint2(0, 0);
        r.sh = __ldg(reinterpret_cast<const uint16_t*>(SH + chunk_id * kChunkShift + g * 8 + 2 * t));
    } else if constexpr (FMT == 3) {
        const uint8_t* p = W + chunk_id * kChunkE2m2;
#pragma unroll
        for (int pl = 0; pl < 2; ++pl) r.w[pl] = ld_stream(p + pl * 512 + lane * 16);
        r.sg = __ldg(reinterpret_cast<const uint2*>(p + 1024 + lane * 8));
        r.sh = __ldg(reinterpret_cast<const uint16_t*>(SH + chunk_id * kChunkShift + g * 8 + 2 * t));
    } else {
        const uint8_t* p = W + chunk_id * kChunkE2m1 + lane * 16;
#pragma unroll
        for (int pl = 0; pl < 2; ++pl) r.w[pl] = ld_stream(p + pl * 512);
        r.sg = make_uint2(0, 0);
        r.sh = __ldg(reinterpret_cast<const uint16_t*>(SH + chunk_id * kChunkShift + g * 8 + 2 * t));
    }
    const int k0 = c * 256 + 64 * t;
    r.sc = __ldg(S + static_cast<size_t>(n) * (K >> 7) + (k0 >> 7));
}

__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) {
    __nv_bfloat162 x = *reinterpret_cast<const __nv_bfloat162*>(&a);
    __nv_bfloat162 y = *reinterpret_cast<const __nv_bfloat162*>(&b);
    __nv_bfloat162 r = __hmul2(x, y);
    return *reinterpret_cast<const uint32_t*>(&r);
}

__device__ __forceinline__ uint32_t unpack_e2m1_pair(uint32_t byte_2nibs, uint32_t k2p120, uint32_t mult,
                                                   bool single_mul) {
    const uint32_t lo = byte_2nibs & 0xFu;
    const uint32_t hi = (byte_2nibs >> 4) & 0xFu;
    const uint32_t bf_lo = ((lo & 8u) << 12) | ((lo & 7u) << 6);
    const uint32_t bf_hi = ((hi & 8u) << 12) | ((hi & 7u) << 6);
    const uint32_t bf_raw = bf_lo | (bf_hi << 16);
    return single_mul ? bf16x2_mul(bf_raw, mult) : bf16x2_mul(bf16x2_mul(bf_raw, k2p120), mult);
}

__device__ __forceinline__ uint32_t unpack_e2m2_pair(uint32_t byte_2nibs, uint32_t sgn2, uint32_t k2p120, uint32_t mult,
                                                   bool single_mul) {
    const uint32_t lo = byte_2nibs & 0xFu;
    const uint32_t hi = (byte_2nibs >> 4) & 0xFu;
    const uint32_t bf_lo = ((sgn2 & 1u) << 15) | (lo << 5);
    const uint32_t bf_hi = ((sgn2 & 2u) << 14) | (hi << 5);
    const uint32_t bf_raw = bf_lo | (bf_hi << 16);
    return single_mul ? bf16x2_mul(bf_raw, mult) : bf16x2_mul(bf16x2_mul(bf_raw, k2p120), mult);
}

__device__ __forceinline__ bool compute_e2_mults(uint32_t sc2, int s0, int s1, uint32_t& m0, uint32_t& m1) {
    const int sc_exp = static_cast<int>((sc2 >> 7) & 0xFFu);
    const int s_max = (s0 > s1) ? s0 : s1;
    const int s_min = (s0 < s1) ? s0 : s1;
    if ((sc_exp + s_max + 6) <= 254 && (sc_exp + s_min + 6) >= 1) {
        uint32_t d0 = static_cast<uint32_t>(sc_exp + s0 + 6) << 7;
        uint32_t d1 = static_cast<uint32_t>(sc_exp + s1 + 6) << 7;
        m0 = d0 | (d0 << 16);
        m1 = d1 | (d1 << 16);
        return true;
    }
    constexpr uint32_t k2m120 = 0x03800380u;
    const uint32_t s_true = bf16x2_mul(sc2, k2m120);
    uint32_t p0 = static_cast<uint32_t>(s0 + 133) << 7;
    uint32_t p1 = static_cast<uint32_t>(s1 + 133) << 7;
    p0 |= p0 << 16;
    p1 |= p1 << 16;
    m0 = bf16x2_mul(s_true, p0);
    m1 = bf16x2_mul(s_true, p1);
    return false;
}

template <int FMT, bool M16 = false>
__device__ __forceinline__ void compute_chunk(const Raw<FMT>& r, const __nv_bfloat16* __restrict__ X, int c,
                                              int x_stride, int lane, bool row_ok, bool row_hi_ok, float* acc) {
    const int g = lane >> 2, t = lane & 3;
    const int k0 = c * 256 + 64 * t;
    const uint4* xp = reinterpret_cast<const uint4*>(X + static_cast<size_t>(g) * x_stride + k0);
    const uint4* xp_hi = M16 ? reinterpret_cast<const uint4*>(X + static_cast<size_t>(g + 8) * x_stride + k0) : nullptr;
    uint4 x_cur = make_uint4(0, 0, 0, 0);
    uint4 x_cur_hi = make_uint4(0, 0, 0, 0);
    const uint32_t sc2 = r.sc | (r.sc << 16);
    if constexpr (FMT == 0) {
        const uint32_t fw[16] = {
            r.w[0].x, r.w[0].y, r.w[0].z, r.w[0].w, r.w[1].x, r.w[1].y, r.w[1].z, r.w[1].w,
            r.w[2].x, r.w[2].y, r.w[2].z, r.w[2].w, r.w[3].x, r.w[3].y, r.w[3].z, r.w[3].w,
        };
        const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(&sc2);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if ((j & 1) == 0) {
                if (row_ok) x_cur = __ldg(xp + (j >> 1));
                if constexpr (M16) {
                    if (row_hi_ok) x_cur_hi = __ldg(xp_hi + (j >> 1));
                }
            }
            const uint32_t x0 = (j & 1) ? x_cur.z : x_cur.x;
            const uint32_t x1 = (j & 1) ? x_cur.w : x_cur.y;
            uint32_t b[2];
            marlin_fp8_dequant(static_cast<int>(fw[j]), b);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(&b[h]);
                v = __hmul2(v, s2);
                b[h] = *reinterpret_cast<uint32_t*>(&v);
            }
            if constexpr (M16) {
                const uint32_t x0_hi = (j & 1) ? x_cur_hi.z : x_cur_hi.x;
                const uint32_t x1_hi = (j & 1) ? x_cur_hi.w : x_cur_hi.y;
                mma_bf16_16(acc, x0, x0_hi, x1, x1_hi, b[0], b[1]);
            } else {
                mma_bf16(acc, x0, x1, b[0], b[1]);
            }
        }
    } else if constexpr (FMT == 1) {
        const uint32_t lo[8] = {r.w[0].x, r.w[0].y, r.w[0].z, r.w[0].w, r.w[1].x, r.w[1].y, r.w[1].z, r.w[1].w};
        const uint32_t es[4] = {r.w[2].x, r.w[2].y, r.w[2].z, r.w[2].w};
        const int s0 = static_cast<int8_t>(r.sh & 0xFF);
        const int s1 = static_cast<int8_t>((r.sh >> 8) & 0xFF);
        constexpr uint32_t k2p120 = 0x7B807B80u;
        uint32_t m0, m1;
        const bool single_mul = compute_e2_mults(sc2, s0, s1, m0, m1);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if ((j & 1) == 0) {
                if (row_ok) x_cur = __ldg(xp + (j >> 1));
                if constexpr (M16) {
                    if (row_hi_ok) x_cur_hi = __ldg(xp_hi + (j >> 1));
                }
            }
            const uint32_t x0 = (j & 1) ? x_cur.z : x_cur.x;
            const uint32_t x1 = (j & 1) ? x_cur.w : x_cur.y;
            const uint32_t mult = (j < 8) ? m0 : m1;
            uint32_t bf_pair[2];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int P = 2 * j + h;
                const int i = P & 3;
                const int q = (P & 7) + ((P & 7) >= 4 ? 4 : 0);
                const uint32_t w = lo[P >> 2];
                const uint32_t a = i < 2 ? (w << (7 - 4 * i)) : (w >> (4 * i - 7));
                const uint32_t b_hi = es[P >> 3] << (11 - q);
                const uint32_t bits = (a & 0x07800780u) | (b_hi & 0x88008800u);
                const uint32_t bf_raw = (bits & 0x80008000u) | ((bits & 0x0F800F80u) >> 3);
                bf_pair[h] = single_mul ? bf16x2_mul(bf_raw, mult) : bf16x2_mul(bf16x2_mul(bf_raw, k2p120), mult);
            }
            const uint32_t b0 = __byte_perm(bf_pair[0], bf_pair[1], 0x5410);
            const uint32_t b1 = __byte_perm(bf_pair[0], bf_pair[1], 0x7632);
            if constexpr (M16) {
                const uint32_t x0_hi = (j & 1) ? x_cur_hi.z : x_cur_hi.x;
                const uint32_t x1_hi = (j & 1) ? x_cur_hi.w : x_cur_hi.y;
                mma_bf16_16(acc, x0, x0_hi, x1, x1_hi, b0, b1);
            } else {
                mma_bf16(acc, x0, x1, b0, b1);
            }
        }
    } else if constexpr (FMT == 3) {
        const uint32_t ww[8] = {r.w[0].x, r.w[0].y, r.w[0].z, r.w[0].w, r.w[1].x, r.w[1].y, r.w[1].z, r.w[1].w};
        const int s0 = static_cast<int8_t>(r.sh & 0xFF);
        const int s1 = static_cast<int8_t>((r.sh >> 8) & 0xFF);
        constexpr uint32_t k2p120 = 0x7B807B80u;
        uint32_t m0, m1;
        const bool single_mul = compute_e2_mults(sc2, s0, s1, m0, m1);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if ((j & 1) == 0) {
                if (row_ok) x_cur = __ldg(xp + (j >> 1));
                if constexpr (M16) {
                    if (row_hi_ok) x_cur_hi = __ldg(xp_hi + (j >> 1));
                }
            }
            const uint32_t x0 = (j & 1) ? x_cur.z : x_cur.x;
            const uint32_t x1 = (j & 1) ? x_cur.w : x_cur.y;
            const uint32_t mult = (j < 8) ? m0 : m1;
            const uint32_t four_nibs = (j & 1) ? (ww[j >> 1] >> 16) : (ww[j >> 1] & 0xFFFFu);
            const uint32_t sg_word = (j < 8) ? r.sg.x : r.sg.y;
            const uint32_t sg4 = (sg_word >> ((j & 7) * 4)) & 0xFu;
            const uint32_t b0 = unpack_e2m2_pair(four_nibs & 0xFFu, sg4 & 3u, k2p120, mult, single_mul);
            const uint32_t b1 = unpack_e2m2_pair((four_nibs >> 8) & 0xFFu, sg4 >> 2, k2p120, mult, single_mul);
            if constexpr (M16) {
                const uint32_t x0_hi = (j & 1) ? x_cur_hi.z : x_cur_hi.x;
                const uint32_t x1_hi = (j & 1) ? x_cur_hi.w : x_cur_hi.y;
                mma_bf16_16(acc, x0, x0_hi, x1, x1_hi, b0, b1);
            } else {
                mma_bf16(acc, x0, x1, b0, b1);
            }
        }
    } else {
        const uint32_t ww[8] = {r.w[0].x, r.w[0].y, r.w[0].z, r.w[0].w, r.w[1].x, r.w[1].y, r.w[1].z, r.w[1].w};
        const int s0 = static_cast<int8_t>(r.sh & 0xFF);
        const int s1 = static_cast<int8_t>((r.sh >> 8) & 0xFF);
        constexpr uint32_t k2p120 = 0x7B807B80u;
        uint32_t m0, m1;
        const bool single_mul = compute_e2_mults(sc2, s0, s1, m0, m1);
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if ((j & 1) == 0) {
                if (row_ok) x_cur = __ldg(xp + (j >> 1));
                if constexpr (M16) {
                    if (row_hi_ok) x_cur_hi = __ldg(xp_hi + (j >> 1));
                }
            }
            const uint32_t x0 = (j & 1) ? x_cur.z : x_cur.x;
            const uint32_t x1 = (j & 1) ? x_cur.w : x_cur.y;
            const uint32_t mult = (j < 8) ? m0 : m1;
            const uint32_t four_nibs = (j & 1) ? (ww[j >> 1] >> 16) : (ww[j >> 1] & 0xFFFFu);
            const uint32_t b0 = unpack_e2m1_pair(four_nibs & 0xFFu, k2p120, mult, single_mul);
            const uint32_t b1 = unpack_e2m1_pair((four_nibs >> 8) & 0xFFu, k2p120, mult, single_mul);
            if constexpr (M16) {
                const uint32_t x0_hi = (j & 1) ? x_cur_hi.z : x_cur_hi.x;
                const uint32_t x1_hi = (j & 1) ? x_cur_hi.w : x_cur_hi.y;
                mma_bf16_16(acc, x0, x0_hi, x1, x1_hi, b0, b1);
            } else {
                mma_bf16(acc, x0, x1, b0, b1);
            }
        }
    }
}

template <int FMT, bool M16, int MINB>
__global__ void __launch_bounds__(128, MINB) wgemm_w4_kernel(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ SH,
    const uint16_t* __restrict__ S,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M,
    int N,
    int K,
    int x_stride,
    int y_stride) {
    __shared__ float2 red_lo[4][32];
    __shared__ float2 red_hi[M16 ? 4 : 1][32];
    const int grp = static_cast<int>(blockIdx.z);
    const int nchunks = K >> 8;
    const size_t grp_chunks = static_cast<size_t>(N >> 3) * nchunks;
    const uint8_t* Wg =
        W + grp * grp_chunks * (FMT == 0 ? kChunkFp8 : (FMT == 1 ? kChunkE2m3 : (FMT == 3 ? kChunkE2m2 : kChunkE2m1)));
    const uint8_t* SHg = (FMT != 0) ? (SH + grp * grp_chunks * kChunkShift) : nullptr;
    const uint16_t* Sg = S + static_cast<size_t>(grp) * N * (K >> 7);
    const __nv_bfloat16* Xg = X + static_cast<size_t>(grp) * K;
    __nv_bfloat16* Yg = Y + static_cast<size_t>(grp) * N;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int tile = static_cast<int>(blockIdx.x);
    const int n_b = tile * 8 + g;
    const int n_s = ((N & 127) == 0) ? (n_b & ~127) : n_b;
    const bool row_ok = g < M;
    const bool row_hi_ok = M16 && (g + 8 < M);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (warp < nchunks) {
        Raw<FMT> cur, nxt;
        load_chunk<FMT>(cur, Wg, SHg, Sg, static_cast<size_t>(tile) * nchunks + warp, warp, n_s, K, lane);
        wfmt_griddep_wait();
        for (int c = warp; c < nchunks; c += 4) {
            const int cn = c + 4;
            if (cn < nchunks)
                load_chunk<FMT>(nxt, Wg, SHg, Sg, static_cast<size_t>(tile) * nchunks + cn, cn, n_s, K, lane);
            compute_chunk<FMT, M16>(cur, Xg, c, x_stride, lane, row_ok, row_hi_ok, acc);
            if (cn < nchunks) cur = nxt;
        }
    } else {
        wfmt_griddep_wait();
    }
    red_lo[warp][lane] = make_float2(acc[0], acc[1]);
    if constexpr (M16) {
        red_hi[warp][lane] = make_float2(acc[2], acc[3]);
    }
    __syncthreads();
    const int n_c = tile * 8 + 2 * t;
    if (warp == 0 && row_ok) {
        float2 y = make_float2(0.f, 0.f);
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float2 v = red_lo[q][lane];
            y.x += v.x;
            y.y += v.y;
        }
        *reinterpret_cast<__nv_bfloat162*>(Yg + static_cast<size_t>(g) * y_stride + n_c) =
            __floats2bfloat162_rn(y.x, y.y);
    }
    if constexpr (M16) {
        if (warp == 1 && row_hi_ok) {
            float2 y_hi = make_float2(0.f, 0.f);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 v = red_hi[q][lane];
                y_hi.x += v.x;
                y_hi.y += v.y;
            }
            *reinterpret_cast<__nv_bfloat162*>(Yg + static_cast<size_t>(g + 8) * y_stride + n_c) =
                __floats2bfloat162_rn(y_hi.x, y_hi.y);
        }
    }
    wfmt_griddep_launch();
}

template <int FMT, bool M16, int MINB>
__global__ void __launch_bounds__(128, MINB) wgemm_kw1_kernel(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ SH,
    const uint16_t* __restrict__ S,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M,
    int N,
    int K,
    int x_stride,
    int y_stride) {
    const int grp = static_cast<int>(blockIdx.z);
    const int nchunks = K >> 8;
    const size_t grp_chunks = static_cast<size_t>(N >> 3) * nchunks;
    const uint8_t* Wg =
        W + grp * grp_chunks * (FMT == 0 ? kChunkFp8 : (FMT == 1 ? kChunkE2m3 : (FMT == 3 ? kChunkE2m2 : kChunkE2m1)));
    const uint8_t* SHg = (FMT != 0) ? (SH + grp * grp_chunks * kChunkShift) : nullptr;
    const uint16_t* Sg = S + static_cast<size_t>(grp) * N * (K >> 7);
    const __nv_bfloat16* Xg = X + static_cast<size_t>(grp) * K;
    __nv_bfloat16* Yg = Y + static_cast<size_t>(grp) * N;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int tile = static_cast<int>(blockIdx.x) * 4 + warp;
    const int n_b = tile * 8 + g;
    const int n_s = ((N & 127) == 0) ? (n_b & ~127) : n_b;
    const bool row_ok = g < M;
    const bool row_hi_ok = M16 && (g + 8 < M);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    Raw<FMT> cur, nxt;
    load_chunk<FMT>(cur, Wg, SHg, Sg, static_cast<size_t>(tile) * nchunks, 0, n_s, K, lane);
    wfmt_griddep_wait();
    for (int c = 0; c < nchunks; ++c) {
        if (c + 1 < nchunks) {
            load_chunk<FMT>(nxt, Wg, SHg, Sg, static_cast<size_t>(tile) * nchunks + c + 1, c + 1, n_s, K, lane);
        }
        compute_chunk<FMT, M16>(cur, Xg, c, x_stride, lane, row_ok, row_hi_ok, acc);
        if (c + 1 < nchunks) cur = nxt;
    }

    const int n_c = tile * 8 + 2 * t;
    if (row_ok) {
        *reinterpret_cast<__nv_bfloat162*>(Yg + static_cast<size_t>(g) * y_stride + n_c) =
            __floats2bfloat162_rn(acc[0], acc[1]);
    }
    if constexpr (M16) {
        if (row_hi_ok) {
            *reinterpret_cast<__nv_bfloat162*>(Yg + static_cast<size_t>(g + 8) * y_stride + n_c) =
                __floats2bfloat162_rn(acc[2], acc[3]);
        }
    }
    wfmt_griddep_launch();
}

template <int FMT, int MINB>
__global__ void __launch_bounds__(kThreads, MINB) wgemm_kernel(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ SH,
    const uint16_t* __restrict__ S,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    float* __restrict__ part,
    int* __restrict__ cnt,
    int M,
    int N,
    int K,
    int NT,
    int KS,
    int x_stride,
    int y_stride) {
    __shared__ float2 red[8][32];
    __shared__ int s_last;
    const int grp = static_cast<int>(blockIdx.z);
    const int nchunks = K >> 8;
    const size_t grp_chunks = static_cast<size_t>(N >> 3) * nchunks;
    const uint8_t* Wg =
        W + grp * grp_chunks * (FMT == 0 ? kChunkFp8 : (FMT == 1 ? kChunkE2m3 : (FMT == 3 ? kChunkE2m2 : kChunkE2m1)));
    const uint8_t* SHg = (FMT != 0) ? (SH + grp * grp_chunks * kChunkShift) : nullptr;
    const uint16_t* Sg = S + static_cast<size_t>(grp) * N * (K >> 7);
    const __nv_bfloat16* Xg = X + static_cast<size_t>(grp) * K;
    __nv_bfloat16* Yg = Y + static_cast<size_t>(grp) * N;
    float* partg = part ? (part + static_cast<size_t>(grp) * KS * 8 * N) : nullptr;
    int* cntg = cnt ? (cnt + static_cast<size_t>(grp) * gridDim.x) : nullptr;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int KW = 8 / NT;
    const int tl = warp % NT, ks = warp / NT;
    const int tile = blockIdx.x * NT + tl;
    const int cpc = nchunks / KS;
    const int kz = blockIdx.y;
    const int n_b = tile * 8 + g;
    const bool row_ok = g < M;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int c_end = (kz + 1) * cpc;
    int c = kz * cpc + ks;
    if (c < c_end) {
        Raw<FMT> cur, nxt;
        load_chunk<FMT>(cur, Wg, SHg, Sg, static_cast<size_t>(tile) * nchunks + c, c, n_b, K, lane);
        for (; c < c_end; c += KW) {
            const int cn = c + KW;
            if (cn < c_end)
                load_chunk<FMT>(nxt, Wg, SHg, Sg, static_cast<size_t>(tile) * nchunks + cn, cn, n_b, K, lane);
            compute_chunk<FMT>(cur, Xg, c, x_stride, lane, row_ok, false, acc);
            if (cn < c_end) cur = nxt;
        }
    }
    red[warp][lane] = make_float2(acc[0], acc[1]);
    __syncthreads();
    const int n_c = tile * 8 + 2 * t;
    float2 y = make_float2(0.f, 0.f);
    if (ks == 0) {
        for (int q = 0; q < KW; ++q) {
            const float2 v = red[q * NT + tl][lane];
            y.x += v.x;
            y.y += v.y;
        }
    }
    if (KS == 1) {
        if (ks == 0 && row_ok)
            *reinterpret_cast<__nv_bfloat162*>(Yg + static_cast<size_t>(g) * y_stride + n_c) =
                __floats2bfloat162_rn(y.x, y.y);
        return;
    }
    if (ks == 0 && row_ok) {
        *reinterpret_cast<float2*>(partg + (static_cast<size_t>(kz) * 8 + g) * N + n_c) = y;
        __threadfence();
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        const int prev = atomicAdd(cntg + blockIdx.x, 1);
        s_last = prev == KS - 1;
        if (s_last) cntg[blockIdx.x] = 0;
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();
    if (ks == 0 && row_ok) {
        float2 s = make_float2(0.f, 0.f);
        for (int q = 0; q < KS; ++q) {
            const float2 v = __ldcg(reinterpret_cast<const float2*>(partg + (static_cast<size_t>(q) * 8 + g) * N + n_c));
            s.x += v.x;
            s.y += v.y;
        }
        *reinterpret_cast<__nv_bfloat162*>(Yg + static_cast<size_t>(g) * y_stride + n_c) =
            __floats2bfloat162_rn(s.x, s.y);
    }
}

// -----------------------------------------------------------------------------
// M = 9..48: wgemm_mrow_kernel<FMT, MT, TILES, G>

template <int FMT>
struct WRaw {
    uint4 w[FMT == 0 ? 4 : (FMT == 1 ? 3 : 2)];
    uint2 sg;
    uint32_t sh;
    uint32_t sc;
};

template <int FMT>
__device__ __forceinline__ void load_w(WRaw<FMT>& r, const uint8_t* __restrict__ W, const uint8_t* __restrict__ SH,
                                       const uint16_t* __restrict__ S, size_t chunk_id, int c, int n_s, int kgroups,
                                       int lane) {
    const int g = lane >> 2, t = lane & 3;
    if constexpr (FMT == 0) {
        const uint8_t* p = W + chunk_id * kChunkFp8 + lane * 16;
#pragma unroll
        for (int pl = 0; pl < 4; ++pl) r.w[pl] = ld_stream(p + pl * 512);
        r.sg = make_uint2(0, 0);
        r.sh = 0;
    } else if constexpr (FMT == 1) {
        const uint8_t* p = W + chunk_id * kChunkE2m3 + lane * 16;
#pragma unroll
        for (int pl = 0; pl < 3; ++pl) r.w[pl] = ld_stream(p + pl * 512);
        r.sg = make_uint2(0, 0);
        r.sh = __ldg(reinterpret_cast<const uint16_t*>(SH + chunk_id * kChunkShift + g * 8 + 2 * t));
    } else if constexpr (FMT == 3) {
        const uint8_t* p = W + chunk_id * kChunkE2m2;
#pragma unroll
        for (int pl = 0; pl < 2; ++pl) r.w[pl] = ld_stream(p + pl * 512 + lane * 16);
        r.sg = __ldg(reinterpret_cast<const uint2*>(p + 1024 + lane * 8));
        r.sh = __ldg(reinterpret_cast<const uint16_t*>(SH + chunk_id * kChunkShift + g * 8 + 2 * t));
    } else {
        const uint8_t* p = W + chunk_id * kChunkE2m1 + lane * 16;
#pragma unroll
        for (int pl = 0; pl < 2; ++pl) r.w[pl] = ld_stream(p + pl * 512);
        r.sg = make_uint2(0, 0);
        r.sh = __ldg(reinterpret_cast<const uint16_t*>(SH + chunk_id * kChunkShift + g * 8 + 2 * t));
    }
    r.sc = __ldg(S + static_cast<size_t>(n_s) * kgroups + (c * 256 + 64 * t) / 128);
}

template <int FMT, int MT>
__device__ __forceinline__ void compute_mrow(const WRaw<FMT>& r, uint32_t xs, int lane, float (&acc)[MT][4]) {
    uint32_t fw[16];
    const uint32_t sc2 = r.sc | (r.sc << 16);
    if constexpr (FMT == 0 || FMT == 1) {
        if constexpr (FMT == 0) {
#pragma unroll
            for (int pl = 0; pl < 4; ++pl) {
                fw[4 * pl + 0] = r.w[pl].x;
                fw[4 * pl + 1] = r.w[pl].y;
                fw[4 * pl + 2] = r.w[pl].z;
                fw[4 * pl + 3] = r.w[pl].w;
            }
        } else {
            unpack_e2m3(r.w[0], r.w[1], r.w[2], r.sh, fw);
        }
        const __nv_bfloat162 s2 = *reinterpret_cast<const __nv_bfloat162*>(&sc2);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            uint4 u0[MT], u1[MT];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                u0[i] = lds128(xs + ((((2 * i) * 8 + p) * 32) + (lane ^ p)) * 16);
                u1[i] = lds128(xs + ((((2 * i + 1) * 8 + p) * 32) + (lane ^ p)) * 16);
            }
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                uint32_t b[2];
                marlin_fp8_dequant(static_cast<int>(fw[2 * p + jj]), b);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(&b[h]);
                    v = __hmul2(v, s2);
                    b[h] = *reinterpret_cast<uint32_t*>(&v);
                }
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    if (jj == 0)
                        mma_bf16_16(acc[i], u0[i].x, u1[i].x, u0[i].y, u1[i].y, b[0], b[1]);
                    else
                        mma_bf16_16(acc[i], u0[i].z, u1[i].z, u0[i].w, u1[i].w, b[0], b[1]);
                }
            }
        }
    } else {
        const uint32_t ww[8] = {r.w[0].x, r.w[0].y, r.w[0].z, r.w[0].w, r.w[1].x, r.w[1].y, r.w[1].z, r.w[1].w};
        const int s0 = static_cast<int8_t>(r.sh & 0xFF);
        const int s1 = static_cast<int8_t>((r.sh >> 8) & 0xFF);
        constexpr uint32_t k2p120 = 0x7B807B80u;
        constexpr uint32_t k2m120 = 0x03800380u;
        const uint32_t s_true = bf16x2_mul(sc2, k2m120);
        uint32_t p0 = static_cast<uint32_t>(s0 + 133) << 7;
        uint32_t p1 = static_cast<uint32_t>(s1 + 133) << 7;
        p0 |= p0 << 16;
        p1 |= p1 << 16;
        const uint32_t m0_bf16 = bf16x2_mul(s_true, p0);
        const uint32_t m1_bf16 = bf16x2_mul(s_true, p1);
#pragma unroll
        for (int p = 0; p < 8; ++p) {
            uint4 u0[MT], u1[MT];
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                u0[i] = lds128(xs + ((((2 * i) * 8 + p) * 32) + (lane ^ p)) * 16);
                u1[i] = lds128(xs + ((((2 * i + 1) * 8 + p) * 32) + (lane ^ p)) * 16);
            }
            const uint32_t mult = (p < 4) ? m0_bf16 : m1_bf16;
            const uint32_t word = ww[p];
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const uint32_t four_nibs = (jj == 0) ? (word & 0xFFFFu) : (word >> 16);
                uint32_t b0, b1;
                if constexpr (FMT == 3) {
                    const uint32_t sg_word = (p < 4) ? r.sg.x : r.sg.y;
                    const uint32_t sg4 = (sg_word >> (((p & 3) * 2 + jj) * 4)) & 0xFu;
                    b0 = unpack_e2m2_pair(four_nibs & 0xFFu, sg4 & 3u, k2p120, mult, false);
                    b1 = unpack_e2m2_pair((four_nibs >> 8) & 0xFFu, sg4 >> 2, k2p120, mult, false);
                } else {
                    b0 = unpack_e2m1_pair(four_nibs & 0xFFu, k2p120, mult, false);
                    b1 = unpack_e2m1_pair((four_nibs >> 8) & 0xFFu, k2p120, mult, false);
                }
#pragma unroll
                for (int i = 0; i < MT; ++i) {
                    if (jj == 0)
                        mma_bf16_16(acc[i], u0[i].x, u1[i].x, u0[i].y, u1[i].y, b0, b1);
                    else
                        mma_bf16_16(acc[i], u0[i].z, u1[i].z, u0[i].w, u1[i].w, b0, b1);
                }
            }
        }
    }
}

template <int FMT, int MT, int TILES, int G>
__global__ void __launch_bounds__(TILES * G * 32, 1) wgemm_mrow_kernel(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ SH,
    const uint16_t* __restrict__ S,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int M,
    int N,
    int K,
    int sshift,
    int x_stride,
    int y_stride) {
    constexpr int NSETS = kQ / G;
    constexpr int ROWS = 16 * MT;
    constexpr int RG = 2 * MT;
    constexpr int CHUNK_UNITS = RG * 8 * 32;
    constexpr int STAGE_UNITS = G * CHUNK_UNITS;
    extern __shared__ uint4 smem[];
    const int grp = static_cast<int>(blockIdx.y);
    const int nchunks = K >> 8;
    const size_t grp_chunks = static_cast<size_t>(N >> 3) * nchunks;
    const uint8_t* Wg =
        W + grp * grp_chunks * (FMT == 0 ? kChunkFp8 : (FMT == 1 ? kChunkE2m3 : (FMT == 3 ? kChunkE2m2 : kChunkE2m1)));
    const uint8_t* SHg = (FMT != 0) ? (SH + grp * grp_chunks * kChunkShift) : nullptr;
    const uint16_t* Sg = S + static_cast<size_t>(grp) * (N >> sshift) * (K >> 7);
    const __nv_bfloat16* Xg = X + static_cast<size_t>(grp) * K;
    __nv_bfloat16* Yg = Y + static_cast<size_t>(grp) * N;

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    const int tl = warp % TILES, r = warp / TILES;
    const int tile = blockIdx.x * TILES + tl;
    const int stages = nchunks / G;
    const int kgroups = K >> 7;
    const int n_s = (tile * 8 + g) >> sshift;
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    const size_t tbase = static_cast<size_t>(tile) * nchunks;

    float acc[NSETS][MT][4];
#pragma unroll
    for (int a = 0; a < NSETS; ++a)
#pragma unroll
        for (int i = 0; i < MT; ++i)
#pragma unroll
            for (int e = 0; e < 4; ++e) acc[a][i][e] = 0.f;

    auto stage_copy = [&](int s, int buf) {
        for (int u = threadIdx.x; u < STAGE_UNITS; u += TILES * G * 32) {
            const int w32 = u & 31, rowi = u >> 5;
            const int row = rowi % ROWS, rr = rowi / ROWS;
            const int tt = w32 >> 3, p = w32 & 7;
            const int c = s * G + rr;
            const bool ok = row < M;
            const __nv_bfloat16* src = ok ? Xg + static_cast<size_t>(row) * x_stride + c * 256 + 64 * tt + 8 * p : Xg;
            const int slot = ((row & 7) * 4 + tt) ^ p;
            const int idx = ((((buf * G + rr) * RG + (row >> 3)) * 8 + p) * 32) + slot;
            cp_async16_pred(sbase + idx * 16, src, ok ? 16 : 0);
        }
        cp_async_commit();
    };

    WRaw<FMT> cur, nxt;
    if (stages > 0) {
        load_w<FMT>(cur, Wg, SHg, Sg, tbase + r, r, n_s, kgroups, lane);
        stage_copy(0, 0);
    }
    for (int s0 = 0; s0 < stages; s0 += NSETS) {
#pragma unroll
        for (int a = 0; a < NSETS; ++a) {
            const int s = s0 + a;
            if (s < stages) {
                cp_async_wait_all();
                __syncthreads();
                const bool more = s + 1 < stages;
                if (more) {
                    stage_copy(s + 1, (s + 1) & 1);
                    load_w<FMT>(nxt, Wg, SHg, Sg, tbase + (s + 1) * G + r, (s + 1) * G + r, n_s, kgroups, lane);
                }
                compute_mrow<FMT, MT>(cur, sbase + (((s & 1) * G + r) * CHUNK_UNITS) * 16, lane, acc[a]);
                if (more) cur = nxt;
            }
        }
    }

    const int col = tile * 8 + 2 * t;
    if constexpr (G == 1) {
#pragma unroll
        for (int i = 0; i < MT; ++i) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = 16 * i + 8 * h + g;
                float2 y = make_float2(0.f, 0.f);
#pragma unroll
                for (int q = 0; q < kQ; ++q) {
                    y.x += acc[q][i][2 * h];
                    y.y += acc[q][i][2 * h + 1];
                }
                if (row < M)
                    *reinterpret_cast<__nv_bfloat162*>(Yg + static_cast<size_t>(row) * y_stride + col) =
                        __floats2bfloat162_rn(y.x, y.y);
            }
        }
    } else {
        float4* red = reinterpret_cast<float4*>(smem);
        __syncthreads();
#pragma unroll
        for (int a = 0; a < NSETS; ++a)
#pragma unroll
            for (int i = 0; i < MT; ++i)
                red[((tl * kQ + (r + G * a)) * MT + i) * 32 + lane] =
                    make_float4(acc[a][i][0], acc[a][i][1], acc[a][i][2], acc[a][i][3]);
        __syncthreads();
        if (r == 0) {
#pragma unroll
            for (int i = 0; i < MT; ++i) {
                float4 y = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int q = 0; q < kQ; ++q) {
                    const float4 v = red[((tl * kQ + q) * MT + i) * 32 + lane];
                    y.x += v.x;
                    y.y += v.y;
                    y.z += v.z;
                    y.w += v.w;
                }
                const int row0 = 16 * i + g, row1 = row0 + 8;
                if (row0 < M)
                    *reinterpret_cast<__nv_bfloat162*>(Yg + static_cast<size_t>(row0) * y_stride + col) =
                        __floats2bfloat162_rn(y.x, y.y);
                if (row1 < M)
                    *reinterpret_cast<__nv_bfloat162*>(Yg + static_cast<size_t>(row1) * y_stride + col) =
                        __floats2bfloat162_rn(y.z, y.w);
            }
        }
    }
}

template <int MT, int TILES, int G>
constexpr int mrow_smem() {
    constexpr int stage = 2 * G * (2 * MT) * 8 * 32 * 16;
    constexpr int red = G > 1 ? TILES * kQ * MT * 32 * 16 : 0;
    return stage > red ? stage : red;
}

#define MROW_VARIANTS(X)                                                                  \
    X(1, 8, 1) X(1, 4, 1) X(1, 2, 1) X(1, 1, 1) X(1, 4, 2) X(1, 2, 2) X(1, 1, 2) X(1, 2, 4) X(1, 1, 4) \
    X(2, 8, 1) X(2, 4, 1) X(2, 2, 1) X(2, 1, 1) X(2, 4, 2) X(2, 2, 2) X(2, 1, 2)                       \
    X(3, 8, 1) X(3, 4, 1) X(3, 2, 1) X(3, 1, 1) X(3, 4, 2) X(3, 2, 2) X(3, 1, 2)

#define MROW_ASSERT(MT, TL, GG) static_assert(mrow_smem<MT, TL, GG>() <= kMaxSmem, "shared memory");
MROW_VARIANTS(MROW_ASSERT)
#undef MROW_ASSERT

// -----------------------------------------------------------------------------
// M > 48: L2-tiled prefill dequant kernels

// Dequantizes W_raw[n0..n0+nc, 0..K] (F8_E4M3) + S_e8m0[cdiv(N,128), cdiv(K,128)] -> W_bf16[nc, K].
__global__ void __launch_bounds__(256) v4_fp8_block128_dequant_bf16(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ s_e8m0,
    __nv_bfloat16* __restrict__ w_bf16,
    int n_global_offset,
    int n0,
    int nc,
    int k) {
    const int row_local = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (row_local >= nc) return;
    const int lane = threadIdx.x & 31;
    const int row_global = n_global_offset + n0 + row_local;
    const int k_blocks = (k + 127) >> 7;
    const int scale_row = row_global >> 7;

    const uint8_t* w_row = w_fp8 + static_cast<size_t>(row_global) * k;
    const uint8_t* s_row = s_e8m0 + static_cast<size_t>(scale_row) * k_blocks;
    __nv_bfloat16* dst_row = w_bf16 + static_cast<size_t>(row_local) * k;

    for (int k0 = (static_cast<int>(blockIdx.y) * 32 + lane) * 4; k0 < k;
         k0 += static_cast<int>(gridDim.y) * 128) {
        const float sc = e8m0_to_f32(__ldg(s_row + (k0 >> 7)));
        const uint32_t q4 = __ldg(reinterpret_cast<const uint32_t*>(w_row + k0));
        const __half2_raw h01 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(q4 & 0xFFFFu), __NV_E4M3);
        const __half2_raw h23 =
            __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>((q4 >> 16) & 0xFFFFu), __NV_E4M3);
        const float2 f01 = __half22float2(__half2(h01));
        const float2 f23 = __half22float2(__half2(h23));
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(f01.x * sc, f01.y * sc);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(f23.x * sc, f23.y * sc);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&b01);
        out.y = *reinterpret_cast<const uint32_t*>(&b23);
        *reinterpret_cast<uint2*>(dst_row + k0) = out;
    }
}

// Dequantizes repacked FMT=1 e2m3rel32 (W + SH) [N/8, K/256, ...] + S_e8m0[cdiv(N,128), cdiv(K,128)] -> W_bf16[nc, K].
__global__ void __launch_bounds__(256) v4_e2m3rel32_dequant_bf16(
    const uint8_t* __restrict__ w_e2m3,
    const uint8_t* __restrict__ sh_bytes,
    const uint8_t* __restrict__ s_e8m0,
    __nv_bfloat16* __restrict__ w_bf16,
    int n0,
    int nc,
    int k) {
    const int warp_id = (static_cast<int>(blockIdx.x) * kThreads + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int nchunks_k = k >> 8;
    const int ntiles_c = nc >> 3;
    const int total_chunks = ntiles_c * nchunks_k;
    if (warp_id >= total_chunks) return;

    const int tile_local = warp_id / nchunks_k;
    const int c = warp_id % nchunks_k;
    const int tile_global = (n0 >> 3) + tile_local;
    const size_t chunk_id = static_cast<size_t>(tile_global) * nchunks_k + c;

    const int g = lane >> 2;
    const int t = lane & 3;
    const uint8_t* p = w_e2m3 + chunk_id * kChunkE2m3 + lane * 16;
    const uint4 v0 = ld_stream(p);
    const uint4 v1 = ld_stream(p + 512);
    const uint4 v2 = ld_stream(p + 1024);
    const uint32_t sh = __ldg(reinterpret_cast<const uint16_t*>(sh_bytes + chunk_id * kChunkShift + g * 8 + 2 * t));

    uint32_t fw[16];
    unpack_e2m3(v0, v1, v2, sh, fw);

    const int n_local = tile_local * 8 + g;
    const int n_global = n0 + n_local;
    const int k_base = c * 256 + 64 * t;
    const int k_blocks = (k + 127) >> 7;
    const float sc = e8m0_to_f32(__ldg(s_e8m0 + static_cast<size_t>(n_global >> 7) * k_blocks + (k_base >> 7)));

    __nv_bfloat16* dst = w_bf16 + static_cast<size_t>(n_local) * k + k_base;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t q = fw[j];
        const __nv_fp8x2_storage_t p02 =
            static_cast<__nv_fp8x2_storage_t>((q & 0xFFu) | (((q >> 16) & 0xFFu) << 8));
        const __nv_fp8x2_storage_t p13 =
            static_cast<__nv_fp8x2_storage_t>(((q >> 8) & 0xFFu) | (((q >> 24) & 0xFFu) << 8));
        const float2 f02 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(p02, __NV_E4M3)));
        const float2 f13 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(p13, __NV_E4M3)));
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(f02.x * sc, f02.y * sc);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(f13.x * sc, f13.y * sc);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&b01);
        out.y = *reinterpret_cast<const uint32_t*>(&b23);
        *reinterpret_cast<uint2*>(dst + 4 * j) = out;
    }
}

// Dequantizes repacked FMT=2 e2m1rel32 (W + SH) [N/8, K/256, ...] + S_e8m0[cdiv(N,128), cdiv(K,128)] -> W_bf16[nc, K].
__global__ void __launch_bounds__(256) v4_e2m1rel32_dequant_bf16(
    const uint8_t* __restrict__ w_e2m1,
    const uint8_t* __restrict__ sh_bytes,
    const uint8_t* __restrict__ s_e8m0,
    __nv_bfloat16* __restrict__ w_bf16,
    int n0,
    int nc,
    int k) {
    const int warp_id = (static_cast<int>(blockIdx.x) * kThreads + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int nchunks_k = k >> 8;
    const int ntiles_c = nc >> 3;
    const int total_chunks = ntiles_c * nchunks_k;
    if (warp_id >= total_chunks) return;

    const int tile_local = warp_id / nchunks_k;
    const int c = warp_id % nchunks_k;
    const int tile_global = (n0 >> 3) + tile_local;
    const size_t chunk_id = static_cast<size_t>(tile_global) * nchunks_k + c;

    const int g = lane >> 2;
    const int t = lane & 3;
    const uint8_t* p = w_e2m1 + chunk_id * kChunkE2m1 + lane * 16;
    const uint4 v0 = ld_stream(p);
    const uint4 v1 = ld_stream(p + 512);
    const uint32_t sh = __ldg(reinterpret_cast<const uint16_t*>(sh_bytes + chunk_id * kChunkShift + g * 8 + 2 * t));
    const int s0 = static_cast<int8_t>(sh & 0xFF);
    const int s1 = static_cast<int8_t>((sh >> 8) & 0xFF);

    const int n_local = tile_local * 8 + g;
    const int n_global = n0 + n_local;
    const int k_base = c * 256 + 64 * t;
    const int k_blocks = (k + 127) >> 7;
    const float sc = e8m0_to_f32(__ldg(s_e8m0 + static_cast<size_t>(n_global >> 7) * k_blocks + (k_base >> 7)));
    const __nv_bfloat16 sc_bf16 = __float2bfloat16(sc);
    const uint16_t sc16 = *reinterpret_cast<const uint16_t*>(&sc_bf16);
    const uint32_t s_true = static_cast<uint32_t>(sc16) | (static_cast<uint32_t>(sc16) << 16);
    constexpr uint32_t k2p120 = 0x7B807B80u;
    uint32_t p0 = static_cast<uint32_t>(s0 + 133) << 7;
    uint32_t p1 = static_cast<uint32_t>(s1 + 133) << 7;
    p0 |= p0 << 16;
    p1 |= p1 << 16;
    const uint32_t m0_bf16 = bf16x2_mul(s_true, p0);
    const uint32_t m1_bf16 = bf16x2_mul(s_true, p1);
    const uint32_t ww[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

    __nv_bfloat16* dst = w_bf16 + static_cast<size_t>(n_local) * k + k_base;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t mult = (j < 8) ? m0_bf16 : m1_bf16;
        const uint32_t four_nibs = (j & 1) ? (ww[j >> 1] >> 16) : (ww[j >> 1] & 0xFFFFu);
        uint2 out;
        out.x = unpack_e2m1_pair(four_nibs & 0xFFu, k2p120, mult, false);
        out.y = unpack_e2m1_pair((four_nibs >> 8) & 0xFFu, k2p120, mult, false);
        *reinterpret_cast<uint2*>(dst + 4 * j) = out;
    }
}

__global__ void __launch_bounds__(256) v4_e2m2rel32_dequant_bf16(
    const uint8_t* __restrict__ w_e2m2,
    const uint8_t* __restrict__ sh_bytes,
    const uint8_t* __restrict__ s_e8m0,
    __nv_bfloat16* __restrict__ w_bf16,
    int n0,
    int nc,
    int k) {
    const int warp_id = (static_cast<int>(blockIdx.x) * kThreads + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int nchunks_k = k >> 8;
    const int ntiles_c = nc >> 3;
    const int total_chunks = ntiles_c * nchunks_k;
    if (warp_id >= total_chunks) return;

    const int tile_local = warp_id / nchunks_k;
    const int c = warp_id % nchunks_k;
    const int tile_global = (n0 >> 3) + tile_local;
    const size_t chunk_id = static_cast<size_t>(tile_global) * nchunks_k + c;

    const int g = lane >> 2;
    const int t = lane & 3;
    const uint8_t* p = w_e2m2 + chunk_id * kChunkE2m2;
    const uint4 v0 = ld_stream(p + lane * 16);
    const uint4 v1 = ld_stream(p + 512 + lane * 16);
    const uint2 sg = __ldg(reinterpret_cast<const uint2*>(p + 1024 + lane * 8));
    const uint32_t sh = __ldg(reinterpret_cast<const uint16_t*>(sh_bytes + chunk_id * kChunkShift + g * 8 + 2 * t));
    const int s0 = static_cast<int8_t>(sh & 0xFF);
    const int s1 = static_cast<int8_t>((sh >> 8) & 0xFF);

    const int n_local = tile_local * 8 + g;
    const int n_global = n0 + n_local;
    const int k_base = c * 256 + 64 * t;
    const int k_blocks = (k + 127) >> 7;
    const float sc = e8m0_to_f32(__ldg(s_e8m0 + static_cast<size_t>(n_global >> 7) * k_blocks + (k_base >> 7)));
    const __nv_bfloat16 sc_bf16 = __float2bfloat16(sc);
    const uint16_t sc16 = *reinterpret_cast<const uint16_t*>(&sc_bf16);
    const uint32_t s_true = static_cast<uint32_t>(sc16) | (static_cast<uint32_t>(sc16) << 16);
    constexpr uint32_t k2p120 = 0x7B807B80u;
    uint32_t p0 = static_cast<uint32_t>(s0 + 133) << 7;
    uint32_t p1 = static_cast<uint32_t>(s1 + 133) << 7;
    p0 |= p0 << 16;
    p1 |= p1 << 16;
    const uint32_t m0_bf16 = bf16x2_mul(s_true, p0);
    const uint32_t m1_bf16 = bf16x2_mul(s_true, p1);
    const uint32_t ww[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};

    __nv_bfloat16* dst = w_bf16 + static_cast<size_t>(n_local) * k + k_base;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t mult = (j < 8) ? m0_bf16 : m1_bf16;
        const uint32_t four_nibs = (j & 1) ? (ww[j >> 1] >> 16) : (ww[j >> 1] & 0xFFFFu);
        const uint32_t sg_word = (j < 8) ? sg.x : sg.y;
        const uint32_t sg4 = (sg_word >> ((j & 7) * 4)) & 0xFu;
        uint2 out;
        out.x = unpack_e2m2_pair(four_nibs & 0xFFu, sg4 & 3u, k2p120, mult, false);
        out.y = unpack_e2m2_pair((four_nibs >> 8) & 0xFFu, sg4 >> 2, k2p120, mult, false);
        *reinterpret_cast<uint2*>(dst + 4 * j) = out;
    }
}

void pick_mrow_geom(int m, int n, int k, int* out_tiles, int* out_g) {
    const int nchunks = k >> 8;
    const int mt = (m + 15) / 16;
    if ((n % 16) == 0 && (nchunks % 2) == 0) {
        *out_tiles = 2;
        *out_g = 2;
        return;
    }
    if ((n % 16) == 0) {
        *out_tiles = 2;
        *out_g = 1;
        return;
    }
    if ((nchunks % 2) == 0) {
        *out_tiles = 1;
        *out_g = 2;
        return;
    }
    (void)mt;
    *out_tiles = 1;
    *out_g = 1;
}

static int get_nt1_max_n() {
    static const int val = []() {
        const char* s = std::getenv("DSV4_WGEMM_NT1_MAX");
        if (!s || !*s) return 4096;
        return std::atoi(s);
    }();
    return val;
}

static bool use_wgemm_w4() {
    static const bool val = []() {
        const char* s = std::getenv("DSV4_WGEMM_W4");
        return !s || s[0] != '0';
    }();
    return val;
}

static bool use_wgemm_m16() {
    static const bool val = []() {
        const char* s = std::getenv("DSV4_WGEMM_M16");
        return !s || s[0] != '0';
    }();
    return val;
}

static bool use_wgemm_kw1() {
    static const bool val = []() {
        const char* s = std::getenv("DSV4_WGEMM_KW1");
        return !s || s[0] != '0';
    }();
    return val;
}

static int wgemm_kw1_max_kch() {
    static const int val = []() {
        const char* s = std::getenv("DSV4_WGEMM_KW1_MAX_KCH");
        return (s && s[0]) ? std::atoi(s) : 4;
    }();
    return val;
}

static int wgemm_kw1_min_blk() {
    static const int val = []() {
        const char* s = std::getenv("DSV4_WGEMM_KW1_MIN_BLK");
        return (s && s[0]) ? std::atoi(s) : 48;
    }();
    return val;
}

static size_t wfmt_overlap_smem_carve() {
    static const size_t val = []() -> size_t {
        const char* e = std::getenv("DSV4_OVERLAP_SMEM_CARVE");
        if (!e || !e[0]) return 24576;
        long v = std::atol(e);
        return (v > 0 && v <= 49152) ? static_cast<size_t>(v) : 0;
    }();
    return val;
}

template <bool M16>
int dispatch_wgemm_kw1(int fmt, dim3 grid, cudaStream_t st, const uint8_t* w, const uint8_t* sh, const uint16_t* s,
                       const __nv_bfloat16* x, __nv_bfloat16* y, int m, int n_per_group, int k, int x_stride,
                       int y_stride) {
    const size_t dyn_smem = (!M16 && m <= 8 && n_per_group == 16384) ? wfmt_overlap_smem_carve() : 0;
    if (fmt == 0) {
        return static_cast<int>(wfmt_launch_pdl(wgemm_kw1_kernel<0, M16, 4>, grid, dim3(128), dyn_smem, st, w, sh, s, x, y,
                                                m, n_per_group, k, x_stride, y_stride));
    } else if (fmt == 1) {
        return static_cast<int>(wfmt_launch_pdl(wgemm_kw1_kernel<1, M16, 4>, grid, dim3(128), dyn_smem, st, w, sh, s, x, y,
                                                m, n_per_group, k, x_stride, y_stride));
    } else if (fmt == 2) {
        return static_cast<int>(wfmt_launch_pdl(wgemm_kw1_kernel<2, M16, 4>, grid, dim3(128), dyn_smem, st, w, sh, s, x, y,
                                                m, n_per_group, k, x_stride, y_stride));
    } else if (fmt == 3) {
        return static_cast<int>(wfmt_launch_pdl(wgemm_kw1_kernel<3, M16, 4>, grid, dim3(128), dyn_smem, st, w, sh, s, x, y,
                                                m, n_per_group, k, x_stride, y_stride));
    }
    return static_cast<int>(cudaErrorInvalidValue);
}

template <bool M16>
int dispatch_wgemm_w4(int fmt, dim3 grid, cudaStream_t st, const uint8_t* w, const uint8_t* sh, const uint16_t* s,
                      const __nv_bfloat16* x, __nv_bfloat16* y, int m, int n_per_group, int k, int x_stride,
                      int y_stride) {
    const size_t dyn_smem = (!M16 && m <= 8 && n_per_group == 2048 && k == 4096) ? wfmt_overlap_smem_carve() : 0;
    if (fmt == 0) {
        return static_cast<int>(wfmt_launch_pdl(wgemm_w4_kernel<0, M16, 4>, grid, dim3(128), dyn_smem, st, w, sh, s, x, y,
                                               m, n_per_group, k, x_stride, y_stride));
    } else if (fmt == 1) {
        return static_cast<int>(wfmt_launch_pdl(wgemm_w4_kernel<1, M16, 4>, grid, dim3(128), dyn_smem, st, w, sh, s, x, y,
                                               m, n_per_group, k, x_stride, y_stride));
    } else if (fmt == 2) {
        return static_cast<int>(wfmt_launch_pdl(wgemm_w4_kernel<2, M16, 4>, grid, dim3(128), dyn_smem, st, w, sh, s, x, y,
                                               m, n_per_group, k, x_stride, y_stride));
    } else if (fmt == 3) {
        return static_cast<int>(wfmt_launch_pdl(wgemm_w4_kernel<3, M16, 4>, grid, dim3(128), dyn_smem, st, w, sh, s, x, y,
                                               m, n_per_group, k, x_stride, y_stride));
    }
    return static_cast<int>(cudaErrorInvalidValue);
}

int launch_wgemm_decode(
    int fmt,
    const uint8_t* w,
    const uint8_t* sh,
    const uint16_t* s,
    const __nv_bfloat16* x,
    __nv_bfloat16* y,
    float* part,
    int* cnt,
    int m,
    int groups,
    int n_per_group,
    int k,
    int x_stride,
    int y_stride,
    cudaStream_t st) {
    const int n_tiles = (n_per_group / 8) * groups;
    if (m <= 16 && use_wgemm_kw1() && (k >> 8) <= wgemm_kw1_max_kch() && (n_per_group & 31) == 0 &&
        (n_per_group / 32) * groups >= wgemm_kw1_min_blk() && (m <= 8 || use_wgemm_m16())) {
        const dim3 grid(n_per_group / 32, 1, groups);
        return (m <= 8) ? dispatch_wgemm_kw1<false>(fmt, grid, st, w, sh, s, x, y, m, n_per_group, k, x_stride, y_stride)
                        : dispatch_wgemm_kw1<true>(fmt, grid, st, w, sh, s, x, y, m, n_per_group, k, x_stride, y_stride);
    }
    if (m <= 8 && use_wgemm_w4() && n_tiles >= 96) {
        const dim3 grid(n_per_group / 8, 1, groups);
        return dispatch_wgemm_w4<false>(fmt, grid, st, w, sh, s, x, y, m, n_per_group, k, x_stride, y_stride);
    }
    if (m > 8 && m <= 16 && use_wgemm_m16() && n_tiles >= 96) {
        const dim3 grid(n_per_group / 8, 1, groups);
        return dispatch_wgemm_w4<true>(fmt, grid, st, w, sh, s, x, y, m, n_per_group, k, x_stride, y_stride);
    }
    const int nt = ((n_per_group % 16) == 0 && (n_per_group * groups > get_nt1_max_n())) ? 2 : 1;
    const int n_blocks = n_per_group / (8 * nt);
    int ks = 1;
    if (n_blocks * groups < 96) {
        if ((k % 1024) == 0 && part != nullptr && cnt != nullptr) ks = 4;
        else if ((k % 512) == 0 && part != nullptr && cnt != nullptr) ks = 2;
    }
    const dim3 grid(n_blocks, ks, groups);
    if (fmt == 0) {
        wgemm_kernel<0, 3><<<grid, kThreads, 0, st>>>(w, sh, s, x, y, part, cnt, m, n_per_group, k, nt, ks,
                                                      x_stride, y_stride);
    } else if (fmt == 1) {
        wgemm_kernel<1, 3><<<grid, kThreads, 0, st>>>(w, sh, s, x, y, part, cnt, m, n_per_group, k, nt, ks,
                                                      x_stride, y_stride);
    } else if (fmt == 2) {
        wgemm_kernel<2, 2><<<grid, kThreads, 0, st>>>(w, sh, s, x, y, part, cnt, m, n_per_group, k, nt, ks,
                                                      x_stride, y_stride);
    } else if (fmt == 3) {
        wgemm_kernel<3, 3><<<grid, kThreads, 0, st>>>(w, sh, s, x, y, part, cnt, m, n_per_group, k, nt, ks,
                                                      x_stride, y_stride);
    } else {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    return static_cast<int>(cudaGetLastError());
}

int launch_wgemm_mrow(
    int fmt,
    const uint8_t* w,
    const uint8_t* sh,
    const uint16_t* s,
    const __nv_bfloat16* x,
    __nv_bfloat16* y,
    int m,
    int groups,
    int n_per_group,
    int k,
    int x_stride,
    int y_stride,
    cudaStream_t st) {
    int tiles = 1, g = 1;
    pick_mrow_geom(m, n_per_group, k, &tiles, &g);
    const int mt = (m + 15) / 16;
    const dim3 grid(n_per_group / (8 * tiles), groups);
#define MROW_LAUNCH_FMT(F, MT, TL, GG)                                                                       \
    if (fmt == F && mt == MT && tiles == TL && g == GG) {                                                    \
        wgemm_mrow_kernel<F, MT, TL, GG><<<grid, TL * GG * 32, mrow_smem<MT, TL, GG>(), st>>>(               \
            w, sh, s, x, y, m, n_per_group, k, 0, x_stride, y_stride);                                       \
        return static_cast<int>(cudaGetLastError());                                                         \
    }
#define MROW_LAUNCH(MT, TL, GG) \
    MROW_LAUNCH_FMT(0, MT, TL, GG) \
    MROW_LAUNCH_FMT(1, MT, TL, GG) \
    MROW_LAUNCH_FMT(2, MT, TL, GG) \
    MROW_LAUNCH_FMT(3, MT, TL, GG)
    MROW_VARIANTS(MROW_LAUNCH)
#undef MROW_LAUNCH
#undef MROW_LAUNCH_FMT
    return static_cast<int>(cudaErrorInvalidValue);
}

}  // namespace

extern "C" {

int dsv4_exl3_cublas_create(uint64_t* out_handle, uint64_t ws_ptr, size_t ws_bytes) {
    if (out_handle == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    *out_handle = 0;
    cublasHandle_t h = nullptr;
    if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
        return static_cast<int>(cudaErrorUnknown);
    }
    // Bind preallocated workspace upfront so all cublasGemmEx calls are 100% CUDA-graph safe.
    if (ws_ptr != 0 && ws_bytes > 0) {
        if (cublasSetWorkspace(h, reinterpret_cast<void*>(ws_ptr), ws_bytes) != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(h);
            return static_cast<int>(cudaErrorUnknown);
        }
    }
    *out_handle = reinterpret_cast<uint64_t>(h);
    return static_cast<int>(cudaSuccess);
}

int dsv4_exl3_cublas_destroy(uint64_t handle) {
    if (handle == 0) return static_cast<int>(cudaSuccess);
    cublasStatus_t st = cublasDestroy(reinterpret_cast<cublasHandle_t>(handle));
    return (st == CUBLAS_STATUS_SUCCESS) ? static_cast<int>(cudaSuccess) : static_cast<int>(cudaErrorUnknown);
}

void dsv4_exl3_wfmt_init_kernels() {
#define MROW_PREP_FMT(F, MT, TL, GG)                                                                            \
    {                                                                                                           \
        (void)cudaFuncSetAttribute(wgemm_mrow_kernel<F, MT, TL, GG>,                                            \
                                   cudaFuncAttributeMaxDynamicSharedMemorySize, mrow_smem<MT, TL, GG>());       \
    }
#define MROW_PREP(MT, TL, GG) \
    MROW_PREP_FMT(0, MT, TL, GG) \
    MROW_PREP_FMT(1, MT, TL, GG) \
    MROW_PREP_FMT(2, MT, TL, GG) \
    MROW_PREP_FMT(3, MT, TL, GG)
    MROW_VARIANTS(MROW_PREP)
#undef MROW_PREP
#undef MROW_PREP_FMT
    (void)cudaGetLastError();
}

int dsv4_exl3_wfmt_dense_linear(
    int fmt,
    uint64_t weight_ptr,
    uint64_t shift_ptr,
    uint64_t marlin_scales_ptr,
    uint64_t raw_e8m0_ptr,
    uint64_t x_bf16,
    uint64_t y_bf16,
    int m,
    int n,
    int k,
    uint64_t scratch_ptr,
    size_t scratch_bytes,
    uint64_t ctr_i32,
    uint64_t cublas_handle,
    uint64_t stream) {
    if (m <= 0 || n <= 0 || k <= 0 || (n % 8) != 0 || (k % 256) != 0 || (fmt < 0 || fmt > 3)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (weight_ptr == 0 || x_bf16 == 0 || y_bf16 == 0 || (x_bf16 & 15) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const auto* w = reinterpret_cast<const uint8_t*>(weight_ptr);
    const auto* sh = reinterpret_cast<const uint8_t*>(shift_ptr);
    const auto* s_marlin = reinterpret_cast<const uint16_t*>(marlin_scales_ptr);
    const auto* s_e8m0 = reinterpret_cast<const uint8_t*>(raw_e8m0_ptr);
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    auto* y = reinterpret_cast<__nv_bfloat16*>(y_bf16);

    if (m <= 8 || (m <= 16 && use_wgemm_m16() && (n / 8) >= 96)) {
        if (marlin_scales_ptr == 0 || (fmt != 0 && shift_ptr == 0)) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        return launch_wgemm_decode(fmt, w, sh, s_marlin, x, y, reinterpret_cast<float*>(scratch_ptr),
                                   reinterpret_cast<int*>(ctr_i32), m, 1, n, k, k, n, st);
    }

    if (m <= kMaxRows) {
        if (marlin_scales_ptr == 0 || (fmt != 0 && shift_ptr == 0)) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        return launch_wgemm_mrow(fmt, w, sh, s_marlin, x, y, m, 1, n, k, k, n, st);
    }

    // Prefill (M > 48): L2-tiled dequant + cublasGemmEx(CUBLAS_COMPUTE_32F)
    if (cublas_handle == 0 || scratch_ptr == 0 || raw_e8m0_ptr == 0 || (fmt != 0 && shift_ptr == 0)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr size_t L2_W_CAP = 14u * 1024u * 1024u;
    const size_t cap = std::min(scratch_bytes, L2_W_CAP);
    int max_nc = static_cast<int>((cap / (static_cast<size_t>(k) * sizeof(__nv_bfloat16))) & ~size_t(127));
    if (max_nc < 128) {
        max_nc = static_cast<int>((cap / (static_cast<size_t>(k) * sizeof(__nv_bfloat16))) & ~size_t(7));
    }
    if (max_nc < 8) return static_cast<int>(cudaErrorMemoryAllocation);

    cublasHandle_t handle = reinterpret_cast<cublasHandle_t>(cublas_handle);
    if (cublasSetStream(handle, st) != CUBLAS_STATUS_SUCCESS) return static_cast<int>(cudaErrorUnknown);

    const int eff_max = std::min(n, max_nc);
    const int n_chunks = (n + eff_max - 1) / eff_max;
    int n_chunk = (((n + n_chunks - 1) / n_chunks) + 7) & ~7;
    if (n_chunk > eff_max) n_chunk = eff_max;

    auto* w_buf = reinterpret_cast<__nv_bfloat16*>(scratch_ptr);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const int k_grid = std::min(8, std::max(1, k >> 10));

    for (int n0 = 0; n0 < n; n0 += n_chunk) {
        const int nc = std::min(n - n0, n_chunk);
        if (fmt == 0) {
            v4_fp8_block128_dequant_bf16<<<dim3((nc + 7) / 8, k_grid), kThreads, 0, st>>>(
                w, s_e8m0, w_buf, 0, n0, nc, k);
        } else if (fmt == 1) {
            const int total_chunks = (nc >> 3) * (k >> 8);
            const int blocks = (total_chunks * 32 + kThreads - 1) / kThreads;
            v4_e2m3rel32_dequant_bf16<<<blocks, kThreads, 0, st>>>(w, sh, s_e8m0, w_buf, n0, nc, k);
        } else if (fmt == 3) {
            const int total_chunks = (nc >> 3) * (k >> 8);
            const int blocks = (total_chunks * 32 + kThreads - 1) / kThreads;
            v4_e2m2rel32_dequant_bf16<<<blocks, kThreads, 0, st>>>(w, sh, s_e8m0, w_buf, n0, nc, k);
        } else {
            const int total_chunks = (nc >> 3) * (k >> 8);
            const int blocks = (total_chunks * 32 + kThreads - 1) / kThreads;
            v4_e2m1rel32_dequant_bf16<<<blocks, kThreads, 0, st>>>(w, sh, s_e8m0, w_buf, n0, nc, k);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
        cublasStatus_t cst = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N, nc, m, k, &alpha, w_buf, CUDA_R_16BF, k, x, CUDA_R_16BF, k, &beta,
            y + n0, CUDA_R_16BF, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (cst != CUBLAS_STATUS_SUCCESS) return static_cast<int>(cudaErrorUnknown);
    }
    return static_cast<int>(cudaSuccess);
}

int dsv4_exl3_fp8_block128_batched_linear(
    uint64_t wgemm_fp8_ptr,
    uint64_t raw_fp8_ptr,
    uint64_t marlin_scales_ptr,
    uint64_t raw_e8m0_ptr,
    uint64_t x_bf16,
    uint64_t y_bf16,
    int m,
    int groups,
    int n_per_group,
    int k,
    uint64_t scratch_ptr,
    size_t scratch_bytes,
    uint64_t ctr_i32,
    uint64_t cublas_handle,
    uint64_t stream) {
    if (m <= 0 || groups <= 0 || n_per_group <= 0 || k <= 0 || (n_per_group % 8) != 0 || (k % 256) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (x_bf16 == 0 || y_bf16 == 0 || (x_bf16 & 15) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    auto* y = reinterpret_cast<__nv_bfloat16*>(y_bf16);
    const int x_stride = groups * k;
    const int y_stride = groups * n_per_group;

    if (m <= 8 || (m <= 16 && use_wgemm_m16() && (n_per_group / 8) * groups >= 96)) {
        if (wgemm_fp8_ptr == 0 || marlin_scales_ptr == 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        return launch_wgemm_decode(0, reinterpret_cast<const uint8_t*>(wgemm_fp8_ptr), nullptr,
                                   reinterpret_cast<const uint16_t*>(marlin_scales_ptr), x, y,
                                   reinterpret_cast<float*>(scratch_ptr), reinterpret_cast<int*>(ctr_i32), m,
                                   groups, n_per_group, k, x_stride, y_stride, st);
    }

    if (m <= kMaxRows) {
        if (wgemm_fp8_ptr == 0 || marlin_scales_ptr == 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        return launch_wgemm_mrow(0, reinterpret_cast<const uint8_t*>(wgemm_fp8_ptr), nullptr,
                                 reinterpret_cast<const uint16_t*>(marlin_scales_ptr), x, y, m, groups, n_per_group,
                                 k, x_stride, y_stride, st);
    }

    // Prefill (M > 48): L2-tiled dequant + cublasGemmEx per group
    if (cublas_handle == 0 || scratch_ptr == 0 || raw_fp8_ptr == 0 || raw_e8m0_ptr == 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr size_t L2_W_CAP = 14u * 1024u * 1024u;
    const size_t cap = std::min(scratch_bytes, L2_W_CAP);
    int max_nc = static_cast<int>((cap / (static_cast<size_t>(k) * sizeof(__nv_bfloat16))) & ~size_t(31));
    if (max_nc < 8) return static_cast<int>(cudaErrorMemoryAllocation);

    cublasHandle_t handle = reinterpret_cast<cublasHandle_t>(cublas_handle);
    if (cublasSetStream(handle, st) != CUBLAS_STATUS_SUCCESS) return static_cast<int>(cudaErrorUnknown);

    const int eff_max = std::min(n_per_group, max_nc);
    const int n_chunks = (n_per_group + eff_max - 1) / eff_max;
    int n_chunk = (((n_per_group + n_chunks - 1) / n_chunks) + 7) & ~7;
    if (n_chunk > eff_max) n_chunk = eff_max;

    const auto* w_raw = reinterpret_cast<const uint8_t*>(raw_fp8_ptr);
    const auto* s_e8m0 = reinterpret_cast<const uint8_t*>(raw_e8m0_ptr);
    auto* w_buf = reinterpret_cast<__nv_bfloat16*>(scratch_ptr);
    const float alpha = 1.0f;
    const float beta = 0.0f;
    const int k_grid = std::min(8, std::max(1, k >> 10));

    for (int g = 0; g < groups; ++g) {
        const __nv_bfloat16* xg = x + static_cast<size_t>(g) * k;
        __nv_bfloat16* yg = y + static_cast<size_t>(g) * n_per_group;
        const int n_global_offset = g * n_per_group;
        for (int n0 = 0; n0 < n_per_group; n0 += n_chunk) {
            const int nc = std::min(n_per_group - n0, n_chunk);
            v4_fp8_block128_dequant_bf16<<<dim3((nc + 7) / 8, k_grid), kThreads, 0, st>>>(
                w_raw, s_e8m0, w_buf, n_global_offset, n0, nc, k);
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return static_cast<int>(err);
            cublasStatus_t cst = cublasGemmEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N, nc, m, k, &alpha, w_buf, CUDA_R_16BF, k, xg, CUDA_R_16BF,
                x_stride, &beta, yg + n0, CUDA_R_16BF, y_stride, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (cst != CUBLAS_STATUS_SUCCESS) return static_cast<int>(cudaErrorUnknown);
        }
    }
    return static_cast<int>(cudaSuccess);
}

int dsv4_exl3_wfmt_batched_linear_fmt(
    int fmt,
    uint64_t wgemm_codes_ptr,
    uint64_t wgemm_shifts_ptr,
    uint64_t marlin_scales_ptr,
    uint64_t raw_e8m0_ptr,
    uint64_t x_bf16,
    uint64_t y_bf16,
    int m,
    int groups,
    int n_per_group,
    int k,
    uint64_t scratch_ptr,
    size_t scratch_bytes,
    uint64_t ctr_i32,
    uint64_t cublas_handle,
    uint64_t stream) {
    if (m <= 0 || groups <= 0 || n_per_group <= 0 || k <= 0 || (n_per_group % 8) != 0 || (k % 256) != 0 ||
        (fmt < 1 || fmt > 3)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (wgemm_codes_ptr == 0 || wgemm_shifts_ptr == 0 || x_bf16 == 0 || y_bf16 == 0 || (x_bf16 & 15) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t st = reinterpret_cast<cudaStream_t>(stream);
    const auto* w_codes = reinterpret_cast<const uint8_t*>(wgemm_codes_ptr);
    const auto* w_shifts = reinterpret_cast<const uint8_t*>(wgemm_shifts_ptr);
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    auto* y = reinterpret_cast<__nv_bfloat16*>(y_bf16);
    const int x_stride = groups * k;
    const int y_stride = groups * n_per_group;

    if (m <= 8 || (m <= 16 && use_wgemm_m16() && (n_per_group / 8) * groups >= 96)) {
        if (marlin_scales_ptr == 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        return launch_wgemm_decode(fmt, w_codes, w_shifts, reinterpret_cast<const uint16_t*>(marlin_scales_ptr), x, y,
                                   reinterpret_cast<float*>(scratch_ptr), reinterpret_cast<int*>(ctr_i32), m, groups,
                                   n_per_group, k, x_stride, y_stride, st);
    }

    if (m <= kMaxRows) {
        if (marlin_scales_ptr == 0) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        return launch_wgemm_mrow(fmt, w_codes, w_shifts, reinterpret_cast<const uint16_t*>(marlin_scales_ptr), x, y, m,
                                 groups, n_per_group, k, x_stride, y_stride, st);
    }

    // Prefill (M > 48): L2-tiled dequant + cublasGemmEx per group
    if (cublas_handle == 0 || scratch_ptr == 0 || raw_e8m0_ptr == 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    constexpr size_t L2_W_CAP = 14u * 1024u * 1024u;
    const size_t cap = std::min(scratch_bytes, L2_W_CAP);
    int max_nc = static_cast<int>((cap / (static_cast<size_t>(k) * sizeof(__nv_bfloat16))) & ~size_t(31));
    if (max_nc < 8) return static_cast<int>(cudaErrorMemoryAllocation);

    cublasHandle_t handle = reinterpret_cast<cublasHandle_t>(cublas_handle);
    if (cublasSetStream(handle, st) != CUBLAS_STATUS_SUCCESS) return static_cast<int>(cudaErrorUnknown);

    const int eff_max = std::min(n_per_group, max_nc);
    const int n_chunks = (n_per_group + eff_max - 1) / eff_max;
    int n_chunk = (((n_per_group + n_chunks - 1) / n_chunks) + 7) & ~7;
    if (n_chunk > eff_max) n_chunk = eff_max;

    const auto* s_e8m0 = reinterpret_cast<const uint8_t*>(raw_e8m0_ptr);
    auto* w_buf = reinterpret_cast<__nv_bfloat16*>(scratch_ptr);
    const float alpha = 1.0f;
    const float beta = 0.0f;

    for (int g = 0; g < groups; ++g) {
        const __nv_bfloat16* xg = x + static_cast<size_t>(g) * k;
        __nv_bfloat16* yg = y + static_cast<size_t>(g) * n_per_group;
        const int n_global_offset = g * n_per_group;
        for (int n0 = 0; n0 < n_per_group; n0 += n_chunk) {
            const int nc = std::min(n_per_group - n0, n_chunk);
            const int total_chunks = (nc >> 3) * (k >> 8);
            const int blocks = (total_chunks * 32 + kThreads - 1) / kThreads;
            if (fmt == 1) {
                v4_e2m3rel32_dequant_bf16<<<blocks, kThreads, 0, st>>>(w_codes, w_shifts, s_e8m0, w_buf,
                                                                       n_global_offset + n0, nc, k);
            } else if (fmt == 3) {
                v4_e2m2rel32_dequant_bf16<<<blocks, kThreads, 0, st>>>(w_codes, w_shifts, s_e8m0, w_buf,
                                                                       n_global_offset + n0, nc, k);
            } else {
                v4_e2m1rel32_dequant_bf16<<<blocks, kThreads, 0, st>>>(w_codes, w_shifts, s_e8m0, w_buf,
                                                                       n_global_offset + n0, nc, k);
            }
            cudaError_t err = cudaGetLastError();
            if (err != cudaSuccess) return static_cast<int>(err);
            cublasStatus_t cst = cublasGemmEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N, nc, m, k, &alpha, w_buf, CUDA_R_16BF, k, xg, CUDA_R_16BF,
                x_stride, &beta, yg + n0, CUDA_R_16BF, y_stride, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (cst != CUBLAS_STATUS_SUCCESS) return static_cast<int>(cudaErrorUnknown);
        }
    }
    return static_cast<int>(cudaSuccess);
}

int dsv4_exl3_wfmt_batched_linear(
    uint64_t wgemm_codes_ptr,
    uint64_t wgemm_shifts_ptr,
    uint64_t marlin_scales_ptr,
    uint64_t raw_e8m0_ptr,
    uint64_t x_bf16,
    uint64_t y_bf16,
    int m,
    int groups,
    int n_per_group,
    int k,
    uint64_t scratch_ptr,
    size_t scratch_bytes,
    uint64_t ctr_i32,
    uint64_t cublas_handle,
    uint64_t stream) {
    return dsv4_exl3_wfmt_batched_linear_fmt(1, wgemm_codes_ptr, wgemm_shifts_ptr, marlin_scales_ptr, raw_e8m0_ptr,
                                            x_bf16, y_bf16, m, groups, n_per_group, k, scratch_ptr, scratch_bytes,
                                            ctr_i32, cublas_handle, stream);
}

}  // extern "C"
