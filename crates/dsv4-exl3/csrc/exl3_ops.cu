// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence
// Native `sm_121a` kernels for `dsv4-exl3` (pure CUDA, zero PyTorch/ATen, NO TF32 override):
// - Native BF16 Tensor Core `mma16816_bf16` GEMV/GEMM (`bf16_row_gemv` & fused `router_topk` up to 32 rows,
//   intra-CTA 8-warp K-split + inter-CTA K-split for small N; exact FP32 accumulation, NO TF32!)
// - Native MXFP8 GEMV & batched BMM (`mxfp8_gemv` / `mxfp8_bmm`: `rows==1` streaming GEMV + `rows>=2`
//   exact E4M3*UE8M0->BF16 Tensor Core `mma16816_bf16` with 16/32-row weight reuse & 2D [32,32] scales)
// - Exact DeepSeek-V4 `router_topk` (sqrtsoftplus + bias/bias_vl + NaN->-1e30 + lowest-index tie-break + renorm*scale)
// - Exact mHC suite: `mhc_post_collapse_norm`, multi-CTA split-K 20-iter Sinkhorn-Knopp `mhc_compute_mixes`,
//   `mhc_head_collapse`, `mhc_broadcast_input`, `mhc_post_update`, `mhc_stream_mean_pack`
// - Single-pass vectorized `uint4` `rms_norm` (`eps=1e-20`), `embed_lookup` (i32/i64), `swiglu_clamp`,
//   `bf16_add_inplace`, single-pass online-LSE `bf16_add_row_reduce_lse`

#include "exl3_common.cuh"

#include <cublas_v2.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace {

using namespace dsv4_exl3;

// =============================================================================
// Streaming load & output conversion helpers

__device__ __forceinline__ uint4 ld_stream_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void cp_async16_ca(uint32_t dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void st_stream_u4(uint4* p, const uint4& v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :
                 : "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
}

__device__ __forceinline__ float4 ld_stream_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ uint2 ld_stream_u2(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void st_stream_u2(uint2* p, const uint2& v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n"
                 :
                 : "l"(p), "r"(v.x), "r"(v.y)
                 : "memory");
}

__device__ __forceinline__ float4 ld_cg_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(p));
    return v;
}

template <typename T>
__device__ __forceinline__ T to_out(float v);
template <>
__device__ __forceinline__ float to_out<float>(float v) {
    return v;
}
template <>
__device__ __forceinline__ __nv_bfloat16 to_out<__nv_bfloat16>(float v) {
    return __float2bfloat16_rn(v);
}

__device__ __forceinline__ float dot8_bf16(const uint4& w, const uint4& x) {
    const __nv_bfloat162* a = reinterpret_cast<const __nv_bfloat162*>(&w);
    const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&x);
    float s = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float2 fa = __bfloat1622float2(a[i]);
        const float2 fb = __bfloat1622float2(b[i]);
        s = fmaf(fa.x, fb.x, s);
        s = fmaf(fa.y, fb.y, s);
    }
    return s;
}

// =============================================================================
// 1. BF16 Row-GEMV & Fused DeepSeek-V4 Router Top-K (Native BF16 MMA -> FP32, NO TF32)

constexpr int R_MAXN = 512;
constexpr int R_MAXK = 16;

struct RouterTopKArgs {
    const float* bias;
    const float* bias_vl;
    const int64_t* token_ids;
    int64_t sentinel_lo;
    float scale;
    int k;
    float* out_w;
    int32_t* out_ids;
    unsigned int* counter;
    float* ws;
};

// Native BF16 Tensor Core GEMM (`mma.sync.m16n8k16.row.col.f32.bf16.bf16.f32`):
// - `N_TILE = 8` output cols per CTA, `M_ROWS in {8, 16, 32}` (`M_ROWS=8` halves `sx` SMEM & A-loads for decode!).
// - 2-stage double-buffered SMEM (`sw[2]`, `sx[2]` <= 42.2 KB) cuts `__syncthreads()` in HALF (1 barrier per K_STEP=256!)
//   while overlapping next-stage 512B `ld_stream_u4` bursts with current-stage Tensor Core MMA.
// - Optional `SPLIT_K` across `gridDim.z` for small N (`idx.weights_proj`, `idx.wk`) AND fused `router_topk`
//   (`k_splits = 2` -> `96` CTAs = 2 CTAs/SM = 16 warps/SM on 48-SM GB10!).
// - Optional `FUSED_TOPK` writes raw partial logits from all CTAs and runs vectorized `ld_cg_f4` split-sum +
//   exact DeepSeek-V4 sqrtsoftplus + bias/bias_vl + NaN->-1e30 + register top-k in the single last-arriver CTA.
template <int M_ROWS, int FUSED_K, bool SPLIT_K, typename OT, bool SPLIT_RAW = false>
__global__ void __launch_bounds__(256) bf16_mma_gemm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    OT* __restrict__ out,
    int M,
    int K,
    int N,
    float* __restrict__ split_ws,
    int* __restrict__ split_ctr,
    const __grid_constant__ RouterTopKArgs t) {
    constexpr bool FUSED_TOPK = (FUSED_K != 0);
    static_assert(!FUSED_TOPK || std::is_same<OT, float>::value, "fused top-k requires fp32");

    constexpr int K_WARPS = 8;
    constexpr int M_TILES = (M_ROWS + 15) / 16;
    constexpr bool HALF_M = (M_ROWS == 8);
    constexpr int STRIDE_U32 = 132;  // 128 u32 (256 bf16) + 4 pad -> 16B aligned, 0 bank conflicts
    constexpr int STAGE_U32 = (8 + M_ROWS) * STRIDE_U32;

    extern __shared__ __align__(16) unsigned char smem_raw[];
    uint32_t* sm_u32 = reinterpret_cast<uint32_t*>(smem_raw);
    float* red = reinterpret_cast<float*>(smem_raw);  // reuses smem after K-loop
    __shared__ bool s_last;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gq = lane >> 2;  // 0..7
    const int tq = lane & 3;   // 0..3

    const int n0 = static_cast<int>(blockIdx.x) * 8;
    const int m0 = static_cast<int>(blockIdx.y) * M_ROWS;
    if (n0 >= N || m0 >= M) return;

    const int ks = (SPLIT_K || SPLIT_RAW || FUSED_TOPK) ? static_cast<int>(blockIdx.z) : 0;
    const int k_splits = (SPLIT_K || SPLIT_RAW || FUSED_TOPK) ? static_cast<int>(gridDim.z) : 1;
    const int K8 = K >> 3;
    const int K256 = (K + 255) >> 8;
    const int kb_lo = (SPLIT_K || SPLIT_RAW || FUSED_TOPK) ? ((K256 * ks) / k_splits) : 0;
    const int kb_hi = (SPLIT_K || SPLIT_RAW || FUSED_TOPK) ? ((K256 * (ks + 1)) / k_splits) : K256;

    const int n_wrow = (n0 + warp < N) ? (n0 + warp) : (N - 1);
    const uint4* w_u4 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(n_wrow) * K);

    float acc[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt][0] = 0.f;
        acc[mt][1] = 0.f;
        acc[mt][2] = 0.f;
        acc[mt][3] = 0.f;
    }

    griddep_wait();

    auto load_sx_stage = [&](uint32_t* sx_dst, int kb) {
#pragma unroll
        for (int i = tid; i < M_ROWS * 32; i += 256) {
            const int r = i >> 5;
            const int c = i & 31;
            const int gr = m0 + r;
            const int col8_x = kb * 32 + c;
            const uint4 xq =
                (gr < M && col8_x < K8)
                    ? __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(gr) * K) + col8_x)
                    : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(sx_dst + r * STRIDE_U32 + c * 4) = xq;
        }
    };

    if (kb_lo < kb_hi) {
        // Prologue: fill stage 0
        uint32_t* sw0 = sm_u32;
        uint32_t* sx0_buf = sw0 + 8 * STRIDE_U32;
        const int col8_0 = kb_lo * 32 + lane;
        const uint4 wq0 = (col8_0 < K8) ? ld_stream_u4(w_u4 + col8_0) : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint4*>(sw0 + warp * STRIDE_U32 + lane * 4) = wq0;
        load_sx_stage(sx0_buf, kb_lo);
        __syncthreads();

        for (int kb = kb_lo; kb < kb_hi; ++kb) {
            const int cur = (kb - kb_lo) & 1;
            const int nxt = cur ^ 1;
            uint32_t* sw_cur = sm_u32 + cur * STAGE_U32;
            uint32_t* sx_cur = sw_cur + 8 * STRIDE_U32;

            // Issue next K-step's 512B weight burst into registers BEFORE MMA so DRAM fetch overlaps Tensor Cores!
            uint4 wq_next = make_uint4(0, 0, 0, 0);
            if (kb + 1 < kb_hi) {
                const int col8_next = (kb + 1) * 32 + lane;
                wq_next = (col8_next < K8) ? ld_stream_u4(w_u4 + col8_next) : make_uint4(0, 0, 0, 0);
            }

            const int u32_off = warp * 16;
            const uint32_t* sw_r = sw_cur + gq * STRIDE_U32 + u32_off;
            const uint32_t b0[2] = {sw_r[tq], sw_r[4 + tq]};
            const uint32_t b1[2] = {sw_r[8 + tq], sw_r[12 + tq]};

#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint32_t* sx0 = sx_cur + (mt * 16 + gq) * STRIDE_U32 + u32_off;
                if constexpr (HALF_M) {
                    const uint32_t a0[4] = {sx0[tq], 0u, sx0[4 + tq], 0u};
                    mma16816_bf16(acc[mt], a0, b0);
                    const uint32_t a1[4] = {sx0[8 + tq], 0u, sx0[12 + tq], 0u};
                    mma16816_bf16(acc[mt], a1, b1);
                } else {
                    const uint32_t* sx1 = sx_cur + (mt * 16 + gq + 8) * STRIDE_U32 + u32_off;
                    const uint32_t a0[4] = {sx0[tq], sx1[tq], sx0[4 + tq], sx1[4 + tq]};
                    mma16816_bf16(acc[mt], a0, b0);
                    const uint32_t a1[4] = {sx0[8 + tq], sx1[8 + tq], sx0[12 + tq], sx1[12 + tq]};
                    mma16816_bf16(acc[mt], a1, b1);
                }
            }

            if (kb + 1 < kb_hi) {
                uint32_t* sw_nxt = sm_u32 + nxt * STAGE_U32;
                uint32_t* sx_nxt = sw_nxt + 8 * STRIDE_U32;
                *reinterpret_cast<uint4*>(sw_nxt + warp * STRIDE_U32 + lane * 4) = wq_next;
                load_sx_stage(sx_nxt, kb + 1);
                __syncthreads();
            }
        }
    }

    // Intra-CTA warp reduction into `red[K_WARPS][M_ROWS][8]`.
    __syncthreads();
    float* red_w = red + warp * (M_ROWS * 8);
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int r0 = mt * 16 + gq;
        const int c0 = 2 * tq;
        red_w[r0 * 8 + c0] = acc[mt][0];
        red_w[r0 * 8 + c0 + 1] = acc[mt][1];
        if constexpr (!HALF_M) {
            const int r1 = r0 + 8;
            red_w[r1 * 8 + c0] = acc[mt][2];
            red_w[r1 * 8 + c0 + 1] = acc[mt][3];
        }
    }
    __syncthreads();

    for (int idx = tid; idx < M_ROWS * 8; idx += K_WARPS * 32) {
        const int r = idx >> 3;
        const int c = idx & 7;
        const int gr = m0 + r;
        const int gc = n0 + c;
        if (gr >= M || gc >= N) continue;

        float sum = 0.f;
#pragma unroll
        for (int ww = 0; ww < K_WARPS; ++ww) {
            sum += red[ww * (M_ROWS * 8) + idx];
        }

        if constexpr (FUSED_TOPK) {
            t.ws[(static_cast<size_t>(ks) * M + gr) * N + gc] = sum;
        } else if constexpr (SPLIT_K || SPLIT_RAW) {
            split_ws[(static_cast<size_t>(ks) * M + gr) * N + gc] = sum;
        } else {
            out[static_cast<size_t>(gr) * N + gc] = to_out<OT>(sum);
        }
    }

    if constexpr (!SPLIT_K && !FUSED_TOPK) {
        griddep_launch();
        return;
    }

    if constexpr (SPLIT_K && !FUSED_TOPK) {
        __threadfence();
        __syncthreads();
        const int ctr_idx = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
        if (tid == 0) {
            s_last = (atomicAdd(&split_ctr[ctr_idx], 1) == k_splits - 1);
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();

        for (int idx = tid; idx < M_ROWS * 8; idx += K_WARPS * 32) {
            const int r = idx >> 3;
            const int c = idx & 7;
            const int gr = m0 + r;
            const int gc = n0 + c;
            if (gr >= M || gc >= N) continue;
            float tot = 0.f;
            for (int q = 0; q < k_splits; ++q) {
                tot += __ldcg(split_ws + (static_cast<size_t>(q) * M + gr) * N + gc);
            }
            out[static_cast<size_t>(gr) * N + gc] = to_out<OT>(tot);
        }
        __syncthreads();
        if (tid == 0) split_ctr[ctr_idx] = 0;
        griddep_launch();
        return;
    }

    // FUSED_TOPK last-arriver: vectorized `ld_cg_f4` split-sum + exact DeepSeek-V4 sqrtsoftplus +
    // bias/bias_vl + NaN->-1e30 + register top-k (ZERO extra global reads for selected `wt`!).
    if constexpr (FUSED_TOPK) {
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            s_last = (atomicAdd(t.counter, 1u) == static_cast<unsigned int>(gridDim.x * gridDim.z - 1));
        }
        __syncthreads();
        if (!s_last) return;
        __threadfence();

        constexpr int TK_ARR = (FUSED_K > 0) ? FUSED_K : R_MAXK;
        const int k_lim = (FUSED_K > 0) ? FUSED_K : t.k;
        float* sm_selw = reinterpret_cast<float*>(smem_raw) + warp * R_MAXK;
        int* sm_seli = reinterpret_cast<int*>(smem_raw + K_WARPS * R_MAXK * sizeof(float)) + warp * R_MAXK;

        const int n4 = N >> 2;
        for (int m = warp; m < M; m += K_WARPS) {
            bool img = false;
            if (t.bias_vl != nullptr && t.token_ids != nullptr) {
                const int64_t id = t.token_ids[m];
                img = (id >= t.sentinel_lo && id < t.sentinel_lo + 5);
            }
            const float* bptr = img ? t.bias_vl : t.bias;

            float ls[TK_ARR];
            float lw[TK_ARR];
            int li[TK_ARR];
#pragma unroll
            for (int s = 0; s < TK_ARR; ++s) {
                ls[s] = -INFINITY;
                lw[s] = 0.f;
                li[s] = INT_MAX;
            }

            for (int q = lane; q < n4; q += 32) {
                float4 lv = ld_cg_f4(reinterpret_cast<const float4*>(t.ws + static_cast<size_t>(m) * N) + q);
                for (int sp = 1; sp < k_splits; ++sp) {
                    const float4 pv =
                        ld_cg_f4(reinterpret_cast<const float4*>(t.ws + (static_cast<size_t>(sp) * M + m) * N) + q);
                    lv.x += pv.x;
                    lv.y += pv.y;
                    lv.z += pv.z;
                    lv.w += pv.w;
                }
                const float vals[4] = {lv.x, lv.y, lv.z, lv.w};
                const int e0 = q * 4;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const int e = e0 + c;
                    const float l = vals[c];
                    const float wt = sqrtf(l > 20.f ? l : log1pf(expf(l)));
                    const float sc = wt + __ldg(bptr + e);
                    float v = (sc == sc) ? sc : -1e30f;
                    float wv = wt;
                    int vi = e;
                    if constexpr (FUSED_K > 0) {
#pragma unroll
                        for (int s = 0; s < FUSED_K; ++s) {
                            const bool better = (v > ls[s]) || (v == ls[s] && vi < li[s]);
                            if (better) {
                                const float ts = ls[s], tw = lw[s];
                                const int ti = li[s];
                                ls[s] = v;
                                lw[s] = wv;
                                li[s] = vi;
                                v = ts;
                                wv = tw;
                                vi = ti;
                            }
                        }
                    } else {
                        for (int s = 0; s < k_lim; ++s) {
                            const bool better = (v > ls[s]) || (v == ls[s] && vi < li[s]);
                            if (better) {
                                const float ts = ls[s], tw = lw[s];
                                const int ti = li[s];
                                ls[s] = v;
                                lw[s] = wv;
                                li[s] = vi;
                                v = ts;
                                wv = tw;
                                vi = ti;
                            }
                        }
                    }
                }
            }

            for (int s = 0; s < k_lim; ++s) {
                float bv = ls[0];
                float bw = lw[0];
                int bi = li[0];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                    const float ow = __shfl_xor_sync(0xffffffffu, bw, o);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bw = ow;
                        bi = oi;
                    }
                }
                if (lane == 0) {
                    sm_seli[s] = bi;
                    sm_selw[s] = bw;
                }
                if (li[0] == bi) {
                    if constexpr (FUSED_K > 0) {
#pragma unroll
                        for (int r = 0; r < FUSED_K - 1; ++r) {
                            ls[r] = ls[r + 1];
                            lw[r] = lw[r + 1];
                            li[r] = li[r + 1];
                        }
                        ls[FUSED_K - 1] = -INFINITY;
                        lw[FUSED_K - 1] = 0.f;
                        li[FUSED_K - 1] = INT_MAX;
                    } else {
                        for (int r = 0; r < k_lim - 1; ++r) {
                            ls[r] = ls[r + 1];
                            lw[r] = lw[r + 1];
                            li[r] = li[r + 1];
                        }
                        ls[k_lim - 1] = -INFINITY;
                        lw[k_lim - 1] = 0.f;
                        li[k_lim - 1] = INT_MAX;
                    }
                }
            }
            if (lane == 0) {
                float sum = 0.f;
                for (int s = 0; s < k_lim; ++s) sum += sm_selw[s];
                const float f = t.scale / (sum > 0.f ? sum : 1.f);
                for (int s = 0; s < k_lim; ++s) {
                    t.out_w[m * k_lim + s] = sm_selw[s] * f;
                    t.out_ids[m * k_lim + s] = sm_seli[s];
                }
            }
        }
        __syncthreads();
        if (tid == 0) *t.counter = 0u;
        griddep_launch();
    }
}

template <int M_ROWS, int FUSED_K, bool SPLIT_K, typename OT, bool SPLIT_RAW = false>
cudaError_t launch_bf16_mma(const __nv_bfloat16* x, const __nv_bfloat16* w, OT* out, int M, int K, int N, int k_splits,
                            float* split_ws, int* split_ctr, const RouterTopKArgs& t, cudaStream_t stream) {
    constexpr bool FUSED_TOPK = (FUSED_K != 0);
    constexpr size_t tile_b = static_cast<size_t>(2) * (8 + M_ROWS) * 132 * sizeof(uint32_t);
    constexpr size_t red_b = static_cast<size_t>(8) * M_ROWS * 8 * sizeof(float);
    constexpr size_t smem = tile_b > red_b ? tile_b : red_b;
    const dim3 grid((N + 7) / 8, (M + M_ROWS - 1) / M_ROWS, (SPLIT_K || SPLIT_RAW || FUSED_TOPK) ? k_splits : 1);
    return launch_pdl(bf16_mma_gemm_kernel<M_ROWS, FUSED_K, SPLIT_K, OT, SPLIT_RAW>, grid, dim3(256), smem,
                      stream, x, w, out, M, K, N, split_ws, split_ctr, t);
}

// General BF16 GEMM fallback (exact FP32 FMA accumulation, NO TF32) for unaligned shapes / K % 32 != 0.
template <typename OT>
__global__ void __launch_bounds__(256) bf16_gemm_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    OT* __restrict__ out,
    int M,
    int K,
    int N) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = static_cast<int>(blockIdx.x) * 8 + warp;
    const int m0 = static_cast<int>(blockIdx.y) * 8;
    if (n >= N || m0 >= M) return;
    const int rm = (M - m0) < 8 ? (M - m0) : 8;

    const __nv_bfloat16* wrow = w + static_cast<size_t>(n) * K;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const bool vec8 = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(x) & 15) == 0) &&
                      ((reinterpret_cast<uintptr_t>(w) & 15) == 0);
    if (vec8) {
        const int K8 = K >> 3;
        const uint4* wv = reinterpret_cast<const uint4*>(wrow);
        for (int j = lane; j < K8; j += 32) {
            const uint4 wq = __ldcs(wv + j);
            for (int r = 0; r < rm; ++r) {
                const uint4 xq = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m0 + r) * K) + j);
                acc[r] += dot8_bf16(wq, xq);
            }
        }
    } else {
        for (int k = lane; k < K; k += 32) {
            const float wf = __bfloat162float(wrow[k]);
            for (int r = 0; r < rm; ++r) {
                acc[r] = fmaf(__bfloat162float(x[static_cast<size_t>(m0 + r) * K + k]), wf, acc[r]);
            }
        }
    }
    for (int r = 0; r < rm; ++r) {
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], o);
        if (lane == 0) {
            out[static_cast<size_t>(m0 + r) * N + n] = to_out<OT>(acc[r]);
        }
    }
}

// General DeepSeek-V4 top-k selection for prefill (`rows > 32`) or arbitrary `N` (1 warp per token row).
// Specializing `FIXED_K == 6` keeps `ls`/`lw`/`li` 100% in registers (zero local-memory spill!).
template <int FIXED_K>
__global__ void __launch_bounds__(256) dsv4_topk_general_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const int64_t* __restrict__ token_ids,
    int64_t sentinel_lo,
    float scale,
    int M,
    int N,
    int topk,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int m = static_cast<int>(blockIdx.x) * 8 + warp;
    if (m >= M) return;

    bool img = false;
    if (bias_vl != nullptr && token_ids != nullptr) {
        const int64_t id = token_ids[m];
        img = (id >= sentinel_lo && id < sentinel_lo + 5);
    }
    const float* bptr = img ? bias_vl : bias;
    const float* lrow = logits + static_cast<size_t>(m) * N;

    constexpr int ARR_K = (FIXED_K > 0) ? FIXED_K : R_MAXK;
    const int k_lim = (FIXED_K > 0) ? FIXED_K : topk;

    float ls[ARR_K];
    float lw[ARR_K];
    int li[ARR_K];
#pragma unroll
    for (int s = 0; s < ARR_K; ++s) {
        ls[s] = -INFINITY;
        lw[s] = 0.f;
        li[s] = INT_MAX;
    }

    for (int e = lane; e < N; e += 32) {
        const float l = lrow[e];
        const float wt = sqrtf(l > 20.f ? l : log1pf(expf(l)));
        const float sc = wt + __ldg(bptr + e);
        float v = (sc == sc) ? sc : -1e30f;
        float w = wt;
        int vi = e;
        if constexpr (FIXED_K > 0) {
#pragma unroll
            for (int s = 0; s < FIXED_K; ++s) {
                const bool better = (v > ls[s]) || (v == ls[s] && vi < li[s]);
                if (better) {
                    const float ts = ls[s], tw = lw[s];
                    const int ti = li[s];
                    ls[s] = v;
                    lw[s] = w;
                    li[s] = vi;
                    v = ts;
                    w = tw;
                    vi = ti;
                }
            }
        } else {
            for (int s = 0; s < k_lim; ++s) {
                const bool better = (v > ls[s]) || (v == ls[s] && vi < li[s]);
                if (better) {
                    const float ts = ls[s], tw = lw[s];
                    const int ti = li[s];
                    ls[s] = v;
                    lw[s] = w;
                    li[s] = vi;
                    v = ts;
                    w = tw;
                    vi = ti;
                }
            }
        }
    }

    __shared__ float sm_selw[8][R_MAXK];
    __shared__ int sm_seli[8][R_MAXK];
    for (int s = 0; s < k_lim; ++s) {
        float bv = ls[0];
        float bw = lw[0];
        int bi = li[0];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const float ow = __shfl_xor_sync(0xffffffffu, bw, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bw = ow;
                bi = oi;
            }
        }
        if (lane == 0) {
            sm_seli[warp][s] = bi;
            sm_selw[warp][s] = bw;
        }
        if (li[0] == bi) {
            if constexpr (FIXED_K > 0) {
#pragma unroll
                for (int r = 0; r < FIXED_K - 1; ++r) {
                    ls[r] = ls[r + 1];
                    lw[r] = lw[r + 1];
                    li[r] = li[r + 1];
                }
                ls[FIXED_K - 1] = -INFINITY;
                lw[FIXED_K - 1] = 0.f;
                li[FIXED_K - 1] = INT_MAX;
            } else {
                for (int r = 0; r < k_lim - 1; ++r) {
                    ls[r] = ls[r + 1];
                    lw[r] = lw[r + 1];
                    li[r] = li[r + 1];
                }
                ls[k_lim - 1] = -INFINITY;
                lw[k_lim - 1] = 0.f;
                li[k_lim - 1] = INT_MAX;
            }
        }
    }

    if (lane == 0) {
        float sum = 0.f;
        for (int s = 0; s < k_lim; ++s) sum += sm_selw[warp][s];
        const float f = scale / (sum > 0.f ? sum : 1.f);
        for (int s = 0; s < k_lim; ++s) {
            out_ids[static_cast<size_t>(m) * k_lim + s] = sm_seli[warp][s];
            out_weights[static_cast<size_t>(m) * k_lim + s] = sm_selw[warp][s] * f;
        }
    }
}

// -----------------------------------------------------------------------------
// High-BW `N_TILE = 32` BF16 Tensor Core GEMM (`mma16816_bf16`, NO TF32) +
// Parallel Multi-CTA `dsv4_topk_split_kernel` (`1` CTA/row across `M` SMs):
// - `N_TILE = 32` cuts `x` L2/SMEM traffic by 4x vs `N_TILE = 8` on `[384, 5120]` router
//   (`12` N-blocks x `k_splits = 8` = `96` CTAs = exact `2 CTAs/SM`, `5` equal `K=128` steps/CTA)
//   and `[512, 5120]` compressor (`16` N-blocks x `k_splits = 6` = `96` CTAs).
// - `STAGES = 3` (`M_ROWS in {8, 16, 24}`) / `STAGES = 2` (`M_ROWS = 32`) 16B `cp.async` pipeline
//   (`cp_async16_evict_first` on read-once weights, `cp_async16_ca` on activations) with PDL
//   `W[0]` prefetch BEFORE `griddep_wait()` -> zero register detour, zero L2 weight pollution!
// - `MODE`: `0` = direct store to `out`; `1` = split-K atomic reduce into `out`;
//   `2` = router raw FP32 partial write to `split_ws` -> PDL-chained `dsv4_topk_split_kernel`.

std::atomic<int> g_ops_sm_count{48};

template <int M_ROWS, int MODE, typename OT>
__global__ void __launch_bounds__(256, 2) bf16_mma_nt32_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    OT* __restrict__ out,
    int M,
    int K,
    int N,
    float* __restrict__ split_ws,
    int* __restrict__ split_ctr) {
    constexpr int N_TILE = 32;
    constexpr int STAGES = (M_ROWS <= 24) ? 3 : 2;
    constexpr int M_TILES = (M_ROWS + 15) / 16;
    constexpr bool HALF_LAST = ((M_ROWS % 16) == 8);
    constexpr int STRIDE_U32 = 68;  // 64 u32 (128 BF16 = 256 B) + 4 pad (16 B) -> 16B aligned, 0 bank conflicts

    union Smem {
        struct {
            uint32_t sw[STAGES][N_TILE * STRIDE_U32];
            uint32_t sx[STAGES][M_ROWS * STRIDE_U32];
        } pipe;
        float red[2 * 4 * M_ROWS * 8];  // [kw=2][nw=4][M_ROWS][8]
        bool last;
    };
    __shared__ __align__(16) Smem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gq = lane >> 2;  // 0..7
    const int tq = lane & 3;   // 0..3

    const int n0 = static_cast<int>(blockIdx.x) * N_TILE;
    const int m0 = static_cast<int>(blockIdx.y) * M_ROWS;
    if (n0 >= N || m0 >= M) return;

    const int ks = (MODE != 0) ? static_cast<int>(blockIdx.z) : 0;
    const int k_splits = (MODE != 0) ? static_cast<int>(gridDim.z) : 1;
    const int K8 = K >> 3;
    const int K128 = (K + 127) >> 7;
    const int kb_lo = (MODE != 0) ? ((K128 * ks) / k_splits) : 0;
    const int kb_hi = (MODE != 0) ? ((K128 * (ks + 1)) / k_splits) : K128;
    const int n_steps = kb_hi - kb_lo;

    // 256 threads -> 16 threads/row x 16 B = full 256 B contiguous row burst, 2 rows/thread (`32` rows/stage).
    const int w_r0 = tid >> 4;   // 0..15
    const int w_c8 = tid & 15;   // 0..15
    const int n_row0 = n0 + w_r0;
    const int n_row1 = n0 + w_r0 + 16;
    const bool w_ok0 = (n_row0 < N);
    const bool w_ok1 = (n_row1 < N);
    const uint4* w_u4_0 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(w_ok0 ? n_row0 : (N - 1)) * K);
    const uint4* w_u4_1 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(w_ok1 ? n_row1 : (N - 1)) * K);
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    const uint64_t pol = weight_evict_first_policy();

    auto issue_w_stage = [&](int st, int kb) {
        const int col8 = kb * 16 + w_c8;
        uint4* dst0 = reinterpret_cast<uint4*>(sm.pipe.sw[st] + w_r0 * STRIDE_U32 + w_c8 * 4);
        if (w_ok0 && col8 < K8) {
            cp_async16_evict_first(smem_u32(dst0), w_u4_0 + col8, pol);
        } else {
            *dst0 = make_uint4(0, 0, 0, 0);
        }
        uint4* dst1 = reinterpret_cast<uint4*>(sm.pipe.sw[st] + (w_r0 + 16) * STRIDE_U32 + w_c8 * 4);
        if (w_ok1 && col8 < K8) {
            cp_async16_evict_first(smem_u32(dst1), w_u4_1 + col8, pol);
        } else {
            *dst1 = make_uint4(0, 0, 0, 0);
        }
    };

    auto issue_x_stage = [&](int st, int kb) {
#pragma unroll
        for (int i = tid; i < M_ROWS * 16; i += 256) {
            const int r = i >> 4;
            const int c8 = i & 15;
            const int gr = m0 + r;
            const int col8 = kb * 16 + c8;
            uint4* dst = reinterpret_cast<uint4*>(sm.pipe.sx[st] + r * STRIDE_U32 + c8 * 4);
            if (gr < M && col8 < K8) {
                cp_async16_ca(smem_u32(dst), x_u4 + static_cast<size_t>(gr) * K8 + col8);
            } else {
                *dst = make_uint4(0, 0, 0, 0);
            }
        }
    };

    // Prefetch static W[kb_lo] BEFORE `griddep_wait()` for PDL overlap.
    if (n_steps > 0) {
        issue_w_stage(0, kb_lo);
        cp_async_commit();
    }
    griddep_wait();

    float acc[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt][0] = 0.f;
        acc[mt][1] = 0.f;
        acc[mt][2] = 0.f;
        acc[mt][3] = 0.f;
    }

    const int nw = warp & 3;   // 0..3 -> 8 output cols each (32 total)
    const int kw = warp >> 2;  // 0..1 -> 64 K elements each (128 total)

    auto run_mma_stage = [&](int cur) {
        const uint32_t* sm_w = sm.pipe.sw[cur];
        const uint32_t* sm_x = sm.pipe.sx[cur];
        const int base_u32 = kw * 32;
#pragma unroll
        for (int k_sub = 0; k_sub < 4; ++k_sub) {
            const int u32_off = base_u32 + k_sub * 8;
            const uint32_t* sw_r = sm_w + (nw * 8 + gq) * STRIDE_U32 + u32_off;
            const uint32_t b[2] = {sw_r[tq], sw_r[4 + tq]};
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint32_t* sx0 = sm_x + (mt * 16 + gq) * STRIDE_U32 + u32_off;
                if (HALF_LAST && mt == M_TILES - 1) {
                    const uint32_t a[4] = {sx0[tq], 0u, sx0[4 + tq], 0u};
                    mma16816_bf16(acc[mt], a, b);
                } else {
                    const uint32_t* sx1 = sm_x + (mt * 16 + gq + 8) * STRIDE_U32 + u32_off;
                    const uint32_t a[4] = {sx0[tq], sx1[tq], sx0[4 + tq], sx1[4 + tq]};
                    mma16816_bf16(acc[mt], a, b);
                }
            }
        }
    };

    if (n_steps > 0) {
        issue_x_stage(0, kb_lo);
        cp_async_commit();
        if constexpr (STAGES == 3) {
            if (n_steps > 1) {
                issue_w_stage(1, kb_lo + 1);
                issue_x_stage(1, kb_lo + 1);
                cp_async_commit();
                cp_async_wait<1>();  // Stage 0 ready while stage 1 stays in flight!
            } else {
                cp_async_wait<0>();
            }
            __syncthreads();

            for (int step = 0; step < n_steps; ++step) {
                const int cur = step % 3;
                if (step + 2 < n_steps) {
                    const int pre_st = (step + 2) % 3;
                    issue_w_stage(pre_st, kb_lo + step + 2);
                    issue_x_stage(pre_st, kb_lo + step + 2);
                    cp_async_commit();
                }
                run_mma_stage(cur);
                if (step + 1 < n_steps) {
                    if (step + 2 < n_steps) {
                        cp_async_wait<1>();
                    } else {
                        cp_async_wait<0>();
                    }
                    __syncthreads();
                }
            }
        } else {
            cp_async_wait<0>();
            __syncthreads();

            for (int step = 0; step < n_steps; ++step) {
                const int cur = step & 1;
                if (step + 1 < n_steps) {
                    const int nxt = cur ^ 1;
                    issue_w_stage(nxt, kb_lo + step + 1);
                    issue_x_stage(nxt, kb_lo + step + 1);
                    cp_async_commit();
                }
                run_mma_stage(cur);
                if (step + 1 < n_steps) {
                    cp_async_wait<0>();
                    __syncthreads();
                }
            }
        }
    }

    // Intra-CTA 2-K-warp reduction into `sm.red[2][4][M_ROWS][8]`.
    __syncthreads();
    float* red_w = sm.red + (kw * 4 + nw) * (M_ROWS * 8);
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int r0 = mt * 16 + gq;
        const int c0 = 2 * tq;
        red_w[r0 * 8 + c0] = acc[mt][0];
        red_w[r0 * 8 + c0 + 1] = acc[mt][1];
        if (!(HALF_LAST && mt == M_TILES - 1)) {
            const int r1 = r0 + 8;
            red_w[r1 * 8 + c0] = acc[mt][2];
            red_w[r1 * 8 + c0 + 1] = acc[mt][3];
        }
    }
    __syncthreads();

    for (int idx = tid; idx < M_ROWS * N_TILE; idx += 256) {
        const int r = idx >> 5;
        const int c = idx & 31;
        const int gr = m0 + r;
        const int gc = n0 + c;
        if (gr >= M || gc >= N) continue;
        const int n_w = c >> 3;
        const int lc = c & 7;
        const float sum = sm.red[(0 * 4 + n_w) * (M_ROWS * 8) + r * 8 + lc] +
                          sm.red[(1 * 4 + n_w) * (M_ROWS * 8) + r * 8 + lc];
        if constexpr (MODE != 0) {
            split_ws[(static_cast<size_t>(ks) * M + gr) * N + gc] = sum;
        } else {
            out[static_cast<size_t>(gr) * N + gc] = to_out<OT>(sum);
        }
    }

    if constexpr (MODE != 1) {
        griddep_launch();
    } else {
        // MODE == 1 (`bf16_row_gemv` split-K): per-(m_block, n_block) atomic last-arriver reduction.
        __threadfence();
        __syncthreads();
        const int ctr_idx = static_cast<int>(blockIdx.y) * static_cast<int>(gridDim.x) + static_cast<int>(blockIdx.x);
        if (tid == 0) {
            sm.last = (atomicAdd(&split_ctr[ctr_idx], 1) == k_splits - 1);
        }
        __syncthreads();
        if (!sm.last) return;
        __threadfence();

        for (int idx = tid; idx < M_ROWS * N_TILE; idx += 256) {
            const int r = idx >> 5;
            const int c = idx & 31;
            const int gr = m0 + r;
            const int gc = n0 + c;
            if (gr >= M || gc >= N) continue;
            float tot = 0.f;
            for (int q = 0; q < k_splits; ++q) {
                tot += __ldcg(split_ws + (static_cast<size_t>(q) * M + gr) * N + gc);
            }
            out[static_cast<size_t>(gr) * N + gc] = to_out<OT>(tot);
        }
        __syncthreads();
        if (tid == 0) split_ctr[ctr_idx] = 0;
        griddep_launch();
    }
}

template <int M_ROWS, int MODE, typename OT>
cudaError_t launch_bf16_mma_nt32(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    OT* out,
    int M,
    int K,
    int N,
    int k_splits,
    float* split_ws,
    int* split_ctr,
    cudaStream_t s) {
    const dim3 grid((N + 31) / 32, (M + M_ROWS - 1) / M_ROWS, (MODE != 0) ? k_splits : 1);
    return launch_pdl(bf16_mma_nt32_kernel<M_ROWS, MODE, OT>, grid, dim3(256), 0, s, x, w, out, M, K, N, split_ws,
                      split_ctr);
}

// Parallel multi-CTA DeepSeek-V4 split-K router top-k (`1` CTA per token row across `M` SMs, 128 threads):
// - Eliminates the 1-CTA serial last-arriver bottleneck (47/48 SMs idle in `bf16_mma_gemm_kernel<FUSED_TOPK>`)
// - Deterministic `0..k_splits-1` FP32 sum from L2-hot `split_ws` + exact `sqrtsoftplus` +
//   `bias`/`bias_vl` + `NaN->-1e30` + lowest-index tie-break + `renorm * scale`.
template <int FIXED_K>
__global__ void __launch_bounds__(128) dsv4_topk_split_kernel(
    const float* __restrict__ split_ws,
    const float* __restrict__ bias,
    const float* __restrict__ bias_vl,
    const int64_t* __restrict__ token_ids,
    int64_t sentinel_lo,
    float scale,
    int M,
    int N,
    int k_splits,
    int topk,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights) {
    const int m = static_cast<int>(blockIdx.x);
    if (m >= M) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Prefetch static `token_ids` and `bias`/`bias_vl` BEFORE `griddep_wait()` to overlap
    // with the tail of `bf16_mma_nt32_kernel`.
    bool img = false;
    if (bias_vl != nullptr && token_ids != nullptr) {
        const int64_t id = token_ids[m];
        img = (id >= sentinel_lo && id < sentinel_lo + 5);
    }
    const float* bptr = img ? bias_vl : bias;
    // Scalar prefetch (zero local array indexing -> 0 B stack frame on sm_121a).
    const float lb0 = (tid < N) ? __ldg(bptr + tid) : 0.f;
    const float lb1 = (tid + 128 < N) ? __ldg(bptr + tid + 128) : 0.f;
    const float lb2 = (tid + 256 < N) ? __ldg(bptr + tid + 256) : 0.f;
    const float lb3 = (tid + 384 < N) ? __ldg(bptr + tid + 384) : 0.f;

    griddep_wait();
    griddep_launch();

    constexpr int ARR_K = (FIXED_K > 0) ? FIXED_K : R_MAXK;
    const int k_lim = (FIXED_K > 0) ? FIXED_K : topk;

    float ls[ARR_K];
    float lw[ARR_K];
    int li[ARR_K];
#pragma unroll
    for (int s = 0; s < ARR_K; ++s) {
        ls[s] = -INFINITY;
        lw[s] = 0.f;
        li[s] = INT_MAX;
    }

    const size_t split_stride = static_cast<size_t>(M) * static_cast<size_t>(N);
    const size_t row_off = static_cast<size_t>(m) * static_cast<size_t>(N);
    for (int it = 0, e = tid; e < N; ++it, e += 128) {
        float l = split_ws[row_off + e];
        for (int sp = 1; sp < k_splits; ++sp) {
            l += split_ws[static_cast<size_t>(sp) * split_stride + row_off + e];
        }
        const float wt = sqrtf(l > 20.f ? l : log1pf(expf(l)));
        const float b = (it == 0) ? lb0 : ((it == 1) ? lb1 : ((it == 2) ? lb2 : ((it == 3) ? lb3 : __ldg(bptr + e))));
        const float sc = wt + b;
        float v = (sc == sc) ? sc : -1e30f;
        float w = wt;
        int vi = e;
        if constexpr (FIXED_K > 0) {
#pragma unroll
            for (int s = 0; s < FIXED_K; ++s) {
                const bool better = (v > ls[s]) || (v == ls[s] && vi < li[s]);
                if (better) {
                    const float ts = ls[s], tw = lw[s];
                    const int ti = li[s];
                    ls[s] = v;
                    lw[s] = w;
                    li[s] = vi;
                    v = ts;
                    w = tw;
                    vi = ti;
                }
            }
        } else {
            for (int s = 0; s < k_lim; ++s) {
                const bool better = (v > ls[s]) || (v == ls[s] && vi < li[s]);
                if (better) {
                    const float ts = ls[s], tw = lw[s];
                    const int ti = li[s];
                    ls[s] = v;
                    lw[s] = w;
                    li[s] = vi;
                    v = ts;
                    w = tw;
                    vi = ti;
                }
            }
        }
    }

    __shared__ float sm_vs[4][R_MAXK];
    __shared__ float sm_ws[4][R_MAXK];
    __shared__ int sm_is[4][R_MAXK];
    __shared__ float sm_out_w[R_MAXK];
    __shared__ int sm_out_i[R_MAXK];

    // Stage 1: Each of the 4 warps extracts its exact top-`k_lim` into shared memory.
    for (int s = 0; s < k_lim; ++s) {
        float bv = ls[0];
        float bw = lw[0];
        int bi = li[0];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const float ow = __shfl_xor_sync(0xffffffffu, bw, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bw = ow;
                bi = oi;
            }
        }
        if (lane == 0) {
            sm_vs[warp][s] = bv;
            sm_ws[warp][s] = bw;
            sm_is[warp][s] = bi;
        }
        if (li[0] == bi && bi != INT_MAX) {
            if constexpr (FIXED_K > 0) {
#pragma unroll
                for (int r = 0; r < FIXED_K - 1; ++r) {
                    ls[r] = ls[r + 1];
                    lw[r] = lw[r + 1];
                    li[r] = li[r + 1];
                }
                ls[FIXED_K - 1] = -INFINITY;
                lw[FIXED_K - 1] = 0.f;
                li[FIXED_K - 1] = INT_MAX;
            } else {
                for (int r = 0; r < k_lim - 1; ++r) {
                    ls[r] = ls[r + 1];
                    lw[r] = lw[r + 1];
                    li[r] = li[r + 1];
                }
                ls[k_lim - 1] = -INFINITY;
                lw[k_lim - 1] = 0.f;
                li[k_lim - 1] = INT_MAX;
            }
        }
    }
    __syncthreads();

    // Stage 2: Warp 0 merges the `4 * k_lim` (<= 64) warp winners into the exact row top-`k_lim`.
    if (warp == 0) {
        const int n_cand = 4 * k_lim;
        float cv0 = -INFINITY, cw0 = 0.f;
        int ci0 = INT_MAX;
        float cv1 = -INFINITY, cw1 = 0.f;
        int ci1 = INT_MAX;
        if (lane < n_cand) {
            const int w_src = lane / k_lim;
            const int s_src = lane - w_src * k_lim;
            cv0 = sm_vs[w_src][s_src];
            cw0 = sm_ws[w_src][s_src];
            ci0 = sm_is[w_src][s_src];
        }
        if (lane + 32 < n_cand) {
            const int idx1 = lane + 32;
            const int w_src = idx1 / k_lim;
            const int s_src = idx1 - w_src * k_lim;
            cv1 = sm_vs[w_src][s_src];
            cw1 = sm_ws[w_src][s_src];
            ci1 = sm_is[w_src][s_src];
        }
        if (cv1 > cv0 || (cv1 == cv0 && ci1 < ci0)) {
            const float tv = cv0, tw = cw0;
            const int ti = ci0;
            cv0 = cv1;
            cw0 = cw1;
            ci0 = ci1;
            cv1 = tv;
            cw1 = tw;
            ci1 = ti;
        }

        for (int s = 0; s < k_lim; ++s) {
            float bv = cv0;
            float bw = cw0;
            int bi = ci0;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const float ow = __shfl_xor_sync(0xffffffffu, bw, o);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bw = ow;
                    bi = oi;
                }
            }
            if (lane == 0) {
                sm_out_i[s] = bi;
                sm_out_w[s] = bw;
            }
            if (ci0 == bi && bi != INT_MAX) {
                cv0 = cv1;
                cw0 = cw1;
                ci0 = ci1;
                cv1 = -INFINITY;
                cw1 = 0.f;
                ci1 = INT_MAX;
            }
        }
        if (lane == 0) {
            float sum = 0.f;
            for (int s = 0; s < k_lim; ++s) sum += sm_out_w[s];
            const float f = scale / (sum > 0.f ? sum : 1.f);
            for (int s = 0; s < k_lim; ++s) {
                out_ids[static_cast<size_t>(m) * k_lim + s] = sm_out_i[s];
                out_weights[static_cast<size_t>(m) * k_lim + s] = sm_out_w[s] * f;
            }
        }
    }
}

// =============================================================================
// 2. Native `sm_121a` MXFP8 GEMV & Batched BMM (`F8_E4M3` + `F8_E8M0` block-32)

__device__ __forceinline__ float decode_e8m0(uint8_t e) {
    if (e == 0u) return __uint_as_float(0x00400000u);  // 2^-127 subnormal
    if (e == 255u) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ void unpack_e4m3x4(uint32_t packed, float (&out)[4]) {
    const __nv_fp8x2_storage_t lo = static_cast<__nv_fp8x2_storage_t>(packed & 0xffffu);
    const __nv_fp8x2_storage_t hi = static_cast<__nv_fp8x2_storage_t>(packed >> 16);
    const float2 f0 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(lo, __NV_E4M3)));
    const float2 f1 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(hi, __NV_E4M3)));
    out[0] = f0.x;
    out[1] = f0.y;
    out[2] = f1.x;
    out[3] = f1.y;
}

// Exact lossless E4M3 (3 mantissa bits) -> BF16 (7 mantissa bits); UE8M0 block scale is applied
// once per 32-element MXFP8 block after MMA (`fmaf(blk, sc, acc)`), avoiding 32 per-weight multiplies.
__device__ __forceinline__ uint32_t unpack_e4m3x2_bf2(uint16_t fp8x2) {
    const float2 f = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(fp8x2, __NV_E4M3)));
    const __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&b);
}

// Fast 1-row streaming GEMV (saturates ~225-240 GB/s on GB10 via 256B `ld_stream_u2` bursts) + unaligned fallback.
template <int RM_MAX>
__global__ void __launch_bounds__(256) mxfp8_bmm_kernel(
    const __nv_bfloat16* __restrict__ x,
    int x_row_stride,
    int x_grp_stride,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out,
    int out_row_stride,
    int out_grp_stride,
    int M,
    int K,
    int N,
    int scale_row_block) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = static_cast<int>(blockIdx.x) * 8 + warp;
    const int m0 = static_cast<int>(blockIdx.y) * RM_MAX;
    const int g = static_cast<int>(blockIdx.z);
    if (n >= N || m0 >= M) return;
    const int rm = (M - m0) < RM_MAX ? (M - m0) : RM_MAX;

    const int k_blocks = K >> 5;
    const size_t w_row_idx = static_cast<size_t>(g) * N + n;
    const size_t scale_row =
        (scale_row_block == 32) ? (w_row_idx >> 5) : (w_row_idx / static_cast<size_t>(scale_row_block));
    const uint8_t* srow = w_scale + scale_row * k_blocks;

    float acc[RM_MAX];
#pragma unroll
    for (int r = 0; r < RM_MAX; ++r) acc[r] = 0.f;

    const bool vec8 = ((reinterpret_cast<uintptr_t>(w_fp8) & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x) & 15) == 0) && ((x_row_stride & 7) == 0) &&
                      ((x_grp_stride & 7) == 0);
    if (vec8) {
        const uint2* w64 = reinterpret_cast<const uint2*>(w_fp8 + w_row_idx * K);
        const int K8 = K >> 3;
        for (int j = lane; j < K8; j += 32) {
            const uint2 wp = ld_stream_u2(w64 + j);
            const float sc = decode_e8m0(__ldg(srow + (j >> 2)));
            float wv0[4], wv1[4];
            unpack_e4m3x4(wp.x, wv0);
            unpack_e4m3x4(wp.y, wv1);
            wv0[0] *= sc;
            wv0[1] *= sc;
            wv0[2] *= sc;
            wv0[3] *= sc;
            wv1[0] *= sc;
            wv1[1] *= sc;
            wv1[2] *= sc;
            wv1[3] *= sc;

#pragma unroll
            for (int r = 0; r < RM_MAX; ++r) {
                if (r >= rm) break;
                const __nv_bfloat16* xr =
                    x + static_cast<size_t>(m0 + r) * x_row_stride + static_cast<size_t>(g) * x_grp_stride;
                const uint4 xp = __ldg(reinterpret_cast<const uint4*>(xr) + j);
                const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xp);
                const float2 x01 = __bfloat1622float2(xb[0]);
                const float2 x23 = __bfloat1622float2(xb[1]);
                const float2 x45 = __bfloat1622float2(xb[2]);
                const float2 x67 = __bfloat1622float2(xb[3]);
                acc[r] = fmaf(x01.x, wv0[0], acc[r]);
                acc[r] = fmaf(x01.y, wv0[1], acc[r]);
                acc[r] = fmaf(x23.x, wv0[2], acc[r]);
                acc[r] = fmaf(x23.y, wv0[3], acc[r]);
                acc[r] = fmaf(x45.x, wv1[0], acc[r]);
                acc[r] = fmaf(x45.y, wv1[1], acc[r]);
                acc[r] = fmaf(x67.x, wv1[2], acc[r]);
                acc[r] = fmaf(x67.y, wv1[3], acc[r]);
            }
        }
    } else {
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_fp8 + w_row_idx * K);
        const int K4 = K >> 2;
        for (int j = lane; j < K4; j += 32) {
            const uint32_t wp = __ldcs(w32 + j);
            const float sc = decode_e8m0(__ldg(srow + (j >> 3)));
            float wv[4];
            unpack_e4m3x4(wp, wv);
            wv[0] *= sc;
            wv[1] *= sc;
            wv[2] *= sc;
            wv[3] *= sc;

#pragma unroll
            for (int r = 0; r < RM_MAX; ++r) {
                if (r >= rm) break;
                const __nv_bfloat16* xr =
                    x + static_cast<size_t>(m0 + r) * x_row_stride + static_cast<size_t>(g) * x_grp_stride;
                const uint2 xp = __ldg(reinterpret_cast<const uint2*>(xr) + j);
                const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xp.x));
                const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xp.y));
                acc[r] = fmaf(x01.x, wv[0], acc[r]);
                acc[r] = fmaf(x01.y, wv[1], acc[r]);
                acc[r] = fmaf(x23.x, wv[2], acc[r]);
                acc[r] = fmaf(x23.y, wv[3], acc[r]);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RM_MAX; ++r) {
        if (r >= rm) break;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) acc[r] += __shfl_xor_sync(0xffffffffu, acc[r], o);
        if (lane == 0) {
            out[static_cast<size_t>(m0 + r) * out_row_stride + static_cast<size_t>(g) * out_grp_stride + n] =
                __float2bfloat16_rn(acc[r]);
        }
    }
}

// Double-buffered pipelined Tensor Core `mma16816_bf16` MXFP8 GEMM/BMM for `rows >= 2`:
// - `N_TILE = 16` (2x more CTAs on `idx.wq_b` / `mtp.wo_a` / `mtp.main_proj`!), `K_STEP = 256` (`8` MXFP8 blocks)
// - Each warp loads 2 rows of `W` using 256-byte contiguous `ld_stream_u2` bursts (2x wider bursts, 2x fewer syncs!)
// - 2-stage double-buffered SMEM (`sw_fp8[2]`, `sc_sm[2]`, `sx[2]`): 1 `__syncthreads()` per 256-K step,
//   overlapping next-stage weight DRAM bursts with current-stage MMA (`2` N-warps x `4` K-warps).
// - `M_ROWS in {8, 16, 32}` (`M_ROWS=8` halves `sx` SMEM & A-loads for decode `rows=2..8`!).
template <int M_ROWS>
__global__ void __launch_bounds__(256) mxfp8_bmm_mma_kernel(
    const __nv_bfloat16* __restrict__ x,
    int x_row_stride,
    int x_grp_stride,
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out,
    int out_row_stride,
    int out_grp_stride,
    int M,
    int K,
    int N,
    int scale_row_block) {
    constexpr int M_TILES = (M_ROWS + 15) / 16;
    constexpr bool HALF_M = (M_ROWS == 8);
    constexpr int SX_STRIDE = 132;  // 128 u32 (256 bf16) + 4 pad -> 16B aligned, 0 bank conflicts
    constexpr int SW_STRIDE = 68;   // 64 u32 (256 fp8 bytes) + 4 pad

    union Smem {
        struct {
            uint32_t sw_fp8[2][16][SW_STRIDE];
            float sc_sm[2][16][8];
            uint32_t sx[2][M_ROWS * SX_STRIDE];
        } pipe;
        float red[4 * 2 * M_ROWS * 8];  // [kw=4][nw=2][M_ROWS][8]
    };
    __shared__ __align__(16) Smem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gq = lane >> 2;  // 0..7
    const int tq = lane & 3;   // 0..3

    const int n0 = static_cast<int>(blockIdx.x) * 16;
    const int m0 = static_cast<int>(blockIdx.y) * M_ROWS;
    const int g = static_cast<int>(blockIdx.z);
    if (n0 >= N || m0 >= M) return;

    const int k_blocks = K >> 5;
    const int K8 = K >> 3;
    const int k256_total = (K + 255) >> 8;
    const int x_row_stride_u4 = x_row_stride >> 3;
    const int x_grp_stride_u4 = x_grp_stride >> 3;
    const uint4* x_g_u4 = reinterpret_cast<const uint4*>(x) + static_cast<size_t>(g) * x_grp_stride_u4;

    const uint2* w_rows[2];
    const uint8_t* s_rows[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int r_loc = warp * 2 + i;
        const int n_col = (n0 + r_loc < N) ? (n0 + r_loc) : (N - 1);
        const size_t w_row_idx = static_cast<size_t>(g) * N + n_col;
        w_rows[i] = reinterpret_cast<const uint2*>(w_fp8 + w_row_idx * K);
        const size_t scale_row =
            (scale_row_block == 32) ? (w_row_idx >> 5) : (w_row_idx / static_cast<size_t>(scale_row_block));
        s_rows[i] = w_scale + scale_row * k_blocks;
    }

    float acc[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt][0] = 0.f;
        acc[mt][1] = 0.f;
        acc[mt][2] = 0.f;
        acc[mt][3] = 0.f;
    }

    const int nw = warp & 1;   // 0..1 -> 8 output rows each (16 total)
    const int kw = warp >> 1;  // 0..3 -> 2 MXFP8 blocks (64 K elements each = 256 total)

    auto load_sx_sc_stage = [&](int st, int kb) {
        if (lane < 8) {
            const int b_abs = kb * 8 + lane;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int r_loc = warp * 2 + i;
                sm.pipe.sc_sm[st][r_loc][lane] = (b_abs < k_blocks) ? decode_e8m0(__ldg(s_rows[i] + b_abs)) : 0.f;
            }
        }
#pragma unroll
        for (int i = tid; i < M_ROWS * 32; i += 256) {
            const int r = i >> 5;
            const int c = i & 31;
            const int gr = m0 + r;
            const int col8 = kb * 32 + c;
            const uint4 xv =
                (gr < M && col8 < K8)
                    ? __ldg(x_g_u4 + static_cast<size_t>(gr) * x_row_stride_u4 + col8)
                    : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(sm.pipe.sx[st] + r * SX_STRIDE + c * 4) = xv;
        }
    };

    griddep_wait();

    if (k256_total > 0) {
        // Prologue: fill stage 0
        const uint2 wp0_0 = (lane < K8) ? ld_stream_u2(w_rows[0] + lane) : make_uint2(0, 0);
        const uint2 wp1_0 = (lane < K8) ? ld_stream_u2(w_rows[1] + lane) : make_uint2(0, 0);
        *reinterpret_cast<uint2*>(sm.pipe.sw_fp8[0][warp * 2 + 0] + lane * 2) = wp0_0;
        *reinterpret_cast<uint2*>(sm.pipe.sw_fp8[0][warp * 2 + 1] + lane * 2) = wp1_0;
        load_sx_sc_stage(0, 0);
        __syncthreads();

        for (int kb = 0; kb < k256_total; ++kb) {
            const int cur = kb & 1;
            const int nxt = cur ^ 1;

            // Issue next stage's 256B weight bursts BEFORE current MMA so DRAM overlaps compute!
            uint2 wp0_nxt = make_uint2(0, 0);
            uint2 wp1_nxt = make_uint2(0, 0);
            if (kb + 1 < k256_total) {
                const int col8_nxt = (kb + 1) * 32 + lane;
                wp0_nxt = (col8_nxt < K8) ? ld_stream_u2(w_rows[0] + col8_nxt) : make_uint2(0, 0);
                wp1_nxt = (col8_nxt < K8) ? ld_stream_u2(w_rows[1] + col8_nxt) : make_uint2(0, 0);
            }

#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const int b_idx = kw * 2 + b;
                const uint8_t* rb = reinterpret_cast<const uint8_t*>(sm.pipe.sw_fp8[cur][nw * 8 + gq]) + b_idx * 32;
                const uint32_t b0[2] = {
                    unpack_e4m3x2_bf2(*reinterpret_cast<const uint16_t*>(rb + 2 * tq)),
                    unpack_e4m3x2_bf2(*reinterpret_cast<const uint16_t*>(rb + 8 + 2 * tq)),
                };
                const uint32_t b1[2] = {
                    unpack_e4m3x2_bf2(*reinterpret_cast<const uint16_t*>(rb + 16 + 2 * tq)),
                    unpack_e4m3x2_bf2(*reinterpret_cast<const uint16_t*>(rb + 24 + 2 * tq)),
                };
                const float sc0 = sm.pipe.sc_sm[cur][nw * 8 + 2 * tq][b_idx];
                const float sc1 = sm.pipe.sc_sm[cur][nw * 8 + 2 * tq + 1][b_idx];
                const int x_off = b_idx * 16;

#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const uint32_t* sx0 = sm.pipe.sx[cur] + (mt * 16 + gq) * SX_STRIDE + x_off;
                    float blk[4] = {0.f, 0.f, 0.f, 0.f};
                    if constexpr (HALF_M) {
                        const uint32_t a0[4] = {sx0[tq], 0u, sx0[4 + tq], 0u};
                        mma16816_bf16(blk, a0, b0);
                        const uint32_t a1[4] = {sx0[8 + tq], 0u, sx0[12 + tq], 0u};
                        mma16816_bf16(blk, a1, b1);
                        acc[mt][0] = fmaf(blk[0], sc0, acc[mt][0]);
                        acc[mt][1] = fmaf(blk[1], sc1, acc[mt][1]);
                    } else {
                        const uint32_t* sx1 = sm.pipe.sx[cur] + (mt * 16 + gq + 8) * SX_STRIDE + x_off;
                        const uint32_t a0[4] = {sx0[tq], sx1[tq], sx0[4 + tq], sx1[4 + tq]};
                        mma16816_bf16(blk, a0, b0);
                        const uint32_t a1[4] = {sx0[8 + tq], sx1[8 + tq], sx0[12 + tq], sx1[12 + tq]};
                        mma16816_bf16(blk, a1, b1);
                        acc[mt][0] = fmaf(blk[0], sc0, acc[mt][0]);
                        acc[mt][1] = fmaf(blk[1], sc1, acc[mt][1]);
                        acc[mt][2] = fmaf(blk[2], sc0, acc[mt][2]);
                        acc[mt][3] = fmaf(blk[3], sc1, acc[mt][3]);
                    }
                }
            }

            if (kb + 1 < k256_total) {
                *reinterpret_cast<uint2*>(sm.pipe.sw_fp8[nxt][warp * 2 + 0] + lane * 2) = wp0_nxt;
                *reinterpret_cast<uint2*>(sm.pipe.sw_fp8[nxt][warp * 2 + 1] + lane * 2) = wp1_nxt;
                load_sx_sc_stage(nxt, kb + 1);
                __syncthreads();
            }
        }
    }

    // Reduce the 4 K-warps (`kw=0..3`) per N-warp (`nw=0..1`) via `sm.red` and store BF16 output.
    __syncthreads();
    float* red_w = sm.red + (kw * 2 + nw) * (M_ROWS * 8);
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int r0 = mt * 16 + gq;
        const int c0 = 2 * tq;
        red_w[r0 * 8 + c0] = acc[mt][0];
        red_w[r0 * 8 + c0 + 1] = acc[mt][1];
        if constexpr (!HALF_M) {
            const int r1 = r0 + 8;
            red_w[r1 * 8 + c0] = acc[mt][2];
            red_w[r1 * 8 + c0 + 1] = acc[mt][3];
        }
    }
    __syncthreads();

    for (int idx = tid; idx < M_ROWS * 16; idx += 256) {
        const int r = idx >> 4;
        const int c = idx & 15;
        const int gr = m0 + r;
        const int gc = n0 + c;
        if (gr >= M || gc >= N) continue;
        const int n_w = c >> 3;
        const int lc = c & 7;
        float tot = 0.f;
#pragma unroll
        for (int k_w = 0; k_w < 4; ++k_w) {
            tot += sm.red[(k_w * 2 + n_w) * (M_ROWS * 8) + r * 8 + lc];
        }
        out[static_cast<size_t>(gr) * out_row_stride + static_cast<size_t>(g) * out_grp_stride + gc] =
            __float2bfloat16_rn(tot);
    }
    griddep_launch();
}

// Fast coalesced MXFP8 (F8_E4M3 + F8_E8M0 block-32) -> BF16 dequant for L2-tiled cuBLAS prefill GEMM.
// Processes 128B (`32` `uint32_t`s = `128` FP8 weights = 4 scale blocks) per warp burst.
__global__ void __launch_bounds__(256) mxfp8_dequant_bf16_kernel(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ w_bf16,
    int g,
    int N_total,
    int n_start,
    int n_chunk,
    int K,
    int scale_row_block) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_loc = static_cast<int>(blockIdx.x) * 8 + warp;
    if (n_loc >= n_chunk) return;

    const int n_abs = n_start + n_loc;
    const size_t w_row_idx = static_cast<size_t>(g) * N_total + n_abs;
    const int k_blocks = K >> 5;
    const int K4 = K >> 2;
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(w_fp8 + w_row_idx * K);
    const size_t scale_row =
        (scale_row_block == 32) ? (w_row_idx >> 5) : (w_row_idx / static_cast<size_t>(scale_row_block));
    const uint8_t* srow = w_scale + scale_row * k_blocks;
    uint2* dst_u2 = reinterpret_cast<uint2*>(w_bf16 + static_cast<size_t>(n_loc) * K);

    for (int j = static_cast<int>(blockIdx.y) * 32 + lane; j < K4; j += static_cast<int>(gridDim.y) * 32) {
        const uint32_t wp = __ldcs(w32 + j);
        const float sc = decode_e8m0(__ldg(srow + (j >> 3)));
        float wv[4];
        unpack_e4m3x4(wp, wv);
        dst_u2[j] = pack_bf4(wv[0] * sc, wv[1] * sc, wv[2] * sc, wv[3] * sc);
    }
}

// =============================================================================
// 3. mHC Post+Collapse+RMSNorm, Multi-CTA Split-K 20-iter Sinkhorn-Knopp Mixes,
//    Head Collapse, Broadcast, Standalone Post Update, Stream Mean Pack

constexpr int MHC_HC = 4;
constexpr int MHC_CH = 256;
constexpr int MHC_THREADS = 64;
constexpr int MHC_MAX_CHUNKS = 64;
constexpr int MHC_FAST_MAX_ROWS = 256;

__global__ void __launch_bounds__(MHC_THREADS) mhc_post_collapse_fast_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ comb,
    const float* __restrict__ post,
    const float* __restrict__ pre,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ residual_out,
    __nv_bfloat16* __restrict__ layer_input,
    float* __restrict__ part,
    int* __restrict__ counter,
    int H,
    float eps) {
    const int t = static_cast<int>(blockIdx.y);
    const int chunk = static_cast<int>(blockIdx.x);
    const int nchunks = static_cast<int>(gridDim.x);
    const int c0 = chunk * MHC_CH + threadIdx.x * 4;
    __shared__ float red[MHC_THREADS / 32];
    __shared__ bool last;

    griddep_wait();

    float cm[MHC_HC][MHC_HC], pm[MHC_HC], qm[MHC_HC];
#pragma unroll
    for (int i = 0; i < MHC_HC; ++i) {
        pm[i] = post[t * MHC_HC + i];
        qm[i] = pre[t * MHC_HC + i];
#pragma unroll
        for (int o = 0; o < MHC_HC; ++o) cm[i][o] = comb[(t * MHC_HC + i) * MHC_HC + o];
    }

    float sq = 0.f;
    if (c0 < H) {
        float xv[4], rv[MHC_HC][4];
        const uint2 xa = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(t) * H + c0);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xa);
        xv[0] = __low2float(xp[0]);
        xv[1] = __high2float(xp[0]);
        xv[2] = __low2float(xp[1]);
        xv[3] = __high2float(xp[1]);
#pragma unroll
        for (int i = 0; i < MHC_HC; ++i) {
            const uint2 ra = *reinterpret_cast<const uint2*>(residual + (static_cast<size_t>(t) * MHC_HC + i) * H + c0);
            const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&ra);
            rv[i][0] = __low2float(rp[0]);
            rv[i][1] = __high2float(rp[0]);
            rv[i][2] = __low2float(rp[1]);
            rv[i][3] = __high2float(rp[1]);
        }
        float col[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int o = 0; o < MHC_HC; ++o) {
            __nv_bfloat16 ob[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float v = pm[o] * xv[j];
#pragma unroll
                for (int i = 0; i < MHC_HC; ++i) v = fmaf(cm[i][o], rv[i][j], v);
                ob[j] = __float2bfloat16_rn(v);
                col[j] = fmaf(qm[o], __bfloat162float(ob[j]), col[j]);
            }
            uint2 w;
            __nv_bfloat162* wp = reinterpret_cast<__nv_bfloat162*>(&w);
            wp[0] = __halves2bfloat162(ob[0], ob[1]);
            wp[1] = __halves2bfloat162(ob[2], ob[3]);
            *reinterpret_cast<uint2*>(residual_out + (static_cast<size_t>(t) * MHC_HC + o) * H + c0) = w;
        }
        __nv_bfloat16 rb[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            rb[j] = __float2bfloat16_rn(col[j]);
            const float r = __bfloat162float(rb[j]);
            sq += r * r;
        }
        uint2 w;
        __nv_bfloat162* wp = reinterpret_cast<__nv_bfloat162*>(&w);
        wp[0] = __halves2bfloat162(rb[0], rb[1]);
        wp[1] = __halves2bfloat162(rb[2], rb[3]);
        *reinterpret_cast<uint2*>(layer_input + static_cast<size_t>(t) * H + c0) = w;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        part[t * MHC_MAX_CHUNKS + chunk] = red[0] + red[1];
        __threadfence();
        const int prev = atomicAdd(counter + t, 1);
        last = (prev == nchunks - 1);
        if (last) counter[t] = 0;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();

    if (threadIdx.x == 0) {
        float tot = 0.f;
        for (int k = 0; k < nchunks; ++k) tot += __ldcg(part + t * MHC_MAX_CHUNKS + k);
        red[0] = tot;
    }
    __syncthreads();
    const float scale = rsqrtf(red[0] / static_cast<float>(H) + eps);
    for (int c = threadIdx.x * 4; c < H; c += MHC_THREADS * 4) {
        uint2 a = __ldcg(reinterpret_cast<const uint2*>(layer_input + static_cast<size_t>(t) * H + c));
        const uint2 wa = *reinterpret_cast<const uint2*>(norm_w + c);
        __nv_bfloat162* ap = reinterpret_cast<__nv_bfloat162*>(&a);
        const __nv_bfloat162* wq = reinterpret_cast<const __nv_bfloat162*>(&wa);
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float lo = __low2float(ap[j]) * scale * __low2float(wq[j]);
            const float hi = __high2float(ap[j]) * scale * __high2float(wq[j]);
            ap[j] = __floats2bfloat162_rn(lo, hi);
        }
        *reinterpret_cast<uint2*>(layer_input + static_cast<size_t>(t) * H + c) = a;
    }
    griddep_launch();
}

// Single-pass vectorized 128-bit `uint4` mHC post+collapse+RMSNorm for prefill (`rows > 256`,
// `H <= MAX_V * THREADS * 8`, 16B aligned):
// - Caches `col_bf16` in registers so `layer_input` is NEVER written-then-reread from DRAM.
// - For DeepSeek-V4-Flash `H == 5120` (`H8 == 640`): `THREADS = 320` (10 warps) x `MAX_V = 2` (`EXACT_H = true`)
//   gives ZERO idle threads, ZERO tail branches, and smaller `col_reg[2]` register footprint!
// - Streaming `ld_stream_u4` on `x`/`residual` and `st_stream_u4` on `residual_out` avoids L1/L2
//   thrashing so `norm_w` and cacheable `layer_input` stay hot in L2 for the following linear.
template <int THREADS, int MAX_V, bool EXACT_H, bool STREAM_RES_OUT>
__global__ void __launch_bounds__(THREADS) mhc_post_collapse_prefill_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ comb,
    const float* __restrict__ post,
    const float* __restrict__ pre,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ residual_out,
    __nv_bfloat16* __restrict__ layer_input,
    int H,
    float eps) {
    constexpr int NWARPS = THREADS / 32;
    griddep_wait();
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int H8 = H >> 3;

    float cm[MHC_HC][MHC_HC], pm[MHC_HC], qm[MHC_HC];
#pragma unroll
    for (int i = 0; i < MHC_HC; ++i) {
        pm[i] = __ldg(post + t * MHC_HC + i);
        qm[i] = __ldg(pre + t * MHC_HC + i);
#pragma unroll
        for (int o = 0; o < MHC_HC; ++o) cm[i][o] = __ldg(comb + (t * MHC_HC + i) * MHC_HC + o);
    }

    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * H);
    const uint4* w4 = reinterpret_cast<const uint4*>(norm_w);
    uint4* li4 = reinterpret_cast<uint4*>(layer_input + static_cast<size_t>(t) * H);
    const __nv_bfloat16* res_t = residual + (static_cast<size_t>(t) * MHC_HC) * H;
    __nv_bfloat16* rout_t = residual_out + (static_cast<size_t>(t) * MHC_HC) * H;

    uint4 col_reg[MAX_V];
    float sq = 0.f;

#pragma unroll
    for (int v_idx = 0; v_idx < MAX_V; ++v_idx) {
        const int idx = tid + v_idx * THREADS;
        if constexpr (!EXACT_H) {
            if (idx >= H8) break;
        }

        const uint4 xa = ld_stream_u4(x4 + idx);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xa);
        uint4 ra[MHC_HC];
#pragma unroll
        for (int i = 0; i < MHC_HC; ++i) {
            ra[i] = ld_stream_u4(reinterpret_cast<const uint4*>(res_t + static_cast<size_t>(i) * H) + idx);
        }
        uint4 out_r[MHC_HC];
        uint4 cv;
        __nv_bfloat162* cp = reinterpret_cast<__nv_bfloat162*>(&cv);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 xf = __bfloat1622float2(xp[k]);
            float2 rf[MHC_HC];
#pragma unroll
            for (int i = 0; i < MHC_HC; ++i) {
                const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&ra[i]);
                rf[i] = __bfloat1622float2(rp[k]);
            }
            float c0 = 0.f, c1 = 0.f;
#pragma unroll
            for (int o = 0; o < MHC_HC; ++o) {
                float v0 = pm[o] * xf.x;
                float v1 = pm[o] * xf.y;
#pragma unroll
                for (int i = 0; i < MHC_HC; ++i) {
                    v0 = fmaf(cm[i][o], rf[i].x, v0);
                    v1 = fmaf(cm[i][o], rf[i].y, v1);
                }
                const __nv_bfloat162 ob = __floats2bfloat162_rn(v0, v1);
                reinterpret_cast<__nv_bfloat162*>(&out_r[o])[k] = ob;
                const float2 of = __bfloat1622float2(ob);
                c0 = fmaf(qm[o], of.x, c0);
                c1 = fmaf(qm[o], of.y, c1);
            }
            const __nv_bfloat162 cb = __floats2bfloat162_rn(c0, c1);
            cp[k] = cb;
            const float2 cf = __bfloat1622float2(cb);
            sq = fmaf(cf.x, cf.x, sq);
            sq = fmaf(cf.y, cf.y, sq);
        }
#pragma unroll
        for (int o = 0; o < MHC_HC; ++o) {
            uint4* dst = reinterpret_cast<uint4*>(rout_t + static_cast<size_t>(o) * H) + idx;
            if constexpr (STREAM_RES_OUT) {
                st_stream_u4(dst, out_r[o]);
            } else {
                *dst = out_r[o];
            }
        }
        col_reg[v_idx] = cv;
    }

    __shared__ float red[NWARPS];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < NWARPS; ++w) tot += red[w];
        red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float scale = red[0];

#pragma unroll
    for (int v_idx = 0; v_idx < MAX_V; ++v_idx) {
        const int idx = tid + v_idx * THREADS;
        if constexpr (!EXACT_H) {
            if (idx >= H8) break;
        }
        const uint4 wq = __ldg(w4 + idx);
        const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&col_reg[v_idx]);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wq);
        uint4 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 cf = __bfloat1622float2(cp[k]);
            const float2 wf = __bfloat1622float2(wp[k]);
            op[k] = __floats2bfloat162_rn(cf.x * scale * wf.x, cf.y * scale * wf.y);
        }
        li4[idx] = ov;
    }
}

__global__ void __launch_bounds__(256) mhc_post_collapse_general_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ comb,
    const float* __restrict__ post,
    const float* __restrict__ pre,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ residual_out,
    __nv_bfloat16* __restrict__ layer_input,
    int H,
    float eps) {
    griddep_wait();
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    float cm[MHC_HC][MHC_HC], pm[MHC_HC], qm[MHC_HC];
#pragma unroll
    for (int i = 0; i < MHC_HC; ++i) {
        pm[i] = post[t * MHC_HC + i];
        qm[i] = pre[t * MHC_HC + i];
#pragma unroll
        for (int o = 0; o < MHC_HC; ++o) cm[i][o] = comb[(t * MHC_HC + i) * MHC_HC + o];
    }
    float sq = 0.f;
    for (int c = tid; c < H; c += blockDim.x) {
        const float xv = __bfloat162float(x[static_cast<size_t>(t) * H + c]);
        float rv[MHC_HC];
#pragma unroll
        for (int i = 0; i < MHC_HC; ++i) {
            rv[i] = __bfloat162float(residual[(static_cast<size_t>(t) * MHC_HC + i) * H + c]);
        }
        float col = 0.f;
#pragma unroll
        for (int o = 0; o < MHC_HC; ++o) {
            float v = pm[o] * xv;
#pragma unroll
            for (int i = 0; i < MHC_HC; ++i) v += cm[i][o] * rv[i];
            const __nv_bfloat16 ob = __float2bfloat16_rn(v);
            residual_out[(static_cast<size_t>(t) * MHC_HC + o) * H + c] = ob;
            col += qm[o] * __bfloat162float(ob);
        }
        const __nv_bfloat16 rb = __float2bfloat16_rn(col);
        layer_input[static_cast<size_t>(t) * H + c] = rb;
        const float rf = __bfloat162float(rb);
        sq += rf * rf;
    }
    __shared__ float red[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        for (int i = 0; i < 8; ++i) tot += red[i];
        red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float scale = red[0];
    for (int c = tid; c < H; c += blockDim.x) {
        const float r = __bfloat162float(layer_input[static_cast<size_t>(t) * H + c]);
        layer_input[static_cast<size_t>(t) * H + c] = __float2bfloat16_rn(r * scale * __bfloat162float(norm_w[c]));
    }
}

// 16-lane warp-parallel exact IEEE FP32 20-iter Sinkhorn-Knopp finalize for `hc = 4`:
// All 16 lanes of a half-warp own 1 cell `(r=sub>>2, c=sub&3)` of the 4x4 matrix — cutting
// 160 serial `fdiv`s + 16 serial `expf`s down to 40 parallel `fdiv`s + 1 parallel `expf` (4x faster!).
// MUST be called uniformly by all 16 lanes of a half-warp (`mask = lane < 16 ? 0x0000ffffu : 0xffff0000u`).
template <bool WRITE_PRE = true>
__device__ __forceinline__ void mhc_sinkhorn_finalize_hc4_warp16(
    const float* __restrict__ row_mix,  // 25 floats: [0..23] raw dot mixes, [24] sq
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int t,
    int D,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    int lane) {
    const int sub = lane & 15;
    const unsigned int mask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
    const float rms = rsqrtf(row_mix[24] / static_cast<float>(D) + rms_eps);

    if (sub < 4) {
        if constexpr (WRITE_PRE) {
            const float vp = (row_mix[sub] * rms) * hc_scale[0] + hc_base[sub];
            out_pre[t * 4 + sub] = (1.f / (1.f + expf(-vp))) + hc_eps;
        }
    } else if (sub < 8) {
        const int j = sub - 4;
        const float vq = (row_mix[4 + j] * rms) * hc_scale[1] + hc_base[4 + j];
        out_post[t * 4 + j] = (1.f / (1.f + expf(-vq))) * hc_post_alpha;
    }

    float v = (row_mix[8 + sub] * rms) * hc_scale[2] + hc_base[8 + sub];
    float rmax = fmaxf(v, __shfl_xor_sync(mask, v, 1));
    rmax = fmaxf(rmax, __shfl_xor_sync(mask, rmax, 2));
    v = expf(v - rmax);
    float rsum = v + __shfl_xor_sync(mask, v, 1);
    rsum += __shfl_xor_sync(mask, rsum, 2);
    v = v * (1.f / rsum) + hc_eps;
    float csum = v + __shfl_xor_sync(mask, v, 4);
    csum += __shfl_xor_sync(mask, csum, 8);
    v *= (1.f / (csum + hc_eps));

    for (int it = 1; it < sinkhorn_iters; ++it) {
        float rs = v + __shfl_xor_sync(mask, v, 1);
        rs += __shfl_xor_sync(mask, rs, 2);
        v *= (1.f / (rs + hc_eps));
        float cs = v + __shfl_xor_sync(mask, v, 4);
        cs += __shfl_xor_sync(mask, cs, 8);
        v *= (1.f / (cs + hc_eps));
    }
    out_comb[static_cast<size_t>(t) * 16 + sub] = v;
}

// High-occupancy Multi-CTA Split-K `mhc_compute_mixes` for `hc == 4, rows <= 32`:
// - `STEP256 == true` (`D % 256 == 0`, `residual % 16 == 0`): `k_splits = 16` (`3 x 16 = 48` CTAs = exact 1.0 wave!),
//   loads `residual` via 16B `uint4` into `sm.x[RM_MAX][64]` ONCE per 256-elem step while pipelining 2x 512B
//   `ld_stream_f4` bursts on `hc_fn` -> HALF the `__syncthreads()`, HALF the `part` entries, HALF the atomic traffic,
//   and 100% flat scaling across `r = 1..24`!
// - Cooperative 256-thread finalize + 16-lane warp-parallel 20-iter Sinkhorn-Knopp (4x fewer serial `fdiv`s!).
// - 100% deterministic exact FP32 & CUDA-graph safe!
template <int RM_MAX, bool STEP256, int FN_FMT = 0, int MODE = 0>
__global__ void __launch_bounds__(256) mhc_compute_mixes_splitk_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const void* __restrict__ hc_fn_raw,
    const float* __restrict__ hc_fn_scale,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    float* __restrict__ part,
    unsigned int* __restrict__ ctr,
    int rows,
    int H,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters) {
    constexpr int SQ_SLOTS = (RM_MAX + 7) / 8;
    constexpr int X_COLS = STEP256 ? 64 : 32;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mb = static_cast<int>(blockIdx.x);  // 0..2 -> 8 hc_fn rows per CTA (mb==0 also computes sq)
    const int ks = static_cast<int>(blockIdx.y);  // 0..k_splits-1
    const int k_splits = static_cast<int>(gridDim.y);
    const int m = mb * 8 + warp;                  // 0..23
    const int D = 4 * H;
    const int k_steps = STEP256 ? (D >> 8) : (D >> 7);
    const int step_lo = (k_steps * ks) / k_splits;
    const int step_hi = (k_steps * (ks + 1)) / k_splits;

    union Smem {
        float4 x[RM_MAX][X_COLS];
        float mix[RM_MAX * 25];
    };
    __shared__ __align__(16) Smem sm;
    __shared__ bool s_last;

    float acc[RM_MAX];
#pragma unroll
    for (int r = 0; r < RM_MAX; ++r) acc[r] = 0.f;
    float sq_loc[SQ_SLOTS];
#pragma unroll
    for (int s = 0; s < SQ_SLOTS; ++s) sq_loc[s] = 0.f;

    griddep_wait();

    const bool active_m = (MODE == 0) ? true : ((MODE == 1) ? (m < 4) : (m >= 4));

    if constexpr (STEP256) {
        const float4* fn4 = (FN_FMT == 0) ? reinterpret_cast<const float4*>(hc_fn_raw) + static_cast<size_t>(m) * (D >> 2) : nullptr;
        const uint2* fn2 = (FN_FMT == 1) ? reinterpret_cast<const uint2*>(hc_fn_raw) + static_cast<size_t>(m) * (D >> 2) : nullptr;
        const uint32_t* fn1 = (FN_FMT == 2) ? reinterpret_cast<const uint32_t*>(hc_fn_raw) + static_cast<size_t>(m) * (D >> 2) : nullptr;
        for (int st = step_lo; st < step_hi; ++st) {
            const int j0 = st * 64 + lane;
            const int j1 = j0 + 32;
            float4 fq0{}, fq1{};
            if (active_m) {
                if constexpr (FN_FMT == 2) {
                    const uint32_t p0 = __ldg(fn1 + j0);
                    const uint32_t p1 = __ldg(fn1 + j1);
                    const float2 a0 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p0 & 0xffffu), __NV_E4M3)));
                    const float2 a1 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p0 >> 16), __NV_E4M3)));
                    const float2 a2 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p1 & 0xffffu), __NV_E4M3)));
                    const float2 a3 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p1 >> 16), __NV_E4M3)));
                    fq0 = make_float4(a0.x, a0.y, a1.x, a1.y);
                    fq1 = make_float4(a2.x, a2.y, a3.x, a3.y);
                } else if constexpr (FN_FMT == 1) {
                    const uint2 b0 = ld_stream_u2(fn2 + j0);
                    const uint2 b1 = ld_stream_u2(fn2 + j1);
                    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0.x));
                    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b0.y));
                    const float2 a2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1.x));
                    const float2 a3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b1.y));
                    fq0 = make_float4(a0.x, a0.y, a1.x, a1.y);
                    fq1 = make_float4(a2.x, a2.y, a3.x, a3.y);
                } else {
                    fq0 = ld_stream_f4(fn4 + j0);
                    fq1 = ld_stream_f4(fn4 + j1);
                }
            }

#pragma unroll
            for (int s = 0; s < SQ_SLOTS; ++s) {
                const int r = s * 8 + warp;
                if (r < rows) {
                    const uint4 xq =
                        __ldg(reinterpret_cast<const uint4*>(residual + static_cast<size_t>(r) * D) + st * 32 + lane);
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xq);
                    const float2 x01 = __bfloat1622float2(xb[0]);
                    const float2 x23 = __bfloat1622float2(xb[1]);
                    const float2 x45 = __bfloat1622float2(xb[2]);
                    const float2 x67 = __bfloat1622float2(xb[3]);
                    sm.x[r][lane * 2] = make_float4(x01.x, x01.y, x23.x, x23.y);
                    sm.x[r][lane * 2 + 1] = make_float4(x45.x, x45.y, x67.x, x67.y);
                    if (mb == 0) {
                        sq_loc[s] = fmaf(x01.x, x01.x, sq_loc[s]);
                        sq_loc[s] = fmaf(x01.y, x01.y, sq_loc[s]);
                        sq_loc[s] = fmaf(x23.x, x23.x, sq_loc[s]);
                        sq_loc[s] = fmaf(x23.y, x23.y, sq_loc[s]);
                        sq_loc[s] = fmaf(x45.x, x45.x, sq_loc[s]);
                        sq_loc[s] = fmaf(x45.y, x45.y, sq_loc[s]);
                        sq_loc[s] = fmaf(x67.x, x67.x, sq_loc[s]);
                        sq_loc[s] = fmaf(x67.y, x67.y, sq_loc[s]);
                    }
                }
            }
            __syncthreads();

            if (active_m) {
#pragma unroll
                for (int r = 0; r < RM_MAX; ++r) {
                    if (r >= rows) break;
                    const float4 xv0 = sm.x[r][lane];
                    const float4 xv1 = sm.x[r][32 + lane];
                    acc[r] = fmaf(xv0.x, fq0.x, acc[r]);
                    acc[r] = fmaf(xv0.y, fq0.y, acc[r]);
                    acc[r] = fmaf(xv0.z, fq0.z, acc[r]);
                    acc[r] = fmaf(xv0.w, fq0.w, acc[r]);
                    acc[r] = fmaf(xv1.x, fq1.x, acc[r]);
                    acc[r] = fmaf(xv1.y, fq1.y, acc[r]);
                    acc[r] = fmaf(xv1.z, fq1.z, acc[r]);
                    acc[r] = fmaf(xv1.w, fq1.w, acc[r]);
                }
            }
            if (st + 1 < step_hi) __syncthreads();
        }
    } else {
        const float4* fn4 = (FN_FMT == 0) ? reinterpret_cast<const float4*>(hc_fn_raw) + static_cast<size_t>(m) * (D >> 2) : nullptr;
        const uint2* fn2 = (FN_FMT == 1) ? reinterpret_cast<const uint2*>(hc_fn_raw) + static_cast<size_t>(m) * (D >> 2) : nullptr;
        const uint32_t* fn1 = (FN_FMT == 2) ? reinterpret_cast<const uint32_t*>(hc_fn_raw) + static_cast<size_t>(m) * (D >> 2) : nullptr;
        for (int st = step_lo; st < step_hi; ++st) {
            const int j = st * 32 + lane;
            float4 fq{};
            if (active_m) {
                if constexpr (FN_FMT == 2) {
                    const uint32_t p = __ldg(fn1 + j);
                    const float2 a0 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p & 0xffffu), __NV_E4M3)));
                    const float2 a1 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(p >> 16), __NV_E4M3)));
                    fq = make_float4(a0.x, a0.y, a1.x, a1.y);
                } else if constexpr (FN_FMT == 1) {
                    const uint2 b = ld_stream_u2(fn2 + j);
                    const float2 a0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.x));
                    const float2 a1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&b.y));
                    fq = make_float4(a0.x, a0.y, a1.x, a1.y);
                } else {
                    fq = ld_stream_f4(fn4 + j);
                }
            }

#pragma unroll
            for (int s = 0; s < SQ_SLOTS; ++s) {
                const int r = s * 8 + warp;
                if (r < rows) {
                    const uint2 xq = __ldg(reinterpret_cast<const uint2*>(residual + static_cast<size_t>(r) * D) + j);
                    const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.x));
                    const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.y));
                    sm.x[r][lane] = make_float4(x01.x, x01.y, x23.x, x23.y);
                    if (mb == 0) {
                        sq_loc[s] = fmaf(x01.x, x01.x, sq_loc[s]);
                        sq_loc[s] = fmaf(x01.y, x01.y, sq_loc[s]);
                        sq_loc[s] = fmaf(x23.x, x23.x, sq_loc[s]);
                        sq_loc[s] = fmaf(x23.y, x23.y, sq_loc[s]);
                    }
                }
            }
            __syncthreads();

            if (active_m) {
#pragma unroll
                for (int r = 0; r < RM_MAX; ++r) {
                    if (r >= rows) break;
                    const float4 xv = sm.x[r][lane];
                    acc[r] = fmaf(xv.x, fq.x, acc[r]);
                    acc[r] = fmaf(xv.y, fq.y, acc[r]);
                    acc[r] = fmaf(xv.z, fq.z, acc[r]);
                    acc[r] = fmaf(xv.w, fq.w, acc[r]);
                }
            }
            if (st + 1 < step_hi) __syncthreads();
        }
    }

    // Warp-only shuffle reduction directly into `part` (zero SMEM reduction overhead).
    if (active_m) {
#pragma unroll
        for (int r = 0; r < RM_MAX; ++r) {
            if (r >= rows) break;
            float v = acc[r];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) {
                if constexpr (FN_FMT == 2) {
                    v *= hc_fn_scale[m];
                }
                part[(static_cast<size_t>(ks) * rows + r) * 25 + m] = v;
            }
        }
    }
    if (mb == 0) {
#pragma unroll
        for (int s = 0; s < SQ_SLOTS; ++s) {
            const int r = s * 8 + warp;
            if (r < rows) {
                float sq = sq_loc[s];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
                if (lane == 0) {
                    part[(static_cast<size_t>(ks) * rows + r) * 25 + 24] = sq;
                }
            }
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        s_last = (atomicAdd(ctr, 1u) == static_cast<unsigned int>(gridDim.x * gridDim.y - 1));
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    // Cooperative 256-thread coalesced reduction of `part` across `k_splits` into `sm.mix`.
    const int n_entries = rows * 25;
    for (int idx = tid; idx < n_entries; idx += 256) {
        const int col = idx % 25;
        if constexpr (MODE == 1) {
            if (col >= 4 && col != 24) continue;
        } else if constexpr (MODE == 2) {
            if (col < 4) continue;
        }
        float sum = 0.f;
        for (int s = 0; s < k_splits; ++s) {
            sum += __ldcg(part + static_cast<size_t>(s) * n_entries + idx);
        }
        sm.mix[idx] = sum;
    }
    __syncthreads();

    if constexpr (MODE == 1) {
        const int total_pre = rows * 4;
        for (int idx = tid; idx < total_pre; idx += 256) {
            const int t = idx >> 2;
            const int j = idx & 3;
            const float rms = rsqrtf(sm.mix[t * 25 + 24] / static_cast<float>(D) + rms_eps);
            const float vp = (sm.mix[t * 25 + j] * rms) * hc_scale[0] + hc_base[j];
            out_pre[idx] = (1.f / (1.f + expf(-vp))) + hc_eps;
        }
    } else {
        // 16-lane warp-parallel Sinkhorn-Knopp finalize (16 rows per pass across 256 threads!).
        const int half_warp = tid >> 4;
        for (int t = half_warp; t < rows; t += 16) {
            mhc_sinkhorn_finalize_hc4_warp16<MODE == 0>(sm.mix + t * 25, hc_scale, hc_base, out_pre, out_post, out_comb, t, D,
                                                        rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters, lane);
        }
    }
    __syncthreads();
    if (tid == 0) *ctr = 0u;
    griddep_launch();
}

constexpr int MHC_TP2_PART_STRIDE = 28;  // 24 dot mixes + 1 sqrsum + 3 zero-pad floats = 112 B (7x 16B packs)

// Half-width TP=2 partial mHC mix projection for `hc == 4, rows <= 32`:
// Rank 0 reads streams `0..1` (`d_off = 0`) and rank 1 reads streams `2..3` (`d_off = 2 * H`)
// against its `[24, 2 * H]` `hc_fn_local` shard (halving DRAM reads & VRAM across ~84 boundaries!).
// Writes `[rows, 28]` FP32 (`[0..23]` partial dots, `[24]` partial sqrsum, `[25..27] = 0.0f`)
// directly for RoCE piggybacking (zero Sinkhorn, zero `(pre, post, comb)` DRAM traffic).
template <int RM_MAX, bool STEP256>
__global__ void __launch_bounds__(256) mhc_compute_mixes_tp2_part_splitk_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ hc_fn_local,
    float* __restrict__ out_part,
    float* __restrict__ part,
    unsigned int* __restrict__ ctr,
    int rows,
    int H,
    int tp_rank) {
    constexpr int SQ_SLOTS = (RM_MAX + 7) / 8;
    constexpr int X_COLS = STEP256 ? 64 : 32;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int mb = static_cast<int>(blockIdx.x);  // 0..2 -> 8 hc_fn rows per CTA (mb==0 also computes sq)
    const int ks = static_cast<int>(blockIdx.y);  // 0..k_splits-1
    const int k_splits = static_cast<int>(gridDim.y);
    const int m = mb * 8 + warp;                  // 0..23
    const int D = 4 * H;
    const int D_local = 2 * H;
    const size_t d_off = static_cast<size_t>(tp_rank) * static_cast<size_t>(D_local);
    const int k_steps = STEP256 ? (D_local >> 8) : (D_local >> 7);
    const int step_lo = (k_steps * ks) / k_splits;
    const int step_hi = (k_steps * (ks + 1)) / k_splits;

    __shared__ __align__(16) float4 sm_x[RM_MAX][X_COLS];
    __shared__ bool s_last;

    float acc[RM_MAX];
#pragma unroll
    for (int r = 0; r < RM_MAX; ++r) acc[r] = 0.f;
    float sq_loc[SQ_SLOTS];
#pragma unroll
    for (int s = 0; s < SQ_SLOTS; ++s) sq_loc[s] = 0.f;

    griddep_wait();

    const float4* fn4 = reinterpret_cast<const float4*>(hc_fn_local + static_cast<size_t>(m) * D_local);
    if constexpr (STEP256) {
        for (int st = step_lo; st < step_hi; ++st) {
            const int j0 = st * 64 + lane;
            const int j1 = j0 + 32;
            const float4 fq0 = ld_stream_f4(fn4 + j0);
            const float4 fq1 = ld_stream_f4(fn4 + j1);

#pragma unroll
            for (int s = 0; s < SQ_SLOTS; ++s) {
                const int r = s * 8 + warp;
                if (r < rows) {
                    const uint4 xq = __ldg(
                        reinterpret_cast<const uint4*>(residual + static_cast<size_t>(r) * D + d_off) + st * 32 + lane);
                    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xq);
                    const float2 x01 = __bfloat1622float2(xb[0]);
                    const float2 x23 = __bfloat1622float2(xb[1]);
                    const float2 x45 = __bfloat1622float2(xb[2]);
                    const float2 x67 = __bfloat1622float2(xb[3]);
                    sm_x[r][lane * 2] = make_float4(x01.x, x01.y, x23.x, x23.y);
                    sm_x[r][lane * 2 + 1] = make_float4(x45.x, x45.y, x67.x, x67.y);
                    if (mb == 0) {
                        sq_loc[s] = fmaf(x01.x, x01.x, sq_loc[s]);
                        sq_loc[s] = fmaf(x01.y, x01.y, sq_loc[s]);
                        sq_loc[s] = fmaf(x23.x, x23.x, sq_loc[s]);
                        sq_loc[s] = fmaf(x23.y, x23.y, sq_loc[s]);
                        sq_loc[s] = fmaf(x45.x, x45.x, sq_loc[s]);
                        sq_loc[s] = fmaf(x45.y, x45.y, sq_loc[s]);
                        sq_loc[s] = fmaf(x67.x, x67.x, sq_loc[s]);
                        sq_loc[s] = fmaf(x67.y, x67.y, sq_loc[s]);
                    }
                }
            }
            __syncthreads();

#pragma unroll
            for (int r = 0; r < RM_MAX; ++r) {
                if (r >= rows) break;
                const float4 xv0 = sm_x[r][lane];
                const float4 xv1 = sm_x[r][32 + lane];
                acc[r] = fmaf(xv0.x, fq0.x, acc[r]);
                acc[r] = fmaf(xv0.y, fq0.y, acc[r]);
                acc[r] = fmaf(xv0.z, fq0.z, acc[r]);
                acc[r] = fmaf(xv0.w, fq0.w, acc[r]);
                acc[r] = fmaf(xv1.x, fq1.x, acc[r]);
                acc[r] = fmaf(xv1.y, fq1.y, acc[r]);
                acc[r] = fmaf(xv1.z, fq1.z, acc[r]);
                acc[r] = fmaf(xv1.w, fq1.w, acc[r]);
            }
            if (st + 1 < step_hi) __syncthreads();
        }
    } else {
        for (int st = step_lo; st < step_hi; ++st) {
            const int j = st * 32 + lane;
            const float4 fq = ld_stream_f4(fn4 + j);

#pragma unroll
            for (int s = 0; s < SQ_SLOTS; ++s) {
                const int r = s * 8 + warp;
                if (r < rows) {
                    const uint2 xq = __ldg(
                        reinterpret_cast<const uint2*>(residual + static_cast<size_t>(r) * D + d_off) + j);
                    const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.x));
                    const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.y));
                    sm_x[r][lane] = make_float4(x01.x, x01.y, x23.x, x23.y);
                    if (mb == 0) {
                        sq_loc[s] = fmaf(x01.x, x01.x, sq_loc[s]);
                        sq_loc[s] = fmaf(x01.y, x01.y, sq_loc[s]);
                        sq_loc[s] = fmaf(x23.x, x23.x, sq_loc[s]);
                        sq_loc[s] = fmaf(x23.y, x23.y, sq_loc[s]);
                    }
                }
            }
            __syncthreads();

#pragma unroll
            for (int r = 0; r < RM_MAX; ++r) {
                if (r >= rows) break;
                const float4 xv = sm_x[r][lane];
                acc[r] = fmaf(xv.x, fq.x, acc[r]);
                acc[r] = fmaf(xv.y, fq.y, acc[r]);
                acc[r] = fmaf(xv.z, fq.z, acc[r]);
                acc[r] = fmaf(xv.w, fq.w, acc[r]);
            }
            if (st + 1 < step_hi) __syncthreads();
        }
    }

#pragma unroll
    for (int r = 0; r < RM_MAX; ++r) {
        if (r >= rows) break;
        float v = acc[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) {
            part[(static_cast<size_t>(ks) * rows + r) * 25 + m] = v;
        }
    }
    if (mb == 0) {
#pragma unroll
        for (int s = 0; s < SQ_SLOTS; ++s) {
            const int r = s * 8 + warp;
            if (r < rows) {
                float sq = sq_loc[s];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
                if (lane == 0) {
                    part[(static_cast<size_t>(ks) * rows + r) * 25 + 24] = sq;
                }
            }
        }
    }

    __threadfence();
    __syncthreads();
    if (tid == 0) {
        s_last = (atomicAdd(ctr, 1u) == static_cast<unsigned int>(gridDim.x * gridDim.y - 1));
    }
    __syncthreads();
    if (!s_last) return;
    __threadfence();

    const int n_entries = rows * 25;
    const int out_entries = rows * MHC_TP2_PART_STRIDE;
    for (int idx = tid; idx < out_entries; idx += 256) {
        const int r = idx / MHC_TP2_PART_STRIDE;
        const int c = idx - r * MHC_TP2_PART_STRIDE;
        if (c < 25) {
            float sum = 0.f;
            const size_t base = static_cast<size_t>(r) * 25 + static_cast<size_t>(c);
            for (int s = 0; s < k_splits; ++s) {
                sum += __ldcg(part + static_cast<size_t>(s) * n_entries + base);
            }
            out_part[idx] = sum;
        } else {
            out_part[idx] = 0.f;
        }
    }
    __syncthreads();
    if (tid == 0) *ctr = 0u;
    griddep_launch();
}

// Half-width TP=2 prefill partial mHC mix projection for `hc == 4, rows > 32, (2 * H) % 256 == 0`.
template <int M_TILE>
__global__ void __launch_bounds__(384, 2) mhc_compute_mixes_tp2_part_prefill_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ hc_fn_local,
    float* __restrict__ out_part,
    int rows,
    int H,
    int tp_rank) {
    static_assert(M_TILE <= 24 && M_TILE >= 12, "M_TILE must be in 12..24 for 12-warp x 2-row staging");
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..11
    const int lane = tid & 31;
    const int r0 = static_cast<int>(blockIdx.x) * M_TILE;
    if (r0 >= rows) return;
    const int rm = (rows - r0) < M_TILE ? (rows - r0) : M_TILE;
    const int D = 4 * H;
    const int D_local = 2 * H;
    const size_t d_off = static_cast<size_t>(tp_rank) * static_cast<size_t>(D_local);
    const int k_steps = D_local >> 8;

    union Smem {
        float4 x[2][M_TILE][64];
        float mix[M_TILE * 25];
    };
    __shared__ __align__(16) Smem sm;

    const float4* fn0 = reinterpret_cast<const float4*>(hc_fn_local + static_cast<size_t>(warp) * D_local);
    const float4* fn1 = reinterpret_cast<const float4*>(hc_fn_local + static_cast<size_t>(warp + 12) * D_local);
    const uint4* res0 =
        (warp < rm) ? reinterpret_cast<const uint4*>(residual + static_cast<size_t>(r0 + warp) * D + d_off) : nullptr;
    const uint4* res1 =
        (warp + 12 < rm)
            ? reinterpret_cast<const uint4*>(residual + static_cast<size_t>(r0 + warp + 12) * D + d_off)
            : nullptr;

    float acc0[M_TILE], acc1[M_TILE];
#pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
        acc0[r] = 0.f;
        acc1[r] = 0.f;
    }
    float sq0 = 0.f, sq1 = 0.f;

    auto unpack_store = [&](int buf, int r_slot, const uint4& xq, float& sq_acc) {
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xq);
        const float2 f0 = __bfloat1622float2(xp[0]);
        const float2 f1 = __bfloat1622float2(xp[1]);
        const float2 f2 = __bfloat1622float2(xp[2]);
        const float2 f3 = __bfloat1622float2(xp[3]);
        sm.x[buf][r_slot][lane * 2] = make_float4(f0.x, f0.y, f1.x, f1.y);
        sm.x[buf][r_slot][lane * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
        sq_acc = fmaf(f0.x, f0.x, sq_acc);
        sq_acc = fmaf(f0.y, f0.y, sq_acc);
        sq_acc = fmaf(f1.x, f1.x, sq_acc);
        sq_acc = fmaf(f1.y, f1.y, sq_acc);
        sq_acc = fmaf(f2.x, f2.x, sq_acc);
        sq_acc = fmaf(f2.y, f2.y, sq_acc);
        sq_acc = fmaf(f3.x, f3.x, sq_acc);
        sq_acc = fmaf(f3.y, f3.y, sq_acc);
    };

    if (res0 != nullptr) unpack_store(0, warp, ld_cs_u4(res0 + lane), sq0);
    if (res1 != nullptr) unpack_store(0, warp + 12, ld_cs_u4(res1 + lane), sq1);
    __syncthreads();

    if (rm == M_TILE) {
        const bool has_r1 = (warp + 12 < M_TILE);
        for (int st = 0; st < k_steps; ++st) {
            const int cur = st & 1;
            const int nxt = cur ^ 1;
            const int jf0 = st * 64 + lane;
            const bool has_next = (st + 1 < k_steps);
            uint4 xq0_next, xq1_next;
            if (has_next) {
                const int j_next = (st + 1) * 32 + lane;
                xq0_next = ld_cs_u4(res0 + j_next);
                if (has_r1) xq1_next = ld_cs_u4(res1 + j_next);
            }
            {
                const float4 f0a = __ldg(fn0 + jf0);
                const float4 f1a = __ldg(fn1 + jf0);
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                    const float4 xv = sm.x[cur][r][lane];
                    acc0[r] = fmaf(xv.x, f0a.x, acc0[r]);
                    acc0[r] = fmaf(xv.y, f0a.y, acc0[r]);
                    acc0[r] = fmaf(xv.z, f0a.z, acc0[r]);
                    acc0[r] = fmaf(xv.w, f0a.w, acc0[r]);
                    acc1[r] = fmaf(xv.x, f1a.x, acc1[r]);
                    acc1[r] = fmaf(xv.y, f1a.y, acc1[r]);
                    acc1[r] = fmaf(xv.z, f1a.z, acc1[r]);
                    acc1[r] = fmaf(xv.w, f1a.w, acc1[r]);
                }
            }
            {
                const float4 f0b = __ldg(fn0 + jf0 + 32);
                const float4 f1b = __ldg(fn1 + jf0 + 32);
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                    const float4 xv = sm.x[cur][r][32 + lane];
                    acc0[r] = fmaf(xv.x, f0b.x, acc0[r]);
                    acc0[r] = fmaf(xv.y, f0b.y, acc0[r]);
                    acc0[r] = fmaf(xv.z, f0b.z, acc0[r]);
                    acc0[r] = fmaf(xv.w, f0b.w, acc0[r]);
                    acc1[r] = fmaf(xv.x, f1b.x, acc1[r]);
                    acc1[r] = fmaf(xv.y, f1b.y, acc1[r]);
                    acc1[r] = fmaf(xv.z, f1b.z, acc1[r]);
                    acc1[r] = fmaf(xv.w, f1b.w, acc1[r]);
                }
            }
            if (has_next) {
                unpack_store(nxt, warp, xq0_next, sq0);
                if (has_r1) unpack_store(nxt, warp + 12, xq1_next, sq1);
                __syncthreads();
            }
        }
    } else {
        for (int st = 0; st < k_steps; ++st) {
            const int cur = st & 1;
            const int nxt = cur ^ 1;
            const int jf0 = st * 64 + lane;
            const bool has_next = (st + 1 < k_steps);
            uint4 xq0_next, xq1_next;
            if (has_next) {
                const int j_next = (st + 1) * 32 + lane;
                if (res0 != nullptr) xq0_next = ld_cs_u4(res0 + j_next);
                if (res1 != nullptr) xq1_next = ld_cs_u4(res1 + j_next);
            }
            {
                const float4 f0a = __ldg(fn0 + jf0);
                const float4 f1a = __ldg(fn1 + jf0);
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                    if (r >= rm) break;
                    const float4 xv = sm.x[cur][r][lane];
                    acc0[r] = fmaf(xv.x, f0a.x, acc0[r]);
                    acc0[r] = fmaf(xv.y, f0a.y, acc0[r]);
                    acc0[r] = fmaf(xv.z, f0a.z, acc0[r]);
                    acc0[r] = fmaf(xv.w, f0a.w, acc0[r]);
                    acc1[r] = fmaf(xv.x, f1a.x, acc1[r]);
                    acc1[r] = fmaf(xv.y, f1a.y, acc1[r]);
                    acc1[r] = fmaf(xv.z, f1a.z, acc1[r]);
                    acc1[r] = fmaf(xv.w, f1a.w, acc1[r]);
                }
            }
            {
                const float4 f0b = __ldg(fn0 + jf0 + 32);
                const float4 f1b = __ldg(fn1 + jf0 + 32);
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                    if (r >= rm) break;
                    const float4 xv = sm.x[cur][r][32 + lane];
                    acc0[r] = fmaf(xv.x, f0b.x, acc0[r]);
                    acc0[r] = fmaf(xv.y, f0b.y, acc0[r]);
                    acc0[r] = fmaf(xv.z, f0b.z, acc0[r]);
                    acc0[r] = fmaf(xv.w, f0b.w, acc0[r]);
                    acc1[r] = fmaf(xv.x, f1b.x, acc1[r]);
                    acc1[r] = fmaf(xv.y, f1b.y, acc1[r]);
                    acc1[r] = fmaf(xv.z, f1b.z, acc1[r]);
                    acc1[r] = fmaf(xv.w, f1b.w, acc1[r]);
                }
            }
            if (has_next) {
                if (res0 != nullptr) unpack_store(nxt, warp, xq0_next, sq0);
                if (res1 != nullptr) unpack_store(nxt, warp + 12, xq1_next, sq1);
                __syncthreads();
            }
        }
    }
    __syncthreads();

#pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
        if (r >= rm) break;
        float v0 = acc0[r], v1 = acc1[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v0 += __shfl_xor_sync(0xffffffffu, v0, off);
            v1 += __shfl_xor_sync(0xffffffffu, v1, off);
        }
        if (lane == 0) {
            sm.mix[r * 25 + warp] = v0;
            sm.mix[r * 25 + warp + 12] = v1;
        }
    }
    if (res0 != nullptr) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq0 += __shfl_xor_sync(0xffffffffu, sq0, off);
        if (lane == 0) sm.mix[warp * 25 + 24] = sq0;
    }
    if (res1 != nullptr) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq1 += __shfl_xor_sync(0xffffffffu, sq1, off);
        if (lane == 0) sm.mix[(warp + 12) * 25 + 24] = sq1;
    }
    __syncthreads();

    const int out_entries = rm * MHC_TP2_PART_STRIDE;
    float* out_base = out_part + static_cast<size_t>(r0) * MHC_TP2_PART_STRIDE;
    for (int idx = tid; idx < out_entries; idx += 384) {
        const int r = idx / MHC_TP2_PART_STRIDE;
        const int c = idx - r * MHC_TP2_PART_STRIDE;
        out_base[idx] = (c < 25) ? sm.mix[r * 25 + c] : 0.f;
    }
}

// General fallback TP=2 partial mHC mix projection for `hc == 4` (any `rows >= 1`, any `H >= 1`).
__global__ void __launch_bounds__(256) mhc_compute_mixes_tp2_part_general_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ hc_fn_local,
    float* __restrict__ out_part,
    int H,
    int tp_rank) {
    griddep_wait();
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D = 4 * H;
    const int D_local = 2 * H;
    const size_t d_off = static_cast<size_t>(tp_rank) * static_cast<size_t>(D_local);
    const __nv_bfloat16* rrow = residual + static_cast<size_t>(t) * D + d_off;
    float* dst = out_part + static_cast<size_t>(t) * MHC_TP2_PART_STRIDE;

    __shared__ float red[8];
    float sq = 0.f;
    for (int i = tid; i < D_local; i += blockDim.x) {
        const float v = __bfloat162float(rrow[i]);
        sq = fmaf(v, v, sq);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        for (int w = 0; w < 8; ++w) tot += red[w];
        dst[24] = tot;
        dst[25] = 0.f;
        dst[26] = 0.f;
        dst[27] = 0.f;
    }

    for (int m = warp; m < 24; m += 8) {
        const float* fn_row = hc_fn_local + static_cast<size_t>(m) * D_local;
        float acc = 0.f;
        if ((D_local & 3) == 0 && (reinterpret_cast<uintptr_t>(rrow) & 7) == 0 &&
            (reinterpret_cast<uintptr_t>(fn_row) & 15) == 0) {
            const int D4 = D_local >> 2;
            const uint2* rv = reinterpret_cast<const uint2*>(rrow);
            const float4* fv = reinterpret_cast<const float4*>(fn_row);
            for (int j = lane; j < D4; j += 32) {
                const uint2 xq = __ldg(rv + j);
                const float4 fq = __ldcs(fv + j);
                const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.x));
                const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.y));
                acc = fmaf(x01.x, fq.x, acc);
                acc = fmaf(x01.y, fq.y, acc);
                acc = fmaf(x23.x, fq.z, acc);
                acc = fmaf(x23.y, fq.w, acc);
            }
        } else {
            for (int i = lane; i < D_local; i += 32) {
                acc = fmaf(__bfloat162float(rrow[i]), fn_row[i], acc);
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) dst[m] = acc;
    }
}

// Standalone 16-lane warp-parallel Sinkhorn-Knopp finalize for `hc == 4` from reduced `[rows, 28]`
// partial mixes (used on eager prefill `rows > 32` and non-piggyback fallback after FP32 all-reduce).
__global__ void __launch_bounds__(256) mhc_sinkhorn_finalize_hc4_kernel(
    const float* __restrict__ reduced_part,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int rows,
    int H,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int t = static_cast<int>(blockIdx.x) * 16 + (tid >> 4);
    if (t < rows) {
        mhc_sinkhorn_finalize_hc4_warp16(reduced_part + static_cast<size_t>(t) * MHC_TP2_PART_STRIDE, hc_scale, hc_base,
                                         out_pre, out_post, out_comb, t, 4 * H, rms_eps, hc_eps, hc_post_alpha,
                                         sinkhorn_iters, lane);
    }
}

// High-throughput prefill `mhc_compute_mixes` for `hc == 4, rows > 32, (D & 255) == 0`:
// - 384 threads (12 warps, 2 `hc_fn` rows/warp, 1-2 `residual` rows/warp):
//   - At `M_TILE = 22` & `pp = 2048`: `ceil(2048 / 22) = 94` CTAs -> fills `94 / 96` (98%) of 48-SM GB10
//     in ONE single wave (`2` CTAs/SM = `24` warps/SM) while cutting `hc_fn` L2 traffic 2.7x (`185 MB` vs `503 MB`)!
//   - Double-buffered `float4 sm.x[2][M_TILE][64]` (`44 KB` at `M_TILE=22` -> `2` CTAs/SM = `88 KB <= 100 KB`),
//     prefetching next-stage `residual` via streaming `ld_cs_u4` AT THE TOP of the loop BEFORE the FMAs
//     so DRAM latency is hidden behind 22*16 = 352 FMAs while keeping `hc_fn` (1.97 MB) pinned in L2!
//   - Only 1 `__syncthreads()` per `K_STEP = 256` (`80` vs `160`), ZERO register spills (`<= 80` regs),
//     and 16-lane warp-parallel 20-iter Sinkhorn-Knopp finalizing all `M_TILE` rows in 1 parallel wave!
// - 100% exact IEEE FP32 accumulation (ZERO TF32, zero atomics, zero workspace).
template <int FN_FMT>
__device__ __forceinline__ float4 load_mhc_fn4(const void* __restrict__ raw, int row, int jf, int D) {
    const size_t idx = static_cast<size_t>(row) * static_cast<size_t>(D >> 2) + static_cast<size_t>(jf);
    if constexpr (FN_FMT == 2) {
        const uint32_t fp = __ldg(reinterpret_cast<const uint32_t*>(raw) + idx);
        const float2 f01 = __half22float2(
            __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(fp & 0xffffu), __NV_E4M3)));
        const float2 f23 = __half22float2(
            __half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(fp >> 16), __NV_E4M3)));
        return make_float4(f01.x, f01.y, f23.x, f23.y);
    } else if constexpr (FN_FMT == 1) {
        const uint2 fq = __ldg(reinterpret_cast<const uint2*>(raw) + idx);
        const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&fq.x));
        const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&fq.y));
        return make_float4(f01.x, f01.y, f23.x, f23.y);
    } else {
        return __ldg(reinterpret_cast<const float4*>(raw) + idx);
    }
}

template <int M_TILE, int FN_FMT = 0>
__global__ void __launch_bounds__(384, 2) mhc_compute_mixes_prefill_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const void* __restrict__ hc_fn_raw,
    const float* __restrict__ hc_fn_scale,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int rows,
    int H,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters) {
    static_assert(M_TILE <= 24 && M_TILE >= 12, "M_TILE must be in 12..24 for 12-warp x 2-row staging");
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..11
    const int lane = tid & 31;
    const int r0 = static_cast<int>(blockIdx.x) * M_TILE;
    if (r0 >= rows) return;
    const int rm = (rows - r0) < M_TILE ? (rows - r0) : M_TILE;
    const int D = 4 * H;
    const int k_steps = D >> 8;  // D / 256

    union Smem {
        float4 x[2][M_TILE][64];  // 45,056 B at M_TILE=22 (2 CTAs/SM = 88 KB <= 100 KB SM121 carveout!)
        float mix[M_TILE * 25];
    };
    __shared__ __align__(16) Smem sm;

    const uint4* res0 =
        (warp < rm) ? reinterpret_cast<const uint4*>(residual + static_cast<size_t>(r0 + warp) * D) : nullptr;
    const uint4* res1 =
        (warp + 12 < rm) ? reinterpret_cast<const uint4*>(residual + static_cast<size_t>(r0 + warp + 12) * D) : nullptr;

    float acc0[M_TILE], acc1[M_TILE];
#pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
        acc0[r] = 0.f;
        acc1[r] = 0.f;
    }
    float sq0 = 0.f, sq1 = 0.f;

    auto unpack_store = [&](int buf, int r_slot, const uint4& xq, float& sq_acc) {
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xq);
        const float2 f0 = __bfloat1622float2(xp[0]);
        const float2 f1 = __bfloat1622float2(xp[1]);
        const float2 f2 = __bfloat1622float2(xp[2]);
        const float2 f3 = __bfloat1622float2(xp[3]);
        sm.x[buf][r_slot][lane * 2] = make_float4(f0.x, f0.y, f1.x, f1.y);
        sm.x[buf][r_slot][lane * 2 + 1] = make_float4(f2.x, f2.y, f3.x, f3.y);
        sq_acc = fmaf(f0.x, f0.x, sq_acc);
        sq_acc = fmaf(f0.y, f0.y, sq_acc);
        sq_acc = fmaf(f1.x, f1.x, sq_acc);
        sq_acc = fmaf(f1.y, f1.y, sq_acc);
        sq_acc = fmaf(f2.x, f2.x, sq_acc);
        sq_acc = fmaf(f2.y, f2.y, sq_acc);
        sq_acc = fmaf(f3.x, f3.x, sq_acc);
        sq_acc = fmaf(f3.y, f3.y, sq_acc);
    };

    // Prologue: load stage 0 into buffer 0.
    if (res0 != nullptr) unpack_store(0, warp, ld_cs_u4(res0 + lane), sq0);
    if (res1 != nullptr) unpack_store(0, warp + 12, ld_cs_u4(res1 + lane), sq1);
    __syncthreads();

    if (rm == M_TILE) {
        const bool has_r1 = (warp + 12 < M_TILE);
        for (int st = 0; st < k_steps; ++st) {
            const int cur = st & 1;
            const int nxt = cur ^ 1;
            const int jf0 = st * 64 + lane;
            const bool has_next = (st + 1 < k_steps);
            uint4 xq0_next, xq1_next;
            if (has_next) {
                const int j_next = (st + 1) * 32 + lane;
                xq0_next = ld_cs_u4(res0 + j_next);
                if (has_r1) xq1_next = ld_cs_u4(res1 + j_next);
            }
            {
                const float4 f0a = load_mhc_fn4<FN_FMT>(hc_fn_raw, warp, jf0, D);
                const float4 f1a = load_mhc_fn4<FN_FMT>(hc_fn_raw, warp + 12, jf0, D);
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                    const float4 xv = sm.x[cur][r][lane];
                    acc0[r] = fmaf(xv.x, f0a.x, acc0[r]);
                    acc0[r] = fmaf(xv.y, f0a.y, acc0[r]);
                    acc0[r] = fmaf(xv.z, f0a.z, acc0[r]);
                    acc0[r] = fmaf(xv.w, f0a.w, acc0[r]);
                    acc1[r] = fmaf(xv.x, f1a.x, acc1[r]);
                    acc1[r] = fmaf(xv.y, f1a.y, acc1[r]);
                    acc1[r] = fmaf(xv.z, f1a.z, acc1[r]);
                    acc1[r] = fmaf(xv.w, f1a.w, acc1[r]);
                }
            }
            {
                const float4 f0b = load_mhc_fn4<FN_FMT>(hc_fn_raw, warp, jf0 + 32, D);
                const float4 f1b = load_mhc_fn4<FN_FMT>(hc_fn_raw, warp + 12, jf0 + 32, D);
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                    const float4 xv = sm.x[cur][r][32 + lane];
                    acc0[r] = fmaf(xv.x, f0b.x, acc0[r]);
                    acc0[r] = fmaf(xv.y, f0b.y, acc0[r]);
                    acc0[r] = fmaf(xv.z, f0b.z, acc0[r]);
                    acc0[r] = fmaf(xv.w, f0b.w, acc0[r]);
                    acc1[r] = fmaf(xv.x, f1b.x, acc1[r]);
                    acc1[r] = fmaf(xv.y, f1b.y, acc1[r]);
                    acc1[r] = fmaf(xv.z, f1b.z, acc1[r]);
                    acc1[r] = fmaf(xv.w, f1b.w, acc1[r]);
                }
            }
            if (has_next) {
                unpack_store(nxt, warp, xq0_next, sq0);
                if (has_r1) unpack_store(nxt, warp + 12, xq1_next, sq1);
                __syncthreads();
            }
        }
    } else {
        for (int st = 0; st < k_steps; ++st) {
            const int cur = st & 1;
            const int nxt = cur ^ 1;
            const int jf0 = st * 64 + lane;
            const bool has_next = (st + 1 < k_steps);
            uint4 xq0_next, xq1_next;
            if (has_next) {
                const int j_next = (st + 1) * 32 + lane;
                if (res0 != nullptr) xq0_next = ld_cs_u4(res0 + j_next);
                if (res1 != nullptr) xq1_next = ld_cs_u4(res1 + j_next);
            }
            {
                const float4 f0a = load_mhc_fn4<FN_FMT>(hc_fn_raw, warp, jf0, D);
                const float4 f1a = load_mhc_fn4<FN_FMT>(hc_fn_raw, warp + 12, jf0, D);
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                    if (r >= rm) break;
                    const float4 xv = sm.x[cur][r][lane];
                    acc0[r] = fmaf(xv.x, f0a.x, acc0[r]);
                    acc0[r] = fmaf(xv.y, f0a.y, acc0[r]);
                    acc0[r] = fmaf(xv.z, f0a.z, acc0[r]);
                    acc0[r] = fmaf(xv.w, f0a.w, acc0[r]);
                    acc1[r] = fmaf(xv.x, f1a.x, acc1[r]);
                    acc1[r] = fmaf(xv.y, f1a.y, acc1[r]);
                    acc1[r] = fmaf(xv.z, f1a.z, acc1[r]);
                    acc1[r] = fmaf(xv.w, f1a.w, acc1[r]);
                }
            }
            {
                const float4 f0b = load_mhc_fn4<FN_FMT>(hc_fn_raw, warp, jf0 + 32, D);
                const float4 f1b = load_mhc_fn4<FN_FMT>(hc_fn_raw, warp + 12, jf0 + 32, D);
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                    if (r >= rm) break;
                    const float4 xv = sm.x[cur][r][32 + lane];
                    acc0[r] = fmaf(xv.x, f0b.x, acc0[r]);
                    acc0[r] = fmaf(xv.y, f0b.y, acc0[r]);
                    acc0[r] = fmaf(xv.z, f0b.z, acc0[r]);
                    acc0[r] = fmaf(xv.w, f0b.w, acc0[r]);
                    acc1[r] = fmaf(xv.x, f1b.x, acc1[r]);
                    acc1[r] = fmaf(xv.y, f1b.y, acc1[r]);
                    acc1[r] = fmaf(xv.z, f1b.z, acc1[r]);
                    acc1[r] = fmaf(xv.w, f1b.w, acc1[r]);
                }
            }
            if (has_next) {
                if (res0 != nullptr) unpack_store(nxt, warp, xq0_next, sq0);
                if (res1 != nullptr) unpack_store(nxt, warp + 12, xq1_next, sq1);
                __syncthreads();
            }
        }
    }
    __syncthreads();

#pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
        if (r >= rm) break;
        float v0 = acc0[r], v1 = acc1[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v0 += __shfl_xor_sync(0xffffffffu, v0, off);
            v1 += __shfl_xor_sync(0xffffffffu, v1, off);
        }
        if (lane == 0) {
            if constexpr (FN_FMT == 2) {
                v0 *= hc_fn_scale[warp];
                v1 *= hc_fn_scale[warp + 12];
            }
            sm.mix[r * 25 + warp] = v0;
            sm.mix[r * 25 + warp + 12] = v1;
        }
    }
    if (res0 != nullptr) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq0 += __shfl_xor_sync(0xffffffffu, sq0, off);
        if (lane == 0) sm.mix[warp * 25 + 24] = sq0;
    }
    if (res1 != nullptr) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) sq1 += __shfl_xor_sync(0xffffffffu, sq1, off);
        if (lane == 0) sm.mix[(warp + 12) * 25 + 24] = sq1;
    }
    __syncthreads();

    // 16-lane warp-parallel Sinkhorn-Knopp finalize (24 half-warps = all M_TILE rows in 1 wave!).
    const int half_warp = tid >> 4;
    if (half_warp < rm) {
        mhc_sinkhorn_finalize_hc4_warp16(sm.mix + half_warp * 25, hc_scale, hc_base, out_pre, out_post, out_comb,
                                         r0 + half_warp, D, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters, lane);
    }
}

// Single-kernel bit-exact fused prefill mHC boundary (`mhc_post_collapse_norm` + next sublayer's
// `mhc_compute_mixes`) for `hc == 4, (H & 127) == 0`, 16B aligned:
// - `256` threads (8 warps -> `128` regs/thread @ 2 CTAs/SM = `96` CTAs on 48-SM GB10, ZERO spills!),
//   `M_TILE = 22` rows/CTA (`ceil(2048 / 22) = 94` CTAs = 98% of 1 single wave; `ceil(8192 / 22) = 373` = 3.89 waves!).
// - Full-warp 32-lane coalesced producer (`uint2` = 256B streaming bursts, only 14 live regs) writing
//   compact BF16 `uint2 sm.x[22][128]` (`22.0 KiB` SMEM) + streaming `st_stream_u2` to `residual_out`
//   (or skipped when `residual_out == nullptr`), paired with 32-lane contiguous 512B coalesced `__ldg` loads
//   on `hc_fn` (`3` mix rows/warp, 1 stream `o` at a time -> ZERO bank conflicts, ZERO register spills!).
// - Eliminates full DRAM re-read of `residual_out` (`-83.9 MB`/boundary @ `T=2048`, `-335.5 MB`/boundary @ `T=8192`).
// - Exact IEEE FP32 accumulation (ZERO TF32), bit-exact `residual_out` matching `mhc_post_collapse_*`.
template <bool TP2_PART>
__global__ void __launch_bounds__(256, 2) mhc_post_collapse_norm_and_mixes_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ comb,
    const float* __restrict__ post,
    const float* __restrict__ pre,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ residual_out,
    __nv_bfloat16* __restrict__ layer_input,
    const float* __restrict__ hc_fn,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    float* __restrict__ out_part,
    int rows,
    int H,
    int tp_rank,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters) {
    constexpr int M_TILE = 22;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;  // 0..7 (each warp owns 3 mix rows: warp, warp+8, warp+16)
    const int lane = tid & 31;
    const int r0 = static_cast<int>(blockIdx.x) * M_TILE;
    if (r0 >= rows) return;
    const int rm = (rows - r0) < M_TILE ? (rows - r0) : M_TILE;
    const int D = 4 * H;
    const int D_fn = TP2_PART ? (2 * H) : D;
    const int o_start = TP2_PART ? (tp_rank * 2) : 0;
    const int o_end = TP2_PART ? (o_start + 2) : 4;
    const int H4 = H >> 2;
    const int H8 = H >> 3;
    const int n_cblk = H >> 7;  // 128-col blocks across all 4 streams (32 lanes x 4 BF16/stream)

    union Smem {
        uint2 x[M_TILE][128];  // 22 * 128 * 8 B = 22,528 B (22.0 KiB! -> 24.2 KiB total SMEM)
        float mix[M_TILE * 25];
    };
    __shared__ __align__(16) Smem sm;
    __shared__ float sm_cm[M_TILE][16];
    __shared__ float sm_pm[M_TILE][4];
    __shared__ float sm_qm[M_TILE][4];
    __shared__ float sm_col_scale[M_TILE];

    for (int idx = tid; idx < rm * 16; idx += 256) {
        const int r = idx >> 4;
        const int c = idx & 15;
        sm_cm[r][c] = __ldg(comb + static_cast<size_t>(r0 + r) * 16 + c);
    }
    if (tid < rm * 4) {
        const int r = tid >> 2;
        const int c = tid & 3;
        sm_pm[r][c] = __ldg(post + static_cast<size_t>(r0 + r) * 4 + c);
        sm_qm[r][c] = __ldg(pre + static_cast<size_t>(r0 + r) * 4 + c);
    }
    __syncthreads();

    const float4* fn0 = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(warp) * D_fn);
    const float4* fn1 = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(warp + 8) * D_fn);
    const float4* fn2 = reinterpret_cast<const float4*>(hc_fn + static_cast<size_t>(warp + 16) * D_fn);

    float acc0[M_TILE], acc1[M_TILE], acc2[M_TILE];
#pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
        acc0[r] = 0.f;
        acc1[r] = 0.f;
        acc2[r] = 0.f;
    }
    float col_sq0 = 0.f, col_sq1 = 0.f, col_sq2 = 0.f;
    float res_sq0 = 0.f, res_sq1 = 0.f, res_sq2 = 0.f;

    auto produce_row = [&](int r, int idx4, float& csq, float& rsq) {
        const size_t row_abs = static_cast<size_t>(r0 + r);
        const uint2 xa = ld_cs_u2(reinterpret_cast<const uint2*>(x + row_abs * H) + idx4);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xa);
        const __nv_bfloat16* res_r = residual + row_abs * D;
        uint2 ra[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ra[i] = ld_cs_u2(reinterpret_cast<const uint2*>(res_r + static_cast<size_t>(i) * H) + idx4);
        }
        __nv_bfloat16* rout_r = (residual_out != nullptr) ? (residual_out + row_abs * D) : nullptr;
        float2 col_f[2] = {{0.f, 0.f}, {0.f, 0.f}};
#pragma unroll 1
        for (int o = 0; o < 4; ++o) {
            const float pm_o = sm_pm[r][o];
            const float qm_o = sm_qm[r][o];
            const float cm0 = sm_cm[r][0 * 4 + o];
            const float cm1 = sm_cm[r][1 * 4 + o];
            const float cm2 = sm_cm[r][2 * 4 + o];
            const float cm3 = sm_cm[r][3 * 4 + o];
            uint2 out_o;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_o);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float2 xf = __bfloat1622float2(xp[k]);
                const float2 r0f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&ra[0])[k]);
                const float2 r1f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&ra[1])[k]);
                const float2 r2f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&ra[2])[k]);
                const float2 r3f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&ra[3])[k]);
                float v0 = pm_o * xf.x;
                float v1 = pm_o * xf.y;
                v0 = fmaf(cm0, r0f.x, v0);
                v1 = fmaf(cm0, r0f.y, v1);
                v0 = fmaf(cm1, r1f.x, v0);
                v1 = fmaf(cm1, r1f.y, v1);
                v0 = fmaf(cm2, r2f.x, v0);
                v1 = fmaf(cm2, r2f.y, v1);
                v0 = fmaf(cm3, r3f.x, v0);
                v1 = fmaf(cm3, r3f.y, v1);
                const __nv_bfloat162 ob = __floats2bfloat162_rn(v0, v1);
                op[k] = ob;
                const float2 of = __bfloat1622float2(ob);
                col_f[k].x = fmaf(qm_o, of.x, col_f[k].x);
                col_f[k].y = fmaf(qm_o, of.y, col_f[k].y);
                if (!TP2_PART || (o >= o_start && o < o_end)) {
                    rsq = fmaf(of.x, of.x, rsq);
                    rsq = fmaf(of.y, of.y, rsq);
                }
            }
            sm.x[r][o * 32 + lane] = out_o;
            if (rout_r != nullptr) {
                st_stream_u2(reinterpret_cast<uint2*>(rout_r + static_cast<size_t>(o) * H) + idx4, out_o);
            }
        }
        uint2 cv;
        __nv_bfloat162* cp = reinterpret_cast<__nv_bfloat162*>(&cv);
#pragma unroll
        for (int k = 0; k < 2; ++k) {
            const __nv_bfloat162 cb = __floats2bfloat162_rn(col_f[k].x, col_f[k].y);
            cp[k] = cb;
            const float2 cf = __bfloat1622float2(cb);
            csq = fmaf(cf.x, cf.x, csq);
            csq = fmaf(cf.y, cf.y, csq);
        }
        reinterpret_cast<uint2*>(layer_input + row_abs * H)[idx4] = cv;
    };

#pragma unroll 1
    for (int c_blk = 0; c_blk < n_cblk; ++c_blk) {
        const int idx4 = c_blk * 32 + lane;
        // Producer: 8 warps x up to 3 rows = 22 rows, scalar accumulators -> 0 B stack frame, 0/0 spills!
        if (warp < rm) produce_row(warp, idx4, col_sq0, res_sq0);
        if (warp + 8 < rm) produce_row(warp + 8, idx4, col_sq1, res_sq1);
        if (warp + 16 < rm) produce_row(warp + 16, idx4, col_sq2, res_sq2);
        __syncthreads();

        // Consumer: 32-lane contiguous 512B coalesced `__ldg` loads on `hc_fn`, 1 stream `o` at a time.
#pragma unroll 1
        for (int o = o_start; o < o_end; ++o) {
            const int j_fn = (o - o_start) * H4 + idx4;
            const int sm_col = o * 32 + lane;
            const float4 f0 = __ldg(fn0 + j_fn);
            const float4 f1 = __ldg(fn1 + j_fn);
            const float4 f2 = __ldg(fn2 + j_fn);
            if (rm == M_TILE) {
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                    const uint2 xq = sm.x[r][sm_col];
                    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.x));
                    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.y));
                    acc0[r] = fmaf(x0.x, f0.x, acc0[r]);
                    acc0[r] = fmaf(x0.y, f0.y, acc0[r]);
                    acc0[r] = fmaf(x1.x, f0.z, acc0[r]);
                    acc0[r] = fmaf(x1.y, f0.w, acc0[r]);
                    acc1[r] = fmaf(x0.x, f1.x, acc1[r]);
                    acc1[r] = fmaf(x0.y, f1.y, acc1[r]);
                    acc1[r] = fmaf(x1.x, f1.z, acc1[r]);
                    acc1[r] = fmaf(x1.y, f1.w, acc1[r]);
                    acc2[r] = fmaf(x0.x, f2.x, acc2[r]);
                    acc2[r] = fmaf(x0.y, f2.y, acc2[r]);
                    acc2[r] = fmaf(x1.x, f2.z, acc2[r]);
                    acc2[r] = fmaf(x1.y, f2.w, acc2[r]);
                }
            } else {
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                    if (r >= rm) break;
                    const uint2 xq = sm.x[r][sm_col];
                    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.x));
                    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.y));
                    acc0[r] = fmaf(x0.x, f0.x, acc0[r]);
                    acc0[r] = fmaf(x0.y, f0.y, acc0[r]);
                    acc0[r] = fmaf(x1.x, f0.z, acc0[r]);
                    acc0[r] = fmaf(x1.y, f0.w, acc0[r]);
                    acc1[r] = fmaf(x0.x, f1.x, acc1[r]);
                    acc1[r] = fmaf(x0.y, f1.y, acc1[r]);
                    acc1[r] = fmaf(x1.x, f1.z, acc1[r]);
                    acc1[r] = fmaf(x1.y, f1.w, acc1[r]);
                    acc2[r] = fmaf(x0.x, f2.x, acc2[r]);
                    acc2[r] = fmaf(x0.y, f2.y, acc2[r]);
                    acc2[r] = fmaf(x1.x, f2.z, acc2[r]);
                    acc2[r] = fmaf(x1.y, f2.w, acc2[r]);
                }
            }
        }
        if (c_blk + 1 < n_cblk) __syncthreads();
    }
    __syncthreads();

    // Full 32-lane warp reduction for per-row `col_sq` and `res_sq` (0 B stack frame!).
    auto reduce_sq = [&](int r, float csq, float rsq) {
        if (r < rm) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                csq += __shfl_xor_sync(0xffffffffu, csq, off);
                rsq += __shfl_xor_sync(0xffffffffu, rsq, off);
            }
            if (lane == 0) {
                sm_col_scale[r] = rsqrtf(csq / static_cast<float>(H) + rms_eps);
                sm.mix[r * 25 + 24] = rsq;
            }
        }
    };
    reduce_sq(warp, col_sq0, res_sq0);
    reduce_sq(warp + 8, col_sq1, res_sq1);
    reduce_sq(warp + 16, col_sq2, res_sq2);

#pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
        if (r >= rm) break;
        float v0 = acc0[r], v1 = acc1[r], v2 = acc2[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v0 += __shfl_xor_sync(0xffffffffu, v0, off);
            v1 += __shfl_xor_sync(0xffffffffu, v1, off);
            v2 += __shfl_xor_sync(0xffffffffu, v2, off);
        }
        if (lane == 0) {
            sm.mix[r * 25 + warp] = v0;
            sm.mix[r * 25 + warp + 8] = v1;
            sm.mix[r * 25 + warp + 16] = v2;
        }
    }
    __syncthreads();

    // Scale L2-resident `layer_input` rows by `sm_col_scale[r] * norm_w` (16B vectorized).
    const uint4* w4 = reinterpret_cast<const uint4*>(norm_w);
    for (int r = warp; r < rm; r += 8) {
        const float scale = sm_col_scale[r];
        uint4* li_row = reinterpret_cast<uint4*>(layer_input + static_cast<size_t>(r0 + r) * H);
        for (int idx8 = lane; idx8 < H8; idx8 += 32) {
            const uint4 cv = li_row[idx8];
            const uint4 wq = __ldg(w4 + idx8);
            const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&cv);
            const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wq);
            uint4 ov;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 cf = __bfloat1622float2(cp[k]);
                const float2 wf = __bfloat1622float2(wp[k]);
                op[k] = __floats2bfloat162_rn(cf.x * scale * wf.x, cf.y * scale * wf.y);
            }
            li_row[idx8] = ov;
        }
    }

    if constexpr (TP2_PART) {
        const int out_entries = rm * MHC_TP2_PART_STRIDE;
        float* out_base = out_part + static_cast<size_t>(r0) * MHC_TP2_PART_STRIDE;
        for (int idx = tid; idx < out_entries; idx += 256) {
            const int r = idx / MHC_TP2_PART_STRIDE;
            const int c = idx - r * MHC_TP2_PART_STRIDE;
            out_base[idx] = (c < 25) ? sm.mix[r * 25 + c] : 0.f;
        }
    } else {
        // 16-lane warp-parallel 20-iter Sinkhorn-Knopp finalize (16 half-warps -> 2 passes cover all 22 rows).
        const int half_warp = tid >> 4;
        for (int r = half_warp; r < rm; r += 16) {
            mhc_sinkhorn_finalize_hc4_warp16(sm.mix + r * 25, hc_scale, hc_base, out_pre, out_post, out_comb, r0 + r, D,
                                             rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters, lane);
        }
    }
}

// Fused prefill `mhc_post_update` + FP8 `mhc_compute_mixes` (`hc == 4, (H & 127) == 0`).
// Keeps updated `residual_out` in SMEM while streaming into FP8 mix GEMV + Sinkhorn finalize.
__global__ void __launch_bounds__(256, 2) mhc_post_update_and_mixes_fp8_prefill_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ comb,
    const float* __restrict__ post,
    __nv_bfloat16* __restrict__ residual_out,
    const void* __restrict__ hc_fn_fp8,
    const float* __restrict__ hc_fn_scale,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int rows,
    int H,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters) {
    constexpr int M_TILE = 22;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = static_cast<int>(blockIdx.x) * M_TILE;
    if (r0 >= rows) return;
    const int rm = (rows - r0) < M_TILE ? (rows - r0) : M_TILE;
    const int D = 4 * H;
    const int H4 = H >> 2;
    const int n_cblk = H >> 7;

    union Smem {
        uint2 x[M_TILE][128];
        float mix[M_TILE * 25];
    };
    __shared__ __align__(16) Smem sm;
    __shared__ float sm_cm[M_TILE][16];
    __shared__ float sm_pm[M_TILE][4];

    for (int idx = tid; idx < rm * 16; idx += 256) {
        const int r = idx >> 4;
        const int c = idx & 15;
        sm_cm[r][c] = __ldg(comb + static_cast<size_t>(r0 + r) * 16 + c);
    }
    if (tid < rm * 4) {
        const int r = tid >> 2;
        const int c = tid & 3;
        sm_pm[r][c] = __ldg(post + static_cast<size_t>(r0 + r) * 4 + c);
    }
    __syncthreads();

    float acc0[M_TILE], acc1[M_TILE], acc2[M_TILE];
#pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
        acc0[r] = 0.f;
        acc1[r] = 0.f;
        acc2[r] = 0.f;
    }
    float res_sq0 = 0.f, res_sq1 = 0.f, res_sq2 = 0.f;

    auto produce_row = [&](int r, int idx4, float& rsq) {
        const size_t row_abs = static_cast<size_t>(r0 + r);
        const uint2 xa = ld_cs_u2(reinterpret_cast<const uint2*>(x + row_abs * H) + idx4);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xa);
        const __nv_bfloat16* res_r = residual + row_abs * D;
        uint2 ra[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            ra[i] = ld_cs_u2(reinterpret_cast<const uint2*>(res_r + static_cast<size_t>(i) * H) + idx4);
        }
        __nv_bfloat16* rout_r = residual_out + row_abs * D;
#pragma unroll 1
        for (int o = 0; o < 4; ++o) {
            const float pm_o = sm_pm[r][o];
            const float cm0 = sm_cm[r][0 * 4 + o];
            const float cm1 = sm_cm[r][1 * 4 + o];
            const float cm2 = sm_cm[r][2 * 4 + o];
            const float cm3 = sm_cm[r][3 * 4 + o];
            uint2 out_o;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&out_o);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const float2 xf = __bfloat1622float2(xp[k]);
                const float2 r0f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&ra[0])[k]);
                const float2 r1f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&ra[1])[k]);
                const float2 r2f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&ra[2])[k]);
                const float2 r3f = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(&ra[3])[k]);
                float v0 = pm_o * xf.x;
                float v1 = pm_o * xf.y;
                v0 = fmaf(cm0, r0f.x, v0);
                v1 = fmaf(cm0, r0f.y, v1);
                v0 = fmaf(cm1, r1f.x, v0);
                v1 = fmaf(cm1, r1f.y, v1);
                v0 = fmaf(cm2, r2f.x, v0);
                v1 = fmaf(cm2, r2f.y, v1);
                v0 = fmaf(cm3, r3f.x, v0);
                v1 = fmaf(cm3, r3f.y, v1);
                const __nv_bfloat162 ob = __floats2bfloat162_rn(v0, v1);
                op[k] = ob;
                const float2 of = __bfloat1622float2(ob);
                rsq = fmaf(of.x, of.x, rsq);
                rsq = fmaf(of.y, of.y, rsq);
            }
            sm.x[r][o * 32 + lane] = out_o;
            st_stream_u2(reinterpret_cast<uint2*>(rout_r + static_cast<size_t>(o) * H) + idx4, out_o);
        }
    };

#pragma unroll 1
    for (int c_blk = 0; c_blk < n_cblk; ++c_blk) {
        const int idx4 = c_blk * 32 + lane;
        if (warp < rm) produce_row(warp, idx4, res_sq0);
        if (warp + 8 < rm) produce_row(warp + 8, idx4, res_sq1);
        if (warp + 16 < rm) produce_row(warp + 16, idx4, res_sq2);
        __syncthreads();

#pragma unroll 1
        for (int o = 0; o < 4; ++o) {
            const int j_fn = o * H4 + idx4;
            const int sm_col = o * 32 + lane;
            const float4 f0 = load_mhc_fn4<2>(hc_fn_fp8, warp, j_fn, D);
            const float4 f1 = load_mhc_fn4<2>(hc_fn_fp8, warp + 8, j_fn, D);
            const float4 f2 = load_mhc_fn4<2>(hc_fn_fp8, warp + 16, j_fn, D);
            if (rm == M_TILE) {
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                    const uint2 xq = sm.x[r][sm_col];
                    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.x));
                    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.y));
                    acc0[r] = fmaf(x0.x, f0.x, acc0[r]);
                    acc0[r] = fmaf(x0.y, f0.y, acc0[r]);
                    acc0[r] = fmaf(x1.x, f0.z, acc0[r]);
                    acc0[r] = fmaf(x1.y, f0.w, acc0[r]);
                    acc1[r] = fmaf(x0.x, f1.x, acc1[r]);
                    acc1[r] = fmaf(x0.y, f1.y, acc1[r]);
                    acc1[r] = fmaf(x1.x, f1.z, acc1[r]);
                    acc1[r] = fmaf(x1.y, f1.w, acc1[r]);
                    acc2[r] = fmaf(x0.x, f2.x, acc2[r]);
                    acc2[r] = fmaf(x0.y, f2.y, acc2[r]);
                    acc2[r] = fmaf(x1.x, f2.z, acc2[r]);
                    acc2[r] = fmaf(x1.y, f2.w, acc2[r]);
                }
            } else {
#pragma unroll
                for (int r = 0; r < M_TILE; ++r) {
                    if (r >= rm) break;
                    const uint2 xq = sm.x[r][sm_col];
                    const float2 x0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.x));
                    const float2 x1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.y));
                    acc0[r] = fmaf(x0.x, f0.x, acc0[r]);
                    acc0[r] = fmaf(x0.y, f0.y, acc0[r]);
                    acc0[r] = fmaf(x1.x, f0.z, acc0[r]);
                    acc0[r] = fmaf(x1.y, f0.w, acc0[r]);
                    acc1[r] = fmaf(x0.x, f1.x, acc1[r]);
                    acc1[r] = fmaf(x0.y, f1.y, acc1[r]);
                    acc1[r] = fmaf(x1.x, f1.z, acc1[r]);
                    acc1[r] = fmaf(x1.y, f1.w, acc1[r]);
                    acc2[r] = fmaf(x0.x, f2.x, acc2[r]);
                    acc2[r] = fmaf(x0.y, f2.y, acc2[r]);
                    acc2[r] = fmaf(x1.x, f2.z, acc2[r]);
                    acc2[r] = fmaf(x1.y, f2.w, acc2[r]);
                }
            }
        }
        if (c_blk + 1 < n_cblk) __syncthreads();
    }
    __syncthreads();

    auto reduce_rsq = [&](int r, float rsq) {
        if (r < rm) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                rsq += __shfl_xor_sync(0xffffffffu, rsq, off);
            }
            if (lane == 0) {
                sm.mix[r * 25 + 24] = rsq;
            }
        }
    };
    reduce_rsq(warp, res_sq0);
    reduce_rsq(warp + 8, res_sq1);
    reduce_rsq(warp + 16, res_sq2);

    const float s0 = __ldg(hc_fn_scale + warp);
    const float s1 = __ldg(hc_fn_scale + warp + 8);
    const float s2 = __ldg(hc_fn_scale + warp + 16);
#pragma unroll
    for (int r = 0; r < M_TILE; ++r) {
        if (r >= rm) break;
        float v0 = acc0[r], v1 = acc1[r], v2 = acc2[r];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v0 += __shfl_xor_sync(0xffffffffu, v0, off);
            v1 += __shfl_xor_sync(0xffffffffu, v1, off);
            v2 += __shfl_xor_sync(0xffffffffu, v2, off);
        }
        if (lane == 0) {
            sm.mix[r * 25 + warp] = v0 * s0;
            sm.mix[r * 25 + warp + 8] = v1 * s1;
            sm.mix[r * 25 + warp + 16] = v2 * s2;
        }
    }
    __syncthreads();

    const int half_warp = tid >> 4;
    for (int r = half_warp; r < rm; r += 16) {
        mhc_sinkhorn_finalize_hc4_warp16(sm.mix + r * 25, hc_scale, hc_base, out_pre, out_post, out_comb, r0 + r, D,
                                         rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters, lane);
    }
}

// General 1-CTA-per-row fallback for prefill (`rows > 32`) or `hc != 4`.
template <int FN_FMT = 0>
__global__ void __launch_bounds__(256) mhc_compute_mixes_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const void* __restrict__ hc_fn_raw,
    const float* __restrict__ hc_fn_scale,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int H,
    int hc,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters) {
    griddep_wait();
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D = hc * H;
    const int mix_size = hc * (hc + 2);
    const __nv_bfloat16* rrow = residual + static_cast<size_t>(t) * D;

    extern __shared__ float smem_f[];
    float* mixes = smem_f;
    float* red = smem_f + mix_size;

    float sq = 0.f;
    for (int i = tid; i < D; i += blockDim.x) {
        const float v = __bfloat162float(rrow[i]);
        sq = fmaf(v, v, sq);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        for (int w = 0; w < 8; ++w) tot += red[w];
        red[0] = rsqrtf(tot / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();
    const float rms = red[0];

    for (int m = warp; m < mix_size; m += 8) {
        float acc = 0.f;
        if constexpr (FN_FMT == 2) {
            const uint8_t* fn_row = reinterpret_cast<const uint8_t*>(hc_fn_raw) + static_cast<size_t>(m) * D;
            if ((D & 3) == 0 && (reinterpret_cast<uintptr_t>(rrow) & 7) == 0 &&
                (reinterpret_cast<uintptr_t>(fn_row) & 3) == 0) {
                const int D4 = D >> 2;
                const uint2* rv = reinterpret_cast<const uint2*>(rrow);
                const uint32_t* fv = reinterpret_cast<const uint32_t*>(fn_row);
                for (int j = lane; j < D4; j += 32) {
                    const uint2 xq = __ldg(rv + j);
                    const uint32_t fp = __ldcs(fv + j);
                    const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.x));
                    const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.y));
                    const float2 f01 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(fp & 0xffffu), __NV_E4M3)));
                    const float2 f23 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(fp >> 16), __NV_E4M3)));
                    acc = fmaf(x01.x, f01.x, acc);
                    acc = fmaf(x01.y, f01.y, acc);
                    acc = fmaf(x23.x, f23.x, acc);
                    acc = fmaf(x23.y, f23.y, acc);
                }
            } else {
                for (int i = lane; i < D; i += 32) {
                    const float fv = __half2float(__half(__nv_cvt_fp8_to_halfraw(fn_row[i], __NV_E4M3)));
                    acc = fmaf(__bfloat162float(rrow[i]), fv, acc);
                }
            }
        } else if constexpr (FN_FMT == 1) {
            const __nv_bfloat16* fn_row = reinterpret_cast<const __nv_bfloat16*>(hc_fn_raw) + static_cast<size_t>(m) * D;
            if ((D & 3) == 0 && (reinterpret_cast<uintptr_t>(rrow) & 7) == 0 &&
                (reinterpret_cast<uintptr_t>(fn_row) & 7) == 0) {
                const int D4 = D >> 2;
                const uint2* rv = reinterpret_cast<const uint2*>(rrow);
                const uint2* fv = reinterpret_cast<const uint2*>(fn_row);
                for (int j = lane; j < D4; j += 32) {
                    const uint2 xq = __ldg(rv + j);
                    const uint2 fq = __ldcs(fv + j);
                    const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.x));
                    const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.y));
                    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&fq.x));
                    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&fq.y));
                    acc = fmaf(x01.x, f01.x, acc);
                    acc = fmaf(x01.y, f01.y, acc);
                    acc = fmaf(x23.x, f23.x, acc);
                    acc = fmaf(x23.y, f23.y, acc);
                }
            } else {
                for (int i = lane; i < D; i += 32) {
                    acc = fmaf(__bfloat162float(rrow[i]), __bfloat162float(fn_row[i]), acc);
                }
            }
        } else {
            const float* fn_row = reinterpret_cast<const float*>(hc_fn_raw) + static_cast<size_t>(m) * D;
            if ((D & 3) == 0 && (reinterpret_cast<uintptr_t>(rrow) & 7) == 0 &&
                (reinterpret_cast<uintptr_t>(fn_row) & 15) == 0) {
                const int D4 = D >> 2;
                const uint2* rv = reinterpret_cast<const uint2*>(rrow);
                const float4* fv = reinterpret_cast<const float4*>(fn_row);
                for (int j = lane; j < D4; j += 32) {
                    const uint2 xq = __ldg(rv + j);
                    const float4 fq = __ldcs(fv + j);
                    const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.x));
                    const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xq.y));
                    acc = fmaf(x01.x, fq.x, acc);
                    acc = fmaf(x01.y, fq.y, acc);
                    acc = fmaf(x23.x, fq.z, acc);
                    acc = fmaf(x23.y, fq.w, acc);
                }
            } else {
                for (int i = lane; i < D; i += 32) {
                    acc = fmaf(__bfloat162float(rrow[i]), fn_row[i], acc);
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) {
            if constexpr (FN_FMT == 2) acc *= hc_fn_scale[m];
            mixes[m] = acc * rms;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const float s0 = hc_scale[0];
        const float s1 = hc_scale[1];
        const float s2 = hc_scale[2];
        for (int j = 0; j < hc; ++j) {
            const float vp = mixes[j] * s0 + hc_base[j];
            out_pre[t * hc + j] = (1.f / (1.f + expf(-vp))) + hc_eps;
            const float vq = mixes[hc + j] * s1 + hc_base[hc + j];
            out_post[t * hc + j] = (1.f / (1.f + expf(-vq))) * hc_post_alpha;
        }
        float* cm = mixes + 2 * hc;
        for (int j = 0; j < hc; ++j) {
            float rmax = -INFINITY;
            for (int k = 0; k < hc; ++k) {
                const float v = cm[j * hc + k] * s2 + hc_base[2 * hc + j * hc + k];
                cm[j * hc + k] = v;
                if (v > rmax) rmax = v;
            }
            float rsum = 0.f;
            for (int k = 0; k < hc; ++k) {
                const float e = expf(cm[j * hc + k] - rmax);
                cm[j * hc + k] = e;
                rsum += e;
            }
            for (int k = 0; k < hc; ++k) cm[j * hc + k] = cm[j * hc + k] / rsum + hc_eps;
        }
        for (int k = 0; k < hc; ++k) {
            float csum = 0.f;
            for (int j = 0; j < hc; ++j) csum += cm[j * hc + k];
            const float inv = 1.f / (csum + hc_eps);
            for (int j = 0; j < hc; ++j) cm[j * hc + k] *= inv;
        }
        for (int it = 1; it < sinkhorn_iters; ++it) {
            for (int j = 0; j < hc; ++j) {
                float rsum = 0.f;
                for (int k = 0; k < hc; ++k) rsum += cm[j * hc + k];
                const float inv = 1.f / (rsum + hc_eps);
                for (int k = 0; k < hc; ++k) cm[j * hc + k] *= inv;
            }
            for (int k = 0; k < hc; ++k) {
                float csum = 0.f;
                for (int j = 0; j < hc; ++j) csum += cm[j * hc + k];
                const float inv = 1.f / (csum + hc_eps);
                for (int j = 0; j < hc; ++j) cm[j * hc + k] *= inv;
            }
        }
        float* dst = out_comb + static_cast<size_t>(t) * hc * hc;
        for (int i = 0; i < hc * hc; ++i) dst[i] = cm[i];
    }
}

// Vectorized 128-bit `uint4` single-pass `mhc_head_collapse` for `hc == 4, (H & 7) == 0` (16B aligned).
__global__ void __launch_bounds__(256) mhc_head_collapse_hc4_vec8_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ hc_head_fn,
    const float* __restrict__ hc_head_scale,
    const float* __restrict__ hc_head_base,
    __nv_bfloat16* __restrict__ out,
    int H,
    float rms_eps,
    float hc_eps) {
    griddep_wait();
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D = 4 * H;
    const int D8 = D >> 3;
    const int H8 = H >> 3;
    const __nv_bfloat16* rrow = residual + static_cast<size_t>(t) * D;
    const uint4* r4 = reinterpret_cast<const uint4*>(rrow);
    const float4* fn0 = reinterpret_cast<const float4*>(hc_head_fn);
    const float4* fn1 = reinterpret_cast<const float4*>(hc_head_fn + static_cast<size_t>(D));
    const float4* fn2 = reinterpret_cast<const float4*>(hc_head_fn + static_cast<size_t>(2) * D);
    const float4* fn3 = reinterpret_cast<const float4*>(hc_head_fn + static_cast<size_t>(3) * D);

    float sq = 0.f, a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    for (int idx = tid; idx < D8; idx += 256) {
        const uint4 xq = ld_stream_u4(r4 + idx);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xq);
        const float2 p0 = __bfloat1622float2(xp[0]);
        const float2 p1 = __bfloat1622float2(xp[1]);
        const float2 p2 = __bfloat1622float2(xp[2]);
        const float2 p3 = __bfloat1622float2(xp[3]);
        sq = fmaf(p0.x, p0.x, sq);
        sq = fmaf(p0.y, p0.y, sq);
        sq = fmaf(p1.x, p1.x, sq);
        sq = fmaf(p1.y, p1.y, sq);
        sq = fmaf(p2.x, p2.x, sq);
        sq = fmaf(p2.y, p2.y, sq);
        sq = fmaf(p3.x, p3.x, sq);
        sq = fmaf(p3.y, p3.y, sq);

        const int j = idx * 2;
        auto acc_row = [&](const float4* fn, float& a) {
            const float4 f0 = __ldg(fn + j);
            const float4 f1 = __ldg(fn + j + 1);
            a = fmaf(p0.x, f0.x, a);
            a = fmaf(p0.y, f0.y, a);
            a = fmaf(p1.x, f0.z, a);
            a = fmaf(p1.y, f0.w, a);
            a = fmaf(p2.x, f1.x, a);
            a = fmaf(p2.y, f1.y, a);
            a = fmaf(p3.x, f1.z, a);
            a = fmaf(p3.y, f1.w, a);
        };
        acc_row(fn0, a0);
        acc_row(fn1, a1);
        acc_row(fn2, a2);
        acc_row(fn3, a3);
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, off);
        a0 += __shfl_xor_sync(0xffffffffu, a0, off);
        a1 += __shfl_xor_sync(0xffffffffu, a1, off);
        a2 += __shfl_xor_sync(0xffffffffu, a2, off);
        a3 += __shfl_xor_sync(0xffffffffu, a3, off);
    }
    __shared__ float red[5][8];
    __shared__ float w_stream[4];
    if (lane == 0) {
        red[0][warp] = sq;
        red[1][warp] = a0;
        red[2][warp] = a1;
        red[3][warp] = a2;
        red[4][warp] = a3;
    }
    __syncthreads();
    if (tid == 0) {
        float tot[5] = {0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int k = 0; k < 5; ++k) {
#pragma unroll
            for (int w = 0; w < 8; ++w) tot[k] += red[k][w];
        }
        const float rms = rsqrtf(tot[0] / static_cast<float>(D) + rms_eps);
        const float sc = hc_head_scale[0];
#pragma unroll
        for (int m = 0; m < 4; ++m) {
            const float vp = tot[1 + m] * rms * sc + hc_head_base[m];
            w_stream[m] = (1.f / (1.f + expf(-vp))) + hc_eps;
        }
    }
    __syncthreads();

    const float w0 = w_stream[0], w1 = w_stream[1], w2 = w_stream[2], w3 = w_stream[3];
    uint4* o4 = reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * H);
    for (int idx = tid; idx < H8; idx += 256) {
        const uint4 x0 = ld_stream_u4(reinterpret_cast<const uint4*>(rrow) + idx);
        const uint4 x1 = ld_stream_u4(reinterpret_cast<const uint4*>(rrow + H) + idx);
        const uint4 x2 = ld_stream_u4(reinterpret_cast<const uint4*>(rrow + static_cast<size_t>(2) * H) + idx);
        const uint4 x3 = ld_stream_u4(reinterpret_cast<const uint4*>(rrow + static_cast<size_t>(3) * H) + idx);
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&x2);
        const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&x3);
        uint4 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f0 = __bfloat1622float2(p0[k]);
            const float2 f1 = __bfloat1622float2(p1[k]);
            const float2 f2 = __bfloat1622float2(p2[k]);
            const float2 f3 = __bfloat1622float2(p3[k]);
            const float s0 = fmaf(w3, f3.x, fmaf(w2, f2.x, fmaf(w1, f1.x, w0 * f0.x)));
            const float s1 = fmaf(w3, f3.y, fmaf(w2, f2.y, fmaf(w1, f1.y, w0 * f0.y)));
            op[k] = __floats2bfloat162_rn(s0, s1);
        }
        o4[idx] = ov;
    }
}

__global__ void __launch_bounds__(256) mhc_head_collapse_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ hc_head_fn,
    const float* __restrict__ hc_head_scale,
    const float* __restrict__ hc_head_base,
    __nv_bfloat16* __restrict__ out,
    int H,
    int hc,
    float rms_eps,
    float hc_eps) {
    griddep_wait();
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int D = hc * H;
    const __nv_bfloat16* rrow = residual + static_cast<size_t>(t) * D;

    __shared__ float red[8];
    __shared__ float w_stream[16];

    float sq = 0.f;
    for (int i = tid; i < D; i += blockDim.x) {
        const float v = __bfloat162float(rrow[i]);
        sq = fmaf(v, v, sq);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) red[warp] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        for (int w = 0; w < 8; ++w) tot += red[w];
        red[0] = rsqrtf(tot / static_cast<float>(D) + rms_eps);
    }
    __syncthreads();
    const float rms = red[0];

    for (int m = warp; m < hc; m += 8) {
        const float* fn_row = hc_head_fn + static_cast<size_t>(m) * D;
        float acc = 0.f;
        for (int i = lane; i < D; i += 32) {
            acc = fmaf(__bfloat162float(rrow[i]), fn_row[i], acc);
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) {
            const float vp = acc * rms * hc_head_scale[0] + hc_head_base[m];
            w_stream[m] = (1.f / (1.f + expf(-vp))) + hc_eps;
        }
    }
    __syncthreads();

    __nv_bfloat16* orow = out + static_cast<size_t>(t) * H;
    for (int c = tid; c < H; c += blockDim.x) {
        float s = 0.f;
        for (int m = 0; m < hc; ++m) {
            s = fmaf(w_stream[m], __bfloat162float(rrow[static_cast<size_t>(m) * H + c]), s);
        }
        orow[c] = __float2bfloat16_rn(s);
    }
}

__global__ void __launch_bounds__(256) mhc_broadcast_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ residual,
    int rows,
    int hc,
    int H) {
    griddep_wait();
    const int t = static_cast<int>(blockIdx.x);
    if (t >= rows) return;
    const int H8 = H >> 3;
    const uint4* src4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * H);
    __nv_bfloat16* dst_t = residual + (static_cast<size_t>(t) * hc) * H;
    for (int idx = static_cast<int>(threadIdx.x); idx < H8; idx += blockDim.x) {
        const uint4 v = ld_stream_u4(src4 + idx);
        for (int m = 0; m < hc; ++m) {
            st_stream_u4(reinterpret_cast<uint4*>(dst_t + static_cast<size_t>(m) * H) + idx, v);
        }
    }
}

__global__ void __launch_bounds__(256) mhc_broadcast_kernel(
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ residual,
    int rows,
    int hc,
    int H) {
    griddep_wait();
    const int t = static_cast<int>(blockIdx.x);
    if (t >= rows) return;
    const __nv_bfloat16* src = x + static_cast<size_t>(t) * H;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        const __nv_bfloat16 v = src[c];
        for (int m = 0; m < hc; ++m) {
            residual[(static_cast<size_t>(t) * hc + m) * H + c] = v;
        }
    }
}

// Vectorized 128-bit `uint4` `mhc_post_update` for `hc == 4, (H & 7) == 0` (16B aligned):
// caches `pm[4]` and `cm[4][4]` in registers once per CTA and streams 8 BF16s per iteration.
template <int THREADS>
__global__ void __launch_bounds__(THREADS) mhc_post_update_hc4_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ comb,
    const float* __restrict__ post,
    __nv_bfloat16* __restrict__ residual_out,
    int rows,
    int H) {
    griddep_wait();
    const int t = static_cast<int>(blockIdx.x);
    if (t >= rows) return;
    const int H8 = H >> 3;

    float cm[MHC_HC][MHC_HC], pm[MHC_HC];
#pragma unroll
    for (int i = 0; i < MHC_HC; ++i) {
        pm[i] = __ldg(post + t * MHC_HC + i);
#pragma unroll
        for (int o = 0; o < MHC_HC; ++o) cm[i][o] = __ldg(comb + (t * MHC_HC + i) * MHC_HC + o);
    }

    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * H);
    const __nv_bfloat16* res_t = residual + (static_cast<size_t>(t) * MHC_HC) * H;
    __nv_bfloat16* rout_t = residual_out + (static_cast<size_t>(t) * MHC_HC) * H;

    for (int idx = static_cast<int>(threadIdx.x); idx < H8; idx += THREADS) {
        const uint4 xa = ld_stream_u4(x4 + idx);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xa);
        float xv[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 f = __bfloat1622float2(xp[k]);
            xv[2 * k] = f.x;
            xv[2 * k + 1] = f.y;
        }
        float rv[MHC_HC][8];
#pragma unroll
        for (int i = 0; i < MHC_HC; ++i) {
            const uint4 ra = ld_stream_u4(reinterpret_cast<const uint4*>(res_t + static_cast<size_t>(i) * H) + idx);
            const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&ra);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(rp[k]);
                rv[i][2 * k] = f.x;
                rv[i][2 * k + 1] = f.y;
            }
        }
#pragma unroll
        for (int o = 0; o < MHC_HC; ++o) {
            uint4 ov;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                float v0 = pm[o] * xv[2 * k];
                float v1 = pm[o] * xv[2 * k + 1];
#pragma unroll
                for (int i = 0; i < MHC_HC; ++i) {
                    v0 = fmaf(cm[i][o], rv[i][2 * k], v0);
                    v1 = fmaf(cm[i][o], rv[i][2 * k + 1], v1);
                }
                op[k] = __floats2bfloat162_rn(v0, v1);
            }
            st_stream_u4(reinterpret_cast<uint4*>(rout_t + static_cast<size_t>(o) * H) + idx, ov);
        }
    }
}

__global__ void __launch_bounds__(256) mhc_post_update_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ comb,
    const float* __restrict__ post,
    __nv_bfloat16* __restrict__ residual_out,
    int rows,
    int hc,
    int H) {
    griddep_wait();
    const int t = static_cast<int>(blockIdx.x);
    if (t >= rows) return;
    for (int c = threadIdx.x; c < H; c += blockDim.x) {
        const float xv = __bfloat162float(x[static_cast<size_t>(t) * H + c]);
        for (int o = 0; o < hc; ++o) {
            float v = post[t * hc + o] * xv;
            for (int i = 0; i < hc; ++i) {
                v = fmaf(comb[(t * hc + i) * hc + o],
                         __bfloat162float(residual[(static_cast<size_t>(t) * hc + i) * H + c]), v);
            }
            residual_out[(static_cast<size_t>(t) * hc + o) * H + c] = __float2bfloat16_rn(v);
        }
    }
}

// DSpark L37..39 aux-tap helper: `dst_concat[r, tap_idx*H + c] = bf16(mean_m(res[r, m, c]))`.
__global__ void __launch_bounds__(256) mhc_stream_mean_pack_kernel(
    const __nv_bfloat16* __restrict__ res,
    __nv_bfloat16* __restrict__ dst_concat,
    int rows,
    int hc_mult,
    int H,
    int tap_idx,
    int num_taps) {
    const int r = static_cast<int>(blockIdx.y);
    if (r >= rows) return;
    const float inv = 1.f / static_cast<float>(hc_mult);
    const size_t dst_row = static_cast<size_t>(r) * (static_cast<size_t>(num_taps) * H) +
                           static_cast<size_t>(tap_idx) * H;
    if ((H & 7) == 0 && (reinterpret_cast<uintptr_t>(res) & 15) == 0 &&
        (reinterpret_cast<uintptr_t>(dst_concat) & 15) == 0) {
        const int c8 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
        const int H8 = H >> 3;
        if (c8 >= H8) return;
        float s[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int m = 0; m < hc_mult; ++m) {
            const uint4 v =
                ld_stream_u4(reinterpret_cast<const uint4*>(res + (static_cast<size_t>(r) * hc_mult + m) * H) + c8);
            const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&v);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(vp[k]);
                s[2 * k] += f.x;
                s[2 * k + 1] += f.y;
            }
        }
        uint4 ov;
        __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            op[k] = __floats2bfloat162_rn(s[2 * k] * inv, s[2 * k + 1] * inv);
        }
        reinterpret_cast<uint4*>(dst_concat + dst_row)[c8] = ov;
    } else if ((H & 3) == 0 && (reinterpret_cast<uintptr_t>(res) & 7) == 0 &&
               (reinterpret_cast<uintptr_t>(dst_concat) & 7) == 0) {
        const int c4 = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
        const int H4 = H >> 2;
        if (c4 >= H4) return;
        float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
        for (int m = 0; m < hc_mult; ++m) {
            const uint2 v = reinterpret_cast<const uint2*>(
                res + (static_cast<size_t>(r) * hc_mult + m) * H)[c4];
            const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
            const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
            s0 += f01.x;
            s1 += f01.y;
            s2 += f23.x;
            s3 += f23.y;
        }
        reinterpret_cast<uint2*>(dst_concat + dst_row)[c4] = pack_bf4(s0 * inv, s1 * inv, s2 * inv, s3 * inv);
    } else {
        const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
        if (c >= H) return;
        float s = 0.f;
        for (int m = 0; m < hc_mult; ++m) {
            s += __bfloat162float(res[(static_cast<size_t>(r) * hc_mult + m) * H + c]);
        }
        dst_concat[dst_row + c] = __float2bfloat16_rn(s * inv);
    }
}

// =============================================================================
// 4. Single-Pass Vectorized `uint4` RMSNorm (`eps = 1e-20`), Embed Lookup,
//    SwiGLU Clamp, Elementwise Add, Single-Pass Online-LSE Row Reduce

// Single-pass vectorized 128-bit (`uint4` = 8 BF16) RMSNorm prefetching `x` and `w` in parallel
// into registers before the single reduction barrier (`H <= 8192`, 16B aligned).
template <int THREADS, int MAX_V>
__global__ void __launch_bounds__(THREADS) rms_norm_vec8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int H,
    float eps) {
    griddep_wait();
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int H8 = H >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(t) * H);
    const uint4* w4 = reinterpret_cast<const uint4*>(w);
    uint4* o4 = reinterpret_cast<uint4*>(out + static_cast<size_t>(t) * H);

    griddep_wait();

    uint4 xv[MAX_V];
    uint4 wv[MAX_V];
    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < MAX_V; ++i) {
        const int idx = tid + i * THREADS;
        if (idx < H8) {
            xv[i] = x4[idx];
            wv[i] = __ldg(w4 + idx);
        }
    }
#pragma unroll
    for (int i = 0; i < MAX_V; ++i) {
        const int idx = tid + i * THREADS;
        if (idx < H8) {
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&xv[i]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(b[k]);
                sq = fmaf(f.x, f.x, sq);
                sq = fmaf(f.y, f.y, sq);
            }
        }
    }

    __shared__ float red[THREADS / 32];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
#pragma unroll
        for (int i = 0; i < THREADS / 32; ++i) tot += red[i];
        red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float scale = red[0];

#pragma unroll
    for (int i = 0; i < MAX_V; ++i) {
        const int idx = tid + i * THREADS;
        if (idx < H8) {
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv[i]);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv[i]);
            uint4 ov;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 xf = __bfloat1622float2(xb[k]);
                const float2 wf = __bfloat1622float2(wb[k]);
                ob[k] = __floats2bfloat162_rn(xf.x * scale * wf.x, xf.y * scale * wf.y);
            }
            o4[idx] = ov;
        }
    }
    griddep_launch();
}

__global__ void __launch_bounds__(256) rms_norm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int H,
    float eps) {
    griddep_wait();
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const __nv_bfloat16* xr = x + static_cast<size_t>(t) * H;
    __nv_bfloat16* orow = out + static_cast<size_t>(t) * H;

    float sq = 0.f;
    for (int c = tid; c < H; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float red[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        for (int i = 0; i < 8; ++i) tot += red[i];
        red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float scale = red[0];
    for (int c = tid; c < H; c += blockDim.x) {
        orow[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * scale * __bfloat162float(w[c]));
    }
}

// Single-launch fused split-pair RMSNorm for grouped `wq_a + wkv` (`packed[rows, stride]` -> `out0[rows, d0]` + `out1[rows, d1]`),
// plus optional unnormed tail extraction (`out2[rows, d2]` at `blockIdx.y == 2` when `d2 > 0`).
template <int THREADS, int MAX_V>
__global__ void __launch_bounds__(THREADS) rms_norm_split_pair_vec8_kernel(
    const __nv_bfloat16* __restrict__ packed,
    int packed_stride,
    const __nv_bfloat16* __restrict__ w0,
    __nv_bfloat16* __restrict__ out0,
    int d0,
    const __nv_bfloat16* __restrict__ w1,
    __nv_bfloat16* __restrict__ out1,
    int d1,
    __nv_bfloat16* __restrict__ out2,
    int d2,
    float eps) {
    const int r = static_cast<int>(blockIdx.x);
    const int half_id = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);

    griddep_wait();

    if (half_id == 2) {
        const uint4* src4 = reinterpret_cast<const uint4*>(packed + static_cast<size_t>(r) * packed_stride + d0 + d1);
        uint4* dst4 = reinterpret_cast<uint4*>(out2 + static_cast<size_t>(r) * d2);
        const int d2_8 = d2 >> 3;
        for (int i = tid; i < d2_8; i += THREADS) {
            dst4[i] = src4[i];
        }
        griddep_launch();
        return;
    }

    const int d = (half_id == 0) ? d0 : d1;
    const int col_off = (half_id == 0) ? 0 : d0;
    const int d8 = d >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(packed + static_cast<size_t>(r) * packed_stride + col_off);
    const uint4* w4 = reinterpret_cast<const uint4*>(half_id == 0 ? w0 : w1);
    uint4* o4 = reinterpret_cast<uint4*>((half_id == 0 ? out0 : out1) + static_cast<size_t>(r) * d);

    uint4 xv[MAX_V];
    uint4 wv[MAX_V];
    float sq = 0.f;
#pragma unroll
    for (int i = 0; i < MAX_V; ++i) {
        const int idx = tid + i * THREADS;
        if (idx < d8) {
            xv[i] = x4[idx];
            wv[i] = __ldg(w4 + idx);
        }
    }
#pragma unroll
    for (int i = 0; i < MAX_V; ++i) {
        const int idx = tid + i * THREADS;
        if (idx < d8) {
            const __nv_bfloat162* b = reinterpret_cast<const __nv_bfloat162*>(&xv[i]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f = __bfloat1622float2(b[k]);
                sq = fmaf(f.x, f.x, sq);
                sq = fmaf(f.y, f.y, sq);
            }
        }
    }

    __shared__ float red[THREADS / 32];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
#pragma unroll
        for (int i = 0; i < THREADS / 32; ++i) tot += red[i];
        red[0] = rsqrtf(tot / static_cast<float>(d) + eps);
    }
    __syncthreads();
    const float scale = red[0];

#pragma unroll
    for (int i = 0; i < MAX_V; ++i) {
        const int idx = tid + i * THREADS;
        if (idx < d8) {
            const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&xv[i]);
            const __nv_bfloat162* wb = reinterpret_cast<const __nv_bfloat162*>(&wv[i]);
            uint4 ov;
            __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 xf = __bfloat1622float2(xb[k]);
                const float2 wf = __bfloat1622float2(wb[k]);
                ob[k] = __floats2bfloat162_rn(xf.x * scale * wf.x, xf.y * scale * wf.y);
            }
            o4[idx] = ov;
        }
    }
    griddep_launch();
}

__global__ void __launch_bounds__(256) rms_norm_split_pair_general_kernel(
    const __nv_bfloat16* __restrict__ packed,
    int packed_stride,
    const __nv_bfloat16* __restrict__ w0,
    __nv_bfloat16* __restrict__ out0,
    int d0,
    const __nv_bfloat16* __restrict__ w1,
    __nv_bfloat16* __restrict__ out1,
    int d1,
    __nv_bfloat16* __restrict__ out2,
    int d2,
    float eps) {
    const int r = static_cast<int>(blockIdx.x);
    const int half_id = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (half_id == 2) {
        const __nv_bfloat16* src = packed + static_cast<size_t>(r) * packed_stride + d0 + d1;
        __nv_bfloat16* dst = out2 + static_cast<size_t>(r) * d2;
        for (int c = tid; c < d2; c += 256) dst[c] = src[c];
        return;
    }
    const int d = (half_id == 0) ? d0 : d1;
    const int col_off = (half_id == 0) ? 0 : d0;
    const __nv_bfloat16* x = packed + static_cast<size_t>(r) * packed_stride + col_off;
    const __nv_bfloat16* w = (half_id == 0) ? w0 : w1;
    __nv_bfloat16* o = (half_id == 0 ? out0 : out1) + static_cast<size_t>(r) * d;

    float sq = 0.f;
    for (int c = tid; c < d; c += 256) {
        const float v = __bfloat162float(x[c]);
        sq = fmaf(v, v, sq);
    }
    __shared__ float red[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tot += red[i];
        red[0] = rsqrtf(tot / static_cast<float>(d) + eps);
    }
    __syncthreads();
    const float scale = red[0];
    for (int c = tid; c < d; c += 256) {
        o[c] = __float2bfloat16_rn(__bfloat162float(x[c]) * scale * __bfloat162float(w[c]));
    }
}

template <typename IdT>
__global__ void __launch_bounds__(256) embed_lookup_kernel(
    const IdT* __restrict__ token_ids,
    const __nv_bfloat16* __restrict__ table,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int vocab_size,
    int H) {
    griddep_wait();
    const int t = static_cast<int>(blockIdx.x);
    if (t >= rows) return;
    const int64_t id = static_cast<int64_t>(token_ids[t]);
    __nv_bfloat16* dst = out + static_cast<size_t>(t) * H;
    if (id < 0 || id >= vocab_size) {
        for (int c = threadIdx.x; c < H; c += blockDim.x) dst[c] = __float2bfloat16_rn(0.f);
        return;
    }
    const __nv_bfloat16* src = table + static_cast<size_t>(id) * H;
    if ((H & 3) == 0 && (reinterpret_cast<uintptr_t>(src) & 7) == 0 && (reinterpret_cast<uintptr_t>(dst) & 7) == 0) {
        const int H4 = H >> 2;
        const uint2* s4 = reinterpret_cast<const uint2*>(src);
        uint2* d4 = reinterpret_cast<uint2*>(dst);
        for (int c = threadIdx.x; c < H4; c += blockDim.x) d4[c] = s4[c];
    } else {
        for (int c = threadIdx.x; c < H; c += blockDim.x) dst[c] = src[c];
    }
}

__global__ void __launch_bounds__(256) swiglu_clamp_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int rows,
    int inter,
    float limit) {
    griddep_wait();
    griddep_wait();
    const int t = static_cast<int>(blockIdx.x);
    if (t < rows) {
        const __nv_bfloat16* g = gate_up + static_cast<size_t>(t) * (2 * inter);
        const __nv_bfloat16* u = g + inter;
        __nv_bfloat16* dst = out + static_cast<size_t>(t) * inter;
        const bool vec8 = ((inter & 7) == 0) && ((reinterpret_cast<uintptr_t>(g) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(u) & 15u) == 0u) &&
                          ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u);
        if (vec8) {
            const int inter8 = inter >> 3;
            const uint4* g4 = reinterpret_cast<const uint4*>(g);
            const uint4* u4 = reinterpret_cast<const uint4*>(u);
            uint4* d4 = reinterpret_cast<uint4*>(dst);
            for (int c = threadIdx.x; c < inter8; c += blockDim.x) {
                const uint4 gv = g4[c];
                const uint4 uv = u4[c];
                const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
                const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
                uint4 ov;
                __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 gf = __bfloat1622float2(gp[k]);
                    const float2 uf = __bfloat1622float2(up[k]);
                    op[k] = __floats2bfloat162_rn(swiglu_clamp_f32(gf.x, uf.x, limit),
                                                  swiglu_clamp_f32(gf.y, uf.y, limit));
                }
                d4[c] = ov;
            }
        } else {
            for (int c = threadIdx.x; c < inter; c += blockDim.x) {
                dst[c] = __float2bfloat16_rn(swiglu_clamp_f32(__bfloat162float(g[c]), __bfloat162float(u[c]), limit));
            }
        }
    }
    griddep_launch();
}

__global__ void __launch_bounds__(256) bf16_add_inplace_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    size_t n) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2bfloat16_rn(__bfloat162float(dst[idx]) + __bfloat162float(src[idx]));
    }
}

__device__ __forceinline__ void online_lse_push(float v, int idx, float& best_m, float& sum_e, int& best_i) {
    if (v != v) return;  // ignore NaN
    if (v > best_m || (v == best_m && idx < best_i)) {
        sum_e = (best_m == -INFINITY) ? 1.f : (sum_e * expf(best_m - v) + 1.f);
        best_m = v;
        best_i = idx;
    } else if (best_m > -INFINITY) {
        sum_e += expf(v - best_m);
    }
}

__device__ __forceinline__ void online_lse_merge(float om, float os, int oi, float& m, float& s, int& i) {
    if (om == -INFINITY) return;
    if (m == -INFINITY) {
        m = om;
        s = os;
        i = oi;
        return;
    }
    if (om > m || (om == m && oi < i)) {
        s = os + s * expf(m - om);
        m = om;
        i = oi;
    } else {
        s = s + os * expf(om - m);
    }
}

// Single-pass `base[r, c] + bias[r, c]` -> `(argmax + vocab_offset, max_logit, logsumexp)`.
__global__ void __launch_bounds__(256) bf16_add_row_reduce_lse_kernel(
    const __nv_bfloat16* __restrict__ base,
    const __nv_bfloat16* __restrict__ bias,
    int32_t* __restrict__ out_argmax,
    float* __restrict__ out_max,
    float* __restrict__ out_lse,
    int cols,
    int vocab_offset) {
    const int r = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* brow = base + static_cast<size_t>(r) * cols;
    const __nv_bfloat16* arow = bias ? (bias + static_cast<size_t>(r) * cols) : nullptr;

    float best_m = -INFINITY;
    float sum_e = 0.f;
    int best_i = INT_MAX;

    const bool vec8 = ((cols & 7) == 0) && ((reinterpret_cast<uintptr_t>(brow) & 15) == 0) &&
                      (arow == nullptr || (reinterpret_cast<uintptr_t>(arow) & 15) == 0);
    if (vec8) {
        const int cols8 = cols >> 3;
        const uint4* bv = reinterpret_cast<const uint4*>(brow);
        const uint4* av = reinterpret_cast<const uint4*>(arow);
        for (int j = tid; j < cols8; j += 256) {
            const uint4 bq = bv[j];
            const __nv_bfloat162* bp = reinterpret_cast<const __nv_bfloat162*>(&bq);
            if (av != nullptr) {
                const uint4 aq = av[j];
                const __nv_bfloat162* ap = reinterpret_cast<const __nv_bfloat162*>(&aq);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 bf = __bfloat1622float2(bp[k]);
                    const float2 af = __bfloat1622float2(ap[k]);
                    online_lse_push(bf.x + af.x, j * 8 + k * 2, best_m, sum_e, best_i);
                    online_lse_push(bf.y + af.y, j * 8 + k * 2 + 1, best_m, sum_e, best_i);
                }
            } else {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 bf = __bfloat1622float2(bp[k]);
                    online_lse_push(bf.x, j * 8 + k * 2, best_m, sum_e, best_i);
                    online_lse_push(bf.y, j * 8 + k * 2 + 1, best_m, sum_e, best_i);
                }
            }
        }
    } else {
        for (int c = tid; c < cols; c += 256) {
            const float v = __bfloat162float(brow[c]) + (arow ? __bfloat162float(arow[c]) : 0.f);
            online_lse_push(v, c, best_m, sum_e, best_i);
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, best_m, off);
        const float os = __shfl_xor_sync(0xffffffffu, sum_e, off);
        const int oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        online_lse_merge(om, os, oi, best_m, sum_e, best_i);
    }

    __shared__ float sm_m[8];
    __shared__ float sm_s[8];
    __shared__ int sm_i[8];
    if (lane == 0) {
        sm_m[warp] = best_m;
        sm_s[warp] = sum_e;
        sm_i[warp] = best_i;
    }
    __syncthreads();

    if (tid == 0) {
        float fm = sm_m[0];
        float fs = sm_s[0];
        int fi = sm_i[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) {
            online_lse_merge(sm_m[w], sm_s[w], sm_i[w], fm, fs, fi);
        }
        out_argmax[r] = (fi == INT_MAX ? 0 : fi) + vocab_offset;
        out_max[r] = fm;
        out_lse[r] = (fs > 0.f) ? (fm + logf(fs)) : fm;
    }
}

template <bool S256, int FN_FMT = 0, int MODE = 0>
int launch_mhc_splitk(dim3 grid, cudaStream_t s, const __nv_bfloat16* res, const void* fn, const float* fn_sc,
                      const float* sc, const float* bs, float* op, float* oq, float* oc, float* pt, unsigned int* ct,
                      int rows, int hidden, float rms_eps, float hc_eps, float hc_post_alpha, int sinkhorn_iters) {
    if (rows == 1) {
        return static_cast<int>(launch_pdl(mhc_compute_mixes_splitk_kernel<1, S256, FN_FMT, MODE>, grid, dim3(256),
                                           0, s, res, fn, fn_sc, sc, bs, op, oq, oc, pt, ct, rows, hidden, rms_eps,
                                           hc_eps, hc_post_alpha, sinkhorn_iters));
    } else if (rows <= 4) {
        return static_cast<int>(launch_pdl(mhc_compute_mixes_splitk_kernel<4, S256, FN_FMT, MODE>, grid, dim3(256),
                                           0, s, res, fn, fn_sc, sc, bs, op, oq, oc, pt, ct, rows, hidden, rms_eps,
                                           hc_eps, hc_post_alpha, sinkhorn_iters));
    } else if (rows <= 6) {
        return static_cast<int>(launch_pdl(mhc_compute_mixes_splitk_kernel<6, S256, FN_FMT, MODE>, grid, dim3(256),
                                           0, s, res, fn, fn_sc, sc, bs, op, oq, oc, pt, ct, rows, hidden, rms_eps,
                                           hc_eps, hc_post_alpha, sinkhorn_iters));
    } else if (rows <= 8) {
        return static_cast<int>(launch_pdl(mhc_compute_mixes_splitk_kernel<8, S256, FN_FMT, MODE>, grid, dim3(256),
                                           0, s, res, fn, fn_sc, sc, bs, op, oq, oc, pt, ct, rows, hidden, rms_eps,
                                           hc_eps, hc_post_alpha, sinkhorn_iters));
    } else if (rows <= 12) {
        return static_cast<int>(launch_pdl(mhc_compute_mixes_splitk_kernel<12, S256, FN_FMT, MODE>, grid, dim3(256),
                                           0, s, res, fn, fn_sc, sc, bs, op, oq, oc, pt, ct, rows, hidden, rms_eps,
                                           hc_eps, hc_post_alpha, sinkhorn_iters));
    } else if (rows <= 16) {
        return static_cast<int>(launch_pdl(mhc_compute_mixes_splitk_kernel<16, S256, FN_FMT, MODE>, grid, dim3(256),
                                           0, s, res, fn, fn_sc, sc, bs, op, oq, oc, pt, ct, rows, hidden, rms_eps,
                                           hc_eps, hc_post_alpha, sinkhorn_iters));
    } else if (rows <= 24) {
        return static_cast<int>(launch_pdl(mhc_compute_mixes_splitk_kernel<24, S256, FN_FMT, MODE>, grid, dim3(256),
                                           0, s, res, fn, fn_sc, sc, bs, op, oq, oc, pt, ct, rows, hidden, rms_eps,
                                           hc_eps, hc_post_alpha, sinkhorn_iters));
    }
    return static_cast<int>(launch_pdl(mhc_compute_mixes_splitk_kernel<32, S256, FN_FMT, MODE>, grid, dim3(256), 0, s,
                                       res, fn, fn_sc, sc, bs, op, oq, oc, pt, ct, rows, hidden, rms_eps, hc_eps,
                                       hc_post_alpha, sinkhorn_iters));
}

template <bool S256>
int launch_mhc_tp2_part_splitk(dim3 grid, cudaStream_t s, const __nv_bfloat16* res, const float* fn_local,
                               float* out_part, float* pt, unsigned int* ct, int rows, int hidden, int tp_rank) {
    if (rows == 1) {
        return static_cast<int>(launch_pdl(mhc_compute_mixes_tp2_part_splitk_kernel<1, S256>, grid, dim3(256), 0, s,
                                           res, fn_local, out_part, pt, ct, rows, hidden, tp_rank));
    } else if (rows <= 4) {
        return static_cast<int>(launch_pdl(mhc_compute_mixes_tp2_part_splitk_kernel<4, S256>, grid, dim3(256), 0, s,
                                           res, fn_local, out_part, pt, ct, rows, hidden, tp_rank));
    } else if (rows <= 6) {
        return static_cast<int>(launch_pdl(mhc_compute_mixes_tp2_part_splitk_kernel<6, S256>, grid, dim3(256), 0, s,
                                           res, fn_local, out_part, pt, ct, rows, hidden, tp_rank));
    } else if (rows <= 8) {
        return static_cast<int>(launch_pdl(mhc_compute_mixes_tp2_part_splitk_kernel<8, S256>, grid, dim3(256), 0, s,
                                           res, fn_local, out_part, pt, ct, rows, hidden, tp_rank));
    } else if (rows <= 12) {
        return static_cast<int>(launch_pdl(mhc_compute_mixes_tp2_part_splitk_kernel<12, S256>, grid, dim3(256), 0, s,
                                           res, fn_local, out_part, pt, ct, rows, hidden, tp_rank));
    } else if (rows <= 16) {
        return static_cast<int>(launch_pdl(mhc_compute_mixes_tp2_part_splitk_kernel<16, S256>, grid, dim3(256), 0, s,
                                           res, fn_local, out_part, pt, ct, rows, hidden, tp_rank));
    } else if (rows <= 24) {
        return static_cast<int>(launch_pdl(mhc_compute_mixes_tp2_part_splitk_kernel<24, S256>, grid, dim3(256), 0, s,
                                           res, fn_local, out_part, pt, ct, rows, hidden, tp_rank));
    }
    return static_cast<int>(launch_pdl(mhc_compute_mixes_tp2_part_splitk_kernel<32, S256>, grid, dim3(256), 0, s, res,
                                       fn_local, out_part, pt, ct, rows, hidden, tp_rank));
}


// -----------------------------------------------------------------------------
// Hash MoE Router Kernel (`dsv4_exl3_router_hash_gather`)

constexpr int HASH_ROUTER_MAX_TOPK = 64;

__global__ void __launch_bounds__(256) router_hash_gather_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_w,
    const int64_t* __restrict__ input_ids,
    const int32_t* __restrict__ tid2eid,
    int hidden,
    int vocab_size,
    int num_experts,
    int top_k,
    float routed_scaling_factor,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_weights) {
    __shared__ float s_w[HASH_ROUTER_MAX_TOPK];
    const int m = static_cast<int>(blockIdx.x);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    int64_t tid_val = input_ids[m];
    if (tid_val < 0 || tid_val >= vocab_size) tid_val = 0;

    const __nv_bfloat16* x_row = x + static_cast<size_t>(m) * hidden;
    const int32_t* map_row = tid2eid + static_cast<size_t>(tid_val) * top_k;
    const bool vec8 = ((hidden & 7) == 0) &&
                      ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                      ((reinterpret_cast<uintptr_t>(gate_w) & 15u) == 0u);

    for (int j = warp; j < top_k; j += 8) {
        int32_t eid = __ldg(map_row + j);
        if (lane == 0) {
            out_ids[static_cast<size_t>(m) * top_k + j] = eid;
        }
        int32_t safe_eid = (eid >= 0 && eid < num_experts) ? eid : 0;
        const __nv_bfloat16* w_row = gate_w + static_cast<size_t>(safe_eid) * hidden;

        float acc = 0.0f;
        if (vec8) {
            const uint4* xv = reinterpret_cast<const uint4*>(x_row);
            const uint4* wv = reinterpret_cast<const uint4*>(w_row);
            const int n8 = hidden >> 3;
            for (int i = lane; i < n8; i += 32) {
                const uint4 xa = __ldg(xv + i);
                const uint4 wa = __ldg(wv + i);
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(&xa);
                const uint32_t* wp = reinterpret_cast<const uint32_t*>(&wa);
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float2 xf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xp[u]));
                    const float2 wf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wp[u]));
                    acc += xf.x * wf.x + xf.y * wf.y;
                }
            }
        } else {
            for (int i = lane; i < hidden; i += 32) {
                acc += __bfloat162float(x_row[i]) * __bfloat162float(w_row[i]);
            }
        }

#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) {
            const float softplus = (acc > 20.0f) ? acc : log1pf(expf(acc));
            s_w[j] = sqrtf(softplus);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int j = 0; j < top_k; ++j) sum += s_w[j];
        const float inv = routed_scaling_factor / fmaxf(sum, 1e-20f);
        for (int j = 0; j < top_k; ++j) {
            out_weights[static_cast<size_t>(m) * top_k + j] = s_w[j] * inv;
        }
    }
}

}  // namespace

extern "C" {

// Eagerly configures 100 KB SM121 shared-memory carveout on all double-buffered BF16 / MXFP8 MMA kernels
// (called once during `CudaExl3Kernels::with_workspace()` so CUDA graph capture NEVER calls `cudaFuncSetAttribute`).
void dsv4_exl3_ops_init_kernels() {
    int dev = 0;
    int sms = 48;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && attr > 0) {
            sms = attr;
        }
    }
    g_ops_sm_count.store(sms, std::memory_order_relaxed);
    auto set_max_smem = [](const void* fn) {
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                   cudaSharedmemCarveoutMaxShared);
    };
    set_max_smem(reinterpret_cast<const void*>(mxfp8_bmm_mma_kernel<8>));
    set_max_smem(reinterpret_cast<const void*>(mxfp8_bmm_mma_kernel<16>));
    set_max_smem(reinterpret_cast<const void*>(mxfp8_bmm_mma_kernel<32>));

    set_max_smem(reinterpret_cast<const void*>(bf16_mma_nt32_kernel<24, 0, float>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_nt32_kernel<32, 0, float>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_nt32_kernel<24, 0, __nv_bfloat16>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_nt32_kernel<32, 0, __nv_bfloat16>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_nt32_kernel<24, 1, float>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_nt32_kernel<32, 1, float>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_nt32_kernel<24, 1, __nv_bfloat16>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_nt32_kernel<32, 1, __nv_bfloat16>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_nt32_kernel<24, 2, float>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_nt32_kernel<32, 2, float>));

    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<8, 0, false, float>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<16, 0, false, float>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<32, 0, false, float>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<8, 0, false, __nv_bfloat16>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<16, 0, false, __nv_bfloat16>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<32, 0, false, __nv_bfloat16>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<8, 0, true, float>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<16, 0, true, float>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<32, 0, true, float>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<8, 0, true, __nv_bfloat16>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<16, 0, true, __nv_bfloat16>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<32, 0, true, __nv_bfloat16>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<8, 6, true, float>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<16, 6, true, float>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<32, 6, true, float>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<8, -1, true, float>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<16, -1, true, float>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<32, -1, true, float>));
    // W4-D1 router `SPLIT_RAW` instantiations (k_splits=2 zero-atomic low-row decode)
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<8, 0, false, float, true>));
    set_max_smem(reinterpret_cast<const void*>(bf16_mma_gemm_kernel<16, 0, false, float, true>));
    set_max_smem(reinterpret_cast<const void*>(mhc_compute_mixes_prefill_kernel<16, 0>));
    set_max_smem(reinterpret_cast<const void*>(mhc_compute_mixes_prefill_kernel<22, 0>));
    set_max_smem(reinterpret_cast<const void*>(mhc_compute_mixes_prefill_kernel<16, 1>));
    set_max_smem(reinterpret_cast<const void*>(mhc_compute_mixes_prefill_kernel<22, 1>));
    set_max_smem(reinterpret_cast<const void*>(mhc_compute_mixes_prefill_kernel<16, 2>));
    set_max_smem(reinterpret_cast<const void*>(mhc_compute_mixes_prefill_kernel<22, 2>));
    set_max_smem(reinterpret_cast<const void*>(mhc_compute_mixes_tp2_part_prefill_kernel<16>));
    set_max_smem(reinterpret_cast<const void*>(mhc_compute_mixes_tp2_part_prefill_kernel<22>));
    set_max_smem(reinterpret_cast<const void*>(mhc_post_collapse_norm_and_mixes_prefill_kernel<false>));
    set_max_smem(reinterpret_cast<const void*>(mhc_post_collapse_norm_and_mixes_prefill_kernel<true>));
    set_max_smem(reinterpret_cast<const void*>(mhc_post_update_and_mixes_fp8_prefill_kernel));
    (void)cudaGetLastError();
}

int dsv4_exl3_bf16_row_gemv_cublas(
    uint64_t x_bf16,
    uint64_t w_bf16,
    uint64_t out_ptr,
    int rows,
    int k,
    int n,
    int out_f32,
    uint64_t split_ws_f32,
    size_t split_ws_floats,
    uint64_t split_ctr_i32,
    size_t split_ctr_ints,
    int sm_count,
    uint64_t cublas_handle,
    uint64_t stream) {
    if (rows <= 0 || k <= 0 || n <= 0) return static_cast<int>(cudaErrorInvalidValue);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    const __nv_bfloat16* w = reinterpret_cast<const __nv_bfloat16*>(w_bf16);

    // Prefill (`rows >= 32`): route through cuBLAS BF16->FP32 Tensor Core GEMM (exact `CUBLAS_COMPUTE_32F`, NO TF32!).
    if (rows >= 32 && cublas_handle != 0) {
        cublasHandle_t h = reinterpret_cast<cublasHandle_t>(cublas_handle);
        if (cublasSetStream(h, s) != CUBLAS_STATUS_SUCCESS) return static_cast<int>(cudaErrorUnknown);
        const float alpha = 1.0f;
        const float beta = 0.0f;
        const cudaDataType_t out_ty = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
        cublasStatus_t st = cublasGemmEx(
            h, CUBLAS_OP_T, CUBLAS_OP_N, n, rows, k, &alpha, w, CUDA_R_16BF, k, x, CUDA_R_16BF, k, &beta,
            reinterpret_cast<void*>(out_ptr), out_ty, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return (st == CUBLAS_STATUS_SUCCESS) ? static_cast<int>(cudaSuccess) : static_cast<int>(cudaErrorUnknown);
    }

    const bool mma_ok = ((k & 31) == 0) && ((x_bf16 & 15) == 0) && ((w_bf16 & 15) == 0);
    // Gate N_TILE=32 cp.async GEMM strictly to `rows > 16` (`17..32`, measured `-0.041 ms` at M=24
    // compressor while avoiding split-K atomic overhead vs zero-atomic `N_TILE=8` at `rows <= 16`).
    if (mma_ok && rows > 16 && rows <= 32 && n >= 128) {
        const int n_blocks = (n + 31) / 32;
        const int m_rows_val = (rows <= 24) ? 24 : 32;
        const int target_ctas = std::max(1, sm_count > 0 ? sm_count : g_ops_sm_count.load(std::memory_order_relaxed)) * 2;
        const int k128 = (k + 127) >> 7;
        int k_splits = 1;
        if (split_ws_f32 != 0 && split_ctr_i32 != 0 && n_blocks < target_ctas && k128 >= 2 &&
            static_cast<size_t>(n_blocks) <= split_ctr_ints) {
            const int want = target_ctas / n_blocks;
            const int max_by_ws = static_cast<int>(
                std::min<size_t>(split_ws_floats / (static_cast<size_t>(rows) * static_cast<size_t>(n)), 16));
            k_splits = std::min(want, std::min(k128, max_by_ws));
            if (k_splits < 2) k_splits = 1;
        }
        float* ws = reinterpret_cast<float*>(split_ws_f32);
        int* ctr = reinterpret_cast<int*>(split_ctr_i32);
        cudaError_t err;
        if (k_splits > 1) {
            if (out_f32) {
                err = (m_rows_val == 24)
                          ? launch_bf16_mma_nt32<24, 1, float>(x, w, reinterpret_cast<float*>(out_ptr), rows, k, n,
                                                               k_splits, ws, ctr, s)
                          : launch_bf16_mma_nt32<32, 1, float>(x, w, reinterpret_cast<float*>(out_ptr), rows, k, n,
                                                               k_splits, ws, ctr, s);
            } else {
                err = (m_rows_val == 24)
                          ? launch_bf16_mma_nt32<24, 1, __nv_bfloat16>(
                                x, w, reinterpret_cast<__nv_bfloat16*>(out_ptr), rows, k, n, k_splits, ws, ctr, s)
                          : launch_bf16_mma_nt32<32, 1, __nv_bfloat16>(
                                x, w, reinterpret_cast<__nv_bfloat16*>(out_ptr), rows, k, n, k_splits, ws, ctr, s);
            }
        } else {
            if (out_f32) {
                err = (m_rows_val == 24)
                          ? launch_bf16_mma_nt32<24, 0, float>(x, w, reinterpret_cast<float*>(out_ptr), rows, k, n, 1,
                                                               nullptr, nullptr, s)
                          : launch_bf16_mma_nt32<32, 0, float>(x, w, reinterpret_cast<float*>(out_ptr), rows, k, n, 1,
                                                               nullptr, nullptr, s);
            } else {
                err = (m_rows_val == 24)
                          ? launch_bf16_mma_nt32<24, 0, __nv_bfloat16>(
                                x, w, reinterpret_cast<__nv_bfloat16*>(out_ptr), rows, k, n, 1, nullptr, nullptr, s)
                          : launch_bf16_mma_nt32<32, 0, __nv_bfloat16>(
                                x, w, reinterpret_cast<__nv_bfloat16*>(out_ptr), rows, k, n, 1, nullptr, nullptr, s);
            }
        }
        return static_cast<int>(err);
    }

    if (mma_ok) {
        RouterTopKArgs empty{};
        const int n_blocks = (n + 7) / 8;
        const int m_rows_val = (rows <= 8) ? 8 : ((rows <= 16) ? 16 : 32);
        const int m_grid = (rows + m_rows_val - 1) / m_rows_val;
        const int base_ctas = n_blocks * m_grid;
        const int target_ctas = sm_count > 0 ? sm_count : 48;

        int k_splits = 1;
        const int k256 = (k + 255) >> 8;
        if (split_ws_f32 != 0 && split_ctr_i32 != 0 && base_ctas < target_ctas && k256 >= 2 &&
            static_cast<size_t>(base_ctas) <= split_ctr_ints) {
            int want = (target_ctas + base_ctas - 1) / base_ctas;
            int max_by_ws = static_cast<int>(split_ws_floats / (static_cast<size_t>(rows) * static_cast<size_t>(n)));
            k_splits = std::min(want, std::min(16, std::min(k256, max_by_ws)));
            if (k_splits < 2) k_splits = 1;
        }

        float* ws = reinterpret_cast<float*>(split_ws_f32);
        int* ctr = reinterpret_cast<int*>(split_ctr_i32);

        cudaError_t err;
        if (k_splits > 1) {
            if (out_f32) {
                err = (m_rows_val == 8)
                          ? launch_bf16_mma<8, 0, true, float>(x, w, reinterpret_cast<float*>(out_ptr), rows, k, n,
                                                               k_splits, ws, ctr, empty, s)
                          : (m_rows_val == 16)
                                ? launch_bf16_mma<16, 0, true, float>(x, w, reinterpret_cast<float*>(out_ptr), rows, k,
                                                                      n, k_splits, ws, ctr, empty, s)
                                : launch_bf16_mma<32, 0, true, float>(x, w, reinterpret_cast<float*>(out_ptr), rows, k,
                                                                      n, k_splits, ws, ctr, empty, s);
            } else {
                err = (m_rows_val == 8)
                          ? launch_bf16_mma<8, 0, true, __nv_bfloat16>(
                                x, w, reinterpret_cast<__nv_bfloat16*>(out_ptr), rows, k, n, k_splits, ws, ctr, empty,
                                s)
                          : (m_rows_val == 16)
                                ? launch_bf16_mma<16, 0, true, __nv_bfloat16>(
                                      x, w, reinterpret_cast<__nv_bfloat16*>(out_ptr), rows, k, n, k_splits, ws, ctr,
                                      empty, s)
                                : launch_bf16_mma<32, 0, true, __nv_bfloat16>(
                                      x, w, reinterpret_cast<__nv_bfloat16*>(out_ptr), rows, k, n, k_splits, ws, ctr,
                                      empty, s);
            }
        } else {
            if (out_f32) {
                err = (m_rows_val == 8)
                          ? launch_bf16_mma<8, 0, false, float>(x, w, reinterpret_cast<float*>(out_ptr), rows, k, n, 1,
                                                                nullptr, nullptr, empty, s)
                          : (m_rows_val == 16)
                                ? launch_bf16_mma<16, 0, false, float>(x, w, reinterpret_cast<float*>(out_ptr), rows, k,
                                                                       n, 1, nullptr, nullptr, empty, s)
                                : launch_bf16_mma<32, 0, false, float>(x, w, reinterpret_cast<float*>(out_ptr), rows, k,
                                                                       n, 1, nullptr, nullptr, empty, s);
            } else {
                err = (m_rows_val == 8)
                          ? launch_bf16_mma<8, 0, false, __nv_bfloat16>(
                                x, w, reinterpret_cast<__nv_bfloat16*>(out_ptr), rows, k, n, 1, nullptr, nullptr, empty,
                                s)
                          : (m_rows_val == 16)
                                ? launch_bf16_mma<16, 0, false, __nv_bfloat16>(
                                      x, w, reinterpret_cast<__nv_bfloat16*>(out_ptr), rows, k, n, 1, nullptr, nullptr,
                                      empty, s)
                                : launch_bf16_mma<32, 0, false, __nv_bfloat16>(
                                      x, w, reinterpret_cast<__nv_bfloat16*>(out_ptr), rows, k, n, 1, nullptr, nullptr,
                                      empty, s);
            }
        }
        return static_cast<int>(err);
    }

    const dim3 grid((n + 7) / 8, (rows + 7) / 8);
    if (out_f32) {
        bf16_gemm_general_kernel<float><<<grid, 256, 0, s>>>(x, w, reinterpret_cast<float*>(out_ptr), rows, k, n);
    } else {
        bf16_gemm_general_kernel<__nv_bfloat16><<<grid, 256, 0, s>>>(
            x, w, reinterpret_cast<__nv_bfloat16*>(out_ptr), rows, k, n);
    }
    return static_cast<int>(cudaGetLastError());
}

int dsv4_exl3_bf16_row_gemv_ext(
    uint64_t x_bf16,
    uint64_t w_bf16,
    uint64_t out_ptr,
    int rows,
    int k,
    int n,
    int out_f32,
    uint64_t split_ws_f32,
    size_t split_ws_floats,
    uint64_t split_ctr_i32,
    size_t split_ctr_ints,
    int sm_count,
    uint64_t stream) {
    return dsv4_exl3_bf16_row_gemv_cublas(x_bf16, w_bf16, out_ptr, rows, k, n, out_f32, split_ws_f32, split_ws_floats,
                                         split_ctr_i32, split_ctr_ints, sm_count, 0, stream);
}

int dsv4_exl3_bf16_row_gemv(
    uint64_t x_bf16,
    uint64_t w_bf16,
    uint64_t out_ptr,
    int rows,
    int k,
    int n,
    int out_f32,
    uint64_t stream) {
    return dsv4_exl3_bf16_row_gemv_cublas(x_bf16, w_bf16, out_ptr, rows, k, n, out_f32, 0, 0, 0, 0, 48, 0, stream);
}

int dsv4_exl3_router_topk_ex(
    uint64_t x_bf16,
    uint64_t w_bf16,
    uint64_t bias_f32,
    uint64_t bias_vl_f32,
    uint64_t token_ids_i64,
    int64_t sentinel_lo,
    uint64_t out_ids_i32,
    uint64_t out_weights_f32,
    uint64_t ws_f32,
    size_t ws_floats_cap,
    uint64_t counter_u32,
    int rows,
    int num_experts,
    int hidden,
    int topk,
    float routed_scaling_factor,
    uint64_t cublas_handle,
    uint64_t stream) {
    (void)counter_u32;
    if (rows <= 0 || num_experts <= 0 || hidden <= 0 || topk <= 0 || topk > R_MAXK || topk > num_experts) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    const __nv_bfloat16* w = reinterpret_cast<const __nv_bfloat16*>(w_bf16);
    const float* bias = reinterpret_cast<const float*>(bias_f32);
    const float* bias_vl = reinterpret_cast<const float*>(bias_vl_f32);
    const int64_t* tids = reinterpret_cast<const int64_t*>(token_ids_i64);
    int32_t* oids = reinterpret_cast<int32_t*>(out_ids_i32);
    float* ow = reinterpret_cast<float*>(out_weights_f32);
    float* ws = reinterpret_cast<float*>(ws_f32);

    auto launch_topk_split = [&](int k_splits) -> cudaError_t {
        if (topk == 6) {
            return launch_pdl(dsv4_topk_split_kernel<6>, dim3(rows), dim3(128), 0, s, ws, bias, bias_vl, tids,
                              sentinel_lo, routed_scaling_factor, rows, num_experts, k_splits, topk, oids, ow);
        } else if (topk == 3) {
            return launch_pdl(dsv4_topk_split_kernel<3>, dim3(rows), dim3(128), 0, s, ws, bias, bias_vl, tids,
                              sentinel_lo, routed_scaling_factor, rows, num_experts, k_splits, topk, oids, ow);
        }
        return launch_pdl(dsv4_topk_split_kernel<-1>, dim3(rows), dim3(128), 0, s, ws, bias, bias_vl, tids,
                          sentinel_lo, routed_scaling_factor, rows, num_experts, k_splits, topk, oids, ow);
    };

    // High-concurrency decode (`17..32` rows, e.g. c=8): N_TILE=32 cp.async GEMM (4x less `x` L2/SMEM
    // traffic) + parallel multi-CTA PDL top-k (`-0.320 ms` at M=24, `-0.646 ms` at M=32 over 40L!).
    const bool fast_nt32 = (rows > 16) && (rows <= 32) && (num_experts <= R_MAXN) && ((hidden & 31) == 0) &&
                           ((x_bf16 & 15) == 0) && ((w_bf16 & 15) == 0) && (ws_f32 != 0) && ((ws_f32 & 15) == 0) &&
                           (ws_floats_cap >= static_cast<size_t>(rows) * static_cast<size_t>(num_experts));
    if (fast_nt32) {
        const int n_blocks = (num_experts + 31) / 32;
        const int k128 = (hidden + 127) >> 7;
        const int target_ctas = std::max(1, g_ops_sm_count.load(std::memory_order_relaxed)) * 2;
        const size_t per_split = static_cast<size_t>(rows) * static_cast<size_t>(num_experts);
        const int max_by_ws = static_cast<int>(std::min<size_t>(ws_floats_cap / per_split, 16));
        int k_splits = 1;
        if (k128 >= 2 && n_blocks < target_ctas && max_by_ws >= 2) {
            const int want = target_ctas / n_blocks;
            k_splits = std::min(want, std::min(k128, max_by_ws));
            if (k_splits < 1) k_splits = 1;
        }
        cudaError_t err;
        if (rows <= 24) {
            err = launch_bf16_mma_nt32<24, 2, float>(x, w, nullptr, rows, hidden, num_experts, k_splits, ws, nullptr,
                                                     s);
        } else {
            err = launch_bf16_mma_nt32<32, 2, float>(x, w, nullptr, rows, hidden, num_experts, k_splits, ws, nullptr,
                                                     s);
        }
        if (err != cudaSuccess) return static_cast<int>(err);
        return static_cast<int>(launch_topk_split(k_splits));
    }

    // Low-row decode (`1..16` rows, e.g. c=1/c=2/c=4):
    // W4-D1 (`M2:k2s`, 7/7 GB10 cold-L2 winner `-0.082..-0.252 ms/40L`): `k_splits=2` (`96` CTAs = 2 CTAs/SM,
    // zero atomic/counter via `SPLIT_RAW`) + PDL-chained parallel multi-CTA `dsv4_topk_split_kernel` (`grid=rows`).
    const bool fast_low_row = (rows <= 16) && ((num_experts & 31) == 0) && (num_experts <= R_MAXN) &&
                              ((hidden & 31) == 0) && ((x_bf16 & 15) == 0) && ((w_bf16 & 15) == 0) &&
                              (ws_f32 != 0) && ((ws_f32 & 15) == 0) &&
                              (ws_floats_cap >= static_cast<size_t>(rows) * static_cast<size_t>(num_experts));
    if (fast_low_row) {
        RouterTopKArgs t{};
        const int k256 = (hidden + 255) >> 8;
        const size_t per_split = static_cast<size_t>(rows) * static_cast<size_t>(num_experts);
        const bool can_k2 = (k256 >= 2) && (ws_floats_cap >= 2 * per_split);
        const int k_splits = can_k2 ? 2 : 1;
        cudaError_t err;
        if (k_splits == 2) {
            err = (rows <= 8)
                      ? launch_bf16_mma<8, 0, false, float, true>(x, w, nullptr, rows, hidden, num_experts, 2, ws,
                                                                  nullptr, t, s)
                      : launch_bf16_mma<16, 0, false, float, true>(x, w, nullptr, rows, hidden, num_experts, 2, ws,
                                                                   nullptr, t, s);
        } else {
            err = (rows <= 8)
                      ? launch_bf16_mma<8, 0, false, float, false>(x, w, ws, rows, hidden, num_experts, 1, nullptr,
                                                                   nullptr, t, s)
                      : launch_bf16_mma<16, 0, false, float, false>(x, w, ws, rows, hidden, num_experts, 1, nullptr,
                                                                    nullptr, t, s);
        }
        if (err != cudaSuccess) return static_cast<int>(err);
        return static_cast<int>(launch_topk_split(k_splits));
    }

    // General / prefill chunked path using `ws` as FP32 logits scratch + cuBLAS GEMM + unrolled top-k.
    const size_t max_rows_chunk = ws_floats_cap / static_cast<size_t>(num_experts);
    if (max_rows_chunk == 0) return static_cast<int>(cudaErrorMemoryAllocation);
    for (int r0 = 0; r0 < rows; r0 += static_cast<int>(max_rows_chunk)) {
        const int mc = (rows - r0) < static_cast<int>(max_rows_chunk) ? (rows - r0) : static_cast<int>(max_rows_chunk);
        int gerr = dsv4_exl3_bf16_row_gemv_cublas(
            reinterpret_cast<uint64_t>(x + static_cast<size_t>(r0) * hidden), w_bf16, ws_f32, mc, hidden, num_experts,
            1, 0, 0, 0, 0, 48, cublas_handle, stream);
        if (gerr != static_cast<int>(cudaSuccess)) return gerr;
        if (topk == 6) {
            dsv4_topk_general_kernel<6><<<(mc + 7) / 8, 256, 0, s>>>(
                ws, bias, bias_vl, tids ? (tids + r0) : nullptr, sentinel_lo, routed_scaling_factor, mc, num_experts,
                topk, oids + static_cast<size_t>(r0) * topk, ow + static_cast<size_t>(r0) * topk);
        } else {
            dsv4_topk_general_kernel<-1><<<(mc + 7) / 8, 256, 0, s>>>(
                ws, bias, bias_vl, tids ? (tids + r0) : nullptr, sentinel_lo, routed_scaling_factor, mc, num_experts,
                topk, oids + static_cast<size_t>(r0) * topk, ow + static_cast<size_t>(r0) * topk);
        }
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return static_cast<int>(err);
    }
    return static_cast<int>(cudaSuccess);
}

// Queries `[num_regs, local_bytes, static_smem, dyn_smem, active_ctas_per_sm]` for production
// low-row router kernels: `kind=0` (k1 fallback), `kind=1` (`M2:k2s` `SPLIT_RAW`),
// `kind=2` (`dsv4_topk_split_kernel<6>`), `kind=3` (`dsv4_topk_split_kernel<3>`).
int dsv4_exl3_router_query_occupancy(int kind, int m_rows, int out_5[5]) {
    if (out_5 == nullptr) return static_cast<int>(cudaErrorInvalidValue);
    dsv4_exl3_ops_init_kernels();
    const void* fn = nullptr;
    int threads = 256;
    size_t smem = 0;
    if (kind == 2) {
        fn = reinterpret_cast<const void*>(dsv4_topk_split_kernel<6>);
        threads = 128;
        smem = 0;
    } else if (kind == 3) {
        fn = reinterpret_cast<const void*>(dsv4_topk_split_kernel<3>);
        threads = 128;
        smem = 0;
    } else if (m_rows == 8) {
        smem = static_cast<size_t>(2) * (8 + 8) * 132 * sizeof(uint32_t);
        switch (kind) {
            case 0: fn = reinterpret_cast<const void*>(bf16_mma_gemm_kernel<8, 0, false, float, false>); break;
            case 1: fn = reinterpret_cast<const void*>(bf16_mma_gemm_kernel<8, 0, false, float, true>); break;
            default: return static_cast<int>(cudaErrorInvalidValue);
        }
    } else if (m_rows == 16) {
        smem = static_cast<size_t>(2) * (8 + 16) * 132 * sizeof(uint32_t);
        switch (kind) {
            case 0: fn = reinterpret_cast<const void*>(bf16_mma_gemm_kernel<16, 0, false, float, false>); break;
            case 1: fn = reinterpret_cast<const void*>(bf16_mma_gemm_kernel<16, 0, false, float, true>); break;
            default: return static_cast<int>(cudaErrorInvalidValue);
        }
    } else {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaFuncAttributes attr{};
    cudaError_t err = cudaFuncGetAttributes(&attr, fn);
    if (err != cudaSuccess) return static_cast<int>(err);
    int active = 0;
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, threads, smem);
    if (err != cudaSuccess) return static_cast<int>(err);
    out_5[0] = attr.numRegs;
    out_5[1] = static_cast<int>(attr.localSizeBytes);
    out_5[2] = static_cast<int>(attr.sharedSizeBytes);
    out_5[3] = static_cast<int>(smem);
    out_5[4] = active;
    return static_cast<int>(cudaSuccess);
}

int dsv4_exl3_router_topk(
    uint64_t x_bf16,
    uint64_t w_bf16,
    uint64_t bias_f32,
    uint64_t bias_vl_f32,
    uint64_t token_ids_i64,
    int64_t sentinel_lo,
    uint64_t out_ids_i32,
    uint64_t out_weights_f32,
    uint64_t ws_f32,
    size_t ws_floats_cap,
    uint64_t counter_u32,
    int rows,
    int num_experts,
    int hidden,
    int topk,
    float routed_scaling_factor,
    uint64_t stream) {
    return dsv4_exl3_router_topk_ex(x_bf16, w_bf16, bias_f32, bias_vl_f32, token_ids_i64, sentinel_lo, out_ids_i32,
                                   out_weights_f32, ws_f32, ws_floats_cap, counter_u32, rows, num_experts, hidden, topk,
                                   routed_scaling_factor, 0, stream);
}

int dsv4_exl3_mxfp8_bmm_ex(
    uint64_t x_bf16,
    int x_row_stride,
    int x_grp_stride,
    uint64_t w_fp8,
    uint64_t w_scale_ue8m0,
    uint64_t out_bf16,
    int out_row_stride,
    int out_grp_stride,
    int rows,
    int groups,
    int k,
    int n,
    int scale_row_block,
    uint64_t w_scratch_bf16,
    size_t w_scratch_bytes,
    uint64_t cublas_handle,
    uint64_t stream) {
    if (rows <= 0 || groups <= 0 || k <= 0 || n <= 0 || (k % 32) != 0 || (x_bf16 % 8) != 0 || (w_fp8 % 4) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if ((scale_row_block != 32 && scale_row_block != 1) || (scale_row_block == 32 && (n % 32) != 0)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const __nv_bfloat16* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    const uint8_t* wf = reinterpret_cast<const uint8_t*>(w_fp8);
    const uint8_t* ws = reinterpret_cast<const uint8_t*>(w_scale_ue8m0);
    __nv_bfloat16* o = reinterpret_cast<__nv_bfloat16*>(out_bf16);

    // Prefill (`rows >= 32`): L2-tiled MXFP8 -> BF16 dequant (<= 14 MiB) + cuBLAS BF16->FP32 GEMM (NO TF32!).
    if (rows >= 32 && cublas_handle != 0 && w_scratch_bf16 != 0 && w_scratch_bytes >= static_cast<size_t>(k) * 64) {
        constexpr size_t L2_W_CAP = 14u * 1024u * 1024u;
        const size_t cap = std::min(w_scratch_bytes, L2_W_CAP);
        int max_nc = static_cast<int>((cap / (static_cast<size_t>(k) * sizeof(__nv_bfloat16))) & ~size_t(31));
        if (max_nc >= 32) {
            cublasHandle_t h = reinterpret_cast<cublasHandle_t>(cublas_handle);
            if (cublasSetStream(h, s) != CUBLAS_STATUS_SUCCESS) return static_cast<int>(cudaErrorUnknown);
            const int eff_max = std::min(n, max_nc);
            const int n_chunks = (n + eff_max - 1) / eff_max;
            int n_chunk = (((n + n_chunks - 1) / n_chunks) + 31) & ~31;
            if (n_chunk > eff_max) n_chunk = eff_max;

            __nv_bfloat16* w_buf = reinterpret_cast<__nv_bfloat16*>(w_scratch_bf16);
            const float alpha = 1.0f;
            const float beta = 0.0f;
            const int k_grid = std::min(8, std::max(1, k >> 10));

            for (int g = 0; g < groups; ++g) {
                const __nv_bfloat16* xg = x + static_cast<size_t>(g) * x_grp_stride;
                __nv_bfloat16* og = o + static_cast<size_t>(g) * out_grp_stride;
                for (int n0 = 0; n0 < n; n0 += n_chunk) {
                    const int nc = std::min(n - n0, n_chunk);
                    mxfp8_dequant_bf16_kernel<<<dim3((nc + 7) / 8, k_grid), 256, 0, s>>>(
                        wf, ws, w_buf, g, n, n0, nc, k, scale_row_block);
                    cudaError_t err = cudaGetLastError();
                    if (err != cudaSuccess) return static_cast<int>(err);
                    cublasStatus_t st = cublasGemmEx(
                        h, CUBLAS_OP_T, CUBLAS_OP_N, nc, rows, k, &alpha, w_buf, CUDA_R_16BF, k, xg, CUDA_R_16BF,
                        x_row_stride, &beta, og + n0, CUDA_R_16BF, out_row_stride, CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                    if (st != CUBLAS_STATUS_SUCCESS) return static_cast<int>(cudaErrorUnknown);
                }
            }
            return static_cast<int>(cudaSuccess);
        }
    }

    if (rows == 1) {
        const int n_blocks = (n + 7) / 8;
        mxfp8_bmm_kernel<1><<<dim3(n_blocks, 1, groups), 256, 0, s>>>(
            x, x_row_stride, x_grp_stride, wf, ws, o, out_row_stride, out_grp_stride, rows, k, n, scale_row_block);
        return static_cast<int>(cudaGetLastError());
    }

    const bool mma_ok = ((x_bf16 & 15) == 0) && ((w_fp8 & 7) == 0) && ((x_row_stride & 7) == 0) &&
                        ((x_grp_stride & 7) == 0);
    if (mma_ok) {
        const int n_blocks = (n + 15) / 16;
        if (rows <= 8) {
            return static_cast<int>(launch_pdl(
                mxfp8_bmm_mma_kernel<8>, dim3(n_blocks, 1, groups), dim3(256), 0, s, x, x_row_stride, x_grp_stride, wf,
                ws, o, out_row_stride, out_grp_stride, rows, k, n, scale_row_block));
        }
        if (rows <= 16) {
            return static_cast<int>(launch_pdl(
                mxfp8_bmm_mma_kernel<16>, dim3(n_blocks, 1, groups), dim3(256), 0, s, x, x_row_stride, x_grp_stride, wf,
                ws, o, out_row_stride, out_grp_stride, rows, k, n, scale_row_block));
        }
        return static_cast<int>(launch_pdl(
            mxfp8_bmm_mma_kernel<32>, dim3(n_blocks, (rows + 31) / 32, groups), dim3(256), 0, s, x, x_row_stride,
            x_grp_stride, wf, ws, o, out_row_stride, out_grp_stride, rows, k, n, scale_row_block));
    }

    const int n_blocks = (n + 7) / 8;
    mxfp8_bmm_kernel<8><<<dim3(n_blocks, (rows + 7) / 8, groups), 256, 0, s>>>(
        x, x_row_stride, x_grp_stride, wf, ws, o, out_row_stride, out_grp_stride, rows, k, n, scale_row_block);
    return static_cast<int>(cudaGetLastError());
}

int dsv4_exl3_mxfp8_bmm(
    uint64_t x_bf16,
    int x_row_stride,
    int x_grp_stride,
    uint64_t w_fp8,
    uint64_t w_scale_ue8m0,
    uint64_t out_bf16,
    int out_row_stride,
    int out_grp_stride,
    int rows,
    int groups,
    int k,
    int n,
    int scale_row_block,
    uint64_t stream) {
    return dsv4_exl3_mxfp8_bmm_ex(x_bf16, x_row_stride, x_grp_stride, w_fp8, w_scale_ue8m0, out_bf16, out_row_stride,
                                 out_grp_stride, rows, groups, k, n, scale_row_block, 0, 0, 0, stream);
}

int dsv4_exl3_mhc_post_collapse_norm(
    uint64_t x_bf16,
    uint64_t residual_bf16,
    uint64_t comb_f32,
    uint64_t post_f32,
    uint64_t pre_f32,
    uint64_t norm_w_bf16,
    uint64_t residual_out_bf16,
    uint64_t layer_input_bf16,
    uint64_t part_f32,
    uint64_t counter_i32,
    int rows,
    int hidden,
    float eps,
    uint64_t stream) {
    if (rows <= 0 || hidden <= 0) return static_cast<int>(cudaErrorInvalidValue);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    const auto* res = reinterpret_cast<const __nv_bfloat16*>(residual_bf16);
    const auto* comb = reinterpret_cast<const float*>(comb_f32);
    const auto* post = reinterpret_cast<const float*>(post_f32);
    const auto* pre = reinterpret_cast<const float*>(pre_f32);
    const auto* nw = reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16);
    auto* rout = reinterpret_cast<__nv_bfloat16*>(residual_out_bf16);
    auto* lin = reinterpret_cast<__nv_bfloat16*>(layer_input_bf16);

    if (rows <= MHC_FAST_MAX_ROWS && (hidden % MHC_CH) == 0 && (hidden / MHC_CH) <= MHC_MAX_CHUNKS &&
        (x_bf16 % 8) == 0 && (residual_bf16 % 8) == 0 && (residual_out_bf16 % 8) == 0 && (layer_input_bf16 % 8) == 0) {
        return static_cast<int>(launch_pdl(
            mhc_post_collapse_fast_kernel, dim3(hidden / MHC_CH, rows), dim3(MHC_THREADS), 0, s, x, res, comb, post,
            pre, nw, rout, lin, reinterpret_cast<float*>(part_f32), reinterpret_cast<int*>(counter_i32), hidden, eps));
    }
    const bool vec8 = ((hidden & 7) == 0) && ((x_bf16 & 15) == 0) && ((residual_bf16 & 15) == 0) &&
                      ((norm_w_bf16 & 15) == 0) && ((residual_out_bf16 & 15) == 0) && ((layer_input_bf16 & 15) == 0);
    if (vec8 && hidden == 5120) {
        if (rows >= 512) {
            mhc_post_collapse_prefill_vec8_kernel<320, 2, true, true><<<rows, 320, 0, s>>>(
                x, res, comb, post, pre, nw, rout, lin, hidden, eps);
        } else {
            mhc_post_collapse_prefill_vec8_kernel<320, 2, true, false><<<rows, 320, 0, s>>>(
                x, res, comb, post, pre, nw, rout, lin, hidden, eps);
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (vec8 && hidden <= 6144) {
        mhc_post_collapse_prefill_vec8_kernel<256, 3, false, false><<<rows, 256, 0, s>>>(
            x, res, comb, post, pre, nw, rout, lin, hidden, eps);
        return static_cast<int>(cudaGetLastError());
    }
    mhc_post_collapse_general_kernel<<<rows, 256, 0, s>>>(x, res, comb, post, pre, nw, rout, lin, hidden, eps);
    return static_cast<int>(cudaGetLastError());
}

static int mhc_max_splits() {
    static const int val = []() {
        const char* s = std::getenv("DSV4_MHC_MAX_SPLITS");
        int v = (s && s[0]) ? std::atoi(s) : 32;
        if (v < 1) v = 1;
        if (v > 32) v = 32;
        return v;
    }();
    return val;
}

int dsv4_exl3_mhc_compute_mixes_fast(
    uint64_t residual_bf16,
    uint64_t hc_fn_f32,
    uint64_t hc_scale_f32,
    uint64_t hc_base_f32,
    uint64_t out_pre_f32,
    uint64_t out_post_f32,
    uint64_t out_comb_f32,
    uint64_t part_f32,
    uint64_t counter_u32,
    int rows,
    int hidden,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    uint64_t stream) {
    if (rows <= 0 || hidden <= 0 || hc_mult <= 0 || hc_mult > 16 || sinkhorn_iters <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int D = hc_mult * hidden;
    if (hc_mult == 4 && rows > 32 && (D & 255) == 0 && (residual_bf16 & 15) == 0 && (hc_fn_f32 & 15) == 0) {
        if (rows >= 512) {
            mhc_compute_mixes_prefill_kernel<22, 0><<<(rows + 21) / 22, 384, 0, s>>>(
                reinterpret_cast<const __nv_bfloat16*>(residual_bf16), reinterpret_cast<const void*>(hc_fn_f32),
                nullptr, reinterpret_cast<const float*>(hc_scale_f32), reinterpret_cast<const float*>(hc_base_f32),
                reinterpret_cast<float*>(out_pre_f32), reinterpret_cast<float*>(out_post_f32),
                reinterpret_cast<float*>(out_comb_f32), rows, hidden, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters);
        } else {
            mhc_compute_mixes_prefill_kernel<16, 0><<<(rows + 15) / 16, 384, 0, s>>>(
                reinterpret_cast<const __nv_bfloat16*>(residual_bf16), reinterpret_cast<const void*>(hc_fn_f32),
                nullptr, reinterpret_cast<const float*>(hc_scale_f32), reinterpret_cast<const float*>(hc_base_f32),
                reinterpret_cast<float*>(out_pre_f32), reinterpret_cast<float*>(out_post_f32),
                reinterpret_cast<float*>(out_comb_f32), rows, hidden, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters);
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (part_f32 != 0 && counter_u32 != 0 && hc_mult == 4 && rows <= 32 && (D & 127) == 0 &&
        (residual_bf16 & 7) == 0 && (hc_fn_f32 & 15) == 0) {
        const bool step256 = ((D & 255) == 0) && ((residual_bf16 & 15) == 0);
        const int k_steps = step256 ? (D >> 8) : (D >> 7);
        const int max_splits = mhc_max_splits();
        const int k_splits = (k_steps >= max_splits) ? max_splits : k_steps;
        const dim3 grid(3, k_splits);
        const auto* res = reinterpret_cast<const __nv_bfloat16*>(residual_bf16);
        const auto* fn = reinterpret_cast<const float*>(hc_fn_f32);
        const auto* sc = reinterpret_cast<const float*>(hc_scale_f32);
        const auto* bs = reinterpret_cast<const float*>(hc_base_f32);
        auto* op = reinterpret_cast<float*>(out_pre_f32);
        auto* oq = reinterpret_cast<float*>(out_post_f32);
        auto* oc = reinterpret_cast<float*>(out_comb_f32);
        auto* pt = reinterpret_cast<float*>(part_f32);
        auto* ct = reinterpret_cast<unsigned int*>(counter_u32);
        return step256
                   ? launch_mhc_splitk<true, 0>(grid, s, res, fn, nullptr, sc, bs, op, oq, oc, pt, ct, rows, hidden,
                                                rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters)
                   : launch_mhc_splitk<false, 0>(grid, s, res, fn, nullptr, sc, bs, op, oq, oc, pt, ct, rows, hidden,
                                                 rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters);
    }
    const size_t smem = static_cast<size_t>(hc_mult * (hc_mult + 2) + 8) * sizeof(float);
    mhc_compute_mixes_kernel<0><<<rows, 256, smem, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(residual_bf16), reinterpret_cast<const void*>(hc_fn_f32), nullptr,
        reinterpret_cast<const float*>(hc_scale_f32), reinterpret_cast<const float*>(hc_base_f32),
        reinterpret_cast<float*>(out_pre_f32), reinterpret_cast<float*>(out_post_f32),
        reinterpret_cast<float*>(out_comb_f32), hidden, hc_mult, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters);
    return static_cast<int>(cudaGetLastError());
}

int dsv4_exl3_mhc_compute_mixes_bf16(
    uint64_t residual_bf16,
    uint64_t hc_fn_bf16,
    uint64_t hc_scale_f32,
    uint64_t hc_base_f32,
    uint64_t out_pre_f32,
    uint64_t out_post_f32,
    uint64_t out_comb_f32,
    uint64_t part_f32,
    uint64_t counter_u32,
    int rows,
    int hidden,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    uint64_t stream) {
    if (rows <= 0 || hidden <= 0 || hc_mult <= 0 || hc_mult > 16 || sinkhorn_iters <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int D = hc_mult * hidden;
    if (hc_mult == 4 && rows > 32 && (D & 255) == 0 && (residual_bf16 & 15) == 0 && (hc_fn_bf16 & 7) == 0) {
        if (rows >= 512) {
            mhc_compute_mixes_prefill_kernel<22, 1><<<(rows + 21) / 22, 384, 0, s>>>(
                reinterpret_cast<const __nv_bfloat16*>(residual_bf16), reinterpret_cast<const void*>(hc_fn_bf16),
                nullptr, reinterpret_cast<const float*>(hc_scale_f32), reinterpret_cast<const float*>(hc_base_f32),
                reinterpret_cast<float*>(out_pre_f32), reinterpret_cast<float*>(out_post_f32),
                reinterpret_cast<float*>(out_comb_f32), rows, hidden, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters);
        } else {
            mhc_compute_mixes_prefill_kernel<16, 1><<<(rows + 15) / 16, 384, 0, s>>>(
                reinterpret_cast<const __nv_bfloat16*>(residual_bf16), reinterpret_cast<const void*>(hc_fn_bf16),
                nullptr, reinterpret_cast<const float*>(hc_scale_f32), reinterpret_cast<const float*>(hc_base_f32),
                reinterpret_cast<float*>(out_pre_f32), reinterpret_cast<float*>(out_post_f32),
                reinterpret_cast<float*>(out_comb_f32), rows, hidden, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters);
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (part_f32 != 0 && counter_u32 != 0 && hc_mult == 4 && rows <= 32 && (D & 127) == 0 &&
        (residual_bf16 & 7) == 0 && (hc_fn_bf16 & 7) == 0) {
        const bool step256 = ((D & 255) == 0) && ((residual_bf16 & 15) == 0);
        const int k_steps = step256 ? (D >> 8) : (D >> 7);
        const int max_splits = mhc_max_splits();
        const int k_splits = (k_steps >= max_splits) ? max_splits : k_steps;
        const dim3 grid(3, k_splits);
        const auto* res = reinterpret_cast<const __nv_bfloat16*>(residual_bf16);
        const auto* fn = reinterpret_cast<const void*>(hc_fn_bf16);
        const auto* sc = reinterpret_cast<const float*>(hc_scale_f32);
        const auto* bs = reinterpret_cast<const float*>(hc_base_f32);
        auto* op = reinterpret_cast<float*>(out_pre_f32);
        auto* oq = reinterpret_cast<float*>(out_post_f32);
        auto* oc = reinterpret_cast<float*>(out_comb_f32);
        auto* pt = reinterpret_cast<float*>(part_f32);
        auto* ct = reinterpret_cast<unsigned int*>(counter_u32);
        return step256
                   ? launch_mhc_splitk<true, 1>(grid, s, res, fn, nullptr, sc, bs, op, oq, oc, pt, ct, rows, hidden,
                                                rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters)
                   : launch_mhc_splitk<false, 1>(grid, s, res, fn, nullptr, sc, bs, op, oq, oc, pt, ct, rows, hidden,
                                                 rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters);
    }
    const size_t smem = static_cast<size_t>(hc_mult * (hc_mult + 2) + 8) * sizeof(float);
    mhc_compute_mixes_kernel<1><<<rows, 256, smem, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(residual_bf16), reinterpret_cast<const void*>(hc_fn_bf16), nullptr,
        reinterpret_cast<const float*>(hc_scale_f32), reinterpret_cast<const float*>(hc_base_f32),
        reinterpret_cast<float*>(out_pre_f32), reinterpret_cast<float*>(out_post_f32),
        reinterpret_cast<float*>(out_comb_f32), hidden, hc_mult, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters);
    return static_cast<int>(cudaGetLastError());
}

int dsv4_exl3_mhc_compute_mixes_bf16_stage(
    int stage,
    uint64_t residual_bf16,
    uint64_t hc_fn_bf16,
    uint64_t hc_scale_f32,
    uint64_t hc_base_f32,
    uint64_t out_pre_f32,
    uint64_t out_post_f32,
    uint64_t out_comb_f32,
    uint64_t part_f32,
    uint64_t counter_u32,
    int rows,
    int hidden,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    uint64_t stream) {
    if (stage == 0) {
        return dsv4_exl3_mhc_compute_mixes_bf16(
            residual_bf16, hc_fn_bf16, hc_scale_f32, hc_base_f32, out_pre_f32, out_post_f32, out_comb_f32, part_f32,
            counter_u32, rows, hidden, hc_mult, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters, stream);
    }
    if (stage != 1 && stage != 2) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows <= 0 || hidden <= 0 || hc_mult <= 0 || hc_mult > 16 || sinkhorn_iters <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int D = hc_mult * hidden;
    if (part_f32 != 0 && counter_u32 != 0 && hc_mult == 4 && rows <= 32 && (D & 127) == 0 &&
        (residual_bf16 & 7) == 0 && (hc_fn_bf16 & 7) == 0) {
        cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
        const bool step256 = ((D & 255) == 0) && ((residual_bf16 & 15) == 0);
        const int k_steps = step256 ? (D >> 8) : (D >> 7);
        const int max_splits = mhc_max_splits();
        const int k_splits = (k_steps >= max_splits) ? max_splits : k_steps;
        const auto* res = reinterpret_cast<const __nv_bfloat16*>(residual_bf16);
        const auto* fn = reinterpret_cast<const void*>(hc_fn_bf16);
        const auto* sc = reinterpret_cast<const float*>(hc_scale_f32);
        const auto* bs = reinterpret_cast<const float*>(hc_base_f32);
        auto* op = reinterpret_cast<float*>(out_pre_f32);
        auto* oq = reinterpret_cast<float*>(out_post_f32);
        auto* oc = reinterpret_cast<float*>(out_comb_f32);
        auto* pt = reinterpret_cast<float*>(part_f32);
        auto* ct = reinterpret_cast<unsigned int*>(counter_u32);
        if (stage == 1) {
            const dim3 grid(1, k_splits);
            return step256
                       ? launch_mhc_splitk<true, 1, 1>(grid, s, res, fn, nullptr, sc, bs, op, oq, oc, pt, ct, rows,
                                                       hidden, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters)
                       : launch_mhc_splitk<false, 1, 1>(grid, s, res, fn, nullptr, sc, bs, op, oq, oc, pt, ct, rows,
                                                        hidden, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters);
        }
        const dim3 grid(3, k_splits);
        return step256
                   ? launch_mhc_splitk<true, 1, 2>(grid, s, res, fn, nullptr, sc, bs, op, oq, oc, pt, ct, rows,
                                                   hidden, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters)
                   : launch_mhc_splitk<false, 1, 2>(grid, s, res, fn, nullptr, sc, bs, op, oq, oc, pt, ct, rows,
                                                    hidden, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters);
    }
    if (stage == 2) {
        return static_cast<int>(cudaSuccess);
    }
    return dsv4_exl3_mhc_compute_mixes_bf16(
        residual_bf16, hc_fn_bf16, hc_scale_f32, hc_base_f32, out_pre_f32, out_post_f32, out_comb_f32, part_f32,
        counter_u32, rows, hidden, hc_mult, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters, stream);
}

int dsv4_exl3_mhc_compute_mixes_fp8_stage(
    int stage,
    uint64_t residual_bf16,
    uint64_t hc_fn_fp8,
    uint64_t hc_fn_scale_f32,
    uint64_t hc_scale_f32,
    uint64_t hc_base_f32,
    uint64_t out_pre_f32,
    uint64_t out_post_f32,
    uint64_t out_comb_f32,
    uint64_t part_f32,
    uint64_t counter_u32,
    int rows,
    int hidden,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    uint64_t stream) {
    if (stage < 0 || stage > 2) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (rows <= 0 || hidden <= 0 || hc_mult <= 0 || hc_mult > 16 || sinkhorn_iters <= 0 || hc_fn_scale_f32 == 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int D = hc_mult * hidden;
    if (stage != 2 && hc_mult == 4 && rows > 32 && (D & 255) == 0 && (residual_bf16 & 15) == 0 &&
        (hc_fn_fp8 & 3) == 0) {
        if (rows >= 512) {
            mhc_compute_mixes_prefill_kernel<22, 2><<<(rows + 21) / 22, 384, 0, s>>>(
                reinterpret_cast<const __nv_bfloat16*>(residual_bf16), reinterpret_cast<const void*>(hc_fn_fp8),
                reinterpret_cast<const float*>(hc_fn_scale_f32), reinterpret_cast<const float*>(hc_scale_f32),
                reinterpret_cast<const float*>(hc_base_f32), reinterpret_cast<float*>(out_pre_f32),
                reinterpret_cast<float*>(out_post_f32), reinterpret_cast<float*>(out_comb_f32), rows, hidden, rms_eps,
                hc_eps, hc_post_alpha, sinkhorn_iters);
        } else {
            mhc_compute_mixes_prefill_kernel<16, 2><<<(rows + 15) / 16, 384, 0, s>>>(
                reinterpret_cast<const __nv_bfloat16*>(residual_bf16), reinterpret_cast<const void*>(hc_fn_fp8),
                reinterpret_cast<const float*>(hc_fn_scale_f32), reinterpret_cast<const float*>(hc_scale_f32),
                reinterpret_cast<const float*>(hc_base_f32), reinterpret_cast<float*>(out_pre_f32),
                reinterpret_cast<float*>(out_post_f32), reinterpret_cast<float*>(out_comb_f32), rows, hidden, rms_eps,
                hc_eps, hc_post_alpha, sinkhorn_iters);
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (part_f32 != 0 && counter_u32 != 0 && hc_mult == 4 && rows <= 32 && (D & 127) == 0 &&
        (residual_bf16 & 7) == 0 && (hc_fn_fp8 & 3) == 0) {
        const bool step256 = ((D & 255) == 0) && ((residual_bf16 & 15) == 0);
        const int k_steps = step256 ? (D >> 8) : (D >> 7);
        const int max_splits = mhc_max_splits();
        const int k_splits = (k_steps >= max_splits) ? max_splits : k_steps;
        const auto* res = reinterpret_cast<const __nv_bfloat16*>(residual_bf16);
        const auto* fn = reinterpret_cast<const void*>(hc_fn_fp8);
        const auto* fn_sc = reinterpret_cast<const float*>(hc_fn_scale_f32);
        const auto* sc = reinterpret_cast<const float*>(hc_scale_f32);
        const auto* bs = reinterpret_cast<const float*>(hc_base_f32);
        auto* op = reinterpret_cast<float*>(out_pre_f32);
        auto* oq = reinterpret_cast<float*>(out_post_f32);
        auto* oc = reinterpret_cast<float*>(out_comb_f32);
        auto* pt = reinterpret_cast<float*>(part_f32);
        auto* ct = reinterpret_cast<unsigned int*>(counter_u32);
        const dim3 grid(stage == 1 ? 1 : 3, k_splits);
        if (stage == 0) {
            return step256
                       ? launch_mhc_splitk<true, 2, 0>(grid, s, res, fn, fn_sc, sc, bs, op, oq, oc, pt, ct, rows,
                                                       hidden, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters)
                       : launch_mhc_splitk<false, 2, 0>(grid, s, res, fn, fn_sc, sc, bs, op, oq, oc, pt, ct, rows,
                                                        hidden, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters);
        }
        if (stage == 1) {
            return step256
                       ? launch_mhc_splitk<true, 2, 1>(grid, s, res, fn, fn_sc, sc, bs, op, oq, oc, pt, ct, rows,
                                                       hidden, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters)
                       : launch_mhc_splitk<false, 2, 1>(grid, s, res, fn, fn_sc, sc, bs, op, oq, oc, pt, ct, rows,
                                                        hidden, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters);
        }
        return step256
                   ? launch_mhc_splitk<true, 2, 2>(grid, s, res, fn, fn_sc, sc, bs, op, oq, oc, pt, ct, rows, hidden,
                                                   rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters)
                   : launch_mhc_splitk<false, 2, 2>(grid, s, res, fn, fn_sc, sc, bs, op, oq, oc, pt, ct, rows, hidden,
                                                    rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters);
    }
    if (stage == 2) {
        return static_cast<int>(cudaSuccess);
    }
    const size_t smem = static_cast<size_t>(hc_mult * (hc_mult + 2) + 8) * sizeof(float);
    mhc_compute_mixes_kernel<2><<<rows, 256, smem, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(residual_bf16), reinterpret_cast<const void*>(hc_fn_fp8),
        reinterpret_cast<const float*>(hc_fn_scale_f32), reinterpret_cast<const float*>(hc_scale_f32),
        reinterpret_cast<const float*>(hc_base_f32), reinterpret_cast<float*>(out_pre_f32),
        reinterpret_cast<float*>(out_post_f32), reinterpret_cast<float*>(out_comb_f32), hidden, hc_mult, rms_eps, hc_eps,
        hc_post_alpha, sinkhorn_iters);
    return static_cast<int>(cudaGetLastError());
}

int dsv4_exl3_mhc_compute_mixes(
    uint64_t residual_bf16,
    uint64_t hc_fn_f32,
    uint64_t hc_scale_f32,
    uint64_t hc_base_f32,
    uint64_t out_pre_f32,
    uint64_t out_post_f32,
    uint64_t out_comb_f32,
    int rows,
    int hidden,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    uint64_t stream) {
    return dsv4_exl3_mhc_compute_mixes_fast(residual_bf16, hc_fn_f32, hc_scale_f32, hc_base_f32, out_pre_f32,
                                           out_post_f32, out_comb_f32, 0, 0, rows, hidden, hc_mult, rms_eps, hc_eps,
                                           hc_post_alpha, sinkhorn_iters, stream);
}

int dsv4_exl3_mhc_post_collapse_norm_and_mixes(
    uint64_t x_bf16,
    uint64_t residual_bf16,
    uint64_t comb_f32,
    uint64_t post_f32,
    uint64_t pre_f32,
    uint64_t norm_w_bf16,
    uint64_t residual_out_bf16,
    uint64_t layer_input_bf16,
    uint64_t hc_fn_f32,
    uint64_t hc_scale_f32,
    uint64_t hc_base_f32,
    uint64_t out_pre_f32,
    uint64_t out_post_f32,
    uint64_t out_comb_f32,
    uint64_t mhc_part_f32,
    uint64_t mhc_counter_i32,
    uint64_t mix_part_f32,
    uint64_t mix_counter_u32,
    int rows,
    int hidden,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    uint64_t stream) {
    if (rows <= 0 || hidden <= 0 || hc_mult <= 0 || hc_mult > 16 || sinkhorn_iters <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const bool fused_ok = (hc_mult == 4) && ((hidden & 127) == 0) && ((x_bf16 & 15) == 0) &&
                          ((residual_bf16 & 15) == 0) && ((norm_w_bf16 & 15) == 0) &&
                          ((layer_input_bf16 & 15) == 0) && ((hc_fn_f32 & 15) == 0) &&
                          (residual_out_bf16 == 0 || (residual_out_bf16 & 15) == 0);
    if (fused_ok && (rows > 32 || residual_out_bf16 == 0)) {
        const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
        const auto* res = reinterpret_cast<const __nv_bfloat16*>(residual_bf16);
        const auto* comb = reinterpret_cast<const float*>(comb_f32);
        const auto* post = reinterpret_cast<const float*>(post_f32);
        const auto* pre = reinterpret_cast<const float*>(pre_f32);
        const auto* nw = reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16);
        auto* rout = reinterpret_cast<__nv_bfloat16*>(residual_out_bf16);
        auto* lin = reinterpret_cast<__nv_bfloat16*>(layer_input_bf16);
        const auto* fn = reinterpret_cast<const float*>(hc_fn_f32);
        const auto* sc = reinterpret_cast<const float*>(hc_scale_f32);
        const auto* bs = reinterpret_cast<const float*>(hc_base_f32);
        auto* op = reinterpret_cast<float*>(out_pre_f32);
        auto* oq = reinterpret_cast<float*>(out_post_f32);
        auto* oc = reinterpret_cast<float*>(out_comb_f32);
        mhc_post_collapse_norm_and_mixes_prefill_kernel<false><<<(rows + 21) / 22, 256, 0, s>>>(
            x, res, comb, post, pre, nw, rout, lin, fn, sc, bs, op, oq, oc, nullptr, rows, hidden, 0, rms_eps, hc_eps,
            hc_post_alpha, sinkhorn_iters);
        return static_cast<int>(cudaGetLastError());
    }
    if (residual_out_bf16 == 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int e1 = dsv4_exl3_mhc_post_collapse_norm(x_bf16, residual_bf16, comb_f32, post_f32, pre_f32, norm_w_bf16,
                                                   residual_out_bf16, layer_input_bf16, mhc_part_f32, mhc_counter_i32,
                                                   rows, hidden, rms_eps, stream);
    if (e1 != 0) return e1;
    return dsv4_exl3_mhc_compute_mixes_fast(residual_out_bf16, hc_fn_f32, hc_scale_f32, hc_base_f32, out_pre_f32,
                                           out_post_f32, out_comb_f32, mix_part_f32, mix_counter_u32, rows, hidden,
                                           hc_mult, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters, stream);
}

int dsv4_exl3_mhc_compute_mixes_tp2_part(
    uint64_t residual_bf16,
    uint64_t hc_fn_local_f32,
    uint64_t out_part_f32,
    uint64_t part_ws_f32,
    uint64_t counter_u32,
    int rows,
    int hidden,
    int hc_mult,
    int tp_rank,
    uint64_t stream) {
    if (rows <= 0 || hidden <= 0 || hc_mult != 4 || (tp_rank != 0 && tp_rank != 1) || residual_bf16 == 0 ||
        hc_fn_local_f32 == 0 || out_part_f32 == 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int D_local = 2 * hidden;
    const auto* res = reinterpret_cast<const __nv_bfloat16*>(residual_bf16);
    const auto* fn_local = reinterpret_cast<const float*>(hc_fn_local_f32);
    auto* out_part = reinterpret_cast<float*>(out_part_f32);

    if (rows > 32 && (D_local & 255) == 0 && (residual_bf16 & 15) == 0 && (hc_fn_local_f32 & 15) == 0) {
        if (rows >= 512) {
            mhc_compute_mixes_tp2_part_prefill_kernel<22><<<(rows + 21) / 22, 384, 0, s>>>(
                res, fn_local, out_part, rows, hidden, tp_rank);
        } else {
            mhc_compute_mixes_tp2_part_prefill_kernel<16><<<(rows + 15) / 16, 384, 0, s>>>(
                res, fn_local, out_part, rows, hidden, tp_rank);
        }
        return static_cast<int>(cudaGetLastError());
    }
    if (part_ws_f32 != 0 && counter_u32 != 0 && rows <= 32 && (D_local & 127) == 0 && (residual_bf16 & 7) == 0 &&
        (hc_fn_local_f32 & 15) == 0) {
        const bool step256 = ((D_local & 255) == 0) && ((residual_bf16 & 15) == 0);
        const int k_steps = step256 ? (D_local >> 8) : (D_local >> 7);
        const int max_splits = step256 ? 16 : 32;
        const int k_splits = (k_steps >= max_splits) ? max_splits : k_steps;
        const dim3 grid(3, k_splits);
        auto* pt = reinterpret_cast<float*>(part_ws_f32);
        auto* ct = reinterpret_cast<unsigned int*>(counter_u32);
        return step256 ? launch_mhc_tp2_part_splitk<true>(grid, s, res, fn_local, out_part, pt, ct, rows, hidden,
                                                          tp_rank)
                       : launch_mhc_tp2_part_splitk<false>(grid, s, res, fn_local, out_part, pt, ct, rows, hidden,
                                                           tp_rank);
    }
    mhc_compute_mixes_tp2_part_general_kernel<<<rows, 256, 0, s>>>(res, fn_local, out_part, hidden, tp_rank);
    return static_cast<int>(cudaGetLastError());
}

int dsv4_exl3_mhc_sinkhorn_finalize_hc4(
    uint64_t reduced_part_f32,
    uint64_t hc_scale_f32,
    uint64_t hc_base_f32,
    uint64_t out_pre_f32,
    uint64_t out_post_f32,
    uint64_t out_comb_f32,
    int rows,
    int hidden,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    uint64_t stream) {
    if (rows <= 0 || hidden <= 0 || sinkhorn_iters <= 0 || reduced_part_f32 == 0 || hc_scale_f32 == 0 ||
        hc_base_f32 == 0 || out_pre_f32 == 0 || out_post_f32 == 0 || out_comb_f32 == 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int grid = (rows + 15) / 16;
    mhc_sinkhorn_finalize_hc4_kernel<<<grid, 256, 0, s>>>(
        reinterpret_cast<const float*>(reduced_part_f32), reinterpret_cast<const float*>(hc_scale_f32),
        reinterpret_cast<const float*>(hc_base_f32), reinterpret_cast<float*>(out_pre_f32),
        reinterpret_cast<float*>(out_post_f32), reinterpret_cast<float*>(out_comb_f32), rows, hidden, rms_eps, hc_eps,
        hc_post_alpha, sinkhorn_iters);
    return static_cast<int>(cudaGetLastError());
}

int dsv4_exl3_mhc_post_collapse_norm_and_mixes_tp2_part(
    uint64_t x_bf16,
    uint64_t residual_bf16,
    uint64_t comb_f32,
    uint64_t post_f32,
    uint64_t pre_f32,
    uint64_t norm_w_bf16,
    uint64_t residual_out_bf16,
    uint64_t layer_input_bf16,
    uint64_t hc_fn_local_f32,
    uint64_t out_part_f32,
    uint64_t mhc_part_f32,
    uint64_t mhc_counter_i32,
    uint64_t mix_part_f32,
    uint64_t mix_counter_u32,
    int rows,
    int hidden,
    int hc_mult,
    int tp_rank,
    float rms_eps,
    uint64_t stream) {
    if (rows <= 0 || hidden <= 0 || hc_mult != 4 || (tp_rank != 0 && tp_rank != 1) || hc_fn_local_f32 == 0 ||
        out_part_f32 == 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const bool fused_ok = ((hidden & 127) == 0) && ((x_bf16 & 15) == 0) && ((residual_bf16 & 15) == 0) &&
                          ((norm_w_bf16 & 15) == 0) && ((layer_input_bf16 & 15) == 0) &&
                          ((hc_fn_local_f32 & 15) == 0) && (residual_out_bf16 == 0 || (residual_out_bf16 & 15) == 0);
    if (fused_ok && (rows > 32 || residual_out_bf16 == 0)) {
        const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
        const auto* res = reinterpret_cast<const __nv_bfloat16*>(residual_bf16);
        const auto* comb = reinterpret_cast<const float*>(comb_f32);
        const auto* post = reinterpret_cast<const float*>(post_f32);
        const auto* pre = reinterpret_cast<const float*>(pre_f32);
        const auto* nw = reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16);
        auto* rout = reinterpret_cast<__nv_bfloat16*>(residual_out_bf16);
        auto* lin = reinterpret_cast<__nv_bfloat16*>(layer_input_bf16);
        const auto* fn = reinterpret_cast<const float*>(hc_fn_local_f32);
        auto* opart = reinterpret_cast<float*>(out_part_f32);
        mhc_post_collapse_norm_and_mixes_prefill_kernel<true><<<(rows + 21) / 22, 256, 0, s>>>(
            x, res, comb, post, pre, nw, rout, lin, fn, nullptr, nullptr, nullptr, nullptr, nullptr, opart, rows,
            hidden, tp_rank, rms_eps, 0.f, 0.f, 1);
        return static_cast<int>(cudaGetLastError());
    }
    if (residual_out_bf16 == 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const int e1 = dsv4_exl3_mhc_post_collapse_norm(x_bf16, residual_bf16, comb_f32, post_f32, pre_f32, norm_w_bf16,
                                                   residual_out_bf16, layer_input_bf16, mhc_part_f32, mhc_counter_i32,
                                                   rows, hidden, rms_eps, stream);
    if (e1 != 0) return e1;
    return dsv4_exl3_mhc_compute_mixes_tp2_part(residual_out_bf16, hc_fn_local_f32, out_part_f32, mix_part_f32,
                                               mix_counter_u32, rows, hidden, hc_mult, tp_rank, stream);
}

int dsv4_exl3_mhc_head_collapse(
    uint64_t residual_bf16,
    uint64_t hc_head_fn_f32,
    uint64_t hc_head_scale_f32,
    uint64_t hc_head_base_f32,
    uint64_t out_bf16,
    int rows,
    int hidden,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    uint64_t stream) {
    if (rows <= 0 || hidden <= 0 || hc_mult <= 0 || hc_mult > 16) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (hc_mult == 4 && (hidden & 7) == 0 && (residual_bf16 & 15) == 0 && (hc_head_fn_f32 & 15) == 0 &&
        (out_bf16 & 15) == 0) {
        mhc_head_collapse_hc4_vec8_kernel<<<rows, 256, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(residual_bf16), reinterpret_cast<const float*>(hc_head_fn_f32),
            reinterpret_cast<const float*>(hc_head_scale_f32), reinterpret_cast<const float*>(hc_head_base_f32),
            reinterpret_cast<__nv_bfloat16*>(out_bf16), hidden, rms_eps, hc_eps);
        return static_cast<int>(cudaGetLastError());
    }
    mhc_head_collapse_kernel<<<rows, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(residual_bf16), reinterpret_cast<const float*>(hc_head_fn_f32),
        reinterpret_cast<const float*>(hc_head_scale_f32), reinterpret_cast<const float*>(hc_head_base_f32),
        reinterpret_cast<__nv_bfloat16*>(out_bf16), hidden, hc_mult, rms_eps, hc_eps);
    return static_cast<int>(cudaGetLastError());
}

int dsv4_exl3_mhc_broadcast_input(uint64_t x_bf16, uint64_t residual_bf16, int rows, int hc_mult, int hidden,
                                 uint64_t stream) {
    if (rows <= 0 || hc_mult <= 0 || hidden <= 0) return static_cast<int>(cudaErrorInvalidValue);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if ((hidden & 7) == 0 && (x_bf16 & 15) == 0 && (residual_bf16 & 15) == 0) {
        mhc_broadcast_vec8_kernel<<<rows, 256, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16), reinterpret_cast<__nv_bfloat16*>(residual_bf16), rows,
            hc_mult, hidden);
        return static_cast<int>(cudaGetLastError());
    }
    mhc_broadcast_kernel<<<rows, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), reinterpret_cast<__nv_bfloat16*>(residual_bf16), rows, hc_mult,
        hidden);
    return static_cast<int>(cudaGetLastError());
}

int dsv4_exl3_mhc_post_update(uint64_t x_bf16, uint64_t residual_bf16, uint64_t comb_f32, uint64_t post_f32,
                             uint64_t residual_out_bf16, int rows, int hc_mult, int hidden, uint64_t stream) {
    if (rows <= 0 || hc_mult <= 0 || hidden <= 0) return static_cast<int>(cudaErrorInvalidValue);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (hc_mult == 4 && (hidden & 7) == 0 && (x_bf16 & 15) == 0 && (residual_bf16 & 15) == 0 &&
        (residual_out_bf16 & 15) == 0) {
        if (hidden == 5120) {
            mhc_post_update_hc4_vec8_kernel<320><<<rows, 320, 0, s>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16), reinterpret_cast<const __nv_bfloat16*>(residual_bf16),
                reinterpret_cast<const float*>(comb_f32), reinterpret_cast<const float*>(post_f32),
                reinterpret_cast<__nv_bfloat16*>(residual_out_bf16), rows, hidden);
        } else {
            mhc_post_update_hc4_vec8_kernel<256><<<rows, 256, 0, s>>>(
                reinterpret_cast<const __nv_bfloat16*>(x_bf16), reinterpret_cast<const __nv_bfloat16*>(residual_bf16),
                reinterpret_cast<const float*>(comb_f32), reinterpret_cast<const float*>(post_f32),
                reinterpret_cast<__nv_bfloat16*>(residual_out_bf16), rows, hidden);
        }
        return static_cast<int>(cudaGetLastError());
    }
    mhc_post_update_kernel<<<rows, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), reinterpret_cast<const __nv_bfloat16*>(residual_bf16),
        reinterpret_cast<const float*>(comb_f32), reinterpret_cast<const float*>(post_f32),
        reinterpret_cast<__nv_bfloat16*>(residual_out_bf16), rows, hc_mult, hidden);
    return static_cast<int>(cudaGetLastError());
}

int dsv4_exl3_mhc_stream_mean_pack(uint64_t res_bf16, uint64_t dst_concat_bf16, int rows, int hc_mult, int hidden,
                                  int tap_idx, int num_taps, uint64_t stream) {
    if (rows <= 0 || hc_mult <= 0 || hidden <= 0 || num_taps <= 0 || tap_idx < 0 || tap_idx >= num_taps) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const bool vec8 = ((hidden & 7) == 0) && ((res_bf16 & 15) == 0) && ((dst_concat_bf16 & 15) == 0);
    const bool vec4 = !vec8 && ((hidden & 3) == 0) && ((res_bf16 & 7) == 0) && ((dst_concat_bf16 & 7) == 0);
    const int units = vec8 ? (hidden >> 3) : (vec4 ? (hidden >> 2) : hidden);
    const dim3 grid((units + 255) / 256, rows);
    mhc_stream_mean_pack_kernel<<<grid, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(res_bf16), reinterpret_cast<__nv_bfloat16*>(dst_concat_bf16), rows,
        hc_mult, hidden, tap_idx, num_taps);
    return static_cast<int>(cudaGetLastError());
}

int dsv4_exl3_rms_norm(uint64_t x_bf16, uint64_t w_bf16, uint64_t out_bf16, int rows, int hidden, float eps,
                      uint64_t stream) {
    if (rows <= 0 || hidden <= 0) return static_cast<int>(cudaErrorInvalidValue);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const auto* x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(w_bf16);
    auto* o = reinterpret_cast<__nv_bfloat16*>(out_bf16);

    const bool vec8 = ((hidden & 7) == 0) && ((x_bf16 & 15) == 0) && ((w_bf16 & 15) == 0) && ((out_bf16 & 15) == 0);
    if (vec8 && hidden <= 512) {
        return static_cast<int>(launch_pdl(rms_norm_vec8_kernel<64, 1>, dim3(rows), dim3(64), 0, s, x, w, o, hidden,
                                           eps));
    }
    if (vec8 && hidden <= 2048) {
        return static_cast<int>(launch_pdl(rms_norm_vec8_kernel<128, 2>, dim3(rows), dim3(128), 0, s, x, w, o, hidden,
                                           eps));
    }
    if (vec8 && hidden <= 8192) {
        return static_cast<int>(launch_pdl(rms_norm_vec8_kernel<256, 4>, dim3(rows), dim3(256), 0, s, x, w, o, hidden,
                                           eps));
    }
    rms_norm_kernel<<<rows, 256, 0, s>>>(x, w, o, hidden, eps);
    return static_cast<int>(cudaGetLastError());
}

int dsv4_exl3_rms_norm_split_pair_tail(uint64_t packed_bf16, int packed_stride, uint64_t w0_bf16,
                                      uint64_t out0_bf16, int d0, uint64_t w1_bf16, uint64_t out1_bf16, int d1,
                                      uint64_t out2_bf16, int d2, int rows, float eps, uint64_t stream) {
    if (rows <= 0 || d0 <= 0 || d1 <= 0 || d2 < 0 || packed_stride < d0 + d1 + d2) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const bool has_tail = (d2 > 0 && out2_bf16 != 0);
    const int grid_y = has_tail ? 3 : 2;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const auto* pk = reinterpret_cast<const __nv_bfloat16*>(packed_bf16);
    const auto* w0 = reinterpret_cast<const __nv_bfloat16*>(w0_bf16);
    auto* o0 = reinterpret_cast<__nv_bfloat16*>(out0_bf16);
    const auto* w1 = reinterpret_cast<const __nv_bfloat16*>(w1_bf16);
    auto* o1 = reinterpret_cast<__nv_bfloat16*>(out1_bf16);
    auto* o2 = has_tail ? reinterpret_cast<__nv_bfloat16*>(out2_bf16) : nullptr;
    const int d2_eff = has_tail ? d2 : 0;
    const int dmax = (d0 > d1) ? d0 : d1;
    const bool vec8 = ((packed_stride & 7) == 0) && ((d0 & 7) == 0) && ((d1 & 7) == 0) &&
                      ((packed_bf16 & 15) == 0) && ((w0_bf16 & 15) == 0) && ((out0_bf16 & 15) == 0) &&
                      ((w1_bf16 & 15) == 0) && ((out1_bf16 & 15) == 0) &&
                      (!has_tail || (((d2_eff & 7) == 0) && ((out2_bf16 & 15) == 0)));
    if (vec8 && dmax <= 2048) {
        return static_cast<int>(launch_pdl(rms_norm_split_pair_vec8_kernel<128, 2>, dim3(rows, grid_y), dim3(128), 0,
                                           s, pk, packed_stride, w0, o0, d0, w1, o1, d1, o2, d2_eff, eps));
    }
    if (vec8 && dmax <= 8192) {
        return static_cast<int>(launch_pdl(rms_norm_split_pair_vec8_kernel<256, 4>, dim3(rows, grid_y), dim3(256), 0,
                                           s, pk, packed_stride, w0, o0, d0, w1, o1, d1, o2, d2_eff, eps));
    }
    rms_norm_split_pair_general_kernel<<<dim3(rows, grid_y), 256, 0, s>>>(pk, packed_stride, w0, o0, d0, w1, o1, d1,
                                                                           o2, d2_eff, eps);
    return static_cast<int>(cudaGetLastError());
}

int dsv4_exl3_rms_norm_split_pair(uint64_t packed_bf16, int packed_stride, uint64_t w0_bf16, uint64_t out0_bf16, int d0,
                                 uint64_t w1_bf16, uint64_t out1_bf16, int d1, int rows, float eps, uint64_t stream) {
    return dsv4_exl3_rms_norm_split_pair_tail(packed_bf16, packed_stride, w0_bf16, out0_bf16, d0, w1_bf16, out1_bf16,
                                             d1, 0, 0, rows, eps, stream);
}

int dsv4_exl3_embed_lookup(uint64_t token_ids, int ids_i64, uint64_t table_bf16, uint64_t out_bf16, int rows,
                          int vocab_size, int hidden, uint64_t stream) {
    if (rows <= 0 || vocab_size <= 0 || hidden <= 0) return static_cast<int>(cudaErrorInvalidValue);
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (ids_i64) {
        embed_lookup_kernel<int64_t><<<rows, 256, 0, s>>>(
            reinterpret_cast<const int64_t*>(token_ids), reinterpret_cast<const __nv_bfloat16*>(table_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_bf16), rows, vocab_size, hidden);
    } else {
        embed_lookup_kernel<int32_t><<<rows, 256, 0, s>>>(
            reinterpret_cast<const int32_t*>(token_ids), reinterpret_cast<const __nv_bfloat16*>(table_bf16),
            reinterpret_cast<__nv_bfloat16*>(out_bf16), rows, vocab_size, hidden);
    }
    return static_cast<int>(cudaGetLastError());
}

int dsv4_exl3_swiglu_clamp(uint64_t gate_up_bf16, uint64_t out_bf16, int rows, int inter, float limit, uint64_t stream) {
    if (rows <= 0 || inter <= 0) return static_cast<int>(cudaErrorInvalidValue);
    return static_cast<int>(launch_pdl(
        swiglu_clamp_kernel, dim3(rows), dim3(256), 0, reinterpret_cast<cudaStream_t>(stream),
        reinterpret_cast<const __nv_bfloat16*>(gate_up_bf16), reinterpret_cast<__nv_bfloat16*>(out_bf16), rows, inter,
        limit));
}

int dsv4_exl3_bf16_add_inplace(uint64_t dst_bf16, uint64_t src_bf16, size_t num_elems, uint64_t stream) {
    if (num_elems == 0) return static_cast<int>(cudaSuccess);
    const unsigned int blocks = static_cast<unsigned int>((num_elems + 255) / 256);
    bf16_add_inplace_kernel<<<blocks, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<__nv_bfloat16*>(dst_bf16), reinterpret_cast<const __nv_bfloat16*>(src_bf16), num_elems);
    return static_cast<int>(cudaGetLastError());
}

int dsv4_exl3_bf16_add_row_reduce_lse(uint64_t base_bf16, uint64_t bias_bf16, uint64_t out_argmax_i32,
                                     uint64_t out_max_f32, uint64_t out_lse_f32, int rows, int cols, int vocab_offset,
                                     uint64_t stream) {
    if (rows <= 0 || cols <= 0) return static_cast<int>(cudaErrorInvalidValue);
    bf16_add_row_reduce_lse_kernel<<<rows, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(base_bf16), reinterpret_cast<const __nv_bfloat16*>(bias_bf16),
        reinterpret_cast<int32_t*>(out_argmax_i32), reinterpret_cast<float*>(out_max_f32),
        reinterpret_cast<float*>(out_lse_f32), cols, vocab_offset);
    return static_cast<int>(cudaGetLastError());
}

int dsv4_exl3_router_hash_gather(
    uint64_t x_bf16,
    uint64_t gate_w_bf16,
    uint64_t input_ids_i64,
    uint64_t tid2eid_i32,
    int rows,
    int hidden,
    int vocab_size,
    int num_experts,
    int top_k,
    float routed_scaling_factor,
    uint64_t out_ids_i32,
    uint64_t out_weights_f32,
    uint64_t stream) {
    if (rows <= 0 || hidden <= 0 || vocab_size <= 0 || num_experts <= 0 ||
        top_k <= 0 || top_k > HASH_ROUTER_MAX_TOPK) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (x_bf16 == 0 || gate_w_bf16 == 0 || input_ids_i64 == 0 || tid2eid_i32 == 0 ||
        out_ids_i32 == 0 || out_weights_f32 == 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    router_hash_gather_kernel<<<rows, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16),
        reinterpret_cast<const __nv_bfloat16*>(gate_w_bf16),
        reinterpret_cast<const int64_t*>(input_ids_i64),
        reinterpret_cast<const int32_t*>(tid2eid_i32),
        hidden,
        vocab_size,
        num_experts,
        top_k,
        routed_scaling_factor,
        reinterpret_cast<int32_t*>(out_ids_i32),
        reinterpret_cast<float*>(out_weights_f32));
    return static_cast<int>(cudaGetLastError());
}

}  // extern "C"

namespace {

template <int MAX_CH>
__global__ void __launch_bounds__(256) mhc_collapse_norm_hc4_vec8_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ pre,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ layer_input,
    int H,
    float eps) {
    griddep_wait();
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int H8 = H >> 3;
    const float* pt = pre + static_cast<size_t>(t) * 4;
    const float q0 = pt[0], q1 = pt[1], q2 = pt[2], q3 = pt[3];
    const __nv_bfloat16* rbase = residual + static_cast<size_t>(t) * 4 * H;
    const uint4* r0 = reinterpret_cast<const uint4*>(rbase);
    const uint4* r1 = reinterpret_cast<const uint4*>(rbase + H);
    const uint4* r2 = reinterpret_cast<const uint4*>(rbase + static_cast<size_t>(2) * H);
    const uint4* r3 = reinterpret_cast<const uint4*>(rbase + static_cast<size_t>(3) * H);

    uint4 cached[MAX_CH];
    float sq = 0.f;
#pragma unroll
    for (int ch = 0; ch < MAX_CH; ++ch) {
        const int idx = tid + ch * 256;
        if (idx < H8) {
            const uint4 x0 = r0[idx];
            const uint4 x1 = r1[idx];
            const uint4 x2 = r2[idx];
            const uint4 x3 = r3[idx];
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&x2);
            const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&x3);
            __nv_bfloat162* cp = reinterpret_cast<__nv_bfloat162*>(&cached[ch]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 f0 = __bfloat1622float2(p0[k]);
                const float2 f1 = __bfloat1622float2(p1[k]);
                const float2 f2 = __bfloat1622float2(p2[k]);
                const float2 f3 = __bfloat1622float2(p3[k]);
                const float s0 = fmaf(q3, f3.x, fmaf(q2, f2.x, fmaf(q1, f1.x, q0 * f0.x)));
                const float s1 = fmaf(q3, f3.y, fmaf(q2, f2.y, fmaf(q1, f1.y, q0 * f0.y)));
                const __nv_bfloat162 cb = __floats2bfloat162_rn(s0, s1);
                cp[k] = cb;
                const float2 cf = __bfloat1622float2(cb);
                sq = fmaf(cf.x, cf.x, sq);
                sq = fmaf(cf.y, cf.y, sq);
            }
        }
    }

    __shared__ float red[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += red[w];
        red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();

    const float rrms = red[0];
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
    uint4* out4 = reinterpret_cast<uint4*>(layer_input + static_cast<size_t>(t) * H);
#pragma unroll
    for (int ch = 0; ch < MAX_CH; ++ch) {
        const int idx = tid + ch * 256;
        if (idx < H8) {
            const uint4 nwv = __ldg(nw4 + idx);
            const __nv_bfloat162* np = reinterpret_cast<const __nv_bfloat162*>(&nwv);
            const __nv_bfloat162* cp = reinterpret_cast<const __nv_bfloat162*>(&cached[ch]);
            uint4 ov;
            __nv_bfloat162* op = reinterpret_cast<__nv_bfloat162*>(&ov);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 cf = __bfloat1622float2(cp[k]);
                const float2 nf = __bfloat1622float2(np[k]);
                op[k] = __floats2bfloat162_rn(cf.x * rrms * nf.x, cf.y * rrms * nf.y);
            }
            out4[idx] = ov;
        }
    }
    griddep_launch();
}

__global__ void __launch_bounds__(256) mhc_collapse_norm_kernel(
    const __nv_bfloat16* __restrict__ residual,
    const float* __restrict__ pre,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ layer_input,
    int H,
    int hc_mult,
    float eps) {
    griddep_wait();
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    float qm[16];
    for (int s = 0; s < hc_mult; ++s) {
        qm[s] = pre[static_cast<size_t>(t) * hc_mult + s];
    }
    float sq = 0.f;
    for (int c = tid; c < H; c += blockDim.x) {
        float col = 0.f;
        for (int s = 0; s < hc_mult; ++s) {
            col += qm[s] * __bfloat162float(residual[(static_cast<size_t>(t) * hc_mult + s) * H + c]);
        }
        const __nv_bfloat16 rb = __float2bfloat16_rn(col);
        layer_input[static_cast<size_t>(t) * H + c] = rb;
        const float rf = __bfloat162float(rb);
        sq += rf * rf;
    }
    __shared__ float red[8];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if ((tid & 31) == 0) red[tid >> 5] = sq;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.f;
        for (int w = 0; w < 8; ++w) tot += red[w];
        red[0] = rsqrtf(tot / static_cast<float>(H) + eps);
    }
    __syncthreads();
    const float rrms = red[0];
    for (int c = tid; c < H; c += blockDim.x) {
        const float rf = __bfloat162float(layer_input[static_cast<size_t>(t) * H + c]);
        const float nw = __bfloat162float(norm_w[c]);
        layer_input[static_cast<size_t>(t) * H + c] = __float2bfloat16_rn(rf * rrms * nw);
    }
}

}  // namespace

extern "C" {

int dsv4_exl3_mhc_collapse_norm(
    uint64_t residual_bf16,
    uint64_t pre_f32,
    uint64_t norm_w_bf16,
    uint64_t layer_input_bf16,
    int rows,
    int hidden,
    int hc_mult,
    float eps,
    uint64_t stream) {
    if (rows <= 0 || hidden <= 0 || hc_mult <= 0 || hc_mult > 16) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if (residual_bf16 == 0 || pre_f32 == 0 || norm_w_bf16 == 0 || layer_input_bf16 == 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    if (hc_mult == 4 && (hidden & 7) == 0 && (residual_bf16 & 15) == 0 &&
        (norm_w_bf16 & 15) == 0 && (layer_input_bf16 & 15) == 0 && hidden <= 6144) {
        return static_cast<int>(launch_pdl(
            mhc_collapse_norm_hc4_vec8_kernel<3>, dim3(rows), dim3(256), 0, s,
            reinterpret_cast<const __nv_bfloat16*>(residual_bf16),
            reinterpret_cast<const float*>(pre_f32),
            reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
            reinterpret_cast<__nv_bfloat16*>(layer_input_bf16),
            hidden,
            eps));
    }
    mhc_collapse_norm_kernel<<<rows, 256, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(residual_bf16),
        reinterpret_cast<const float*>(pre_f32),
        reinterpret_cast<const __nv_bfloat16*>(norm_w_bf16),
        reinterpret_cast<__nv_bfloat16*>(layer_input_bf16),
        hidden,
        hc_mult,
        eps);
    return static_cast<int>(cudaGetLastError());
}

__global__ void bf16_mask_token_rows_kernel(
    __nv_bfloat16* __restrict__ logits,
    const uint8_t* __restrict__ mask,
    int rows,
    int local_vocab,
    int local_tok_col) {
    const int r = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (r >= rows || mask[r] == 0) return;
    logits[static_cast<size_t>(r) * local_vocab + local_tok_col] = __float2bfloat16(-INFINITY);
}

int dsv4_exl3_bf16_mask_token_rows(
    uint64_t logits_bf16,
    uint64_t mask_u8,
    int rows,
    int local_vocab,
    int local_tok_col,
    uint64_t stream) {
    if (rows <= 0 || local_tok_col < 0 || local_tok_col >= local_vocab) {
        return static_cast<int>(cudaSuccess);
    }
    if (logits_bf16 == 0 || mask_u8 == 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int threads = 64;
    const int blocks = (rows + threads - 1) / threads;
    bf16_mask_token_rows_kernel<<<blocks, threads, 0, s>>>(
        reinterpret_cast<__nv_bfloat16*>(logits_bf16),
        reinterpret_cast<const uint8_t*>(mask_u8),
        rows,
        local_vocab,
        local_tok_col);
    return static_cast<int>(cudaGetLastError());
}

int dsv4_exl3_mhc_post_update_and_mixes_fp8(
    uint64_t x_bf16,
    uint64_t residual_bf16,
    uint64_t comb_f32,
    uint64_t post_f32,
    uint64_t residual_out_bf16,
    uint64_t hc_fn_fp8,
    uint64_t hc_fn_scale_f32,
    uint64_t hc_scale_f32,
    uint64_t hc_base_f32,
    uint64_t out_pre_f32,
    uint64_t out_post_f32,
    uint64_t out_comb_f32,
    int rows,
    int hidden,
    int hc_mult,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    uint64_t stream) {
    if (rows <= 0 || hidden <= 0 || hc_mult != 4 || sinkhorn_iters <= 0 || x_bf16 == 0 || residual_bf16 == 0 ||
        comb_f32 == 0 || post_f32 == 0 || residual_out_bf16 == 0 || hc_fn_fp8 == 0 || hc_fn_scale_f32 == 0 ||
        hc_scale_f32 == 0 || hc_base_f32 == 0 || out_pre_f32 == 0 || out_post_f32 == 0 || out_comb_f32 == 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    const bool fused_ok = ((hidden & 127) == 0) && ((x_bf16 & 15) == 0) && ((residual_bf16 & 15) == 0) &&
                          ((residual_out_bf16 & 15) == 0) && ((hc_fn_fp8 & 3) == 0);
    if (fused_ok) {
        cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
        mhc_post_update_and_mixes_fp8_prefill_kernel<<<(rows + 21) / 22, 256, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(x_bf16),
            reinterpret_cast<const __nv_bfloat16*>(residual_bf16),
            reinterpret_cast<const float*>(comb_f32),
            reinterpret_cast<const float*>(post_f32),
            reinterpret_cast<__nv_bfloat16*>(residual_out_bf16),
            reinterpret_cast<const void*>(hc_fn_fp8),
            reinterpret_cast<const float*>(hc_fn_scale_f32),
            reinterpret_cast<const float*>(hc_scale_f32),
            reinterpret_cast<const float*>(hc_base_f32),
            reinterpret_cast<float*>(out_pre_f32),
            reinterpret_cast<float*>(out_post_f32),
            reinterpret_cast<float*>(out_comb_f32),
            rows,
            hidden,
            rms_eps,
            hc_eps,
            hc_post_alpha,
            sinkhorn_iters);
        return static_cast<int>(cudaGetLastError());
    }
    const int e1 = dsv4_exl3_mhc_post_update(
        x_bf16, residual_bf16, comb_f32, post_f32, residual_out_bf16, rows, hc_mult, hidden, stream);
    if (e1 != 0) return e1;
    return dsv4_exl3_mhc_compute_mixes_fp8_stage(
        0, residual_out_bf16, hc_fn_fp8, hc_fn_scale_f32, hc_scale_f32, hc_base_f32, out_pre_f32, out_post_f32,
        out_comb_f32, 0, 0, rows, hidden, hc_mult, rms_eps, hc_eps, hc_post_alpha, sinkhorn_iters, stream);
}

}  // extern "C"
