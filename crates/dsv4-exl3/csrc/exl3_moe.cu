// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence
// Routed MoE kernels for `dsv4-exl3` (`sm_121a`, pure CUDA, zero PyTorch/ATen):
// - Single-launch `moe_prep` (fp16 cast, `perm[ids]`, padding/depthgate mask, opt-in `union_top5` `ua2`)
// - Every-K grouped decode (`WidthSets`: <2>, <2,3,4>, <2,3,4,5>, <2,3,4,5,6>) with PDL
//   `griddepcontrol.launch_dependents()` + per-run release counters (`moe_pipe`)
// - Full-grid (`LOOP=1`) heaviest-first direct BF16 epilogue (NO `LOOP=2` moe-tail!)
// - Fused shared-expert slot `E` (packed at index `E` in bank when `has_shared_slot != 0`)
// - `L2::evict_first` strictly on read-once MoE trellis weights (NEVER on scratch/activations)
// - Mandatory stage release fences before `mbar_arrive(empty)`
// - Opt-in `wide_down_tile` (default OFF)
// - Prefill MoE path grouping slots into 16-row `M16` MMA runs and skipping empty experts

#include "exl3_common.cuh"

#include <cublas_v2.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <tuple>

namespace {

using namespace dsv4_exl3;

constexpr int WARPS = 8;
constexpr int CT = WARPS * 32;
constexpr int THREADS = CT + 32;  // 8 decode warps + 1 cp.async producer warp
constexpr int ROT_WARPS = 8;
constexpr int DECODE_RX = 8;
constexpr int PREFILL_RX = 48;               // legacy 3x16 MMA tiles (96 regs, 2 CTAs/SM)
constexpr int PREFILL_HS_BATCH = 20;         // legacy hs batch (<=18.7 MiB in L2)
constexpr int PREFILL_DOWN_BATCH = 64;       // legacy down batch
// Wave 3 2-CTA/SM Tensor-Core EXL3 Prefill MoE (`moe_prefill_tc`):
// - `TC_THREADS = 256` (8 compute warps -> `128` regs/thread @ true 2 CTAs/SM on SM121 = ZERO spills across all sets!)
// - 1-stage-lag `tid == 0` TMA ring (`wait(empty[pi-1])` -> 0-cycle instant hit, ZERO warp-0 stalls!)
// - `TC_RX = 64` (4x16 MMA tiles -> decodes each EXL3 trellis tile ONCE per 64 rows!)
// - Dynamic SMEM <= 42.0 KiB (`gu`) / <= 40.0 KiB (`down`) <= 45.1 KiB -> guaranteed 2 CTAs/SM!
// - L2-tiled `ob_lo` down+finalize bands (`<= 15 MiB` `y_acc` resident in 24 MiB L2 -> eliminates 6x `y_acc` DRAM RMW!).
constexpr int TC_THREADS = 256;
constexpr int TC_RX = 64;
constexpr int TC_HS_BATCH = 20;              // matches PREFILL_HS_BATCH=20 -> zero extra drain barriers (`13.1 MiB` @ nr=32)!
constexpr int TC_GU_PAIR_PIPE = 3;           // 3 fused K=32 TMA stages (39.0 KiB @ K=5, 42.0 KiB @ K=6)
constexpr int TC_DN_PAIR_PIPE = 4;           // 4 fused K=32 TMA stages (36.0 KiB @ K=5 OBI=2, 40.0 KiB @ K=6)
constexpr int MAX_DECODE_SLOTS = 256;
constexpr int MAX_PREFILL_SLOTS = 49152;     // fits 8192 rows x topk=6 in 1 pass
constexpr int MAX_PREFILL_RUNS = 2048;       // covers E<=512 + MAX_PREFILL_SLOTS/PREFILL_RX
constexpr int MAX_PREFILL_YACC_ROWS = 8192;  // FP32 y_acc[8192, H] -> 1-pass pp=8192!
constexpr int MAX_EXPERTS = 512;             // covers DeepSeek-V4-Flash (384 + shared) and drafter (128 + shared)
constexpr int DECODE_PIPE = 8;
constexpr int PREFILL_PIPE = 6;
constexpr int PREFILL_PAIR_PIPE = PREFILL_PIPE / 2;  // 3 fused K=32 TMA stages driven by dedicated 9th warp!

// Run table layout in `rt` int32 scratch for decode (`MAX_DECODE_SLOTS`)
constexpr int RT_RC = 0;
constexpr int RT_P = 16;
constexpr int RT_N = RT_P + MAX_DECODE_SLOTS;
constexpr int RT_SLOT = RT_N + MAX_DECODE_SLOTS;
constexpr int RT_NV = RT_SLOT + MAX_DECODE_SLOTS * DECODE_RX;
constexpr int RT_DONE = RT_NV + MAX_DECODE_SLOTS;
constexpr int RT_SEL = RT_DONE + MAX_DECODE_SLOTS;
constexpr int RT_RENORM = RT_SEL + MAX_DECODE_SLOTS;
constexpr int RT_DECODE_LEN = RT_RENORM + MAX_DECODE_SLOTS;

// Run table layout in `rt` int32 scratch for prefill (`MAX_PREFILL_RUNS`, stride `TC_RX=64` covers legacy `48`)
constexpr int PRT_RC = 0;
constexpr int PRT_LAST64 = 1;  // 1-past-the-end index of last run with nr > PREFILL_RX (0 if none)
constexpr int PRT_NLE48 = 2;   // total count of runs with nr <= PREFILL_RX
constexpr int PRT_P = 16;
constexpr int PRT_N = PRT_P + MAX_PREFILL_RUNS;
constexpr int PRT_ACT_OFF = PRT_N + MAX_PREFILL_RUNS;
constexpr int PRT_DONE = PRT_ACT_OFF + MAX_PREFILL_RUNS;
constexpr int PRT_MULTI = PRT_DONE + MAX_PREFILL_RUNS;
constexpr int PRT_SLOT = PRT_MULTI + MAX_PREFILL_RUNS;
constexpr int PRT_PREFILL_LEN = PRT_SLOT + MAX_PREFILL_RUNS * TC_RX;

static_assert(PRT_PREFILL_LEN >= RT_DECODE_LEN, "prefill rt covers decode rt");
static_assert(TC_RX >= PREFILL_RX, "TC_RX must cover legacy PREFILL_RX slot stride");

template <int... B>
struct BitList {};

using WidthSets = std::tuple<BitList<2>, BitList<2, 3, 4>, BitList<2, 3, 4, 5>, BitList<2, 3, 4, 5, 6>>;
constexpr int N_WIDTH_SETS = std::tuple_size_v<WidthSets>;
template <int S>
using Widths = std::tuple_element_t<S, WidthSets>;

template <int... B>
constexpr unsigned mask_of(BitList<B...>) {
    return ((1u << B) | ...);
}

template <int S = 0>
int width_set_for(unsigned mask) {
    if constexpr (S == N_WIDTH_SETS) {
        return N_WIDTH_SETS - 1;
    } else {
        return (mask != 0u && (mask & ~mask_of(Widths<S>{})) == 0u) ? S : width_set_for<S + 1>(mask);
    }
}

struct MoeLayer {
    const unsigned char* w13;
    const unsigned char* w2;
    const int64_t* off1;
    const int64_t* off3;
    const int64_t* off2;
    const int* kgu;
    const int* kd;
    const half* gu_suh;  // [E (+1 if sh != 0), 2, H]
    const half* gu_svh;  // [E (+1 if sh != 0), 2, I]
    const half* d_suh;   // [E (+1 if sh != 0), I]
    const half* d_svh;   // [E (+1 if sh != 0), H]
    int E, H, I;
    // Shared expert as physical slot E (`sh != 0`, stored at index `E` in the bank tables above).
    int sh;
};

__device__ __forceinline__ const unsigned char* w1_of(const MoeLayer& L, int p) { return L.w13 + L.off1[p]; }
__device__ __forceinline__ const unsigned char* w3_of(const MoeLayer& L, int p) { return L.w13 + L.off3[p]; }
__device__ __forceinline__ const unsigned char* w2_of(const MoeLayer& L, int p) { return L.w2 + L.off2[p]; }
__device__ __forceinline__ int kgu_of(const MoeLayer& L, int p) { return L.kgu[p]; }
__device__ __forceinline__ int kd_of(const MoeLayer& L, int p) { return L.kd[p]; }
__device__ __forceinline__ const half* gu_suh_of(const MoeLayer& L, int p, int g) {
    return L.gu_suh + (static_cast<size_t>(p) * 2 + g) * L.H;
}
__device__ __forceinline__ const half* gu_svh_of(const MoeLayer& L, int p, int g) {
    return L.gu_svh + (static_cast<size_t>(p) * 2 + g) * L.I;
}
__device__ __forceinline__ const half* d_suh_of(const MoeLayer& L, int p) {
    return L.d_suh + static_cast<size_t>(p) * L.I;
}
__device__ __forceinline__ const half* d_svh_of(const MoeLayer& L, int p) {
    return L.d_svh + static_cast<size_t>(p) * L.H;
}

struct MoeCall {
    const __nv_bfloat16* x;
    int x_stride;
    const int32_t* ids;  // [m, top_k]
    int ids_stride;
    const float* w;      // [m, top_k]
    int w_stride;
    const int64_t* perm; // optional [E] logical -> physical; null = identity
    const uint8_t* pad;  // optional [m] bool/u8 padding mask; null = none
    __nv_bfloat16* out;
    const __nv_bfloat16* add_in;
    int out_stride;
    int m, top_k;
    int shared;          // 1 if slot E is added as pick top_k with weight 1.0
    int union_top5;      // 0=off, 1=ua2, 2=ua, 3=ua4_shared, 4=ua4_core (m <= 8, top_k == 6)
    float limit;         // swiglu_limit (10.0)
    half* hs;
    half* act;
    float* ys;
    int* rt;
    int* ctr;
};

__device__ __forceinline__ int picks(const MoeCall& c) { return c.top_k + c.shared; }

__device__ __forceinline__ bool is_padded(const MoeCall& c, int t) {
    return c.pad != nullptr && c.pad[t] != 0;
}

__device__ __forceinline__ int raw_expert_id(const MoeCall& c, int t, int j) {
    if (is_padded(c, t)) return -1;
    return __ldcg(c.ids + static_cast<size_t>(t) * c.ids_stride + j);
}

// Resolves physical expert slot for `(token t, pick j)`, applying padding mask,
// optional `union_top5` (`1=ua2`, `2=ua`, `3=ua4_shared`, `4=ua4_core`) pick dropping, and `perm[id]`.
__device__ __forceinline__ int resolve_pick_slot(const MoeLayer& L, const MoeCall& c, int t, int j) {
    if (j == c.top_k) return is_padded(c, t) ? -1 : L.E;
    const int id = raw_expert_id(c, t, j);
    if (id < 0 || id >= L.E) return -1;
    const int u_mode = c.union_top5 & 0x7;
    if (u_mode > 0 && c.m <= 8 && c.top_k == 6) {
        const int drop_from = (u_mode >= 3) ? 4 : 5;
        if (j >= drop_from) {
            const int core_k = (u_mode == 2) ? 5 : ((u_mode == 4) ? 4 : c.top_k);
            bool shared_by_other = false;
            for (int t2 = 0; t2 < c.m && !shared_by_other; ++t2) {
                if (t2 == t || is_padded(c, t2)) continue;
                for (int j2 = 0; j2 < core_k; ++j2) {
                    if (raw_expert_id(c, t2, j2) == id) {
                        shared_by_other = true;
                        break;
                    }
                }
            }
            if (!shared_by_other) return -1;
        }
    }
    return c.perm != nullptr ? static_cast<int>(c.perm[id]) : id;
}

__device__ __forceinline__ void consumer_sync() {
    asm volatile("bar.sync 1, %0;\n" :: "n"(CT) : "memory");
}

// -----------------------------------------------------------------------------
// Standalone single-launch `moe_prep` (fp16 cast, perm[ids], masked rw16 + opt-in ua2)

__global__ void __launch_bounds__(256) moe_prep_standalone_kernel(
    const __nv_bfloat16* __restrict__ x,
    int x_stride,
    const int32_t* __restrict__ ids,
    int ids_stride,
    const float* __restrict__ w,
    int w_stride,
    const int64_t* __restrict__ perm,
    const uint8_t* __restrict__ pad,
    int rows,
    int hidden,
    int topk,
    int num_experts,
    int union_top5,
    half* __restrict__ x16,
    int32_t* __restrict__ sel,
    half* __restrict__ rw16) {
    const int row = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(threadIdx.x);
    if (t < topk) {
        const bool is_pad = (pad != nullptr && pad[row] != 0);
        int id = is_pad ? -1 : ids[static_cast<size_t>(row) * ids_stride + t];
        bool keep = (id >= 0 && id < num_experts);
        if (keep && union_top5 && rows <= 8 && topk == 6 && t == 5) {
            bool shared = false;
            for (int r2 = 0; r2 < rows && !shared; ++r2) {
                if (r2 == row || (pad != nullptr && pad[r2] != 0)) continue;
                for (int j2 = 0; j2 < topk; ++j2) {
                    if (ids[static_cast<size_t>(r2) * ids_stride + j2] == id) {
                        shared = true;
                        break;
                    }
                }
            }
            if (!shared) keep = false;
        }
        sel[static_cast<size_t>(row) * topk + t] = keep ? (perm ? static_cast<int32_t>(perm[id]) : id) : -1;
        rw16[static_cast<size_t>(row) * topk + t] =
            __float2half_rn(keep ? w[static_cast<size_t>(row) * w_stride + t] : 0.0f);
    }
    const __nv_bfloat16* src = x + static_cast<size_t>(row) * x_stride;
    half* dst = x16 + static_cast<size_t>(row) * hidden;
    for (int i = t; i < hidden; i += 256) {
        dst[i] = __float2half_rn(__bfloat162float(src[i]));
    }
}

// -----------------------------------------------------------------------------
// Decode path (`rows * kp <= MAX_DECODE_SLOTS`):
// 1. `smoe_decode_rot`: builds heaviest-first run table, zeroes RT_DONE, rotates inputs

__device__ void build_decode_runs(const MoeLayer& L, const MoeCall& c) {
    __shared__ int ph[MAX_DECODE_SLOTS];
    __shared__ int lead[MAX_DECODE_SLOTS];
    __shared__ int rowi[MAX_DECODE_SLOTS];
    __shared__ int cnt[MAX_DECODE_SLOTS];
    __shared__ int start[MAX_DECODE_SLOTS];
    const int kp = picks(c);
    const int n = c.m * kp;

    for (int s = threadIdx.x; s < n; s += blockDim.x) {
        const int p = resolve_pick_slot(L, c, s / kp, s % kp);
        ph[s] = p;
        c.rt[RT_SEL + s] = p;
    }
    __syncthreads();

    for (int s = threadIdx.x; s < n; s += blockDim.x) {
        int ld = -1, ri = 0, ct = 0;
        if (ph[s] >= 0) {
            for (int q = 0; q < n; ++q) {
                if (ph[q] == ph[s]) {
                    if (ld < 0) ld = q;
                    if (q < s) ++ri;
                    ++ct;
                }
            }
        }
        lead[s] = ld;
        rowi[s] = ri;
        cnt[s] = ct;
    }
    __syncthreads();

    // Heaviest-first: higher physical slot (= higher K, and shared slot E first!) starts first.
    for (int s = threadIdx.x; s < n; s += blockDim.x) {
        int st = 0;
        if (lead[s] == s) {
            for (int q = 0; q < n; ++q) {
                if (lead[q] == q && ph[q] > ph[s]) st += (cnt[q] + DECODE_RX - 1) / DECODE_RX;
            }
        }
        start[s] = st;
    }
    __syncthreads();

    int* rt = c.rt;
    for (int s = threadIdx.x; s < n; s += blockDim.x) {
        if (ph[s] < 0) continue;
        const int ld = lead[s];
        const int r = start[ld] + rowi[s] / DECODE_RX;
        const int i = rowi[s] % DECODE_RX;
        rt[RT_SLOT + r * DECODE_RX + i] = s;
        if (i == 0) {
            rt[RT_P + r] = ph[s];
            rt[RT_N + r] = min(DECODE_RX, cnt[ld] - (rowi[s] / DECODE_RX) * DECODE_RX);
        }
    }
    if (threadIdx.x == 0) {
        int rc = 0;
        for (int q = 0; q < n; ++q) {
            if (lead[q] == q) rc += (cnt[q] + DECODE_RX - 1) / DECODE_RX;
        }
        rt[RT_RC] = rc;
    }
    for (int r = threadIdx.x; r < MAX_DECODE_SLOTS; r += blockDim.x) {
        rt[RT_DONE + r] = 0;
    }
    for (int t = threadIdx.x; t < c.m; t += blockDim.x) {
        int nv = 0;
        int nv_routed = 0;
        for (int j = 0; j < kp; ++j) {
            const bool kept = (ph[t * kp + j] >= 0);
            nv += kept;
            if (j < c.top_k) nv_routed += kept;
        }
        rt[RT_NV + t] = nv;
        float renorm = 1.0f;
        if ((c.union_top5 & 8) != 0 && (c.union_top5 & 0x7) > 0 && nv_routed > 0 && nv_routed < c.top_k && !is_padded(c, t)) {
            float sum_all = 0.0f;
            float sum_kept = 0.0f;
            for (int j = 0; j < c.top_k; ++j) {
                const float wv = __ldcg(c.w + static_cast<size_t>(t) * c.w_stride + j);
                sum_all += wv;
                if (ph[t * kp + j] >= 0) sum_kept += wv;
            }
            if (sum_kept > 1e-6f) renorm = sum_all / sum_kept;
        }
        rt[RT_RENORM + t] = __float_as_int(renorm);
        if (nv == 0) {
            for (int h = 0; h < L.H; h += 4) {
                *reinterpret_cast<uint2*>(c.out + static_cast<size_t>(t) * c.out_stride + h) =
                    (c.add_in != nullptr)
                        ? *reinterpret_cast<const uint2*>(c.add_in + static_cast<size_t>(t) * c.out_stride + h)
                        : make_uint2(0u, 0u);
            }
        }
    }
}

__device__ __forceinline__ void rot_unit_pair(const MoeLayer& L, const MoeCall& c, int s, int p, int hb,
                                              int lane) {
    if (p < 0) return;
    const int t = s / picks(c);
    const int col = hb * 128 + lane * 4;
    const uint2 xv = __ldg(reinterpret_cast<const uint2*>(c.x + static_cast<size_t>(t) * c.x_stride + col));
    const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));

    float hg[4], hu[4];
    unpack_h4(__ldg(reinterpret_cast<const uint2*>(gu_suh_of(L, p, 0) + col)), hg);
    unpack_h4(__ldg(reinterpret_cast<const uint2*>(gu_suh_of(L, p, 1) + col)), hu);

    const int kt = hb * 8 + (lane >> 2);
    const size_t base = (static_cast<size_t>(s) * (L.H / 16) + kt) * 2;
    const int lane_off = (lane & 3) * 4;

    float vg[4] = {x01.x * hg[0], x01.y * hg[1], x23.x * hg[2], x23.y * hg[3]};
    had128(vg, lane);
    *reinterpret_cast<uint2*>(c.hs + (base + 0) * 16 + lane_off) =
        pack_h4(vg[0] * RSQRT128, vg[1] * RSQRT128, vg[2] * RSQRT128, vg[3] * RSQRT128);

    float vu[4] = {x01.x * hu[0], x01.y * hu[1], x23.x * hu[2], x23.y * hu[3]};
    had128(vu, lane);
    *reinterpret_cast<uint2*>(c.hs + (base + 1) * 16 + lane_off) =
        pack_h4(vu[0] * RSQRT128, vu[1] * RSQRT128, vu[2] * RSQRT128, vu[3] * RSQRT128);
}

__global__ void __launch_bounds__(ROT_WARPS * 32) smoe_decode_rot(const __grid_constant__ MoeLayer L,
                                                                  const __grid_constant__ MoeCall c) {
    griddep_wait();
    griddep_launch();
    const int worker_blocks = static_cast<int>(gridDim.x) - 1;
    if (static_cast<int>(blockIdx.x) == worker_blocks) {
        build_decode_runs(L, c);
        return;
    }
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int hbn = L.H / 128;
    const int kp = picks(c);
    const int tasks = c.m * kp * hbn;
    for (int u = static_cast<int>(blockIdx.x) * ROT_WARPS + warp; u < tasks;
         u += worker_blocks * ROT_WARPS) {
        const int s = u / hbn;
        const int p = resolve_pick_slot(L, c, s / kp, s % kp);
        rot_unit_pair(L, c, s, p, u % hbn, lane);
    }
}

// -----------------------------------------------------------------------------
// Decode gate+up (`smoe_decode_gu`) with WidthSets specialization + per-run release counter

__host__ __device__ constexpr int gu_stage_bytes_decode(int K) {
    return 2 * WARPS * 32 * K + DECODE_RX * 64;
}

__host__ __device__ constexpr int gu_smem_bytes_decode(int K) {
    const int ring = DECODE_PIPE * gu_stage_bytes_decode(K);
    const int sy = 2 * DECODE_RX * 128 * 4;
    return ring > sy ? ring : sy;
}

template <int K, int CB = 0>
__device__ __forceinline__ void gu_decode_item(const MoeLayer& L, const MoeCall& c, int rc, int p, int nr, int cb,
                                               unsigned char* ring, uint64_t* full, uint64_t* empty) {
    constexpr int TB = 32 * K;
    constexpr int CH = WARPS * TB;
    constexpr int SB = gu_stage_bytes_decode(K);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int kts = L.H / 16;

    if (warp == WARPS) {
        const size_t row_bytes = static_cast<size_t>(L.I / 16) * TB;
        const unsigned char* g1 = w1_of(L, p) + static_cast<size_t>(cb) * CH;
        const unsigned char* g3 = w3_of(L, p) + static_cast<size_t>(cb) * CH;
        const int my_row = lane >> 2;
        const int my_slot = my_row < nr ? c.rt[RT_SLOT + rc * DECODE_RX + my_row] : 0;
        const uint32_t ring_s = smem_u32(ring);
        const uint32_t full_s = smem_u32(full);
        const uint32_t empty_s = smem_u32(empty);
        const uint64_t pol = moe_weight_evict_first_policy();
#pragma unroll 1
        for (int kk = 0; kk < kts; ++kk) {
            const int s = kk % DECODE_PIPE;
            if (kk >= DECODE_PIPE) mbar_wait_s(empty_s + s * 8, ((kk / DECODE_PIPE) - 1) & 1);
            const uint32_t st = ring_s + s * SB;
            const unsigned char* a1 = g1 + kk * row_bytes;
            const unsigned char* a3 = g3 + kk * row_bytes;
            for (int i = lane; i < CH / 16; i += 32) {
                cp_async16_evict_first(st + i * 16, a1 + i * 16, pol);
                cp_async16_evict_first(st + CH + i * 16, a3 + i * 16, pol);
            }
            if (my_row < nr) {
                cp_async16(st + 2 * CH + lane * 16, c.hs + (static_cast<size_t>(my_slot) * kts + kk) * 32 + (lane & 3) * 8);
            }
            cp_async_arrive_noinc(full_s + s * 8);
        }
        return;
    }

    const int gq = lane >> 2;
    const int tq = lane & 3;
    const LaneDq<K> cfg(lane);
    float g0[4] = {0.f, 0.f, 0.f, 0.f}, g1[4] = {0.f, 0.f, 0.f, 0.f};
    float u0[4] = {0.f, 0.f, 0.f, 0.f}, u1[4] = {0.f, 0.f, 0.f, 0.f};
    const uint32_t full_s = smem_u32(full);
    const uint32_t empty_s = smem_u32(empty);
    const unsigned char* wt = ring + warp * TB;
    const unsigned char* xr = ring + 2 * CH + gq * 64;

#pragma unroll 1
    for (int kk = 0; kk < kts; kk += 2) {
        const int s0 = kk % DECODE_PIPE;
        const uint32_t par = (kk / DECODE_PIPE) & 1;
        mbar_wait_s(full_s + s0 * 8, par);
        mbar_wait_s(full_s + s0 * 8 + 8, par);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int off = (s0 + h) * SB;
            half2 fg0[2], fg1[2], fu0[2], fu1[2];
            decode_tile<K, CB>(reinterpret_cast<const uint32_t*>(wt + off), cfg, fg0, fg1);
            decode_tile<K, CB>(reinterpret_cast<const uint32_t*>(wt + off + CH), cfg, fu0, fu1);
            const uint32_t* xa = reinterpret_cast<const uint32_t*>(xr + off);
            const uint32_t ag[4] = {xa[tq], 0u, xa[tq + 4], 0u};
            const uint32_t au[4] = {xa[8 + tq], 0u, xa[12 + tq], 0u};
            mma16816(g0, ag, fg0);
            mma16816(g1, ag, fg1);
            mma16816(u0, au, fu0);
            mma16816(u1, au, fu1);
        }
        stage_release_fence();
        if (lane == 0) {
            mbar_arrive_s(empty_s + s0 * 8);
            mbar_arrive_s(empty_s + s0 * 8 + 8);
        }
    }

    consumer_sync();
    float* syg = reinterpret_cast<float*>(ring);
    float* syu = syg + DECODE_RX * 128;
    const int col = warp * 16 + 2 * tq;
    syg[gq * 128 + col] = g0[0];
    syg[gq * 128 + col + 1] = g0[1];
    syg[gq * 128 + col + 8] = g1[0];
    syg[gq * 128 + col + 9] = g1[1];
    syu[gq * 128 + col] = u0[0];
    syu[gq * 128 + col + 1] = u0[1];
    syu[gq * 128 + col + 8] = u1[0];
    syu[gq * 128 + col + 9] = u1[1];
    consumer_sync();

    if (warp < nr) {
        const int r = warp;
        float gv[4], uv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            gv[j] = syg[r * 128 + lane * 4 + j];
            uv[j] = syu[r * 128 + lane * 4 + j];
        }
        had128(gv, lane);
        had128(uv, lane);
        const int ic = cb * 128 + lane * 4;
        float sg[4], su[4], sd[4];
        unpack_h4(*reinterpret_cast<const uint2*>(gu_svh_of(L, p, 0) + ic), sg);
        unpack_h4(*reinterpret_cast<const uint2*>(gu_svh_of(L, p, 1) + ic), su);
        unpack_h4(*reinterpret_cast<const uint2*>(d_suh_of(L, p) + ic), sd);
        float a[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float g = gv[j] * RSQRT128 * sg[j];
            const float u = uv[j] * RSQRT128 * su[j];
            a[j] = swiglu_clamp_f32(g, u, c.limit) * sd[j];
        }
        had128(a, lane);
        half* dst = c.act + ((static_cast<size_t>(rc) * (L.I / 16) + cb * 8 + (lane >> 2)) * DECODE_RX + r) * 16 +
                    (lane & 3) * 4;
        *reinterpret_cast<uint2*>(dst) = pack_h4(a[0] * RSQRT128, a[1] * RSQRT128, a[2] * RSQRT128, a[3] * RSQRT128);
    }

    // Per-run release counter for `moe_pipe` overlap with `smoe_decode_down`.
    __threadfence();
    consumer_sync();
    if (threadIdx.x == 0) red_release_gpu_add(c.rt + RT_DONE + rc, 1);
}

template <int CB, int... B>
__device__ __forceinline__ void dispatch_gu_decode(int bits, BitList<B...>, const MoeLayer& L, const MoeCall& c, int rc,
                                                   int p, int nr, int cb, unsigned char* ring, uint64_t* full,
                                                   uint64_t* empty) {
    ((bits == B ? (gu_decode_item<B, CB>(L, c, rc, p, nr, cb, ring, full, empty), 0) : 0), ...);
}

template <int SET, int CB = 0>
__global__ void __launch_bounds__(THREADS, 1) smoe_decode_gu(const __grid_constant__ MoeLayer L,
                                                             const __grid_constant__ MoeCall c) {
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ __align__(8) uint64_t full[DECODE_PIPE];
    __shared__ __align__(8) uint64_t empty[DECODE_PIPE];
    const int nI = L.I / 128;
    const int rc = static_cast<int>(blockIdx.x) / nI;
    const int cb = static_cast<int>(blockIdx.x) % nI;

    griddep_wait();
    griddep_launch();  // Release `smoe_decode_down` via PDL as soon as all gu blocks are scheduled.
    if (rc >= c.rt[RT_RC]) return;
    const int p = c.rt[RT_P + rc];
    const int nr = c.rt[RT_N + rc];
    if (threadIdx.x == 0) {
        for (int s = 0; s < DECODE_PIPE; ++s) {
            mbar_init(&full[s], 32);
            mbar_init(&empty[s], WARPS);
        }
        mbar_fence_init();
    }
    __syncthreads();
    dispatch_gu_decode<CB>(kgu_of(L, p), Widths<SET>{}, L, c, rc, p, nr, cb, smem, full, empty);
}

// -----------------------------------------------------------------------------
// Decode down (`smoe_decode_down`) — full grid (`LOOP=1`!), per-run release wait,
// direct BF16 epilogue in deterministic pick order, opt-in `wide_down_tile` (OBI=4 vs default OBI=2)

__host__ __device__ constexpr int dn_stage_bytes_decode(int K, int OBI) {
    return OBI * WARPS * 32 * K + DECODE_RX * 32;
}

__host__ __device__ constexpr int dn_smem_bytes_decode(int K, int OBI) {
    const int ring = DECODE_PIPE * dn_stage_bytes_decode(K, OBI);
    const int sy = DECODE_RX * OBI * 128 * 4;
    return ring > sy ? ring : sy;
}

template <int K, int OBI, int CB = 0>
__device__ __forceinline__ void down_decode_item(const MoeLayer& L, const MoeCall& c, int rc, int p, int nr, int ob0,
                                                 unsigned char* ring, uint64_t* full, uint64_t* empty, int* last) {
    constexpr int TB = 32 * K;
    constexpr int CH = OBI * WARPS * TB;
    constexpr int SB = dn_stage_bytes_decode(K, OBI);
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int kts = L.I / 16;

    if (warp == WARPS) {
        const size_t row_bytes = static_cast<size_t>(L.H / 16) * TB;
        const unsigned char* g2 = w2_of(L, p) + static_cast<size_t>(ob0) * WARPS * TB;
        const unsigned char* a0 = reinterpret_cast<const unsigned char*>(c.act + static_cast<size_t>(rc) * kts * DECODE_RX * 16);
        const uint32_t ring_s = smem_u32(ring);
        const uint32_t full_s = smem_u32(full);
        const uint32_t empty_s = smem_u32(empty);
        const uint64_t pol = moe_weight_evict_first_policy();
        const int pre = kts < DECODE_PIPE ? kts : DECODE_PIPE;
        // Prefetch static down weights while gate/up finishes (PDL overlap).
        for (int kk = 0; kk < pre; ++kk) {
            const uint32_t st = ring_s + kk * SB;
            const unsigned char* src = g2 + kk * row_bytes;
            for (int i = lane; i < CH / 16; i += 32) cp_async16_evict_first(st + i * 16, src + i * 16, pol);
        }
        // Per-run release counter wait (`moe_pipe`): start down as soon as THIS run's gate/up completes!
        while (ld_acquire_gpu(c.rt + RT_DONE + rc) < L.I / 128) __nanosleep(128);
        griddep_launch();
        for (int kk = 0; kk < pre; ++kk) {
            if (lane < nr * 2) {
                cp_async16(ring_s + kk * SB + CH + lane * 16, a0 + static_cast<size_t>(kk) * DECODE_RX * 32 + lane * 16);
            }
            cp_async_arrive_noinc(full_s + kk * 8);
        }
#pragma unroll 1
        for (int kk = pre; kk < kts; ++kk) {
            const int s = kk % DECODE_PIPE;
            mbar_wait_s(empty_s + s * 8, ((kk / DECODE_PIPE) - 1) & 1);
            const uint32_t st = ring_s + s * SB;
            const unsigned char* src = g2 + kk * row_bytes;
            for (int i = lane; i < CH / 16; i += 32) cp_async16_evict_first(st + i * 16, src + i * 16, pol);
            if (lane < nr * 2) {
                cp_async16(st + CH + lane * 16, a0 + static_cast<size_t>(kk) * DECODE_RX * 32 + lane * 16);
            }
            cp_async_arrive_noinc(full_s + s * 8);
        }
        return;
    }

    if (lane == 0) {
        while (ld_acquire_gpu(c.rt + RT_DONE + rc) < L.I / 128) __nanosleep(128);
    }
    __syncwarp();
    griddep_launch();

    const int gq = lane >> 2;
    const int tq = lane & 3;
    const LaneDq<K> cfg(lane);
    float acc[OBI][2][4];
#pragma unroll
    for (int o = 0; o < OBI; ++o)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[o][h][j] = 0.f;

    const uint32_t full_s = smem_u32(full);
    const uint32_t empty_s = smem_u32(empty);
    const unsigned char* wt = ring + warp * TB;
    const unsigned char* xr = ring + CH + gq * 32;

#pragma unroll 1
    for (int kk = 0; kk < kts; kk += 2) {
        const int s0 = kk % DECODE_PIPE;
        const uint32_t par = (kk / DECODE_PIPE) & 1;
        mbar_wait_s(full_s + s0 * 8, par);
        mbar_wait_s(full_s + s0 * 8 + 8, par);
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int off = (s0 + h) * SB;
            const uint32_t* xa = reinterpret_cast<const uint32_t*>(xr + off);
            const uint32_t a[4] = {xa[tq], 0u, xa[tq + 4], 0u};
#pragma unroll
            for (int o = 0; o < OBI; ++o) {
                half2 f0[2], f1[2];
                decode_tile<K, CB>(reinterpret_cast<const uint32_t*>(wt + off + o * WARPS * TB), cfg, f0, f1);
                mma16816(acc[o][0], a, f0);
                mma16816(acc[o][1], a, f1);
            }
        }
        stage_release_fence();
        if (lane == 0) {
            mbar_arrive_s(empty_s + s0 * 8);
            mbar_arrive_s(empty_s + s0 * 8 + 8);
        }
    }

    consumer_sync();
    float* sy = reinterpret_cast<float*>(ring);
    const int col = warp * 16 + 2 * tq;
#pragma unroll
    for (int o = 0; o < OBI; ++o) {
        float* row = sy + gq * (OBI * 128) + o * 128;
        row[col] = acc[o][0][0];
        row[col + 1] = acc[o][0][1];
        row[col + 8] = acc[o][1][0];
        row[col + 9] = acc[o][1][1];
    }
    consumer_sync();

    const int kp = picks(c);
    for (int u = warp; u < nr * OBI; u += WARPS) {
        const int r = u / OBI, o = u % OBI;
        const int s = c.rt[RT_SLOT + rc * DECODE_RX + r];
        const int j = s % kp;
        const int tok = s / kp;
        const float renorm = (j < c.top_k && (c.union_top5 & 8) != 0) ? __int_as_float(c.rt[RT_RENORM + tok]) : 1.f;
        const float wgt = (j < c.top_k) ? (__ldcg(c.w + static_cast<size_t>(tok) * c.w_stride + j) * renorm) : 1.f;
        float v[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sy[r * (OBI * 128) + o * 128 + lane * 4 + i];
        had128(v, lane);
        const int hc = (ob0 + o) * 128 + lane * 4;
        float sv[4];
        unpack_h4(*reinterpret_cast<const uint2*>(d_svh_of(L, p) + hc), sv);
        *reinterpret_cast<float4*>(c.ys + static_cast<size_t>(s) * L.H + hc) =
            make_float4(v[0] * RSQRT128 * sv[0] * wgt, v[1] * RSQRT128 * sv[1] * wgt,
                        v[2] * RSQRT128 * sv[2] * wgt, v[3] * RSQRT128 * sv[3] * wgt);
    }

    __threadfence();
    consumer_sync();
    if (threadIdx.x < nr * OBI) {
        const int r = threadIdx.x / OBI, o = threadIdx.x % OBI;
        const int t = c.rt[RT_SLOT + rc * DECODE_RX + r] / kp;
        const int prev = atomicAdd(&c.ctr[t * (L.H / 128) + ob0 + o], 1);
        last[threadIdx.x] = (prev == c.rt[RT_NV + t] - 1);
    }
    consumer_sync();
    __threadfence();

    for (int u = warp; u < nr * OBI; u += WARPS) {
        if (!last[u]) continue;
        const int r = u / OBI, o = u % OBI;
        const int t = c.rt[RT_SLOT + rc * DECODE_RX + r] / kp;
        const int hc = (ob0 + o) * 128 + lane * 4;
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int j = 0; j < kp; ++j) {
            if (c.rt[RT_SEL + t * kp + j] < 0) continue;
            const float4 y = __ldcg(reinterpret_cast<const float4*>(c.ys + (static_cast<size_t>(t) * kp + j) * L.H + hc));
            sum.x += y.x;
            sum.y += y.y;
            sum.z += y.z;
            sum.w += y.w;
        }
        if (c.add_in != nullptr) {
            const uint2 av = *reinterpret_cast<const uint2*>(c.add_in + static_cast<size_t>(t) * c.out_stride + hc);
            const float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.x));
            const float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&av.y));
            sum.x += a01.x;
            sum.y += a01.y;
            sum.z += a23.x;
            sum.w += a23.y;
        }
        *reinterpret_cast<uint2*>(c.out + static_cast<size_t>(t) * c.out_stride + hc) =
            pack_bf4(sum.x, sum.y, sum.z, sum.w);
        if (lane == 0) c.ctr[t * (L.H / 128) + ob0 + o] = 0;
    }
}

template <int OBI, int CB, int... B>
__device__ __forceinline__ void dispatch_down_decode(int bits, BitList<B...>, const MoeLayer& L, const MoeCall& c,
                                                     int rc, int p, int nr, int ob0, unsigned char* ring,
                                                     uint64_t* full, uint64_t* empty, int* last) {
    ((bits == B ? (down_decode_item<B, OBI, CB>(L, c, rc, p, nr, ob0, ring, full, empty, last), 0) : 0), ...);
}

template <int SET, int OBI, int CB = 0>
__global__ void __launch_bounds__(THREADS, 1) smoe_decode_down(const __grid_constant__ MoeLayer L,
                                                               const __grid_constant__ MoeCall c) {
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ __align__(8) uint64_t full[DECODE_PIPE];
    __shared__ __align__(8) uint64_t empty[DECODE_PIPE];
    __shared__ int last[DECODE_RX * OBI];
    const int nob = L.H / (128 * OBI);
    const int rc = static_cast<int>(blockIdx.x) / nob;
    const int ob0 = (static_cast<int>(blockIdx.x) % nob) * OBI;
    if (rc >= __ldcg(c.rt + RT_RC)) return;
    const int p = __ldcg(c.rt + RT_P + rc);
    const int nr = __ldcg(c.rt + RT_N + rc);
    if (threadIdx.x == 0) {
        for (int s = 0; s < DECODE_PIPE; ++s) {
            mbar_init(&full[s], 32);
            mbar_init(&empty[s], WARPS);
        }
        mbar_fence_init();
    }
    __syncthreads();
    dispatch_down_decode<OBI, CB>(kd_of(L, p), Widths<SET>{}, L, c, rc, p, nr, ob0, smem, full, empty, last);
}

// -----------------------------------------------------------------------------
// Prefill MoE path (`rows * kp > MAX_DECODE_SLOTS`):
// - Zero `hs` buffer: `smoe_prefill_gu<SET>` rotates `x` on the fly in `K_SLICE=128` tiles!
// - `PREFILL_RX = 32` (2x16 MMA tiles per run, skipping upper 16 rows when `nr <= 16`)
// - `MAX_PREFILL_SLOTS = 16384`, `MAX_PREFILL_YACC_ROWS = 2048` -> processes `rows = 512..2048`
//   in ONE single pass over the expert weights (eliminating 4x-14x sub-chunk re-reads!).
// - Shared expert (`slot E`) runs ONCE via device-side EXL3->FP16 dequant + cuBLAS (`CUBLAS_COMPUTE_32F`)
//   writing directly into `y_acc[rows, H]` FP32 (100% CUDA-graph safe, zero host D2H sync).
// - Routed experts use `WidthSets` specialization, `moe_pipe` PDL overlap, L2 caching on multi-run
//   hot experts (`L2::evict_first` on single-run read-once experts), and L2 `atomicAdd` into `y_acc`.

// --- Device-side shared expert prefill helpers (reads `L.E` metadata on GPU, 100% graph-safe) ---

__global__ void __launch_bounds__(256) smoe_shared_prep_x_rot_kernel(
    const __grid_constant__ MoeLayer L,
    const __nv_bfloat16* __restrict__ x,
    int x_stride,
    half* __restrict__ x_rot,
    int rows,
    int proj) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int hbn = L.H >> 7;
    const long long u = static_cast<long long>(blockIdx.x) * 8 + warp;
    const long long total = static_cast<long long>(rows) * hbn;
    if (u >= total) return;

    const int r = static_cast<int>(u / hbn);
    const int hb = static_cast<int>(u % hbn);
    const int col = hb * 128 + lane * 4;
    const uint2 xv = *reinterpret_cast<const uint2*>(x + static_cast<size_t>(r) * x_stride + col);
    float hv[4];
    unpack_h4(*reinterpret_cast<const uint2*>(gu_suh_of(L, L.E, proj) + col), hv);
    const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
    const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));
    float v[4] = {x01.x * hv[0], x01.y * hv[1], x23.x * hv[2], x23.y * hv[3]};
    had128(v, lane);
    *reinterpret_cast<uint2*>(x_rot + static_cast<size_t>(r) * L.H + col) =
        pack_h4(v[0] * RSQRT128, v[1] * RSQRT128, v[2] * RSQRT128, v[3] * RSQRT128);
}

// `kind`: 0 = w1 ([H, I]), 1 = w3 ([H, I]), 2 = w2 ([I, H], optionally N-tiled at `n0_tile * 16`).
__global__ void __launch_bounds__(256) smoe_shared_dequant_fp16_kernel(
    const __grid_constant__ MoeLayer L,
    half* __restrict__ w_fp16,
    int kind,
    int n0_tile,
    int codebook) {
    const int nt = static_cast<int>(blockIdx.x);
    const int kb = static_cast<int>(blockIdx.y);
    const unsigned char* ptr = (kind == 0) ? w1_of(L, L.E) : ((kind == 1) ? w3_of(L, L.E) : w2_of(L, L.E));
    const int k_in = (kind == 2) ? L.I : L.H;
    const int n_out = (kind == 2) ? L.H : L.I;
    const int K = (kind == 2) ? kd_of(L, L.E) : kgu_of(L, L.E);
    const int nt_abs = n0_tile + nt;
    switch (K) {
        case 2:
            if (codebook == 1) dequant_16x128_block_fp16<2, 1>(ptr, w_fp16, k_in, n_out, 0, nt_abs, nt, kb);
            else dequant_16x128_block_fp16<2, 0>(ptr, w_fp16, k_in, n_out, 0, nt_abs, nt, kb);
            break;
        case 3: dequant_16x128_block_fp16<3>(ptr, w_fp16, k_in, n_out, 0, nt_abs, nt, kb); break;
        case 4: dequant_16x128_block_fp16<4>(ptr, w_fp16, k_in, n_out, 0, nt_abs, nt, kb); break;
        case 5: dequant_16x128_block_fp16<5>(ptr, w_fp16, k_in, n_out, 0, nt_abs, nt, kb); break;
        case 6: dequant_16x128_block_fp16<6>(ptr, w_fp16, k_in, n_out, 0, nt_abs, nt, kb); break;
        default: break;
    }
}

__global__ void __launch_bounds__(256) smoe_shared_swiglu_rot_kernel(
    const __grid_constant__ MoeLayer L,
    const float* __restrict__ z_g,
    const float* __restrict__ z_u,
    half* __restrict__ a_rot,
    int rows,
    float limit) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ibn = L.I >> 7;
    const long long u = static_cast<long long>(blockIdx.x) * 8 + warp;
    const long long total = static_cast<long long>(rows) * ibn;
    if (u >= total) return;

    const int r = static_cast<int>(u / ibn);
    const int ib = static_cast<int>(u % ibn);
    const int ic = ib * 128 + lane * 4;
    const float4 zg = __ldg(reinterpret_cast<const float4*>(z_g + static_cast<size_t>(r) * L.I + ic));
    const float4 zu = __ldg(reinterpret_cast<const float4*>(z_u + static_cast<size_t>(r) * L.I + ic));
    float gv[4] = {zg.x, zg.y, zg.z, zg.w};
    float uv[4] = {zu.x, zu.y, zu.z, zu.w};
    had128(gv, lane);
    had128(uv, lane);
    float sg[4], su[4], sd[4];
    unpack_h4(*reinterpret_cast<const uint2*>(gu_svh_of(L, L.E, 0) + ic), sg);
    unpack_h4(*reinterpret_cast<const uint2*>(gu_svh_of(L, L.E, 1) + ic), su);
    unpack_h4(*reinterpret_cast<const uint2*>(d_suh_of(L, L.E) + ic), sd);
    float a[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float g = gv[j] * RSQRT128 * sg[j];
        const float uval = uv[j] * RSQRT128 * su[j];
        a[j] = swiglu_clamp_f32(g, uval, limit) * sd[j];
    }
    had128(a, lane);
    *reinterpret_cast<uint2*>(a_rot + static_cast<size_t>(r) * L.I + ic) =
        pack_h4(a[0] * RSQRT128, a[1] * RSQRT128, a[2] * RSQRT128, a[3] * RSQRT128);
}

__global__ void __launch_bounds__(256) smoe_shared_post_had_inplace_kernel(
    const __grid_constant__ MoeLayer L,
    const uint8_t* __restrict__ pad,
    const float* __restrict__ z_src,
    float* __restrict__ y_acc_ob,
    int mc,
    int total_rows,
    int r0,
    int obi,
    int n0,
    int nc) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int cbn = nc >> 7;
    const long long u = static_cast<long long>(blockIdx.x) * 8 + warp;
    const long long total = static_cast<long long>(mc) * cbn;
    if (u >= total) return;

    const int r = static_cast<int>(u / cbn);
    const int cb = static_cast<int>(u % cbn);
    const int hb = (n0 >> 7) + cb;
    const int hc = hb * 128 + lane * 4;
    const int ob_w = obi * 128;
    const int ob_idx = hb / obi;
    const int in_ob = (hb % obi) * 128 + lane * 4;
    float4* dst = reinterpret_cast<float4*>(
        y_acc_ob + (static_cast<size_t>(ob_idx) * total_rows + (r0 + r)) * ob_w + in_ob);
    if (pad != nullptr && pad[r] != 0) {
        *dst = make_float4(0.f, 0.f, 0.f, 0.f);
        return;
    }
    const float4 zv = __ldg(reinterpret_cast<const float4*>(z_src + static_cast<size_t>(r) * nc + cb * 128 + lane * 4));
    float v[4] = {zv.x, zv.y, zv.z, zv.w};
    had128(v, lane);
    float sv[4];
    unpack_h4(*reinterpret_cast<const uint2*>(d_svh_of(L, L.E) + hc), sv);
    *dst = make_float4(v[0] * RSQRT128 * sv[0], v[1] * RSQRT128 * sv[1],
                       v[2] * RSQRT128 * sv[2], v[3] * RSQRT128 * sv[3]);
}

inline size_t moe_align256(size_t n) { return (n + 255u) & ~size_t(255u); }

// Exact workspace bytes required by `run_shared_expert_prefill_cublas` for a given `(H, I, m_chunk)`.
inline size_t shared_expert_cublas_ws_bytes(int H, int I, int m_chunk) {
    const size_t w_b = moe_align256(static_cast<size_t>(H) * I * sizeof(half));
    const size_t x_b = moe_align256(static_cast<size_t>(m_chunk) * H * sizeof(half));
    const size_t a_b = moe_align256(static_cast<size_t>(m_chunk) * I * sizeof(half));
    const size_t z_b = moe_align256(static_cast<size_t>(m_chunk) * I * sizeof(float));
    const size_t ytmp_b = moe_align256(static_cast<size_t>(m_chunk) * H * sizeof(float));
    // Phase 1 needs w_b + x_b + 2*z_b; Phase 2 needs w_b + a_b + ytmp_b.
    const size_t p1 = w_b + x_b + 2 * z_b;
    const size_t p2 = w_b + a_b + ytmp_b;
    return p1 > p2 ? p1 : p2;
}

static bool run_shared_expert_prefill_cublas(
    const MoeLayer& L,
    const __nv_bfloat16* x,
    int x_stride,
    const uint8_t* pad,
    float* y_acc_ob,
    int rows,
    int obi,
    float limit,
    unsigned char* ws_raw,
    size_t ws_bytes,
    cublasHandle_t handle,
    int codebook,
    cudaStream_t s,
    cudaError_t* out_err) {
    *out_err = cudaSuccess;
    if (handle == nullptr || ws_raw == nullptr || rows <= 32) return false;
    if (shared_expert_cublas_ws_bytes(L.H, L.I, 33) > ws_bytes) return false;
    const size_t w_b = moe_align256(static_cast<size_t>(L.H) * L.I * sizeof(half));
    int m_chunk = rows;
    while (m_chunk > 33 && shared_expert_cublas_ws_bytes(L.H, L.I, m_chunk) > ws_bytes) {
        const int next = (m_chunk + 1) / 2;
        m_chunk = (next < 33) ? 33 : next;
    }
    if (m_chunk <= 32 || shared_expert_cublas_ws_bytes(L.H, L.I, m_chunk) > ws_bytes) return false;

    if (cublasSetStream(handle, s) != CUBLAS_STATUS_SUCCESS) {
        *out_err = cudaErrorUnknown;
        return true;
    }
    const size_t x_b = moe_align256(static_cast<size_t>(m_chunk) * L.H * sizeof(half));
    const size_t a_b = moe_align256(static_cast<size_t>(m_chunk) * L.I * sizeof(half));
    const size_t z_b = moe_align256(static_cast<size_t>(m_chunk) * L.I * sizeof(float));
    half* w_deq = reinterpret_cast<half*>(ws_raw);
    half* x_rot = reinterpret_cast<half*>(ws_raw + w_b);
    float* z_g = reinterpret_cast<float*>(ws_raw + w_b + x_b);
    float* z_u = reinterpret_cast<float*>(ws_raw + w_b + x_b + z_b);
    float* z_out = reinterpret_cast<float*>(ws_raw + w_b + a_b);

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const dim3 gu_dq_grid(L.I >> 4, L.H >> 7);
    // L2-tile shared `w2` output in `<= 1280`-col chunks (aligned to `obi * 128`): keeps `w_deq (3 MB) +
    // a_rot (4.7 MB) + z_out (10.5 MB) = 18.2 MB` 100% resident in GB10's 24 MiB L2 (zero DRAM traffic on `z_out`!).
    const int ob_align = obi * 128;
    const int w2_n_chunk = std::min(L.H, std::max(ob_align, (1280 / ob_align) * ob_align));

    for (int r0 = 0; r0 < rows; r0 += m_chunk) {
        const int mc = std::min(rows - r0, m_chunk);
        const __nv_bfloat16* x_cur = x + static_cast<size_t>(r0) * x_stride;
        const uint8_t* p_cur = pad ? (pad + r0) : nullptr;
        const unsigned int x_blocks = static_cast<unsigned int>((static_cast<long long>(mc) * (L.H >> 7) + 7) / 8);
        const unsigned int i_blocks = static_cast<unsigned int>((static_cast<long long>(mc) * (L.I >> 7) + 7) / 8);

        // 1. Gate projection: w1
        smoe_shared_prep_x_rot_kernel<<<x_blocks, 256, 0, s>>>(L, x_cur, x_stride, x_rot, mc, 0);
        smoe_shared_dequant_fp16_kernel<<<gu_dq_grid, 256, 0, s>>>(L, w_deq, 0, 0, codebook);
        if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, L.I, mc, L.H, &alpha, w_deq, CUDA_R_16F, L.H, x_rot,
                         CUDA_R_16F, L.H, &beta, z_g, CUDA_R_32F, L.I, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            *out_err = cudaErrorUnknown;
            return true;
        }

        // 2. Up projection: w3
        smoe_shared_prep_x_rot_kernel<<<x_blocks, 256, 0, s>>>(L, x_cur, x_stride, x_rot, mc, 1);
        smoe_shared_dequant_fp16_kernel<<<gu_dq_grid, 256, 0, s>>>(L, w_deq, 1, 0, codebook);
        if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, L.I, mc, L.H, &alpha, w_deq, CUDA_R_16F, L.H, x_rot,
                         CUDA_R_16F, L.H, &beta, z_u, CUDA_R_32F, L.I, CUBLAS_COMPUTE_32F,
                         CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
            *out_err = cudaErrorUnknown;
            return true;
        }

        // 3. Fused had128 + svh + SwiGLU + d_suh + had128 -> a_rot (reuses x_rot!)
        smoe_shared_swiglu_rot_kernel<<<i_blocks, 256, 0, s>>>(L, z_g, z_u, x_rot, mc, limit);

        // 4. L2-tiled Down projection: w2[nc, I] -> L2-resident z_out[mc, nc] -> had128 * d_svh into y_acc_ob!
        for (int n0 = 0; n0 < L.H; n0 += w2_n_chunk) {
            const int nc = std::min(L.H - n0, w2_n_chunk);
            const dim3 dn_dq_grid(nc >> 4, L.I >> 7);
            smoe_shared_dequant_fp16_kernel<<<dn_dq_grid, 256, 0, s>>>(L, w_deq, 2, n0 >> 4, codebook);
            if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, nc, mc, L.I, &alpha, w_deq, CUDA_R_16F, L.I, x_rot,
                             CUDA_R_16F, L.I, &beta, z_out, CUDA_R_32F, nc, CUBLAS_COMPUTE_32F,
                             CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) {
                *out_err = cudaErrorUnknown;
                return true;
            }
            const unsigned int post_blocks =
                static_cast<unsigned int>((static_cast<long long>(mc) * (nc >> 7) + 7) / 8);
            smoe_shared_post_had_inplace_kernel<<<post_blocks, 256, 0, s>>>(
                L, p_cur, z_out, y_acc_ob, mc, rows, r0, obi, n0, nc);
            *out_err = cudaGetLastError();
            if (*out_err != cudaSuccess) return true;
        }
    }
    return true;
}

// --- Routed MoE prefill kernels (`PREFILL_RX = 64`, dedicated `xrot` + zero in-loop had128/bar.sync, `WidthSets`) ---

__global__ void __launch_bounds__(256) smoe_prefill_group_kernel(const __grid_constant__ MoeLayer L,
                                                                 const __grid_constant__ MoeCall c) {
    __shared__ int exp_cnt[MAX_EXPERTS + 1];
    __shared__ int exp_run_start[MAX_EXPERTS + 1];
    __shared__ int exp_cursor[MAX_EXPERTS + 1];

    const int n_exp = L.E + (c.shared ? 1 : 0);
    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) exp_cnt[e] = 0;
    __syncthreads();

    const int kp = picks(c);
    const int n_slots = c.m * kp;
    for (int s = threadIdx.x; s < n_slots; s += blockDim.x) {
        const int p = resolve_pick_slot(L, c, s / kp, s % kp);
        if (p >= 0 && p < n_exp) atomicAdd(&exp_cnt[p], 1);
    }
    __syncthreads();

    // 4-bucket heaviest-first ordering (>48, 33..48, 17..32, 1..16), descending slot `p` within each bucket:
    // - Multi-run hot experts run FIRST in Wave 1 (zero tail straggler, sibling runs adjacent in L2!)
    // - Same-M-tile experts run together in waves (zero warp/CTA imbalance), skipping every empty expert.
    if (threadIdx.x == 0) {
        int cur_run = 0;
        int cur_act_row = 0;
        constexpr int LO[4] = {49, 33, 17, 1};
        constexpr int HI[4] = {1 << 29, 48, 32, 16};
        for (int b = 0; b < 4; ++b) {
            for (int p = n_exp - 1; p >= 0; --p) {
                const int ct = exp_cnt[p];
                if (ct < LO[b] || ct > HI[b]) continue;
                exp_run_start[p] = cur_run;
                exp_cursor[p] = 0;
                const int n_runs = (ct + PREFILL_RX - 1) / PREFILL_RX;
                const int is_multi = (n_runs > 1) ? 1 : 0;
                for (int q = 0; q < n_runs; ++q) {
                    const int nr = min(PREFILL_RX, ct - q * PREFILL_RX);
                    c.rt[PRT_P + cur_run + q] = p;
                    c.rt[PRT_N + cur_run + q] = nr;
                    c.rt[PRT_ACT_OFF + cur_run + q] = cur_act_row;
                    c.rt[PRT_DONE + cur_run + q] = 0;
                    c.rt[PRT_MULTI + cur_run + q] = is_multi;
                    cur_act_row += nr;
                }
                cur_run += n_runs;
            }
        }
        c.rt[PRT_RC] = cur_run;
    }
    __syncthreads();

    for (int s = threadIdx.x; s < n_slots; s += blockDim.x) {
        const int p = resolve_pick_slot(L, c, s / kp, s % kp);
        if (p < 0 || p >= n_exp) continue;
        const int idx = atomicAdd(&exp_cursor[p], 1);
        const int r = exp_run_start[p] + (idx / PREFILL_RX);
        const int i = idx % PREFILL_RX;
        c.rt[PRT_SLOT + r * PREFILL_RX + i] = s;
    }
    __syncthreads();
    griddep_launch();
}

// Pre-computes `had128(x * suh_g)` and `had128(x * suh_u)` ONCE per routed slot in L2-resident
// batches of `PREFILL_HS_BATCH` runs (`<= 13.1 MiB`, staying 100% resident in GB10's 24 MiB L2
// between `xrot` and `gu` so `hs` avoids 480 MB of DRAM write+read traffic per layer!).
template <bool XROT_CA>
__global__ void __launch_bounds__(256) smoe_prefill_xrot_kernel(const __grid_constant__ MoeLayer L,
                                                                const __grid_constant__ MoeCall c,
                                                                int rc_lo) {
    const int hb = static_cast<int>(blockIdx.x);
    const int loc_rc = static_cast<int>(blockIdx.y);
    const int rc = rc_lo + loc_rc;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    griddep_wait();
    if (rc >= __ldcg(c.rt + PRT_RC)) return;

    const int p = __ldcg(c.rt + PRT_P + rc);
    const int nr = __ldcg(c.rt + PRT_N + rc);
    const int kp = picks(c);

    const int col = hb * 128 + lane * 4;
    float hg[4], hu[4];
    unpack_h4(*reinterpret_cast<const uint2*>(gu_suh_of(L, p, 0) + col), hg);
    unpack_h4(*reinterpret_cast<const uint2*>(gu_suh_of(L, p, 1) + col), hu);

    half* hs_run = c.hs + static_cast<size_t>(loc_rc) * PREFILL_RX * L.H * 2;
    const int kk_sub = hb * 8 + (lane >> 2);
    const int lane_half = (lane >> 1) & 1;
    const int lane_q = (lane & 1) * 4;

    for (int r = warp; r < nr; r += 8) {
        const int s = __ldcg(c.rt + PRT_SLOT + rc * PREFILL_RX + r);
        const int t = s / kp;
        uint2 xv;
        if constexpr (XROT_CA) {
            asm volatile("ld.global.ca.v2.u32 {%0, %1}, [%2];\n"
                         : "=r"(xv.x), "=r"(xv.y)
                         : "l"(reinterpret_cast<const uint2*>(c.x + static_cast<size_t>(t) * c.x_stride + col)));
        } else {
            asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
                         : "=r"(xv.x), "=r"(xv.y)
                         : "l"(reinterpret_cast<const uint2*>(c.x + static_cast<size_t>(t) * c.x_stride + col)));
        }
        const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));

        // 16B half-swap XOR swizzle on `(r >> 2) & 1` gives 0-way SMEM bank conflicts in `ldmatrix_x4_a`!
        const int in16_swz = ((lane_half ^ ((r >> 2) & 1)) * 8) + lane_q;

        float vg[4] = {x01.x * hg[0], x01.y * hg[1], x23.x * hg[2], x23.y * hg[3]};
        had128(vg, lane);
        half* dst_g = hs_run + ((static_cast<size_t>(kk_sub) * 2 + 0) * nr + r) * 16 + in16_swz;
        *reinterpret_cast<uint2*>(dst_g) =
            pack_h4(vg[0] * RSQRT128, vg[1] * RSQRT128, vg[2] * RSQRT128, vg[3] * RSQRT128);

        float vu[4] = {x01.x * hu[0], x01.y * hu[1], x23.x * hu[2], x23.y * hu[3]};
        had128(vu, lane);
        half* dst_u = hs_run + ((static_cast<size_t>(kk_sub) * 2 + 1) * nr + r) * 16 + in16_swz;
        *reinterpret_cast<uint2*>(dst_u) =
            pack_h4(vu[0] * RSQRT128, vu[1] * RSQRT128, vu[2] * RSQRT128, vu[3] * RSQRT128);
    }
    __syncthreads();
    griddep_launch();
}

__host__ __device__ constexpr int gu_stage_bytes_prefill(int K) {
    return 2 * WARPS * 32 * K + 2 * PREFILL_RX * 32;  // w1 + w3 + (x_g + x_u)[PREFILL_RX, 16]
}

__host__ __device__ constexpr int gu_smem_bytes_prefill(int K) {
    const int ring_b = PREFILL_PIPE * gu_stage_bytes_prefill(K);
    const int sy_b = 2 * 32 * 128 * 4;  // 32,768 B (2-pass 32-row epilogue reuses full smem)
    return ring_b > sy_b ? ring_b : sy_b;
}

__device__ __forceinline__ void ldmatrix_x4_a(uint32_t (&a)[4], uint32_t base_s, int m_base, int nr, int lane,
                                              int gq) {
    const int row = min(m_base + (lane & 15), nr - 1);
    // Un-swizzles 16B half-swap on `(row & 4)` -> 0-way SMEM bank conflicts across all 32 banks!
    const uint32_t col_off = static_cast<uint32_t>((lane & 16) ^ ((row & 4) << 2));
    const uint32_t addr = base_s + static_cast<uint32_t>(row) * 32u + col_off;
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3])
                 : "r"(addr));
    if (m_base + 16 > nr) {
        if (m_base + gq >= nr) {
            a[0] = 0u;
            a[2] = 0u;
        }
        if (m_base + gq + 8 >= nr) {
            a[1] = 0u;
            a[3] = 0u;
        }
    }
}

template <int K, int CB = 0>
__device__ __forceinline__ void gu_prefill_item(const MoeLayer& L, const MoeCall& c, int p, int nr, int act_off,
                                                int loc_rc, int multi, int cb, int hs_rx, unsigned char* ring,
                                                uint64_t* full, uint64_t* empty) {
    constexpr int TB = 32 * K;
    constexpr int CH = WARPS * TB;
    constexpr int SB = gu_stage_bytes_prefill(K);
    constexpr int PAIR_SB = 2 * SB;  // Layout per K=32 pair-stage: [w1_0, w3_0, w1_1, w3_1, xs_0..xs_1]
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int kts = L.H / 16;
    const int n_pairs = kts >> 1;

    if (warp == WARPS) {
        if (lane == 0) {
            const size_t row_bytes = static_cast<size_t>(L.I / 16) * TB;
            const unsigned char* g1 = w1_of(L, p) + static_cast<size_t>(cb) * CH;
            const unsigned char* g3 = w3_of(L, p) + static_cast<size_t>(cb) * CH;
            const unsigned char* xs0 =
                reinterpret_cast<const unsigned char*>(c.hs + static_cast<size_t>(loc_rc) * hs_rx * L.H * 2);
            const uint32_t ring_s = smem_u32(ring);
            const uint32_t full_s = smem_u32(full);
            const uint32_t empty_s = smem_u32(empty);
            const uint64_t pol = moe_weight_evict_first_policy();
            const uint32_t x_bytes_2 = static_cast<uint32_t>(nr) * 128u;
            const uint32_t pair_tx = static_cast<uint32_t>(4 * CH) + x_bytes_2;
#pragma unroll 1
            for (int p_idx = 0; p_idx < n_pairs; ++p_idx) {
                const int s = p_idx % PREFILL_PAIR_PIPE;
                if (p_idx >= PREFILL_PAIR_PIPE) {
                    mbar_wait_s(empty_s + s * 8, ((p_idx / PREFILL_PAIR_PIPE) - 1) & 1);
                }
                const int kk0 = p_idx * 2;
                const uint32_t st = ring_s + static_cast<uint32_t>(s * PAIR_SB);
                const uint32_t fbar = full_s + static_cast<uint32_t>(s * 8);
                mbar_expect_tx_s(fbar, pair_tx);
                const unsigned char* a1_0 = g1 + kk0 * row_bytes;
                const unsigned char* a3_0 = g3 + kk0 * row_bytes;
                const unsigned char* a1_1 = a1_0 + row_bytes;
                const unsigned char* a3_1 = a3_0 + row_bytes;
                if (multi) {
                    bulk_load_s(st, a1_0, CH, fbar);
                    bulk_load_s(st + CH, a3_0, CH, fbar);
                    bulk_load_s(st + 2 * CH, a1_1, CH, fbar);
                    bulk_load_s(st + 3 * CH, a3_1, CH, fbar);
                } else {
                    bulk_load_evict_first_s(st, a1_0, CH, fbar, pol);
                    bulk_load_evict_first_s(st + CH, a3_0, CH, fbar, pol);
                    bulk_load_evict_first_s(st + 2 * CH, a1_1, CH, fbar, pol);
                    bulk_load_evict_first_s(st + 3 * CH, a3_1, CH, fbar, pol);
                }
                bulk_load_s(st + 4 * CH, xs0 + static_cast<size_t>(p_idx) * x_bytes_2, x_bytes_2, fbar);
            }
        }
        return;
    }

    const int gq = lane >> 2;
    const int tq = lane & 3;
    const LaneDq<K> cfg(lane);
    float g0[3][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float g1_acc[3][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float u0[3][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float u1[3][4] = {{0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    const uint32_t ring_s = smem_u32(ring);
    const uint32_t full_s = smem_u32(full);
    const uint32_t empty_s = smem_u32(empty);
    const unsigned char* wt = ring + warp * TB;
    const uint32_t nr32 = static_cast<uint32_t>(nr) * 32u;
    const uint32_t x_bytes_1 = nr32 * 2u;
    const bool m1 = (nr > 16);
    const bool m2 = (nr > 32);

    auto run_half = [&](const unsigned char* wptr, uint32_t xp_s, float (&c0)[3][4], float (&c1)[3][4]) {
        uint32_t a0[4];
        ldmatrix_x4_a(a0, xp_s, 0, nr, lane, gq);
        half2 f0[2], f1[2];
        decode_tile<K, CB>(reinterpret_cast<const uint32_t*>(wptr), cfg, f0, f1);
        if (m1) {
            uint32_t a1[4];
            ldmatrix_x4_a(a1, xp_s, 16, nr, lane, gq);
            mma16816(c0[0], a0, f0);
            mma16816(c1[0], a0, f1);
            if (m2) {
                ldmatrix_x4_a(a0, xp_s, 32, nr, lane, gq);
                mma16816(c0[1], a1, f0);
                mma16816(c1[1], a1, f1);
                mma16816(c0[2], a0, f0);
                mma16816(c1[2], a0, f1);
            } else {
                mma16816(c0[1], a1, f0);
                mma16816(c1[1], a1, f1);
            }
        } else {
            mma16816(c0[0], a0, f0);
            mma16816(c1[0], a0, f1);
        }
    };

#pragma unroll 1
    for (int p_idx = 0; p_idx < n_pairs; ++p_idx) {
        const int s = p_idx % PREFILL_PAIR_PIPE;
        const uint32_t par = (p_idx / PREFILL_PAIR_PIPE) & 1;
        mbar_wait_s(full_s + s * 8, par);
        const int off = s * PAIR_SB;
        const uint32_t x_base_s = ring_s + static_cast<uint32_t>(off + 4 * CH);

        run_half(wt + off, x_base_s, g0, g1_acc);
        run_half(wt + off + CH, x_base_s + nr32, u0, u1);
        run_half(wt + off + 2 * CH, x_base_s + x_bytes_1, g0, g1_acc);
        run_half(wt + off + 3 * CH, x_base_s + x_bytes_1 + nr32, u0, u1);

        stage_release_fence();
        if (lane == 0) mbar_arrive_s(empty_s + s * 8);
    }

    consumer_sync();
    float* syg = reinterpret_cast<float*>(ring);
    float* syu = syg + 32 * 128;
    const int col = warp * 16 + 2 * tq;
    half* act_base = c.act + static_cast<size_t>(act_off) * L.I;
    const int ic = cb * 128 + lane * 4;
    float sg[4], su[4], sd[4];
    unpack_h4(*reinterpret_cast<const uint2*>(gu_svh_of(L, p, 0) + ic), sg);
    unpack_h4(*reinterpret_cast<const uint2*>(gu_svh_of(L, p, 1) + ic), su);
    unpack_h4(*reinterpret_cast<const uint2*>(d_suh_of(L, p) + ic), sd);

    auto store_tile16 = [&](int row_off, const float (&cg0)[4], const float (&cg1)[4], const float (&cu0)[4],
                            const float (&cu1)[4]) {
        syg[(row_off + gq) * 128 + col] = cg0[0];
        syg[(row_off + gq) * 128 + col + 1] = cg0[1];
        syg[(row_off + gq) * 128 + col + 8] = cg1[0];
        syg[(row_off + gq) * 128 + col + 9] = cg1[1];
        syg[(row_off + gq + 8) * 128 + col] = cg0[2];
        syg[(row_off + gq + 8) * 128 + col + 1] = cg0[3];
        syg[(row_off + gq + 8) * 128 + col + 8] = cg1[2];
        syg[(row_off + gq + 8) * 128 + col + 9] = cg1[3];
        syu[(row_off + gq) * 128 + col] = cu0[0];
        syu[(row_off + gq) * 128 + col + 1] = cu0[1];
        syu[(row_off + gq) * 128 + col + 8] = cu1[0];
        syu[(row_off + gq) * 128 + col + 9] = cu1[1];
        syu[(row_off + gq + 8) * 128 + col] = cu0[2];
        syu[(row_off + gq + 8) * 128 + col + 1] = cu0[3];
        syu[(row_off + gq + 8) * 128 + col + 8] = cu1[2];
        syu[(row_off + gq + 8) * 128 + col + 9] = cu1[3];
    };

    const int lane_half = (lane >> 1) & 1;
    const int lane_q = (lane & 1) * 4;
    auto finish_rows32 = [&](int r_base, int n_loc) {
        consumer_sync();
        for (int r_loc = warp; r_loc < n_loc; r_loc += WARPS) {
            float gv[4], uv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                gv[j] = syg[r_loc * 128 + lane * 4 + j];
                uv[j] = syu[r_loc * 128 + lane * 4 + j];
            }
            had128(gv, lane);
            had128(uv, lane);
            float a[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g = gv[j] * RSQRT128 * sg[j];
                const float uval = uv[j] * RSQRT128 * su[j];
                a[j] = swiglu_clamp_f32(g, uval, c.limit) * sd[j];
            }
            had128(a, lane);
            const int r_abs = r_base + r_loc;
            // 16B half-swap XOR swizzle on `(r_abs >> 2) & 1` for 0-way SMEM bank conflicts in `down_prefill_item`!
            const int in16_swz = ((lane_half ^ ((r_abs >> 2) & 1)) * 8) + lane_q;
            half* dst = act_base + ((static_cast<size_t>(cb * 8 + (lane >> 2)) * nr + r_abs) * 16) + in16_swz;
            *reinterpret_cast<uint2*>(dst) =
                pack_h4(a[0] * RSQRT128, a[1] * RSQRT128, a[2] * RSQRT128, a[3] * RSQRT128);
        }
    };

    // Pass 0: rows 0..min(32, nr)-1
    store_tile16(0, g0[0], g1_acc[0], u0[0], u1[0]);
    if (m1) store_tile16(16, g0[1], g1_acc[1], u0[1], u1[1]);
    finish_rows32(0, nr < 32 ? nr : 32);

    // Pass 1: rows 32..nr-1
    if (m2) {
        consumer_sync();
        store_tile16(0, g0[2], g1_acc[2], u0[2], u1[2]);
        finish_rows32(32, nr - 32);
    }
}

template <int CB, int... B>
__device__ __forceinline__ void dispatch_gu_prefill(int bits, BitList<B...>, const MoeLayer& L, const MoeCall& c,
                                                    int p, int nr, int act_off, int loc_rc, int multi, int cb,
                                                    int hs_rx, unsigned char* smem, uint64_t* full, uint64_t* empty) {
    ((bits == B ? (gu_prefill_item<B, CB>(L, c, p, nr, act_off, loc_rc, multi, cb, hs_rx, smem, full, empty), 0) : 0),
     ...);
}

template <int SET, int CB = 0>
__global__ void __launch_bounds__(THREADS, 2) smoe_prefill_gu(const __grid_constant__ MoeLayer L,
                                                              const __grid_constant__ MoeCall c,
                                                              int rc_lo,
                                                              int hs_rx,
                                                              int only_le48) {
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ __align__(8) uint64_t full[PREFILL_PAIR_PIPE];
    __shared__ __align__(8) uint64_t empty[PREFILL_PAIR_PIPE];
    const int cb = static_cast<int>(blockIdx.x);
    const int loc_rc = static_cast<int>(blockIdx.y);
    const int rc = rc_lo + loc_rc;

    if (!only_le48) griddep_wait();
    if (only_le48 && __ldcg(c.rt + PRT_NLE48) == 0) return;
    if (rc >= __ldcg(c.rt + PRT_RC)) return;
    const int nr = __ldcg(c.rt + PRT_N + rc);
    if (only_le48 && nr > PREFILL_RX) return;
    const int p = __ldcg(c.rt + PRT_P + rc);
    const int act_off = __ldcg(c.rt + PRT_ACT_OFF + rc);
    const int multi = __ldcg(c.rt + PRT_MULTI + rc);
    if (threadIdx.x == 0) {
        for (int s = 0; s < PREFILL_PAIR_PIPE; ++s) {
            mbar_init(&full[s], 1);
            mbar_init(&empty[s], WARPS);
        }
        mbar_fence_init();
    }
    __syncthreads();
    dispatch_gu_prefill<CB>(kgu_of(L, p), Widths<SET>{}, L, c, p, nr, act_off, loc_rc, multi, cb, hs_rx, smem, full, empty);
}

__host__ __device__ constexpr int dn_stage_bytes_prefill(int K, int OBI) {
    return OBI * WARPS * 32 * K + PREFILL_RX * 32;
}

__host__ __device__ constexpr int dn_smem_bytes_prefill(int K, int OBI) {
    const int ring = PREFILL_PIPE * dn_stage_bytes_prefill(K, OBI);
    const int sy = 32 * OBI * 128 * 4;  // 2-pass 32-row epilogue (32 KB at OBI=2)
    return ring > sy ? ring : sy;
}

template <int K, int OBI, int CB = 0>
__device__ __forceinline__ void down_prefill_item(const MoeLayer& L, const MoeCall& c, int rc, int p, int nr,
                                                  int act_off, int multi, int ob_idx, int slot_rx, unsigned char* ring,
                                                  uint64_t* full, uint64_t* empty) {
    constexpr int TB = 32 * K;
    constexpr int CH = OBI * WARPS * TB;
    constexpr int SB = dn_stage_bytes_prefill(K, OBI);
    constexpr int PAIR_SB = 2 * SB;  // Layout per K=32 pair-stage: [w2_0, w2_1, act_0..act_1]
    const int ob0 = ob_idx * OBI;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int kts = L.I / 16;
    const int n_pairs = kts >> 1;

    if (warp == WARPS) {
        if (lane == 0) {
            const size_t row_bytes = static_cast<size_t>(L.H / 16) * TB;
            const unsigned char* g2 = w2_of(L, p) + static_cast<size_t>(ob0) * WARPS * TB;
            const unsigned char* a0_base = reinterpret_cast<const unsigned char*>(c.act + static_cast<size_t>(act_off) * L.I);
            const uint32_t ring_s = smem_u32(ring);
            const uint32_t full_s = smem_u32(full);
            const uint32_t empty_s = smem_u32(empty);
            const uint64_t pol = moe_weight_evict_first_policy();
            const uint32_t a_bytes_2 = static_cast<uint32_t>(nr) * 64u;
            const uint32_t pair_tx = static_cast<uint32_t>(2 * CH) + a_bytes_2;
#pragma unroll 1
            for (int p_idx = 0; p_idx < n_pairs; ++p_idx) {
                const int s = p_idx % PREFILL_PAIR_PIPE;
                if (p_idx >= PREFILL_PAIR_PIPE) {
                    mbar_wait_s(empty_s + s * 8, ((p_idx / PREFILL_PAIR_PIPE) - 1) & 1);
                }
                const int kk0 = p_idx * 2;
                const uint32_t st = ring_s + static_cast<uint32_t>(s * PAIR_SB);
                const uint32_t fbar = full_s + static_cast<uint32_t>(s * 8);
                mbar_expect_tx_s(fbar, pair_tx);
                const unsigned char* src0 = g2 + kk0 * row_bytes;
                const unsigned char* src1 = src0 + row_bytes;
                if (multi) {
                    bulk_load_s(st, src0, CH, fbar);
                    bulk_load_s(st + CH, src1, CH, fbar);
                } else {
                    bulk_load_evict_first_s(st, src0, CH, fbar, pol);
                    bulk_load_evict_first_s(st + CH, src1, CH, fbar, pol);
                }
                bulk_load_s(st + 2 * CH, a0_base + static_cast<size_t>(p_idx) * a_bytes_2, a_bytes_2, fbar);
            }
        }
        return;
    }

    const int gq = lane >> 2;
    const int tq = lane & 3;
    const LaneDq<K> cfg(lane);
    const bool m1 = (nr > 16);
    const bool m2 = (nr > 32);
    float acc[OBI][2][3][4];
#pragma unroll
    for (int o = 0; o < OBI; ++o)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int m_idx = 0; m_idx < 3; ++m_idx)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[o][h][m_idx][j] = 0.f;

    const uint32_t ring_s = smem_u32(ring);
    const uint32_t full_s = smem_u32(full);
    const uint32_t empty_s = smem_u32(empty);
    const unsigned char* wt = ring + warp * TB;
    const uint32_t a_bytes_1 = static_cast<uint32_t>(nr) * 32u;

    auto run_step = [&](const unsigned char* w_step, uint32_t xp_s) {
        uint32_t a0[4], a1[4], a2[4];
        ldmatrix_x4_a(a0, xp_s, 0, nr, lane, gq);
        if (m1) ldmatrix_x4_a(a1, xp_s, 16, nr, lane, gq);
        if (m2) ldmatrix_x4_a(a2, xp_s, 32, nr, lane, gq);
#pragma unroll
        for (int o = 0; o < OBI; ++o) {
            half2 f0[2], f1[2];
            decode_tile<K, CB>(reinterpret_cast<const uint32_t*>(w_step + o * WARPS * TB), cfg, f0, f1);
            mma16816(acc[o][0][0], a0, f0);
            mma16816(acc[o][1][0], a0, f1);
            if (m1) {
                mma16816(acc[o][0][1], a1, f0);
                mma16816(acc[o][1][1], a1, f1);
            }
            if (m2) {
                mma16816(acc[o][0][2], a2, f0);
                mma16816(acc[o][1][2], a2, f1);
            }
        }
    };

#pragma unroll 1
    for (int p_idx = 0; p_idx < n_pairs; ++p_idx) {
        const int s = p_idx % PREFILL_PAIR_PIPE;
        const uint32_t par = (p_idx / PREFILL_PAIR_PIPE) & 1;
        mbar_wait_s(full_s + s * 8, par);
        const int off = s * PAIR_SB;
        const uint32_t xp_base_s = ring_s + static_cast<uint32_t>(off + 2 * CH);
#pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            run_step(wt + off + h * CH, xp_base_s + static_cast<uint32_t>(h) * a_bytes_1);
        }

        stage_release_fence();
        if (lane == 0) mbar_arrive_s(empty_s + s * 8);
    }

    consumer_sync();
    float* sy = reinterpret_cast<float*>(ring);
    const int col = warp * 16 + 2 * tq;
    const int kp = picks(c);
    constexpr int OB_W = OBI * 128;
    float* y_ob_base = c.ys + static_cast<size_t>(ob_idx) * c.m * OB_W;

    auto store_dn_tile16 = [&](int row_off, int m_idx) {
#pragma unroll
        for (int o = 0; o < OBI; ++o) {
            float* r0 = sy + (row_off + gq) * OB_W + o * 128;
            r0[col] = acc[o][0][m_idx][0];
            r0[col + 1] = acc[o][0][m_idx][1];
            r0[col + 8] = acc[o][1][m_idx][0];
            r0[col + 9] = acc[o][1][m_idx][1];
            float* r1 = sy + (row_off + gq + 8) * OB_W + o * 128;
            r1[col] = acc[o][0][m_idx][2];
            r1[col + 1] = acc[o][0][m_idx][3];
            r1[col + 8] = acc[o][1][m_idx][2];
            r1[col + 9] = acc[o][1][m_idx][3];
        }
    };

    auto finish_dn_rows32 = [&](int r_base, int n_loc) {
        consumer_sync();
        for (int u = warp; u < n_loc * OBI; u += WARPS) {
            const int r_loc = u / OBI, o = u % OBI;
            const int s = c.rt[PRT_SLOT + rc * slot_rx + (r_base + r_loc)];
            const int t = s / kp;
            const int j = s % kp;
            const float wgt = (j < c.top_k) ? __ldcg(c.w + static_cast<size_t>(t) * c.w_stride + j) : 1.f;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = sy[r_loc * OB_W + o * 128 + lane * 4 + i];
            had128(v, lane);
            const int hc = (ob0 + o) * 128 + lane * 4;
            float sv[4];
            unpack_h4(*reinterpret_cast<const uint2*>(d_svh_of(L, p) + hc), sv);
            // Write into L2-resident `[nob, mc, OB_W]` slice via 128-bit Blackwell `red.global.add.v4.f32`
            // (4x fewer L2 atomic transactions & zero return-value stall!).
            float* dst = y_ob_base + static_cast<size_t>(t) * OB_W + o * 128 + lane * 4;
            const float sc = RSQRT128 * wgt;
            const float y0 = v[0] * sv[0] * sc;
            const float y1 = v[1] * sv[1] * sc;
            const float y2 = v[2] * sv[2] * sc;
            const float y3 = v[3] * sv[3] * sc;
            asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
                         :
                         : "l"(dst), "f"(y0), "f"(y1), "f"(y2), "f"(y3)
                         : "memory");
        }
    };

    // Pass 0: rows 0..min(32, nr)-1
    store_dn_tile16(0, 0);
    if (m1) store_dn_tile16(16, 1);
    finish_dn_rows32(0, nr < 32 ? nr : 32);

    // Pass 1: rows 32..nr-1
    if (m2) {
        consumer_sync();
        store_dn_tile16(0, 2);
        finish_dn_rows32(32, nr - 32);
    }
}

template <int OBI, int CB, int... B>
__device__ __forceinline__ void dispatch_down_prefill(int bits, BitList<B...>, const MoeLayer& L, const MoeCall& c,
                                                      int rc, int p, int nr, int act_off, int multi, int ob_idx,
                                                      int slot_rx, unsigned char* ring, uint64_t* full,
                                                      uint64_t* empty) {
    ((bits == B ? (down_prefill_item<B, OBI, CB>(L, c, rc, p, nr, act_off, multi, ob_idx, slot_rx, ring, full, empty), 0)
                : 0),
     ...);
}

template <int SET, int OBI, int CB = 0>
__global__ void __launch_bounds__(THREADS, 2) smoe_prefill_down(const __grid_constant__ MoeLayer L,
                                                                const __grid_constant__ MoeCall c,
                                                                int rc_lo,
                                                                int slot_rx,
                                                                int only_le48) {
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ __align__(8) uint64_t full[PREFILL_PAIR_PIPE];
    __shared__ __align__(8) uint64_t empty[PREFILL_PAIR_PIPE];
    const int rc = rc_lo + static_cast<int>(blockIdx.x);
    const int ob_idx = static_cast<int>(blockIdx.y);
    if (only_le48 && __ldcg(c.rt + PRT_NLE48) == 0) return;
    if (rc >= __ldcg(c.rt + PRT_RC)) return;
    const int nr = __ldcg(c.rt + PRT_N + rc);
    if (only_le48 && nr > PREFILL_RX) return;
    const int p = __ldcg(c.rt + PRT_P + rc);
    const int act_off = __ldcg(c.rt + PRT_ACT_OFF + rc);
    const int multi = __ldcg(c.rt + PRT_MULTI + rc);
    if (threadIdx.x == 0) {
        for (int s = 0; s < PREFILL_PAIR_PIPE; ++s) {
            mbar_init(&full[s], 1);
            mbar_init(&empty[s], WARPS);
        }
        mbar_fence_init();
    }
    __syncthreads();
    dispatch_down_prefill<OBI, CB>(kd_of(L, p), Widths<SET>{}, L, c, rc, p, nr, act_off, multi, ob_idx, slot_rx, smem, full,
                               empty);
}

// W4-P2: L2-hot banded `smoe_prefill_down` (`<= 21 MiB < 24 MiB` GB10 L2 per band) preserving the
// exact 2-CTA/SM 96-reg 0-spill `down_prefill_item` for `nr <= 48` runs. `blockIdx.x = ob_loc`
// (innermost) keeps all `band_obs` CTAs of the same run sharing `c.act` in L2 while `y_acc` stays
// 100% L2-resident until immediate per-band BF16 finalization.
template <int SET, int OBI, int CB = 0>
__global__ void __launch_bounds__(THREADS, 2) smoe_prefill_down_band(const __grid_constant__ MoeLayer L,
                                                                     const __grid_constant__ MoeCall c,
                                                                     int ob_lo,
                                                                     int slot_rx,
                                                                     int check_nle48) {
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ __align__(8) uint64_t full[PREFILL_PAIR_PIPE];
    __shared__ __align__(8) uint64_t empty[PREFILL_PAIR_PIPE];
    const int ob_idx = ob_lo + static_cast<int>(blockIdx.x);
    const int rc = static_cast<int>(blockIdx.y);
    if (check_nle48 && __ldcg(c.rt + PRT_NLE48) == 0) return;
    if (rc >= __ldcg(c.rt + PRT_RC)) return;
    const int nr = __ldcg(c.rt + PRT_N + rc);
    if (nr <= 0 || nr > PREFILL_RX) return;
    const int p = __ldcg(c.rt + PRT_P + rc);
    const int act_off = __ldcg(c.rt + PRT_ACT_OFF + rc);
    const int multi = __ldcg(c.rt + PRT_MULTI + rc);
    if (threadIdx.x == 0) {
        for (int s = 0; s < PREFILL_PAIR_PIPE; ++s) {
            mbar_init(&full[s], 1);
            mbar_init(&empty[s], WARPS);
        }
        mbar_fence_init();
    }
    __syncthreads();
    dispatch_down_prefill<OBI, CB>(kd_of(L, p), Widths<SET>{}, L, c, rc, p, nr, act_off, multi, ob_idx, slot_rx, smem, full,
                               empty);
}

// -----------------------------------------------------------------------------
// Wave 3: 2-CTA/SM Tensor-Core EXL3 Prefill MoE (`moe_prefill_tc`)
// - `TC_RX = 64` (4x16 MMA tiles): decodes each EXL3 trellis tile ONCE per 64 rows (-25%..50% weight reads vs RX=48).
// - `TC_THREADS = 256` (8 compute warps -> `128` regs/thread at true 2 CTAs/SM, ZERO warp-0 stalls!).
// - Dynamic SMEM <= 42.0 KiB (`gu`) / <= 40.0 KiB (`down`) <= 45.1 KiB -> guaranteed 2 CTAs/SM!
// - L2-tiled `ob_lo` bands (`<= 21 MiB` `y_acc` resident in 24 MiB L2) + immediate L2-hot BF16 finalize per band,
//   device-side sort (0 host syncs), and real FP16->FP32 `gu_svh`/`d_svh` scaling (NEVER assumes `|svh| == 1`!).

enum MoePrefillMode : int {
    MOE_PREFILL_AUTO = 0,
    MOE_PREFILL_TC = 1,
    MOE_PREFILL_LEGACY = 2,
    MOE_PREFILL_TC_XROT_CA = 3,
    MOE_PREFILL_HYBRID_2BAND = 4,
    MOE_PREFILL_HYBRID_2BAND_CA = 5,
    MOE_PREFILL_UNIFIED_TMA = 6,
};

inline int env_moe_prefill_mode() {
    static const int mode = [] {
        const char* v = std::getenv("DSV4_MOE_PREFILL_MODE");
        if (!v || !*v || std::strcmp(v, "auto") == 0) {
            return static_cast<int>(MOE_PREFILL_UNIFIED_TMA);
        }
        if (std::strcmp(v, "tc") == 0) return static_cast<int>(MOE_PREFILL_TC);
        if (std::strcmp(v, "legacy") == 0) return static_cast<int>(MOE_PREFILL_LEGACY);
        return static_cast<int>(MOE_PREFILL_UNIFIED_TMA);
    }();
    return mode;
}

__host__ __device__ constexpr int gu_tc_pair_sb(int K) {
    return 4 * WARPS * 32 * K + 4 * TC_RX * 32;  // [w1_0, w3_0, w1_1, w3_1, x_0g, x_0u, x_1g, x_1u]
}

__host__ __device__ constexpr int gu_tc_smem_bytes(int K) {
    const int ring_b = TC_GU_PAIR_PIPE * gu_tc_pair_sb(K);
    const int sy_b = 2 * 32 * 128 * 4;  // 32,768 B (2-pass 32-row epilogue covers all 64 rows)
    return ring_b > sy_b ? ring_b : sy_b;
}

__host__ __device__ constexpr int dn_tc_pair_sb(int K, int OBI) {
    return 2 * OBI * WARPS * 32 * K + 2 * TC_RX * 32;  // [w2_0, w2_1, act_0, act_1]
}

__host__ __device__ constexpr int dn_tc_smem_bytes(int K, int OBI) {
    const int ring_b = TC_DN_PAIR_PIPE * dn_tc_pair_sb(K, OBI);
    const int sy_b = 32 * OBI * 128 * 4;  // 32,768 B at OBI=2 (2-pass 32-row epilogue covers all 64 rows)
    return ring_b > sy_b ? ring_b : sy_b;
}

static_assert(gu_tc_smem_bytes(5) <= 46080, "gu_tc K=5 must fit <= 45 KiB for 2 CTAs/SM");
static_assert(gu_tc_smem_bytes(6) <= 46080, "gu_tc K=6 must fit <= 45 KiB for 2 CTAs/SM");
static_assert(dn_tc_smem_bytes(5, 2) <= 46080, "dn_tc K=5 OBI=2 must fit <= 45 KiB for 2 CTAs/SM");
static_assert(dn_tc_smem_bytes(6, 2) <= 46080, "dn_tc K=6 OBI=2 must fit <= 45 KiB for 2 CTAs/SM");

__global__ void __launch_bounds__(256) smoe_prefill_tc_group_kernel(const __grid_constant__ MoeLayer L,
                                                                    const __grid_constant__ MoeCall c) {
    __shared__ int exp_cnt[MAX_EXPERTS + 1];
    __shared__ int exp_run_start[MAX_EXPERTS + 1];
    __shared__ int exp_cursor[MAX_EXPERTS + 1];

    const int n_exp = L.E + (c.shared ? 1 : 0);
    for (int e = threadIdx.x; e < n_exp; e += blockDim.x) exp_cnt[e] = 0;
    __syncthreads();

    const int kp = picks(c);
    const int n_slots = c.m * kp;
    for (int s = threadIdx.x; s < n_slots; s += blockDim.x) {
        const int p = resolve_pick_slot(L, c, s / kp, s % kp);
        if (p >= 0 && p < n_exp) atomicAdd(&exp_cnt[p], 1);
    }
    __syncthreads();

    // 5-bucket heaviest-first device-side sort (>64, 49..64, 33..48, 17..32, 1..16), 0 host syncs.
    if (threadIdx.x == 0) {
        int cur_run = 0;
        int cur_act_row = 0;
        int last64 = 0;
        int n_le48 = 0;
        constexpr int LO[5] = {65, 49, 33, 17, 1};
        constexpr int HI[5] = {1 << 29, 64, 48, 32, 16};
        for (int b = 0; b < 5; ++b) {
            for (int p = n_exp - 1; p >= 0; --p) {
                const int ct = exp_cnt[p];
                if (ct < LO[b] || ct > HI[b]) continue;
                exp_run_start[p] = cur_run;
                exp_cursor[p] = 0;
                const int n_runs = (ct + TC_RX - 1) / TC_RX;
                const int is_multi = (n_runs > 1) ? 1 : 0;
                for (int q = 0; q < n_runs; ++q) {
                    const int nr = min(TC_RX, ct - q * TC_RX);
                    c.rt[PRT_P + cur_run + q] = p;
                    c.rt[PRT_N + cur_run + q] = nr;
                    c.rt[PRT_ACT_OFF + cur_run + q] = cur_act_row;
                    c.rt[PRT_DONE + cur_run + q] = 0;
                    c.rt[PRT_MULTI + cur_run + q] = is_multi;
                    cur_act_row += nr;
                    if (nr > PREFILL_RX) {
                        last64 = cur_run + q + 1;
                    } else {
                        ++n_le48;
                    }
                }
                cur_run += n_runs;
            }
        }
        c.rt[PRT_RC] = cur_run;
        c.rt[PRT_LAST64] = last64;
        c.rt[PRT_NLE48] = n_le48;
    }
    __syncthreads();

    for (int s = threadIdx.x; s < n_slots; s += blockDim.x) {
        const int p = resolve_pick_slot(L, c, s / kp, s % kp);
        if (p < 0 || p >= n_exp) continue;
        const int idx = atomicAdd(&exp_cursor[p], 1);
        const int r = exp_run_start[p] + (idx / TC_RX);
        const int i = idx % TC_RX;
        c.rt[PRT_SLOT + r * TC_RX + i] = s;
    }
    __syncthreads();
    griddep_launch();
}

template <bool XROT_CA>
__global__ void __launch_bounds__(256) smoe_prefill_tc_xrot_kernel(const __grid_constant__ MoeLayer L,
                                                                   const __grid_constant__ MoeCall c,
                                                                   int rc_lo) {
    const int hb = static_cast<int>(blockIdx.x);
    const int loc_rc = static_cast<int>(blockIdx.y);
    const int rc = rc_lo + loc_rc;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;

    griddep_wait();
    if (rc >= __ldcg(c.rt + PRT_RC)) return;

    const int p = __ldcg(c.rt + PRT_P + rc);
    const int nr = __ldcg(c.rt + PRT_N + rc);
    const int kp = picks(c);

    const int col = hb * 128 + lane * 4;
    float hg[4], hu[4];
    unpack_h4(*reinterpret_cast<const uint2*>(gu_suh_of(L, p, 0) + col), hg);
    unpack_h4(*reinterpret_cast<const uint2*>(gu_suh_of(L, p, 1) + col), hu);

    half* hs_run = c.hs + static_cast<size_t>(loc_rc) * TC_RX * L.H * 2;
    const int kk_sub = hb * 8 + (lane >> 2);
    const int lane_half = (lane >> 1) & 1;
    const int lane_q = (lane & 1) * 4;

    for (int r = warp; r < nr; r += 8) {
        const int s = __ldcg(c.rt + PRT_SLOT + rc * TC_RX + r);
        const int t = s / kp;
        uint2 xv;
        if constexpr (XROT_CA) {
            asm volatile("ld.global.ca.v2.u32 {%0, %1}, [%2];\n"
                         : "=r"(xv.x), "=r"(xv.y)
                         : "l"(reinterpret_cast<const uint2*>(c.x + static_cast<size_t>(t) * c.x_stride + col)));
        } else {
            asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
                         : "=r"(xv.x), "=r"(xv.y)
                         : "l"(reinterpret_cast<const uint2*>(c.x + static_cast<size_t>(t) * c.x_stride + col)));
        }
        const float2 x01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.x));
        const float2 x23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&xv.y));

        const int in16_swz = ((lane_half ^ ((r >> 2) & 1)) * 8) + lane_q;

        float vg[4] = {x01.x * hg[0], x01.y * hg[1], x23.x * hg[2], x23.y * hg[3]};
        had128(vg, lane);
        half* dst_g = hs_run + ((static_cast<size_t>(kk_sub) * 2 + 0) * nr + r) * 16 + in16_swz;
        *reinterpret_cast<uint2*>(dst_g) =
            pack_h4(vg[0] * RSQRT128, vg[1] * RSQRT128, vg[2] * RSQRT128, vg[3] * RSQRT128);

        float vu[4] = {x01.x * hu[0], x01.y * hu[1], x23.x * hu[2], x23.y * hu[3]};
        had128(vu, lane);
        half* dst_u = hs_run + ((static_cast<size_t>(kk_sub) * 2 + 1) * nr + r) * 16 + in16_swz;
        *reinterpret_cast<uint2*>(dst_u) =
            pack_h4(vu[0] * RSQRT128, vu[1] * RSQRT128, vu[2] * RSQRT128, vu[3] * RSQRT128);
    }
    __syncthreads();
    griddep_launch();
}

template <int K, int CB = 0>
__device__ __forceinline__ void gu_prefill_tc_item(const MoeLayer& L, const MoeCall& c, int p, int nr, int act_off,
                                                   int loc_rc, int multi, int cb, unsigned char* ring, uint64_t* full,
                                                   uint64_t* empty) {
    constexpr int TB = 32 * K;
    constexpr int CH = WARPS * TB;
    constexpr int PAIR_SB = gu_tc_pair_sb(K);
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gq = lane >> 2;
    const int tq = lane & 3;
    const int kts = L.H >> 4;
    const int n_pairs = kts >> 1;

    const uint32_t ring_s = smem_u32(ring);
    const uint32_t full_s = smem_u32(full);
    const uint32_t empty_s = smem_u32(empty);

    // Keep all TMA pointers/policy strictly inside `tid == 0` so compute warps stay <= 112 regs (0/0 spills!).
    auto issue_pair_tid0 = [&](int p_idx, int slot) {
        const size_t row_bytes = static_cast<size_t>(L.I >> 4) * TB;
        const unsigned char* g1 = w1_of(L, p) + static_cast<size_t>(cb) * CH;
        const unsigned char* g3 = w3_of(L, p) + static_cast<size_t>(cb) * CH;
        const unsigned char* xs0 =
            reinterpret_cast<const unsigned char*>(c.hs + static_cast<size_t>(loc_rc) * TC_RX * L.H * 2);
        const uint32_t x_bytes_2 = static_cast<uint32_t>(nr) * 128u;
        const uint32_t pair_tx = static_cast<uint32_t>(4 * CH) + x_bytes_2;
        const int kk0 = p_idx * 2;
        const uint32_t st = ring_s + static_cast<uint32_t>(slot * PAIR_SB);
        const uint32_t fbar = full_s + static_cast<uint32_t>(slot * 8);
        mbar_expect_tx_s(fbar, pair_tx);
        const unsigned char* a1_0 = g1 + kk0 * row_bytes;
        const unsigned char* a3_0 = g3 + kk0 * row_bytes;
        const unsigned char* a1_1 = a1_0 + row_bytes;
        const unsigned char* a3_1 = a3_0 + row_bytes;
        if (multi) {
            bulk_load_s(st, a1_0, CH, fbar);
            bulk_load_s(st + CH, a3_0, CH, fbar);
            bulk_load_s(st + 2 * CH, a1_1, CH, fbar);
            bulk_load_s(st + 3 * CH, a3_1, CH, fbar);
        } else {
            const uint64_t pol = moe_weight_evict_first_policy();
            bulk_load_evict_first_s(st, a1_0, CH, fbar, pol);
            bulk_load_evict_first_s(st + CH, a3_0, CH, fbar, pol);
            bulk_load_evict_first_s(st + 2 * CH, a1_1, CH, fbar, pol);
            bulk_load_evict_first_s(st + 3 * CH, a3_1, CH, fbar, pol);
        }
        bulk_load_s(st + 4 * CH, xs0 + static_cast<size_t>(p_idx) * x_bytes_2, x_bytes_2, fbar);
    };

    const int pre = n_pairs < TC_GU_PAIR_PIPE ? n_pairs : TC_GU_PAIR_PIPE;
    if (tid == 0) {
        for (int pi = 0; pi < pre; ++pi) issue_pair_tid0(pi, pi);
    }

    const LaneDq<K> cfg(lane);
    float g0[4][4] = {
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float g1_acc[4][4] = {
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float u0[4][4] = {
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};
    float u1[4][4] = {
        {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f}};

    const unsigned char* wt = ring + warp * TB;
    const uint32_t nr32 = static_cast<uint32_t>(nr) * 32u;
    const uint32_t x_bytes_1 = nr32 * 2u;

    // Guaranteed `nr > 48` (all 4 M16 tiles active -> zero K-loop branches, overlapped `a0/a1`, 0/0/0 spills!).
    auto run_half = [&](const unsigned char* wptr, uint32_t xp_s, float (&c0)[4][4], float (&c1)[4][4]) {
        uint32_t a0[4], a1[4];
        ldmatrix_x4_a(a0, xp_s, 0, nr, lane, gq);
        half2 f0[2], f1[2];
        decode_tile<K, CB>(reinterpret_cast<const uint32_t*>(wptr), cfg, f0, f1);
        ldmatrix_x4_a(a1, xp_s, 16, nr, lane, gq);
        mma16816(c0[0], a0, f0);
        mma16816(c1[0], a0, f1);
        ldmatrix_x4_a(a0, xp_s, 32, nr, lane, gq);
        mma16816(c0[1], a1, f0);
        mma16816(c1[1], a1, f1);
        ldmatrix_x4_a(a1, xp_s, 48, nr, lane, gq);
        mma16816(c0[2], a0, f0);
        mma16816(c1[2], a0, f1);
        mma16816(c0[3], a1, f0);
        mma16816(c1[3], a1, f1);
    };

#pragma unroll 1
    for (int pi = 0; pi < n_pairs; ++pi) {
        const int s = pi % TC_GU_PAIR_PIPE;
        const uint32_t par = (pi / TC_GU_PAIR_PIPE) & 1;
        mbar_wait_s(full_s + static_cast<uint32_t>(s * 8), par);
        const int off = s * PAIR_SB;
        const uint32_t x_base_s = ring_s + static_cast<uint32_t>(off + 4 * CH);

        run_half(wt + off, x_base_s, g0, g1_acc);
        run_half(wt + off + CH, x_base_s + nr32, u0, u1);
        run_half(wt + off + 2 * CH, x_base_s + x_bytes_1, g0, g1_acc);
        run_half(wt + off + 3 * CH, x_base_s + x_bytes_1 + nr32, u0, u1);

        // Decoupled mbarrier release keeping all 3 TMA stages in flight (`stage_release_fence()` before arrive).
        stage_release_fence();
        if (lane == 0) mbar_arrive_s(empty_s + static_cast<uint32_t>(s * 8));
        if (tid == 0 && (pi + TC_GU_PAIR_PIPE) < n_pairs) {
            mbar_wait_s(empty_s + static_cast<uint32_t>(s * 8), par);
            issue_pair_tid0(pi + TC_GU_PAIR_PIPE, s);
        }
    }

    __syncthreads();
    float* syg = reinterpret_cast<float*>(ring);
    float* syu = syg + 32 * 128;
    const int col = warp * 16 + 2 * tq;
    half* act_base = c.act + static_cast<size_t>(act_off) * L.I;
    const int ic = cb * 128 + lane * 4;
    // Real per-column FP16->FP32 `gu_svh` / `d_suh` scales (NEVER assumes `|svh| == 1`!).
    float sg[4], su[4], sd[4];
    unpack_h4(*reinterpret_cast<const uint2*>(gu_svh_of(L, p, 0) + ic), sg);
    unpack_h4(*reinterpret_cast<const uint2*>(gu_svh_of(L, p, 1) + ic), su);
    unpack_h4(*reinterpret_cast<const uint2*>(d_suh_of(L, p) + ic), sd);

    auto store_tile16 = [&](int row_off, const float (&cg0)[4], const float (&cg1)[4], const float (&cu0)[4],
                            const float (&cu1)[4]) {
        syg[(row_off + gq) * 128 + col] = cg0[0];
        syg[(row_off + gq) * 128 + col + 1] = cg0[1];
        syg[(row_off + gq) * 128 + col + 8] = cg1[0];
        syg[(row_off + gq) * 128 + col + 9] = cg1[1];
        syg[(row_off + gq + 8) * 128 + col] = cg0[2];
        syg[(row_off + gq + 8) * 128 + col + 1] = cg0[3];
        syg[(row_off + gq + 8) * 128 + col + 8] = cg1[2];
        syg[(row_off + gq + 8) * 128 + col + 9] = cg1[3];
        syu[(row_off + gq) * 128 + col] = cu0[0];
        syu[(row_off + gq) * 128 + col + 1] = cu0[1];
        syu[(row_off + gq) * 128 + col + 8] = cu1[0];
        syu[(row_off + gq) * 128 + col + 9] = cu1[1];
        syu[(row_off + gq + 8) * 128 + col] = cu0[2];
        syu[(row_off + gq + 8) * 128 + col + 1] = cu0[3];
        syu[(row_off + gq + 8) * 128 + col + 8] = cu1[2];
        syu[(row_off + gq + 8) * 128 + col + 9] = cu1[3];
    };

    const int lane_half = (lane >> 1) & 1;
    const int lane_q = (lane & 1) * 4;
    auto finish_rows32 = [&](int r_base, int n_loc) {
        __syncthreads();
        for (int r_loc = warp; r_loc < n_loc; r_loc += WARPS) {
            float gv[4], uv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                gv[j] = syg[r_loc * 128 + lane * 4 + j];
                uv[j] = syu[r_loc * 128 + lane * 4 + j];
            }
            had128(gv, lane);
            had128(uv, lane);
            float a[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g = gv[j] * RSQRT128 * sg[j];
                const float uval = uv[j] * RSQRT128 * su[j];
                a[j] = swiglu_clamp_f32(g, uval, c.limit) * sd[j];
            }
            had128(a, lane);
            const int r_abs = r_base + r_loc;
            const int in16_swz = ((lane_half ^ ((r_abs >> 2) & 1)) * 8) + lane_q;
            half* dst = act_base + ((static_cast<size_t>(cb * 8 + (lane >> 2)) * nr + r_abs) * 16) + in16_swz;
            *reinterpret_cast<uint2*>(dst) =
                pack_h4(a[0] * RSQRT128, a[1] * RSQRT128, a[2] * RSQRT128, a[3] * RSQRT128);
        }
    };

    // Pass 0: rows 0..31; Pass 1: rows 32..nr-1 (`nr > 48` guaranteed).
    store_tile16(0, g0[0], g1_acc[0], u0[0], u1[0]);
    store_tile16(16, g0[1], g1_acc[1], u0[1], u1[1]);
    finish_rows32(0, 32);

    __syncthreads();
    store_tile16(0, g0[2], g1_acc[2], u0[2], u1[2]);
    store_tile16(16, g0[3], g1_acc[3], u0[3], u1[3]);
    finish_rows32(32, nr - 32);
}

template <int CB, int... B>
__device__ __forceinline__ void dispatch_gu_prefill_tc(int bits, BitList<B...>, const MoeLayer& L, const MoeCall& c,
                                                       int p, int nr, int act_off, int loc_rc, int multi, int cb,
                                                       unsigned char* smem, uint64_t* full, uint64_t* empty) {
    ((bits == B ? (gu_prefill_tc_item<B, CB>(L, c, p, nr, act_off, loc_rc, multi, cb, smem, full, empty), 0) : 0), ...);
}

// Direct 2D GigaThread launch for `nr > 48` (49..64-row) runs (`256` threads, `128` regs, `0/0/0` spills):
// - Hardware work-stealing across mixed K=2..5 experts (beats static persistent loops by `-3.65 ms` @ m=8192!).
// - Instant 1-cycle exit when `rc_lo >= PRT_LAST64` or `nr <= 48`.
// - Fires `griddep_launch()` immediately after `griddep_wait()` so `smoe_prefill_gu` (`nr <= 48`, dedicated 9th
//   TMA warp) runs concurrently on mixed batches strictly after `xrot` finishes!
template <int SET, int CB = 0>
__global__ void __launch_bounds__(TC_THREADS, 2) smoe_prefill_tc_gu(const __grid_constant__ MoeLayer L,
                                                                    const __grid_constant__ MoeCall c,
                                                                    int rc_lo) {
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ __align__(8) uint64_t full[TC_GU_PAIR_PIPE];
    __shared__ __align__(8) uint64_t empty[TC_GU_PAIR_PIPE];
    const int cb = static_cast<int>(blockIdx.x);
    const int loc_rc = static_cast<int>(blockIdx.y);
    const int rc = rc_lo + loc_rc;

    griddep_wait();
    griddep_launch();
    if (rc >= __ldcg(c.rt + PRT_LAST64)) return;
    const int nr = __ldcg(c.rt + PRT_N + rc);
    if (nr <= PREFILL_RX) return;
    const int p = __ldcg(c.rt + PRT_P + rc);
    const int act_off = __ldcg(c.rt + PRT_ACT_OFF + rc);
    const int multi = __ldcg(c.rt + PRT_MULTI + rc);
    if (threadIdx.x == 0) {
        for (int s = 0; s < TC_GU_PAIR_PIPE; ++s) {
            mbar_init(&full[s], 1);
            mbar_init(&empty[s], WARPS);
        }
        mbar_fence_init();
    }
    __syncthreads();
    dispatch_gu_prefill_tc<CB>(kgu_of(L, p), Widths<SET>{}, L, c, p, nr, act_off, loc_rc, multi, cb, smem, full, empty);
}

template <int K, int OBI, int CB = 0>
__device__ __forceinline__ void down_prefill_tc_item(const MoeLayer& L, const MoeCall& c, int rc, int p, int nr,
                                                     int act_off, int multi, int ob_idx, unsigned char* ring,
                                                     uint64_t* full, uint64_t* empty) {
    constexpr int TB = 32 * K;
    constexpr int CH = OBI * WARPS * TB;
    constexpr int PAIR_SB = dn_tc_pair_sb(K, OBI);
    const int ob0 = ob_idx * OBI;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gq = lane >> 2;
    const int tq = lane & 3;
    const int kts = L.I >> 4;
    const int n_pairs = kts >> 1;

    const uint32_t ring_s = smem_u32(ring);
    const uint32_t full_s = smem_u32(full);
    const uint32_t empty_s = smem_u32(empty);

    // Keep all TMA pointers/policy strictly inside `tid == 0` so compute warps stay <= 125 regs (0/0/0 spills!).
    auto issue_pair_tid0 = [&](int p_idx, int slot) {
        const size_t row_bytes = static_cast<size_t>(L.H >> 4) * TB;
        const unsigned char* g2 = w2_of(L, p) + static_cast<size_t>(ob0) * WARPS * TB;
        const unsigned char* a0_base =
            reinterpret_cast<const unsigned char*>(c.act + static_cast<size_t>(act_off) * L.I);
        const uint32_t a_bytes_2 = static_cast<uint32_t>(nr) * 64u;
        const uint32_t pair_tx = static_cast<uint32_t>(2 * CH) + a_bytes_2;
        const int kk0 = p_idx * 2;
        const uint32_t st = ring_s + static_cast<uint32_t>(slot * PAIR_SB);
        const uint32_t fbar = full_s + static_cast<uint32_t>(slot * 8);
        mbar_expect_tx_s(fbar, pair_tx);
        const unsigned char* src0 = g2 + kk0 * row_bytes;
        const unsigned char* src1 = src0 + row_bytes;
        if (multi) {
            bulk_load_s(st, src0, CH, fbar);
            bulk_load_s(st + CH, src1, CH, fbar);
        } else {
            const uint64_t pol = moe_weight_evict_first_policy();
            bulk_load_evict_first_s(st, src0, CH, fbar, pol);
            bulk_load_evict_first_s(st + CH, src1, CH, fbar, pol);
        }
        bulk_load_s(st + 2 * CH, a0_base + static_cast<size_t>(p_idx) * a_bytes_2, a_bytes_2, fbar);
    };

    const int pre = n_pairs < TC_DN_PAIR_PIPE ? n_pairs : TC_DN_PAIR_PIPE;
    if (tid == 0) {
        for (int pi = 0; pi < pre; ++pi) issue_pair_tid0(pi, pi);
    }

    const LaneDq<K> cfg(lane);
    float acc[OBI][2][4][4];
#pragma unroll
    for (int o = 0; o < OBI; ++o)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int m_idx = 0; m_idx < 4; ++m_idx)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[o][h][m_idx][j] = 0.f;

    const unsigned char* wt = ring + warp * TB;
    const uint32_t a_bytes_1 = static_cast<uint32_t>(nr) * 32u;

    // Guaranteed `nr > 48`: zero K-loop branches, overlapped `a0/a1`, 0/0/0 spills across ALL WidthSets!
    auto run_step = [&](const unsigned char* w_step, uint32_t xp_s) {
#pragma unroll
        for (int o = 0; o < OBI; ++o) {
            uint32_t a0[4], a1[4];
            ldmatrix_x4_a(a0, xp_s, 0, nr, lane, gq);
            half2 f0[2], f1[2];
            decode_tile<K, CB>(reinterpret_cast<const uint32_t*>(w_step + o * WARPS * TB), cfg, f0, f1);
            ldmatrix_x4_a(a1, xp_s, 16, nr, lane, gq);
            mma16816(acc[o][0][0], a0, f0);
            mma16816(acc[o][1][0], a0, f1);
            ldmatrix_x4_a(a0, xp_s, 32, nr, lane, gq);
            mma16816(acc[o][0][1], a1, f0);
            mma16816(acc[o][1][1], a1, f1);
            ldmatrix_x4_a(a1, xp_s, 48, nr, lane, gq);
            mma16816(acc[o][0][2], a0, f0);
            mma16816(acc[o][1][2], a0, f1);
            mma16816(acc[o][0][3], a1, f0);
            mma16816(acc[o][1][3], a1, f1);
        }
    };

#pragma unroll 1
    for (int pi = 0; pi < n_pairs; ++pi) {
        const int s = pi % TC_DN_PAIR_PIPE;
        const uint32_t par = (pi / TC_DN_PAIR_PIPE) & 1;
        mbar_wait_s(full_s + static_cast<uint32_t>(s * 8), par);
        const int off = s * PAIR_SB;
        const uint32_t xp_base_s = ring_s + static_cast<uint32_t>(off + 2 * CH);
#pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            run_step(wt + off + h * CH, xp_base_s + static_cast<uint32_t>(h) * a_bytes_1);
        }

        // Decoupled mbarrier release keeping all 4 TMA stages in flight (`stage_release_fence()` before arrive).
        stage_release_fence();
        if (lane == 0) mbar_arrive_s(empty_s + static_cast<uint32_t>(s * 8));
        if (tid == 0 && (pi + TC_DN_PAIR_PIPE) < n_pairs) {
            mbar_wait_s(empty_s + static_cast<uint32_t>(s * 8), par);
            issue_pair_tid0(pi + TC_DN_PAIR_PIPE, s);
        }
    }

    __syncthreads();
    float* sy = reinterpret_cast<float*>(ring);
    const int col = warp * 16 + 2 * tq;
    const int kp = picks(c);
    constexpr int OB_W = OBI * 128;
    float* y_ob_base = c.ys + static_cast<size_t>(ob_idx) * c.m * OB_W;

    auto store_dn_tile16 = [&](int row_off, int m_idx) {
#pragma unroll
        for (int o = 0; o < OBI; ++o) {
            float* r0 = sy + (row_off + gq) * OB_W + o * 128;
            r0[col] = acc[o][0][m_idx][0];
            r0[col + 1] = acc[o][0][m_idx][1];
            r0[col + 8] = acc[o][1][m_idx][0];
            r0[col + 9] = acc[o][1][m_idx][1];
            float* r1 = sy + (row_off + gq + 8) * OB_W + o * 128;
            r1[col] = acc[o][0][m_idx][2];
            r1[col + 1] = acc[o][0][m_idx][3];
            r1[col + 8] = acc[o][1][m_idx][2];
            r1[col + 9] = acc[o][1][m_idx][3];
        }
    };

    auto finish_dn_rows32 = [&](int r_base, int n_loc) {
        __syncthreads();
        for (int u = warp; u < n_loc * OBI; u += WARPS) {
            const int r_loc = u / OBI, o = u % OBI;
            const int s = c.rt[PRT_SLOT + rc * TC_RX + (r_base + r_loc)];
            const int t = s / kp;
            const int j = s % kp;
            const float wgt = (j < c.top_k) ? __ldcg(c.w + static_cast<size_t>(t) * c.w_stride + j) : 1.f;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = sy[r_loc * OB_W + o * 128 + lane * 4 + i];
            had128(v, lane);
            const int hc = (ob0 + o) * 128 + lane * 4;
            // Real per-column FP16->FP32 `d_svh` scale (NEVER assumes `|svh| == 1`!).
            float sv[4];
            unpack_h4(*reinterpret_cast<const uint2*>(d_svh_of(L, p) + hc), sv);
            float* dst = y_ob_base + static_cast<size_t>(t) * OB_W + o * 128 + lane * 4;
            const float sc = RSQRT128 * wgt;
            const float y0 = v[0] * sv[0] * sc;
            const float y1 = v[1] * sv[1] * sc;
            const float y2 = v[2] * sv[2] * sc;
            const float y3 = v[3] * sv[3] * sc;
            asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
                         :
                         : "l"(dst), "f"(y0), "f"(y1), "f"(y2), "f"(y3)
                         : "memory");
        }
    };

    // Pass 0: rows 0..31; Pass 1: rows 32..nr-1 (`nr > 48` guaranteed).
    store_dn_tile16(0, 0);
    store_dn_tile16(16, 1);
    finish_dn_rows32(0, 32);

    __syncthreads();
    store_dn_tile16(0, 2);
    store_dn_tile16(16, 3);
    finish_dn_rows32(32, nr - 32);
}

template <int OBI, int CB, int... B>
__device__ __forceinline__ void dispatch_down_prefill_tc(int bits, BitList<B...>, const MoeLayer& L, const MoeCall& c,
                                                         int rc, int p, int nr, int act_off, int multi, int ob_idx,
                                                         unsigned char* ring, uint64_t* full, uint64_t* empty) {
    ((bits == B ? (down_prefill_tc_item<B, OBI, CB>(L, c, rc, p, nr, act_off, multi, ob_idx, ring, full, empty), 0) : 0),
     ...);
}

// Direct 2D GigaThread launch for `nr > 48` runs in `PREFILL_DOWN_BATCH = 64` L2-hot batches
// (`blockIdx.x = loc_rc` inner, `blockIdx.y = ob_idx` outer -> single DRAM pass over `c.act` + L2 `y_acc` hit
// + full hardware work-stealing across mixed K=2..5 experts, 0/0/0 spills!).
// Fires `griddep_launch()` immediately so `smoe_prefill_down` (`nr <= 48`, dedicated 9th TMA warp) overlaps!
template <int SET, int OBI, int CB = 0>
__global__ void __launch_bounds__(TC_THREADS, 2) smoe_prefill_tc_down(const __grid_constant__ MoeLayer L,
                                                                      const __grid_constant__ MoeCall c,
                                                                      int rc_lo) {
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ __align__(8) uint64_t full[TC_DN_PAIR_PIPE];
    __shared__ __align__(8) uint64_t empty[TC_DN_PAIR_PIPE];
    const int rc = rc_lo + static_cast<int>(blockIdx.x);
    const int ob_idx = static_cast<int>(blockIdx.y);

    griddep_launch();
    if (rc >= __ldcg(c.rt + PRT_LAST64)) return;
    const int nr = __ldcg(c.rt + PRT_N + rc);
    if (nr <= PREFILL_RX) return;
    const int p = __ldcg(c.rt + PRT_P + rc);
    const int act_off = __ldcg(c.rt + PRT_ACT_OFF + rc);
    const int multi = __ldcg(c.rt + PRT_MULTI + rc);
    if (threadIdx.x == 0) {
        for (int s = 0; s < TC_DN_PAIR_PIPE; ++s) {
            mbar_init(&full[s], 1);
            mbar_init(&empty[s], WARPS);
        }
        mbar_fence_init();
    }
    __syncthreads();
    dispatch_down_prefill_tc<OBI, CB>(kd_of(L, p), Widths<SET>{}, L, c, rc, p, nr, act_off, multi, ob_idx, smem, full,
                                  empty);
}

// W4-P2: L2-hot banded `smoe_prefill_tc_down` for `nr > 48` wide runs (`TC_RX = 64`, 2 CTAs/SM,
// 0/0/0 spills). `blockIdx.x = ob_loc` (innermost) shares `c.act` across `cur_obs` CTAs of the
// same run while keeping `y_acc` <= 21 MiB in GB10 L2; fires `griddep_launch()` immediately so
// `smoe_prefill_down_band` (`nr <= 48`, dedicated 9th TMA warp) overlaps tail waves via PDL!
template <int SET, int OBI, int CB = 0>
__global__ void __launch_bounds__(TC_THREADS, 2) smoe_prefill_tc_down_band(const __grid_constant__ MoeLayer L,
                                                                           const __grid_constant__ MoeCall c,
                                                                           int ob_lo) {
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ __align__(8) uint64_t full[TC_DN_PAIR_PIPE];
    __shared__ __align__(8) uint64_t empty[TC_DN_PAIR_PIPE];
    const int ob_idx = ob_lo + static_cast<int>(blockIdx.x);
    const int rc = static_cast<int>(blockIdx.y);

    griddep_launch();
    if (rc >= __ldcg(c.rt + PRT_LAST64)) return;
    const int nr = __ldcg(c.rt + PRT_N + rc);
    if (nr <= PREFILL_RX) return;
    const int p = __ldcg(c.rt + PRT_P + rc);
    const int act_off = __ldcg(c.rt + PRT_ACT_OFF + rc);
    const int multi = __ldcg(c.rt + PRT_MULTI + rc);
    if (threadIdx.x == 0) {
        for (int s = 0; s < TC_DN_PAIR_PIPE; ++s) {
            mbar_init(&full[s], 1);
            mbar_init(&empty[s], WARPS);
        }
        mbar_fence_init();
    }
    __syncthreads();
    dispatch_down_prefill_tc<OBI, CB>(kd_of(L, p), Widths<SET>{}, L, c, rc, p, nr, act_off, multi, ob_idx, smem, full,
                                  empty);
}

// =============================================================================
// W6-P2: Unified 8-Warp `TC_THREADS = 256` (`2 CTAs/SM`, `128` regs/thread, 0/0 spills)
// 1-Stage-Lag `tid == 0` TMA + Compile-Time Branch-Free `M_TILES in {1, 2, 3, 4}` Prefill MoE
// =============================================================================
// - Handles ALL runs `nr in [1..64]` in a SINGLE unified kernel per `gu` batch / `down` band:
//   * Eliminates 100% of dead `tc_gu` / `tc_down_band` CTA launches (`max_n64 = 501` at pp2k)
//   * Eliminates ALL redundant `gu -> xrot` stream drain barriers (every `xrot` PDL-overlaps!)
//   * True 1-stage-lag `tid == 0` TMA ring (`wait(empty[(pi-1)%PIPE])` -> 0-cycle instant hit!)
//   * Zero K-loop branches (`M_TILES in {1, 2, 3, 4}`), hoisted K-independent epilogues,
//     hoisted `ldmatrix_x4_a` across `OBI=2` for `M_TILES <= 2` (2x fewer LDSM on `nr <= 32`!),
//     and 4-stage TMA ring for `down` on `nr <= 48` (up from 3 stages!).

template <int K, int M_TILES, int CB = 0>
__device__ __forceinline__ void gu_prefill_u_kloop(const MoeLayer& L, const MoeCall& c, int p, int nr, int loc_rc,
                                                   int multi, int cb, unsigned char* ring, uint64_t* full,
                                                   uint64_t* empty, float (&g0)[M_TILES][4],
                                                   float (&g1_acc)[M_TILES][4], float (&u0)[M_TILES][4],
                                                   float (&u1)[M_TILES][4]) {
    constexpr int TB = 32 * K;
    constexpr int CH = WARPS * TB;
    constexpr int PAIR_SB = gu_tc_pair_sb(K);
    constexpr int PIPE = TC_GU_PAIR_PIPE;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gq = lane >> 2;
    const int kts = L.H >> 4;
    const int n_pairs = kts >> 1;

    const uint32_t ring_s = smem_u32(ring);
    const uint32_t full_s = smem_u32(full);
    const uint32_t empty_s = smem_u32(empty);

    auto issue_pair_tid0 = [&](int p_idx, int slot) {
        const size_t row_bytes = static_cast<size_t>(L.I >> 4) * TB;
        const unsigned char* g1 = w1_of(L, p) + static_cast<size_t>(cb) * CH;
        const unsigned char* g3 = w3_of(L, p) + static_cast<size_t>(cb) * CH;
        const unsigned char* xs0 =
            reinterpret_cast<const unsigned char*>(c.hs + static_cast<size_t>(loc_rc) * TC_RX * L.H * 2);
        const uint32_t x_bytes_2 = static_cast<uint32_t>(nr) * 128u;
        const uint32_t pair_tx = static_cast<uint32_t>(4 * CH) + x_bytes_2;
        const int kk0 = p_idx * 2;
        const uint32_t st = ring_s + static_cast<uint32_t>(slot * PAIR_SB);
        const uint32_t fbar = full_s + static_cast<uint32_t>(slot * 8);
        mbar_expect_tx_s(fbar, pair_tx);
        const unsigned char* a1_0 = g1 + kk0 * row_bytes;
        const unsigned char* a3_0 = g3 + kk0 * row_bytes;
        const unsigned char* a1_1 = a1_0 + row_bytes;
        const unsigned char* a3_1 = a3_0 + row_bytes;
        if (multi) {
            bulk_load_s(st, a1_0, CH, fbar);
            bulk_load_s(st + CH, a3_0, CH, fbar);
            bulk_load_s(st + 2 * CH, a1_1, CH, fbar);
            bulk_load_s(st + 3 * CH, a3_1, CH, fbar);
        } else {
            const uint64_t pol = moe_weight_evict_first_policy();
            bulk_load_evict_first_s(st, a1_0, CH, fbar, pol);
            bulk_load_evict_first_s(st + CH, a3_0, CH, fbar, pol);
            bulk_load_evict_first_s(st + 2 * CH, a1_1, CH, fbar, pol);
            bulk_load_evict_first_s(st + 3 * CH, a3_1, CH, fbar, pol);
        }
        bulk_load_s(st + 4 * CH, xs0 + static_cast<size_t>(p_idx) * x_bytes_2, x_bytes_2, fbar);
    };

    // True 1-stage-lag TMA ring: preload `PIPE - 1` stages, then at the end of `pi` issue
    // `next_pi = pi + (PIPE - 1)` into `next_s = (pi - 1 + PIPE) % PIPE` (released 1 full
    // iteration earlier -> 0-cycle instant hit on `empty[next_s]`, zero warp-0 stalls!).
    const int pre = n_pairs < (PIPE - 1) ? n_pairs : (PIPE - 1);
    if (tid == 0) {
        for (int pi = 0; pi < pre; ++pi) issue_pair_tid0(pi, pi);
    }

    const LaneDq<K> cfg(lane);
    const unsigned char* wt = ring + warp * TB;
    const uint32_t nr32 = static_cast<uint32_t>(nr) * 32u;
    const uint32_t x_bytes_1 = nr32 * 2u;

    auto run_half = [&](const unsigned char* wptr, uint32_t xp_s, float (&c0)[M_TILES][4],
                        float (&c1)[M_TILES][4]) {
        uint32_t a0[4];
        ldmatrix_x4_a(a0, xp_s, 0, nr, lane, gq);
        half2 f0[2], f1[2];
        decode_tile<K, CB>(reinterpret_cast<const uint32_t*>(wptr), cfg, f0, f1);
        if constexpr (M_TILES == 1) {
            mma16816(c0[0], a0, f0);
            mma16816(c1[0], a0, f1);
        } else if constexpr (M_TILES == 2) {
            uint32_t a1[4];
            ldmatrix_x4_a(a1, xp_s, 16, nr, lane, gq);
            mma16816(c0[0], a0, f0);
            mma16816(c1[0], a0, f1);
            mma16816(c0[1], a1, f0);
            mma16816(c1[1], a1, f1);
        } else if constexpr (M_TILES == 3) {
            uint32_t a1[4];
            ldmatrix_x4_a(a1, xp_s, 16, nr, lane, gq);
            mma16816(c0[0], a0, f0);
            mma16816(c1[0], a0, f1);
            ldmatrix_x4_a(a0, xp_s, 32, nr, lane, gq);
            mma16816(c0[1], a1, f0);
            mma16816(c1[1], a1, f1);
            mma16816(c0[2], a0, f0);
            mma16816(c1[2], a0, f1);
        } else {
            uint32_t a1[4];
            ldmatrix_x4_a(a1, xp_s, 16, nr, lane, gq);
            mma16816(c0[0], a0, f0);
            mma16816(c1[0], a0, f1);
            ldmatrix_x4_a(a0, xp_s, 32, nr, lane, gq);
            mma16816(c0[1], a1, f0);
            mma16816(c1[1], a1, f1);
            ldmatrix_x4_a(a1, xp_s, 48, nr, lane, gq);
            mma16816(c0[2], a0, f0);
            mma16816(c1[2], a0, f1);
            mma16816(c0[3], a1, f0);
            mma16816(c1[3], a1, f1);
        }
    };

#pragma unroll 1
    for (int pi = 0; pi < n_pairs; ++pi) {
        const int s = pi % PIPE;
        const uint32_t par = (pi / PIPE) & 1;
        mbar_wait_s(full_s + static_cast<uint32_t>(s * 8), par);
        const int off = s * PAIR_SB;
        const uint32_t x_base_s = ring_s + static_cast<uint32_t>(off + 4 * CH);

        run_half(wt + off, x_base_s, g0, g1_acc);
        run_half(wt + off + CH, x_base_s + nr32, u0, u1);
        run_half(wt + off + 2 * CH, x_base_s + x_bytes_1, g0, g1_acc);
        run_half(wt + off + 3 * CH, x_base_s + x_bytes_1 + nr32, u0, u1);

        stage_release_fence();
        if (lane == 0) mbar_arrive_s(empty_s + static_cast<uint32_t>(s * 8));
        const int next_pi = pi + (PIPE - 1);
        if (tid == 0 && next_pi < n_pairs) {
            const int next_s = next_pi % PIPE;
            if (next_pi >= PIPE) {
                mbar_wait_s(empty_s + static_cast<uint32_t>(next_s * 8), ((next_pi / PIPE) - 1) & 1);
            }
            issue_pair_tid0(next_pi, next_s);
        }
    }
}

template <int M_TILES>
__device__ __forceinline__ void gu_prefill_u_epilogue(const MoeLayer& L, const MoeCall& c, int p, int nr, int act_off,
                                                      int cb, unsigned char* ring, const float (&g0)[M_TILES][4],
                                                      const float (&g1_acc)[M_TILES][4], const float (&u0)[M_TILES][4],
                                                      const float (&u1)[M_TILES][4]) {
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gq = lane >> 2;
    const int tq = lane & 3;

    __syncthreads();
    float* syg = reinterpret_cast<float*>(ring);
    float* syu = syg + 32 * 128;
    const int col = warp * 16 + 2 * tq;
    half* act_base = c.act + static_cast<size_t>(act_off) * L.I;
    const int ic = cb * 128 + lane * 4;
    float sg[4], su[4], sd[4];
    unpack_h4(*reinterpret_cast<const uint2*>(gu_svh_of(L, p, 0) + ic), sg);
    unpack_h4(*reinterpret_cast<const uint2*>(gu_svh_of(L, p, 1) + ic), su);
    unpack_h4(*reinterpret_cast<const uint2*>(d_suh_of(L, p) + ic), sd);

    auto store_tile16 = [&](int row_off, const float (&cg0)[4], const float (&cg1)[4], const float (&cu0)[4],
                            const float (&cu1)[4]) {
        syg[(row_off + gq) * 128 + col] = cg0[0];
        syg[(row_off + gq) * 128 + col + 1] = cg0[1];
        syg[(row_off + gq) * 128 + col + 8] = cg1[0];
        syg[(row_off + gq) * 128 + col + 9] = cg1[1];
        syg[(row_off + gq + 8) * 128 + col] = cg0[2];
        syg[(row_off + gq + 8) * 128 + col + 1] = cg0[3];
        syg[(row_off + gq + 8) * 128 + col + 8] = cg1[2];
        syg[(row_off + gq + 8) * 128 + col + 9] = cg1[3];
        syu[(row_off + gq) * 128 + col] = cu0[0];
        syu[(row_off + gq) * 128 + col + 1] = cu0[1];
        syu[(row_off + gq) * 128 + col + 8] = cu1[0];
        syu[(row_off + gq) * 128 + col + 9] = cu1[1];
        syu[(row_off + gq + 8) * 128 + col] = cu0[2];
        syu[(row_off + gq + 8) * 128 + col + 1] = cu0[3];
        syu[(row_off + gq + 8) * 128 + col + 8] = cu1[2];
        syu[(row_off + gq + 8) * 128 + col + 9] = cu1[3];
    };

    const int lane_half = (lane >> 1) & 1;
    const int lane_q = (lane & 1) * 4;
    auto finish_rows32 = [&](int r_base, int n_loc) {
        __syncthreads();
        for (int r_loc = warp; r_loc < n_loc; r_loc += WARPS) {
            float gv[4], uv[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                gv[j] = syg[r_loc * 128 + lane * 4 + j];
                uv[j] = syu[r_loc * 128 + lane * 4 + j];
            }
            had128(gv, lane);
            had128(uv, lane);
            float a[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float g = gv[j] * RSQRT128 * sg[j];
                const float uval = uv[j] * RSQRT128 * su[j];
                a[j] = swiglu_clamp_f32(g, uval, c.limit) * sd[j];
            }
            had128(a, lane);
            const int r_abs = r_base + r_loc;
            const int in16_swz = ((lane_half ^ ((r_abs >> 2) & 1)) * 8) + lane_q;
            half* dst = act_base + ((static_cast<size_t>(cb * 8 + (lane >> 2)) * nr + r_abs) * 16) + in16_swz;
            *reinterpret_cast<uint2*>(dst) =
                pack_h4(a[0] * RSQRT128, a[1] * RSQRT128, a[2] * RSQRT128, a[3] * RSQRT128);
        }
    };

    store_tile16(0, g0[0], g1_acc[0], u0[0], u1[0]);
    if constexpr (M_TILES >= 2) {
        store_tile16(16, g0[1], g1_acc[1], u0[1], u1[1]);
    }
    finish_rows32(0, (M_TILES <= 2) ? nr : 32);

    if constexpr (M_TILES >= 3) {
        __syncthreads();
        store_tile16(0, g0[2], g1_acc[2], u0[2], u1[2]);
        if constexpr (M_TILES >= 4) {
            store_tile16(16, g0[3], g1_acc[3], u0[3], u1[3]);
        }
        finish_rows32(32, nr - 32);
    }
}

template <int M_TILES, int CB, int... B>
__device__ __forceinline__ void dispatch_gu_prefill_u_m(int bits, BitList<B...>, const MoeLayer& L, const MoeCall& c,
                                                        int p, int nr, int act_off, int loc_rc, int multi, int cb,
                                                        unsigned char* ring, uint64_t* full, uint64_t* empty) {
    float g0[M_TILES][4], g1_acc[M_TILES][4], u0[M_TILES][4], u1[M_TILES][4];
#pragma unroll
    for (int m = 0; m < M_TILES; ++m) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            g0[m][j] = 0.f;
            g1_acc[m][j] = 0.f;
            u0[m][j] = 0.f;
            u1[m][j] = 0.f;
        }
    }
    ((bits == B ? (gu_prefill_u_kloop<B, M_TILES, CB>(L, c, p, nr, loc_rc, multi, cb, ring, full, empty, g0, g1_acc, u0,
                                                  u1),
                   0)
                : 0),
     ...);
    gu_prefill_u_epilogue<M_TILES>(L, c, p, nr, act_off, cb, ring, g0, g1_acc, u0, u1);
}

template <int SET, int CB = 0>
__global__ void __launch_bounds__(TC_THREADS, 2) smoe_prefill_u_gu(const __grid_constant__ MoeLayer L,
                                                                   const __grid_constant__ MoeCall c,
                                                                   int rc_lo) {
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ __align__(8) uint64_t full[TC_GU_PAIR_PIPE];
    __shared__ __align__(8) uint64_t empty[TC_GU_PAIR_PIPE];
    const int cb = static_cast<int>(blockIdx.x);
    const int loc_rc = static_cast<int>(blockIdx.y);
    const int rc = rc_lo + loc_rc;

    griddep_wait();
    if (rc >= __ldcg(c.rt + PRT_RC)) return;
    const int nr = __ldcg(c.rt + PRT_N + rc);
    if (nr <= 0) return;
    const int p = __ldcg(c.rt + PRT_P + rc);
    const int act_off = __ldcg(c.rt + PRT_ACT_OFF + rc);
    const int multi = __ldcg(c.rt + PRT_MULTI + rc);
    if (threadIdx.x == 0) {
        for (int s = 0; s < TC_GU_PAIR_PIPE; ++s) {
            mbar_init(&full[s], 1);
            mbar_init(&empty[s], WARPS);
        }
        mbar_fence_init();
    }
    __syncthreads();
    const int bits = kgu_of(L, p);
    if (nr <= 16) {
        dispatch_gu_prefill_u_m<1, CB>(bits, Widths<SET>{}, L, c, p, nr, act_off, loc_rc, multi, cb, smem, full, empty);
    } else if (nr <= 32) {
        dispatch_gu_prefill_u_m<2, CB>(bits, Widths<SET>{}, L, c, p, nr, act_off, loc_rc, multi, cb, smem, full, empty);
    } else if (nr <= 48) {
        dispatch_gu_prefill_u_m<3, CB>(bits, Widths<SET>{}, L, c, p, nr, act_off, loc_rc, multi, cb, smem, full, empty);
    } else {
        dispatch_gu_prefill_u_m<4, CB>(bits, Widths<SET>{}, L, c, p, nr, act_off, loc_rc, multi, cb, smem, full, empty);
    }
}

template <int K, int OBI, int M_TILES, int CB = 0>
__device__ __forceinline__ void down_prefill_u_kloop(const MoeLayer& L, const MoeCall& c, int p, int nr, int act_off,
                                                     int multi, int ob_idx, unsigned char* ring, uint64_t* full,
                                                     uint64_t* empty, float (&acc)[OBI][2][M_TILES][4]) {
    constexpr int TB = 32 * K;
    constexpr int CH = OBI * WARPS * TB;
    constexpr int PAIR_SB = dn_tc_pair_sb(K, OBI);
    constexpr int PIPE = TC_DN_PAIR_PIPE;
    const int ob0 = ob_idx * OBI;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gq = lane >> 2;
    const int kts = L.I >> 4;
    const int n_pairs = kts >> 1;

    const uint32_t ring_s = smem_u32(ring);
    const uint32_t full_s = smem_u32(full);
    const uint32_t empty_s = smem_u32(empty);

    auto issue_pair_tid0 = [&](int p_idx, int slot) {
        const size_t row_bytes = static_cast<size_t>(L.H >> 4) * TB;
        const unsigned char* g2 = w2_of(L, p) + static_cast<size_t>(ob0) * WARPS * TB;
        const unsigned char* a0_base =
            reinterpret_cast<const unsigned char*>(c.act + static_cast<size_t>(act_off) * L.I);
        const uint32_t a_bytes_2 = static_cast<uint32_t>(nr) * 64u;
        const uint32_t pair_tx = static_cast<uint32_t>(2 * CH) + a_bytes_2;
        const int kk0 = p_idx * 2;
        const uint32_t st = ring_s + static_cast<uint32_t>(slot * PAIR_SB);
        const uint32_t fbar = full_s + static_cast<uint32_t>(slot * 8);
        mbar_expect_tx_s(fbar, pair_tx);
        const unsigned char* src0 = g2 + kk0 * row_bytes;
        const unsigned char* src1 = src0 + row_bytes;
        if (multi) {
            bulk_load_s(st, src0, CH, fbar);
            bulk_load_s(st + CH, src1, CH, fbar);
        } else {
            const uint64_t pol = moe_weight_evict_first_policy();
            bulk_load_evict_first_s(st, src0, CH, fbar, pol);
            bulk_load_evict_first_s(st + CH, src1, CH, fbar, pol);
        }
        bulk_load_s(st + 2 * CH, a0_base + static_cast<size_t>(p_idx) * a_bytes_2, a_bytes_2, fbar);
    };

    const int pre = n_pairs < (PIPE - 1) ? n_pairs : (PIPE - 1);
    if (tid == 0) {
        for (int pi = 0; pi < pre; ++pi) issue_pair_tid0(pi, pi);
    }

    const LaneDq<K> cfg(lane);
    const unsigned char* wt = ring + warp * TB;
    const uint32_t a_bytes_1 = static_cast<uint32_t>(nr) * 32u;

    auto run_step = [&](const unsigned char* w_step, uint32_t xp_s) {
        if constexpr (M_TILES == 1) {
            // Hoist `ldmatrix_x4_a` outside `OBI` loop (2x fewer LDSM, only 16 acc regs!).
            uint32_t a0[4];
            ldmatrix_x4_a(a0, xp_s, 0, nr, lane, gq);
#pragma unroll
            for (int o = 0; o < OBI; ++o) {
                half2 f0[2], f1[2];
                decode_tile<K, CB>(reinterpret_cast<const uint32_t*>(w_step + o * WARPS * TB), cfg, f0, f1);
                mma16816(acc[o][0][0], a0, f0);
                mma16816(acc[o][1][0], a0, f1);
            }
        } else if constexpr (M_TILES == 2) {
            // Hoist both `a0` and `a1` outside `OBI` loop (2x fewer LDSM, only 32 acc regs!).
            uint32_t a0[4], a1[4];
            ldmatrix_x4_a(a0, xp_s, 0, nr, lane, gq);
            ldmatrix_x4_a(a1, xp_s, 16, nr, lane, gq);
#pragma unroll
            for (int o = 0; o < OBI; ++o) {
                half2 f0[2], f1[2];
                decode_tile<K, CB>(reinterpret_cast<const uint32_t*>(w_step + o * WARPS * TB), cfg, f0, f1);
                mma16816(acc[o][0][0], a0, f0);
                mma16816(acc[o][1][0], a0, f1);
                mma16816(acc[o][0][1], a1, f0);
                mma16816(acc[o][1][1], a1, f1);
            }
        } else if constexpr (M_TILES == 3) {
#pragma unroll
            for (int o = 0; o < OBI; ++o) {
                uint32_t a0[4], a1[4];
                ldmatrix_x4_a(a0, xp_s, 0, nr, lane, gq);
                half2 f0[2], f1[2];
                decode_tile<K, CB>(reinterpret_cast<const uint32_t*>(w_step + o * WARPS * TB), cfg, f0, f1);
                ldmatrix_x4_a(a1, xp_s, 16, nr, lane, gq);
                mma16816(acc[o][0][0], a0, f0);
                mma16816(acc[o][1][0], a0, f1);
                ldmatrix_x4_a(a0, xp_s, 32, nr, lane, gq);
                mma16816(acc[o][0][1], a1, f0);
                mma16816(acc[o][1][1], a1, f1);
                mma16816(acc[o][0][2], a0, f0);
                mma16816(acc[o][1][2], a0, f1);
            }
        } else {
#pragma unroll
            for (int o = 0; o < OBI; ++o) {
                uint32_t a0[4], a1[4];
                ldmatrix_x4_a(a0, xp_s, 0, nr, lane, gq);
                half2 f0[2], f1[2];
                decode_tile<K, CB>(reinterpret_cast<const uint32_t*>(w_step + o * WARPS * TB), cfg, f0, f1);
                ldmatrix_x4_a(a1, xp_s, 16, nr, lane, gq);
                mma16816(acc[o][0][0], a0, f0);
                mma16816(acc[o][1][0], a0, f1);
                ldmatrix_x4_a(a0, xp_s, 32, nr, lane, gq);
                mma16816(acc[o][0][1], a1, f0);
                mma16816(acc[o][1][1], a1, f1);
                ldmatrix_x4_a(a1, xp_s, 48, nr, lane, gq);
                mma16816(acc[o][0][2], a0, f0);
                mma16816(acc[o][1][2], a0, f1);
                mma16816(acc[o][0][3], a1, f0);
                mma16816(acc[o][1][3], a1, f1);
            }
        }
    };

#pragma unroll 1
    for (int pi = 0; pi < n_pairs; ++pi) {
        const int s = pi % PIPE;
        const uint32_t par = (pi / PIPE) & 1;
        mbar_wait_s(full_s + static_cast<uint32_t>(s * 8), par);
        const int off = s * PAIR_SB;
        const uint32_t xp_base_s = ring_s + static_cast<uint32_t>(off + 2 * CH);
#pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            run_step(wt + off + h * CH, xp_base_s + static_cast<uint32_t>(h) * a_bytes_1);
        }

        stage_release_fence();
        if (lane == 0) mbar_arrive_s(empty_s + static_cast<uint32_t>(s * 8));
        const int next_pi = pi + (PIPE - 1);
        if (tid == 0 && next_pi < n_pairs) {
            const int next_s = next_pi % PIPE;
            if (next_pi >= PIPE) {
                mbar_wait_s(empty_s + static_cast<uint32_t>(next_s * 8), ((next_pi / PIPE) - 1) & 1);
            }
            issue_pair_tid0(next_pi, next_s);
        }
    }
}

template <int OBI, int M_TILES>
__device__ __forceinline__ void down_prefill_u_epilogue(const MoeLayer& L, const MoeCall& c, int rc, int p, int nr,
                                                        int ob_idx, unsigned char* ring,
                                                        const float (&acc)[OBI][2][M_TILES][4]) {
    const int ob0 = ob_idx * OBI;
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int gq = lane >> 2;
    const int tq = lane & 3;

    __syncthreads();
    float* sy = reinterpret_cast<float*>(ring);
    const int col = warp * 16 + 2 * tq;
    const int kp = picks(c);
    constexpr int OB_W = OBI * 128;
    float* y_ob_base = c.ys + static_cast<size_t>(ob_idx) * c.m * OB_W;

    auto finish_dn_rows32 = [&](int r_base, int n_loc) {
        __syncthreads();
        for (int u = warp; u < n_loc * OBI; u += WARPS) {
            const int r_loc = u / OBI, o = u % OBI;
            const int s = c.rt[PRT_SLOT + rc * TC_RX + (r_base + r_loc)];
            const int t = s / kp;
            const int j = s % kp;
            const float wgt = (j < c.top_k) ? __ldcg(c.w + static_cast<size_t>(t) * c.w_stride + j) : 1.f;
            float v[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = sy[r_loc * OB_W + o * 128 + lane * 4 + i];
            had128(v, lane);
            const int hc = (ob0 + o) * 128 + lane * 4;
            float sv[4];
            unpack_h4(*reinterpret_cast<const uint2*>(d_svh_of(L, p) + hc), sv);
            float* dst = y_ob_base + static_cast<size_t>(t) * OB_W + o * 128 + lane * 4;
            const float sc = RSQRT128 * wgt;
            const float y0 = v[0] * sv[0] * sc;
            const float y1 = v[1] * sv[1] * sc;
            const float y2 = v[2] * sv[2] * sc;
            const float y3 = v[3] * sv[3] * sc;
            asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
                         :
                         : "l"(dst), "f"(y0), "f"(y1), "f"(y2), "f"(y3)
                         : "memory");
        }
    };

    // Compile-time constant M_IDX indexing guarantees `acc` stays 100% in registers (0 B local frame!).
#pragma unroll
    for (int o = 0; o < OBI; ++o) {
        float* r0 = sy + gq * OB_W + o * 128;
        r0[col] = acc[o][0][0][0];
        r0[col + 1] = acc[o][0][0][1];
        r0[col + 8] = acc[o][1][0][0];
        r0[col + 9] = acc[o][1][0][1];
        float* r1 = sy + (gq + 8) * OB_W + o * 128;
        r1[col] = acc[o][0][0][2];
        r1[col + 1] = acc[o][0][0][3];
        r1[col + 8] = acc[o][1][0][2];
        r1[col + 9] = acc[o][1][0][3];
    }
    if constexpr (M_TILES >= 2) {
#pragma unroll
        for (int o = 0; o < OBI; ++o) {
            float* r0 = sy + (16 + gq) * OB_W + o * 128;
            r0[col] = acc[o][0][1][0];
            r0[col + 1] = acc[o][0][1][1];
            r0[col + 8] = acc[o][1][1][0];
            r0[col + 9] = acc[o][1][1][1];
            float* r1 = sy + (24 + gq) * OB_W + o * 128;
            r1[col] = acc[o][0][1][2];
            r1[col + 1] = acc[o][0][1][3];
            r1[col + 8] = acc[o][1][1][2];
            r1[col + 9] = acc[o][1][1][3];
        }
    }
    finish_dn_rows32(0, (M_TILES <= 2) ? nr : 32);

    if constexpr (M_TILES >= 3) {
        __syncthreads();
#pragma unroll
        for (int o = 0; o < OBI; ++o) {
            float* r0 = sy + gq * OB_W + o * 128;
            r0[col] = acc[o][0][2][0];
            r0[col + 1] = acc[o][0][2][1];
            r0[col + 8] = acc[o][1][2][0];
            r0[col + 9] = acc[o][1][2][1];
            float* r1 = sy + (gq + 8) * OB_W + o * 128;
            r1[col] = acc[o][0][2][2];
            r1[col + 1] = acc[o][0][2][3];
            r1[col + 8] = acc[o][1][2][2];
            r1[col + 9] = acc[o][1][2][3];
        }
        if constexpr (M_TILES >= 4) {
#pragma unroll
            for (int o = 0; o < OBI; ++o) {
                float* r0 = sy + (16 + gq) * OB_W + o * 128;
                r0[col] = acc[o][0][3][0];
                r0[col + 1] = acc[o][0][3][1];
                r0[col + 8] = acc[o][1][3][0];
                r0[col + 9] = acc[o][1][3][1];
                float* r1 = sy + (24 + gq) * OB_W + o * 128;
                r1[col] = acc[o][0][3][2];
                r1[col + 1] = acc[o][0][3][3];
                r1[col + 8] = acc[o][1][3][2];
                r1[col + 9] = acc[o][1][3][3];
            }
        }
        finish_dn_rows32(32, nr - 32);
    }
}

template <int OBI, int M_TILES, int CB, int... B>
__device__ __forceinline__ void dispatch_down_prefill_u_m(int bits, BitList<B...>, const MoeLayer& L, const MoeCall& c,
                                                          int rc, int p, int nr, int act_off, int multi, int ob_idx,
                                                          unsigned char* ring, uint64_t* full, uint64_t* empty) {
    float acc[OBI][2][M_TILES][4];
#pragma unroll
    for (int o = 0; o < OBI; ++o)
#pragma unroll
        for (int h = 0; h < 2; ++h)
#pragma unroll
            for (int m_idx = 0; m_idx < M_TILES; ++m_idx)
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[o][h][m_idx][j] = 0.f;
    ((bits == B ? (down_prefill_u_kloop<B, OBI, M_TILES, CB>(L, c, p, nr, act_off, multi, ob_idx, ring, full, empty, acc),
                   0)
                : 0),
     ...);
    down_prefill_u_epilogue<OBI, M_TILES>(L, c, rc, p, nr, ob_idx, ring, acc);
}

template <int SET, int OBI, int CB = 0>
__global__ void __launch_bounds__(TC_THREADS, 2) smoe_prefill_u_down_band(const __grid_constant__ MoeLayer L,
                                                                          const __grid_constant__ MoeCall c,
                                                                          int ob_lo) {
    extern __shared__ __align__(128) unsigned char smem[];
    __shared__ __align__(8) uint64_t full[TC_DN_PAIR_PIPE];
    __shared__ __align__(8) uint64_t empty[TC_DN_PAIR_PIPE];
    const int ob_idx = ob_lo + static_cast<int>(blockIdx.x);
    const int rc = static_cast<int>(blockIdx.y);

    if (rc >= __ldcg(c.rt + PRT_RC)) return;
    const int nr = __ldcg(c.rt + PRT_N + rc);
    if (nr <= 0) return;
    const int p = __ldcg(c.rt + PRT_P + rc);
    const int act_off = __ldcg(c.rt + PRT_ACT_OFF + rc);
    const int multi = __ldcg(c.rt + PRT_MULTI + rc);
    if (threadIdx.x == 0) {
        for (int s = 0; s < TC_DN_PAIR_PIPE; ++s) {
            mbar_init(&full[s], 1);
            mbar_init(&empty[s], WARPS);
        }
        mbar_fence_init();
    }
    __syncthreads();
    const int bits = kd_of(L, p);
    if (nr <= 16) {
        dispatch_down_prefill_u_m<OBI, 1, CB>(bits, Widths<SET>{}, L, c, rc, p, nr, act_off, multi, ob_idx, smem, full,
                                          empty);
    } else if (nr <= 32) {
        dispatch_down_prefill_u_m<OBI, 2, CB>(bits, Widths<SET>{}, L, c, rc, p, nr, act_off, multi, ob_idx, smem, full,
                                          empty);
    } else if (nr <= 48) {
        dispatch_down_prefill_u_m<OBI, 3, CB>(bits, Widths<SET>{}, L, c, rc, p, nr, act_off, multi, ob_idx, smem, full,
                                          empty);
    } else {
        dispatch_down_prefill_u_m<OBI, 4, CB>(bits, Widths<SET>{}, L, c, rc, p, nr, act_off, multi, ob_idx, smem, full,
                                          empty);
    }
}

// 2D-tiled streaming `y_acc_ob -> out` finalize (zero integer divides, 128-bit `ld.cs.v4.f32` + `uint4` BF16 writes).
__global__ void __launch_bounds__(256) smoe_prefill_finalize_bf16_kernel(
    const float* __restrict__ y_acc_ob,
    const uint8_t* __restrict__ pad,
    __nv_bfloat16* __restrict__ out,
    int out_stride,
    int rows,
    int H,
    int obi,
    int ob_lo) {
    const int ob_idx = ob_lo + static_cast<int>(blockIdx.x);
    const int r = static_cast<int>(blockIdx.y) * 8 + static_cast<int>(threadIdx.x >> 5);
    if (r >= rows) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int ob_w = obi * 128;
    const float* src_row = y_acc_ob + (static_cast<size_t>(ob_idx) * rows + r) * ob_w;
    __nv_bfloat16* dst_row = out + static_cast<size_t>(r) * out_stride + ob_idx * ob_w;
    const bool is_pad = (pad != nullptr && pad[r] != 0);

    // `obi == 2` -> `ob_w = 256` floats = 32 lanes x 8 floats (128-bit uint4 BF16 store when 16B aligned).
    // `obi == 1` -> `ob_w = 128` floats = 32 lanes x 4 floats (64-bit uint2 BF16 store).
    if (obi == 2 && (reinterpret_cast<uintptr_t>(dst_row) & 15) == 0) {
        uint4 packed = make_uint4(0u, 0u, 0u, 0u);
        if (!is_pad) {
            float4 y0, y1;
            const float4* sp = reinterpret_cast<const float4*>(src_row) + lane * 2;
            asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                         : "=f"(y0.x), "=f"(y0.y), "=f"(y0.z), "=f"(y0.w)
                         : "l"(sp));
            asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                         : "=f"(y1.x), "=f"(y1.y), "=f"(y1.z), "=f"(y1.w)
                         : "l"(sp + 1));
            const uint2 p0 = pack_bf4(y0.x, y0.y, y0.z, y0.w);
            const uint2 p1 = pack_bf4(y1.x, y1.y, y1.z, y1.w);
            packed = make_uint4(p0.x, p0.y, p1.x, p1.y);
        }
        reinterpret_cast<uint4*>(dst_row)[lane] = packed;
    } else {
        for (int o = 0; o < obi; ++o) {
            uint2 packed = make_uint2(0u, 0u);
            if (!is_pad) {
                float4 y;
                const float4* sp = reinterpret_cast<const float4*>(src_row + o * 128) + lane;
                asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                             : "=f"(y.x), "=f"(y.y), "=f"(y.z), "=f"(y.w)
                             : "l"(sp));
                packed = pack_bf4(y.x, y.y, y.z, y.w);
            }
            reinterpret_cast<uint2*>(dst_row + o * 128)[lane] = packed;
        }
    }
}

// Launch dispatch tables for decode & prefill WidthSets & OBI in {1, 2, 4} & CB in {0, 1}
template <int SET, int CB = 0>
cudaError_t launch_decode_gu_set(const MoeLayer& L, const MoeCall& c, int slots, int k_max, cudaStream_t s) {
    const int smem = gu_smem_bytes_decode(k_max);
    return launch_pdl(smoe_decode_gu<SET, CB>, dim3(slots * (L.I / 128)), dim3(THREADS), smem, s, L, c);
}

template <int SET, int OBI, int CB = 0>
cudaError_t launch_decode_down_set_obi(const MoeLayer& L, const MoeCall& c, int slots, int k_max, cudaStream_t s) {
    const int smem = dn_smem_bytes_decode(k_max, OBI);
    // Always full grid (`LOOP=1`) — NO `LOOP=2` moe-tail!
    return launch_pdl(smoe_decode_down<SET, OBI, CB>, dim3(slots * (L.H / (128 * OBI))), dim3(THREADS), smem, s, L, c);
}

template <int SET, int CB = 0>
cudaError_t launch_decode_down_set(const MoeLayer& L, const MoeCall& c, int slots, int k_max, int obi, cudaStream_t s) {
    if (obi == 4) return launch_decode_down_set_obi<SET, 4, CB>(L, c, slots, k_max, s);
    if (obi == 2) return launch_decode_down_set_obi<SET, 2, CB>(L, c, slots, k_max, s);
    return launch_decode_down_set_obi<SET, 1, CB>(L, c, slots, k_max, s);
}

template <int SET, int CB = 0>
cudaError_t launch_prefill_gu_set(const MoeLayer& L, const MoeCall& c, int rc_lo, int batch_runs, int k_max,
                                  int hs_rx, int only_le48, cudaStream_t s) {
    const int smem = gu_smem_bytes_prefill(k_max);
    return launch_pdl(smoe_prefill_gu<SET, CB>, dim3(L.I / 128, batch_runs), dim3(THREADS), smem, s, L, c, rc_lo, hs_rx,
                      only_le48);
}

template <int SET, int OBI, int CB = 0>
cudaError_t launch_prefill_down_set_obi(const MoeLayer& L, const MoeCall& c, int rc_lo, int batch_runs, int k_max,
                                        int slot_rx, int only_le48, cudaStream_t s) {
    const int smem = dn_smem_bytes_prefill(k_max, OBI);
    if (only_le48 == 1) {
        return launch_pdl(smoe_prefill_down<SET, OBI, CB>, dim3(batch_runs, L.H / (128 * OBI)), dim3(THREADS), smem, s,
                          L, c, rc_lo, slot_rx, only_le48);
    }
    smoe_prefill_down<SET, OBI, CB><<<dim3(batch_runs, L.H / (128 * OBI)), dim3(THREADS), smem, s>>>(
        L, c, rc_lo, slot_rx, only_le48);
    return cudaGetLastError();
}

template <int SET, int CB = 0>
cudaError_t launch_prefill_tc_gu_set(const MoeLayer& L, const MoeCall& c, int rc_lo, int batch_runs, int max_n64,
                                     int k_max, cudaStream_t s) {
    if (rc_lo < max_n64) {
        const int smem = gu_tc_smem_bytes(k_max);
        cudaError_t err = launch_pdl(smoe_prefill_tc_gu<SET, CB>, dim3(L.I / 128, batch_runs), dim3(TC_THREADS), smem,
                                     s, L, c, rc_lo);
        if (err != cudaSuccess) return err;
        return launch_prefill_gu_set<SET, CB>(L, c, rc_lo, batch_runs, k_max, TC_RX, 1, s);
    }
    return launch_prefill_gu_set<SET, CB>(L, c, rc_lo, batch_runs, k_max, TC_RX, 0, s);
}

template <int SET, int OBI, int CB = 0>
cudaError_t launch_prefill_tc_down_set_obi(const MoeLayer& L, const MoeCall& c, int rc_lo, int batch_runs, int max_n64,
                                           int k_max, cudaStream_t s) {
    if (rc_lo < max_n64) {
        const int smem = dn_tc_smem_bytes(k_max, OBI);
        smoe_prefill_tc_down<SET, OBI, CB><<<dim3(batch_runs, L.H / (128 * OBI)), dim3(TC_THREADS), smem, s>>>(
            L, c, rc_lo);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        return launch_prefill_down_set_obi<SET, OBI, CB>(L, c, rc_lo, batch_runs, k_max, TC_RX, 1, s);
    }
    return launch_prefill_down_set_obi<SET, OBI, CB>(L, c, rc_lo, batch_runs, k_max, TC_RX, 2, s);
}

template <int SET, int CB = 0>
cudaError_t launch_prefill_tc_down_set(const MoeLayer& L, const MoeCall& c, int rc_lo, int batch_runs, int max_n64,
                                       int k_max, int obi, cudaStream_t s) {
    if (obi == 2) return launch_prefill_tc_down_set_obi<SET, 2, CB>(L, c, rc_lo, batch_runs, max_n64, k_max, s);
    return launch_prefill_tc_down_set_obi<SET, 1, CB>(L, c, rc_lo, batch_runs, max_n64, k_max, s);
}

template <int SET, int OBI, int CB = 0>
cudaError_t launch_prefill_hybrid_down_band_set_obi(const MoeLayer& L, const MoeCall& c, int ob_lo, int band_obs,
                                                    int max_runs, int max_n64, int k_max, cudaStream_t s) {
    const int smem_dn = dn_smem_bytes_prefill(k_max, OBI);
    if (max_n64 > 0) {
        const int smem_tc = dn_tc_smem_bytes(k_max, OBI);
        smoe_prefill_tc_down_band<SET, OBI, CB><<<dim3(band_obs, max_n64), dim3(TC_THREADS), smem_tc, s>>>(L, c, ob_lo);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return err;
        return launch_pdl(smoe_prefill_down_band<SET, OBI, CB>, dim3(band_obs, max_runs), dim3(THREADS), smem_dn, s, L,
                          c, ob_lo, TC_RX, 1);
    }
    smoe_prefill_down_band<SET, OBI, CB><<<dim3(band_obs, max_runs), dim3(THREADS), smem_dn, s>>>(
        L, c, ob_lo, TC_RX, 0);
    return cudaGetLastError();
}

template <int SET, int CB = 0>
cudaError_t launch_prefill_hybrid_down_band_set(const MoeLayer& L, const MoeCall& c, int ob_lo, int band_obs,
                                                int max_runs, int max_n64, int k_max, int obi, cudaStream_t s) {
    if (obi == 2) {
        return launch_prefill_hybrid_down_band_set_obi<SET, 2, CB>(L, c, ob_lo, band_obs, max_runs, max_n64, k_max, s);
    }
    return launch_prefill_hybrid_down_band_set_obi<SET, 1, CB>(L, c, ob_lo, band_obs, max_runs, max_n64, k_max, s);
}

template <int SET, int CB = 0>
cudaError_t launch_prefill_u_gu_set(const MoeLayer& L, const MoeCall& c, int rc_lo, int batch_runs, int k_max,
                                    cudaStream_t s) {
    const int smem = gu_tc_smem_bytes(k_max);
    return launch_pdl(smoe_prefill_u_gu<SET, CB>, dim3(L.I / 128, batch_runs), dim3(TC_THREADS), smem, s, L, c, rc_lo);
}

template <int SET, int OBI, int CB = 0>
cudaError_t launch_prefill_u_down_band_set_obi(const MoeLayer& L, const MoeCall& c, int ob_lo, int band_obs,
                                               int max_runs, int k_max, cudaStream_t s) {
    const int smem = dn_tc_smem_bytes(k_max, OBI);
    smoe_prefill_u_down_band<SET, OBI, CB><<<dim3(band_obs, max_runs), dim3(TC_THREADS), smem, s>>>(L, c, ob_lo);
    return cudaGetLastError();
}

template <int SET, int CB = 0>
cudaError_t launch_prefill_u_down_band_set(const MoeLayer& L, const MoeCall& c, int ob_lo, int band_obs, int max_runs,
                                           int k_max, int obi, cudaStream_t s) {
    if (obi == 2) return launch_prefill_u_down_band_set_obi<SET, 2, CB>(L, c, ob_lo, band_obs, max_runs, k_max, s);
    return launch_prefill_u_down_band_set_obi<SET, 1, CB>(L, c, ob_lo, band_obs, max_runs, k_max, s);
}

template <int SET, int CB = 0>
void init_moe_set_attrs() {
    constexpr int K_MAX = (SET == 0) ? 2 : (SET == 1 ? 4 : (SET == 2 ? 5 : 6));
    auto set_max_smem = [](const void* fn, int bytes) {
        (void)cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        if (bytes > 48 * 1024) {
            (void)cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
        }
    };
    set_max_smem(reinterpret_cast<const void*>(smoe_decode_gu<SET, CB>), gu_smem_bytes_decode(K_MAX));
    set_max_smem(reinterpret_cast<const void*>(smoe_decode_down<SET, 1, CB>), dn_smem_bytes_decode(K_MAX, 1));
    set_max_smem(reinterpret_cast<const void*>(smoe_decode_down<SET, 2, CB>), dn_smem_bytes_decode(K_MAX, 2));
    set_max_smem(reinterpret_cast<const void*>(smoe_decode_down<SET, 4, CB>), dn_smem_bytes_decode(K_MAX, 4));
    set_max_smem(reinterpret_cast<const void*>(smoe_prefill_gu<SET, CB>), gu_smem_bytes_prefill(K_MAX));
    set_max_smem(reinterpret_cast<const void*>(smoe_prefill_down<SET, 1, CB>), dn_smem_bytes_prefill(K_MAX, 1));
    set_max_smem(reinterpret_cast<const void*>(smoe_prefill_down<SET, 2, CB>), dn_smem_bytes_prefill(K_MAX, 2));
    set_max_smem(reinterpret_cast<const void*>(smoe_prefill_down_band<SET, 1, CB>), dn_smem_bytes_prefill(K_MAX, 1));
    set_max_smem(reinterpret_cast<const void*>(smoe_prefill_down_band<SET, 2, CB>), dn_smem_bytes_prefill(K_MAX, 2));
    set_max_smem(reinterpret_cast<const void*>(smoe_prefill_tc_gu<SET, CB>), gu_tc_smem_bytes(K_MAX));
    set_max_smem(reinterpret_cast<const void*>(smoe_prefill_tc_down<SET, 1, CB>), dn_tc_smem_bytes(K_MAX, 1));
    set_max_smem(reinterpret_cast<const void*>(smoe_prefill_tc_down<SET, 2, CB>), dn_tc_smem_bytes(K_MAX, 2));
    set_max_smem(reinterpret_cast<const void*>(smoe_prefill_tc_down_band<SET, 1, CB>), dn_tc_smem_bytes(K_MAX, 1));
    set_max_smem(reinterpret_cast<const void*>(smoe_prefill_tc_down_band<SET, 2, CB>), dn_tc_smem_bytes(K_MAX, 2));
    set_max_smem(reinterpret_cast<const void*>(smoe_prefill_u_gu<SET, CB>), gu_tc_smem_bytes(K_MAX));
    set_max_smem(reinterpret_cast<const void*>(smoe_prefill_u_down_band<SET, 1, CB>), dn_tc_smem_bytes(K_MAX, 1));
    set_max_smem(reinterpret_cast<const void*>(smoe_prefill_u_down_band<SET, 2, CB>), dn_tc_smem_bytes(K_MAX, 2));
}

template <int SET>
cudaError_t query_prefill_occ_set(int variant, int obi, int out_5[5]) {
    constexpr int K_MAX = (SET == 0) ? 2 : (SET == 1 ? 4 : (SET == 2 ? 5 : 6));
    const void* fn = nullptr;
    int smem = 0;
    int block_threads = THREADS;
    if (variant == 0) {
        fn = reinterpret_cast<const void*>(smoe_prefill_gu<SET>);
        smem = gu_smem_bytes_prefill(K_MAX);
    } else if (variant == 1) {
        fn = (obi == 2) ? reinterpret_cast<const void*>(smoe_prefill_down<SET, 2>)
                        : reinterpret_cast<const void*>(smoe_prefill_down<SET, 1>);
        smem = dn_smem_bytes_prefill(K_MAX, (obi == 2) ? 2 : 1);
    } else if (variant == 2) {
        fn = (obi == 2) ? reinterpret_cast<const void*>(smoe_prefill_down_band<SET, 2>)
                        : reinterpret_cast<const void*>(smoe_prefill_down_band<SET, 1>);
        smem = dn_smem_bytes_prefill(K_MAX, (obi == 2) ? 2 : 1);
    } else if (variant == 3) {
        fn = (obi == 2) ? reinterpret_cast<const void*>(smoe_prefill_tc_down<SET, 2>)
                        : reinterpret_cast<const void*>(smoe_prefill_tc_down<SET, 1>);
        smem = dn_tc_smem_bytes(K_MAX, (obi == 2) ? 2 : 1);
        block_threads = TC_THREADS;
    } else if (variant == 4) {
        fn = (obi == 2) ? reinterpret_cast<const void*>(smoe_prefill_tc_down_band<SET, 2>)
                        : reinterpret_cast<const void*>(smoe_prefill_tc_down_band<SET, 1>);
        smem = dn_tc_smem_bytes(K_MAX, (obi == 2) ? 2 : 1);
        block_threads = TC_THREADS;
    } else if (variant == 5) {
        fn = reinterpret_cast<const void*>(smoe_prefill_u_gu<SET>);
        smem = gu_tc_smem_bytes(K_MAX);
        block_threads = TC_THREADS;
    } else if (variant == 6) {
        fn = (obi == 2) ? reinterpret_cast<const void*>(smoe_prefill_u_down_band<SET, 2>)
                        : reinterpret_cast<const void*>(smoe_prefill_u_down_band<SET, 1>);
        smem = dn_tc_smem_bytes(K_MAX, (obi == 2) ? 2 : 1);
        block_threads = TC_THREADS;
    } else {
        return cudaErrorInvalidValue;
    }
    cudaFuncAttributes attr{};
    cudaError_t err = cudaFuncGetAttributes(&attr, fn);
    if (err != cudaSuccess) return err;
    int active = 0;
    err = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, fn, block_threads, static_cast<size_t>(smem));
    if (err != cudaSuccess) return err;
    out_5[0] = attr.numRegs;
    out_5[1] = static_cast<int>(attr.localSizeBytes);
    out_5[2] = static_cast<int>(attr.sharedSizeBytes);
    out_5[3] = smem;
    out_5[4] = active;
    return cudaSuccess;
}

template <int SET, int CB = 0>
cudaError_t launch_prefill_down_set(const MoeLayer& L, const MoeCall& c, int rc_lo, int batch_runs, int k_max, int obi,
                                    cudaStream_t s) {
    if (obi == 2) return launch_prefill_down_set_obi<SET, 2, CB>(L, c, rc_lo, batch_runs, k_max, PREFILL_RX, 0, s);
    return launch_prefill_down_set_obi<SET, 1, CB>(L, c, rc_lo, batch_runs, k_max, PREFILL_RX, 0, s);
}

}  // namespace

extern "C" {

struct MoeBankDesc {
    uint64_t w13_trellis;
    uint64_t w2_trellis;
    uint64_t off1;
    uint64_t off3;
    uint64_t off2;
    uint64_t k_gu;
    uint64_t k_d;
    uint64_t gu_suh;
    uint64_t gu_svh;
    uint64_t d_suh;
    uint64_t d_svh;
    int32_t num_experts;
    int32_t hidden;
    int32_t inter_local;
    int32_t has_shared_slot;  // 1 = slot num_experts lives in bank arrays
    uint32_t k_gu_mask;       // optional bitmask of K values (0 => all 2..6)
    uint32_t k_d_mask;        // optional bitmask of K values (0 => all 2..6)
    int32_t codebook;         // 0 = Mul1, 1 = Mcg
};

struct MoeScratchDesc {
    uint64_t hs;   // fp16 [max(MAX_DECODE_SLOTS, MAX_PREFILL_SLOTS) * H * 2]
    uint64_t act;  // fp16 [max(MAX_DECODE_SLOTS * I * DECODE_RX, MAX_PREFILL_SLOTS * I)]
    uint64_t ys;   // fp32 [max(MAX_DECODE_SLOTS, MAX_PREFILL_YACC_ROWS) * H]
    uint64_t rt;   // int32 [PRT_PREFILL_LEN]
    uint64_t ctr;  // int32 [MAX_DECODE_SLOTS * (H / 128)], zero-initialized, self-resetting
};

void dsv4_exl3_moe_init_kernels() {
    init_moe_set_attrs<0, 0>();
    init_moe_set_attrs<1, 0>();
    init_moe_set_attrs<2, 0>();
    init_moe_set_attrs<3, 0>();
    init_moe_set_attrs<0, 1>();
    (void)cudaGetLastError();
}

int dsv4_exl3_moe_prefill_query_occupancy(int set_idx, int variant, int obi, int* out_5) {
    if (!out_5 || set_idx < 0 || set_idx > 3 || (obi != 1 && obi != 2)) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    dsv4_exl3_moe_init_kernels();
    cudaError_t err = cudaErrorInvalidValue;
    switch (set_idx) {
        case 0: err = query_prefill_occ_set<0>(variant, obi, out_5); break;
        case 1: err = query_prefill_occ_set<1>(variant, obi, out_5); break;
        case 2: err = query_prefill_occ_set<2>(variant, obi, out_5); break;
        default: err = query_prefill_occ_set<3>(variant, obi, out_5); break;
    }
    return static_cast<int>(err);
}

void dsv4_exl3_moe_scratch_elems(int hidden, int inter_local, size_t* out_hs_f16, size_t* out_act_f16,
                                size_t* out_ys_f32, size_t* out_rt_i32, size_t* out_ctr_i32) {
    const size_t hs_legacy_slots = static_cast<size_t>(PREFILL_HS_BATCH) * static_cast<size_t>(PREFILL_RX);
    const size_t hs_tc_slots = static_cast<size_t>(TC_HS_BATCH) * static_cast<size_t>(TC_RX);
    const size_t hs_pre_slots = hs_tc_slots > hs_legacy_slots ? hs_tc_slots : hs_legacy_slots;
    const size_t hs_slots = MAX_DECODE_SLOTS > hs_pre_slots ? MAX_DECODE_SLOTS : hs_pre_slots;
    *out_hs_f16 = hs_slots * static_cast<size_t>(hidden) * 2;
    const size_t act_dec = static_cast<size_t>(MAX_DECODE_SLOTS) * static_cast<size_t>(inter_local) * DECODE_RX;
    const size_t act_pre = static_cast<size_t>(MAX_PREFILL_SLOTS) * static_cast<size_t>(inter_local);
    *out_act_f16 = act_dec > act_pre ? act_dec : act_pre;
    const size_t ys_rows = MAX_DECODE_SLOTS > MAX_PREFILL_YACC_ROWS ? MAX_DECODE_SLOTS : MAX_PREFILL_YACC_ROWS;
    *out_ys_f32 = ys_rows * static_cast<size_t>(hidden);
    *out_rt_i32 = static_cast<size_t>(PRT_PREFILL_LEN);
    *out_ctr_i32 = static_cast<size_t>(MAX_DECODE_SLOTS) * static_cast<size_t>(hidden / 128);
}

int dsv4_exl3_moe_prep_launch(
    uint64_t x_bf16,
    int x_stride,
    uint64_t ids_i32,
    int ids_stride,
    uint64_t w_f32,
    int w_stride,
    uint64_t perm_i64,
    uint64_t pad_u8,
    int rows,
    int hidden,
    int topk,
    int num_experts,
    int union_top5,
    uint64_t x16_out,
    uint64_t sel_i32_out,
    uint64_t rw16_out,
    uint64_t stream) {
    if (rows <= 0 || hidden <= 0 || topk <= 0 || topk > 256 || num_experts <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    moe_prep_standalone_kernel<<<rows, 256, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        reinterpret_cast<const __nv_bfloat16*>(x_bf16), x_stride, reinterpret_cast<const int32_t*>(ids_i32),
        ids_stride, reinterpret_cast<const float*>(w_f32), w_stride, reinterpret_cast<const int64_t*>(perm_i64),
        reinterpret_cast<const uint8_t*>(pad_u8), rows, hidden, topk, num_experts, union_top5,
        reinterpret_cast<half*>(x16_out), reinterpret_cast<int32_t*>(sel_i32_out), reinterpret_cast<half*>(rw16_out));
    return static_cast<int>(cudaGetLastError());
}

static int moe_grouped_pipe_run_impl(
    const MoeBankDesc* bank,
    const MoeScratchDesc* scratch,
    uint64_t x_bf16,
    int x_stride,
    uint64_t ids_i32,
    int ids_stride,
    uint64_t weights_f32,
    int w_stride,
    uint64_t perm_i64,
    uint64_t pad_u8,
    uint64_t out_bf16,
    int out_stride,
    int rows,
    int topk,
    float swiglu_limit,
    int wide_down_tile,
    int union_top5,
    int prefill_mode,
    int decode_stage,
    uint64_t shared_ws_ptr,
    size_t shared_ws_bytes,
    uint64_t cublas_handle,
    uint64_t stream,
    uint64_t add_in_bf16 = 0) {
    if (rows <= 0 || topk <= 0 || bank->num_experts <= 0 || bank->num_experts > MAX_EXPERTS ||
        (bank->hidden % 128) != 0 || (bank->inter_local % 128) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    if ((x_bf16 % 8) != 0 || (out_bf16 % 8) != 0 || (x_stride % 4) != 0 || (out_stride % 4) != 0 ||
        (bank->w13_trellis % 16) != 0 || (bank->w2_trellis % 16) != 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    const int shared = (bank->has_shared_slot != 0) ? 1 : 0;

    MoeLayer L{};
    L.w13 = reinterpret_cast<const unsigned char*>(bank->w13_trellis);
    L.w2 = reinterpret_cast<const unsigned char*>(bank->w2_trellis);
    L.off1 = reinterpret_cast<const int64_t*>(bank->off1);
    L.off3 = reinterpret_cast<const int64_t*>(bank->off3);
    L.off2 = reinterpret_cast<const int64_t*>(bank->off2);
    L.kgu = reinterpret_cast<const int*>(bank->k_gu);
    L.kd = reinterpret_cast<const int*>(bank->k_d);
    L.gu_suh = reinterpret_cast<const half*>(bank->gu_suh);
    L.gu_svh = reinterpret_cast<const half*>(bank->gu_svh);
    L.d_suh = reinterpret_cast<const half*>(bank->d_suh);
    L.d_svh = reinterpret_cast<const half*>(bank->d_svh);
    L.E = bank->num_experts;
    L.H = bank->hidden;
    L.I = bank->inter_local;
    L.sh = shared;

    const int kp = topk + shared;
    cudaStream_t s = reinterpret_cast<cudaStream_t>(stream);
    const int codebook = bank->codebook;
    if (codebook != 0 && codebook != 1) {
        return static_cast<int>(cudaErrorInvalidValue);
    }
    int gu_set = width_set_for(bank->k_gu_mask);
    int d_set = width_set_for(bank->k_d_mask);
    if (codebook == 1) {
        if ((bank->k_gu_mask != 0u && (bank->k_gu_mask & ~mask_of(Widths<0>{})) != 0u) ||
            (bank->k_d_mask != 0u && (bank->k_d_mask & ~mask_of(Widths<0>{})) != 0u)) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        gu_set = 0;
        d_set = 0;
    }
    const int k_max_gu = (gu_set == 0) ? 2 : (gu_set == 1 ? 4 : (gu_set == 2 ? 5 : 6));
    const int k_max_d = (d_set == 0) ? 2 : (d_set == 1 ? 4 : (d_set == 2 ? 5 : 6));

    // Decode path: PDL + per-run release counters (`moe_pipe`) + WidthSets + LOOP=1 full-grid epilogue.
    if (rows * kp <= MAX_DECODE_SLOTS) {
        MoeCall c{};
        c.x = reinterpret_cast<const __nv_bfloat16*>(x_bf16);
        c.x_stride = x_stride;
        c.ids = reinterpret_cast<const int32_t*>(ids_i32);
        c.ids_stride = ids_stride;
        c.w = reinterpret_cast<const float*>(weights_f32);
        c.w_stride = w_stride;
        c.perm = reinterpret_cast<const int64_t*>(perm_i64);
        c.pad = reinterpret_cast<const uint8_t*>(pad_u8);
        c.out = reinterpret_cast<__nv_bfloat16*>(out_bf16);
        c.add_in = reinterpret_cast<const __nv_bfloat16*>(add_in_bf16);
        c.out_stride = out_stride;
        c.m = rows;
        c.top_k = topk;
        c.shared = shared;
        c.union_top5 = union_top5;
        c.limit = swiglu_limit;
        c.hs = reinterpret_cast<half*>(scratch->hs);
        c.act = reinterpret_cast<half*>(scratch->act);
        c.ys = reinterpret_cast<float*>(scratch->ys);
        c.rt = reinterpret_cast<int*>(scratch->rt);
        c.ctr = reinterpret_cast<int*>(scratch->ctr);

        const int slots = rows * kp;
        if (decode_stage != 2) {
            const int rot_tasks = slots * (L.H / 128);
            const int rot_worker_blocks = std::max(1, std::min((rot_tasks + ROT_WARPS - 1) / ROT_WARPS, 64));
            const int rot_blocks = rot_worker_blocks + 1;
            cudaError_t err = cudaSuccess;
            if (decode_stage == 1) {
                smoe_decode_rot<<<dim3(rot_blocks), dim3(ROT_WARPS * 32), 0, s>>>(L, c);
                err = cudaGetLastError();
            } else {
                err = launch_pdl(smoe_decode_rot, dim3(rot_blocks), dim3(ROT_WARPS * 32), 0, s, L, c);
            }
            if (err != cudaSuccess) return static_cast<int>(err);
            if (decode_stage == 1) return static_cast<int>(cudaSuccess);
        }

        cudaError_t err = cudaSuccess;
        if (codebook == 1) {
            err = launch_decode_gu_set<0, 1>(L, c, slots, k_max_gu, s);
        } else {
            switch (gu_set) {
                case 0: err = launch_decode_gu_set<0, 0>(L, c, slots, k_max_gu, s); break;
                case 1: err = launch_decode_gu_set<1, 0>(L, c, slots, k_max_gu, s); break;
                case 2: err = launch_decode_gu_set<2, 0>(L, c, slots, k_max_gu, s); break;
                default: err = launch_decode_gu_set<3, 0>(L, c, slots, k_max_gu, s); break;
            }
        }
        if (err != cudaSuccess) return static_cast<int>(err);

        int obi = 1;
        if (wide_down_tile && (L.H % 512) == 0) {
            obi = 4;
        } else if ((L.H % 256) == 0) {
            obi = 2;
        }
        if (codebook == 1) {
            err = launch_decode_down_set<0, 1>(L, c, slots, k_max_d, obi, s);
        } else {
            switch (d_set) {
                case 0: err = launch_decode_down_set<0, 0>(L, c, slots, k_max_d, obi, s); break;
                case 1: err = launch_decode_down_set<1, 0>(L, c, slots, k_max_d, obi, s); break;
                case 2: err = launch_decode_down_set<2, 0>(L, c, slots, k_max_d, obi, s); break;
                default: err = launch_decode_down_set<3, 0>(L, c, slots, k_max_d, obi, s); break;
            }
        }
        return static_cast<int>(err);
    }

    // Prefill path: up to `MAX_PREFILL_YACC_ROWS` (4096) & `MAX_PREFILL_SLOTS` (24576) per single pass!
    // Verify `shared_ws_bytes` can actually host `run_shared_expert_prefill_cublas` (`m_chunk >= 33`)
    // BEFORE raising `chunk_rows` via `eff_kp = topk`, so small-workspace callers fall back safely
    // to `eff_kp = topk + shared` and never exceed `MAX_PREFILL_SLOTS` on `scratch->act`.
    const bool try_cublas_shared = (shared != 0 && cublas_handle != 0 && shared_ws_ptr != 0 &&
                                    shared_ws_bytes >= shared_expert_cublas_ws_bytes(L.H, L.I, 33));
    const int eff_kp = try_cublas_shared ? topk : kp;
    const int chunk_rows = std::max(1, std::min(MAX_PREFILL_YACC_ROWS, MAX_PREFILL_SLOTS / eff_kp));
    const int obi = ((L.H % 256) == 0) ? 2 : 1;

    for (int r0 = 0; r0 < rows; r0 += chunk_rows) {
        const int mc = std::min(rows - r0, chunk_rows);
        const __nv_bfloat16* x_cur = reinterpret_cast<const __nv_bfloat16*>(x_bf16) + static_cast<size_t>(r0) * x_stride;
        const uint8_t* pad_cur = pad_u8 ? (reinterpret_cast<const uint8_t*>(pad_u8) + r0) : nullptr;
        float* y_acc = reinterpret_cast<float*>(scratch->ys);

        const int eff_prefill_mode = (prefill_mode == MOE_PREFILL_AUTO) ? env_moe_prefill_mode() : prefill_mode;
        const bool use_w6p2 = (eff_prefill_mode == MOE_PREFILL_UNIFIED_TMA);
        const bool use_xrot_ca =
            (use_w6p2 || eff_prefill_mode == MOE_PREFILL_TC_XROT_CA || eff_prefill_mode == MOE_PREFILL_HYBRID_2BAND_CA);
        const bool use_banded_down =
            (use_w6p2 || eff_prefill_mode == MOE_PREFILL_HYBRID_2BAND ||
             eff_prefill_mode == MOE_PREFILL_HYBRID_2BAND_CA);

        bool shared_done = false;
        if (try_cublas_shared && mc > 32) {
            cudaError_t sh_err = cudaSuccess;
            shared_done = run_shared_expert_prefill_cublas(
                L, x_cur, x_stride, pad_cur, y_acc, mc, obi, swiglu_limit,
                reinterpret_cast<unsigned char*>(shared_ws_ptr), shared_ws_bytes,
                reinterpret_cast<cublasHandle_t>(cublas_handle), codebook, s, &sh_err);
            if (sh_err != cudaSuccess) return static_cast<int>(sh_err);
        }
        if (!shared_done && !use_banded_down) {
            cudaError_t err = cudaMemsetAsync(y_acc, 0, static_cast<size_t>(mc) * L.H * sizeof(float), s);
            if (err != cudaSuccess) return static_cast<int>(err);
        }

        const int routed_shared = (shared != 0 && !shared_done) ? 1 : 0;
        const int chunk_slots = mc * (topk + routed_shared);
        if (chunk_slots > MAX_PREFILL_SLOTS) return static_cast<int>(cudaErrorMemoryAllocation);
        MoeCall c{};
        c.x = x_cur;
        c.x_stride = x_stride;
        c.ids = reinterpret_cast<const int32_t*>(ids_i32) + static_cast<size_t>(r0) * ids_stride;
        c.ids_stride = ids_stride;
        c.w = reinterpret_cast<const float*>(weights_f32) + static_cast<size_t>(r0) * w_stride;
        c.w_stride = w_stride;
        c.perm = reinterpret_cast<const int64_t*>(perm_i64);
        c.pad = pad_cur;
        c.out = reinterpret_cast<__nv_bfloat16*>(out_bf16) + static_cast<size_t>(r0) * out_stride;
        c.out_stride = out_stride;
        c.m = mc;
        c.top_k = topk;
        c.shared = routed_shared;
        c.union_top5 = 0;  // ua2 only applies to decode <= 8 rows
        c.limit = swiglu_limit;
        c.hs = reinterpret_cast<half*>(scratch->hs);
        c.act = reinterpret_cast<half*>(scratch->act);
        c.ys = y_acc;
        c.rt = reinterpret_cast<int*>(scratch->rt);
        c.ctr = reinterpret_cast<int*>(scratch->ctr);

        cudaError_t err = cudaSuccess;
        if (eff_prefill_mode != MOE_PREFILL_LEGACY) {
            err = launch_pdl(smoe_prefill_tc_group_kernel, dim3(1), dim3(256), 0, s, L, c);
            if (err != cudaSuccess) return static_cast<int>(err);

            const int max_runs = std::min(
                MAX_PREFILL_RUNS, std::min(chunk_slots, (L.E + routed_shared) + (chunk_slots - 1) / TC_RX));
            // Exact upper bound on `PRT_LAST64`: every run in buckets 0..1 costs >= 49/2 slots (`2*S/49`).
            const int max_n64 = (chunk_slots >= PREFILL_RX + 1)
                                    ? std::min(max_runs, (2 * chunk_slots) / (PREFILL_RX + 1))
                                    : 0;
            if (use_w6p2) {
                for (int rc_lo = 0; rc_lo < max_runs; rc_lo += TC_HS_BATCH) {
                    const int batch_runs = std::min(TC_HS_BATCH, max_runs - rc_lo);
                    // Every `xrot` PDL-overlaps the single unified `smoe_prefill_u_gu` kernel (zero drain barriers!).
                    err = launch_pdl(smoe_prefill_tc_xrot_kernel<true>, dim3(L.H / 128, batch_runs), dim3(256), 0, s,
                                     L, c, rc_lo);
                    if (err != cudaSuccess) return static_cast<int>(err);
                    if (codebook == 1) {
                        err = launch_prefill_u_gu_set<0, 1>(L, c, rc_lo, batch_runs, k_max_gu, s);
                    } else {
                        switch (gu_set) {
                            case 0: err = launch_prefill_u_gu_set<0, 0>(L, c, rc_lo, batch_runs, k_max_gu, s); break;
                            case 1: err = launch_prefill_u_gu_set<1, 0>(L, c, rc_lo, batch_runs, k_max_gu, s); break;
                            case 2: err = launch_prefill_u_gu_set<2, 0>(L, c, rc_lo, batch_runs, k_max_gu, s); break;
                            default: err = launch_prefill_u_gu_set<3, 0>(L, c, rc_lo, batch_runs, k_max_gu, s); break;
                        }
                    }
                    if (err != cudaSuccess) return static_cast<int>(err);
                }
            } else {
                for (int rc_lo = 0; rc_lo < max_runs; rc_lo += TC_HS_BATCH) {
                    const int batch_runs = std::min(TC_HS_BATCH, max_runs - rc_lo);
                    if (rc_lo == 0 || rc_lo - TC_HS_BATCH >= max_n64) {
                        if (use_xrot_ca) {
                            err = launch_pdl(smoe_prefill_tc_xrot_kernel<true>, dim3(L.H / 128, batch_runs), dim3(256),
                                             0, s, L, c, rc_lo);
                        } else {
                            err = launch_pdl(smoe_prefill_tc_xrot_kernel<false>, dim3(L.H / 128, batch_runs), dim3(256),
                                             0, s, L, c, rc_lo);
                        }
                    } else {
                        // Strict stream barrier before reusing `c.hs` after a dual `tc_gu` + `gu` batch.
                        if (use_xrot_ca) {
                            smoe_prefill_tc_xrot_kernel<true><<<dim3(L.H / 128, batch_runs), dim3(256), 0, s>>>(
                                L, c, rc_lo);
                        } else {
                            smoe_prefill_tc_xrot_kernel<false><<<dim3(L.H / 128, batch_runs), dim3(256), 0, s>>>(
                                L, c, rc_lo);
                        }
                        err = cudaGetLastError();
                    }
                    if (err != cudaSuccess) return static_cast<int>(err);

                    if (codebook == 1) {
                        err = launch_prefill_tc_gu_set<0, 1>(L, c, rc_lo, batch_runs, max_n64, k_max_gu, s);
                    } else {
                        switch (gu_set) {
                            case 0:
                                err = launch_prefill_tc_gu_set<0, 0>(L, c, rc_lo, batch_runs, max_n64, k_max_gu, s);
                                break;
                            case 1:
                                err = launch_prefill_tc_gu_set<1, 0>(L, c, rc_lo, batch_runs, max_n64, k_max_gu, s);
                                break;
                            case 2:
                                err = launch_prefill_tc_gu_set<2, 0>(L, c, rc_lo, batch_runs, max_n64, k_max_gu, s);
                                break;
                            default:
                                err = launch_prefill_tc_gu_set<3, 0>(L, c, rc_lo, batch_runs, max_n64, k_max_gu, s);
                                break;
                        }
                    }
                    if (err != cudaSuccess) return static_cast<int>(err);
                }
            }

            if (use_banded_down) {
                // Keep each `y_acc` band <= 21 MiB (< 24 MiB GB10 L2) across ALL `nr in [1..64]` runs,
                // finalizing each band to BF16 while 100% L2-hot!
                // M<=1024 -> 1 band, M=2048 -> 2 bands (20 MiB/band), M=4096 -> 4 bands (20 MiB/band).
                const int nob = L.H / (128 * obi);
                const int ob_w = obi * 128;
                const size_t ob_bytes = static_cast<size_t>(mc) * static_cast<size_t>(ob_w) * sizeof(float);
                constexpr size_t L2_BAND_CAP = 21u * 1024u * 1024u;
                const int max_obs = std::max(1, std::min(nob, static_cast<int>(L2_BAND_CAP / ob_bytes)));
                const int n_bands = (nob + max_obs - 1) / max_obs;
                const int band_obs = (nob + n_bands - 1) / n_bands;
                for (int ob_lo = 0; ob_lo < nob; ob_lo += band_obs) {
                    const int cur_obs = std::min(band_obs, nob - ob_lo);
                    if (!shared_done) {
                        err = cudaMemsetAsync(
                            y_acc + static_cast<size_t>(ob_lo) * mc * ob_w, 0,
                            static_cast<size_t>(cur_obs) * mc * ob_w * sizeof(float), s);
                        if (err != cudaSuccess) return static_cast<int>(err);
                    }
                    if (use_w6p2) {
                        if (codebook == 1) {
                            err = launch_prefill_u_down_band_set<0, 1>(L, c, ob_lo, cur_obs, max_runs, k_max_d, obi, s);
                        } else {
                            switch (d_set) {
                                case 0:
                                    err = launch_prefill_u_down_band_set<0, 0>(L, c, ob_lo, cur_obs, max_runs, k_max_d,
                                                                               obi, s);
                                    break;
                                case 1:
                                    err = launch_prefill_u_down_band_set<1, 0>(L, c, ob_lo, cur_obs, max_runs, k_max_d,
                                                                               obi, s);
                                    break;
                                case 2:
                                    err = launch_prefill_u_down_band_set<2, 0>(L, c, ob_lo, cur_obs, max_runs, k_max_d,
                                                                               obi, s);
                                    break;
                                default:
                                    err = launch_prefill_u_down_band_set<3, 0>(L, c, ob_lo, cur_obs, max_runs, k_max_d,
                                                                               obi, s);
                                    break;
                            }
                        }
                    } else {
                        if (codebook == 1) {
                            err = launch_prefill_hybrid_down_band_set<0, 1>(L, c, ob_lo, cur_obs, max_runs, max_n64,
                                                                            k_max_d, obi, s);
                        } else {
                            switch (d_set) {
                                case 0:
                                    err = launch_prefill_hybrid_down_band_set<0, 0>(L, c, ob_lo, cur_obs, max_runs,
                                                                                    max_n64, k_max_d, obi, s);
                                    break;
                                case 1:
                                    err = launch_prefill_hybrid_down_band_set<1, 0>(L, c, ob_lo, cur_obs, max_runs,
                                                                                    max_n64, k_max_d, obi, s);
                                    break;
                                case 2:
                                    err = launch_prefill_hybrid_down_band_set<2, 0>(L, c, ob_lo, cur_obs, max_runs,
                                                                                    max_n64, k_max_d, obi, s);
                                    break;
                                default:
                                    err = launch_prefill_hybrid_down_band_set<3, 0>(L, c, ob_lo, cur_obs, max_runs,
                                                                                    max_n64, k_max_d, obi, s);
                                    break;
                            }
                        }
                    }
                    if (err != cudaSuccess) return static_cast<int>(err);
                    const dim3 fin_grid(cur_obs, (mc + 7) / 8);
                    smoe_prefill_finalize_bf16_kernel<<<fin_grid, 256, 0, s>>>(y_acc, pad_cur, c.out, out_stride, mc,
                                                                               L.H, obi, ob_lo);
                    err = cudaGetLastError();
                    if (err != cudaSuccess) return static_cast<int>(err);
                }
            } else {
                for (int rc_lo = 0; rc_lo < max_runs; rc_lo += PREFILL_DOWN_BATCH) {
                    const int batch_runs = std::min(PREFILL_DOWN_BATCH, max_runs - rc_lo);
                    if (codebook == 1) {
                        err = launch_prefill_tc_down_set<0, 1>(L, c, rc_lo, batch_runs, max_n64, k_max_d, obi, s);
                    } else {
                        switch (d_set) {
                            case 0:
                                err = launch_prefill_tc_down_set<0, 0>(L, c, rc_lo, batch_runs, max_n64, k_max_d, obi,
                                                                       s);
                                break;
                            case 1:
                                err = launch_prefill_tc_down_set<1, 0>(L, c, rc_lo, batch_runs, max_n64, k_max_d, obi,
                                                                       s);
                                break;
                            case 2:
                                err = launch_prefill_tc_down_set<2, 0>(L, c, rc_lo, batch_runs, max_n64, k_max_d, obi,
                                                                       s);
                                break;
                            default:
                                err = launch_prefill_tc_down_set<3, 0>(L, c, rc_lo, batch_runs, max_n64, k_max_d, obi,
                                                                       s);
                                break;
                        }
                    }
                    if (err != cudaSuccess) return static_cast<int>(err);
                }
                const dim3 fin_grid(L.H / (obi * 128), (mc + 7) / 8);
                smoe_prefill_finalize_bf16_kernel<<<fin_grid, 256, 0, s>>>(y_acc, pad_cur, c.out, out_stride, mc, L.H,
                                                                           obi, 0);
                err = cudaGetLastError();
                if (err != cudaSuccess) return static_cast<int>(err);
            }
        } else {
            err = launch_pdl(smoe_prefill_group_kernel, dim3(1), dim3(256), 0, s, L, c);
            if (err != cudaSuccess) return static_cast<int>(err);

            const int max_runs = std::min(
                MAX_PREFILL_RUNS, std::min(chunk_slots, (L.E + routed_shared) + (chunk_slots - 1) / PREFILL_RX));
            for (int rc_lo = 0; rc_lo < max_runs; rc_lo += PREFILL_HS_BATCH) {
                const int batch_runs = std::min(PREFILL_HS_BATCH, max_runs - rc_lo);
                err = launch_pdl(smoe_prefill_xrot_kernel<false>, dim3(L.H / 128, batch_runs), dim3(256), 0, s, L, c,
                                 rc_lo);
                if (err != cudaSuccess) return static_cast<int>(err);

                if (codebook == 1) {
                    err = launch_prefill_gu_set<0, 1>(L, c, rc_lo, batch_runs, k_max_gu, PREFILL_RX, 0, s);
                } else {
                    switch (gu_set) {
                        case 0:
                            err = launch_prefill_gu_set<0, 0>(L, c, rc_lo, batch_runs, k_max_gu, PREFILL_RX, 0, s);
                            break;
                        case 1:
                            err = launch_prefill_gu_set<1, 0>(L, c, rc_lo, batch_runs, k_max_gu, PREFILL_RX, 0, s);
                            break;
                        case 2:
                            err = launch_prefill_gu_set<2, 0>(L, c, rc_lo, batch_runs, k_max_gu, PREFILL_RX, 0, s);
                            break;
                        default:
                            err = launch_prefill_gu_set<3, 0>(L, c, rc_lo, batch_runs, k_max_gu, PREFILL_RX, 0, s);
                            break;
                    }
                }
                if (err != cudaSuccess) return static_cast<int>(err);
            }

            for (int rc_lo = 0; rc_lo < max_runs; rc_lo += PREFILL_DOWN_BATCH) {
                const int batch_runs = std::min(PREFILL_DOWN_BATCH, max_runs - rc_lo);
                if (codebook == 1) {
                    err = launch_prefill_down_set<0, 1>(L, c, rc_lo, batch_runs, k_max_d, obi, s);
                } else {
                    switch (d_set) {
                        case 0: err = launch_prefill_down_set<0, 0>(L, c, rc_lo, batch_runs, k_max_d, obi, s); break;
                        case 1: err = launch_prefill_down_set<1, 0>(L, c, rc_lo, batch_runs, k_max_d, obi, s); break;
                        case 2: err = launch_prefill_down_set<2, 0>(L, c, rc_lo, batch_runs, k_max_d, obi, s); break;
                        default: err = launch_prefill_down_set<3, 0>(L, c, rc_lo, batch_runs, k_max_d, obi, s); break;
                    }
                }
                if (err != cudaSuccess) return static_cast<int>(err);
            }
            const dim3 fin_grid(L.H / (obi * 128), (mc + 7) / 8);
            smoe_prefill_finalize_bf16_kernel<<<fin_grid, 256, 0, s>>>(y_acc, pad_cur, c.out, out_stride, mc, L.H, obi,
                                                                       0);
            err = cudaGetLastError();
            if (err != cudaSuccess) return static_cast<int>(err);
        }
    }
    return static_cast<int>(cudaSuccess);
}

int dsv4_exl3_moe_grouped_pipe_run_modes(
    const MoeBankDesc* bank,
    const MoeScratchDesc* scratch,
    uint64_t x_bf16,
    int x_stride,
    uint64_t ids_i32,
    int ids_stride,
    uint64_t weights_f32,
    int w_stride,
    uint64_t perm_i64,
    uint64_t pad_u8,
    uint64_t out_bf16,
    int out_stride,
    int rows,
    int topk,
    float swiglu_limit,
    int wide_down_tile,
    int union_top5,
    int prefill_mode,
    uint64_t shared_ws_ptr,
    size_t shared_ws_bytes,
    uint64_t cublas_handle,
    uint64_t stream) {
    return moe_grouped_pipe_run_impl(bank, scratch, x_bf16, x_stride, ids_i32, ids_stride, weights_f32, w_stride,
                                     perm_i64, pad_u8, out_bf16, out_stride, rows, topk, swiglu_limit,
                                     wide_down_tile, union_top5, prefill_mode, 0, shared_ws_ptr, shared_ws_bytes,
                                     cublas_handle, stream);
}

int dsv4_exl3_moe_decode_stage(
    const MoeBankDesc* bank,
    const MoeScratchDesc* scratch,
    uint64_t x_bf16,
    int x_stride,
    uint64_t ids_i32,
    int ids_stride,
    uint64_t weights_f32,
    int w_stride,
    uint64_t perm_i64,
    uint64_t pad_u8,
    uint64_t out_bf16,
    int out_stride,
    int rows,
    int topk,
    float swiglu_limit,
    int wide_down_tile,
    int union_top5,
    int decode_stage,
    uint64_t stream) {
    return moe_grouped_pipe_run_impl(bank, scratch, x_bf16, x_stride, ids_i32, ids_stride, weights_f32, w_stride,
                                     perm_i64, pad_u8, out_bf16, out_stride, rows, topk, swiglu_limit,
                                     wide_down_tile, union_top5, MOE_PREFILL_AUTO, decode_stage, 0, 0, 0, stream);
}

int dsv4_exl3_moe_grouped_pipe_run_ex(
    const MoeBankDesc* bank,
    const MoeScratchDesc* scratch,
    uint64_t x_bf16,
    int x_stride,
    uint64_t ids_i32,
    int ids_stride,
    uint64_t weights_f32,
    int w_stride,
    uint64_t perm_i64,
    uint64_t pad_u8,
    uint64_t out_bf16,
    int out_stride,
    int rows,
    int topk,
    float swiglu_limit,
    int wide_down_tile,
    int union_top5,
    uint64_t shared_ws_ptr,
    size_t shared_ws_bytes,
    uint64_t cublas_handle,
    uint64_t stream) {
    return dsv4_exl3_moe_grouped_pipe_run_modes(bank, scratch, x_bf16, x_stride, ids_i32, ids_stride, weights_f32,
                                               w_stride, perm_i64, pad_u8, out_bf16, out_stride, rows, topk,
                                               swiglu_limit, wide_down_tile, union_top5, MOE_PREFILL_AUTO,
                                               shared_ws_ptr, shared_ws_bytes, cublas_handle, stream);
}

int dsv4_exl3_moe_grouped_pipe_run(
    const MoeBankDesc* bank,
    const MoeScratchDesc* scratch,
    uint64_t x_bf16,
    int x_stride,
    uint64_t ids_i32,
    int ids_stride,
    uint64_t weights_f32,
    int w_stride,
    uint64_t perm_i64,
    uint64_t pad_u8,
    uint64_t out_bf16,
    int out_stride,
    int rows,
    int topk,
    float swiglu_limit,
    int wide_down_tile,
    int union_top5,
    uint64_t stream) {
    return dsv4_exl3_moe_grouped_pipe_run_ex(bank, scratch, x_bf16, x_stride, ids_i32, ids_stride, weights_f32, w_stride,
                                            perm_i64, pad_u8, out_bf16, out_stride, rows, topk, swiglu_limit,
                                            wide_down_tile, union_top5, 0, 0, 0, stream);
}

int dsv4_exl3_moe_grouped_pipe_run_v4_staged(
    const MoeBankDesc* bank,
    const MoeScratchDesc* scratch,
    uint64_t x_bf16,
    int x_stride,
    uint64_t ids_i32,
    int ids_stride,
    uint64_t weights_f32,
    int w_stride,
    uint64_t perm_i64,
    uint64_t pad_u8,
    uint64_t out_bf16,
    int out_stride,
    uint64_t add_in_bf16,
    int rows,
    int topk,
    float swiglu_limit,
    int wide_down_tile,
    int union_mode,
    int decode_stage,
    uint64_t shared_ws_ptr,
    size_t shared_ws_bytes,
    uint64_t cublas_handle,
    uint64_t stream) {
    return moe_grouped_pipe_run_impl(bank, scratch, x_bf16, x_stride, ids_i32, ids_stride, weights_f32, w_stride,
                                     perm_i64, pad_u8, out_bf16, out_stride, rows, topk, swiglu_limit,
                                     wide_down_tile, union_mode, MOE_PREFILL_AUTO, decode_stage, shared_ws_ptr,
                                     shared_ws_bytes, cublas_handle, stream, add_in_bf16);
}

int dsv4_exl3_moe_grouped_pipe_run_v4(
    const MoeBankDesc* bank,
    const MoeScratchDesc* scratch,
    uint64_t x_bf16,
    int x_stride,
    uint64_t ids_i32,
    int ids_stride,
    uint64_t weights_f32,
    int w_stride,
    uint64_t perm_i64,
    uint64_t pad_u8,
    uint64_t out_bf16,
    int out_stride,
    uint64_t add_in_bf16,
    int rows,
    int topk,
    float swiglu_limit,
    int wide_down_tile,
    int union_mode,
    uint64_t shared_ws_ptr,
    size_t shared_ws_bytes,
    uint64_t cublas_handle,
    uint64_t stream) {
    return dsv4_exl3_moe_grouped_pipe_run_v4_staged(bank, scratch, x_bf16, x_stride, ids_i32, ids_stride, weights_f32,
                                                   w_stride, perm_i64, pad_u8, out_bf16, out_stride, add_in_bf16, rows,
                                                   topk, swiglu_limit, wide_down_tile, union_mode, 0, shared_ws_ptr,
                                                   shared_ws_bytes, cublas_handle, stream);
}

}  // extern "C"
