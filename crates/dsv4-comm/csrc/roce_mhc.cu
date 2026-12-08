// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence
// Fused RoCE all-reduce + mHC post/collapse/RMSNorm kernels for decode and prefill.

#include "roce_ptx.cuh"

namespace {

using namespace dsv4_comm_ptx;

constexpr int kFusedMhcHc = 4;
constexpr int kFusedMhcPartFloats = 28;    // 24 partial dots + 1 sqrsum + 3 zero-pad floats
constexpr int kFusedMhcPartPacksPerRow = 7;
constexpr int kFusedMhcPartBytesPerRow = kFusedMhcPartPacksPerRow * static_cast<int>(kPackBytes);  // 112 B

constexpr uint32_t kPrefillMhcTileRows = 16u;
constexpr uint32_t kPrefillMhcKSplits = 4u;
constexpr uint32_t kPrefillMhcThreads = 256u;                                // 8 warps
constexpr uint32_t kPrefillMhcPartStride = 26u;  // [0..23] mix dots, [24] res_sq, [25] col_sq

__device__ __forceinline__ float sinkhorn_hc4_16lane(
    float v, float hc_eps, int sinkhorn_iters, unsigned int mask) {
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
    return v;
}

__device__ __forceinline__ void roce_mhc_sinkhorn_finalize_hc4_warp16(
    const float *__restrict__ row_mix,
    const float *__restrict__ hc_scale,
    const float *__restrict__ hc_base,
    float *__restrict__ out_pre,
    float *__restrict__ out_post,
    float *__restrict__ out_comb,
    uint64_t row_abs,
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
        const float vp = (row_mix[sub] * rms) * hc_scale[0] + hc_base[sub];
        out_pre[row_abs * 4ULL + static_cast<uint64_t>(sub)] =
            (1.f / (1.f + expf(-vp))) + hc_eps;
    } else if (sub < 8) {
        const int j = sub - 4;
        const float vq = (row_mix[4 + j] * rms) * hc_scale[1] + hc_base[4 + j];
        out_post[row_abs * 4ULL + static_cast<uint64_t>(j)] =
            (1.f / (1.f + expf(-vq))) * hc_post_alpha;
    }

    const float v = (row_mix[8 + sub] * rms) * hc_scale[2] + hc_base[8 + sub];
    out_comb[row_abs * 16ULL + static_cast<uint64_t>(sub)] =
        sinkhorn_hc4_16lane(v, hc_eps, sinkhorn_iters, mask);
}

template <int kThreads, int kPacksPerRow>
__device__ __forceinline__ void stage_oneshot_mhc_x(
    uint64_t x_bf16_addr, uint64_t send_slot, int t, int tid, uint4 (&x_local)[2]) {
    #pragma unroll
    for (int v_idx = 0; v_idx < 2; ++v_idx) {
        const uint32_t pack = static_cast<uint32_t>(tid + v_idx * kThreads);
        const uint64_t off =
            ((uint64_t)t * (uint64_t)kPacksPerRow + (uint64_t)pack) * (uint64_t)kPackBytes;
        const uint4 w = ld_global_v4_u32(x_bf16_addr + off);
        x_local[v_idx] = w;
        st_global_v4_u32(send_slot + off, w);
    }
}

template <int kThreads, int kPacksPerRow, bool kLoadNorm>
__device__ __forceinline__ void preload_oneshot_mhc_residual_norm(
    uint64_t residual_bf16_addr,
    uint64_t norm_w_bf16_addr,
    int t,
    int tid,
    uint4 (&ra)[2][kFusedMhcHc],
    uint4 (&nw)[2]) {
    #pragma unroll
    for (int v_idx = 0; v_idx < 2; ++v_idx) {
        const uint32_t pack = static_cast<uint32_t>(tid + v_idx * kThreads);
        const uint64_t pack_bytes = (uint64_t)pack * (uint64_t)kPackBytes;
        #pragma unroll
        for (int i = 0; i < kFusedMhcHc; ++i) {
            const uint64_t r_off =
                ((uint64_t)(t * kFusedMhcHc + i) * (uint64_t)kPacksPerRow) *
                    (uint64_t)kPackBytes +
                pack_bytes;
            ra[v_idx][i] = ld_global_v4_u32(residual_bf16_addr + r_off);
        }
        if constexpr (kLoadNorm) {
            nw[v_idx] = __ldg(reinterpret_cast<const uint4 *>(norm_w_bf16_addr + pack_bytes));
        }
    }
}

template <int kHidden, bool kDoCollapseNorm>
__device__ __forceinline__ void oneshot_mhc_reduce_post_collapse_norm(
    int t,
    int tid,
    int world_size,
    int rank,
    uint64_t slot,
    uint64_t slot_bytes,
    uint64_t recv_base,
    uint64_t residual_out_bf16_addr,
    uint64_t layer_input_bf16_addr,
    float eps,
    const uint4 (&x_local)[2],
    const uint4 (&ra)[2][kFusedMhcHc],
    const uint4 (&nw)[2],
    const float (&cm)[kFusedMhcHc][kFusedMhcHc],
    const float (&pm)[kFusedMhcHc],
    const float (&qm)[kFusedMhcHc]) {
    constexpr int kThreads = kHidden / 16;
    constexpr int kPacksPerRow = kHidden / 8;
    uint4 col_reg[2];
    float sq = 0.f;

    #pragma unroll
    for (int v_idx = 0; v_idx < 2; ++v_idx) {
        const uint32_t pack = static_cast<uint32_t>(tid + v_idx * kThreads);
        const uint64_t off =
            ((uint64_t)t * (uint64_t)kPacksPerRow + (uint64_t)pack) * (uint64_t)kPackBytes;

        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int src = 0; src < world_size; ++src) {
            uint4 w;
            if (src == rank) {
                w = x_local[v_idx];
            } else {
                const uint64_t peer_slot = recv_base + ((uint64_t)src * kSlots + slot) * slot_bytes;
                w = ld_relaxed_sys_v4_u32(peer_slot + off);
            }
            const uint32_t words[4] = {w.x, w.y, w.z, w.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float lo, hi;
                unpack_bf16x2(words[k], lo, hi);
                if (src == 0) {
                    acc[2 * k] = lo;
                    acc[2 * k + 1] = hi;
                } else {
                    acc[2 * k] += lo;
                    acc[2 * k + 1] += hi;
                }
            }
        }
        uint32_t x_packed[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            x_packed[k] = pack_bf16x2(acc[2 * k], acc[2 * k + 1]);
        }
        const uint4 xa = make_uint4(x_packed[0], x_packed[1], x_packed[2], x_packed[3]);
        const __nv_bfloat162 *xp = reinterpret_cast<const __nv_bfloat162 *>(&xa);

        uint4 out_r[kFusedMhcHc];
        uint4 cv;
        __nv_bfloat162 *cp = reinterpret_cast<__nv_bfloat162 *>(&cv);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float2 xf = __bfloat1622float2(xp[k]);
            float2 rf[kFusedMhcHc];
            #pragma unroll
            for (int i = 0; i < kFusedMhcHc; ++i) {
                const __nv_bfloat162 *rp = reinterpret_cast<const __nv_bfloat162 *>(&ra[v_idx][i]);
                rf[i] = __bfloat1622float2(rp[k]);
            }
            float c0 = 0.f, c1 = 0.f;
            #pragma unroll
            for (int o = 0; o < kFusedMhcHc; ++o) {
                float v0 = pm[o] * xf.x;
                float v1 = pm[o] * xf.y;
                #pragma unroll
                for (int i = 0; i < kFusedMhcHc; ++i) {
                    v0 = fmaf(cm[i][o], rf[i].x, v0);
                    v1 = fmaf(cm[i][o], rf[i].y, v1);
                }
                const __nv_bfloat162 ob = __floats2bfloat162_rn(v0, v1);
                reinterpret_cast<__nv_bfloat162 *>(&out_r[o])[k] = ob;
                if constexpr (kDoCollapseNorm) {
                    const float2 of = __bfloat1622float2(ob);
                    c0 = fmaf(qm[o], of.x, c0);
                    c1 = fmaf(qm[o], of.y, c1);
                }
            }
            if constexpr (kDoCollapseNorm) {
                const __nv_bfloat162 cb = __floats2bfloat162_rn(c0, c1);
                cp[k] = cb;
                const float2 cf = __bfloat1622float2(cb);
                sq = fmaf(cf.x, cf.x, sq);
                sq = fmaf(cf.y, cf.y, sq);
            }
        }

        const uint64_t pack_bytes = (uint64_t)pack * (uint64_t)kPackBytes;
        #pragma unroll
        for (int o = 0; o < kFusedMhcHc; ++o) {
            const uint64_t rout_off =
                ((uint64_t)(t * kFusedMhcHc + o) * (uint64_t)kPacksPerRow) *
                    (uint64_t)kPackBytes +
                pack_bytes;
            st_global_v4_u32(residual_out_bf16_addr + rout_off, out_r[o]);
        }
        if constexpr (kDoCollapseNorm) {
            col_reg[v_idx] = cv;
        }
    }

    if constexpr (kDoCollapseNorm) {
        constexpr int kWarps = kThreads / 32;
        __shared__ float red[kWarps];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, off);
        }
        if ((tid & 31) == 0) {
            red[tid >> 5] = sq;
        }
        __syncthreads();
        if (tid == 0) {
            float tot = 0.f;
            #pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                tot += red[w];
            }
            red[0] = rsqrtf(tot / static_cast<float>(kHidden) + eps);
        }
        __syncthreads();
        const float scale = red[0];

        #pragma unroll
        for (int v_idx = 0; v_idx < 2; ++v_idx) {
            const uint32_t pack = static_cast<uint32_t>(tid + v_idx * kThreads);
            const uint64_t off =
                ((uint64_t)t * (uint64_t)kPacksPerRow + (uint64_t)pack) * (uint64_t)kPackBytes;
            const __nv_bfloat162 *cp = reinterpret_cast<const __nv_bfloat162 *>(&col_reg[v_idx]);
            const __nv_bfloat162 *wp = reinterpret_cast<const __nv_bfloat162 *>(&nw[v_idx]);
            uint4 ov;
            __nv_bfloat162 *op = reinterpret_cast<__nv_bfloat162 *>(&ov);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float2 cf = __bfloat1622float2(cp[k]);
                const float2 wf = __bfloat1622float2(wp[k]);
                op[k] = __floats2bfloat162_rn(cf.x * scale * wf.x, cf.y * scale * wf.y);
            }
            st_global_v4_u32(layer_input_bf16_addr + off, ov);
        }
    }
}

// Single-launch fused BF16 one-shot RoCE all-reduce + mHC post+collapse+RMSNorm
// (`gridDim = rows`, `blockDim = kHidden/16` (320 for H=5120, 256 for H=4096), `hc_mult = 4`):
// 1. Waits on PDL `griddep_wait()`, stages `x_bf16[t, :] -> send[slot]` (caching `x_local[2]`
//    in registers), and rings the RDMA doorbell immediately.
// 2. While RDMA is in flight (~15-35 us), preloads `comb/post/pre`, `residual[t, 0..4, :]`,
//    and `norm_w[:]` directly into registers BEFORE spinning on peer RDMA completion flags.
// 3. On peer arrival, reduces local+remote in strict rank order `0..world-1` FP32->BF16 in
//    registers (eliminating `sublayer_out` write/re-read), writes bit-exact `residual_out`,
//    runs CTA-local RMSNorm -> `layer_input` (eliminating `layer_input` RMW & multi-CTA
//    atomics), advances `epoch`, and triggers PDL `griddep_launch()`.
template <int kHidden, bool kDoCollapseNorm = true>
__global__ void __launch_bounds__(kHidden / 16)
roce_oneshot_allreduce_mhc_post_collapse_norm_kernel(
    uint64_t x_bf16_addr,
    uint64_t residual_bf16_addr,
    uint64_t comb_f32_addr,
    uint64_t post_f32_addr,
    uint64_t pre_f32_addr,
    uint64_t norm_w_bf16_addr,
    uint64_t residual_out_bf16_addr,
    uint64_t layer_input_bf16_addr,
    float eps,
    uint32_t nbytes,
    int world_size,
    int rank,
    int hca_count,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    uint64_t slot_bytes,
    uint64_t epoch_addr,
    uint64_t stage_counter_addr,
    uint64_t tail_counter_addr,
    uint64_t poison_addr,
    uint32_t spin_limit) {
    roce_griddep_wait();

    static_assert(kHidden == 5120 || kHidden == 4096, "unsupported kHidden");
    constexpr int kThreads = kHidden / 16;
    constexpr int kPacksPerRow = kHidden / 8;

    if (ld_relaxed_gpu_u32(poison_addr) != 0u) {
        return;
    }
    const uint32_t epoch = ld_relaxed_gpu_u32(epoch_addr);
    const uint32_t seq = epoch + 1u;
    const uint64_t slot = (uint64_t)(seq & kSlotMask);
    const uint64_t send_slot = send_base + slot * slot_bytes;

    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    uint4 x_local[2];
    stage_oneshot_mhc_x<kThreads, kPacksPerRow>(x_bf16_addr, send_slot, t, tid, x_local);

    ring_doorbell_only(seq, slot, nbytes, ctrl_base, stage_counter_addr);

    // Overlap RDMA wire wait: preload `comb/post/pre`, `residual[t, 0..4, :]`, and `norm_w[:]`.
    const float *comb_ptr = reinterpret_cast<const float *>(comb_f32_addr);
    const float *post_ptr = reinterpret_cast<const float *>(post_f32_addr);
    const float *pre_ptr = reinterpret_cast<const float *>(pre_f32_addr);
    float cm[kFusedMhcHc][kFusedMhcHc], pm[kFusedMhcHc], qm[kFusedMhcHc];
    #pragma unroll
    for (int i = 0; i < kFusedMhcHc; ++i) {
        pm[i] = __ldg(post_ptr + t * kFusedMhcHc + i);
        if constexpr (kDoCollapseNorm) {
            qm[i] = __ldg(pre_ptr + t * kFusedMhcHc + i);
        } else {
            qm[i] = 0.f;
        }
        #pragma unroll
        for (int o = 0; o < kFusedMhcHc; ++o) {
            cm[i][o] = __ldg(comb_ptr + (t * kFusedMhcHc + i) * kFusedMhcHc + o);
        }
    }

    uint4 ra[2][kFusedMhcHc];
    uint4 nw[2];
    preload_oneshot_mhc_residual_norm<kThreads, kPacksPerRow, kDoCollapseNorm>(
        residual_bf16_addr, norm_w_bf16_addr, t, tid, ra, nw);

    wait_peer_flags(seq, slot, world_size, rank, hca_count,
                    flag_base, ctrl_base, poison_addr, spin_limit);

    // Broadcast poison state uniformly across the CTA so warp shuffles and `__syncthreads()`
    // inside this block never diverge during a borderline multi-CTA RDMA timeout.
    __shared__ uint32_t s_poison;
    if (tid == 0) {
        s_poison = ld_relaxed_gpu_u32(poison_addr);
    }
    __syncthreads();
    if (s_poison == 0u) {
        oneshot_mhc_reduce_post_collapse_norm<kHidden, kDoCollapseNorm>(
            t, tid, world_size, rank, slot, slot_bytes, recv_base,
            residual_out_bf16_addr, layer_input_bf16_addr, eps,
            x_local, ra, nw, cm, pm, qm);
    }

    advance_epoch(seq, ctrl_base, tail_counter_addr, epoch_addr);
    roce_griddep_launch();
}

// Single-launch fused BF16 one-shot RoCE all-reduce + TP=2 piggybacked partial-mHC reduction
// + in-SMEM 16-lane Sinkhorn-Knopp finalize + mHC post+collapse+RMSNorm
// (`gridDim = rows <= 32`, `blockDim = 320`, `H = 5120`, `hc_mult = 4`):
// - Appends `[rows, 28]` FP32 (`112 B/row` = `7` 16B packs = `+1.09%` wire payload, ZERO extra
//   RoCE calls) immediately after `[rows, 5120]` BF16 in `send[slot]`.
// - During RDMA flight, preloads `residual[t, 0..4, :]`, `norm_w[:]`, `hc_scale[3]`, `hc_base[24]`.
// - On peer arrival, deterministically sums rank `0..world-1` FP32 `mhc_part` via 7 coalesced
//   `ld.relaxed.sys.v4.u32` loads, executes exact IEEE FP32 16-lane Sinkhorn-Knopp in `< 1.5 us`
//   directly into SMEM (`s_pre`, `s_post`, `s_comb`, ZERO DRAM write of `pre/post/comb`), and
//   feeds straight into the fused BF16 reduction + mHC post+collapse + 10-warp RMSNorm!
template <int kHidden>
__global__ void __launch_bounds__(kHidden / 16)
roce_oneshot_allreduce_mhc_piggyback_post_collapse_norm_kernel(
    uint64_t x_bf16_addr,
    uint64_t residual_bf16_addr,
    uint64_t mhc_part_f32_addr,
    uint64_t hc_scale_f32_addr,
    uint64_t hc_base_f32_addr,
    uint64_t norm_w_bf16_addr,
    uint64_t residual_out_bf16_addr,
    uint64_t layer_input_bf16_addr,
    float eps,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    uint32_t nbytes,
    int world_size,
    int rank,
    int hca_count,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    uint64_t slot_bytes,
    uint64_t epoch_addr,
    uint64_t stage_counter_addr,
    uint64_t tail_counter_addr,
    uint64_t poison_addr,
    uint32_t spin_limit) {
    roce_griddep_wait();

    static_assert(kHidden == 5120 || kHidden == 4096, "unsupported kHidden");
    constexpr int kThreads = kHidden / 16;
    constexpr int kPacksPerRow = kHidden / 8;

    if (ld_relaxed_gpu_u32(poison_addr) != 0u) {
        return;
    }
    const uint32_t epoch = ld_relaxed_gpu_u32(epoch_addr);
    const uint32_t seq = epoch + 1u;
    const uint64_t slot = (uint64_t)(seq & kSlotMask);
    const uint64_t send_slot = send_base + slot * slot_bytes;

    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ __align__(16) float s_mix[kFusedMhcPartFloats];
    __shared__ float s_hc_scale[3];
    __shared__ float s_hc_base[24];
    __shared__ float s_pre[kFusedMhcHc];
    __shared__ float s_post[kFusedMhcHc];
    __shared__ float s_comb[kFusedMhcHc * kFusedMhcHc];

    // Stage local `[t, 0..kHidden]` BF16 + piggybacked `[t, 0..28]` FP32 `mhc_part` into `send[slot]`.
    uint4 x_local[2];
    stage_oneshot_mhc_x<kThreads, kPacksPerRow>(x_bf16_addr, send_slot, t, tid, x_local);
    const uint64_t x_total_bytes =
        (uint64_t)gridDim.x * (uint64_t)kPacksPerRow * (uint64_t)kPackBytes;
    const uint64_t part_row_off = x_total_bytes + (uint64_t)t * (uint64_t)kFusedMhcPartBytesPerRow;
    if (tid < kFusedMhcPartPacksPerRow) {
        const uint64_t p_off = (uint64_t)tid * (uint64_t)kPackBytes;
        const uint4 pw = ld_global_v4_u32(
            mhc_part_f32_addr + (uint64_t)t * (uint64_t)kFusedMhcPartBytesPerRow + p_off);
        st_global_v4_u32(send_slot + part_row_off + p_off, pw);
        reinterpret_cast<uint4 *>(s_mix)[tid] = pw;
    }

    ring_doorbell_only(seq, slot, nbytes, ctrl_base, stage_counter_addr);

    if (tid < 24) {
        s_hc_base[tid] = __ldg(reinterpret_cast<const float *>(hc_base_f32_addr) + tid);
    }
    if (tid < 3) {
        s_hc_scale[tid] = __ldg(reinterpret_cast<const float *>(hc_scale_f32_addr) + tid);
    }

    uint4 ra[2][kFusedMhcHc];
    uint4 nw[2];
    preload_oneshot_mhc_residual_norm<kThreads, kPacksPerRow, true>(
        residual_bf16_addr, norm_w_bf16_addr, t, tid, ra, nw);

    wait_peer_flags(seq, slot, world_size, rank, hca_count,
                    flag_base, ctrl_base, poison_addr, spin_limit);

    __shared__ uint32_t s_poison;
    if (tid == 0) {
        s_poison = ld_relaxed_gpu_u32(poison_addr);
    }
    __syncthreads();
    if (s_poison == 0u) {
        if (tid < kFusedMhcPartPacksPerRow) {
            const uint64_t p_off = (uint64_t)tid * (uint64_t)kPackBytes;
            const uint4 local_pw = reinterpret_cast<const uint4 *>(s_mix)[tid];
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            for (int src = 0; src < world_size; ++src) {
                uint4 pw;
                if (src == rank) {
                    pw = local_pw;
                } else {
                    const uint64_t peer_slot = recv_base + ((uint64_t)src * kSlots + slot) * slot_bytes;
                    pw = ld_relaxed_sys_v4_u32(peer_slot + part_row_off + p_off);
                }
                const float f0 = __uint_as_float(pw.x);
                const float f1 = __uint_as_float(pw.y);
                const float f2 = __uint_as_float(pw.z);
                const float f3 = __uint_as_float(pw.w);
                if (src == 0) {
                    a0 = f0;
                    a1 = f1;
                    a2 = f2;
                    a3 = f3;
                } else {
                    a0 += f0;
                    a1 += f1;
                    a2 += f2;
                    a3 += f3;
                }
            }
            reinterpret_cast<float4 *>(s_mix)[tid] = make_float4(a0, a1, a2, a3);
        }
        __syncthreads();

        if (tid < 16) {
            const int sub = tid;
            constexpr unsigned int kHalfMask = 0x0000ffffu;
            constexpr float kFullD = static_cast<float>(kFusedMhcHc * kHidden);
            const float rms = rsqrtf(s_mix[24] / kFullD + rms_eps);
            if (sub < 4) {
                const float vp = (s_mix[sub] * rms) * s_hc_scale[0] + s_hc_base[sub];
                s_pre[sub] = (1.f / (1.f + expf(-vp))) + hc_eps;
            } else if (sub < 8) {
                const int j = sub - 4;
                const float vq = (s_mix[4 + j] * rms) * s_hc_scale[1] + s_hc_base[4 + j];
                s_post[j] = (1.f / (1.f + expf(-vq))) * hc_post_alpha;
            }
            const float v = (s_mix[8 + sub] * rms) * s_hc_scale[2] + s_hc_base[8 + sub];
            s_comb[sub] = sinkhorn_hc4_16lane(v, hc_eps, sinkhorn_iters, kHalfMask);
        }
        __syncthreads();

        float cm[kFusedMhcHc][kFusedMhcHc], pm[kFusedMhcHc], qm[kFusedMhcHc];
        #pragma unroll
        for (int o = 0; o < kFusedMhcHc; ++o) {
            pm[o] = s_post[o];
            qm[o] = s_pre[o];
            #pragma unroll
            for (int i = 0; i < kFusedMhcHc; ++i) {
                cm[i][o] = s_comb[i * kFusedMhcHc + o];
            }
        }

        oneshot_mhc_reduce_post_collapse_norm<kHidden, true>(
            t, tid, world_size, rank, slot, slot_bytes, recv_base,
            residual_out_bf16_addr, layer_input_bf16_addr, eps,
            x_local, ra, nw, cm, pm, qm);
    }

    advance_epoch(seq, ctrl_base, tail_counter_addr, epoch_addr);
    roce_griddep_launch();
}

template <int kHidden, uint32_t kChunkRows>
__device__ __forceinline__ void stage_prefill_mhc_chunk_and_ring(
    uint32_t k,
    uint32_t base_seq,
    uint32_t rows,
    uint64_t x_bf16_addr,
    uint64_t send_base,
    uint64_t slot_bytes,
    uint64_t ctrl_base,
    uint64_t stage_counters_base) {
    constexpr int kPacksPerRow = kHidden / 8;
    const uint32_t seq_k = base_seq + k;
    const uint64_t slot_k = (uint64_t)(seq_k & kSlotMask);
    const uint64_t send_slot = send_base + slot_k * slot_bytes;
    const uint32_t chunk_r0 = k * kChunkRows;
    const uint32_t chunk_rows = min(kChunkRows, rows - chunk_r0);
    const uint32_t chunk_packs = chunk_rows * static_cast<uint32_t>(kPacksPerRow);
    const uint64_t in_chunk =
        x_bf16_addr +
        static_cast<uint64_t>(chunk_r0) * static_cast<uint64_t>(kHidden) * 2ULL;

    const uint32_t idx0 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = idx0; i < chunk_packs; i += stride) {
        const uint64_t off = static_cast<uint64_t>(i) * static_cast<uint64_t>(kPackBytes);
        const uint4 w = ld_ca_v4_u32(in_chunk + off);
        st_global_v4_u32(send_slot + off, w);
    }
    ring_doorbell_only(seq_k, slot_k, chunk_packs * static_cast<uint32_t>(kPackBytes),
                       ctrl_base, stage_counters_base + slot_k * 4ULL);
}

// `MIX_MODE`: `0` = no next mixes (L39 exit), `1` = replicated `[24, 4*H]` `hc_fn` + Sinkhorn,
// `2` = TP2-sharded `[24, 2*H]` `hc_fn` (`o = 2*rank .. 2*rank+1`) -> `[rows, 28]` FP32 `out_mhc_part`.
template <int MIX_MODE, int kHidden>
__device__ __forceinline__ void produce_prefill_mhc_row(
    int r,
    uint32_t r_local_in_chunk,
    uint64_t row_abs,
    int idx4,
    int lane,
    int world_size,
    int rank,
    uint64_t slot_k,
    uint64_t slot_bytes,
    uint64_t x_bf16_addr,
    uint64_t recv_base,
    uint64_t residual_bf16_addr,
    uint64_t residual_out_bf16_addr,
    uint64_t layer_input_bf16_addr,
    const float (*sm_cm)[16],
    const float (*sm_pm)[4],
    const float (*sm_qm)[4],
    uint2 *sm_x_row,
    float &csq,
    float &rsq) {
    constexpr bool kHasMix = (MIX_MODE != 0);
    constexpr bool kTp2Part = (MIX_MODE == 2);
    constexpr uint64_t kH4 = static_cast<uint64_t>(kHidden / 4);
    constexpr uint64_t kRowBytes = static_cast<uint64_t>(kHidden) * 2ULL;
    constexpr uint64_t kResRowBytes =
        static_cast<uint64_t>(kFusedMhcHc) * kRowBytes;
    const int o_start = kTp2Part ? (rank * 2) : 0;
    const int o_end = kTp2Part ? (o_start + 2) : 4;
    if constexpr (!kHasMix) {
        (void)o_start;
        (void)o_end;
        (void)sm_x_row;
        (void)rsq;
    }

    // 1. Deterministic rank-order `0..world_size-1` FP32 -> BF16 reduction directly in registers.
    const uint64_t x_off = (row_abs * kH4 + static_cast<uint64_t>(idx4)) * 8ULL;
    const uint64_t chunk_off =
        (static_cast<uint64_t>(r_local_in_chunk) * kH4 + static_cast<uint64_t>(idx4)) * 8ULL;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int src = 0; src < world_size; ++src) {
        uint2 w;
        if (src == rank) {
            w = ld_ca_u2(x_bf16_addr + x_off);
        } else {
            const uint64_t peer_slot = recv_base + ((uint64_t)src * kSlots + slot_k) * slot_bytes;
            w = ld_relaxed_sys_u2(peer_slot + chunk_off);
        }
        float lo0, hi0, lo1, hi1;
        unpack_bf16x2(w.x, lo0, hi0);
        unpack_bf16x2(w.y, lo1, hi1);
        if (src == 0) {
            acc[0] = lo0;
            acc[1] = hi0;
            acc[2] = lo1;
            acc[3] = hi1;
        } else {
            acc[0] += lo0;
            acc[1] += hi0;
            acc[2] += lo1;
            acc[3] += hi1;
        }
    }
    const uint2 xa = make_uint2(pack_bf16x2(acc[0], acc[1]), pack_bf16x2(acc[2], acc[3]));
    const __nv_bfloat162 *xp = reinterpret_cast<const __nv_bfloat162 *>(&xa);

    // 2. Streaming load of 4-stream `residual[row_abs, 0..4, idx4]`.
    const uint64_t res_base = residual_bf16_addr + row_abs * kResRowBytes;
    const uint64_t col_off = static_cast<uint64_t>(idx4) * 8ULL;
    uint2 ra[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        ra[i] = ld_cs_u2(res_base + static_cast<uint64_t>(i) * kRowBytes + col_off);
    }

    // 3. Bit-exact `mhc_post_collapse` + streaming store to `residual_out` + SMEM handoff to `hc_fn`.
    const uint64_t rout_base = residual_out_bf16_addr + row_abs * kResRowBytes;
    float2 col_f[2] = {{0.f, 0.f}, {0.f, 0.f}};
    #pragma unroll 1
    for (int o = 0; o < 4; ++o) {
        const float pm_o = sm_pm[r][o];
        const float qm_o = sm_qm[r][o];
        const float cm0 = sm_cm[r][0 * 4 + o];
        const float cm1 = sm_cm[r][1 * 4 + o];
        const float cm2 = sm_cm[r][2 * 4 + o];
        const float cm3 = sm_cm[r][3 * 4 + o];
        const bool own_stream = !kTp2Part || (o >= o_start && o < o_end);
        if constexpr (!kHasMix) {
            (void)own_stream;
        }
        uint2 out_o;
        __nv_bfloat162 *op = reinterpret_cast<__nv_bfloat162 *>(&out_o);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            const float2 xf = __bfloat1622float2(xp[k]);
            const float2 r0f =
                __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(&ra[0])[k]);
            const float2 r1f =
                __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(&ra[1])[k]);
            const float2 r2f =
                __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(&ra[2])[k]);
            const float2 r3f =
                __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(&ra[3])[k]);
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
            if constexpr (kHasMix) {
                if (own_stream) {
                    rsq = fmaf(of.x, of.x, rsq);
                    rsq = fmaf(of.y, of.y, rsq);
                }
            }
        }
        if constexpr (kHasMix) {
            if (own_stream) {
                sm_x_row[(o - o_start) * 32 + lane] = out_o;
            }
        }
        st_cs_u2(rout_base + static_cast<uint64_t>(o) * kRowBytes + col_off, out_o);
    }

    uint2 cv;
    __nv_bfloat162 *cp = reinterpret_cast<__nv_bfloat162 *>(&cv);
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const __nv_bfloat162 cb = __floats2bfloat162_rn(col_f[k].x, col_f[k].y);
        cp[k] = cb;
        const float2 cf = __bfloat1622float2(cb);
        csq = fmaf(cf.x, cf.x, csq);
        csq = fmaf(cf.y, cf.y, csq);
    }
    *reinterpret_cast<uint2 *>(layer_input_bf16_addr + x_off) = cv;
}

template <int MIX_MODE, int kHidden>
__global__ void __launch_bounds__(kPrefillMhcThreads, 2)
roce_pipelined_allreduce_mhc_prefill_kernel(
    uint64_t x_bf16_addr,
    uint64_t residual_bf16_addr,
    uint64_t comb_f32_addr,
    uint64_t post_f32_addr,
    uint64_t pre_f32_addr,
    uint64_t norm_w_bf16_addr,
    uint64_t residual_out_bf16_addr,
    uint64_t layer_input_bf16_addr,
    uint64_t hc_fn_f32_addr,
    uint64_t hc_scale_f32_addr,
    uint64_t hc_base_f32_addr,
    uint64_t out_pre_f32_addr,
    uint64_t out_post_f32_addr,
    uint64_t out_comb_f32_addr,
    uint64_t out_mhc_part_f32_addr,
    uint32_t rows,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    int world_size,
    int rank,
    int hca_count,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    uint64_t slot_bytes,
    uint64_t epoch_addr,
    uint64_t stage_counters_base,
    uint64_t tail_counter_addr,
    uint64_t tile_counters_base,
    uint64_t kpart_f32_addr,
    uint64_t poison_addr,
    uint32_t spin_limit) {
    roce_griddep_wait();

    __shared__ uint32_t s_poison;
    __shared__ uint32_t s_is_last;
    if (threadIdx.x == 0) {
        s_poison = ld_relaxed_gpu_u32(poison_addr);
    }
    __syncthreads();
    if (rows == 0u || s_poison != 0u) {
        roce_griddep_launch();
        return;
    }

    static_assert(kHidden == 5120 || kHidden == 4096, "unsupported kHidden");
    constexpr uint32_t kTiles = (kHidden == 4096) ? 15u : 12u;
    constexpr uint32_t kChunkRows = kTiles * kPrefillMhcTileRows;  // 240 (H=4096) or 192 (H=5120)
    constexpr uint32_t kSlotPartFloats =
        kTiles * kPrefillMhcKSplits * kPrefillMhcTileRows * kPrefillMhcPartStride;

    const uint32_t base_seq = ld_relaxed_gpu_u32(epoch_addr) + 1u;
    const uint32_t num_chunks = static_cast<uint32_t>(
        (static_cast<uint64_t>(rows) + static_cast<uint64_t>(kChunkRows) - 1ULL) /
        static_cast<uint64_t>(kChunkRows));

    // Prologue: queue up to 2 chunks back-to-back on the dual-rail RC QPs.
    stage_prefill_mhc_chunk_and_ring<kHidden, kChunkRows>(
        0u, base_seq, rows, x_bf16_addr, send_base, slot_bytes, ctrl_base, stage_counters_base);
    if (num_chunks > 1u) {
        stage_prefill_mhc_chunk_and_ring<kHidden, kChunkRows>(
            1u, base_seq, rows, x_bf16_addr, send_base, slot_bytes, ctrl_base, stage_counters_base);
    }

    constexpr bool kHasMix = (MIX_MODE != 0);
    constexpr bool kTp2Part = (MIX_MODE == 2);
    constexpr int kM = static_cast<int>(kPrefillMhcTileRows);  // 16
    constexpr int kH = kHidden;
    constexpr int kFnStreams = kTp2Part ? 2 : 4;
    constexpr int kFnStride = kFnStreams * kH;
    constexpr int kH4 = kH >> 2;
    constexpr int kH8 = kH >> 3;
    constexpr int kCblksPerSplit = (kH >> 7) / static_cast<int>(kPrefillMhcKSplits);

    union PrefillSmem {
        uint2 x[kM][kTp2Part ? 64 : 128];  // 8 KiB (TP2) or 16 KiB (replicated)
        float mix[kM * 25];
    };
    __shared__ __align__(16) PrefillSmem sm;
    __shared__ float sm_cm[kM][16];
    __shared__ float sm_pm[kM][4];
    __shared__ float sm_qm[kM][4];
    __shared__ float sm_col_scale[kM];

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const uint32_t tile_id = blockIdx.x >> 2;
    const uint32_t ks = blockIdx.x & 3u;
    const int c_blk_lo = static_cast<int>(ks) * kCblksPerSplit;
    const int c_blk_hi = c_blk_lo + kCblksPerSplit;

    const float *comb_ptr = reinterpret_cast<const float *>(comb_f32_addr);
    const float *post_ptr = reinterpret_cast<const float *>(post_f32_addr);
    const float *pre_ptr = reinterpret_cast<const float *>(pre_f32_addr);
    const uint4 *norm_w4 = reinterpret_cast<const uint4 *>(norm_w_bf16_addr);
    const float *hc_fn_ptr = reinterpret_cast<const float *>(hc_fn_f32_addr);
    const float4 *fn0 =
        kHasMix ? reinterpret_cast<const float4 *>(hc_fn_ptr + static_cast<size_t>(warp) * kFnStride)
                : nullptr;
    const float4 *fn1 =
        kHasMix
            ? reinterpret_cast<const float4 *>(hc_fn_ptr + static_cast<size_t>(warp + 8) * kFnStride)
            : nullptr;
    const float4 *fn2 =
        kHasMix
            ? reinterpret_cast<const float4 *>(hc_fn_ptr + static_cast<size_t>(warp + 16) * kFnStride)
            : nullptr;
    if constexpr (!kHasMix) {
        (void)hc_fn_ptr;
        (void)fn0;
        (void)fn1;
        (void)fn2;
    }
    float *kpart_base = reinterpret_cast<float *>(kpart_f32_addr);

    for (uint32_t k = 0u; k < num_chunks; ++k) {
        const uint32_t seq_k = base_seq + k;
        const uint64_t slot_k = (uint64_t)(seq_k & kSlotMask);

        wait_peer_flags(seq_k, slot_k, world_size, rank, hca_count,
                        flag_base, ctrl_base, poison_addr, spin_limit);
        if (tid == 0) {
            s_poison = ld_relaxed_gpu_u32(poison_addr);
        }
        __syncthreads();
        if (s_poison != 0u) {
            break;
        }

        const uint32_t chunk_r0 = k * kChunkRows;
        const uint32_t chunk_rows = min(kChunkRows, rows - chunk_r0);
        const uint32_t tile_rel_r0 = tile_id * kPrefillMhcTileRows;

        if (tile_rel_r0 < chunk_rows) {
            const int rm = static_cast<int>(min(kPrefillMhcTileRows, chunk_rows - tile_rel_r0));
            const uint32_t r0_tile = chunk_r0 + tile_rel_r0;

            for (int idx = tid; idx < rm * 16; idx += static_cast<int>(kPrefillMhcThreads)) {
                const int r = idx >> 4;
                const int c = idx & 15;
                sm_cm[r][c] = __ldg(comb_ptr + static_cast<uint64_t>(r0_tile + r) * 16ULL + c);
            }
            if (tid < rm * 4) {
                const int r = tid >> 2;
                const int c = tid & 3;
                sm_pm[r][c] = __ldg(post_ptr + static_cast<uint64_t>(r0_tile + r) * 4ULL + c);
                sm_qm[r][c] = __ldg(pre_ptr + static_cast<uint64_t>(r0_tile + r) * 4ULL + c);
            }
            __syncthreads();

            float acc0[kHasMix ? kM : 1];
            float acc1[kHasMix ? kM : 1];
            float acc2[kHasMix ? kM : 1];
            if constexpr (kHasMix) {
                #pragma unroll
                for (int r = 0; r < kM; ++r) {
                    acc0[r] = 0.f;
                    acc1[r] = 0.f;
                    acc2[r] = 0.f;
                }
            } else {
                (void)acc0;
                (void)acc1;
                (void)acc2;
            }
            float col_sq0 = 0.f, col_sq1 = 0.f;
            float res_sq0 = 0.f, res_sq1 = 0.f;

            #pragma unroll 1
            for (int c_blk = c_blk_lo; c_blk < c_blk_hi; ++c_blk) {
                const int idx4 = c_blk * 32 + lane;
                if (warp < rm) {
                    produce_prefill_mhc_row<MIX_MODE, kHidden>(
                        warp, tile_rel_r0 + static_cast<uint32_t>(warp),
                        static_cast<uint64_t>(r0_tile + warp), idx4, lane, world_size, rank,
                        slot_k, slot_bytes, x_bf16_addr, recv_base, residual_bf16_addr,
                        residual_out_bf16_addr, layer_input_bf16_addr, sm_cm, sm_pm, sm_qm,
                        sm.x[warp], col_sq0, res_sq0);
                }
                if (warp + 8 < rm) {
                    produce_prefill_mhc_row<MIX_MODE, kHidden>(
                        warp + 8, tile_rel_r0 + static_cast<uint32_t>(warp + 8),
                        static_cast<uint64_t>(r0_tile + warp + 8), idx4, lane, world_size, rank,
                        slot_k, slot_bytes, x_bf16_addr, recv_base, residual_bf16_addr,
                        residual_out_bf16_addr, layer_input_bf16_addr, sm_cm, sm_pm, sm_qm,
                        sm.x[warp + 8], col_sq1, res_sq1);
                }

                if constexpr (kHasMix) {
                    __syncthreads();
                    #pragma unroll 1
                    for (int o = 0; o < kFnStreams; ++o) {
                        const int j_fn = o * kH4 + idx4;
                        const int sm_col = o * 32 + lane;
                        const float4 f0 = __ldg(fn0 + j_fn);
                        const float4 f1 = __ldg(fn1 + j_fn);
                        const float4 f2 = __ldg(fn2 + j_fn);
                        #pragma unroll
                        for (int r = 0; r < kM; ++r) {
                            if (r >= rm) break;
                            const uint2 xq = sm.x[r][sm_col];
                            const float2 x0 = __bfloat1622float2(
                                *reinterpret_cast<const __nv_bfloat162 *>(&xq.x));
                            const float2 x1 = __bfloat1622float2(
                                *reinterpret_cast<const __nv_bfloat162 *>(&xq.y));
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
                    if (c_blk + 1 < c_blk_hi) {
                        __syncthreads();
                    }
                }
            }

            // Write this K-split's partial reductions (`col_sq`, and when kHasMix: 24 mix dots + `res_sq`).
            float *kpart_slot = kpart_base + slot_k * static_cast<uint64_t>(kSlotPartFloats);
            constexpr uint32_t kSplitStride = kPrefillMhcTileRows * kPrefillMhcPartStride;  // 416
            float *tile_part =
                kpart_slot + static_cast<uint64_t>(tile_id * kPrefillMhcKSplits) * kSplitStride;
            float *my_part = tile_part + static_cast<uint64_t>(ks) * kSplitStride;

            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                col_sq0 += __shfl_xor_sync(0xffffffffu, col_sq0, off);
                col_sq1 += __shfl_xor_sync(0xffffffffu, col_sq1, off);
                if constexpr (kHasMix) {
                    res_sq0 += __shfl_xor_sync(0xffffffffu, res_sq0, off);
                    res_sq1 += __shfl_xor_sync(0xffffffffu, res_sq1, off);
                }
            }
            if (lane == 0) {
                if (warp < rm) {
                    my_part[warp * kPrefillMhcPartStride + 25u] = col_sq0;
                    if constexpr (kHasMix) {
                        my_part[warp * kPrefillMhcPartStride + 24u] = res_sq0;
                    }
                }
                if (warp + 8 < rm) {
                    my_part[(warp + 8) * kPrefillMhcPartStride + 25u] = col_sq1;
                    if constexpr (kHasMix) {
                        my_part[(warp + 8) * kPrefillMhcPartStride + 24u] = res_sq1;
                    }
                }
            }
            if constexpr (kHasMix) {
                #pragma unroll
                for (int r = 0; r < kM; ++r) {
                    if (r >= rm) break;
                    float v0 = acc0[r], v1 = acc1[r], v2 = acc2[r];
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        v0 += __shfl_xor_sync(0xffffffffu, v0, off);
                        v1 += __shfl_xor_sync(0xffffffffu, v1, off);
                        v2 += __shfl_xor_sync(0xffffffffu, v2, off);
                    }
                    if (lane == 0) {
                        my_part[r * kPrefillMhcPartStride + warp] = v0;
                        my_part[r * kPrefillMhcPartStride + warp + 8] = v1;
                        my_part[r * kPrefillMhcPartStride + warp + 16] = v2;
                    }
                }
            }

            // Publish `layer_input` + `my_part` to GPU scope; last arriving K-split finalizes this tile.
            __syncthreads();
            if (tid == 0) {
                fence_sc_gpu();
                const uint64_t tile_ctr_addr =
                    tile_counters_base + (slot_k * kTiles + tile_id) * 4ULL;
                const uint32_t prior = atom_add_acq_rel_gpu_u32(tile_ctr_addr, 1u);
                const bool last = ((prior + 1u) % kPrefillMhcKSplits == 0u);
                s_is_last = last ? 1u : 0u;
                if (last) {
                    fence_sc_gpu();
                }
            }
            __syncthreads();

            if (s_is_last != 0u) {
                if constexpr (kHasMix) {
                    const int total_items = rm * static_cast<int>(kPrefillMhcPartStride);
                    for (int idx = tid; idx < total_items; idx += static_cast<int>(kPrefillMhcThreads)) {
                        const int r = idx / static_cast<int>(kPrefillMhcPartStride);
                        const int c = idx - r * static_cast<int>(kPrefillMhcPartStride);
                        // Strict deterministic order `ks = 0 -> 1 -> 2 -> 3` across all TP ranks.
                        float sum = tile_part[0u * kSplitStride + idx];
                        sum += tile_part[1u * kSplitStride + idx];
                        sum += tile_part[2u * kSplitStride + idx];
                        sum += tile_part[3u * kSplitStride + idx];
                        if (c < 25) {
                            sm.mix[r * 25 + c] = sum;
                        } else {
                            sm_col_scale[r] = rsqrtf(sum / static_cast<float>(kH) + rms_eps);
                        }
                    }
                } else {
                    if (tid < rm) {
                        const int idx = tid * static_cast<int>(kPrefillMhcPartStride) + 25;
                        float sum = tile_part[0u * kSplitStride + idx];
                        sum += tile_part[1u * kSplitStride + idx];
                        sum += tile_part[2u * kSplitStride + idx];
                        sum += tile_part[3u * kSplitStride + idx];
                        sm_col_scale[tid] = rsqrtf(sum / static_cast<float>(kH) + rms_eps);
                    }
                }
                __syncthreads();

                // Scale L2-hot `layer_input[r0_tile .. r0_tile + rm)` by `sm_col_scale[r] * norm_w`.
                for (int r = warp; r < rm; r += 8) {
                    const float scale = sm_col_scale[r];
                    uint4 *li_row = reinterpret_cast<uint4 *>(
                        layer_input_bf16_addr +
                        static_cast<uint64_t>(r0_tile + r) * static_cast<uint64_t>(kH) * 2ULL);
                    for (int idx8 = lane; idx8 < kH8; idx8 += 32) {
                        const uint4 cv = li_row[idx8];
                        const uint4 wq = __ldg(norm_w4 + idx8);
                        const __nv_bfloat162 *cp = reinterpret_cast<const __nv_bfloat162 *>(&cv);
                        const __nv_bfloat162 *wp = reinterpret_cast<const __nv_bfloat162 *>(&wq);
                        uint4 ov;
                        __nv_bfloat162 *op = reinterpret_cast<__nv_bfloat162 *>(&ov);
                        #pragma unroll
                        for (int p = 0; p < 4; ++p) {
                            const float2 cf = __bfloat1622float2(cp[p]);
                            const float2 wf = __bfloat1622float2(wp[p]);
                            op[p] = __floats2bfloat162_rn(cf.x * scale * wf.x, cf.y * scale * wf.y);
                        }
                        li_row[idx8] = ov;
                    }
                }

                if constexpr (MIX_MODE == 1) {
                    // 16-lane warp-parallel 20-iter Sinkhorn-Knopp finalize (16 half-warps -> 1 pass).
                    constexpr int kD = kFusedMhcHc * kH;  // 20480
                    const int half_warp = tid >> 4;
                    if (half_warp < rm) {
                        roce_mhc_sinkhorn_finalize_hc4_warp16(
                            sm.mix + half_warp * 25,
                            reinterpret_cast<const float *>(hc_scale_f32_addr),
                            reinterpret_cast<const float *>(hc_base_f32_addr),
                            reinterpret_cast<float *>(out_pre_f32_addr),
                            reinterpret_cast<float *>(out_post_f32_addr),
                            reinterpret_cast<float *>(out_comb_f32_addr),
                            static_cast<uint64_t>(r0_tile + half_warp), kD, rms_eps, hc_eps,
                            hc_post_alpha, sinkhorn_iters, lane);
                    }
                } else if constexpr (MIX_MODE == 2) {
                    // TP=2 half-width `hc_fn`: emit `[rows, 28]` FP32 partials for small F32 AR + Sinkhorn.
                    const int out_entries = rm * kFusedMhcPartFloats;
                    float *out_part =
                        reinterpret_cast<float *>(out_mhc_part_f32_addr) +
                        static_cast<uint64_t>(r0_tile) * static_cast<uint64_t>(kFusedMhcPartFloats);
                    for (int idx = tid; idx < out_entries;
                         idx += static_cast<int>(kPrefillMhcThreads)) {
                        const int r = idx / kFusedMhcPartFloats;
                        const int c = idx - r * kFusedMhcPartFloats;
                        out_part[idx] = (c < 25) ? sm.mix[r * 25 + c] : 0.f;
                    }
                }
            }
            __syncthreads();
        }

        if (k + 2u < num_chunks) {
            stage_prefill_mhc_chunk_and_ring<kHidden, kChunkRows>(
                k + 2u, base_seq, rows, x_bf16_addr, send_base, slot_bytes, ctrl_base,
                stage_counters_base);
        }
    }

    advance_epoch(base_seq + num_chunks - 1u, ctrl_base, tail_counter_addr, epoch_addr);
    roce_griddep_launch();
}

} // namespace

extern "C" {

int dsv4_comm_launch_allreduce_mhc_post_collapse_norm(
    uint64_t x_bf16_addr,
    uint64_t residual_bf16_addr,
    uint64_t comb_f32_addr,
    uint64_t post_f32_addr,
    uint64_t pre_f32_addr,
    uint64_t norm_w_bf16_addr,
    uint64_t residual_out_bf16_addr,
    uint64_t layer_input_bf16_addr,
    float eps,
    uint32_t rows,
    uint32_t nbytes,
    int world_size,
    int rank,
    int hca_count,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    uint64_t slot_bytes,
    uint64_t epoch_addr,
    uint64_t stage_counter_addr,
    uint64_t tail_counter_addr,
    uint64_t poison_addr,
    uint32_t spin_limit,
    uint64_t stream_raw) {
    if (rows == 0u || rows > 32u) {
        return (int)cudaErrorInvalidValue;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    auto launch = [&](auto kernel, uint32_t threads) -> int {
        return (int)roce_launch_pdl(
            kernel,
            dim3(rows),
            dim3(threads),
            0,
            stream,
            x_bf16_addr,
            residual_bf16_addr,
            comb_f32_addr,
            post_f32_addr,
            pre_f32_addr,
            norm_w_bf16_addr,
            residual_out_bf16_addr,
            layer_input_bf16_addr,
            eps,
            nbytes,
            world_size,
            rank,
            hca_count,
            recv_base,
            flag_base,
            send_base,
            ctrl_base,
            slot_bytes,
            epoch_addr,
            stage_counter_addr,
            tail_counter_addr,
            poison_addr,
            spin_limit);
    };
    if (nbytes == rows * 5120u * 2u) {
        return launch(roce_oneshot_allreduce_mhc_post_collapse_norm_kernel<5120, true>, 320u);
    }
    if (nbytes == rows * 4096u * 2u) {
        return launch(roce_oneshot_allreduce_mhc_post_collapse_norm_kernel<4096, true>, 256u);
    }
    return (int)cudaErrorInvalidValue;
}

int dsv4_comm_launch_allreduce_mhc_post_update(
    uint64_t x_bf16_addr,
    uint64_t residual_bf16_addr,
    uint64_t comb_f32_addr,
    uint64_t post_f32_addr,
    uint64_t residual_out_bf16_addr,
    uint32_t rows,
    uint32_t nbytes,
    int world_size,
    int rank,
    int hca_count,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    uint64_t slot_bytes,
    uint64_t epoch_addr,
    uint64_t stage_counter_addr,
    uint64_t tail_counter_addr,
    uint64_t poison_addr,
    uint32_t spin_limit,
    uint64_t stream_raw) {
    if (rows == 0u || rows > 32u) {
        return (int)cudaErrorInvalidValue;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    auto launch = [&](auto kernel, uint32_t threads) -> int {
        return (int)roce_launch_pdl(
            kernel,
            dim3(rows),
            dim3(threads),
            0,
            stream,
            x_bf16_addr,
            residual_bf16_addr,
            comb_f32_addr,
            post_f32_addr,
            0ull,
            0ull,
            residual_out_bf16_addr,
            0ull,
            0.0f,
            nbytes,
            world_size,
            rank,
            hca_count,
            recv_base,
            flag_base,
            send_base,
            ctrl_base,
            slot_bytes,
            epoch_addr,
            stage_counter_addr,
            tail_counter_addr,
            poison_addr,
            spin_limit);
    };
    if (nbytes == rows * 5120u * 2u) {
        return launch(roce_oneshot_allreduce_mhc_post_collapse_norm_kernel<5120, false>, 320u);
    }
    if (nbytes == rows * 4096u * 2u) {
        return launch(roce_oneshot_allreduce_mhc_post_collapse_norm_kernel<4096, false>, 256u);
    }
    return (int)cudaErrorInvalidValue;
}

int dsv4_comm_launch_allreduce_mhc_piggyback_post_collapse_norm(
    uint64_t x_bf16_addr,
    uint64_t residual_bf16_addr,
    uint64_t mhc_part_f32_addr,
    uint64_t hc_scale_f32_addr,
    uint64_t hc_base_f32_addr,
    uint64_t norm_w_bf16_addr,
    uint64_t residual_out_bf16_addr,
    uint64_t layer_input_bf16_addr,
    float eps,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    uint32_t rows,
    uint32_t nbytes,
    int world_size,
    int rank,
    int hca_count,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    uint64_t slot_bytes,
    uint64_t epoch_addr,
    uint64_t stage_counter_addr,
    uint64_t tail_counter_addr,
    uint64_t poison_addr,
    uint32_t spin_limit,
    uint64_t stream_raw) {
    if (rows == 0u || rows > 32u || sinkhorn_iters <= 0 ||
        static_cast<uint64_t>(nbytes) > slot_bytes) {
        return (int)cudaErrorInvalidValue;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    auto launch = [&](auto kernel, uint32_t threads) -> int {
        return (int)roce_launch_pdl(
            kernel,
            dim3(rows),
            dim3(threads),
            0,
            stream,
            x_bf16_addr,
            residual_bf16_addr,
            mhc_part_f32_addr,
            hc_scale_f32_addr,
            hc_base_f32_addr,
            norm_w_bf16_addr,
            residual_out_bf16_addr,
            layer_input_bf16_addr,
            eps,
            rms_eps,
            hc_eps,
            hc_post_alpha,
            sinkhorn_iters,
            nbytes,
            world_size,
            rank,
            hca_count,
            recv_base,
            flag_base,
            send_base,
            ctrl_base,
            slot_bytes,
            epoch_addr,
            stage_counter_addr,
            tail_counter_addr,
            poison_addr,
            spin_limit);
    };
    if (nbytes == rows * static_cast<uint32_t>(5120 * 2 + kFusedMhcPartBytesPerRow)) {
        return launch(roce_oneshot_allreduce_mhc_piggyback_post_collapse_norm_kernel<5120>, 320u);
    }
    if (nbytes == rows * static_cast<uint32_t>(4096 * 2 + kFusedMhcPartBytesPerRow)) {
        return launch(roce_oneshot_allreduce_mhc_piggyback_post_collapse_norm_kernel<4096>, 256u);
    }
    return (int)cudaErrorInvalidValue;
}

int dsv4_comm_launch_pipelined_allreduce_mhc_prefill(
    uint64_t x_bf16_addr,
    uint64_t residual_bf16_addr,
    uint64_t comb_f32_addr,
    uint64_t post_f32_addr,
    uint64_t pre_f32_addr,
    uint64_t norm_w_bf16_addr,
    uint64_t residual_out_bf16_addr,
    uint64_t layer_input_bf16_addr,
    uint64_t hc_fn_f32_addr,
    uint64_t hc_scale_f32_addr,
    uint64_t hc_base_f32_addr,
    uint64_t out_pre_f32_addr,
    uint64_t out_post_f32_addr,
    uint64_t out_comb_f32_addr,
    uint64_t out_mhc_part_f32_addr,
    int fn_tp_sharded,
    uint32_t rows,
    int hidden,
    float rms_eps,
    float hc_eps,
    float hc_post_alpha,
    int sinkhorn_iters,
    int world_size,
    int rank,
    int hca_count,
    uint64_t recv_base,
    uint64_t flag_base,
    uint64_t send_base,
    uint64_t ctrl_base,
    uint64_t slot_bytes,
    uint64_t epoch_addr,
    uint64_t stage_counters_base,
    uint64_t tail_counter_addr,
    uint64_t tile_counters_base,
    uint64_t kpart_f32_addr,
    uint64_t poison_addr,
    uint32_t spin_limit,
    uint64_t stream_raw) {
    if (hidden != 5120 && hidden != 4096) {
        return (int)cudaErrorInvalidValue;
    }
    const uint32_t tiles = (hidden == 4096) ? 15u : 12u;
    const uint32_t grid = tiles * kPrefillMhcKSplits;
    const uint64_t chunk_rows = static_cast<uint64_t>(tiles) * static_cast<uint64_t>(kPrefillMhcTileRows);
    const uint64_t min_slot_bytes = chunk_rows * static_cast<uint64_t>(hidden) * 2ULL;
    if (rows == 0u || slot_bytes < min_slot_bytes || tile_counters_base == 0ULL ||
        kpart_f32_addr == 0ULL) {
        return (int)cudaErrorInvalidValue;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    auto launch = [&](auto kernel) -> int {
        return (int)roce_launch_pdl(
            kernel,
            dim3(grid),
            dim3(kPrefillMhcThreads),
            0,
            stream,
            x_bf16_addr,
            residual_bf16_addr,
            comb_f32_addr,
            post_f32_addr,
            pre_f32_addr,
            norm_w_bf16_addr,
            residual_out_bf16_addr,
            layer_input_bf16_addr,
            hc_fn_f32_addr,
            hc_scale_f32_addr,
            hc_base_f32_addr,
            out_pre_f32_addr,
            out_post_f32_addr,
            out_comb_f32_addr,
            out_mhc_part_f32_addr,
            rows,
            rms_eps,
            hc_eps,
            hc_post_alpha,
            sinkhorn_iters,
            world_size,
            rank,
            hca_count,
            recv_base,
            flag_base,
            send_base,
            ctrl_base,
            slot_bytes,
            epoch_addr,
            stage_counters_base,
            tail_counter_addr,
            tile_counters_base,
            kpart_f32_addr,
            poison_addr,
            spin_limit);
    };
    if (hc_fn_f32_addr == 0ULL) {
        if (fn_tp_sharded != 0) {
            return (int)cudaErrorInvalidValue;
        }
        return (hidden == 4096)
                   ? launch(roce_pipelined_allreduce_mhc_prefill_kernel<0, 4096>)
                   : launch(roce_pipelined_allreduce_mhc_prefill_kernel<0, 5120>);
    }
    if ((hc_fn_f32_addr & 15ULL) != 0ULL) {
        return (int)cudaErrorInvalidValue;
    }
    if (fn_tp_sharded != 0) {
        if (world_size != 2 || out_mhc_part_f32_addr == 0ULL ||
            (out_mhc_part_f32_addr & 15ULL) != 0ULL) {
            return (int)cudaErrorInvalidValue;
        }
        return (hidden == 4096)
                   ? launch(roce_pipelined_allreduce_mhc_prefill_kernel<2, 4096>)
                   : launch(roce_pipelined_allreduce_mhc_prefill_kernel<2, 5120>);
    }
    if (sinkhorn_iters <= 0 || hc_scale_f32_addr == 0ULL || hc_base_f32_addr == 0ULL ||
        out_pre_f32_addr == 0ULL || out_post_f32_addr == 0ULL || out_comb_f32_addr == 0ULL) {
        return (int)cudaErrorInvalidValue;
    }
    return (hidden == 4096)
               ? launch(roce_pipelined_allreduce_mhc_prefill_kernel<1, 4096>)
               : launch(roce_pipelined_allreduce_mhc_prefill_kernel<1, 5120>);
}

int dsv4_comm_preload_mhc(void) {
    const void *funcs[] = {
        reinterpret_cast<const void *>(roce_oneshot_allreduce_mhc_post_collapse_norm_kernel<5120, true>),
        reinterpret_cast<const void *>(roce_oneshot_allreduce_mhc_post_collapse_norm_kernel<4096, true>),
        reinterpret_cast<const void *>(roce_oneshot_allreduce_mhc_post_collapse_norm_kernel<5120, false>),
        reinterpret_cast<const void *>(roce_oneshot_allreduce_mhc_post_collapse_norm_kernel<4096, false>),
        reinterpret_cast<const void *>(roce_oneshot_allreduce_mhc_piggyback_post_collapse_norm_kernel<5120>),
        reinterpret_cast<const void *>(roce_oneshot_allreduce_mhc_piggyback_post_collapse_norm_kernel<4096>),
        reinterpret_cast<const void *>(roce_pipelined_allreduce_mhc_prefill_kernel<0, 5120>),
        reinterpret_cast<const void *>(roce_pipelined_allreduce_mhc_prefill_kernel<1, 5120>),
        reinterpret_cast<const void *>(roce_pipelined_allreduce_mhc_prefill_kernel<2, 5120>),
        reinterpret_cast<const void *>(roce_pipelined_allreduce_mhc_prefill_kernel<0, 4096>),
        reinterpret_cast<const void *>(roce_pipelined_allreduce_mhc_prefill_kernel<1, 4096>),
        reinterpret_cast<const void *>(roce_pipelined_allreduce_mhc_prefill_kernel<2, 4096>),
    };
    return preload_func_list(funcs, sizeof(funcs) / sizeof(funcs[0]));
}

} // extern "C"
