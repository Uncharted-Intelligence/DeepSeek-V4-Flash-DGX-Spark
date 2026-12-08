// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence
// Single-launch persistent TP-sharded greedy DSV4 Markov walk with inline 16 B/req RoCE AG.
//
// Eliminates all 5 host `stream.sync()` calls, 5 D2H + 4 H2D transfers, 1-CTA LSE scans, and
// full `draft_markov_bias` DRAM round-trips from Mode 0 drafting:
// - Step 0: when `step0_bias_bf16 != NULL` (side-stream overlapped during `drafter.head`), scans
//   `base_logits + step0_bias` across all resident CTAs in parallel (<2 us); otherwise computes
//   step 0 inline from `anchor_tokens_dev`.
// - Steps `1..max_n_spec-1`: looks up `markov_embed_bf16[picked[r]]` into SMEM, streams
//   `markov_head_weights` ONCE across all active requests in the batch (BF16 exact or optional
//   Stage-B FP8 E4M3 `16.5 MiB < 24 MiB` GB10 L2!), fuses `base_logits + bias` into 32-lane
//   batched online `(argmax, max, LSE)` reduction, and exchanges 16 B/req inline over RoCEv2.
// - Combines TP shard partials in strict rank order `0..world_size-1` in FP64 (bit-exact match
//   to Rust `combine_tp_markov_reduce`) so all TP ranks receive bit-identical `out_tokens_dev`
//   and `out_log_q_max_dev` for deterministic CPU `ConfGateConfig::compute_batch_caps`.
// - Supports ragged per-request `req_n_spec_dev` & `req_row_offsets_dev` (`EdgeAgent` `B <= 8`,
//   generalized up to `kMarkovMaxReqs = 32`), zero spills, zero TF32, 100% CUDA-graph capturable.

#include "roce_device.cuh"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>

#include <atomic>

namespace {

constexpr int kMarkovThreads = 256;
constexpr int kMarkovWarps = 8;
constexpr int kMarkovMaxReqs = 32;
constexpr int kMarkovMaxBlocks = 96;
constexpr int kMarkovFastRank = 256;

struct alignas(16) MarkovBlockPartial {
    int32_t id;
    float m;
    float s;
    uint32_t pad;
};

struct alignas(16) MarkovShardWire {
    int32_t argmax_id;
    float max_logit;
    float lse;
    uint32_t pad;
};

struct alignas(16) MarkovScratchLayout {
    uint32_t arrive_cnt;
    uint32_t release_gen;
    uint32_t aborted;
    uint32_t pad0;
    uint32_t picked_tok[kMarkovMaxReqs];
    int32_t req_n_spec[kMarkovMaxReqs];
    int32_t req_row_off[kMarkovMaxReqs];
    MarkovBlockPartial partials[kMarkovMaxBlocks][kMarkovMaxReqs];
};

static_assert(sizeof(MarkovScratchLayout) <= 65536, "MarkovScratchLayout must fit in 64 KiB");

// Static capture-safe scratch for `NoopComm` (TP=1); `RoceOneshotComm` passes its own per-instance
// `markov_scratch_dev` so multi-rank loopback tests on one GPU never alias.
__device__ MarkovScratchLayout g_noop_markov_scratch;

__device__ __forceinline__ void online_lse_push(
    float v, int idx, float &best_m, float &sum_e, int &best_i) {
    if (!isfinite(v)) return;
    if (v > best_m || (v == best_m && idx < best_i)) {
        if (best_m > -INFINITY) {
            sum_e = sum_e * expf(best_m - v) + 1.0f;
        } else {
            sum_e = 1.0f;
        }
        best_m = v;
        best_i = idx;
    } else if (best_m > -INFINITY) {
        sum_e += expf(v - best_m);
    }
}

__device__ __forceinline__ void online_lse_merge(
    float om, float os, int oi, float &m, float &s, int &i) {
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

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void warp_reduce_online_lse(float &m, float &s, int &i) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, m, off);
        const float os = __shfl_xor_sync(0xffffffffu, s, off);
        const int oi = __shfl_xor_sync(0xffffffffu, i, off);
        online_lse_merge(om, os, oi, m, s, i);
    }
}

// Zero-FP32 bit-exact FP8x2 E4M3 -> BF16x2 conversion (scale = 1.0):
// Every finite FP8 E4M3 value is normal in FP16 (`exp_f16 in [6..23]`, low 7 mantissa bits == 0).
// Shifting right by 3 into BF16 yields exact `x * 2^-112`; multiplying by `2^+112` (`0x77807780u`)
// restores 100% bit-exact BF16x2 in 3 instructions (preserving ±0.0 branchlessly).
__device__ __forceinline__ uint32_t fp8x2_exact_bf16x2(uint16_t fp8x2) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(fp8x2));
    const uint32_t raw_bf2 = (h2 & 0x80008000u) | ((h2 >> 3) & 0x0FFF0FFFu);
    const uint32_t sc_bits = 0x77807780u; // {2^112, 2^112} in BF16x2
    const __nv_bfloat162 out = __hmul2(
        *reinterpret_cast<const __nv_bfloat162 *>(&raw_bf2),
        *reinterpret_cast<const __nv_bfloat162 *>(&sc_bits));
    return *reinterpret_cast<const uint32_t *>(&out);
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

struct MarkovKernelParams {
    uint64_t base_logits_bf16;
    uint64_t step0_bias_bf16;
    uint64_t anchor_tokens_dev;
    uint64_t markov_embed_bf16;
    uint64_t markov_head_weights;
    uint64_t markov_head_scales;
    uint64_t req_n_spec_dev;
    uint64_t req_row_offsets_dev;
    uint64_t out_tokens_dev;
    uint64_t out_log_q_max_dev;
    uint64_t scratch_dev;
    int32_t num_reqs;
    int32_t max_n_spec;
    int32_t markov_rank;
    int32_t vocab_size;
    int32_t vocab_offset;
    int32_t local_vocab;
    Dsv4RoceDeviceDesc roce;
};

__device__ __forceinline__ int compute_valid_cols(const MarkovKernelParams &p) {
    if (p.vocab_offset >= p.vocab_size) return 0;
    const int rem = p.vocab_size - p.vocab_offset;
    return (p.local_vocab < rem) ? p.local_vocab : rem;
}

__device__ __forceinline__ bool markov_step_ready(
    int step,
    int num_reqs,
    uint32_t poisoned,
    const MarkovScratchLayout *scratch,
    uint32_t *sm_picked) {
    if (step > 0) {
        if (static_cast<int>(threadIdx.x) < num_reqs) {
            sm_picked[threadIdx.x] = scratch->picked_tok[threadIdx.x];
        }
        __syncthreads();
        return scratch->aborted == 0u;
    }
    return poisoned == 0u;
}

template <int kWarpStride>
__device__ __forceinline__ void cta_reduce_online_lse(
    float bm,
    float se,
    int bi,
    float *sm_red_m,
    float *sm_red_s,
    int *sm_red_i,
    MarkovBlockPartial *out_partial) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    warp_reduce_online_lse(bm, se, bi);
    if (lane == 0) {
        sm_red_m[warp * kWarpStride] = bm;
        sm_red_s[warp * kWarpStride] = se;
        sm_red_i[warp * kWarpStride] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        float fm = sm_red_m[0];
        float fs = sm_red_s[0];
        int fi = sm_red_i[0];
        #pragma unroll
        for (int w = 1; w < kMarkovWarps; ++w) {
            online_lse_merge(
                sm_red_m[w * kWarpStride], sm_red_s[w * kWarpStride],
                sm_red_i[w * kWarpStride], fm, fs, fi);
        }
        *out_partial = {fi, fm, fs, 0u};
    }
    __syncthreads();
}

__device__ __forceinline__ int init_markov_tile8_meta(
    const MarkovKernelParams &p,
    int step,
    int r0,
    int tile_n,
    const int32_t *sm_req_n_spec,
    const int32_t *sm_req_row_off,
    const uint32_t *sm_picked,
    uint32_t *sm_tile_tok,
    int32_t *sm_tile_row_base) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 8) {
        if (tid < tile_n && step < sm_req_n_spec[r0 + tid]) {
            uint32_t tk = sm_picked[r0 + tid];
            if (tk >= static_cast<uint32_t>(p.vocab_size)) {
                tk = static_cast<uint32_t>(p.vocab_size - 1);
            }
            sm_tile_tok[tid] = tk;
            sm_tile_row_base[tid] = sm_req_row_off[r0 + tid] + step;
        } else {
            sm_tile_tok[tid] = 0u;
            sm_tile_row_base[tid] = -1;
        }
    }
    __syncthreads();

    int active_mask = 0;
    #pragma unroll
    for (int ri = 0; ri < 8; ++ri) {
        if (sm_tile_row_base[ri] >= 0) {
            active_mask |= (1 << ri);
        }
    }
    return active_mask;
}

__device__ __forceinline__ void reduce_markov_tile8_warps_to_scratch(
    int bid,
    int r0,
    int tile_n,
    const int32_t *sm_tile_row_base,
    const float (&sm_tile_m)[kMarkovWarps][8],
    const float (&sm_tile_s)[kMarkovWarps][8],
    const int (&sm_tile_i)[kMarkovWarps][8],
    MarkovScratchLayout *scratch) {
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < tile_n) {
        if (sm_tile_row_base[tid] < 0) {
            scratch->partials[bid][r0 + tid] = {INT_MAX, -INFINITY, 0.0f, 0u};
        } else {
            float fm = sm_tile_m[0][tid];
            float fs = sm_tile_s[0][tid];
            int fi = sm_tile_i[0][tid];
            #pragma unroll
            for (int w = 1; w < kMarkovWarps; ++w) {
                online_lse_merge(
                    sm_tile_m[w][tid], sm_tile_s[w][tid], sm_tile_i[w][tid],
                    fm, fs, fi);
            }
            scratch->partials[bid][r0 + tid] = {fi, fm, fs, 0u};
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void init_markov_req_meta(
    const MarkovKernelParams &p,
    MarkovScratchLayout *scratch,
    uint32_t poisoned,
    int32_t *sm_req_n_spec,
    int32_t *sm_req_row_off,
    uint32_t *sm_picked) {
    const int tid = static_cast<int>(threadIdx.x);
    const int bid = static_cast<int>(blockIdx.x);
    if (tid < p.num_reqs) {
        int32_t kr = p.max_n_spec;
        if (p.req_n_spec_dev != 0ULL) {
            kr = reinterpret_cast<const int32_t *>(p.req_n_spec_dev)[tid];
            if (kr < 0) kr = 0;
            if (kr > p.max_n_spec) kr = p.max_n_spec;
        }
        int32_t roff = tid * p.max_n_spec;
        if (p.req_row_offsets_dev != 0ULL) {
            roff = reinterpret_cast<const int32_t *>(p.req_row_offsets_dev)[tid];
        }
        sm_req_n_spec[tid] = kr;
        sm_req_row_off[tid] = roff;
        uint32_t anc = 0u;
        if (p.anchor_tokens_dev != 0ULL) {
            anc = reinterpret_cast<const uint32_t *>(p.anchor_tokens_dev)[tid];
        }
        sm_picked[tid] = anc;
        if (bid == 0) {
            scratch->req_n_spec[tid] = kr;
            scratch->req_row_off[tid] = roff;
            scratch->picked_tok[tid] = anc;
        }
    }
    if (bid == 0 && tid == 0) {
        scratch->aborted = poisoned;
    }
    __syncthreads();
}

template <int kWarpStride>
__device__ __forceinline__ void markov_step0_bias_scan(
    const MarkovKernelParams &p,
    const __nv_bfloat16 *base_logits,
    const __nv_bfloat16 *step0_bias,
    int valid_cols,
    const int32_t *sm_req_n_spec,
    const int32_t *sm_req_row_off,
    MarkovScratchLayout *scratch,
    float *sm_red_m,
    float *sm_red_s,
    int *sm_red_i) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid = static_cast<int>(blockIdx.x);
    const int gdim = static_cast<int>(gridDim.x);
    const int total_threads = gdim * kMarkovThreads;
    const int global_tid = bid * kMarkovThreads + tid;

    for (int r = 0; r < p.num_reqs; ++r) {
        float best_m = -INFINITY;
        float sum_e = 0.0f;
        int best_i = INT_MAX;
        if (0 < sm_req_n_spec[r] && valid_cols > 0) {
            const __nv_bfloat16 *brow =
                base_logits + static_cast<size_t>(sm_req_row_off[r]) * p.local_vocab;
            const __nv_bfloat16 *arow =
                step0_bias + static_cast<size_t>(r) * p.local_vocab;
            const bool vec8 =
                ((valid_cols & 7) == 0) &&
                ((reinterpret_cast<uintptr_t>(brow) & 15u) == 0u) &&
                ((reinterpret_cast<uintptr_t>(arow) & 15u) == 0u);
            if (vec8) {
                const int cols8 = valid_cols >> 3;
                const uint4 *bv = reinterpret_cast<const uint4 *>(brow);
                const uint4 *av = reinterpret_cast<const uint4 *>(arow);
                for (int j = global_tid; j < cols8; j += total_threads) {
                    const uint4 bq = bv[j];
                    const uint4 aq = av[j];
                    const __nv_bfloat162 *bp = reinterpret_cast<const __nv_bfloat162 *>(&bq);
                    const __nv_bfloat162 *ap = reinterpret_cast<const __nv_bfloat162 *>(&aq);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 bf = __bfloat1622float2(bp[k]);
                        const float2 af = __bfloat1622float2(ap[k]);
                        const int col = j * 8 + k * 2;
                        online_lse_push(bf.x + af.x, col, best_m, sum_e, best_i);
                        online_lse_push(bf.y + af.y, col + 1, best_m, sum_e, best_i);
                    }
                }
            } else {
                for (int c = global_tid; c < valid_cols; c += total_threads) {
                    const float v = __bfloat162float(brow[c]) + __bfloat162float(arow[c]);
                    online_lse_push(v, c, best_m, sum_e, best_i);
                }
            }
        }
        cta_reduce_online_lse<kWarpStride>(
            best_m, sum_e, best_i, sm_red_m, sm_red_s, sm_red_i, &scratch->partials[bid][r]);
    }
}

__device__ __forceinline__ void markov_reduce_and_exchange_step(
    const MarkovKernelParams &p,
    int step,
    const int32_t *sm_req_n_spec,
    MarkovScratchLayout *scratch,
    dsv4_comm::RoceDeviceState &roce_st,
    uint32_t *out_tokens,
    float *out_lqm) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gdim = static_cast<int>(gridDim.x);
    const bool multi_rank = (p.roce.world_size > 1u);

    uint32_t next_seq = roce_st.seq;
    MarkovShardWire *send_wire = nullptr;
    if (multi_rank) {
        next_seq = roce_st.seq + 1u;
        roce_st.seq = next_seq;
        send_wire = reinterpret_cast<MarkovShardWire *>(
            dsv4_comm::roce_dev_send_slot(p.roce, next_seq));
    }

    for (int r = warp; r < p.num_reqs; r += kMarkovWarps) {
        const bool active = (step < sm_req_n_spec[r]);
        float fm = -INFINITY;
        float fs = 0.0f;
        int fi = INT_MAX;
        if (active) {
            for (int b = lane; b < gdim; b += 32) {
                const MarkovBlockPartial bp = scratch->partials[b][r];
                online_lse_merge(bp.m, bp.s, bp.id, fm, fs, fi);
            }
            warp_reduce_online_lse(fm, fs, fi);
        }
        if (lane == 0) {
            const int32_t global_id =
                (fi == INT_MAX) ? p.vocab_offset : (p.vocab_offset + fi);
            const float shard_lse =
                (active && fs > 0.0f) ? (fm + logf(fs)) : fm;
            if (multi_rank) {
                send_wire[r] = active
                    ? MarkovShardWire{global_id, fm, shard_lse, 0u}
                    : MarkovShardWire{0, -INFINITY, -INFINITY, 0u};
            } else {
                const int out_idx = r * p.max_n_spec + step;
                if (active && isfinite(fm) && isfinite(shard_lse)) {
                    const uint32_t picked =
                        (global_id >= 0) ? static_cast<uint32_t>(global_id) : 0u;
                    out_tokens[out_idx] = picked;
                    out_lqm[out_idx] = static_cast<float>(
                        static_cast<double>(fm) - static_cast<double>(shard_lse));
                    scratch->picked_tok[r] = picked;
                } else {
                    out_tokens[out_idx] = 0u;
                    out_lqm[out_idx] = 0.0f;
                    scratch->picked_tok[r] = 0u;
                }
            }
        }
    }

    if (!multi_rank) {
        return;
    }

    __syncthreads();
    if (tid == 0) {
        dsv4_comm::detail::cta0_ring_doorbell(
            p.roce, next_seq, static_cast<uint32_t>(p.num_reqs) * 16u);
    }
    __syncthreads();
    dsv4_comm::detail::cta0_poll_peer_flags(p.roce, next_seq);
    __syncthreads();

    const uint32_t poisoned = dsv4_comm::detail::ld_relaxed_gpu_u32(p.roce.poison_addr);
    if (poisoned != 0u) {
        roce_st.poisoned = poisoned;
        if (tid == 0) {
            scratch->aborted = poisoned;
        }
        __syncthreads();
        return;
    }

    if (tid < p.num_reqs) {
        const int r = tid;
        const int out_idx = r * p.max_n_spec + step;
        if (step >= sm_req_n_spec[r]) {
            out_tokens[out_idx] = 0u;
            out_lqm[out_idx] = 0.0f;
            scratch->picked_tok[r] = 0u;
        } else {
            float best_max = -INFINITY;
            uint32_t best_id = UINT32_MAX;
            double max_lse = -INFINITY;

            for (uint32_t src = 0u; src < p.roce.world_size; ++src) {
                int32_t rid;
                float rmax;
                float rlse;
                if (src == p.roce.rank) {
                    rid = send_wire[r].argmax_id;
                    rmax = send_wire[r].max_logit;
                    rlse = send_wire[r].lse;
                } else {
                    const uint64_t peer_addr =
                        dsv4_comm::roce_dev_recv_slot(p.roce, next_seq, src) +
                        static_cast<uint64_t>(r) * 16ULL;
                    rid = static_cast<int32_t>(
                        dsv4_comm::detail::ld_relaxed_sys_u32(peer_addr));
                    rmax = __uint_as_float(
                        dsv4_comm::detail::ld_relaxed_sys_u32(peer_addr + 4ULL));
                    rlse = __uint_as_float(
                        dsv4_comm::detail::ld_relaxed_sys_u32(peer_addr + 8ULL));
                }
                const uint32_t uid = (rid >= 0) ? static_cast<uint32_t>(rid) : 0u;
                if (isfinite(rmax) &&
                    (rmax > best_max || (rmax == best_max && uid < best_id))) {
                    best_max = rmax;
                    best_id = uid;
                }
                if (isfinite(rlse)) {
                    const double lse64 = static_cast<double>(rlse);
                    if (lse64 > max_lse) {
                        max_lse = lse64;
                    }
                }
            }

            if (isfinite(best_max) && isfinite(max_lse) && best_id != UINT32_MAX) {
                double exp_sum = 0.0;
                for (uint32_t src = 0u; src < p.roce.world_size; ++src) {
                    float rlse;
                    if (src == p.roce.rank) {
                        rlse = send_wire[r].lse;
                    } else {
                        const uint64_t peer_addr =
                            dsv4_comm::roce_dev_recv_slot(p.roce, next_seq, src) +
                            static_cast<uint64_t>(r) * 16ULL;
                        rlse = __uint_as_float(
                            dsv4_comm::detail::ld_relaxed_sys_u32(peer_addr + 8ULL));
                    }
                    if (isfinite(rlse)) {
                        exp_sum += exp(static_cast<double>(rlse) - max_lse);
                    }
                }
                const float full_lse = static_cast<float>(max_lse + log(exp_sum));
                out_tokens[out_idx] = best_id;
                out_lqm[out_idx] = best_max - full_lse;
                scratch->picked_tok[r] = best_id;
            } else {
                out_tokens[out_idx] = 0u;
                out_lqm[out_idx] = 0.0f;
                scratch->picked_tok[r] = 0u;
            }
        }
    }
    __syncthreads();
}

__device__ __forceinline__ bool markov_step_finish_and_exchange(
    const MarkovKernelParams &p,
    int step,
    int bid,
    uint64_t arrive_addr,
    uint64_t release_addr,
    uint32_t &barrier_gen,
    const int32_t *sm_req_n_spec,
    MarkovScratchLayout *scratch,
    dsv4_comm::RoceDeviceState &roce_st,
    uint32_t *out_tokens,
    float *out_lqm) {
    // Barrier A: all CTAs have written their per-CTA `(id, m, s)` partials.
    dsv4_comm::detail::gpu_grid_barrier(arrive_addr, release_addr, barrier_gen);

    // On the final step, non-CTA0 blocks are completely done (no Barrier B needed).
    if (step + 1 == p.max_n_spec && bid != 0) {
        return false;
    }

    if (bid == 0) {
        markov_reduce_and_exchange_step(
            p, step, sm_req_n_spec, scratch, roce_st, out_tokens, out_lqm);
    }

    // Barrier B: broadcast `scratch->picked_tok` (and `aborted`) to all CTAs for `step + 1`.
    if (step + 1 < p.max_n_spec) {
        dsv4_comm::detail::gpu_grid_barrier(arrive_addr, release_addr, barrier_gen);
    }
    return true;
}
template <int kReqTile, bool kFp8>
__global__ void __launch_bounds__(kMarkovThreads, 2) markov_walk_generic_kernel(
    MarkovKernelParams p) {
    MarkovScratchLayout *scratch =
        (p.scratch_dev != 0ULL) ? reinterpret_cast<MarkovScratchLayout *>(p.scratch_dev)
                                : &g_noop_markov_scratch;
    const uint64_t arrive_addr = reinterpret_cast<uint64_t>(&scratch->arrive_cnt);
    const uint64_t release_addr = reinterpret_cast<uint64_t>(&scratch->release_gen);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid = static_cast<int>(blockIdx.x);
    const int gdim = static_cast<int>(gridDim.x);

    // Load monotonic barrier generation ONCE at entry (all CTAs see the exact same gen).
    uint32_t barrier_gen = dsv4_comm::detail::ld_acquire_gpu_u32(release_addr);
    dsv4_comm::RoceDeviceState roce_st = dsv4_comm::roce_dev_begin(p.roce);

    __shared__ float sm_red_m[kMarkovWarps];
    __shared__ float sm_red_s[kMarkovWarps];
    __shared__ int sm_red_i[kMarkovWarps];
    __shared__ int32_t sm_req_n_spec[kMarkovMaxReqs];
    __shared__ int32_t sm_req_row_off[kMarkovMaxReqs];
    __shared__ uint32_t sm_picked[kMarkovMaxReqs];

    init_markov_req_meta(p, scratch, roce_st.poisoned, sm_req_n_spec, sm_req_row_off, sm_picked);

    const int valid_cols = compute_valid_cols(p);
    const __nv_bfloat16 *base_logits = reinterpret_cast<const __nv_bfloat16 *>(p.base_logits_bf16);
    const __nv_bfloat16 *step0_bias = reinterpret_cast<const __nv_bfloat16 *>(p.step0_bias_bf16);
    const __nv_bfloat16 *markov_embed = reinterpret_cast<const __nv_bfloat16 *>(p.markov_embed_bf16);
    const __nv_bfloat16 *head_bf16 = reinterpret_cast<const __nv_bfloat16 *>(p.markov_head_weights);
    const uint8_t *head_fp8 = reinterpret_cast<const uint8_t *>(p.markov_head_weights);
    const float *head_scales = reinterpret_cast<const float *>(p.markov_head_scales);
    uint32_t *out_tokens = reinterpret_cast<uint32_t *>(p.out_tokens_dev);
    float *out_lqm = reinterpret_cast<float *>(p.out_log_q_max_dev);

    const int total_warps = gdim * kMarkovWarps;
    const int global_warp = bid * kMarkovWarps + warp;

    for (int step = 0; step < p.max_n_spec; ++step) {
        if (!markov_step_ready(step, p.num_reqs, roce_st.poisoned, scratch, sm_picked)) {
            return;
        }

        if (step == 0 && step0_bias != nullptr) {
            markov_step0_bias_scan<1>(
                p, base_logits, step0_bias, valid_cols, sm_req_n_spec, sm_req_row_off,
                scratch, sm_red_m, sm_red_s, sm_red_i);
        } else {
            // Fused Markov step: stream `markov_head_weights` ONCE per tile of `<= kReqTile`
            // active requests, computing `base_logits + bf16_round(head[v] . emb[prev_tok])`
            // directly into 32-lane batched online `(argmax, max, LSE)` with ZERO DRAM bias buffer.
            for (int r0 = 0; r0 < p.num_reqs; r0 += kReqTile) {
                const int tile_n =
                    ((p.num_reqs - r0) < kReqTile) ? (p.num_reqs - r0) : kReqTile;
                int active_mask = 0;
                int row_base_idx[kReqTile];
                uint32_t tok_idx[kReqTile];
                #pragma unroll
                for (int ri = 0; ri < kReqTile; ++ri) {
                    if (ri < tile_n && step < sm_req_n_spec[r0 + ri]) {
                        active_mask |= (1 << ri);
                        row_base_idx[ri] = sm_req_row_off[r0 + ri] + step;
                        uint32_t tk = sm_picked[r0 + ri];
                        if (tk >= static_cast<uint32_t>(p.vocab_size)) {
                            tk = static_cast<uint32_t>(p.vocab_size - 1);
                        }
                        tok_idx[ri] = tk;
                    } else {
                        row_base_idx[ri] = 0;
                        tok_idx[ri] = 0u;
                    }
                }

                if (active_mask == 0 || valid_cols == 0) {
                    if (tid < tile_n) {
                        scratch->partials[bid][r0 + tid] = {INT_MAX, -INFINITY, 0.0f, 0u};
                    }
                    __syncthreads();
                    continue;
                }

                float best_m[kReqTile];
                float sum_e[kReqTile];
                int best_i[kReqTile];
                float pend_logit[kReqTile];
                int pend_v = 0;
                int buf_cnt = 0;
                #pragma unroll
                for (int ri = 0; ri < kReqTile; ++ri) {
                    best_m[ri] = -INFINITY;
                    sum_e[ri] = 0.0f;
                    best_i[ri] = INT_MAX;
                    pend_logit[ri] = -INFINITY;
                }

                for (int v = global_warp; v < valid_cols; v += total_warps) {
                    float acc[kReqTile];
                    #pragma unroll
                    for (int ri = 0; ri < kReqTile; ++ri) {
                        acc[ri] = 0.0f;
                    }

                    const size_t wrow_off = static_cast<size_t>(v) * p.markov_rank;
                    for (int k = lane; k < p.markov_rank; k += 32) {
                        float wv;
                        if constexpr (kFp8) {
                            __half_raw hr = __nv_cvt_fp8_to_halfraw(
                                static_cast<__nv_fp8_storage_t>(head_fp8[wrow_off + k]),
                                __NV_E4M3);
                            wv = __half2float(__half(hr));
                        } else {
                            wv = __bfloat162float(head_bf16[wrow_off + k]);
                        }
                        #pragma unroll
                        for (int ri = 0; ri < kReqTile; ++ri) {
                            if ((active_mask & (1 << ri)) != 0) {
                                const float ev = __bfloat162float(
                                    markov_embed[static_cast<size_t>(tok_idx[ri]) *
                                                     p.markov_rank +
                                                 k]);
                                acc[ri] = fmaf(wv, ev, acc[ri]);
                            }
                        }
                    }

                    const float row_scale = kFp8 ? head_scales[v] : 1.0f;
                    const bool take_slot = (lane == buf_cnt);
                    if (take_slot) {
                        pend_v = v;
                    }
                    #pragma unroll
                    for (int ri = 0; ri < kReqTile; ++ri) {
                        if ((active_mask & (1 << ri)) != 0) {
                            const float dot = warp_reduce_sum(acc[ri]) * row_scale;
                            if (take_slot) {
                                const float bias_bf16 =
                                    __bfloat162float(__float2bfloat16_rn(dot));
                                const float base_v = __bfloat162float(
                                    base_logits[static_cast<size_t>(row_base_idx[ri]) *
                                                    p.local_vocab +
                                                v]);
                                pend_logit[ri] = base_v + bias_bf16;
                            }
                        }
                    }

                    ++buf_cnt;
                    if (buf_cnt == 32) {
                        #pragma unroll
                        for (int ri = 0; ri < kReqTile; ++ri) {
                            if ((active_mask & (1 << ri)) != 0) {
                                online_lse_push(
                                    pend_logit[ri], pend_v, best_m[ri], sum_e[ri], best_i[ri]);
                            }
                        }
                        buf_cnt = 0;
                    }
                }

                // Flush partial <32 tail across active lanes in lockstep.
                if (buf_cnt > 0 && lane < buf_cnt) {
                    #pragma unroll
                    for (int ri = 0; ri < kReqTile; ++ri) {
                        if ((active_mask & (1 << ri)) != 0) {
                            online_lse_push(
                                pend_logit[ri], pend_v, best_m[ri], sum_e[ri], best_i[ri]);
                        }
                    }
                }

                // Reduce each request in this tile across the CTA's 8 warps -> `scratch->partials`.
                #pragma unroll
                for (int ri = 0; ri < kReqTile; ++ri) {
                    if (ri >= tile_n) break;
                    if ((active_mask & (1 << ri)) == 0) {
                        if (tid == 0) {
                            scratch->partials[bid][r0 + ri] = {INT_MAX, -INFINITY, 0.0f, 0u};
                        }
                        continue;
                    }
                    cta_reduce_online_lse<1>(
                        best_m[ri], sum_e[ri], best_i[ri], sm_red_m, sm_red_s, sm_red_i,
                        &scratch->partials[bid][r0 + ri]);
                }
            }
        }

        if (!markov_step_finish_and_exchange(
                p, step, bid, arrive_addr, release_addr, barrier_gen,
                sm_req_n_spec, scratch, roce_st, out_tokens, out_lqm)) {
            return;
        }
    }

    // Commit final monotonic `seq` once at exit (CTA 0 thread 0, unpoisoned only).
    dsv4_comm::roce_dev_commit_cta0(p.roce, roce_st);
}

// Tensor Core `mma.m16n8k16` BF16/exact-FP8->BF16 kernel for `B >= 2`, `markov_rank == 256`:
// - Streams `markov_head_weights` ONCE per tile of up to 8 requests (`B=2..8` in 1 pass!)
// - Zero warp-reduce shuffles for the 256-D dot product (exact FP32 accumulation, 0 TF32!)
// - Each thread owns ONLY 2 requests (`r_even = 2*(lane&3)`, `r_odd = r_even+1`), keeping
//   register pressure low (0 B stack, 0 spills, high occupancy) and matching B=1 DRAM/L2 speed!
template <bool kFp8>
__global__ void __launch_bounds__(kMarkovThreads, 2) markov_walk_tc_kernel(
    MarkovKernelParams p) {
    MarkovScratchLayout *scratch =
        (p.scratch_dev != 0ULL) ? reinterpret_cast<MarkovScratchLayout *>(p.scratch_dev)
                                : &g_noop_markov_scratch;
    const uint64_t arrive_addr = reinterpret_cast<uint64_t>(&scratch->arrive_cnt);
    const uint64_t release_addr = reinterpret_cast<uint64_t>(&scratch->release_gen);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;    // 0..7
    const int tid_in_grp = lane & 3;   // 0..3
    const int bid = static_cast<int>(blockIdx.x);
    const int gdim = static_cast<int>(gridDim.x);

    uint32_t barrier_gen = dsv4_comm::detail::ld_acquire_gpu_u32(release_addr);
    dsv4_comm::RoceDeviceState roce_st = dsv4_comm::roce_dev_begin(p.roce);

    // 18.4 KiB per-warp A staging (stride 72 = +8 pad -> 0 bank conflicts on ldmatrix.x4)
    // + 4 KiB embedding cache + tiny warp reduction tables (total ~23.8 KiB -> >=3 CTAs/SM).
    __shared__ alignas(16) uint16_t sm_a[kMarkovWarps][16][72];
    __shared__ alignas(16) uint16_t sm_emb[8][kMarkovFastRank];
    __shared__ uint32_t sm_tile_tok[8];
    __shared__ int32_t sm_tile_row_base[8];
    __shared__ float sm_tile_m[kMarkovWarps][8];
    __shared__ float sm_tile_s[kMarkovWarps][8];
    __shared__ int sm_tile_i[kMarkovWarps][8];
    __shared__ int32_t sm_req_n_spec[kMarkovMaxReqs];
    __shared__ int32_t sm_req_row_off[kMarkovMaxReqs];
    __shared__ uint32_t sm_picked[kMarkovMaxReqs];

    init_markov_req_meta(p, scratch, roce_st.poisoned, sm_req_n_spec, sm_req_row_off, sm_picked);

    const int valid_cols = compute_valid_cols(p);
    const __nv_bfloat16 *base_logits = reinterpret_cast<const __nv_bfloat16 *>(p.base_logits_bf16);
    const __nv_bfloat16 *step0_bias = reinterpret_cast<const __nv_bfloat16 *>(p.step0_bias_bf16);
    const __nv_bfloat16 *markov_embed = reinterpret_cast<const __nv_bfloat16 *>(p.markov_embed_bf16);
    const __nv_bfloat16 *head_bf16 = reinterpret_cast<const __nv_bfloat16 *>(p.markov_head_weights);
    const uint8_t *head_fp8 = reinterpret_cast<const uint8_t *>(p.markov_head_weights);
    const float *head_scales = reinterpret_cast<const float *>(p.markov_head_scales);
    uint32_t *out_tokens = reinterpret_cast<uint32_t *>(p.out_tokens_dev);
    float *out_lqm = reinterpret_cast<float *>(p.out_log_q_max_dev);

    const int total_warps = gdim * kMarkovWarps;
    const int global_warp = bid * kMarkovWarps + warp;
    const int row_in_4 = lane >> 3;    // 0..3
    const int col_seg8 = lane & 7;     // 0..7 (8 elems = 16 B BF16 or 8 B FP8)
    const int ld_r = lane & 15;
    const int ld_c_off = (lane >> 4) << 3;
    const int r_even = tid_in_grp * 2;
    const int r_odd = r_even + 1;

    for (int step = 0; step < p.max_n_spec; ++step) {
        if (!markov_step_ready(step, p.num_reqs, roce_st.poisoned, scratch, sm_picked)) {
            return;
        }

        if (step == 0 && step0_bias != nullptr) {
            markov_step0_bias_scan<8>(
                p, base_logits, step0_bias, valid_cols, sm_req_n_spec, sm_req_row_off,
                scratch, &sm_tile_m[0][0], &sm_tile_s[0][0], &sm_tile_i[0][0]);
        } else {
            for (int r0 = 0; r0 < p.num_reqs; r0 += 8) {
                const int tile_n = ((p.num_reqs - r0) < 8) ? (p.num_reqs - r0) : 8;
                const int active_mask = init_markov_tile8_meta(
                    p, step, r0, tile_n, sm_req_n_spec, sm_req_row_off, sm_picked,
                    sm_tile_tok, sm_tile_row_base);
                if (active_mask == 0 || valid_cols == 0) {
                    if (tid < tile_n) {
                        scratch->partials[bid][r0 + tid] = {INT_MAX, -INFINITY, 0.0f, 0u};
                    }
                    __syncthreads();
                    continue;
                }

                // Stage all 8 embeddings (`8 x 256` BF16 = 4 KiB) via coalesced `uint4`.
                for (int idx = tid; idx < 256; idx += kMarkovThreads) {
                    const int ri = idx >> 5;
                    const int seg = idx & 31;
                    uint4 *edst = reinterpret_cast<uint4 *>(sm_emb[ri]);
                    if ((active_mask & (1 << ri)) != 0) {
                        const uint4 *esrc = reinterpret_cast<const uint4 *>(
                            markov_embed +
                            static_cast<size_t>(sm_tile_tok[ri]) * kMarkovFastRank);
                        edst[seg] = esrc[seg];
                    } else {
                        edst[seg] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }
                __syncthreads();

                // Preload ALL 16 k-tiles of B fragment (`b_frag[16][2]`) into registers ONCE!
                uint32_t b_frag[16][2];
                const uint16_t *emb_row = sm_emb[group_id];
                #pragma unroll
                for (int kt = 0; kt < 16; ++kt) {
                    const uint16_t *eb = emb_row + kt * 16;
                    b_frag[kt][0] = *reinterpret_cast<const uint32_t *>(eb + tid_in_grp * 2);
                    b_frag[kt][1] = *reinterpret_cast<const uint32_t *>(eb + 8 + tid_in_grp * 2);
                }

                const int row_even = sm_tile_row_base[r_even];
                const int row_odd = sm_tile_row_base[r_odd];
                const bool act_even = (row_even >= 0);
                const bool act_odd = (row_odd >= 0);
                const __nv_bfloat16 *base_even =
                    act_even ? (base_logits + static_cast<size_t>(row_even) * p.local_vocab)
                             : nullptr;
                const __nv_bfloat16 *base_odd =
                    act_odd ? (base_logits + static_cast<size_t>(row_odd) * p.local_vocab)
                            : nullptr;

                float bm0 = -INFINITY, se0 = 0.0f;
                int bi0 = INT_MAX;
                float bm1 = -INFINITY, se1 = 0.0f;
                int bi1 = INT_MAX;

                const int num_tiles16 = (valid_cols + 15) >> 4;
                const bool rev = ((step & 1) != 0);
                for (int t_idx = global_warp; t_idx < num_tiles16; t_idx += total_warps) {
                    const int tile = rev ? (num_tiles16 - 1 - t_idx) : t_idx;
                    const int v0 = tile << 4;
                    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;

                    #pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        const int k0 = kb * 64;
                        #pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const int m = s * 4 + row_in_4;
                            const int v = v0 + m;
                            uint4 *dst4 = reinterpret_cast<uint4 *>(sm_a[warp][m]);
                            if (v < valid_cols) {
                                if constexpr (kFp8) {
                                    const uint2 raw = *reinterpret_cast<const uint2 *>(
                                        head_fp8 + static_cast<size_t>(v) * kMarkovFastRank + k0 +
                                        col_seg8 * 8);
                                    uint4 bf4;
                                    bf4.x = fp8x2_exact_bf16x2(static_cast<uint16_t>(raw.x & 0xffffu));
                                    bf4.y = fp8x2_exact_bf16x2(static_cast<uint16_t>(raw.x >> 16));
                                    bf4.z = fp8x2_exact_bf16x2(static_cast<uint16_t>(raw.y & 0xffffu));
                                    bf4.w = fp8x2_exact_bf16x2(static_cast<uint16_t>(raw.y >> 16));
                                    dst4[col_seg8] = bf4;
                                } else {
                                    dst4[col_seg8] = *reinterpret_cast<const uint4 *>(
                                        head_bf16 + static_cast<size_t>(v) * kMarkovFastRank + k0 +
                                        col_seg8 * 8);
                                }
                            } else {
                                dst4[col_seg8] = make_uint4(0u, 0u, 0u, 0u);
                            }
                        }
                        __syncwarp();

                        #pragma unroll
                        for (int sk = 0; sk < 4; ++sk) {
                            uint32_t a0, a1, a2, a3;
                            ldmatrix_x4(a0, a1, a2, a3, &sm_a[warp][ld_r][sk * 16 + ld_c_off]);
                            const int kt = kb * 4 + sk;
                            mma_m16n8k16_bf16_f32(
                                c0, c1, c2, c3,
                                a0, a1, a2, a3,
                                b_frag[kt][0], b_frag[kt][1],
                                c0, c1, c2, c3);
                        }
                        __syncwarp();
                    }

                    const int v_lo = v0 + group_id;
                    const int v_hi = v0 + group_id + 8;
                    const float sc_lo = (kFp8 && v_lo < valid_cols) ? head_scales[v_lo] : 1.0f;
                    const float sc_hi = (kFp8 && v_hi < valid_cols) ? head_scales[v_hi] : 1.0f;

                    if (act_even) {
                        if (v_lo < valid_cols) {
                            const float bias = __bfloat162float(__float2bfloat16_rn(c0 * sc_lo));
                            online_lse_push(
                                __bfloat162float(base_even[v_lo]) + bias, v_lo, bm0, se0, bi0);
                        }
                        if (v_hi < valid_cols) {
                            const float bias = __bfloat162float(__float2bfloat16_rn(c2 * sc_hi));
                            online_lse_push(
                                __bfloat162float(base_even[v_hi]) + bias, v_hi, bm0, se0, bi0);
                        }
                    }
                    if (act_odd) {
                        if (v_lo < valid_cols) {
                            const float bias = __bfloat162float(__float2bfloat16_rn(c1 * sc_lo));
                            online_lse_push(
                                __bfloat162float(base_odd[v_lo]) + bias, v_lo, bm1, se1, bi1);
                        }
                        if (v_hi < valid_cols) {
                            const float bias = __bfloat162float(__float2bfloat16_rn(c3 * sc_hi));
                            online_lse_push(
                                __bfloat162float(base_odd[v_hi]) + bias, v_hi, bm1, se1, bi1);
                        }
                    }
                }

                // Reduce all 8 `group_id`s per `tid_in_grp` (stride 4, only 3 shuffles!).
                #pragma unroll
                for (int off = 16; off >= 4; off >>= 1) {
                    const float om0 = __shfl_xor_sync(0xffffffffu, bm0, off);
                    const float os0 = __shfl_xor_sync(0xffffffffu, se0, off);
                    const int oi0 = __shfl_xor_sync(0xffffffffu, bi0, off);
                    online_lse_merge(om0, os0, oi0, bm0, se0, bi0);

                    const float om1 = __shfl_xor_sync(0xffffffffu, bm1, off);
                    const float os1 = __shfl_xor_sync(0xffffffffu, se1, off);
                    const int oi1 = __shfl_xor_sync(0xffffffffu, bi1, off);
                    online_lse_merge(om1, os1, oi1, bm1, se1, bi1);
                }
                if (group_id == 0) {
                    sm_tile_m[warp][r_even] = bm0;
                    sm_tile_s[warp][r_even] = se0;
                    sm_tile_i[warp][r_even] = bi0;
                    sm_tile_m[warp][r_odd] = bm1;
                    sm_tile_s[warp][r_odd] = se1;
                    sm_tile_i[warp][r_odd] = bi1;
                }
                __syncthreads();

                // Reduce all `tile_n <= 8` requests across 8 warps IN PARALLEL!
                reduce_markov_tile8_warps_to_scratch(
                    bid, r0, tile_n, sm_tile_row_base, sm_tile_m, sm_tile_s, sm_tile_i, scratch);
            }
        }

        if (!markov_step_finish_and_exchange(
                p, step, bid, arrive_addr, release_addr, barrier_gen,
                sm_req_n_spec, scratch, roce_st, out_tokens, out_lqm)) {
            return;
        }
    }

    dsv4_comm::roce_dev_commit_cta0(p.roce, roce_st);
}

// Fast L2-resident symmetric INT4 (`-7..=7`, 8.01 MiB < 24 MiB GB10 L2) Markov walk kernel
// for `markov_rank == 256`. Each warp processes 1 vocab row per iteration via a single
// coalesced 128-byte (32 lanes x uint32_t) load, keeping register pressure tiny (`>= 4` CTAs/SM).
__global__ void __launch_bounds__(kMarkovThreads, 4) markov_walk_int4_kernel(
    MarkovKernelParams p) {
    MarkovScratchLayout *scratch =
        (p.scratch_dev != 0ULL) ? reinterpret_cast<MarkovScratchLayout *>(p.scratch_dev)
                                : &g_noop_markov_scratch;
    const uint64_t arrive_addr = reinterpret_cast<uint64_t>(&scratch->arrive_cnt);
    const uint64_t release_addr = reinterpret_cast<uint64_t>(&scratch->release_gen);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int bid = static_cast<int>(blockIdx.x);
    const int gdim = static_cast<int>(gridDim.x);

    uint32_t barrier_gen = dsv4_comm::detail::ld_acquire_gpu_u32(release_addr);
    dsv4_comm::RoceDeviceState roce_st = dsv4_comm::roce_dev_begin(p.roce);

    // Transposed `[8][8][32]` embedding cache = 8 KiB, 100% SMEM bank-conflict-free!
    __shared__ float sm_emb_t[8][8][32];
    __shared__ uint32_t sm_tile_tok[8];
    __shared__ int32_t sm_tile_row_base[8];
    __shared__ float sm_tile_m[kMarkovWarps][8];
    __shared__ float sm_tile_s[kMarkovWarps][8];
    __shared__ int sm_tile_i[kMarkovWarps][8];
    __shared__ int32_t sm_req_n_spec[kMarkovMaxReqs];
    __shared__ int32_t sm_req_row_off[kMarkovMaxReqs];
    __shared__ uint32_t sm_picked[kMarkovMaxReqs];

    init_markov_req_meta(p, scratch, roce_st.poisoned, sm_req_n_spec, sm_req_row_off, sm_picked);

    const int valid_cols = compute_valid_cols(p);
    const __nv_bfloat16 *base_logits = reinterpret_cast<const __nv_bfloat16 *>(p.base_logits_bf16);
    const __nv_bfloat16 *step0_bias = reinterpret_cast<const __nv_bfloat16 *>(p.step0_bias_bf16);
    const __nv_bfloat16 *markov_embed = reinterpret_cast<const __nv_bfloat16 *>(p.markov_embed_bf16);
    const uint8_t *head_int4 = reinterpret_cast<const uint8_t *>(p.markov_head_weights);
    const float *head_scales = reinterpret_cast<const float *>(p.markov_head_scales);
    uint32_t *out_tokens = reinterpret_cast<uint32_t *>(p.out_tokens_dev);
    float *out_lqm = reinterpret_cast<float *>(p.out_log_q_max_dev);

    const int total_warps = gdim * kMarkovWarps;
    const int global_warp = bid * kMarkovWarps + warp;

    for (int step = 0; step < p.max_n_spec; ++step) {
        if (!markov_step_ready(step, p.num_reqs, roce_st.poisoned, scratch, sm_picked)) {
            return;
        }

        if (step == 0 && step0_bias != nullptr) {
            markov_step0_bias_scan<8>(
                p, base_logits, step0_bias, valid_cols, sm_req_n_spec, sm_req_row_off,
                scratch, &sm_tile_m[0][0], &sm_tile_s[0][0], &sm_tile_i[0][0]);
        } else if (p.num_reqs == 1) {
            if (step >= sm_req_n_spec[0] || valid_cols == 0) {
                if (tid == 0) {
                    scratch->partials[bid][0] = {INT_MAX, -INFINITY, 0.0f, 0u};
                }
                __syncthreads();
            } else {
                uint32_t tk = sm_picked[0];
                if (tk >= static_cast<uint32_t>(p.vocab_size)) {
                    tk = static_cast<uint32_t>(p.vocab_size - 1);
                }
                const int row_base = sm_req_row_off[0] + step;
                // All 256 threads load 256 BF16 elements into SMEM, then each lane caches 8 floats.
                sm_emb_t[0][tid & 7][tid >> 3] = __bfloat162float(
                    markov_embed[static_cast<size_t>(tk) * kMarkovFastRank + tid]);
                __syncthreads();

                float e[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    e[j] = sm_emb_t[0][j][lane];
                }
                const __nv_bfloat16 *brow =
                    base_logits + static_cast<size_t>(row_base) * p.local_vocab;
                float bm = -INFINITY, se = 0.0f;
                int bi = INT_MAX;

                for (int v = global_warp; v < valid_cols; v += total_warps) {
                    const uint32_t pk = reinterpret_cast<const uint32_t *>(
                        head_int4 + static_cast<size_t>(v) * (kMarkovFastRank / 2))[lane];
                    float dot = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int32_t q = static_cast<int32_t>(pk << (28 - 4 * j)) >> 28;
                        dot = fmaf(static_cast<float>(q), e[j], dot);
                    }
                    #pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) {
                        dot += __shfl_xor_sync(0xffffffffu, dot, off);
                    }
                    if (lane == 0) {
                        const float bias =
                            __bfloat162float(__float2bfloat16_rn(dot * head_scales[v]));
                        online_lse_push(__bfloat162float(brow[v]) + bias, v, bm, se, bi);
                    }
                }
                if (lane == 0) {
                    sm_tile_m[warp][0] = bm;
                    sm_tile_s[warp][0] = se;
                    sm_tile_i[warp][0] = bi;
                }
                __syncthreads();
                if (tid == 0) {
                    float fm = sm_tile_m[0][0];
                    float fs = sm_tile_s[0][0];
                    int fi = sm_tile_i[0][0];
                    #pragma unroll
                    for (int w = 1; w < kMarkovWarps; ++w) {
                        online_lse_merge(
                            sm_tile_m[w][0], sm_tile_s[w][0], sm_tile_i[w][0], fm, fs, fi);
                    }
                    scratch->partials[bid][0] = {fi, fm, fs, 0u};
                }
                __syncthreads();
            }
        } else {
            for (int r0 = 0; r0 < p.num_reqs; r0 += 8) {
                const int tile_n = ((p.num_reqs - r0) < 8) ? (p.num_reqs - r0) : 8;
                const int active_mask = init_markov_tile8_meta(
                    p, step, r0, tile_n, sm_req_n_spec, sm_req_row_off, sm_picked,
                    sm_tile_tok, sm_tile_row_base);
                if (active_mask == 0 || valid_cols == 0) {
                    if (tid < tile_n) {
                        scratch->partials[bid][r0 + tid] = {INT_MAX, -INFINITY, 0.0f, 0u};
                    }
                    __syncthreads();
                    continue;
                }

                for (int ri = 0; ri < tile_n; ++ri) {
                    if ((active_mask & (1 << ri)) != 0) {
                        sm_emb_t[ri][tid & 7][tid >> 3] = __bfloat162float(
                            markov_embed[static_cast<size_t>(sm_tile_tok[ri]) * kMarkovFastRank + tid]);
                    }
                }
                __syncthreads();

                float bm[8], se[8];
                int bi[8];
                #pragma unroll
                for (int ri = 0; ri < 8; ++ri) {
                    bm[ri] = -INFINITY;
                    se[ri] = 0.0f;
                    bi[ri] = INT_MAX;
                }

                for (int v = global_warp; v < valid_cols; v += total_warps) {
                    const uint32_t pk = reinterpret_cast<const uint32_t *>(
                        head_int4 + static_cast<size_t>(v) * (kMarkovFastRank / 2))[lane];
                    float w[8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        w[j] = static_cast<float>(
                            static_cast<int32_t>(pk << (28 - 4 * j)) >> 28);
                    }
                    const float sc = head_scales[v];
                    for (int ri = 0; ri < tile_n; ++ri) {
                        if ((active_mask & (1 << ri)) == 0) continue;
                        float dot = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            dot = fmaf(w[j], sm_emb_t[ri][j][lane], dot);
                        }
                        #pragma unroll
                        for (int off = 16; off >= 1; off >>= 1) {
                            dot += __shfl_xor_sync(0xffffffffu, dot, off);
                        }
                        if (lane == 0) {
                            const __nv_bfloat16 *brow =
                                base_logits +
                                static_cast<size_t>(sm_tile_row_base[ri]) * p.local_vocab;
                            const float bias =
                                __bfloat162float(__float2bfloat16_rn(dot * sc));
                            online_lse_push(
                                __bfloat162float(brow[v]) + bias, v, bm[ri], se[ri], bi[ri]);
                        }
                    }
                }

                if (lane == 0) {
                    for (int ri = 0; ri < tile_n; ++ri) {
                        sm_tile_m[warp][ri] = bm[ri];
                        sm_tile_s[warp][ri] = se[ri];
                        sm_tile_i[warp][ri] = bi[ri];
                    }
                }
                __syncthreads();

                reduce_markov_tile8_warps_to_scratch(
                    bid, r0, tile_n, sm_tile_row_base, sm_tile_m, sm_tile_s, sm_tile_i, scratch);
            }
        }

        if (!markov_step_finish_and_exchange(
                p, step, bid, arrive_addr, release_addr, barrier_gen,
                sm_req_n_spec, scratch, roce_st, out_tokens, out_lqm)) {
            return;
        }
    }

    dsv4_comm::roce_dev_commit_cta0(p.roce, roce_st);
}

template <typename KernelFn>
int choose_grid_blocks(KernelFn kernel, uint32_t world_size) {
    static std::atomic<int> cached_max_resident{0};
    int max_res = cached_max_resident.load(std::memory_order_relaxed);
    if (max_res <= 0) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return 1;
        int sm_count = 1;
        int bps = 1;
        (void)cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev);
        (void)cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &bps, kernel, kMarkovThreads, 0);
        max_res = (sm_count > 0 && bps > 0) ? (sm_count * bps) : 1;
        cached_max_resident.store(max_res, std::memory_order_relaxed);
    }
    const bool half_grid = (world_size > 1u) && (getenv("DSV4_MARKOV_LOOPBACK") != nullptr);
    int cap = half_grid ? (max_res / 2) : max_res;
    if (cap < 1) cap = 1;
    if (cap > kMarkovMaxBlocks) cap = kMarkovMaxBlocks;
    return cap;
}

template <typename KernelFn>
int launch_markov_kernel(KernelFn kernel, const MarkovKernelParams &p, cudaStream_t stream) {
    const int grid = choose_grid_blocks(kernel, p.roce.world_size);
    kernel<<<static_cast<uint32_t>(grid), static_cast<uint32_t>(kMarkovThreads), 0, stream>>>(p);
    return static_cast<int>(cudaGetLastError());
}

template <bool kFp8, bool kFastRank256>
int dispatch_by_reqs(const MarkovKernelParams &p, cudaStream_t stream) {
    if constexpr (kFastRank256) {
        return launch_markov_kernel(markov_walk_tc_kernel<kFp8>, p, stream);
    } else {
        if (p.num_reqs == 1) {
            return launch_markov_kernel(markov_walk_generic_kernel<1, kFp8>, p, stream);
        }
        return launch_markov_kernel(markov_walk_generic_kernel<4, kFp8>, p, stream);
    }
}

} // namespace

extern "C" {

// Pre-touch kernel attributes so CUDA lazy module loading never stalls during a spinning collective.
int dsv4_comm_markov_walk_preload(void) {
    cudaFuncAttributes attr;
    const void *fns[] = {
        reinterpret_cast<const void *>(markov_walk_tc_kernel<false>),
        reinterpret_cast<const void *>(markov_walk_tc_kernel<true>),
        reinterpret_cast<const void *>(markov_walk_int4_kernel),
        reinterpret_cast<const void *>(markov_walk_generic_kernel<1, false>),
        reinterpret_cast<const void *>(markov_walk_generic_kernel<4, false>),
        reinterpret_cast<const void *>(markov_walk_generic_kernel<1, true>),
        reinterpret_cast<const void *>(markov_walk_generic_kernel<4, true>),
    };
    for (const void *fn : fns) {
        cudaError_t err = cudaFuncGetAttributes(&attr, fn);
        if (err != cudaSuccess) {
            return static_cast<int>(err);
        }
    }
    return 0;
}

int dsv4_comm_launch_markov_walk_greedy(
    uint64_t base_logits_bf16,
    uint64_t step0_bias_bf16,
    uint64_t anchor_tokens_dev,
    uint64_t markov_embed_bf16,
    uint64_t markov_head_weights,
    uint64_t markov_head_scales,
    uint64_t req_n_spec_dev,
    uint64_t req_row_offsets_dev,
    uint64_t out_tokens_dev,
    uint64_t out_log_q_max_dev,
    uint64_t scratch_dev,
    int32_t num_reqs,
    int32_t max_n_spec,
    int32_t markov_rank,
    int32_t vocab_size,
    int32_t vocab_offset,
    int32_t local_vocab,
    int32_t head_fmt,
    const Dsv4RoceDeviceDesc *roce_desc,
    uint64_t stream_raw) {
    if (num_reqs <= 0 || max_n_spec <= 0) return 0;
    if (num_reqs > kMarkovMaxReqs || markov_rank <= 0 || local_vocab <= 0 || vocab_size <= 0) {
        return static_cast<int>(cudaErrorInvalidValue);
    }

    MarkovKernelParams p{};
    p.base_logits_bf16 = base_logits_bf16;
    p.step0_bias_bf16 = step0_bias_bf16;
    p.anchor_tokens_dev = anchor_tokens_dev;
    p.markov_embed_bf16 = markov_embed_bf16;
    p.markov_head_weights = markov_head_weights;
    p.markov_head_scales = markov_head_scales;
    p.req_n_spec_dev = req_n_spec_dev;
    p.req_row_offsets_dev = req_row_offsets_dev;
    p.out_tokens_dev = out_tokens_dev;
    p.out_log_q_max_dev = out_log_q_max_dev;
    p.scratch_dev = scratch_dev;
    p.num_reqs = num_reqs;
    p.max_n_spec = max_n_spec;
    p.markov_rank = markov_rank;
    p.vocab_size = vocab_size;
    p.vocab_offset = vocab_offset;
    p.local_vocab = local_vocab;
    if (roce_desc != nullptr) {
        p.roce = *roce_desc;
    } else {
        p.roce.world_size = 1u;
        p.roce.rank = 0u;
    }

    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    const bool is_int4 = (head_fmt == 2) && (markov_head_scales != 0ULL);
    if (is_int4) {
        if (markov_rank != kMarkovFastRank || ((markov_head_weights & 3ULL) != 0ULL)) {
            return static_cast<int>(cudaErrorInvalidValue);
        }
        return launch_markov_kernel(markov_walk_int4_kernel, p, stream);
    }
    const bool is_fp8 = (markov_head_scales != 0ULL);
    const bool fast_256 = (markov_rank == kMarkovFastRank) &&
                          ((markov_embed_bf16 & 15ULL) == 0ULL) &&
                          ((markov_head_weights & (is_fp8 ? 7ULL : 15ULL)) == 0ULL);

    if (!is_fp8 && fast_256) {
        return dispatch_by_reqs<false, true>(p, stream);
    }
    if (is_fp8 && fast_256) {
        return dispatch_by_reqs<true, true>(p, stream);
    }
    if (!is_fp8) {
        return dispatch_by_reqs<false, false>(p, stream);
    }
    return dispatch_by_reqs<true, false>(p, stream);
}

} // extern "C"
