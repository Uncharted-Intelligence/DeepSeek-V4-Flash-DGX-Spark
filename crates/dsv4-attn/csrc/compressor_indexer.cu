// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence
// Softmax KV compressor (`cr=4`, `cr=128`),
// FP8 132 B/row sparse indexer (K-cache write, Q RoPE+FP8+weight-fold, native SM121
// FP8 Tensor Core `mma.sync.m16n8k32` paged MQA ReLU logits with request-level K-page
// register reuse + fused L20 candidate block reduction, L>20 candidate-pruned Tensor Core
// scoring, short-context bypass, and 3-pass warp-aggregated deterministic radix top-K).
//
// NOTE: Strictly FP8 E4M3 + FP32 scale (132 B/row). NO MXFP4 indexer on SM121.

#include "attn_common.cuh"

using namespace dsv4_attn;

namespace {

// ============================================================================
// Native SM121 FP8 E4M3 Tensor Core MMA helper (m16n8k32, FP32 accumulate)
// ============================================================================

__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void decompose_k_idx(
    int32_t s, int32_t k_page_tokens, int32_t &pg_out, int32_t &rw_out) {
    if (k_page_tokens == 64) {
        pg_out = s >> 6;
        rw_out = s & 63;
    } else if (k_page_tokens == 32) {
        pg_out = s >> 5;
        rw_out = s & 31;
    } else {
        pg_out = s / k_page_tokens;
        rw_out = s - pg_out * k_page_tokens;
    }
}

// ============================================================================
// Ratio-2 / Ratio-1 Softmax KV Compressor
// ============================================================================

__device__ __forceinline__ float load_f32_or_bf16(const void *ptr, int64_t idx, int is_bf16) {
    if (is_bf16) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16 *>(ptr)[idx]);
    }
    return reinterpret_cast<const float *>(ptr)[idx];
}

// Phase A (compress_ratio > 1): save [kv(head_dim f32), score(coff * head_dim f32)] into
// the per-request ring buffer of capacity `ring_capacity` (power of 2 >= 8).
// Supports arbitrary row strides, head_dim in {512, 128}, coff in {1, 2}, and optional `ape`
// positional bias `[compress_ratio, coff * head_dim]` added to score.
__global__ void save_compressor_state_kernel(
    const void *kv_latent,    // [T, kv_row_stride] f32 or bf16 (first head_dim cols)
    const void *gate_logits,  // [T, gate_row_stride] f32 or bf16 (first coff * head_dim cols)
    const float *ape,         // [compress_ratio, coff * head_dim] f32 (nullable)
    const int64_t *positions, // [T]
    const int32_t *token_to_req,
    const int64_t *slot_mapping, // [T], < 0 skipped
    float *state_ring,           // [max_reqs, ring_capacity, (1 + coff) * head_dim] f32
    int32_t num_tokens,
    int32_t compress_ratio,
    int32_t head_dim,
    int32_t coff,
    int32_t ring_capacity,
    int32_t input_is_bf16,
    int32_t kv_row_stride,
    int32_t gate_row_stride) {
    const int t = blockIdx.x;
    if (t >= num_tokens) return;
    if (slot_mapping != nullptr && slot_mapping[t] < 0) return;

    const int d = threadIdx.x; // 0..head_dim-1
    if (d >= head_dim) return;
    const int req = token_to_req[t];
    const int64_t pos = positions[t];
    const int64_t ring_slot = pos & (static_cast<int64_t>(ring_capacity) - 1);
    const int64_t entry_stride = static_cast<int64_t>(2 * coff) * head_dim;
    float *dst = state_ring + (static_cast<int64_t>(req) * ring_capacity + ring_slot) * entry_stride;

    const int64_t ape_row = (ape != nullptr && compress_ratio > 0)
                                ? ((pos % compress_ratio) * (static_cast<int64_t>(coff) * head_dim))
                                : 0;
    for (int c = 0; c < coff; ++c) {
        const int sd = c * head_dim + d;
        const int64_t kv_idx = static_cast<int64_t>(t) * kv_row_stride + sd;
        dst[sd] = load_f32_or_bf16(kv_latent, kv_idx, input_is_bf16);
        const int64_t gate_idx = static_cast<int64_t>(t) * gate_row_stride + sd;
        float g = load_f32_or_bf16(gate_logits, gate_idx, input_is_bf16);
        if (ape != nullptr) {
            g += ape[ape_row + sd];
        }
        dst[coff * head_dim + sd] = g;
    }
}

// Phase B: on group boundary `(pos + 1) % cr == 0`, softmax-pool `cr * coff` tokens in FP32,
// apply RMSNorm(kHeadDim, eps), optionally emit pre-RoPE BF16 latent (for owns_k indexer),
// apply compress GPT-J/YaRN RoPE at `(pos / cr) * cr` on last 64 dims, and quantize+store:
// - kHeadDim == 512: 528 B/row FP8+UE8M0 into `compressed_kv_cache`
// - kHeadDim == 128: 132 B/row FP8+FP32 pow2 scale into `index_k_cache`
template <int kDim, bool kParallel128>
__global__ void compress_norm_rope_quant_kernel(
    const void *kv_latent,          // used directly when cr == 1 ([T, kv_row_stride])
    const float *state_ring,        // used when cr > 1
    const int64_t *positions,       // [T]
    const int32_t *token_to_req,    // [T]
    const int64_t *kv_slot_mapping, // [T] compressed state slot, < 0 skipped
    const void *rms_norm_weight,    // [kDim] f32 or bf16 (nullable => weight 1.0)
    __nv_bfloat16 *out_pre_rope_latent, // [T, kDim] bf16 (nullable)
    uint8_t *compressed_kv_cache,   // [num_pages, page_stride_bytes]
    int32_t num_tokens,
    int32_t compress_ratio,
    int32_t coff,
    int32_t ring_capacity,
    int32_t input_is_bf16,
    int32_t weight_is_bf16,
    float rms_norm_eps,
    int32_t page_tokens,
    int64_t page_stride_bytes,
    int32_t kv_row_stride,
    RopeFreqs freqs) {
    const int t = blockIdx.x;
    if (t >= num_tokens) return;
    const int64_t slot_id = kv_slot_mapping[t];
    if (slot_id < 0) return;

    const int64_t pos = positions[t];
    if (((pos + 1) % compress_ratio) != 0) return;

    const int d = threadIdx.x; // 0..kDim-1
    float pooled = 0.0f;

    if (compress_ratio == 1) {
        pooled = load_f32_or_bf16(kv_latent, static_cast<int64_t>(t) * kv_row_stride + d, input_is_bf16);
    } else if constexpr (kParallel128) {
        // CTA-parallel reduction over j = 0..127 (cr=128, coff=1, kDim=512):
        // 4 groups of 128 threads each process 32 positions across 4 coalesced 128-dim tiles.
        const int req = token_to_req[t];
        const int64_t mask = static_cast<int64_t>(ring_capacity) - 1;
        const int64_t start_pos = pos - compress_ratio + 1;
        const int64_t entry_stride = 2 * kDim;
        const int g = d >> 7;   // 0..3
        const int dl = d & 127; // 0..127

        __shared__ float smem_max[4][128];
        __shared__ float smem_sum[4][128];
        __shared__ float smem_acc[4][128];
        __shared__ float smem_pooled[kDim];

        #pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int dim = tile * 128 + dl;
            float local_max = -INFINITY;
            for (int k = 0; k < 32; ++k) {
                const int64_t p = start_pos + g * 32 + k;
                if (p < 0) continue;
                const float *entry =
                    state_ring + (static_cast<int64_t>(req) * ring_capacity + (p & mask)) * entry_stride;
                local_max = fmaxf(local_max, entry[kDim + dim]);
            }
            float local_sum = 0.0f;
            float local_acc = 0.0f;
            for (int k = 0; k < 32; ++k) {
                const int64_t p = start_pos + g * 32 + k;
                if (p < 0) continue;
                const float *entry =
                    state_ring + (static_cast<int64_t>(req) * ring_capacity + (p & mask)) * entry_stride;
                float w = expf(entry[kDim + dim] - local_max);
                local_sum += w;
                local_acc += w * entry[dim];
            }
            smem_max[g][dl] = local_max;
            smem_sum[g][dl] = local_sum;
            smem_acc[g][dl] = local_acc;
            __syncthreads();

            if (g == 0) {
                float m = fmaxf(
                    fmaxf(smem_max[0][dl], smem_max[1][dl]),
                    fmaxf(smem_max[2][dl], smem_max[3][dl]));
                float s_tot = 0.0f;
                float a_tot = 0.0f;
                #pragma unroll
                for (int gg = 0; gg < 4; ++gg) {
                    if (smem_sum[gg][dl] > 0.0f) {
                        float sc = expf(smem_max[gg][dl] - m);
                        s_tot += smem_sum[gg][dl] * sc;
                        a_tot += smem_acc[gg][dl] * sc;
                    }
                }
                smem_pooled[dim] = (s_tot > 0.0f) ? (a_tot / s_tot) : 0.0f;
            }
            __syncthreads();
        }
        pooled = smem_pooled[d];
    } else {
        const int req = token_to_req[t];
        const int64_t mask = static_cast<int64_t>(ring_capacity) - 1;
        const int window = compress_ratio * coff;
        const int64_t start_pos = pos - window + 1;
        const int64_t entry_stride = static_cast<int64_t>(2 * coff) * kDim;
        // Numerically stable FP32 softmax pooling over `compress_ratio * coff` consecutive tokens.
        if (window == 8) {
            float kv_buf[8];
            float g_buf[8];
            float max_g = -INFINITY;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int64_t p = start_pos + j;
                if (p < 0) {
                    g_buf[j] = -INFINITY;
                    kv_buf[j] = 0.0f;
                    continue;
                }
                int64_t rslot = p & mask;
                const float *entry =
                    state_ring + (static_cast<int64_t>(req) * ring_capacity + rslot) * entry_stride;
                const int head_off = (coff > 1) ? ((j / compress_ratio) * kDim) : 0;
                float g = entry[coff * kDim + head_off + d];
                kv_buf[j] = entry[head_off + d];
                g_buf[j] = g;
                max_g = fmaxf(max_g, g);
            }
            float sum_w = 0.0f;
            float acc = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (g_buf[j] > -INFINITY) {
                    float w = expf(g_buf[j] - max_g);
                    sum_w += w;
                    acc += w * kv_buf[j];
                }
            }
            pooled = (sum_w > 0.0f) ? (acc / sum_w) : 0.0f;
        } else {
            float max_g = -INFINITY;
            for (int j = 0; j < window; ++j) {
                int64_t p = start_pos + j;
                if (p < 0) continue;
                int64_t rslot = p & mask;
                const float *entry =
                    state_ring + (static_cast<int64_t>(req) * ring_capacity + rslot) * entry_stride;
                const int head_off = (coff > 1) ? ((j / compress_ratio) * kDim) : 0;
                max_g = fmaxf(max_g, entry[coff * kDim + head_off + d]);
            }
            float sum_w = 0.0f;
            float acc = 0.0f;
            for (int j = 0; j < window; ++j) {
                int64_t p = start_pos + j;
                if (p < 0) continue;
                int64_t rslot = p & mask;
                const float *entry =
                    state_ring + (static_cast<int64_t>(req) * ring_capacity + rslot) * entry_stride;
                const int head_off = (coff > 1) ? ((j / compress_ratio) * kDim) : 0;
                float w = expf(entry[coff * kDim + head_off + d] - max_g);
                sum_w += w;
                acc += w * entry[head_off + d];
            }
            pooled = (sum_w > 0.0f) ? (acc / sum_w) : 0.0f;
        }
    }

    // Block-wide RMSNorm(kDim, eps) in FP32.
    constexpr int kNumWarps = kDim / 32;
    float sq = pooled * pooled;
    float warp_sq = warp_reduce_sum(sq);
    __shared__ float smem_sq[kNumWarps];
    const int warp = d >> 5;
    const int lane = d & 31;
    if (lane == 0) smem_sq[warp] = warp_sq;
    __syncthreads();

    float total_sq = 0.0f;
    if (warp == 0) {
        float v = (lane < kNumWarps) ? smem_sq[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) smem_sq[0] = v;
    }
    __syncthreads();
    total_sq = smem_sq[0];

    float rrms = rsqrtf(total_sq * (1.0f / static_cast<float>(kDim)) + rms_norm_eps);
    float rms_w = (rms_norm_weight != nullptr)
                      ? load_f32_or_bf16(rms_norm_weight, d, weight_is_bf16)
                      : 1.0f;
    float normed = pooled * rrms * rms_w;

    if (out_pre_rope_latent != nullptr) {
        out_pre_rope_latent[static_cast<int64_t>(t) * kDim + d] = __float2bfloat16(normed);
    }

    // Apply GPT-J/YaRN RoPE on last 64 dims at compressed_pos = (pos / cr) * cr.
    constexpr int kLocalNopeDim = kDim - kRopeDim;
    float val = normed;
    if (d >= kLocalNopeDim) {
        int rope_local = d - kLocalNopeDim;
        int pair_idx = rope_local >> 1;
        float partner = __shfl_xor_sync(0xffffffffu, val, 1);
        int64_t compressed_pos = (pos / compress_ratio) * compress_ratio;
        float c, s;
        rope_cos_sin(compressed_pos, pair_idx, freqs, c, s);
        val = ((rope_local & 1) == 0) ? (val * c - partner * s) : (val * c + partner * s);
    }

    if constexpr (kDim == 512) {
        store_528b_kv_row_block512(val, compressed_kv_cache, slot_id, page_tokens, page_stride_bytes);
    } else {
        // 132 B/row FP8 E4M3 + FP32 pow2 scale -> index_k_cache directly.
        val = __bfloat162float(__float2bfloat16(val));
        float wmax = warp_reduce_max(fabsf(val));
        if (lane == 0) smem_sq[warp] = wmax;
        __syncthreads();
        float amax = fmaxf(fmaxf(smem_sq[0], smem_sq[1]), fmaxf(smem_sq[2], smem_sq[3]));
        float raw_scale = fmaxf(amax, 1e-4f) * (1.0f / kFp8E4m3Max);
        float exp_f = ceilf(log2f(raw_scale));
        float scale = exp2f(exp_f);
        float inv_scale = exp2f(-exp_f);

        uint8_t q = f32_to_fp8_e4m3(val * inv_scale);
        int64_t page, row;
        if (page_tokens == 64) {
            page = slot_id >> 6;
            row = slot_id & 63;
        } else if (page_tokens == 32) {
            page = slot_id >> 5;
            row = slot_id & 31;
        } else {
            page = slot_id / page_tokens;
            row = slot_id - page * page_tokens;
        }
        uint8_t *page_base = compressed_kv_cache + page * page_stride_bytes;
        page_base[row * kIdxHeadDim + d] = q;
        if (d == 0) {
            float *scale_ptr =
                reinterpret_cast<float *>(page_base + static_cast<int64_t>(page_tokens) * kIdxHeadDim);
            scale_ptr[row] = scale;
        }
    }
}

// Single-launch 2-CTA fused V4 cr=128 (coff=1) KV + IDX state save & boundary compress kernel.
// CTA 0 handles KV (kDim=512, all 512 threads); CTA 1 handles IDX (kDim=128, threads 0..127).
// All __syncthreads() in CTA 1 sit at uniform block scope so all 512 threads converge.
__global__ void save_and_compress_kv_idx_cr128_kernel(
    const void *kv_latent,
    const void *kv_gate_logits,
    const float *kv_ape,
    float *kv_state_ring,
    const void *kv_rms_norm_weight,
    uint8_t *kv_compressed_cache,
    int32_t kv_ring_capacity,
    int32_t kv_page_stride_bytes,
    const void *idx_latent,
    const void *idx_gate_logits,
    const float *idx_ape,
    float *idx_state_ring,
    const void *idx_rms_norm_weight,
    uint8_t *idx_compressed_cache,
    int32_t idx_ring_capacity,
    int32_t idx_page_stride_bytes,
    const int64_t *positions,
    const int32_t *token_to_req,
    const int64_t *state_slot_mapping,
    const int64_t *kv_slot_mapping,
    int32_t num_tokens,
    int32_t input_is_bf16,
    int32_t weight_is_bf16,
    float rms_norm_eps,
    int32_t page_tokens,
    int32_t kv_row_stride,
    int32_t gate_row_stride,
    RopeFreqs freqs) {
    const int d = threadIdx.x; // 0..511
    const int warp = d >> 5;
    const int lane = d & 31;

    __shared__ float smem_max[4][128];
    __shared__ float smem_sum[4][128];
    __shared__ float smem_acc[4][128];
    __shared__ float smem_pooled[512];
    __shared__ float smem_sq[16];

    if (blockIdx.x == 0) {
        // CTA 0: KV (kDim = 512, cr = 128, coff = 1)
        const int64_t ring_mask = static_cast<int64_t>(kv_ring_capacity) - 1;
        const int64_t entry_stride = 1024;
        for (int t = 0; t < num_tokens; ++t) {
            if (state_slot_mapping != nullptr && state_slot_mapping[t] < 0) continue;
            const int req = token_to_req[t];
            const int64_t pos = positions[t];
            const int64_t ring_slot = pos & ring_mask;
            float *dst = kv_state_ring + (static_cast<int64_t>(req) * kv_ring_capacity + ring_slot) * entry_stride;
            dst[d] = load_f32_or_bf16(kv_latent, static_cast<int64_t>(t) * kv_row_stride + d, input_is_bf16);
            float g = load_f32_or_bf16(kv_gate_logits, static_cast<int64_t>(t) * gate_row_stride + d, input_is_bf16);
            if (kv_ape != nullptr) {
                g += kv_ape[(pos % 128) * 512 + d];
            }
            dst[512 + d] = g;
        }
        __syncthreads();

        const int g = d >> 7;
        const int dl = d & 127;
        for (int t = 0; t < num_tokens; ++t) {
            const int64_t slot_id = kv_slot_mapping[t];
            if (slot_id < 0) continue;
            const int64_t pos = positions[t];
            if (((pos + 1) & 127) != 0) continue;

            const int req = token_to_req[t];
            const int64_t start_pos = pos - 127;
            #pragma unroll
            for (int tile = 0; tile < 4; ++tile) {
                const int dim = tile * 128 + dl;
                float local_max = -INFINITY;
                for (int k = 0; k < 32; ++k) {
                    const int64_t p = start_pos + g * 32 + k;
                    if (p < 0) continue;
                    const float *entry =
                        kv_state_ring + (static_cast<int64_t>(req) * kv_ring_capacity + (p & ring_mask)) * entry_stride;
                    local_max = fmaxf(local_max, entry[512 + dim]);
                }
                float local_sum = 0.0f;
                float local_acc = 0.0f;
                for (int k = 0; k < 32; ++k) {
                    const int64_t p = start_pos + g * 32 + k;
                    if (p < 0) continue;
                    const float *entry =
                        kv_state_ring + (static_cast<int64_t>(req) * kv_ring_capacity + (p & ring_mask)) * entry_stride;
                    float w = expf(entry[512 + dim] - local_max);
                    local_sum += w;
                    local_acc += w * entry[dim];
                }
                smem_max[g][dl] = local_max;
                smem_sum[g][dl] = local_sum;
                smem_acc[g][dl] = local_acc;
                __syncthreads();

                if (g == 0) {
                    float m = fmaxf(
                        fmaxf(smem_max[0][dl], smem_max[1][dl]),
                        fmaxf(smem_max[2][dl], smem_max[3][dl]));
                    float s_tot = 0.0f;
                    float a_tot = 0.0f;
                    #pragma unroll
                    for (int gg = 0; gg < 4; ++gg) {
                        if (smem_sum[gg][dl] > 0.0f) {
                            float sc = expf(smem_max[gg][dl] - m);
                            s_tot += smem_sum[gg][dl] * sc;
                            a_tot += smem_acc[gg][dl] * sc;
                        }
                    }
                    smem_pooled[dim] = (s_tot > 0.0f) ? (a_tot / s_tot) : 0.0f;
                }
                __syncthreads();
            }

            float pooled = smem_pooled[d];
            float warp_sq = warp_reduce_sum(pooled * pooled);
            if (lane == 0) smem_sq[warp] = warp_sq;
            __syncthreads();
            if (warp == 0) {
                float v = (lane < 16) ? smem_sq[lane] : 0.0f;
                v = warp_reduce_sum(v);
                if (lane == 0) smem_sq[0] = v;
            }
            __syncthreads();
            float rrms = rsqrtf(smem_sq[0] * (1.0f / 512.0f) + rms_norm_eps);
            float rms_w = (kv_rms_norm_weight != nullptr)
                              ? load_f32_or_bf16(kv_rms_norm_weight, d, weight_is_bf16)
                              : 1.0f;
            float val = pooled * rrms * rms_w;
            if (d >= 448) {
                int rope_local = d - 448;
                int pair_idx = rope_local >> 1;
                float partner = __shfl_xor_sync(0xffffffffu, val, 1);
                int64_t compressed_pos = (pos >> 7) << 7;
                float c, s;
                rope_cos_sin(compressed_pos, pair_idx, freqs, c, s);
                val = ((rope_local & 1) == 0) ? (val * c - partner * s) : (val * c + partner * s);
            }
            store_528b_kv_row_block512(val, kv_compressed_cache, slot_id, page_tokens, kv_page_stride_bytes);
        }
    } else {
        // CTA 1: IDX (kDim = 128, cr = 128, coff = 1)
        const int64_t ring_mask = static_cast<int64_t>(idx_ring_capacity) - 1;
        const int64_t entry_stride = 256;
        if (d < 128) {
            for (int t = 0; t < num_tokens; ++t) {
                if (state_slot_mapping != nullptr && state_slot_mapping[t] < 0) continue;
                const int req = token_to_req[t];
                const int64_t pos = positions[t];
                const int64_t ring_slot = pos & ring_mask;
                float *dst = idx_state_ring + (static_cast<int64_t>(req) * idx_ring_capacity + ring_slot) * entry_stride;
                dst[d] = load_f32_or_bf16(idx_latent, static_cast<int64_t>(t) * kv_row_stride + d, input_is_bf16);
                float g = load_f32_or_bf16(idx_gate_logits, static_cast<int64_t>(t) * gate_row_stride + d, input_is_bf16);
                if (idx_ape != nullptr) {
                    g += idx_ape[(pos % 128) * 128 + d];
                }
                dst[128 + d] = g;
            }
        }
        __syncthreads();

        for (int t = 0; t < num_tokens; ++t) {
            const int64_t slot_id = kv_slot_mapping[t];
            if (slot_id < 0) continue;
            const int64_t pos = positions[t];
            if (((pos + 1) & 127) != 0) continue;

            float val = 0.0f;
            if (d < 128) {
                const int req = token_to_req[t];
                const int64_t start_pos = pos - 127;
                float max_g = -INFINITY;
                for (int j = 0; j < 128; ++j) {
                    int64_t p = start_pos + j;
                    if (p < 0) continue;
                    const float *entry =
                        idx_state_ring + (static_cast<int64_t>(req) * idx_ring_capacity + (p & ring_mask)) * entry_stride;
                    max_g = fmaxf(max_g, entry[128 + d]);
                }
                float sum_w = 0.0f;
                float acc = 0.0f;
                for (int j = 0; j < 128; ++j) {
                    int64_t p = start_pos + j;
                    if (p < 0) continue;
                    const float *entry =
                        idx_state_ring + (static_cast<int64_t>(req) * idx_ring_capacity + (p & ring_mask)) * entry_stride;
                    float w = expf(entry[128 + d] - max_g);
                    sum_w += w;
                    acc += w * entry[d];
                }
                float pooled = (sum_w > 0.0f) ? (acc / sum_w) : 0.0f;
                float warp_sq = warp_reduce_sum(pooled * pooled);
                if (lane == 0) smem_sq[warp] = warp_sq;
                val = pooled;
            }
            __syncthreads();

            if (d < 128) {
                if (warp == 0) {
                    float v = (lane < 4) ? smem_sq[lane] : 0.0f;
                    v = warp_reduce_sum(v);
                    if (lane == 0) smem_sq[0] = v;
                }
            }
            __syncthreads();

            if (d < 128) {
                float rrms = rsqrtf(smem_sq[0] * (1.0f / 128.0f) + rms_norm_eps);
                float rms_w = (idx_rms_norm_weight != nullptr)
                                  ? load_f32_or_bf16(idx_rms_norm_weight, d, weight_is_bf16)
                                  : 1.0f;
                val = val * rrms * rms_w;
                if (d >= 64) {
                    int rope_local = d - 64;
                    int pair_idx = rope_local >> 1;
                    float partner = __shfl_xor_sync(0xffffffffu, val, 1);
                    int64_t compressed_pos = (pos >> 7) << 7;
                    float c, s;
                    rope_cos_sin(compressed_pos, pair_idx, freqs, c, s);
                    val = ((rope_local & 1) == 0) ? (val * c - partner * s) : (val * c + partner * s);
                }
                val = __bfloat162float(__float2bfloat16(val));
                float wmax = warp_reduce_max(fabsf(val));
                if (lane == 0) smem_sq[warp] = wmax;
            }
            __syncthreads();

            if (d < 128) {
                float amax = fmaxf(fmaxf(smem_sq[0], smem_sq[1]), fmaxf(smem_sq[2], smem_sq[3]));
                float raw_scale = fmaxf(amax, 1e-4f) * (1.0f / kFp8E4m3Max);
                float exp_f = ceilf(log2f(raw_scale));
                float scale = exp2f(exp_f);
                float inv_scale = exp2f(-exp_f);

                uint8_t q = f32_to_fp8_e4m3(val * inv_scale);
                int64_t page, row;
                if (page_tokens == 64) {
                    page = slot_id >> 6;
                    row = slot_id & 63;
                } else if (page_tokens == 32) {
                    page = slot_id >> 5;
                    row = slot_id & 31;
                } else {
                    page = slot_id / page_tokens;
                    row = slot_id - page * page_tokens;
                }
                uint8_t *page_base = idx_compressed_cache + page * idx_page_stride_bytes;
                page_base[row * kIdxHeadDim + d] = q;
                if (d == 0) {
                    float *scale_ptr =
                        reinterpret_cast<float *>(page_base + static_cast<int64_t>(page_tokens) * kIdxHeadDim);
                    scale_ptr[row] = scale;
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// FP8 Sparse Indexer (132 B/row K-cache: 128 FP8 E4M3 + 4 FP32 scale)
// ============================================================================

// owns_k K-cache write: k_pre [T, 128] -> RMSNorm(128) -> GPT-J RoPE (last 64 dims)
// -> single per-row power-of-2 FP32 scale -> 132 B/row segregated paged K-cache.
__global__ void indexer_k_norm_rope_store_kernel(
    const void *k_pre,              // [T, 128] bf16 or f32
    const void *k_norm_weight,      // [128] bf16 or f32 (nullable => 1.0)
    const int64_t *positions,       // [T]
    const int64_t *k_slot_mapping,  // [T] compressed state slot, < 0 skipped
    uint8_t *index_k_cache,         // [num_pages, page_stride_bytes]
    int32_t num_tokens,
    int32_t compress_ratio,
    int32_t input_is_bf16,
    int32_t weight_is_bf16,
    float rms_norm_eps,
    int32_t page_tokens,
    int64_t page_stride_bytes,
    RopeFreqs freqs) {
    const int t = blockIdx.x;
    if (t >= num_tokens) return;
    const int64_t slot_id = k_slot_mapping[t];
    if (slot_id < 0) return;
    const int64_t pos = positions[t];
    if (((pos + 1) % compress_ratio) != 0) return;

    const int d = threadIdx.x; // 0..127 (4 warps)
    const int warp = d >> 5;
    const int lane = d & 31;

    float x = load_f32_or_bf16(k_pre, static_cast<int64_t>(t) * kIdxHeadDim + d, input_is_bf16);

    // Block-wide RMSNorm(128, eps).
    float wsq = warp_reduce_sum(x * x);
    __shared__ float smem[4];
    if (lane == 0) smem[warp] = wsq;
    __syncthreads();
    float total_sq = smem[0] + smem[1] + smem[2] + smem[3];
    float rrms = rsqrtf(total_sq * (1.0f / static_cast<float>(kIdxHeadDim)) + rms_norm_eps);
    float w = (k_norm_weight != nullptr)
                  ? load_f32_or_bf16(k_norm_weight, d, weight_is_bf16)
                  : 1.0f;
    float val = x * rrms * w;

    // GPT-J RoPE on last 64 dims [64..128) at compressed_pos = (pos / cr) * cr.
    if (d >= kIdxNopeDim) {
        int rope_local = d - kIdxNopeDim;
        int pair_idx = rope_local >> 1;
        float partner = __shfl_xor_sync(0xffffffffu, val, 1);
        int64_t compressed_pos = (pos / compress_ratio) * compress_ratio;
        float c, s;
        rope_cos_sin(compressed_pos, pair_idx, freqs, c, s);
        val = ((rope_local & 1) == 0) ? (val * c - partner * s) : (val * c + partner * s);
    }

    // BF16 round-trip for parity with Q-side quant.
    val = __bfloat162float(__float2bfloat16(val));

    // Single per-row FP32 power-of-two scale across all 128 dims.
    float wmax = warp_reduce_max(fabsf(val));
    if (lane == 0) smem[warp] = wmax;
    __syncthreads();
    float amax = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
    float raw_scale = fmaxf(amax, 1e-4f) * (1.0f / kFp8E4m3Max);
    float exp_f = ceilf(log2f(raw_scale));
    float scale = exp2f(exp_f);
    float inv_scale = exp2f(-exp_f);

    uint8_t q = f32_to_fp8_e4m3(val * inv_scale);
    int64_t page, row;
    if (page_tokens == 64) {
        page = slot_id >> 6;
        row = slot_id & 63;
    } else if (page_tokens == 32) {
        page = slot_id >> 5;
        row = slot_id & 31;
    } else {
        page = slot_id / page_tokens;
        row = slot_id - page * page_tokens;
    }
    uint8_t *page_base = index_k_cache + page * page_stride_bytes;
    page_base[row * kIdxHeadDim + d] = q;
    if (d == 0) {
        float *scale_ptr =
            reinterpret_cast<float *>(page_base + static_cast<int64_t>(page_tokens) * kIdxHeadDim);
        scale_ptr[row] = scale;
    }
}

// Fused indexer Q RoPE (last 64 dims) + FP8 E4M3 quant + weight-fold:
//   weights_out[t, h] = weights_in[t, weights_col_offset + h] * q_scale * 128^-0.5 * global_n_heads^-0.5
// Supports ColumnParallel head sharding (`n_heads = local_heads`, `weights_col_offset = rank * local_heads`),
// strided horizontally-fused compressor+weights inputs (`weights_row_stride`), and optional FP32->BF16
// weight rounding (`weights_round_bf16 != 0`) for 0-ULP parity with standalone BF16 `weights_proj`.
// 1 CTA per token (256 threads = 8 warps): computes FP64 sincos ONCE in smem (32x less FP64 trig!),
// then each warp processes its heads with 64-bit coalesced loads, zero-barrier warp amax, and
// coalesced 32-bit packed FP8 stores.
__global__ void indexer_q_rope_quant_kernel(
    const __nv_bfloat16 *q_raw,   // [T, n_heads, 128]
    const void *weights_in,       // [T, weights_row_stride] bf16 or f32
    const int64_t *positions,     // [T]
    uint8_t *out_q_fp8,           // [T, n_heads, 128] fp8 e4m3
    float *out_weights,           // [T, n_heads] f32
    int32_t num_tokens,
    int32_t n_heads,
    int32_t weights_is_bf16,
    int32_t weights_row_stride,
    int32_t weights_col_offset,
    int32_t weights_round_bf16,
    float softmax_head_scale, // 128^-0.5 * global_n_heads^-0.5
    RopeFreqs freqs) {
    const int t = blockIdx.x;
    if (t >= num_tokens) return;

    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31 => dims [4*lane .. 4*lane + 3]

    __shared__ float smem_c[kHalfRope];
    __shared__ float smem_s[kHalfRope];
    if (warp == 0) {
        float c, s;
        rope_cos_sin(positions[t], lane, freqs, c, s);
        smem_c[lane] = c;
        smem_s[lane] = s;
    }
    __syncthreads();

    const bool is_rope = (lane >= 16);
    const int pair0 = is_rope ? ((lane - 16) * 2) : 0;
    const float c0 = is_rope ? smem_c[pair0] : 1.0f;
    const float s0 = is_rope ? smem_s[pair0] : 0.0f;
    const float c1 = is_rope ? smem_c[pair0 + 1] : 1.0f;
    const float s1 = is_rope ? smem_s[pair0 + 1] : 0.0f;

    for (int h = warp; h < n_heads; h += 8) {
        const int64_t base = (static_cast<int64_t>(t) * n_heads + h) * kIdxHeadDim;
        const uint2 raw2 = reinterpret_cast<const uint2 *>(q_raw + base)[lane];
        float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw2.x));
        float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&raw2.y));

        float v0 = f01.x, v1 = f01.y, v2 = f23.x, v3 = f23.y;
        if (is_rope) {
            float r0 = __bfloat162float(__float2bfloat16(v0 * c0 - v1 * s0));
            float r1 = __bfloat162float(__float2bfloat16(v1 * c0 + v0 * s0));
            float r2 = __bfloat162float(__float2bfloat16(v2 * c1 - v3 * s1));
            float r3 = __bfloat162float(__float2bfloat16(v3 * c1 + v2 * s1));
            v0 = r0;
            v1 = r1;
            v2 = r2;
            v3 = r3;
        }

        float local_max = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        float amax = warp_reduce_max(local_max);
        float raw_scale = fmaxf(amax, 1e-4f) * (1.0f / kFp8E4m3Max);
        float exp_f = ceilf(log2f(raw_scale));
        float q_scale = exp2f(exp_f);
        float inv_scale = exp2f(-exp_f);

        uint32_t packed = static_cast<uint32_t>(f32_to_fp8_e4m3(v0 * inv_scale)) |
                          (static_cast<uint32_t>(f32_to_fp8_e4m3(v1 * inv_scale)) << 8) |
                          (static_cast<uint32_t>(f32_to_fp8_e4m3(v2 * inv_scale)) << 16) |
                          (static_cast<uint32_t>(f32_to_fp8_e4m3(v3 * inv_scale)) << 24);
        reinterpret_cast<uint32_t *>(out_q_fp8 + base)[lane] = packed;

        if (lane == 0) {
            float w = load_f32_or_bf16(
                weights_in,
                static_cast<int64_t>(t) * weights_row_stride + weights_col_offset + h,
                weights_is_bf16);
            if (!weights_is_bf16 && weights_round_bf16) {
                w = __bfloat162float(__float2bfloat16(w));
            }
            out_weights[static_cast<int64_t>(t) * n_heads + h] = w * q_scale * softmax_head_scale;
        }
    }
}

// Unpack all-gathered per-rank [q_fp8(T * local_heads * 128) | w_f32(T * local_heads * 4)]
// shards into contiguous [T, tp_size * local_heads, 128] FP8 + [T, tp_size * local_heads] F32.
// Grid: (num_tokens, 1, 1), Block: 256 threads (8 warps).
// Each warp copies one head's 128B row via 32 coalesced 4B uint32_t loads/stores (1 exact L2 line),
// and lane 0 copies the corresponding folded FP32 weight.
__global__ void indexer_unpack_gathered_q_weights_kernel(
    const uint8_t *gathered,      // [tp_size, shard_stride_bytes]
    uint8_t *out_q_fp8,           // [T, tp_size * local_heads, 128]
    float *out_weights,           // [T, tp_size * local_heads]
    int32_t num_tokens,
    int32_t tp_size,
    int32_t local_heads,
    int64_t shard_stride_bytes) {
    const int t = blockIdx.x;
    if (t >= num_tokens) return;

    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31; // 0..31 => 4 bytes/lane = 128B head row
    const int total_heads = tp_size * local_heads;
    const int64_t q_shard_bytes =
        static_cast<int64_t>(num_tokens) * local_heads * kIdxHeadDim;

    for (int gh = warp; gh < total_heads; gh += 8) {
        const int r = gh / local_heads;
        const int lh = gh - r * local_heads;
        const uint8_t *rank_base = gathered + static_cast<int64_t>(r) * shard_stride_bytes;
        const int64_t src_q_off =
            (static_cast<int64_t>(t) * local_heads + lh) * kIdxHeadDim;
        const int64_t dst_q_off =
            (static_cast<int64_t>(t) * total_heads + gh) * kIdxHeadDim;

        reinterpret_cast<uint32_t *>(out_q_fp8 + dst_q_off)[lane] =
            reinterpret_cast<const uint32_t *>(rank_base + src_q_off)[lane];

        if (lane == 0) {
            const float *src_w = reinterpret_cast<const float *>(rank_base + q_shard_bytes);
            out_weights[static_cast<int64_t>(t) * total_heads + gh] =
                src_w[static_cast<int64_t>(t) * local_heads + lh];
        }
    }
}

// Compute per-token visible compressed key count `(pos + 1) // cr` AND candidate block count
// for ALL `0..num_tokens` (guaranteeing 0 on trailing CUDA-graph padded tokens).
__global__ void compute_visible_compressed_lens_kernel(
    const int32_t *cu_seqlens_q,
    const int32_t *seq_lens,
    const int32_t *token_to_req,
    const int64_t *slot_mapping, // nullable
    int32_t num_tokens,
    int32_t num_reqs,
    int32_t compress_ratio,
    int32_t is_causal,
    int32_t cand_block_size,
    int32_t *out_vis_lens,
    int32_t *out_num_blocks) { // nullable
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_tokens) return;
    int vis = 0;
    const int active_tokens = (num_reqs > 0) ? cu_seqlens_q[num_reqs] : 0;
    if (t < active_tokens && (slot_mapping == nullptr || slot_mapping[t] >= 0)) {
        int req = token_to_req[t];
        int q_start = cu_seqlens_q[req];
        int q_len = cu_seqlens_q[req + 1] - q_start;
        int seq_len = seq_lens[req];
        int eff_len = is_causal ? (seq_len - q_len + (t - q_start) + 1) : seq_len;
        if (eff_len > 0) {
            vis = eff_len / compress_ratio;
        }
    }
    out_vis_lens[t] = vis;
    if (out_num_blocks != nullptr) {
        out_num_blocks[t] =
            (vis > 0 && cand_block_size > 0) ? ((vis + cand_block_size - 1) / cand_block_size) : 0;
    }
}

// Direct all-candidates bypass when `max_seq_len // cr <= topk`.
__global__ void indexer_short_context_bypass_kernel(
    const int32_t *vis_lens,
    int32_t *out_topk,
    int32_t *candidate_blocks, // nullable unless is_candidate_source
    int32_t num_tokens,
    int32_t topk,
    int32_t is_candidate_source,
    int32_t cand_topk_blocks,
    int32_t cand_block_size) {
    const int t = blockIdx.x;
    if (t >= num_tokens) return;
    const int nkeys = vis_lens[t];
    int32_t *row = out_topk + static_cast<int64_t>(t) * topk;
    for (int j = threadIdx.x; j < topk; j += blockDim.x) {
        row[j] = (j < nkeys) ? j : -1;
    }
    if (is_candidate_source && candidate_blocks != nullptr && cand_topk_blocks > 0) {
        int nblocks = (nkeys + cand_block_size - 1) / cand_block_size;
        int32_t *crow = candidate_blocks + static_cast<int64_t>(t) * cand_topk_blocks;
        for (int b = threadIdx.x; b < cand_topk_blocks; b += blockDim.x) {
            crow[b] = (b < nblocks) ? b : -1;
        }
    }
}

// Cooperative 128-thread load of Q_fp8[t, 0..n_heads, 0..128] + weights[t, 0..n_heads]
// into bank-conflict-free `q_smem[kMaxHeads][33]` (stride 33 u32 => 0 bank conflicts).
template <int kMaxHeads>
__device__ __forceinline__ void load_q_fp8_to_smem_128(
    const uint8_t *q_fp8,
    const float *weights,
    int32_t t,
    int32_t n_heads,
    uint32_t q_smem[kMaxHeads][33],
    float w_smem[kMaxHeads]) {
    const int tid = threadIdx.x; // 0..127
    const uint32_t *q_u32 =
        reinterpret_cast<const uint32_t *>(q_fp8 + static_cast<int64_t>(t) * n_heads * kIdxHeadDim);
    // 128 threads load 32 heads per iteration (8 uint32s = 32 B per thread).
    const int g = tid & 3;
    const int w0 = g * 8;
    #pragma unroll
    for (int h_off = 0; h_off < kMaxHeads; h_off += 32) {
        const int h = h_off + (tid >> 2);
        if (h < n_heads) {
            const uint4 v0 = *reinterpret_cast<const uint4 *>(q_u32 + h * 32 + w0);
            const uint4 v1 = *reinterpret_cast<const uint4 *>(q_u32 + h * 32 + w0 + 4);
            q_smem[h][w0 + 0] = v0.x;
            q_smem[h][w0 + 1] = v0.y;
            q_smem[h][w0 + 2] = v0.z;
            q_smem[h][w0 + 3] = v0.w;
            q_smem[h][w0 + 4] = v1.x;
            q_smem[h][w0 + 5] = v1.y;
            q_smem[h][w0 + 6] = v1.z;
            q_smem[h][w0 + 7] = v1.w;
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) q_smem[h][w0 + k] = 0u;
        }
    }
    if (tid < kMaxHeads) {
        w_smem[tid] = (tid < n_heads) ? weights[static_cast<int64_t>(t) * n_heads + tid] : 0.0f;
    }
}

// Compute 8 ReLU-weighted MQA logits (2 per lane in lanes 0..3) for one warp owning 8 keys
// already loaded into `k_b[4][2]` + `(k_sc_even, k_sc_odd)` via native FP8 mma.sync.m16n8k32!
template <int kMaxHeads>
__device__ __forceinline__ void eval_8keys_mqa_fp8_mma(
    const uint32_t q_smem[kMaxHeads][33],
    const float w_smem[kMaxHeads],
    const uint32_t k_b[4][2],
    float k_sc_even,
    float k_sc_odd,
    int32_t n_heads,
    int lane,
    float &score_even_out,
    float &score_odd_out) {
    const int group_id = lane >> 2;  // 0..7
    const int tid_in_grp = lane & 3; // 0..3

    // Tile 0: heads 0..15
    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
    #pragma unroll
    for (int kt = 0; kt < 4; ++kt) {
        const int col0 = kt * 8 + tid_in_grp;
        const int col1 = col0 + 4;
        const uint32_t a0 = q_smem[group_id][col0];
        const uint32_t a1 = q_smem[group_id + 8][col0];
        const uint32_t a2 = q_smem[group_id][col1];
        const uint32_t a3 = q_smem[group_id + 8][col1];
        mma_m16n8k32_e4m3_f32(d0, d1, d2, d3, a0, a1, a2, a3, k_b[kt][0], k_b[kt][1], d0, d1, d2, d3);
    }

    const float w0_lo = w_smem[group_id];
    const float w0_hi = w_smem[group_id + 8];
    float acc_even = w0_lo * fmaxf(d0 * k_sc_even, 0.0f) + w0_hi * fmaxf(d2 * k_sc_even, 0.0f);
    float acc_odd  = w0_lo * fmaxf(d1 * k_sc_odd,  0.0f) + w0_hi * fmaxf(d3 * k_sc_odd,  0.0f);

    // Remaining 16-head tiles: 16..31 (and 32..47, 48..63 when kMaxHeads == 64)
    #pragma unroll
    for (int tile = 1; tile < kMaxHeads / 16; ++tile) {
        const int h_base = tile * 16;
        if (n_heads > h_base) {
            float e0 = 0.f, e1 = 0.f, e2 = 0.f, e3 = 0.f;
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int col0 = kt * 8 + tid_in_grp;
                const int col1 = col0 + 4;
                const uint32_t a0 = q_smem[h_base + group_id][col0];
                const uint32_t a1 = q_smem[h_base + 8 + group_id][col0];
                const uint32_t a2 = q_smem[h_base + group_id][col1];
                const uint32_t a3 = q_smem[h_base + 8 + group_id][col1];
                mma_m16n8k32_e4m3_f32(e0, e1, e2, e3, a0, a1, a2, a3, k_b[kt][0], k_b[kt][1], e0, e1, e2, e3);
            }
            const float wt_lo = w_smem[h_base + group_id];
            const float wt_hi = w_smem[h_base + 8 + group_id];
            acc_even += wt_lo * fmaxf(e0 * k_sc_even, 0.0f) + wt_hi * fmaxf(e2 * k_sc_even, 0.0f);
            acc_odd  += wt_lo * fmaxf(e1 * k_sc_odd,  0.0f) + wt_hi * fmaxf(e3 * k_sc_odd,  0.0f);
        }
    }

    // Sum across group_id = 0..7 (lane stride +16, +8, +4); lanes 0..3 hold final 8 logits!
    acc_even += __shfl_xor_sync(0xffffffffu, acc_even, 16);
    acc_even += __shfl_xor_sync(0xffffffffu, acc_even, 8);
    acc_even += __shfl_xor_sync(0xffffffffu, acc_even, 4);
    acc_odd  += __shfl_xor_sync(0xffffffffu, acc_odd,  16);
    acc_odd  += __shfl_xor_sync(0xffffffffu, acc_odd,  8);
    acc_odd  += __shfl_xor_sync(0xffffffffu, acc_odd,  4);

    score_even_out = acc_even;
    score_odd_out = acc_odd;
}

constexpr int kIdxDenseQChunk = 32;
constexpr int kIdxPrefillQChunk = 64;

// Helper to load 8 keys into `k_b[4][2]` + `(k_sc_even, k_sc_odd)`.
__device__ __forceinline__ void load_8keys_regs(
    const uint8_t *k_cache,
    const int32_t *bt_row,
    int32_t k_page_tokens,
    int64_t k_page_stride,
    int64_t scale_off,
    int32_t s_base,
    int32_t max_vis_chunk,
    int group_id,
    int tid_in_grp,
    uint32_t k_b[4][2],
    float &k_sc_even,
    float &k_sc_odd) {
    const int s_k = s_base + group_id;
    if (s_k < max_vis_chunk) {
        int32_t pg, rw;
        decompose_k_idx(s_k, k_page_tokens, pg, rw);
        const uint8_t *pb = k_cache + static_cast<int64_t>(bt_row[pg]) * k_page_stride;
        const uint32_t *k_u32 = reinterpret_cast<const uint32_t *>(pb + static_cast<int64_t>(rw) * kIdxHeadDim);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            k_b[kt][0] = k_u32[kt * 8 + tid_in_grp];
            k_b[kt][1] = k_u32[kt * 8 + 4 + tid_in_grp];
        }
    } else {
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            k_b[kt][0] = 0u;
            k_b[kt][1] = 0u;
        }
    }
    const int s_e = s_base + 2 * tid_in_grp;
    const int s_o = s_e + 1;
    k_sc_even = 0.0f;
    k_sc_odd = 0.0f;
    if (s_e < max_vis_chunk) {
        int32_t pg, rw;
        decompose_k_idx(s_e, k_page_tokens, pg, rw);
        const uint8_t *pb = k_cache + static_cast<int64_t>(bt_row[pg]) * k_page_stride;
        k_sc_even = reinterpret_cast<const float *>(pb + scale_off)[rw];
    }
    if (s_o < max_vis_chunk) {
        int32_t pg, rw;
        decompose_k_idx(s_o, k_page_tokens, pg, rw);
        const uint8_t *pb = k_cache + static_cast<int64_t>(bt_row[pg]) * k_page_stride;
        k_sc_odd = reinterpret_cast<const float *>(pb + scale_off)[rw];
    }
}

// Prefill Double-K Dense Paged FP8 Tensor Core MQA ReLU Logits (`num_tokens >= 64`):
// Each CTA holds 64 keys (16 keys/warp in 16 regs/lane) across up to 64 query tokens,
// cutting BOTH K DRAM reads 2x AND Q L2 reads 2x vs 32-key/32-token tiling!
template <int kMaxHeads>
__global__ void indexer_paged_mqa_logits_dense_fp8_prefill_kernel(
    const uint8_t *q_fp8,
    const float *weights,
    const uint8_t *k_cache,
    const int32_t *block_table,
    const int32_t *cu_seqlens_q,
    const int32_t *vis_lens,
    float *out_logits,
    float *out_block_scores,
    int32_t tok_start,
    int32_t tok_end,
    int32_t num_reqs,
    int32_t n_heads,
    int32_t bt_stride,
    int32_t k_page_tokens,
    int64_t k_page_stride,
    int32_t max_vis_keys,
    int32_t max_blocks) {
    const int req = blockIdx.y;
    if (req >= num_reqs) return;

    const int q_start = max(cu_seqlens_q[req], tok_start);
    const int q_end = min(cu_seqlens_q[req + 1], tok_end);
    if (q_start >= q_end) return;
    const int t0 = q_start + blockIdx.z * kIdxPrefillQChunk;
    if (t0 >= q_end) return;
    const int t1 = min(q_end, t0 + kIdxPrefillQChunk);

    const int warp = threadIdx.x >> 5;  // 0..3 => 4 warps x 16 keys = 64 keys/CTA
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    const int key_blk_base = blockIdx.x * 64;
    const int s_base0 = key_blk_base + warp * 16;
    const int s_base1 = s_base0 + 8;
    const int blk_id0 = blockIdx.x * 8 + warp * 2;
    const int blk_id1 = blk_id0 + 1;

    int max_vis_chunk = 0;
    for (int t = t0; t < t1; ++t) {
        max_vis_chunk = max(max_vis_chunk, vis_lens[t]);
    }
    max_vis_chunk = min(max_vis_chunk, max_vis_keys);

    // Strictly bound dense writes to each token's actual `vis_lens[t]` / `num_blocks[t]`:
    // `deterministic_radix_topk_kernel` reads ONLY `0..vis_lens[t]` (`0..num_blocks[t]`), so
    // writing `-INFINITY` out to `max_vis_keys` / `max_blocks` is dead DRAM bandwidth!
    if (max_vis_chunk <= key_blk_base) {
        return;
    }

    const int32_t *bt_row = block_table + static_cast<int64_t>(req) * bt_stride;
    const int64_t scale_off = static_cast<int64_t>(k_page_tokens) * kIdxHeadDim;

    uint32_t k_b0[4][2], k_b1[4][2];
    float k_sc0_e, k_sc0_o, k_sc1_e, k_sc1_o;
    load_8keys_regs(k_cache, bt_row, k_page_tokens, k_page_stride, scale_off,
                    s_base0, max_vis_chunk, group_id, tid_in_grp, k_b0, k_sc0_e, k_sc0_o);
    load_8keys_regs(k_cache, bt_row, k_page_tokens, k_page_stride, scale_off,
                    s_base1, max_vis_chunk, group_id, tid_in_grp, k_b1, k_sc1_e, k_sc1_o);

    __shared__ uint32_t q_smem[kMaxHeads][33];
    __shared__ float w_smem[kMaxHeads];

    for (int t = t0; t < t1; ++t) {
        const int nkeys = vis_lens[t];
        // Causal upper-triangle fast skip: avoid Q load, 16 FP8 MMAs, and dead `-inf` writes!
        if (nkeys <= key_blk_base) {
            continue;
        }
        load_q_fp8_to_smem_128<kMaxHeads>(q_fp8, weights, t, n_heads, q_smem, w_smem);
        __syncthreads();

        float sc0_e = 0.0f, sc0_o = 0.0f, sc1_e = 0.0f, sc1_o = 0.0f;
        eval_8keys_mqa_fp8_mma<kMaxHeads>(q_smem, w_smem, k_b0, k_sc0_e, k_sc0_o, n_heads, lane, sc0_e, sc0_o);
        eval_8keys_mqa_fp8_mma<kMaxHeads>(q_smem, w_smem, k_b1, k_sc1_e, k_sc1_o, n_heads, lane, sc1_e, sc1_o);

        if (group_id == 0) {
            const int64_t local_t = static_cast<int64_t>(t - tok_start);
            float *lrow = out_logits + local_t * max_vis_keys;
            const int s0e = s_base0 + 2 * tid_in_grp;
            const int s0o = s0e + 1;
            const float v0e = (s0e < nkeys) ? sc0_e : -INFINITY;
            const float v0o = (s0o < nkeys) ? sc0_o : -INFINITY;
            if (s0e < nkeys && s0e < max_vis_keys) lrow[s0e] = sc0_e;
            if (s0o < nkeys && s0o < max_vis_keys) lrow[s0o] = sc0_o;

            const int s1e = s_base1 + 2 * tid_in_grp;
            const int s1o = s1e + 1;
            const float v1e = (s1e < nkeys) ? sc1_e : -INFINITY;
            const float v1o = (s1o < nkeys) ? sc1_o : -INFINITY;
            if (s1e < nkeys && s1e < max_vis_keys) lrow[s1e] = sc1_e;
            if (s1o < nkeys && s1o < max_vis_keys) lrow[s1o] = sc1_o;

            if (out_block_scores != nullptr) {
                const int nblocks = (nkeys + 7) >> 3;
                float bmax0 = fmaxf(v0e, v0o);
                bmax0 = fmaxf(bmax0, __shfl_xor_sync(0x0fu, bmax0, 2));
                bmax0 = fmaxf(bmax0, __shfl_xor_sync(0x0fu, bmax0, 1));
                float bmax1 = fmaxf(v1e, v1o);
                bmax1 = fmaxf(bmax1, __shfl_xor_sync(0x0fu, bmax1, 2));
                bmax1 = fmaxf(bmax1, __shfl_xor_sync(0x0fu, bmax1, 1));
                if (tid_in_grp == 0) {
                    float *brow = out_block_scores + local_t * max_blocks;
                    if (blk_id0 < nblocks && blk_id0 < max_blocks) brow[blk_id0] = bmax0;
                    if (blk_id1 < nblocks && blk_id1 < max_blocks) brow[blk_id1] = bmax1;
                }
            }
        }
        __syncthreads(); // mandatory stage-release fence before next token refills q_smem!
    }
}

// Native SM121 FP8 Tensor Core Dense Paged MQA ReLU Logits + Optional Fused L20 Block Max:
//   logits[t, s] = sum_{h=0..n_heads-1} w[t, h] * ReLU((q_fp8[t, h] · k_fp8[s]) * k_scale[s])
// Grid: (ceil(max_vis_keys / 32), num_reqs, ceil(num_tokens / 32)), block = 128 (4 warps = 32 keys).
// Loads K ONCE into 8 registers/lane and reuses it across ALL query tokens of that request (up to 32x)!
template <int kMaxHeads>
__global__ void indexer_paged_mqa_logits_dense_fp8_kernel(
    const uint8_t *q_fp8,       // [T, n_heads, 128]
    const float *weights,       // [T, n_heads]
    const uint8_t *k_cache,     // [num_pages, page_stride_bytes] (132 B/row segregated)
    const int32_t *block_table, // [num_reqs, bt_stride]
    const int32_t *cu_seqlens_q,// [num_reqs + 1]
    const int32_t *vis_lens,    // [T]
    float *out_logits,          // [T, max_vis_keys]
    float *out_block_scores,    // nullable; fused L20 max over 8-key blocks [T, max_blocks]
    int32_t *out_num_blocks,    // nullable; [T]
    int32_t num_reqs,
    int32_t n_heads,
    int32_t bt_stride,
    int32_t k_page_tokens,
    int64_t k_page_stride,
    int32_t max_vis_keys,
    int32_t max_blocks) {
    const int req = blockIdx.y;
    if (req >= num_reqs) return;

    const int q_start = cu_seqlens_q[req];
    const int q_end = cu_seqlens_q[req + 1];
    const int t0 = q_start + blockIdx.z * kIdxDenseQChunk;
    if (t0 >= q_end) return;
    const int t1 = min(q_end, t0 + kIdxDenseQChunk);

    const int warp = threadIdx.x >> 5;  // 0..3 => 4 groups of 8 keys = 32 keys
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;     // 0..7
    const int tid_in_grp = lane & 3;    // 0..3

    const int key_blk_base = blockIdx.x * 32;
    const int s_base = key_blk_base + warp * 8;
    const int blk_id = blockIdx.x * 4 + warp;

    // Determine max visible key length across tokens in [t0, t1) to skip out-of-range DRAM reads.
    int max_vis_chunk = 0;
    for (int t = t0; t < t1; ++t) {
        max_vis_chunk = max(max_vis_chunk, vis_lens[t]);
    }
    max_vis_chunk = min(max_vis_chunk, max_vis_keys);

    // Strictly bound dense decode/verify writes to each row's actual `vis_lens[t]` / `num_blocks[t]`:
    // skip ALL out-of-range CTAs without writing dead `-INFINITY` up to `seq_bucket` (`max_vis_keys`).
    if (max_vis_chunk <= key_blk_base) {
        if (blockIdx.x == 0 && warp == 0 && lane == 0 && out_block_scores != nullptr &&
            out_num_blocks != nullptr) {
            for (int t = t0; t < t1; ++t) {
                const int nk = vis_lens[t];
                out_num_blocks[t] = (nk > 0) ? ((nk + 7) >> 3) : 0;
            }
        }
        return;
    }

    // Load this warp's 8 keys ONCE into registers (8 uint32s + 2 float scales per lane).
    const int32_t *bt_row = block_table + static_cast<int64_t>(req) * bt_stride;
    const int64_t scale_off = static_cast<int64_t>(k_page_tokens) * kIdxHeadDim;
    const int s_k = s_base + group_id;

    uint32_t k_b[4][2];
    if (s_k < max_vis_chunk) {
        int32_t pg, rw;
        decompose_k_idx(s_k, k_page_tokens, pg, rw);
        const int32_t phys_page = bt_row[pg];
        const uint8_t *page_base = k_cache + static_cast<int64_t>(phys_page) * k_page_stride;
        const uint32_t *k_u32 = reinterpret_cast<const uint32_t *>(page_base + static_cast<int64_t>(rw) * kIdxHeadDim);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            k_b[kt][0] = k_u32[kt * 8 + tid_in_grp];
            k_b[kt][1] = k_u32[kt * 8 + 4 + tid_in_grp];
        }
    } else {
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            k_b[kt][0] = 0u;
            k_b[kt][1] = 0u;
        }
    }

    const int s_e = s_base + 2 * tid_in_grp;
    const int s_o = s_e + 1;
    float k_sc_even = 0.0f;
    float k_sc_odd = 0.0f;
    if (s_e < max_vis_chunk) {
        int32_t pg, rw;
        decompose_k_idx(s_e, k_page_tokens, pg, rw);
        const uint8_t *pb = k_cache + static_cast<int64_t>(bt_row[pg]) * k_page_stride;
        k_sc_even = reinterpret_cast<const float *>(pb + scale_off)[rw];
    }
    if (s_o < max_vis_chunk) {
        int32_t pg, rw;
        decompose_k_idx(s_o, k_page_tokens, pg, rw);
        const uint8_t *pb = k_cache + static_cast<int64_t>(bt_row[pg]) * k_page_stride;
        k_sc_odd = reinterpret_cast<const float *>(pb + scale_off)[rw];
    }

    __shared__ uint32_t q_smem[kMaxHeads][33];
    __shared__ float w_smem[kMaxHeads];

    for (int t = t0; t < t1; ++t) {
        const int nkeys = vis_lens[t];
        // Uniform across CTA: skip Q load, FP8 MMAs, and dead `-inf` writes when all 32 keys >= nkeys.
        if (nkeys <= key_blk_base) {
            if (blockIdx.x == 0 && warp == 0 && lane == 0 && out_block_scores != nullptr &&
                out_num_blocks != nullptr) {
                out_num_blocks[t] = (nkeys > 0) ? ((nkeys + 7) >> 3) : 0;
            }
            continue;
        }
        load_q_fp8_to_smem_128<kMaxHeads>(q_fp8, weights, t, n_heads, q_smem, w_smem);
        __syncthreads();

        float sc_even = 0.0f, sc_odd = 0.0f;
        eval_8keys_mqa_fp8_mma<kMaxHeads>(q_smem, w_smem, k_b, k_sc_even, k_sc_odd, n_heads, lane, sc_even, sc_odd);

        if (group_id == 0) {
            float *lrow = out_logits + static_cast<int64_t>(t) * max_vis_keys;
            if (s_e < nkeys && s_e < max_vis_keys) lrow[s_e] = sc_even;
            if (s_o < nkeys && s_o < max_vis_keys) lrow[s_o] = sc_odd;

            if (out_block_scores != nullptr) {
                const int nblocks = (nkeys + 7) >> 3;
                float v_e = (s_e < nkeys) ? sc_even : -INFINITY;
                float v_o = (s_o < nkeys) ? sc_odd  : -INFINITY;
                float bmax = fmaxf(v_e, v_o);
                bmax = fmaxf(bmax, __shfl_xor_sync(0x0fu, bmax, 2));
                bmax = fmaxf(bmax, __shfl_xor_sync(0x0fu, bmax, 1));
                if (tid_in_grp == 0) {
                    if (blk_id < nblocks && blk_id < max_blocks) {
                        out_block_scores[static_cast<int64_t>(t) * max_blocks + blk_id] = bmax;
                    }
                    if (blockIdx.x == 0 && warp == 0 && out_num_blocks != nullptr) {
                        out_num_blocks[t] = nblocks;
                    }
                }
            }
        }
        __syncthreads(); // mandatory stage-release fence before next token refills q_smem!
    }
}

// Native SM121 FP8 Tensor Core Bounded Candidate-Pruned Paged MQA ReLU Logits (L > 20):
// Only scores compressed keys belonging to the L20 top-2048 candidate blocks (<= 16,384 keys),
// strictly bounded per row to `active_blocks = min(ceil(vis_lens[t] / cand_block_size), cand_active_cap)`:
// - CTAs beyond `active_blocks` exit immediately BEFORE loading `q_smem` (0 Q loads, 0 dead `-inf`/`-1` writes).
// - Emits per-row `out_cand_row_lens[t] = active_blocks * cand_block_size` so downstream
//   `deterministic_radix_topk_kernel` scans ONLY `[0, active_blocks * cand_block_size)` instead of 16,384.
// Grid: (ceil(cand_active_cap / (4 * blocks_per_warp)), num_tokens), block = 128.
template <int kMaxHeads>
__global__ void indexer_paged_mqa_logits_candidates_fp8_kernel(
    const uint8_t *q_fp8,            // [T, n_heads, 128]
    const float *weights,            // [T, n_heads]
    const uint8_t *k_cache,          // [num_pages, k_page_stride]
    const int32_t *block_table,      // [num_reqs, bt_stride]
    const int32_t *token_to_req,
    const int32_t *vis_lens,         // [T]
    const int32_t *candidate_blocks, // [T, cand_row_stride]
    float *out_cand_scores,          // [T, cand_active_cap * cand_block_size]
    int32_t *out_cand_key_ids,       // [T, cand_active_cap * cand_block_size]
    int32_t *out_cand_row_lens,      // nullable; [T] active prefix length in out_cand_{scores,key_ids}
    int32_t num_tokens,
    int32_t n_heads,
    int32_t bt_stride,
    int32_t k_page_tokens,
    int64_t k_page_stride,
    int32_t cand_row_stride,
    int32_t cand_active_cap,
    int32_t cand_block_size,
    int32_t blocks_per_warp) {
    const int t = blockIdx.y;
    if (t >= num_tokens) return;

    const int nkeys = vis_lens[t];
    const int nblocks = (nkeys > 0 && cand_block_size > 0)
                            ? ((nkeys + cand_block_size - 1) / cand_block_size)
                            : 0;
    const int active_blocks = (nblocks < cand_active_cap) ? nblocks : cand_active_cap;
    if (blockIdx.x == 0 && threadIdx.x == 0 && out_cand_row_lens != nullptr) {
        out_cand_row_lens[t] = active_blocks * cand_block_size;
    }

    // Uniform CTA-level early exit: skip Q smem load & dead `-inf`/`-1` writes beyond `vis_lens[t]`.
    const int cta_bi_start = blockIdx.x * 4 * blocks_per_warp;
    if (cta_bi_start >= active_blocks) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;

    __shared__ uint32_t q_smem[kMaxHeads][33];
    __shared__ float w_smem[kMaxHeads];
    load_q_fp8_to_smem_128<kMaxHeads>(q_fp8, weights, t, n_heads, q_smem, w_smem);
    __syncthreads();

    const int req = token_to_req[t];
    const int32_t *bt_row = block_table + static_cast<int64_t>(req) * bt_stride;
    const int64_t scale_off = static_cast<int64_t>(k_page_tokens) * kIdxHeadDim;
    const int64_t total_cands = static_cast<int64_t>(cand_active_cap) * cand_block_size;

    const int bi_start = cta_bi_start + warp * blocks_per_warp;
    for (int rep = 0; rep < blocks_per_warp; ++rep) {
        const int bi = bi_start + rep;
        if (bi >= active_blocks) break;

        const int blk_id = candidate_blocks[static_cast<int64_t>(t) * cand_row_stride + bi];
        const int64_t out_base =
            static_cast<int64_t>(t) * total_cands + static_cast<int64_t>(bi) * cand_block_size;

        if (blk_id < 0 || blk_id * cand_block_size >= nkeys) {
            for (int j = lane; j < cand_block_size; j += 32) {
                out_cand_scores[out_base + j] = -INFINITY;
                out_cand_key_ids[out_base + j] = -1;
            }
            continue;
        }

        // Fast path for standard 8-key blocks aligned inside 32/64-token pages (1 bt_row lookup/block).
        if (cand_block_size == 8 && (k_page_tokens == 64 || k_page_tokens == 32)) {
            const int s_base = blk_id << 3;
            int32_t pg, rw0;
            decompose_k_idx(s_base, k_page_tokens, pg, rw0);
            const uint8_t *pb = k_cache + static_cast<int64_t>(bt_row[pg]) * k_page_stride;
            const int s_k = s_base + group_id;

            uint32_t k_b[4][2];
            if (s_k < nkeys) {
                const uint32_t *k_u32 = reinterpret_cast<const uint32_t *>(
                    pb + static_cast<int64_t>(rw0 + group_id) * kIdxHeadDim);
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    k_b[kt][0] = k_u32[kt * 8 + tid_in_grp];
                    k_b[kt][1] = k_u32[kt * 8 + 4 + tid_in_grp];
                }
            } else {
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    k_b[kt][0] = 0u;
                    k_b[kt][1] = 0u;
                }
            }

            const float *sc_ptr = reinterpret_cast<const float *>(pb + scale_off) + rw0;
            const int j_e = 2 * tid_in_grp;
            const int j_o = j_e + 1;
            const int s_e = s_base + j_e;
            const int s_o = s_base + j_o;
            const float k_sc_even = (s_e < nkeys) ? sc_ptr[j_e] : 0.0f;
            const float k_sc_odd = (s_o < nkeys) ? sc_ptr[j_o] : 0.0f;

            float sc_even = 0.0f, sc_odd = 0.0f;
            eval_8keys_mqa_fp8_mma<kMaxHeads>(q_smem, w_smem, k_b, k_sc_even, k_sc_odd, n_heads, lane, sc_even, sc_odd);

            if (group_id == 0) {
                out_cand_scores[out_base + j_e] = (s_e < nkeys) ? sc_even : -INFINITY;
                out_cand_key_ids[out_base + j_e] = (s_e < nkeys) ? s_e : -1;
                out_cand_scores[out_base + j_o] = (s_o < nkeys) ? sc_odd : -INFINITY;
                out_cand_key_ids[out_base + j_o] = (s_o < nkeys) ? s_o : -1;
            }
            continue;
        }

        for (int sub = 0; sub < cand_block_size; sub += 8) {
            const int s_base = blk_id * cand_block_size + sub;
            const int s_k = s_base + group_id;

            uint32_t k_b[4][2];
            if ((sub + group_id) < cand_block_size && s_k < nkeys) {
                int32_t pg, rw;
                decompose_k_idx(s_k, k_page_tokens, pg, rw);
                const uint8_t *pb = k_cache + static_cast<int64_t>(bt_row[pg]) * k_page_stride;
                const uint32_t *k_u32 = reinterpret_cast<const uint32_t *>(pb + static_cast<int64_t>(rw) * kIdxHeadDim);
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    k_b[kt][0] = k_u32[kt * 8 + tid_in_grp];
                    k_b[kt][1] = k_u32[kt * 8 + 4 + tid_in_grp];
                }
            } else {
                #pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    k_b[kt][0] = 0u;
                    k_b[kt][1] = 0u;
                }
            }

            const int j_e = sub + 2 * tid_in_grp;
            const int j_o = j_e + 1;
            const int s_e = s_base + 2 * tid_in_grp;
            const int s_o = s_e + 1;
            float k_sc_even = 0.0f, k_sc_odd = 0.0f;
            if (j_e < cand_block_size && s_e < nkeys) {
                int32_t pg, rw;
                decompose_k_idx(s_e, k_page_tokens, pg, rw);
                const uint8_t *pb = k_cache + static_cast<int64_t>(bt_row[pg]) * k_page_stride;
                k_sc_even = reinterpret_cast<const float *>(pb + scale_off)[rw];
            }
            if (j_o < cand_block_size && s_o < nkeys) {
                int32_t pg, rw;
                decompose_k_idx(s_o, k_page_tokens, pg, rw);
                const uint8_t *pb = k_cache + static_cast<int64_t>(bt_row[pg]) * k_page_stride;
                k_sc_odd = reinterpret_cast<const float *>(pb + scale_off)[rw];
            }

            float sc_even = 0.0f, sc_odd = 0.0f;
            eval_8keys_mqa_fp8_mma<kMaxHeads>(q_smem, w_smem, k_b, k_sc_even, k_sc_odd, n_heads, lane, sc_even, sc_odd);

            if (group_id == 0) {
                if (j_e < cand_block_size) {
                    if (s_e < nkeys) {
                        out_cand_scores[out_base + j_e] = sc_even;
                        out_cand_key_ids[out_base + j_e] = s_e;
                    } else {
                        out_cand_scores[out_base + j_e] = -INFINITY;
                        out_cand_key_ids[out_base + j_e] = -1;
                    }
                }
                if (j_o < cand_block_size) {
                    if (s_o < nkeys) {
                        out_cand_scores[out_base + j_o] = sc_odd;
                        out_cand_key_ids[out_base + j_o] = s_o;
                    } else {
                        out_cand_scores[out_base + j_o] = -INFINITY;
                        out_cand_key_ids[out_base + j_o] = -1;
                    }
                }
            }
        }
    }
}

// Fallback max-score per block kernel (used only if cand_block_size != 8; standard size 8 is fused!).
__global__ void reduce_candidate_block_scores_kernel(
    const float *logits,     // [T, max_vis_keys]
    const int32_t *vis_lens, // [T]
    float *out_block_scores, // [T, max_blocks]
    int32_t *out_num_blocks, // [T]
    int32_t num_tokens,
    int32_t max_vis_keys,
    int32_t cand_block_size,
    int32_t max_blocks) {
    const int t = blockIdx.y;
    if (t >= num_tokens) return;
    const int nkeys = vis_lens[t];
    const int nblocks = (nkeys + cand_block_size - 1) / cand_block_size;
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        out_num_blocks[t] = nblocks;
    }
    const int b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= max_blocks || b >= nblocks) return;
    const float *row = logits + static_cast<int64_t>(t) * max_vis_keys;
    const int s0 = b * cand_block_size;
    const int s1 = min(s0 + cand_block_size, nkeys);
    float mx = -INFINITY;
    for (int s = s0; s < s1; ++s) {
        mx = fmaxf(mx, row[s]);
    }
    out_block_scores[static_cast<int64_t>(t) * max_blocks + b] = mx;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    if (isnan(f)) return 0u;
    uint32_t u = __float_as_uint(f);
    uint32_t mask = static_cast<uint32_t>(-static_cast<int32_t>(u >> 31)) | 0x80000000u;
    return u ^ mask;
}

// Block-wide exclusive prefix sum for 512 uint32 values (0 or 1) using 16 warps.
__device__ __forceinline__ uint32_t block512_exclusive_scan(
    uint32_t flag, uint32_t *smem_warp_totals, uint32_t &total_out) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    uint32_t mask = __ballot_sync(0xffffffffu, flag != 0u);
    uint32_t lane_excl = __popc(mask & ((1u << lane) - 1u));
    if (lane == 31) {
        smem_warp_totals[warp] = lane_excl + (flag != 0u ? 1u : 0u);
    }
    __syncthreads();
    if (warp == 0) {
        uint32_t wt = (lane < 16) ? smem_warp_totals[lane] : 0u;
        uint32_t scan = wt;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            uint32_t prev = __shfl_up_sync(0xffffffffu, scan, off);
            if (lane >= off && lane < 16) scan += prev;
        }
        if (lane < 16) {
            smem_warp_totals[lane] = scan - wt; // exclusive
        }
        if (lane == 15) {
            smem_warp_totals[16] = scan; // block total
        }
    }
    __syncthreads();
    total_out = smem_warp_totals[16];
    uint32_t res = smem_warp_totals[warp] + lane_excl;
    __syncthreads(); // mandatory stage-release fence before smem reuse in next iteration
    return res;
}

// Helper: parallel 16-warp reverse prefix scan over `hist[nbins-1 .. 0]` (nbins in {1024, 2048})
// to find the exact winning bucket `chosen`, its count `chosen_cnt`, and remaining `rem_after`.
__device__ __forceinline__ void parallel_rev_hist_select_512(
    const uint32_t *hist,
    int nbins,
    uint32_t rem_in,
    uint32_t *smem_warp_sum,
    uint32_t &s_win_warp,
    uint32_t &s_win_rem,
    uint32_t &s_chosen,
    uint32_t &s_chosen_cnt,
    uint32_t &s_rem_out) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int per_thread = nbins >> 9; // 4 for 2048, 2 for 1024
    const int rev_base = nbins - 1 - tid * per_thread;

    uint32_t my_sum = 0u;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j < per_thread) {
            my_sum += hist[rev_base - j];
        }
    }
    uint32_t w_inc = my_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t prev = __shfl_up_sync(0xffffffffu, w_inc, off);
        if (lane >= off) w_inc += prev;
    }
    if (lane == 31) {
        smem_warp_sum[warp] = w_inc;
    }
    __syncthreads();

    if (warp == 0) {
        uint32_t wt = (lane < 16) ? smem_warp_sum[lane] : 0u;
        uint32_t w_scan = wt;
        #pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            uint32_t prev = __shfl_up_sync(0xffffffffu, w_scan, off);
            if (lane >= off && lane < 16) w_scan += prev;
        }
        uint32_t ge_mask = __ballot_sync(0xffffffffu, (lane < 16) && (w_scan >= rem_in));
        int win_w = (ge_mask != 0u) ? (__ffs(ge_mask) - 1) : 15;
        uint32_t excl = w_scan - wt;
        uint32_t rem_before = __shfl_sync(0xffffffffu, rem_in - excl, win_w);
        if (lane == 0) {
            s_win_warp = static_cast<uint32_t>(win_w);
            s_win_rem = rem_before;
        }
    }
    __syncthreads();

    if (static_cast<uint32_t>(warp) == s_win_warp) {
        uint32_t rem_in_warp = s_win_rem;
        uint32_t ge_mask = __ballot_sync(0xffffffffu, w_inc >= rem_in_warp);
        int win_lane = (ge_mask != 0u) ? (__ffs(ge_mask) - 1) : 31;
        if (lane == win_lane) {
            uint32_t rem_here = rem_in_warp - (w_inc - my_sum);
            uint32_t chosen = 0u;
            uint32_t chosen_cnt = 0u;
            for (int j = 0; j < per_thread; ++j) {
                int b = rev_base - j;
                uint32_t c = hist[b];
                if (c >= rem_here) {
                    chosen = static_cast<uint32_t>(b);
                    chosen_cnt = c;
                    break;
                }
                rem_here -= c;
            }
            s_chosen = chosen;
            s_chosen_cnt = chosen_cnt;
            s_rem_out = rem_here;
        }
    }
    __syncthreads();
}

// Fast histogram accumulate avoiding slow __match_any_sync while collapsing the
// high-frequency ReLU +0.0f bucket (0x400u in pass 0) via a 2-cycle warp ballot.
__device__ __forceinline__ void hist_add_pass0(
    uint32_t *hist, bool active, uint32_t bucket, int lane) {
    bool is_zero_b = active && (bucket == 0x400u);
    uint32_t zmask = __ballot_sync(0xffffffffu, is_zero_b);
    if (zmask != 0u && lane == (__ffs(zmask) - 1)) {
        atomicAdd(&hist[0x400u], __popc(zmask));
    }
    if (active && !is_zero_b) {
        atomicAdd(&hist[bucket], 1u);
    }
}

constexpr int kRadixSmemCandCap = 4096;

// Exact deterministic 2-read smem-compacted MSB radix top-K:
// - Read #1 (Pass 0, 11-bit top histogram, 4x unrolled MLP, fast +0.0f ballot) finds winning
//   bucket `b0` (`(key >> 21) == b0`).
// - Read #2 compacts ALL `(key >> 21) > b0` straight to `out_row` and ALL `(key >> 21) == b0`
//   into shared memory (`cand_keys/cand_ids`, up to 4096 entries — 100% in smem for real logits!),
//   finishing Passes 1 & 2 completely inside shared memory with ZERO extra DRAM/L2 scans!
// - Seamless fallback to exact global Passes 1 & 2 if `hist[b0] > 4096` (e.g. massive flat ties).
// Grid: (num_tokens,), block = 512.
__global__ void deterministic_radix_topk_kernel(
    const float *scores,     // [T, stride_n]
    const int32_t *key_ids,  // nullable; if non-null, [T, stride_n] with -1 invalid sentinel
    const int32_t *row_lens, // [T] active prefix length in scores (<= stride_n)
    int32_t *out_indices,    // [T, topk]
    int32_t num_tokens,
    int32_t stride_n,
    int32_t topk) {
    const int t = blockIdx.x;
    if (t >= num_tokens) return;
    const int tid = threadIdx.x; // 0..511
    const int lane = tid & 31;

    const float *s_row = scores + static_cast<int64_t>(t) * stride_n;
    const int32_t *id_row = (key_ids != nullptr) ? (key_ids + static_cast<int64_t>(t) * stride_n) : nullptr;
    int32_t *out_row = out_indices + static_cast<int64_t>(t) * topk;
    const int n = (row_lens != nullptr) ? min(row_lens[t], stride_n) : stride_n;

    __shared__ uint32_t hist[2048];
    __shared__ uint32_t cand_keys[kRadixSmemCandCap];
    __shared__ int32_t cand_ids[kRadixSmemCandCap];
    __shared__ uint32_t smem_warp_sum[17];
    __shared__ uint32_t smem_scan_gt[17];
    __shared__ uint32_t smem_scan_eq[17];
    __shared__ uint32_t s_valid_total;
    __shared__ uint32_t s_win_warp;
    __shared__ uint32_t s_win_rem;
    __shared__ uint32_t s_chosen;
    __shared__ uint32_t s_chosen_cnt;
    __shared__ uint32_t s_rem;

    // Step 0: count valid entries (O(1) when id_row == nullptr).
    if (id_row == nullptr) {
        if (tid == 0) s_valid_total = static_cast<uint32_t>(max(n, 0));
        __syncthreads();
    } else {
        if (tid == 0) s_valid_total = 0u;
        __syncthreads();
        uint32_t local_valid = 0u;
        for (int i = tid; i < n; i += 512) {
            if (id_row[i] >= 0) local_valid++;
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            local_valid += __shfl_xor_sync(0xffffffffu, local_valid, d);
        }
        if (lane == 0 && local_valid > 0u) {
            atomicAdd(&s_valid_total, local_valid);
        }
        __syncthreads();
    }

    const int valid_total = static_cast<int>(s_valid_total);
    if (valid_total <= topk) {
        if (id_row == nullptr) {
            for (int j = tid; j < topk; j += 512) {
                out_row[j] = (j < valid_total) ? j : -1;
            }
        } else {
            uint32_t written = 0u;
            for (int base = 0; base < n; base += 512) {
                int i = base + tid;
                int32_t kid = (i < n) ? id_row[i] : -1;
                if (__syncthreads_or(kid >= 0)) {
                    uint32_t tot = 0u;
                    uint32_t pos = block512_exclusive_scan(kid >= 0 ? 1u : 0u, smem_scan_gt, tot);
                    if (kid >= 0) {
                        out_row[written + pos] = kid;
                    }
                    written += tot;
                }
            }
            for (int j = static_cast<int>(written) + tid; j < topk; j += 512) {
                out_row[j] = -1;
            }
        }
        return;
    }

    // -------------------------------------------------------------------------
    // Read #1 (Pass 0): 11-bit MSB histogram (bits 31..21) with 4x unrolled MLP.
    // -------------------------------------------------------------------------
    for (int b = tid; b < 2048; b += 512) hist[b] = 0u;
    __syncthreads();

    for (int base = 0; base < n; base += 2048) {
        float fv[4];
        bool ok[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int i = base + u * 512 + tid;
            ok[u] = (i < n) && (id_row == nullptr || id_row[i] >= 0);
            fv[u] = ok[u] ? s_row[i] : 0.0f;
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            uint32_t b = ok[u] ? (float_to_ordered_u32(fv[u]) >> 21) : 0u;
            hist_add_pass0(hist, ok[u], b, lane);
        }
    }
    __syncthreads();

    parallel_rev_hist_select_512(
        hist, 2048, static_cast<uint32_t>(topk), smem_warp_sum,
        s_win_warp, s_win_rem, s_chosen, s_chosen_cnt, s_rem);

    const uint32_t b0 = s_chosen;
    const uint32_t b0_cnt = s_chosen_cnt;
    const uint32_t rem0 = s_rem;
    const uint32_t b0_prefix = b0 << 21;
    const uint32_t gt0_total = static_cast<uint32_t>(topk) - rem0;

    // Case A: exact boundary after Pass 0 (`b0_cnt == rem0`): keep all `key >= b0_prefix`!
    if (b0_cnt == rem0) {
        uint32_t written = 0u;
        for (int base = 0; base < n; base += 512) {
            if (written >= static_cast<uint32_t>(topk)) break;
            int i = base + tid;
            bool valid = (i < n) && (id_row == nullptr || id_row[i] >= 0);
            uint32_t is_sel = (valid && (float_to_ordered_u32(s_row[i]) >= b0_prefix)) ? 1u : 0u;
            if (__syncthreads_or(is_sel != 0u)) {
                uint32_t tot = 0u;
                uint32_t pos = block512_exclusive_scan(is_sel, smem_scan_gt, tot);
                if (is_sel && (written + pos) < static_cast<uint32_t>(topk)) {
                    out_row[written + pos] = (id_row != nullptr) ? id_row[i] : i;
                }
                written += tot;
            }
        }
        return;
    }

    // Case B (Fast 2-Read Path): `b0_cnt <= 4096` -> compact `> b0` directly to `out_row`
    // and `== b0` into shared memory, then run Passes 1 & 2 purely in shared memory!
    if (b0_cnt <= static_cast<uint32_t>(kRadixSmemCandCap)) {
        uint32_t gt_offset = 0u;
        uint32_t cand_offset = 0u;
        for (int base = 0; base < n; base += 512) {
            if (gt_offset >= gt0_total && cand_offset >= b0_cnt) break;
            int i = base + tid;
            bool valid = (i < n) && (id_row == nullptr || id_row[i] >= 0);
            uint32_t key = valid ? float_to_ordered_u32(s_row[i]) : 0u;
            uint32_t top11 = key >> 21;
            uint32_t is_gt = (valid && top11 > b0) ? 1u : 0u;
            uint32_t is_b0 = (valid && top11 == b0) ? 1u : 0u;

            if (__syncthreads_or((is_gt | is_b0) != 0u)) {
                int32_t out_id = (id_row != nullptr) ? (valid ? id_row[i] : -1) : i;
                if (gt_offset < gt0_total && __syncthreads_or(is_gt != 0u)) {
                    uint32_t blk_gt = 0u;
                    uint32_t pos_gt = block512_exclusive_scan(is_gt, smem_scan_gt, blk_gt);
                    if (is_gt && (gt_offset + pos_gt) < gt0_total) {
                        out_row[gt_offset + pos_gt] = out_id;
                    }
                    gt_offset += blk_gt;
                }
                if (cand_offset < b0_cnt && __syncthreads_or(is_b0 != 0u)) {
                    uint32_t blk_c = 0u;
                    uint32_t pos_c = block512_exclusive_scan(is_b0, smem_scan_eq, blk_c);
                    if (is_b0 && (cand_offset + pos_c) < static_cast<uint32_t>(kRadixSmemCandCap)) {
                        cand_keys[cand_offset + pos_c] = key;
                        cand_ids[cand_offset + pos_c] = out_id;
                    }
                    cand_offset += blk_c;
                }
            }
        }
        __syncthreads();

        const int nc = static_cast<int>(min(cand_offset, static_cast<uint32_t>(kRadixSmemCandCap)));
        uint32_t cur_prefix = b0_prefix;
        uint32_t cur_mask = 0xFFE00000u;
        uint32_t cur_rem = rem0;
        bool exact_ge = false;

        constexpr int kSubShifts[2] = {10, 0};
        constexpr int kSubBins[2] = {2048, 1024};
        constexpr uint32_t kSubMasks[2] = {0x7FFu, 0x3FFu};

        for (int p = 0; p < 2; ++p) {
            const int shift = kSubShifts[p];
            const int nbins = kSubBins[p];
            const uint32_t bmask = kSubMasks[p];
            for (int b = tid; b < nbins; b += 512) hist[b] = 0u;
            __syncthreads();

            for (int j = tid; j < nc; j += 512) {
                uint32_t key = cand_keys[j];
                if ((key & cur_mask) == cur_prefix) {
                    atomicAdd(&hist[(key >> shift) & bmask], 1u);
                }
            }
            __syncthreads();

            parallel_rev_hist_select_512(
                hist, nbins, cur_rem, smem_warp_sum,
                s_win_warp, s_win_rem, s_chosen, s_chosen_cnt, s_rem);
            cur_prefix |= (s_chosen << shift);
            cur_mask |= (bmask << shift);
            cur_rem = s_rem;
            if (s_chosen_cnt == cur_rem) {
                exact_ge = true;
                break;
            }
        }

        const uint32_t kth_key = cur_prefix;
        const uint32_t eq_needed = exact_ge ? 0u : cur_rem;
        const uint32_t sub_gt_total = rem0 - eq_needed;
        uint32_t sub_gt_off = 0u;
        uint32_t sub_eq_off = 0u;
        for (int base = 0; base < nc; base += 512) {
            if (sub_gt_off >= sub_gt_total && sub_eq_off >= eq_needed) break;
            int j = base + tid;
            bool valid = (j < nc);
            uint32_t key = valid ? cand_keys[j] : 0u;
            uint32_t is_gt = (valid && (exact_ge ? (key >= kth_key) : (key > kth_key))) ? 1u : 0u;
            uint32_t is_eq = (!exact_ge && valid && (key == kth_key)) ? 1u : 0u;
            if (__syncthreads_or((is_gt | is_eq) != 0u)) {
                int32_t oid = valid ? cand_ids[j] : -1;
                if (sub_gt_off < sub_gt_total && __syncthreads_or(is_gt != 0u)) {
                    uint32_t blk_gt = 0u;
                    uint32_t pos_gt = block512_exclusive_scan(is_gt, smem_scan_gt, blk_gt);
                    if (is_gt && (sub_gt_off + pos_gt) < sub_gt_total) {
                        out_row[gt0_total + sub_gt_off + pos_gt] = oid;
                    }
                    sub_gt_off += blk_gt;
                }
                if (eq_needed > 0u && sub_eq_off < eq_needed && __syncthreads_or(is_eq != 0u)) {
                    uint32_t blk_eq = 0u;
                    uint32_t pos_eq = block512_exclusive_scan(is_eq, smem_scan_eq, blk_eq);
                    if (is_eq && (sub_eq_off + pos_eq) < eq_needed) {
                        out_row[gt0_total + sub_gt_total + sub_eq_off + pos_eq] = oid;
                    }
                    sub_eq_off += blk_eq;
                }
            }
        }
        return;
    }

    // Case C (General Fallback when `b0_cnt > 4096`): exact global Passes 1 & 2 + compaction.
    uint32_t cur_prefix = b0_prefix;
    uint32_t cur_mask = 0xFFE00000u;
    uint32_t cur_rem = rem0;
    bool exact_ge = false;

    constexpr int kSubShifts[2] = {10, 0};
    constexpr int kSubBins[2] = {2048, 1024};
    constexpr uint32_t kSubMasks[2] = {0x7FFu, 0x3FFu};

    for (int p = 0; p < 2; ++p) {
        const int shift = kSubShifts[p];
        const int nbins = kSubBins[p];
        const uint32_t bmask = kSubMasks[p];
        for (int b = tid; b < nbins; b += 512) hist[b] = 0u;
        __syncthreads();

        for (int base = 0; base < n; base += 2048) {
            float fv[4];
            bool ok[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                int i = base + u * 512 + tid;
                ok[u] = (i < n) && (id_row == nullptr || id_row[i] >= 0);
                fv[u] = ok[u] ? s_row[i] : 0.0f;
            }
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                if (ok[u]) {
                    uint32_t key = float_to_ordered_u32(fv[u]);
                    if ((key & cur_mask) == cur_prefix) {
                        uint32_t b = (key >> shift) & bmask;
                        atomicAdd(&hist[b], 1u);
                    }
                }
            }
        }
        __syncthreads();

        parallel_rev_hist_select_512(
            hist, nbins, cur_rem, smem_warp_sum,
            s_win_warp, s_win_rem, s_chosen, s_chosen_cnt, s_rem);
        cur_prefix |= (s_chosen << shift);
        cur_mask |= (bmask << shift);
        cur_rem = s_rem;
        if (s_chosen_cnt == cur_rem) {
            exact_ge = true;
            break;
        }
    }

    const uint32_t kth_key = cur_prefix;
    const uint32_t eq_needed = exact_ge ? 0u : cur_rem;
    const uint32_t gt_total = exact_ge ? static_cast<uint32_t>(topk)
                                       : (static_cast<uint32_t>(topk) - eq_needed);

    uint32_t gt_offset = 0u;
    uint32_t eq_offset = 0u;
    for (int base = 0; base < n; base += 512) {
        if (gt_offset >= gt_total && eq_offset >= eq_needed) break;
        int i = base + tid;
        bool valid = (i < n) && (id_row == nullptr || id_row[i] >= 0);
        uint32_t key = valid ? float_to_ordered_u32(s_row[i]) : 0u;
        uint32_t is_gt = (valid && (exact_ge ? (key >= kth_key) : (key > kth_key))) ? 1u : 0u;
        uint32_t is_eq = (!exact_ge && valid && (key == kth_key)) ? 1u : 0u;

        if (__syncthreads_or((is_gt | is_eq) != 0u)) {
            int32_t out_id = (id_row != nullptr) ? (valid ? id_row[i] : -1) : i;
            if (gt_offset < gt_total && __syncthreads_or(is_gt != 0u)) {
                uint32_t blk_gt = 0u;
                uint32_t pos_gt = block512_exclusive_scan(is_gt, smem_scan_gt, blk_gt);
                if (is_gt && (gt_offset + pos_gt) < gt_total) {
                    out_row[gt_offset + pos_gt] = out_id;
                }
                gt_offset += blk_gt;
            }
            if (eq_needed > 0u && eq_offset < eq_needed && __syncthreads_or(is_eq != 0u)) {
                uint32_t blk_eq = 0u;
                uint32_t pos_eq = block512_exclusive_scan(is_eq, smem_scan_eq, blk_eq);
                if (is_eq && (eq_offset + pos_eq) < eq_needed) {
                    out_row[gt_total + eq_offset + pos_eq] = out_id;
                }
                eq_offset += blk_eq;
            }
        }
    }
}

} // namespace

extern "C" {

int dsv4_attn_save_compressor_state_v4(
    uint64_t kv_latent,
    uint64_t gate_logits,
    uint64_t ape,
    uint64_t positions,
    uint64_t token_to_req,
    uint64_t slot_mapping,
    uint64_t state_ring,
    int32_t num_tokens,
    int32_t compress_ratio,
    int32_t head_dim,
    int32_t coff,
    int32_t ring_capacity,
    int32_t input_is_bf16,
    int32_t kv_row_stride,
    int32_t gate_row_stride,
    uint64_t stream_raw) {
    if (num_tokens <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    const uint32_t threads = static_cast<uint32_t>(head_dim);
    save_compressor_state_kernel<<<static_cast<uint32_t>(num_tokens), threads, 0, stream>>>(
        reinterpret_cast<const void *>(kv_latent),
        reinterpret_cast<const void *>(gate_logits),
        reinterpret_cast<const float *>(ape),
        reinterpret_cast<const int64_t *>(positions),
        reinterpret_cast<const int32_t *>(token_to_req),
        reinterpret_cast<const int64_t *>(slot_mapping),
        reinterpret_cast<float *>(state_ring),
        num_tokens, compress_ratio, head_dim, coff, ring_capacity, input_is_bf16,
        kv_row_stride, gate_row_stride);
    return (int)cudaGetLastError();
}

int dsv4_attn_compress_norm_rope_quant_v4(
    uint64_t kv_latent,
    uint64_t state_ring,
    uint64_t positions,
    uint64_t token_to_req,
    uint64_t kv_slot_mapping,
    uint64_t rms_norm_weight,
    uint64_t out_pre_rope_latent,
    uint64_t compressed_kv_cache,
    int32_t num_tokens,
    int32_t compress_ratio,
    int32_t head_dim,
    int32_t coff,
    int32_t ring_capacity,
    int32_t input_is_bf16,
    int32_t weight_is_bf16,
    float rms_norm_eps,
    int32_t page_tokens,
    int64_t page_stride_bytes,
    int32_t kv_row_stride,
    const double *inv_freq_32,
    uint64_t stream_raw) {
    if (num_tokens <= 0) return 0;
    RopeFreqs freqs;
    for (int i = 0; i < kHalfRope; ++i) freqs.inv_freq[i] = inv_freq_32[i];
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    const uint32_t grid = static_cast<uint32_t>(num_tokens);
    if (head_dim == 128) {
        compress_norm_rope_quant_kernel<128, false><<<grid, 128, 0, stream>>>(
            reinterpret_cast<const void *>(kv_latent),
            reinterpret_cast<const float *>(state_ring),
            reinterpret_cast<const int64_t *>(positions),
            reinterpret_cast<const int32_t *>(token_to_req),
            reinterpret_cast<const int64_t *>(kv_slot_mapping),
            reinterpret_cast<const void *>(rms_norm_weight),
            reinterpret_cast<__nv_bfloat16 *>(out_pre_rope_latent),
            reinterpret_cast<uint8_t *>(compressed_kv_cache),
            num_tokens, compress_ratio, coff, ring_capacity, input_is_bf16, weight_is_bf16,
            rms_norm_eps, page_tokens, page_stride_bytes, kv_row_stride, freqs);
    } else if (compress_ratio == 128 && coff == 1) {
        compress_norm_rope_quant_kernel<512, true><<<grid, 512, 0, stream>>>(
            reinterpret_cast<const void *>(kv_latent),
            reinterpret_cast<const float *>(state_ring),
            reinterpret_cast<const int64_t *>(positions),
            reinterpret_cast<const int32_t *>(token_to_req),
            reinterpret_cast<const int64_t *>(kv_slot_mapping),
            reinterpret_cast<const void *>(rms_norm_weight),
            reinterpret_cast<__nv_bfloat16 *>(out_pre_rope_latent),
            reinterpret_cast<uint8_t *>(compressed_kv_cache),
            num_tokens, compress_ratio, coff, ring_capacity, input_is_bf16, weight_is_bf16,
            rms_norm_eps, page_tokens, page_stride_bytes, kv_row_stride, freqs);
    } else {
        compress_norm_rope_quant_kernel<512, false><<<grid, 512, 0, stream>>>(
            reinterpret_cast<const void *>(kv_latent),
            reinterpret_cast<const float *>(state_ring),
            reinterpret_cast<const int64_t *>(positions),
            reinterpret_cast<const int32_t *>(token_to_req),
            reinterpret_cast<const int64_t *>(kv_slot_mapping),
            reinterpret_cast<const void *>(rms_norm_weight),
            reinterpret_cast<__nv_bfloat16 *>(out_pre_rope_latent),
            reinterpret_cast<uint8_t *>(compressed_kv_cache),
            num_tokens, compress_ratio, coff, ring_capacity, input_is_bf16, weight_is_bf16,
            rms_norm_eps, page_tokens, page_stride_bytes, kv_row_stride, freqs);
    }
    return (int)cudaGetLastError();
}

int dsv4_attn_compress_kv_idx_cr128_fused(
    uint64_t kv_latent,
    uint64_t kv_gate_logits,
    uint64_t kv_ape,
    uint64_t kv_state_ring,
    uint64_t kv_rms_norm_weight,
    uint64_t kv_compressed_cache,
    int32_t kv_ring_capacity,
    int64_t kv_page_stride_bytes,
    uint64_t idx_latent,
    uint64_t idx_gate_logits,
    uint64_t idx_ape,
    uint64_t idx_state_ring,
    uint64_t idx_rms_norm_weight,
    uint64_t idx_compressed_cache,
    int32_t idx_ring_capacity,
    int64_t idx_page_stride_bytes,
    uint64_t positions,
    uint64_t token_to_req,
    uint64_t state_slot_mapping,
    uint64_t kv_slot_mapping,
    int32_t num_tokens,
    int32_t input_is_bf16,
    int32_t weight_is_bf16,
    float rms_norm_eps,
    int32_t page_tokens,
    int32_t kv_row_stride,
    int32_t gate_row_stride,
    const double *inv_freq_32,
    uint64_t stream_raw) {
    if (num_tokens <= 0) return 0;
    RopeFreqs freqs;
    for (int i = 0; i < kHalfRope; ++i) freqs.inv_freq[i] = inv_freq_32[i];
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    save_and_compress_kv_idx_cr128_kernel<<<2, 512, 0, stream>>>(
        reinterpret_cast<const void *>(kv_latent),
        reinterpret_cast<const void *>(kv_gate_logits),
        reinterpret_cast<const float *>(kv_ape),
        reinterpret_cast<float *>(kv_state_ring),
        reinterpret_cast<const void *>(kv_rms_norm_weight),
        reinterpret_cast<uint8_t *>(kv_compressed_cache),
        kv_ring_capacity,
        static_cast<int32_t>(kv_page_stride_bytes),
        reinterpret_cast<const void *>(idx_latent),
        reinterpret_cast<const void *>(idx_gate_logits),
        reinterpret_cast<const float *>(idx_ape),
        reinterpret_cast<float *>(idx_state_ring),
        reinterpret_cast<const void *>(idx_rms_norm_weight),
        reinterpret_cast<uint8_t *>(idx_compressed_cache),
        idx_ring_capacity,
        static_cast<int32_t>(idx_page_stride_bytes),
        reinterpret_cast<const int64_t *>(positions),
        reinterpret_cast<const int32_t *>(token_to_req),
        reinterpret_cast<const int64_t *>(state_slot_mapping),
        reinterpret_cast<const int64_t *>(kv_slot_mapping),
        num_tokens,
        input_is_bf16,
        weight_is_bf16,
        rms_norm_eps,
        page_tokens,
        kv_row_stride,
        gate_row_stride,
        freqs);
    return (int)cudaGetLastError();
}

int dsv4_attn_indexer_k_norm_rope_store(
    uint64_t k_pre,
    uint64_t k_norm_weight,
    uint64_t positions,
    uint64_t k_slot_mapping,
    uint64_t index_k_cache,
    int32_t num_tokens,
    int32_t compress_ratio,
    int32_t input_is_bf16,
    int32_t weight_is_bf16,
    float rms_norm_eps,
    int32_t page_tokens,
    int64_t page_stride_bytes,
    const double *inv_freq_32,
    uint64_t stream_raw) {
    if (num_tokens <= 0) return 0;
    RopeFreqs freqs;
    for (int i = 0; i < kHalfRope; ++i) freqs.inv_freq[i] = inv_freq_32[i];
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    indexer_k_norm_rope_store_kernel<<<static_cast<uint32_t>(num_tokens), 128, 0, stream>>>(
        reinterpret_cast<const void *>(k_pre),
        reinterpret_cast<const void *>(k_norm_weight),
        reinterpret_cast<const int64_t *>(positions),
        reinterpret_cast<const int64_t *>(k_slot_mapping),
        reinterpret_cast<uint8_t *>(index_k_cache),
        num_tokens, compress_ratio, input_is_bf16, weight_is_bf16, rms_norm_eps,
        page_tokens, page_stride_bytes, freqs);
    return (int)cudaGetLastError();
}

int dsv4_attn_indexer_q_rope_quant_strided(
    uint64_t q_raw,
    uint64_t weights_in,
    uint64_t positions,
    uint64_t out_q_fp8,
    uint64_t out_weights,
    int32_t num_tokens,
    int32_t n_heads,
    int32_t weights_is_bf16,
    int32_t weights_row_stride,
    int32_t weights_col_offset,
    int32_t weights_round_bf16,
    float softmax_head_scale,
    const double *inv_freq_32,
    uint64_t stream_raw) {
    if (num_tokens <= 0 || n_heads <= 0) return 0;
    RopeFreqs freqs;
    for (int i = 0; i < kHalfRope; ++i) freqs.inv_freq[i] = inv_freq_32[i];
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    indexer_q_rope_quant_kernel<<<static_cast<uint32_t>(num_tokens), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16 *>(q_raw),
        reinterpret_cast<const void *>(weights_in),
        reinterpret_cast<const int64_t *>(positions),
        reinterpret_cast<uint8_t *>(out_q_fp8),
        reinterpret_cast<float *>(out_weights),
        num_tokens, n_heads, weights_is_bf16, weights_row_stride, weights_col_offset,
        weights_round_bf16, softmax_head_scale, freqs);
    return (int)cudaGetLastError();
}

int dsv4_attn_indexer_q_rope_quant(
    uint64_t q_raw,
    uint64_t weights_in,
    uint64_t positions,
    uint64_t out_q_fp8,
    uint64_t out_weights,
    int32_t num_tokens,
    int32_t n_heads,
    int32_t weights_is_bf16,
    float softmax_head_scale,
    const double *inv_freq_32,
    uint64_t stream_raw) {
    return dsv4_attn_indexer_q_rope_quant_strided(
        q_raw, weights_in, positions, out_q_fp8, out_weights,
        num_tokens, n_heads, weights_is_bf16, n_heads, 0, 0,
        softmax_head_scale, inv_freq_32, stream_raw);
}

int dsv4_attn_indexer_unpack_gathered_q_weights(
    uint64_t gathered,
    uint64_t out_q_fp8,
    uint64_t out_weights,
    int32_t num_tokens,
    int32_t tp_size,
    int32_t local_heads,
    int64_t shard_stride_bytes,
    uint64_t stream_raw) {
    if (num_tokens <= 0 || tp_size <= 0 || local_heads <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    indexer_unpack_gathered_q_weights_kernel<<<static_cast<uint32_t>(num_tokens), 256, 0, stream>>>(
        reinterpret_cast<const uint8_t *>(gathered),
        reinterpret_cast<uint8_t *>(out_q_fp8),
        reinterpret_cast<float *>(out_weights),
        num_tokens, tp_size, local_heads, shard_stride_bytes);
    return (int)cudaGetLastError();
}

int dsv4_attn_indexer_compute_vis_lens(
    uint64_t cu_seqlens_q,
    uint64_t seq_lens,
    uint64_t token_to_req,
    uint64_t slot_mapping,
    int32_t num_tokens,
    int32_t num_reqs,
    int32_t compress_ratio,
    int32_t is_causal,
    int32_t cand_block_size,
    uint64_t out_vis_lens,
    uint64_t out_num_blocks,
    uint64_t stream_raw) {
    if (num_tokens <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    uint32_t threads = 128;
    uint32_t blocks = (static_cast<uint32_t>(num_tokens) + threads - 1) / threads;
    compute_visible_compressed_lens_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const int32_t *>(cu_seqlens_q),
        reinterpret_cast<const int32_t *>(seq_lens),
        reinterpret_cast<const int32_t *>(token_to_req),
        reinterpret_cast<const int64_t *>(slot_mapping),
        num_tokens, num_reqs, compress_ratio, is_causal, cand_block_size,
        reinterpret_cast<int32_t *>(out_vis_lens),
        reinterpret_cast<int32_t *>(out_num_blocks));
    return (int)cudaGetLastError();
}

int dsv4_attn_indexer_short_context_bypass(
    uint64_t vis_lens,
    uint64_t out_topk,
    uint64_t candidate_blocks,
    int32_t num_tokens,
    int32_t topk,
    int32_t is_candidate_source,
    int32_t cand_topk_blocks,
    int32_t cand_block_size,
    uint64_t stream_raw) {
    if (num_tokens <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    indexer_short_context_bypass_kernel<<<static_cast<uint32_t>(num_tokens), 256, 0, stream>>>(
        reinterpret_cast<const int32_t *>(vis_lens),
        reinterpret_cast<int32_t *>(out_topk),
        reinterpret_cast<int32_t *>(candidate_blocks),
        num_tokens, topk, is_candidate_source, cand_topk_blocks, cand_block_size);
    return (int)cudaGetLastError();
}

int dsv4_attn_indexer_paged_mqa_logits_dense(
    uint64_t q_fp8,
    uint64_t weights,
    uint64_t k_cache,
    uint64_t block_table,
    uint64_t cu_seqlens_q,
    uint64_t vis_lens,
    uint64_t out_logits,
    uint64_t out_block_scores,
    uint64_t out_num_blocks,
    int32_t num_tokens,
    int32_t num_reqs,
    int32_t n_heads,
    int32_t bt_stride,
    int32_t k_page_tokens,
    int64_t k_page_stride,
    int32_t max_vis_keys,
    int32_t max_blocks,
    uint64_t stream_raw) {
    if (num_tokens <= 0 || num_reqs <= 0 || max_vis_keys <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    if (num_tokens >= 64) {
        const uint32_t key_blocks = static_cast<uint32_t>((max_vis_keys + 63) / 64);
        const uint32_t q_chunks = static_cast<uint32_t>((num_tokens + kIdxPrefillQChunk - 1) / kIdxPrefillQChunk);
        dim3 grid(key_blocks, static_cast<uint32_t>(num_reqs), q_chunks);
        auto fn = (n_heads <= 32)
            ? indexer_paged_mqa_logits_dense_fp8_prefill_kernel<32>
            : indexer_paged_mqa_logits_dense_fp8_prefill_kernel<64>;
        fn<<<grid, 128, 0, stream>>>(
            reinterpret_cast<const uint8_t *>(q_fp8),
            reinterpret_cast<const float *>(weights),
            reinterpret_cast<const uint8_t *>(k_cache),
            reinterpret_cast<const int32_t *>(block_table),
            reinterpret_cast<const int32_t *>(cu_seqlens_q),
            reinterpret_cast<const int32_t *>(vis_lens),
            reinterpret_cast<float *>(out_logits),
            reinterpret_cast<float *>(out_block_scores),
            0, num_tokens,
            num_reqs, n_heads, bt_stride, k_page_tokens, k_page_stride, max_vis_keys, max_blocks);
        return (int)cudaGetLastError();
    }
    const uint32_t key_blocks = static_cast<uint32_t>((max_vis_keys + 31) / 32);
    const uint32_t q_chunks = static_cast<uint32_t>((num_tokens + kIdxDenseQChunk - 1) / kIdxDenseQChunk);
    dim3 grid(key_blocks, static_cast<uint32_t>(num_reqs), q_chunks);
    auto fn = (n_heads <= 32)
        ? indexer_paged_mqa_logits_dense_fp8_kernel<32>
        : indexer_paged_mqa_logits_dense_fp8_kernel<64>;
    fn<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint8_t *>(q_fp8),
        reinterpret_cast<const float *>(weights),
        reinterpret_cast<const uint8_t *>(k_cache),
        reinterpret_cast<const int32_t *>(block_table),
        reinterpret_cast<const int32_t *>(cu_seqlens_q),
        reinterpret_cast<const int32_t *>(vis_lens),
        reinterpret_cast<float *>(out_logits),
        reinterpret_cast<float *>(out_block_scores),
        reinterpret_cast<int32_t *>(out_num_blocks),
        num_reqs, n_heads, bt_stride, k_page_tokens, k_page_stride, max_vis_keys, max_blocks);
    return (int)cudaGetLastError();
}

int dsv4_attn_indexer_paged_mqa_logits_dense_range(
    uint64_t q_fp8,
    uint64_t weights,
    uint64_t k_cache,
    uint64_t block_table,
    uint64_t cu_seqlens_q,
    uint64_t vis_lens,
    uint64_t out_logits,
    uint64_t out_block_scores,
    int32_t tok_start,
    int32_t tok_end,
    int32_t num_reqs,
    int32_t n_heads,
    int32_t bt_stride,
    int32_t k_page_tokens,
    int64_t k_page_stride,
    int32_t max_vis_keys,
    int32_t max_blocks,
    uint64_t stream_raw) {
    const int32_t sub_tokens = tok_end - tok_start;
    if (tok_start < 0 || sub_tokens <= 0 || num_reqs <= 0 || max_vis_keys <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    const uint32_t key_blocks = static_cast<uint32_t>((max_vis_keys + 63) / 64);
    const uint32_t q_chunks = static_cast<uint32_t>((sub_tokens + kIdxPrefillQChunk - 1) / kIdxPrefillQChunk);
    dim3 grid(key_blocks, static_cast<uint32_t>(num_reqs), q_chunks);
    auto fn = (n_heads <= 32)
        ? indexer_paged_mqa_logits_dense_fp8_prefill_kernel<32>
        : indexer_paged_mqa_logits_dense_fp8_prefill_kernel<64>;
    fn<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint8_t *>(q_fp8),
        reinterpret_cast<const float *>(weights),
        reinterpret_cast<const uint8_t *>(k_cache),
        reinterpret_cast<const int32_t *>(block_table),
        reinterpret_cast<const int32_t *>(cu_seqlens_q),
        reinterpret_cast<const int32_t *>(vis_lens),
        reinterpret_cast<float *>(out_logits),
        reinterpret_cast<float *>(out_block_scores),
        tok_start, tok_end,
        num_reqs, n_heads, bt_stride, k_page_tokens, k_page_stride, max_vis_keys, max_blocks);
    return (int)cudaGetLastError();
}

int dsv4_attn_indexer_paged_mqa_logits_candidates(
    uint64_t q_fp8,
    uint64_t weights,
    uint64_t k_cache,
    uint64_t block_table,
    uint64_t token_to_req,
    uint64_t vis_lens,
    uint64_t candidate_blocks,
    uint64_t out_cand_scores,
    uint64_t out_cand_key_ids,
    uint64_t out_cand_row_lens,
    int32_t num_tokens,
    int32_t n_heads,
    int32_t bt_stride,
    int32_t k_page_tokens,
    int64_t k_page_stride,
    int32_t cand_row_stride,
    int32_t cand_active_cap,
    int32_t cand_block_size,
    uint64_t stream_raw) {
    if (num_tokens <= 0 || cand_active_cap <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    const int32_t blocks_per_warp =
        (num_tokens >= 64) ? 32 : ((num_tokens >= 16) ? 4 : ((num_tokens >= 5) ? 2 : 1));
    const int32_t blocks_per_cta = 4 * blocks_per_warp;
    dim3 grid(static_cast<uint32_t>((cand_active_cap + blocks_per_cta - 1) / blocks_per_cta),
              static_cast<uint32_t>(num_tokens));
    auto fn = (n_heads <= 32)
        ? indexer_paged_mqa_logits_candidates_fp8_kernel<32>
        : indexer_paged_mqa_logits_candidates_fp8_kernel<64>;
    fn<<<grid, 128, 0, stream>>>(
        reinterpret_cast<const uint8_t *>(q_fp8),
        reinterpret_cast<const float *>(weights),
        reinterpret_cast<const uint8_t *>(k_cache),
        reinterpret_cast<const int32_t *>(block_table),
        reinterpret_cast<const int32_t *>(token_to_req),
        reinterpret_cast<const int32_t *>(vis_lens),
        reinterpret_cast<const int32_t *>(candidate_blocks),
        reinterpret_cast<float *>(out_cand_scores),
        reinterpret_cast<int32_t *>(out_cand_key_ids),
        reinterpret_cast<int32_t *>(out_cand_row_lens),
        num_tokens, n_heads, bt_stride, k_page_tokens, k_page_stride,
        cand_row_stride, cand_active_cap, cand_block_size, blocks_per_warp);
    return (int)cudaGetLastError();
}

int dsv4_attn_indexer_reduce_candidate_blocks(
    uint64_t logits,
    uint64_t vis_lens,
    uint64_t out_block_scores,
    uint64_t out_num_blocks,
    int32_t num_tokens,
    int32_t max_vis_keys,
    int32_t cand_block_size,
    int32_t max_blocks,
    uint64_t stream_raw) {
    if (num_tokens <= 0 || max_blocks <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    uint32_t threads = 256;
    dim3 grid(static_cast<uint32_t>((max_blocks + threads - 1) / threads),
              static_cast<uint32_t>(num_tokens));
    reduce_candidate_block_scores_kernel<<<grid, threads, 0, stream>>>(
        reinterpret_cast<const float *>(logits),
        reinterpret_cast<const int32_t *>(vis_lens),
        reinterpret_cast<float *>(out_block_scores),
        reinterpret_cast<int32_t *>(out_num_blocks),
        num_tokens, max_vis_keys, cand_block_size, max_blocks);
    return (int)cudaGetLastError();
}

int dsv4_attn_indexer_radix_topk(
    uint64_t scores,
    uint64_t key_ids,
    uint64_t row_lens,
    uint64_t out_indices,
    int32_t num_tokens,
    int32_t stride_n,
    int32_t topk,
    uint64_t stream_raw) {
    if (num_tokens <= 0 || topk <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    deterministic_radix_topk_kernel<<<static_cast<uint32_t>(num_tokens), 512, 0, stream>>>(
        reinterpret_cast<const float *>(scores),
        reinterpret_cast<const int32_t *>(key_ids),
        reinterpret_cast<const int32_t *>(row_lens),
        reinterpret_cast<int32_t *>(out_indices),
        num_tokens, stride_n, topk);
    return (int)cudaGetLastError();
}

} // extern "C"
