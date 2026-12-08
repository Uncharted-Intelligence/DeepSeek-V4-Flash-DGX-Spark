// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence
// Single-launch batched SWA metadata builder, GPT-J/YaRN RoPE + 528 B/tok SWA KV scatter,
// and inverse RoPE kernels for DeepSeek V4 Flash on SM121.

#include "attn_common.cuh"

using namespace dsv4_attn;

namespace {

constexpr int kMaxSwaGroupsPerLaunch = 8;

struct SwaGroupDesc {
    const int64_t *slot_mapping;
    uint8_t *is_valid_tok;
    const int32_t *block_table;
    int32_t block_table_stride;
    int32_t _pad0;
    int32_t *swa_indices;
    int32_t swa_indices_stride;
    int32_t _pad1;
    int32_t *swa_lens;
};

struct SwaGroupBatch {
    SwaGroupDesc items[kMaxSwaGroupsPerLaunch];
};

__global__ void build_token_to_req_kernel(
    const int32_t *cu_seqlens_q,
    int32_t num_reqs,
    int32_t num_tokens,
    int32_t *token_to_req) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_tokens) return;
    // Binary search largest req with cu_seqlens_q[req] <= t.
    int lo = 0;
    int hi = num_reqs;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (cu_seqlens_q[mid] <= t) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    token_to_req[t] = lo;
}

// Single-launch batched SWA metadata builder across `num_groups` KV cache groups
// (mirrors dsv4-swa-batch while supporting both causal decode and non-causal
// DSV4 verify / MTP draft windows).
__global__ void build_batched_swa_metadata_kernel(
    SwaGroupBatch batch,
    const int32_t *cu_seqlens_q,
    const int32_t *seq_lens,
    const int32_t *token_to_req,
    const int32_t *replay_start, // nullable
    int32_t num_tokens,
    int32_t num_lens,
    int32_t window_size,
    int32_t swa_width,
    int32_t block_size,
    int32_t is_causal) {
    const int pid = blockIdx.x;
    const int g = blockIdx.y;
    const SwaGroupDesc desc = batch.items[g];

    if (pid >= num_tokens) {
        // Zero trailing lens entries past active tokens (CUDA graph padding safety).
        int idx = num_tokens + (pid - num_tokens) * blockDim.x + threadIdx.x;
        if (idx < num_lens) {
            desc.swa_lens[idx] = 0;
        }
        return;
    }

    const int tid = threadIdx.x;
    const bool valid = (desc.slot_mapping == nullptr) || (desc.slot_mapping[pid] >= 0);
    if (tid == 0 && desc.is_valid_tok != nullptr) {
        desc.is_valid_tok[pid] = valid ? 1u : 0u;
    }

    int32_t *out_row = desc.swa_indices + static_cast<int64_t>(pid) * desc.swa_indices_stride;
    if (!valid) {
        if (tid == 0) {
            desc.swa_lens[pid] = 0;
        }
        for (int off = tid; off < swa_width; off += blockDim.x) {
            out_row[off] = -1;
        }
        return;
    }

    const int req = token_to_req[pid];
    const int q_start = cu_seqlens_q[req];
    const int q_len = cu_seqlens_q[req + 1] - q_start;
    const int seq_len = seq_lens[req];
    const int replay = (replay_start != nullptr) ? replay_start[req] : 0;

    int start_pos, end_pos;
    if (is_causal) {
        int pos = seq_len - q_len + (pid - q_start);
        start_pos = max(max(pos - (window_size - 1), 0), replay);
        end_pos = max(pos + 1, 0);
    } else {
        // Non-causal DSV4 draft block:
        // every query in the block attends to [max(prefix_len - window_size, 0), seq_len),
        // i.e. up to `window_size` trailing context tokens plus all `q_len` block tokens
        // (`128 + 5 = 133` keys for `draft_block_size = 5`).
        int prefix_len = seq_len - q_len;
        start_pos = max(max(prefix_len - window_size, 0), replay);
        end_pos = max(seq_len, 0);
    }
    int swa_len = max(end_pos - start_pos, 0);
    if (swa_len > swa_width) {
        // Clamp to the most recent `swa_width` keys if caller provided a narrower buffer.
        start_pos = end_pos - swa_width;
        swa_len = swa_width;
    }
    if (tid == 0) {
        desc.swa_lens[pid] = swa_len;
    }

    const int32_t *bt_row = desc.block_table + static_cast<int64_t>(req) * desc.block_table_stride;
    for (int off = tid; off < swa_width; off += blockDim.x) {
        if (off < swa_len) {
            int p = start_pos + off;
            int blk = bt_row[p / block_size];
            out_row[off] = blk * block_size + (p % block_size);
        } else {
            out_row[off] = -1;
        }
    }
}

// Horizontally fused single launch:
//   blockIdx.y < head_blocks  -> GPT-J/YaRN RoPE in-place on last 64 dims of q[t, h, 448..512]
//                                (1 CTA covers up to 32 heads = 2 heads/warp, computing FP64
//                                 sincos ONCE per token in smem instead of 32x per token!)
//   blockIdx.y == head_blocks -> GPT-J/YaRN RoPE on kv[t, 448..512] + 528 B/tok FP8+UE8M0 scatter
__global__ void rope_and_quant_swa_kv_kernel(
    __nv_bfloat16 *q,            // [T, local_heads, 512]
    const __nv_bfloat16 *kv,     // [T, 512]
    const int64_t *positions,    // [T]
    const int64_t *slot_mapping, // [T], < 0 skipped
    uint8_t *kv_cache,           // [num_pages, page_stride_bytes]
    int32_t num_tokens,
    int32_t local_heads,
    int32_t head_blocks,
    int32_t page_tokens,
    int64_t page_stride_bytes,
    RopeFreqs freqs,
    bool apply_q_norm,
    float q_norm_eps) {
    const int t = blockIdx.x;
    if (t >= num_tokens) return;
    const int64_t pos = positions[t];
    const int by = blockIdx.y;

    if (by < head_blocks) {
        // 512 threads = 16 warps, each warp rotates up to 2 heads (32 heads/CTA).
        // Compute FP64 sincos ONCE in warp 0 into smem (32x fewer FP64 trig ops on SM121!).
        __shared__ float smem_c[kHalfRope];
        __shared__ float smem_s[kHalfRope];
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        if (warp == 0) {
            float c, s;
            rope_cos_sin(pos, lane, freqs, c, s);
            smem_c[lane] = c;
            smem_s[lane] = s;
        }
        __syncthreads();

        const float c = smem_c[lane];
        const float s = smem_s[lane];
        const int h_base = by * 32 + warp;
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int h = h_base + step * 16;
            if (h < local_heads) {
                __nv_bfloat162 *q2 = reinterpret_cast<__nv_bfloat162 *>(
                    q + (static_cast<int64_t>(t) * local_heads + h) * kHeadDim);
                __nv_bfloat162 *q_rope2 = q2 + (kNopeDim >> 1);
                if (apply_q_norm) {
                    float2 v[8];
                    float local_sum_sq = 0.0f;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        v[i] = __bfloat1622float2(q2[i * 32 + lane]);
                        local_sum_sq += v[i].x * v[i].x + v[i].y * v[i].y;
                    }
                    const float sum_sq = warp_reduce_sum(local_sum_sq);
                    const float rrms =
                        rsqrtf(sum_sq * (1.0f / static_cast<float>(kHeadDim)) + q_norm_eps);
                    #pragma unroll
                    for (int i = 0; i < 7; ++i) {
                        q2[i * 32 + lane] =
                            __floats2bfloat162_rn(v[i].x * rrms, v[i].y * rrms);
                    }
                    const float2 x = make_float2(v[7].x * rrms, v[7].y * rrms);
                    q_rope2[lane] =
                        __floats2bfloat162_rn(x.x * c - x.y * s, x.y * c + x.x * s);
                } else {
                    float2 x = __bfloat1622float2(q_rope2[lane]);
                    q_rope2[lane] =
                        __floats2bfloat162_rn(x.x * c - x.y * s, x.y * c + x.x * s);
                }
            }
        }
        return;
    }

    // KV RoPE + 528 B/tok FP8 E4M3 + UE8M0 paged scatter (512 threads = 16 groups x 32 dims).
    const int64_t slot_id = slot_mapping[t];
    if (slot_id < 0) return;

    const int d = threadIdx.x; // 0..511
    float val = __bfloat162float(kv[static_cast<int64_t>(t) * kHeadDim + d]);
    if (d >= kNopeDim) {
        int rope_local = d - kNopeDim; // 0..63
        int pair_idx = rope_local >> 1;
        float partner = __shfl_xor_sync(0xffffffffu, val, 1);
        float c, s;
        rope_cos_sin(pos, pair_idx, freqs, c, s);
        val = ((rope_local & 1) == 0) ? (val * c - partner * s) : (val * c + partner * s);
    }

    store_528b_kv_row_block512(val, kv_cache, slot_id, page_tokens, page_stride_bytes);
}

// Prefill / batch inverse GPT-J/YaRN RoPE (`rows >= 8`): 1 CTA of 256 threads (8 warps)
// processes 1 exact group of 8 heads per block (`grid = (rows, (H+7)/8)`), keeping writes
// contiguous within a single `group_major` DRAM stream while computing FP64 sincos ONCE in smem
// overlapped with all 8 warps' 448-dim NoPE `uint4` streaming.
__global__ void inv_rope_batch8_kernel(
    const __nv_bfloat16 *o,
    const int64_t *__restrict__ positions,
    __nv_bfloat16 *out_o_rot,
    int32_t rows,
    int32_t local_groups,
    int32_t heads_per_group,
    int32_t group_major,
    RopeFreqs freqs) {
    const int t = blockIdx.x;
    const int hb = blockIdx.y;
    const int total_heads = local_groups * heads_per_group;
    if (t >= rows) return;

    const int warp = threadIdx.x >> 5; // 0..7 => 8 heads/CTA (1 exact group for TP2)
    const int lane = threadIdx.x & 31;
    const int gh = hb * 8 + warp;

    const __nv_bfloat16 *src = nullptr;
    __nv_bfloat16 *dst = nullptr;
    if (gh < total_heads) {
        const int g = gh / heads_per_group;
        const int h_in_g = gh - g * heads_per_group;
        src = o + (static_cast<int64_t>(t) * total_heads + gh) * kHeadDim;
        if (group_major) {
            dst = out_o_rot +
                  ((static_cast<int64_t>(g) * rows + t) * heads_per_group + h_in_g) * kHeadDim;
        } else {
            dst = out_o_rot + (static_cast<int64_t>(t) * total_heads + gh) * kHeadDim;
        }
    }

    // Overlap 448-dim NoPE DRAM streaming (all 8 warps) with Warp 0's single FP64 sincos!
    __shared__ float smem_c[kHalfRope];
    __shared__ float smem_s[kHalfRope];
    if (warp == 0) {
        float c, s;
        rope_cos_sin(positions[t], lane, freqs, c, s);
        smem_c[lane] = c;
        smem_s[lane] = s;
    }
    if (src != nullptr && dst != src) {
        const uint4 *src4 = reinterpret_cast<const uint4 *>(src);
        uint4 *dst4 = reinterpret_cast<uint4 *>(dst);
        uint4 v0 = src4[lane];
        uint4 v1 = (lane < 24) ? src4[lane + 32] : make_uint4(0u, 0u, 0u, 0u);
        dst4[lane] = v0;
        if (lane < 24) {
            dst4[lane + 32] = v1;
        }
    }
    float2 x = (src != nullptr)
                   ? __bfloat1622float2(reinterpret_cast<const __nv_bfloat162 *>(src + kNopeDim)[lane])
                   : make_float2(0.0f, 0.0f);
    __syncthreads();

    if (src != nullptr) {
        __nv_bfloat162 *dst_r2 = reinterpret_cast<__nv_bfloat162 *>(dst + kNopeDim);
        const float c = smem_c[lane];
        const float s = smem_s[lane];
        dst_r2[lane] = __floats2bfloat162_rn(x.x * c + x.y * s, x.y * c - x.x * s);
    }
}

// Vectorized inverse GPT-J/YaRN RoPE on last 64 dims of attention output `o [rows, H, 512]`.
// Block = 64 threads (2 warps) per (row, head):
// - Warp 0: coalesced 128-bit `uint4` copy of all 448 NoPE dims (56 uint4s = 32 + 24).
// - Warp 1: 32 lanes rotate all 32 BF16x2 pairs of dims [448..512) with zero shuffles.
// If `group_major == 0`: writes `[rows, local_groups, heads_per_group * 512]`.
// If `group_major == 1`: writes `[local_groups, rows, heads_per_group * 512]` for grouped `wo_a`.
__global__ void inv_rope_kernel(
    const __nv_bfloat16 *o,
    const int64_t *positions,
    __nv_bfloat16 *out_o_rot,
    int32_t rows,
    int32_t local_groups,
    int32_t heads_per_group,
    int32_t group_major,
    RopeFreqs freqs) {
    const int t = blockIdx.x;
    const int gh = blockIdx.y;
    const int total_heads = local_groups * heads_per_group;
    if (t >= rows || gh >= total_heads) return;

    const int g = gh / heads_per_group;
    const int h_in_g = gh - g * heads_per_group;

    const __nv_bfloat16 *src = o + (static_cast<int64_t>(t) * total_heads + gh) * kHeadDim;
    __nv_bfloat16 *dst;
    if (group_major) {
        dst = out_o_rot +
              ((static_cast<int64_t>(g) * rows + t) * heads_per_group + h_in_g) * kHeadDim;
    } else {
        dst = out_o_rot + (static_cast<int64_t>(t) * total_heads + gh) * kHeadDim;
    }

    const int tid = threadIdx.x; // 0..63
    if (tid < 32) {
        // Warp 0: copy 448 NoPE BF16s (56 x 16B uint4) when out-of-place.
        if (dst != src) {
            const uint4 *src4 = reinterpret_cast<const uint4 *>(src);
            uint4 *dst4 = reinterpret_cast<uint4 *>(dst);
            dst4[tid] = src4[tid];
            if (tid < 24) {
                dst4[tid + 32] = src4[tid + 32];
            }
        }
        return;
    }

    // Warp 1 (lanes 0..31): exact inverse rotation on all 32 pairs of dims [448..512).
    const int pair_idx = tid - 32;
    const __nv_bfloat162 *src_r2 = reinterpret_cast<const __nv_bfloat162 *>(src + kNopeDim);
    __nv_bfloat162 *dst_r2 = reinterpret_cast<__nv_bfloat162 *>(dst + kNopeDim);
    float2 x = __bfloat1622float2(src_r2[pair_idx]);
    float c, s;
    rope_cos_sin(positions[t], pair_idx, freqs, c, s);
    dst_r2[pair_idx] = __floats2bfloat162_rn(x.x * c + x.y * s, x.y * c - x.x * s);
}

// Helper for GPU tests: unpack paged 528 B/tok KV rows to FP32 `[num_rows, 512]`.
__global__ void dequant_528b_kv_rows_kernel(
    const uint8_t *kv_cache,
    const int64_t *slot_ids,
    float *out_f32,
    int32_t num_rows,
    int32_t page_tokens,
    int64_t page_stride_bytes) {
    const int r = blockIdx.x;
    if (r >= num_rows) return;
    const int d = threadIdx.x; // 0..511
    const int64_t slot = slot_ids[r];
    if (slot < 0) {
        out_f32[static_cast<int64_t>(r) * kHeadDim + d] = 0.0f;
        return;
    }
    int64_t page = slot / page_tokens;
    int64_t row = slot - page * page_tokens;
    const uint8_t *page_base = kv_cache + page * page_stride_bytes;
    uint8_t q = page_base[row * kHeadDim + d];
    uint8_t ue8m0 =
        page_base[static_cast<int64_t>(page_tokens) * kHeadDim + row * kKvNumGroups + (d >> 5)];
    out_f32[static_cast<int64_t>(r) * kHeadDim + d] = fp8_e4m3_to_f32(q) * ue8m0_to_f32(ue8m0);
}

} // namespace

extern "C" {

int dsv4_attn_build_token_to_req(
    uint64_t cu_seqlens_q,
    int32_t num_reqs,
    int32_t num_tokens,
    uint64_t token_to_req,
    uint64_t stream_raw) {
    if (num_tokens <= 0 || num_reqs <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    uint32_t threads = 128;
    uint32_t blocks = (static_cast<uint32_t>(num_tokens) + threads - 1) / threads;
    build_token_to_req_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const int32_t *>(cu_seqlens_q), num_reqs, num_tokens,
        reinterpret_cast<int32_t *>(token_to_req));
    return (int)cudaGetLastError();
}

int dsv4_attn_build_batched_swa_metadata(
    const SwaGroupDesc *groups_host,
    int32_t num_groups,
    uint64_t cu_seqlens_q,
    uint64_t seq_lens,
    uint64_t token_to_req,
    uint64_t replay_start,
    int32_t num_tokens,
    int32_t num_lens,
    int32_t window_size,
    int32_t swa_width,
    int32_t block_size,
    int32_t is_causal,
    uint64_t stream_raw) {
    if (num_groups <= 0 || (num_tokens <= 0 && num_lens <= 0)) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    const uint32_t threads = 256;
    const int32_t tail = (num_lens > num_tokens) ? (num_lens - num_tokens) : 0;
    const uint32_t tail_blocks = (static_cast<uint32_t>(tail) + threads - 1) / threads;
    // Pass group descriptors by value in chunks of up to 8 (zero H2D copy, 100% CUDA-graph-safe).
    for (int32_t off = 0; off < num_groups; off += kMaxSwaGroupsPerLaunch) {
        int32_t chunk = num_groups - off;
        if (chunk > kMaxSwaGroupsPerLaunch) chunk = kMaxSwaGroupsPerLaunch;
        SwaGroupBatch batch{};
        for (int32_t i = 0; i < chunk; ++i) {
            batch.items[i] = groups_host[off + i];
        }
        dim3 grid(static_cast<uint32_t>(num_tokens) + tail_blocks, static_cast<uint32_t>(chunk));
        build_batched_swa_metadata_kernel<<<grid, threads, 0, stream>>>(
            batch,
            reinterpret_cast<const int32_t *>(cu_seqlens_q),
            reinterpret_cast<const int32_t *>(seq_lens),
            reinterpret_cast<const int32_t *>(token_to_req),
            reinterpret_cast<const int32_t *>(replay_start),
            num_tokens, num_lens, window_size, swa_width, block_size, is_causal);
        cudaError_t err = cudaGetLastError();
        if (err != cudaSuccess) return (int)err;
    }
    return 0;
}

int dsv4_attn_rope_and_quant_swa_kv(
    uint64_t q,
    uint64_t kv,
    uint64_t positions,
    uint64_t slot_mapping,
    uint64_t kv_cache,
    int32_t num_tokens,
    int32_t local_heads,
    int32_t page_tokens,
    int64_t page_stride_bytes,
    const double *inv_freq_32,
    int32_t apply_q_norm,
    float q_norm_eps,
    uint64_t stream_raw) {
    if (num_tokens <= 0) return 0;
    RopeFreqs freqs;
    for (int i = 0; i < kHalfRope; ++i) freqs.inv_freq[i] = inv_freq_32[i];
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    int32_t head_blocks = (q != 0ull) ? ((local_heads + 31) / 32) : 0;
    dim3 grid(static_cast<uint32_t>(num_tokens), static_cast<uint32_t>(head_blocks + 1));
    rope_and_quant_swa_kv_kernel<<<grid, 512, 0, stream>>>(
        reinterpret_cast<__nv_bfloat16 *>(q),
        reinterpret_cast<const __nv_bfloat16 *>(kv),
        reinterpret_cast<const int64_t *>(positions),
        reinterpret_cast<const int64_t *>(slot_mapping),
        reinterpret_cast<uint8_t *>(kv_cache),
        num_tokens, local_heads, head_blocks, page_tokens, page_stride_bytes, freqs,
        apply_q_norm != 0, q_norm_eps);
    return (int)cudaGetLastError();
}

int dsv4_attn_inv_rope(
    uint64_t o,
    uint64_t positions,
    uint64_t out_o_rot,
    int32_t rows,
    int32_t local_groups,
    int32_t heads_per_group,
    int32_t group_major,
    const double *inv_freq_32,
    uint64_t stream_raw) {
    if (rows <= 0 || local_groups <= 0 || heads_per_group <= 0) return 0;
    RopeFreqs freqs;
    for (int i = 0; i < kHalfRope; ++i) freqs.inv_freq[i] = inv_freq_32[i];
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    const int32_t total_heads = local_groups * heads_per_group;
    if (rows >= 8) {
        dim3 grid(static_cast<uint32_t>(rows), static_cast<uint32_t>((total_heads + 7) / 8));
        inv_rope_batch8_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(o),
            reinterpret_cast<const int64_t *>(positions),
            reinterpret_cast<__nv_bfloat16 *>(out_o_rot),
            rows, local_groups, heads_per_group, group_major, freqs);
    } else {
        dim3 grid(static_cast<uint32_t>(rows), static_cast<uint32_t>(total_heads));
        inv_rope_kernel<<<grid, 64, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(o),
            reinterpret_cast<const int64_t *>(positions),
            reinterpret_cast<__nv_bfloat16 *>(out_o_rot),
            rows, local_groups, heads_per_group, group_major, freqs);
    }
    return (int)cudaGetLastError();
}

int dsv4_attn_dequant_528b_kv_rows(
    uint64_t kv_cache,
    uint64_t slot_ids,
    uint64_t out_f32,
    int32_t num_rows,
    int32_t page_tokens,
    int64_t page_stride_bytes,
    uint64_t stream_raw) {
    if (num_rows <= 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    dequant_528b_kv_rows_kernel<<<static_cast<uint32_t>(num_rows), 512, 0, stream>>>(
        reinterpret_cast<const uint8_t *>(kv_cache),
        reinterpret_cast<const int64_t *>(slot_ids),
        reinterpret_cast<float *>(out_f32),
        num_rows, page_tokens, page_stride_bytes);
    return (int)cudaGetLastError();
}

// Thin CUDA runtime wrappers for dsv4-attn workspace management & tests.
int dsv4_attn_device_malloc_zero(size_t bytes, uint64_t *out_dev) {
    void *p = nullptr;
    cudaError_t err = cudaMalloc(&p, bytes);
    if (err != cudaSuccess) return (int)err;
    err = cudaMemset(p, 0, bytes);
    if (err != cudaSuccess) {
        cudaFree(p);
        return (int)err;
    }
    *out_dev = reinterpret_cast<uint64_t>(p);
    return 0;
}

int dsv4_attn_device_free(uint64_t dev) {
    if (dev == 0) return 0;
    return (int)cudaFree(reinterpret_cast<void *>(dev));
}

int dsv4_attn_memcpy_h2d(uint64_t dst, const void *src, size_t bytes) {
    if (bytes == 0) return 0;
    return (int)cudaMemcpy(reinterpret_cast<void *>(dst), src, bytes, cudaMemcpyHostToDevice);
}

int dsv4_attn_memcpy_d2h(void *dst, uint64_t src, size_t bytes) {
    if (bytes == 0) return 0;
    return (int)cudaMemcpy(dst, reinterpret_cast<const void *>(src), bytes, cudaMemcpyDeviceToHost);
}

int dsv4_attn_stream_create(uint64_t *out_stream) {
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err != cudaSuccess) return (int)err;
    *out_stream = reinterpret_cast<uint64_t>(s);
    return 0;
}

int dsv4_attn_stream_destroy(uint64_t stream_raw) {
    if (stream_raw == 0) return 0;
    return (int)cudaStreamDestroy(reinterpret_cast<cudaStream_t>(stream_raw));
}

int dsv4_attn_stream_sync(uint64_t stream_raw) {
    return (int)cudaStreamSynchronize(reinterpret_cast<cudaStream_t>(stream_raw));
}

int dsv4_attn_stream_is_capturing(uint64_t stream_raw, int32_t *out_capturing) {
    if (stream_raw == 0) {
        *out_capturing = 0;
        return 0;
    }
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    unsigned long long id = 0;
    cudaError_t err = cudaStreamGetCaptureInfo(
        reinterpret_cast<cudaStream_t>(stream_raw), &status, &id);
    if (err != cudaSuccess) return (int)err;
    *out_capturing = (status == cudaStreamCaptureStatusActive) ? 1 : 0;
    return 0;
}

int dsv4_attn_stream_begin_capture(uint64_t stream_raw) {
    return (int)cudaStreamBeginCapture(
        reinterpret_cast<cudaStream_t>(stream_raw), cudaStreamCaptureModeThreadLocal);
}

int dsv4_attn_stream_end_capture_instantiate(uint64_t stream_raw, uint64_t *out_exec) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture(reinterpret_cast<cudaStream_t>(stream_raw), &graph);
    if (err != cudaSuccess) return (int)err;
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) return (int)err;
    *out_exec = reinterpret_cast<uint64_t>(exec);
    return 0;
}

int dsv4_attn_graph_launch(uint64_t exec_raw, uint64_t stream_raw) {
    return (int)cudaGraphLaunch(reinterpret_cast<cudaGraphExec_t>(exec_raw),
                                reinterpret_cast<cudaStream_t>(stream_raw));
}

int dsv4_attn_graph_destroy(uint64_t exec_raw) {
    if (exec_raw == 0) return 0;
    return (int)cudaGraphExecDestroy(reinterpret_cast<cudaGraphExec_t>(exec_raw));
}

int dsv4_attn_event_create_timed(uint64_t *out_event) {
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreate(&ev);
    if (err != cudaSuccess) return (int)err;
    *out_event = reinterpret_cast<uint64_t>(ev);
    return 0;
}

int dsv4_attn_event_destroy(uint64_t event_raw) {
    if (event_raw == 0) return 0;
    return (int)cudaEventDestroy(reinterpret_cast<cudaEvent_t>(event_raw));
}

int dsv4_attn_event_record(uint64_t event_raw, uint64_t stream_raw) {
    return (int)cudaEventRecord(reinterpret_cast<cudaEvent_t>(event_raw),
                                reinterpret_cast<cudaStream_t>(stream_raw));
}

int dsv4_attn_event_sync(uint64_t event_raw) {
    return (int)cudaEventSynchronize(reinterpret_cast<cudaEvent_t>(event_raw));
}

int dsv4_attn_event_elapsed_ms(uint64_t start_raw, uint64_t stop_raw, float *out_ms) {
    return (int)cudaEventElapsedTime(
        out_ms,
        reinterpret_cast<cudaEvent_t>(start_raw),
        reinterpret_cast<cudaEvent_t>(stop_raw));
}

int dsv4_attn_memset_async(uint64_t dst, int value, size_t bytes, uint64_t stream_raw) {
    if (bytes == 0) return 0;
    return (int)cudaMemsetAsync(reinterpret_cast<void *>(dst), value, bytes,
                                reinterpret_cast<cudaStream_t>(stream_raw));
}

const char *dsv4_attn_cuda_err_str(int code) {
    return cudaGetErrorString(static_cast<cudaError_t>(code));
}

} // extern "C"
