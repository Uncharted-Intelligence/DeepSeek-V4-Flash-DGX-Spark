// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence
// Rank-local greedy argmax & RoCE one-shot argmax (following TensorFold's design,
// Copyright 2026 TensorFold contributors, Apache-2.0; see `../../../NOTICE`).

#include "roce_ptx.cuh"

namespace {

using namespace dsv4_comm_ptx;

struct ArgmaxPair {
    float val;
    int32_t id;
};

__device__ __forceinline__ bool better_pair(float a_val, int32_t a_id, float b_val, int32_t b_id) {
    if (isnan(a_val)) return false;
    if (isnan(b_val)) return true;
    return (a_val > b_val) || (a_val == b_val && a_id < b_id);
}

template <int DTYPE>
__device__ __forceinline__ float load_logit_f32(const void *base, size_t idx) {
    if constexpr (DTYPE == kDtypeBf16) {
        const __nv_bfloat16 *p = reinterpret_cast<const __nv_bfloat16 *>(base);
        return __bfloat162float(p[idx]);
    } else if constexpr (DTYPE == kDtypeF16) {
        const __half *p = reinterpret_cast<const __half *>(base);
        return __half2float(p[idx]);
    } else {
        const float *p = reinterpret_cast<const float *>(base);
        return p[idx];
    }
}

template <int DTYPE>
__device__ __forceinline__ void update_best(
    float v, int32_t gid, float &best_v, int32_t &best_id) {
    if (better_pair(v, gid, best_v, best_id)) {
        best_v = v;
        best_id = gid;
    }
}

// Vectorized 128-bit (`uint4` = 8x BF16/F16 or 4x F32) scan of `[c_begin, c_end)` within a row,
// handling any unaligned head/tail cleanly while preserving exact lowest-global-ID tie-breaking.
template <int DTYPE>
__device__ __forceinline__ void scan_vocab_chunk_vec(
    const void *local_logits,
    size_t row_base,
    size_t vocab_offset,
    size_t c_begin,
    size_t c_end,
    float &best_v,
    int32_t &best_id) {
    if (c_begin >= c_end) return;

    if constexpr (DTYPE == kDtypeBf16 || DTYPE == kDtypeF16) {
        const uint8_t *row_bytes =
            reinterpret_cast<const uint8_t *>(local_logits) + row_base * 2;
        const uintptr_t row_addr = reinterpret_cast<uintptr_t>(row_bytes);
        if ((row_addr & 1u) == 0u) {
            const uintptr_t start_addr = row_addr + c_begin * 2;
            const uintptr_t aligned_addr = (start_addr + 15u) & ~static_cast<uintptr_t>(15u);
            size_t vec_begin = c_begin + static_cast<size_t>((aligned_addr - start_addr) >> 1);
            if (vec_begin > c_end) vec_begin = c_end;
            size_t vec_end = vec_begin + ((c_end - vec_begin) & ~static_cast<size_t>(7u));

            for (size_t c = c_begin + threadIdx.x; c < vec_begin; c += blockDim.x) {
                float v = load_logit_f32<DTYPE>(local_logits, row_base + c);
                update_best<DTYPE>(v, static_cast<int32_t>(vocab_offset + c), best_v, best_id);
            }
            const size_t n_vec = (vec_end - vec_begin) >> 3;
            const uint4 *vptr = reinterpret_cast<const uint4 *>(row_bytes + vec_begin * 2);
            for (size_t vi = threadIdx.x; vi < n_vec; vi += blockDim.x) {
                uint4 w = vptr[vi];
                const int32_t base_id = static_cast<int32_t>(vocab_offset + vec_begin + (vi << 3));
                uint32_t words[4] = {w.x, w.y, w.z, w.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float lo, hi;
                    if constexpr (DTYPE == kDtypeBf16) {
                        unpack_bf16x2(words[k], lo, hi);
                    } else {
                        unpack_f16x2(words[k], lo, hi);
                    }
                    update_best<DTYPE>(lo, base_id + 2 * k, best_v, best_id);
                    update_best<DTYPE>(hi, base_id + 2 * k + 1, best_v, best_id);
                }
            }
            for (size_t c = vec_end + threadIdx.x; c < c_end; c += blockDim.x) {
                float v = load_logit_f32<DTYPE>(local_logits, row_base + c);
                update_best<DTYPE>(v, static_cast<int32_t>(vocab_offset + c), best_v, best_id);
            }
            return;
        }
    } else {
        const uint8_t *row_bytes =
            reinterpret_cast<const uint8_t *>(local_logits) + row_base * 4;
        const uintptr_t row_addr = reinterpret_cast<uintptr_t>(row_bytes);
        if ((row_addr & 3u) == 0u) {
            const uintptr_t start_addr = row_addr + c_begin * 4;
            const uintptr_t aligned_addr = (start_addr + 15u) & ~static_cast<uintptr_t>(15u);
            size_t vec_begin = c_begin + static_cast<size_t>((aligned_addr - start_addr) >> 2);
            if (vec_begin > c_end) vec_begin = c_end;
            size_t vec_end = vec_begin + ((c_end - vec_begin) & ~static_cast<size_t>(3u));

            for (size_t c = c_begin + threadIdx.x; c < vec_begin; c += blockDim.x) {
                float v = load_logit_f32<DTYPE>(local_logits, row_base + c);
                update_best<DTYPE>(v, static_cast<int32_t>(vocab_offset + c), best_v, best_id);
            }
            const size_t n_vec = (vec_end - vec_begin) >> 2;
            const float4 *vptr = reinterpret_cast<const float4 *>(row_bytes + vec_begin * 4);
            for (size_t vi = threadIdx.x; vi < n_vec; vi += blockDim.x) {
                float4 w = vptr[vi];
                const int32_t base_id = static_cast<int32_t>(vocab_offset + vec_begin + (vi << 2));
                update_best<DTYPE>(w.x, base_id + 0, best_v, best_id);
                update_best<DTYPE>(w.y, base_id + 1, best_v, best_id);
                update_best<DTYPE>(w.z, base_id + 2, best_v, best_id);
                update_best<DTYPE>(w.w, base_id + 3, best_v, best_id);
            }
            for (size_t c = vec_end + threadIdx.x; c < c_end; c += blockDim.x) {
                float v = load_logit_f32<DTYPE>(local_logits, row_base + c);
                update_best<DTYPE>(v, static_cast<int32_t>(vocab_offset + c), best_v, best_id);
            }
            return;
        }
    }

    for (size_t c = c_begin + threadIdx.x; c < c_end; c += blockDim.x) {
        float v = load_logit_f32<DTYPE>(local_logits, row_base + c);
        update_best<DTYPE>(v, static_cast<int32_t>(vocab_offset + c), best_v, best_id);
    }
}

__device__ __forceinline__ void warp_reduce_argmax_pair(float &best_v, int32_t &best_id) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, delta);
        int32_t oid = __shfl_xor_sync(0xffffffffu, best_id, delta);
        if (better_pair(ov, oid, best_v, best_id)) {
            best_v = ov;
            best_id = oid;
        }
    }
}

__device__ __forceinline__ void block_reduce_argmax_pair(
    float &best_v, int32_t &best_id, float *smem_v, int32_t *smem_id) {
    warp_reduce_argmax_pair(best_v, best_id);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int num_warps = blockDim.x >> 5;
    if (lane == 0) {
        smem_v[warp] = best_v;
        smem_id[warp] = best_id;
    }
    __syncthreads();

    if (warp == 0) {
        best_v = (lane < num_warps) ? smem_v[lane] : -INFINITY;
        best_id = (lane < num_warps) ? smem_id[lane] : INT32_MAX;
        warp_reduce_argmax_pair(best_v, best_id);
    }
}

template <int DTYPE>
__global__ void local_greedy_argmax_kernel(
    const void *local_logits,
    size_t vocab_offset,
    size_t local_vocab,
    size_t rows,
    ArgmaxPair *out_pairs,      // non-null for TP>=2 pair output
    int32_t *out_token_ids) {   // non-null for direct TP=1 output
    const size_t row = blockIdx.x;
    if (row >= rows) return;

    float best_v = -INFINITY;
    int32_t best_id = INT32_MAX;
    scan_vocab_chunk_vec<DTYPE>(
        local_logits, row * local_vocab, vocab_offset, 0, local_vocab, best_v, best_id);

    __shared__ float smem_v[32];
    __shared__ int32_t smem_id[32];
    block_reduce_argmax_pair(best_v, best_id, smem_v, smem_id);

    if (threadIdx.x == 0) {
        if (best_id == INT32_MAX) {
            best_id = static_cast<int32_t>(vocab_offset);
        }
        if (out_pairs != nullptr) {
            out_pairs[row].val = best_v;
            out_pairs[row].id = best_id;
        }
        if (out_token_ids != nullptr) {
            out_token_ids[row] = best_id;
        }
    }
}

// Multi-CTA split-V vectorized local greedy argmax (saturates all 48 GB10 SMs even at rows=1).
// Grid: (splits, rows), block = 256. Writes `out_partials[row * splits + sp]`.
template <int DTYPE>
__global__ void local_greedy_argmax_split_kernel(
    const void *local_logits,
    size_t vocab_offset,
    size_t local_vocab,
    size_t rows,
    uint32_t splits,
    ArgmaxPair *out_partials) {
    const uint32_t sp = blockIdx.x;
    const size_t row = blockIdx.y;
    if (row >= rows || sp >= splits) return;

    const size_t c_begin = (local_vocab * sp) / splits;
    const size_t c_end = (local_vocab * (sp + 1)) / splits;

    float best_v = -INFINITY;
    int32_t best_id = INT32_MAX;
    scan_vocab_chunk_vec<DTYPE>(
        local_logits, row * local_vocab, vocab_offset, c_begin, c_end, best_v, best_id);

    __shared__ float smem_v[32];
    __shared__ int32_t smem_id[32];
    block_reduce_argmax_pair(best_v, best_id, smem_v, smem_id);

    if (threadIdx.x == 0) {
        out_partials[row * splits + sp].val = best_v;
        out_partials[row * splits + sp].id = best_id;
    }
}

// Fused single-CTA RoCE one-shot argmax kernel:
// 1. Reduces local split partials `[rows, splits]` -> stages 8B/row directly into `send[slot]`.
// 2. Rings proxy doorbell & spins on peer stripe flags (`gridDim.x == 1`, zero CTA atomics!).
// 3. Merges local + peer `(f32 val, i32 global_id)` pairs straight into `out_token_ids[rows]`.
// 4. Advances device epoch (CUDA graph replay safe).
__global__ void roce_oneshot_argmax_kernel(
    const ArgmaxPair *partials, // [rows, splits]
    uint32_t rows,
    uint32_t splits,
    uint32_t padded_bytes,
    int32_t vocab_offset,
    int32_t *out_token_ids,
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
    if (ld_relaxed_gpu_u32(poison_addr) != 0u) {
        return;
    }
    const uint32_t epoch = ld_relaxed_gpu_u32(epoch_addr);
    const uint32_t seq = epoch + 1u;
    const uint64_t slot = (uint64_t)(seq & kSlotMask);
    const uint64_t send_slot = send_base + slot * slot_bytes;
    ArgmaxPair *send_pairs = reinterpret_cast<ArgmaxPair *>(send_slot);

    const uint32_t tid = threadIdx.x;
    const uint32_t stride = blockDim.x;

    // 1. Reduce split partials per row and stage directly into UVA send[slot].
    for (uint32_t row = tid; row < rows; row += stride) {
        float best_v = -INFINITY;
        int32_t best_id = INT32_MAX;
        const ArgmaxPair *p_row = partials + static_cast<size_t>(row) * splits;
        for (uint32_t s = 0; s < splits; ++s) {
            float v = p_row[s].val;
            int32_t id = p_row[s].id;
            if (better_pair(v, id, best_v, best_id)) {
                best_v = v;
                best_id = id;
            }
        }
        if (best_id == INT32_MAX) {
            best_id = vocab_offset;
        }
        send_pairs[row].val = best_v;
        send_pairs[row].id = best_id;
    }
    if (tid == 0 && (rows & 1u) != 0u) {
        send_pairs[rows].val = 0.0f;
        send_pairs[rows].id = 0;
    }

    // 2. Single-CTA doorbell + peer flag spin (zero inter-CTA atomics!).
    ring_doorbell_and_wait(seq, slot, padded_bytes, world_size, rank, hca_count,
                           flag_base, ctrl_base, stage_counter_addr, poison_addr, spin_limit);

    // 3. Direct cross-rank merge into `out_token_ids` (zero gather scratch, zero 3rd launch!).
    if (ld_relaxed_gpu_u32(poison_addr) == 0u) {
        for (uint32_t row = tid; row < rows; row += stride) {
            float best_v = -INFINITY;
            int32_t best_id = INT32_MAX;
            for (int src = 0; src < world_size; ++src) {
                float v;
                int32_t id;
                if (src == rank) {
                    v = send_pairs[row].val;
                    id = send_pairs[row].id;
                } else {
                    uint64_t peer_addr =
                        recv_base + ((uint64_t)src * kSlots + slot) * slot_bytes +
                        static_cast<uint64_t>(row) * 8ULL;
                    v = __uint_as_float(ld_relaxed_sys_u32(peer_addr));
                    id = static_cast<int32_t>(ld_relaxed_sys_u32(peer_addr + 4ULL));
                }
                if (better_pair(v, id, best_v, best_id)) {
                    best_v = v;
                    best_id = id;
                }
            }
            out_token_ids[row] = (best_id == INT32_MAX) ? 0 : best_id;
        }
    }

    // 4. Single-CTA epoch advance.
    advance_epoch(seq, ctrl_base, tail_counter_addr, epoch_addr);
}

} // namespace

extern "C" {

int dsv4_comm_local_greedy_argmax(
    int dtype,
    uint64_t local_logits,
    uint64_t vocab_offset,
    uint64_t local_vocab,
    uint64_t rows,
    uint64_t out_pairs,
    uint64_t out_token_ids,
    uint64_t stream_raw) {
    if (rows == 0) return 0;
    if (local_vocab == 0) return (int)cudaErrorInvalidValue;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    const uint32_t threads = 512;
    const uint32_t blocks = (uint32_t)rows;
    switch (dtype) {
    case kDtypeBf16:
        local_greedy_argmax_kernel<kDtypeBf16><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const void *>(local_logits), vocab_offset, local_vocab, rows,
            reinterpret_cast<ArgmaxPair *>(out_pairs),
            reinterpret_cast<int32_t *>(out_token_ids));
        break;
    case kDtypeF16:
        local_greedy_argmax_kernel<kDtypeF16><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const void *>(local_logits), vocab_offset, local_vocab, rows,
            reinterpret_cast<ArgmaxPair *>(out_pairs),
            reinterpret_cast<int32_t *>(out_token_ids));
        break;
    case kDtypeF32:
        local_greedy_argmax_kernel<kDtypeF32><<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const void *>(local_logits), vocab_offset, local_vocab, rows,
            reinterpret_cast<ArgmaxPair *>(out_pairs),
            reinterpret_cast<int32_t *>(out_token_ids));
        break;
    default:
        return (int)cudaErrorInvalidValue;
    }
    return (int)cudaGetLastError();
}

int dsv4_comm_local_greedy_argmax_split(
    int dtype,
    uint64_t local_logits,
    uint64_t vocab_offset,
    uint64_t local_vocab,
    uint64_t rows,
    uint32_t splits,
    uint64_t out_partials,
    uint64_t stream_raw) {
    if (rows == 0) return 0;
    if (local_vocab == 0 || splits == 0) return (int)cudaErrorInvalidValue;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    const uint32_t threads = 256;
    dim3 grid(splits, static_cast<uint32_t>(rows));
    switch (dtype) {
    case kDtypeBf16:
        local_greedy_argmax_split_kernel<kDtypeBf16><<<grid, threads, 0, stream>>>(
            reinterpret_cast<const void *>(local_logits), vocab_offset, local_vocab, rows, splits,
            reinterpret_cast<ArgmaxPair *>(out_partials));
        break;
    case kDtypeF16:
        local_greedy_argmax_split_kernel<kDtypeF16><<<grid, threads, 0, stream>>>(
            reinterpret_cast<const void *>(local_logits), vocab_offset, local_vocab, rows, splits,
            reinterpret_cast<ArgmaxPair *>(out_partials));
        break;
    case kDtypeF32:
        local_greedy_argmax_split_kernel<kDtypeF32><<<grid, threads, 0, stream>>>(
            reinterpret_cast<const void *>(local_logits), vocab_offset, local_vocab, rows, splits,
            reinterpret_cast<ArgmaxPair *>(out_partials));
        break;
    default:
        return (int)cudaErrorInvalidValue;
    }
    return (int)cudaGetLastError();
}

int dsv4_comm_launch_oneshot_argmax(
    uint64_t partials,
    uint32_t rows,
    uint32_t splits,
    uint32_t padded_bytes,
    int32_t vocab_offset,
    uint64_t out_token_ids,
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
    if (rows == 0) return 0;
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    roce_oneshot_argmax_kernel<<<1, 256, 0, stream>>>(
        reinterpret_cast<const ArgmaxPair *>(partials),
        rows, splits, padded_bytes, vocab_offset,
        reinterpret_cast<int32_t *>(out_token_ids),
        world_size, rank, hca_count,
        recv_base, flag_base, send_base, ctrl_base, slot_bytes,
        epoch_addr, stage_counter_addr, tail_counter_addr, poison_addr, spin_limit);
    return (int)cudaGetLastError();
}

int dsv4_comm_preload_argmax(void) {
    const void *funcs[] = {
        reinterpret_cast<const void *>(local_greedy_argmax_kernel<kDtypeBf16>),
        reinterpret_cast<const void *>(local_greedy_argmax_kernel<kDtypeF16>),
        reinterpret_cast<const void *>(local_greedy_argmax_kernel<kDtypeF32>),
        reinterpret_cast<const void *>(local_greedy_argmax_split_kernel<kDtypeBf16>),
        reinterpret_cast<const void *>(local_greedy_argmax_split_kernel<kDtypeF16>),
        reinterpret_cast<const void *>(local_greedy_argmax_split_kernel<kDtypeF32>),
        reinterpret_cast<const void *>(roce_oneshot_argmax_kernel),
    };
    return preload_func_list(funcs, sizeof(funcs) / sizeof(funcs[0]));
}

} // extern "C"
