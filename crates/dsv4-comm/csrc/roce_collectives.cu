// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence
// CUDA sm_121a one-shot and pipelined RoCE collectives (AR, AG, AG-bytes, broadcast)
// following RoCEnante's memory protocol (b12x, Apache-2.0; local-inference-lab/b12x).
// See `../../../NOTICE`.

#include "roce_ptx.cuh"

namespace {

using namespace dsv4_comm_ptx;

__device__ __forceinline__ void copy_packs_v4(
    uint64_t dst_base, uint64_t src_base, uint32_t count_packs, uint32_t idx0, uint32_t stride) {
    for (uint32_t i = idx0; i < count_packs; i += stride) {
        const uint64_t off = (uint64_t)i * kPackBytes;
        st_global_v4_u32(dst_base + off, ld_global_v4_u32(src_base + off));
    }
}

template <int DTYPE>
__device__ __forceinline__ void reduce_pack_rank_order(
    uint64_t local_addr,
    uint64_t recv_base,
    uint64_t slot,
    uint64_t slot_bytes,
    uint64_t off,
    uint64_t out_addr,
    int world_size,
    int rank) {
    if constexpr (DTYPE == kDtypeF32) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int src = 0; src < world_size; ++src) {
            uint4 w;
            if (src == rank) {
                w = ld_global_v4_u32(local_addr);
            } else {
                const uint64_t peer_slot = recv_base + ((uint64_t)src * kSlots + slot) * slot_bytes;
                w = ld_relaxed_sys_v4_u32(peer_slot + off);
            }
            const float v0 = __uint_as_float(w.x);
            const float v1 = __uint_as_float(w.y);
            const float v2 = __uint_as_float(w.z);
            const float v3 = __uint_as_float(w.w);
            if (src == 0) {
                acc[0] = v0;
                acc[1] = v1;
                acc[2] = v2;
                acc[3] = v3;
            } else {
                acc[0] += v0;
                acc[1] += v1;
                acc[2] += v2;
                acc[3] += v3;
            }
        }
        st_global_v4_u32(out_addr,
                         make_uint4(__float_as_uint(acc[0]), __float_as_uint(acc[1]),
                                    __float_as_uint(acc[2]), __float_as_uint(acc[3])));
    } else {
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int src = 0; src < world_size; ++src) {
            uint4 w;
            if (src == rank) {
                w = ld_global_v4_u32(local_addr);
            } else {
                const uint64_t peer_slot = recv_base + ((uint64_t)src * kSlots + slot) * slot_bytes;
                w = ld_relaxed_sys_v4_u32(peer_slot + off);
            }
            const uint32_t words[4] = {w.x, w.y, w.z, w.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float lo, hi;
                if constexpr (DTYPE == kDtypeBf16) {
                    unpack_bf16x2(words[k], lo, hi);
                } else {
                    unpack_f16x2(words[k], lo, hi);
                }
                if (src == 0) {
                    acc[2 * k] = lo;
                    acc[2 * k + 1] = hi;
                } else {
                    acc[2 * k] += lo;
                    acc[2 * k + 1] += hi;
                }
            }
        }
        uint32_t packed[4];
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            if constexpr (DTYPE == kDtypeBf16) {
                packed[k] = pack_bf16x2(acc[2 * k], acc[2 * k + 1]);
            } else {
                packed[k] = pack_f16x2(acc[2 * k], acc[2 * k + 1]);
            }
        }
        st_global_v4_u32(out_addr, make_uint4(packed[0], packed[1], packed[2], packed[3]));
    }
}

__device__ __forceinline__ void allgather_copy_packs(
    uint64_t in_chunk,
    uint64_t output_base,
    uint32_t pack_base,
    uint32_t cpacks,
    uint32_t shard_packs,
    uint32_t row_packs,
    int world_size,
    int rank,
    uint64_t recv_base,
    uint64_t slot,
    uint64_t slot_bytes,
    uint32_t idx0,
    uint32_t stride) {
    if (row_packs == shard_packs) {
        // Contiguous dim-0 all-gather fast path (zero integer divisions).
        for (int src = 0; src < world_size; ++src) {
            const uint64_t peer_slot = recv_base + ((uint64_t)src * kSlots + slot) * slot_bytes;
            const uint64_t dst_chunk =
                output_base + ((uint64_t)src * (uint64_t)shard_packs + (uint64_t)pack_base) * kPackBytes;
            for (uint32_t i = idx0; i < cpacks; i += stride) {
                const uint64_t off = (uint64_t)i * kPackBytes;
                const uint4 w = (src == rank)
                                    ? ld_global_v4_u32(in_chunk + off)
                                    : ld_relaxed_sys_v4_u32(peer_slot + off);
                st_global_v4_u32(dst_chunk + off, w);
            }
        }
    } else {
        const uint64_t out_row_packs = (uint64_t)world_size * (uint64_t)row_packs;
        for (int src = 0; src < world_size; ++src) {
            const uint64_t peer_slot = recv_base + ((uint64_t)src * kSlots + slot) * slot_bytes;
            for (uint32_t i = idx0; i < cpacks; i += stride) {
                const uint32_t gi = pack_base + i;
                const uint32_t row = gi / row_packs;
                const uint32_t col = gi - row * row_packs;
                const uint64_t dest = output_base +
                                      ((uint64_t)row * out_row_packs +
                                       (uint64_t)src * (uint64_t)row_packs + (uint64_t)col) *
                                          kPackBytes;
                const uint4 w = (src == rank)
                                    ? ld_global_v4_u32(in_chunk + (uint64_t)i * kPackBytes)
                                    : ld_relaxed_sys_v4_u32(peer_slot + (uint64_t)i * kPackBytes);
                st_global_v4_u32(dest, w);
            }
        }
    }
}

__device__ __forceinline__ void allgather_bytes_copy_chunk(
    const uint8_t *in_chunk,
    uint8_t *out_p,
    uint64_t total_raw_bytes,
    uint64_t byte_base,
    uint32_t c_raw,
    int world_size,
    int rank,
    uint64_t recv_base,
    uint64_t slot,
    uint64_t slot_bytes,
    uint32_t idx0,
    uint32_t stride) {
    const uint32_t full_words = c_raw / 4u;
    for (int src = 0; src < world_size; ++src) {
        const uint64_t peer_slot = recv_base + ((uint64_t)src * kSlots + slot) * slot_bytes;
        uint8_t *dst_chunk = out_p + (uint64_t)src * total_raw_bytes + byte_base;
        if (src == rank) {
            for (uint32_t i = idx0; i < c_raw; i += stride) {
                dst_chunk[i] = in_chunk[i];
            }
        } else {
            for (uint32_t w = idx0; w < full_words; w += stride) {
                const uint32_t val = ld_relaxed_sys_u32(peer_slot + (uint64_t)w * 4ULL);
                dst_chunk[w * 4u] = static_cast<uint8_t>(val & 0xFFu);
                dst_chunk[w * 4u + 1u] = static_cast<uint8_t>((val >> 8) & 0xFFu);
                dst_chunk[w * 4u + 2u] = static_cast<uint8_t>((val >> 16) & 0xFFu);
                dst_chunk[w * 4u + 3u] = static_cast<uint8_t>((val >> 24) & 0xFFu);
            }
            if (idx0 == 0 && (c_raw & 3u) != 0u) {
                const uint32_t tail_word =
                    ld_relaxed_sys_u32(peer_slot + static_cast<uint64_t>(full_words) * 4ULL);
                for (uint32_t b = 0; b < (c_raw & 3u); ++b) {
                    dst_chunk[full_words * 4u + b] =
                        static_cast<uint8_t>((tail_word >> (b * 8u)) & 0xFFu);
                }
            }
        }
    }
}

template <int DTYPE>
__global__ void roce_oneshot_allreduce_kernel(
    uint64_t input_base,
    uint64_t output_base,
    uint32_t size_packs,
    uint32_t nbytes,
    int world_size,
    int rank,
    int hca_count,
    int skip_stage,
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

    const uint32_t idx0 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    if (!skip_stage) {
        copy_packs_v4(send_slot, input_base, size_packs, idx0, stride);
    }

    ring_doorbell_and_wait(seq, slot, nbytes, world_size, rank, hca_count,
                           flag_base, ctrl_base, stage_counter_addr, poison_addr, spin_limit);

    if (ld_relaxed_gpu_u32(poison_addr) == 0u) {
        const uint64_t local_base = skip_stage ? send_slot : input_base;
        for (uint32_t i = idx0; i < size_packs; i += stride) {
            const uint64_t off = (uint64_t)i * kPackBytes;
            reduce_pack_rank_order<DTYPE>(
                local_base + off, recv_base, slot, slot_bytes, off, output_base + off,
                world_size, rank);
        }
    }

    advance_epoch(seq, ctrl_base, tail_counter_addr, epoch_addr);
}

__global__ void roce_oneshot_allgather_kernel(
    uint64_t input_base,
    uint64_t output_base,
    uint32_t shard_packs,
    uint32_t nbytes,
    uint32_t row_packs,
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

    const uint32_t idx0 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    copy_packs_v4(send_slot, input_base, shard_packs, idx0, stride);

    ring_doorbell_and_wait(seq, slot, nbytes, world_size, rank, hca_count,
                           flag_base, ctrl_base, stage_counter_addr, poison_addr, spin_limit);

    if (ld_relaxed_gpu_u32(poison_addr) == 0u) {
        allgather_copy_packs(
            input_base, output_base, 0u, shard_packs, shard_packs, row_packs,
            world_size, rank, recv_base, slot, slot_bytes, idx0, stride);
    }

    advance_epoch(seq, ctrl_base, tail_counter_addr, epoch_addr);
}

// Single-launch byte-general one-shot all-gather for arbitrary `raw_bytes` and alignment
// (pads wire payload to 16B inside send[slot] without any host/D2D memcpy).
__global__ void roce_oneshot_allgather_bytes_kernel(
    uint64_t input_base,
    uint64_t output_base,
    uint32_t raw_bytes,
    uint32_t padded_bytes,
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

    const uint32_t idx0 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint8_t *in_p = reinterpret_cast<const uint8_t *>(input_base);
    uint8_t *send_p = reinterpret_cast<uint8_t *>(send_slot);

    for (uint32_t i = idx0; i < padded_bytes; i += stride) {
        send_p[i] = (i < raw_bytes) ? in_p[i] : 0u;
    }

    ring_doorbell_and_wait(seq, slot, padded_bytes, world_size, rank, hca_count,
                           flag_base, ctrl_base, stage_counter_addr, poison_addr, spin_limit);

    if (ld_relaxed_gpu_u32(poison_addr) == 0u) {
        allgather_bytes_copy_chunk(
            in_p, reinterpret_cast<uint8_t *>(output_base), raw_bytes, 0ULL, raw_bytes,
            world_size, rank, recv_base, slot, slot_bytes, idx0, stride);
    }

    advance_epoch(seq, ctrl_base, tail_counter_addr, epoch_addr);
}

// 4-slot 2-in-flight pipelined chunked all-reduce for large prefill payloads (> slot_bytes, e.g.
// 20.97 MiB = 10 x 2 MiB stages): keeps 2 chunks queued back-to-back on the dual-rail RC QPs
// (prologue: Stage(0)+Ring(0), Stage(1)+Ring(1); steady-state: Wait(k) -> Reduce(k) ->
// Stage(k+2)+Ring(k+2)) so consecutive chunks stream without stop-and-wait wire drains.
// Causality across kSlots=4 guarantees zero slot-reuse races: passing Wait(k) proves every peer
// already received our seq_{k-2} and finished Reduce(k-2) on slot (k-2)&3 == (k+2)&3 before
// ringing seq_k, and ordering Reduce(k) strictly before Ring(k+2) ensures all CTAs complete
// recv[peer][slot_k] loads and fence_sc_sys() before any peer can observe seq_{k+2} and reuse
// slot_k for seq_{k+4}. Preserves exact bit-for-bit FP32 rank-order 0..world-1 accumulation and
// CUDA-graph epoch progression.
template <int DTYPE>
__global__ void roce_pipelined_allreduce_kernel(
    uint64_t input_base,
    uint64_t output_base,
    uint32_t size_packs,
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
    uint64_t poison_addr,
    uint32_t spin_limit) {
    __shared__ uint32_t s_poison;
    if (threadIdx.x == 0) {
        s_poison = ld_relaxed_gpu_u32(poison_addr);
    }
    __syncthreads();
    if (size_packs == 0u || s_poison != 0u) {
        return;
    }
    const uint32_t base_seq = ld_relaxed_gpu_u32(epoch_addr) + 1u;
    const uint32_t slot_packs = (uint32_t)(slot_bytes / kPackBytes);
    const uint32_t num_chunks = (size_packs + slot_packs - 1u) / slot_packs;

    const uint32_t idx0 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    auto stage_and_ring = [&](uint32_t k) {
        const uint32_t seq_k = base_seq + k;
        const uint64_t slot_k = (uint64_t)(seq_k & kSlotMask);
        const uint64_t send_slot = send_base + slot_k * slot_bytes;
        const uint32_t pack_base = k * slot_packs;
        const uint32_t cpacks = min(slot_packs, size_packs - pack_base);
        const uint64_t in_chunk = input_base + (uint64_t)pack_base * kPackBytes;
        for (uint32_t i = idx0; i < cpacks; i += stride) {
            uint64_t off = (uint64_t)i * kPackBytes;
            uint4 w = ld_global_v4_u32(in_chunk + off);
            st_global_v4_u32(send_slot + off, w);
        }
        ring_doorbell_only(seq_k, slot_k, cpacks * kPackBytes, ctrl_base,
                           stage_counters_base + slot_k * 4ULL);
    };

    // Prologue: stage & ring chunks 0 and (when num_chunks > 1) 1 to keep 2 chunks in flight.
    stage_and_ring(0u);
    if (num_chunks > 1u) {
        stage_and_ring(1u);
    }

    // Steady-state 2-in-flight 4-slot pipeline: Wait(k) -> Reduce(k) -> Stage(k+2)+Ring(k+2).
    for (uint32_t k = 0u; k < num_chunks; ++k) {
        const uint32_t seq_k = base_seq + k;
        const uint64_t slot_k = (uint64_t)(seq_k & kSlotMask);

        wait_peer_flags(seq_k, slot_k, world_size, rank, hca_count,
                        flag_base, ctrl_base, poison_addr, spin_limit);
        if (threadIdx.x == 0) {
            s_poison = ld_relaxed_gpu_u32(poison_addr);
        }
        __syncthreads();
        if (s_poison != 0u) {
            break;
        }

        const uint32_t pack_base = k * slot_packs;
        const uint32_t cpacks = min(slot_packs, size_packs - pack_base);
        const uint64_t in_chunk = input_base + (uint64_t)pack_base * kPackBytes;
        const uint64_t out_chunk = output_base + (uint64_t)pack_base * kPackBytes;

        for (uint32_t i = idx0; i < cpacks; i += stride) {
            const uint64_t off = (uint64_t)i * kPackBytes;
            reduce_pack_rank_order<DTYPE>(
                in_chunk + off, recv_base, slot_k, slot_bytes, off, out_chunk + off,
                world_size, rank);
        }

        if (k + 2u < num_chunks) {
            stage_and_ring(k + 2u);
        }
    }

    advance_epoch(base_seq + num_chunks - 1u, ctrl_base, tail_counter_addr, epoch_addr);
}

__global__ void roce_pipelined_allgather_kernel(
    uint64_t input_base,
    uint64_t output_base,
    uint32_t shard_packs,
    uint32_t row_packs,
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
    uint64_t poison_addr,
    uint32_t spin_limit) {
    if (shard_packs == 0u || ld_relaxed_gpu_u32(poison_addr) != 0u) {
        return;
    }
    const uint32_t base_seq = ld_relaxed_gpu_u32(epoch_addr) + 1u;
    const uint32_t slot_packs = (uint32_t)(slot_bytes / kPackBytes);
    const uint32_t num_chunks = (shard_packs + slot_packs - 1u) / slot_packs;

    const uint32_t idx0 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;

    auto stage_chunk = [&](uint32_t k) {
        const uint32_t seq_k = base_seq + k;
        const uint64_t slot_k = (uint64_t)(seq_k & kSlotMask);
        const uint64_t send_slot = send_base + slot_k * slot_bytes;
        const uint32_t pack_base = k * slot_packs;
        const uint32_t cpacks = min(slot_packs, shard_packs - pack_base);
        const uint64_t in_chunk = input_base + (uint64_t)pack_base * kPackBytes;
        copy_packs_v4(send_slot, in_chunk, cpacks, idx0, stride);
    };

    {
        const uint64_t slot_0 = (uint64_t)(base_seq & kSlotMask);
        const uint32_t bytes_0 = min(slot_packs, shard_packs) * kPackBytes;
        stage_chunk(0u);
        ring_doorbell_only(base_seq, slot_0, bytes_0, ctrl_base, stage_counters_base + slot_0 * 4ULL);
    }

    for (uint32_t k = 0u; k < num_chunks; ++k) {
        const uint32_t seq_k = base_seq + k;
        const uint64_t slot_k = (uint64_t)(seq_k & kSlotMask);

        if (k + 1u < num_chunks) {
            stage_chunk(k + 1u);
        }

        wait_peer_flags(seq_k, slot_k, world_size, rank, hca_count,
                        flag_base, ctrl_base, poison_addr, spin_limit);
        if (ld_relaxed_gpu_u32(poison_addr) != 0u) {
            break;
        }

        if (k + 1u < num_chunks) {
            const uint32_t seq_n = seq_k + 1u;
            const uint64_t slot_n = (uint64_t)(seq_n & kSlotMask);
            const uint32_t pack_base_n = (k + 1u) * slot_packs;
            const uint32_t bytes_n = min(slot_packs, shard_packs - pack_base_n) * kPackBytes;
            ring_doorbell_only(seq_n, slot_n, bytes_n, ctrl_base, stage_counters_base + slot_n * 4ULL);
        }

        const uint32_t pack_base = k * slot_packs;
        const uint32_t cpacks = min(slot_packs, shard_packs - pack_base);
        const uint64_t in_chunk = input_base + (uint64_t)pack_base * kPackBytes;

        allgather_copy_packs(
            in_chunk, output_base, pack_base, cpacks, shard_packs, row_packs,
            world_size, rank, recv_base, slot_k, slot_bytes, idx0, stride);
    }

    advance_epoch(base_seq + num_chunks - 1u, ctrl_base, tail_counter_addr, epoch_addr);
}

// 4-slot pipelined byte-general all-gather for arbitrary alignment / non-16B-multiple `raw_bytes > slot_bytes`.
__global__ void roce_pipelined_allgather_bytes_kernel(
    uint64_t input_base,
    uint64_t output_base,
    uint64_t raw_bytes,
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
    uint64_t poison_addr,
    uint32_t spin_limit) {
    if (raw_bytes == 0ULL || ld_relaxed_gpu_u32(poison_addr) != 0u) {
        return;
    }
    const uint32_t base_seq = ld_relaxed_gpu_u32(epoch_addr) + 1u;
    const uint32_t num_chunks = (uint32_t)((raw_bytes + slot_bytes - 1ULL) / slot_bytes);

    const uint32_t idx0 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint8_t *in_p = reinterpret_cast<const uint8_t *>(input_base);
    uint8_t *out_p = reinterpret_cast<uint8_t *>(output_base);

    auto chunk_lens = [&](uint32_t k, uint32_t &c_raw, uint32_t &c_pad) {
        uint64_t rem = raw_bytes - (uint64_t)k * slot_bytes;
        c_raw = (uint32_t)((rem < slot_bytes) ? rem : slot_bytes);
        c_pad = (c_raw + 15u) & ~15u;
    };

    auto stage_chunk = [&](uint32_t k) {
        const uint32_t seq_k = base_seq + k;
        const uint64_t slot_k = (uint64_t)(seq_k & kSlotMask);
        uint8_t *send_p = reinterpret_cast<uint8_t *>(send_base + slot_k * slot_bytes);
        const uint8_t *in_chunk = in_p + (uint64_t)k * slot_bytes;
        uint32_t c_raw, c_pad;
        chunk_lens(k, c_raw, c_pad);
        for (uint32_t i = idx0; i < c_pad; i += stride) {
            send_p[i] = (i < c_raw) ? in_chunk[i] : 0u;
        }
    };

    {
        const uint64_t slot_0 = (uint64_t)(base_seq & kSlotMask);
        uint32_t c_raw0, c_pad0;
        chunk_lens(0u, c_raw0, c_pad0);
        stage_chunk(0u);
        ring_doorbell_only(base_seq, slot_0, c_pad0, ctrl_base, stage_counters_base + slot_0 * 4ULL);
    }

    for (uint32_t k = 0u; k < num_chunks; ++k) {
        const uint32_t seq_k = base_seq + k;
        const uint64_t slot_k = (uint64_t)(seq_k & kSlotMask);

        if (k + 1u < num_chunks) {
            stage_chunk(k + 1u);
        }

        wait_peer_flags(seq_k, slot_k, world_size, rank, hca_count,
                        flag_base, ctrl_base, poison_addr, spin_limit);
        if (ld_relaxed_gpu_u32(poison_addr) != 0u) {
            break;
        }

        if (k + 1u < num_chunks) {
            const uint32_t seq_n = seq_k + 1u;
            const uint64_t slot_n = (uint64_t)(seq_n & kSlotMask);
            uint32_t c_rawn, c_padn;
            chunk_lens(k + 1u, c_rawn, c_padn);
            ring_doorbell_only(seq_n, slot_n, c_padn, ctrl_base, stage_counters_base + slot_n * 4ULL);
        }

        uint32_t c_raw, c_pad;
        chunk_lens(k, c_raw, c_pad);
        const uint64_t byte_base = (uint64_t)k * slot_bytes;
        allgather_bytes_copy_chunk(
            in_p + byte_base, out_p, raw_bytes, byte_base, c_raw,
            world_size, rank, recv_base, slot_k, slot_bytes, idx0, stride);
    }

    advance_epoch(base_seq + num_chunks - 1u, ctrl_base, tail_counter_addr, epoch_addr);
}

// Lockstep broadcast over the 4-slot one-shot RoCE ring: all ranks stage and
// exchange flags so epoch/slot state stays strictly synchronized with AR/AG
// inside CUDA graphs, while non-root ranks copy root_rank's payload to buf.
__global__ void roce_oneshot_broadcast_i32_kernel(
    int32_t *buf,
    uint32_t count,
    uint32_t padded_bytes,
    int root_rank,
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
    const uint32_t idx0 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint32_t padded_words = padded_bytes / 4u;

    uint32_t *send_u32 = reinterpret_cast<uint32_t *>(send_slot);
    for (uint32_t i = idx0; i < padded_words; i += stride) {
        send_u32[i] = (i < count) ? static_cast<uint32_t>(buf[i]) : 0u;
    }

    ring_doorbell_and_wait(seq, slot, padded_bytes, world_size, rank, hca_count,
                           flag_base, ctrl_base, stage_counter_addr, poison_addr, spin_limit);

    if (ld_relaxed_gpu_u32(poison_addr) == 0u && rank != root_rank) {
        uint64_t root_slot = recv_base + ((uint64_t)root_rank * kSlots + slot) * slot_bytes;
        for (uint32_t i = idx0; i < count; i += stride) {
            uint32_t w = ld_relaxed_sys_u32(root_slot + (uint64_t)i * 4ULL);
            buf[i] = static_cast<int32_t>(w);
        }
    }

    advance_epoch(seq, ctrl_base, tail_counter_addr, epoch_addr);
}

} // namespace

extern "C" {

int dsv4_comm_launch_allreduce(
    int dtype,
    uint64_t input_addr,
    uint64_t output_addr,
    uint32_t size_packs,
    uint32_t nbytes,
    int world_size,
    int rank,
    int hca_count,
    int skip_stage,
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
    uint32_t grid_blocks,
    uint32_t threads,
    uint64_t stream_raw) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    switch (dtype) {
    case kDtypeBf16:
        roce_oneshot_allreduce_kernel<kDtypeBf16><<<grid_blocks, threads, 0, stream>>>(
            input_addr, output_addr, size_packs, nbytes, world_size, rank, hca_count, skip_stage,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, epoch_addr,
            stage_counter_addr, tail_counter_addr, poison_addr, spin_limit);
        break;
    case kDtypeF16:
        roce_oneshot_allreduce_kernel<kDtypeF16><<<grid_blocks, threads, 0, stream>>>(
            input_addr, output_addr, size_packs, nbytes, world_size, rank, hca_count, skip_stage,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, epoch_addr,
            stage_counter_addr, tail_counter_addr, poison_addr, spin_limit);
        break;
    case kDtypeF32:
        roce_oneshot_allreduce_kernel<kDtypeF32><<<grid_blocks, threads, 0, stream>>>(
            input_addr, output_addr, size_packs, nbytes, world_size, rank, hca_count, skip_stage,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, epoch_addr,
            stage_counter_addr, tail_counter_addr, poison_addr, spin_limit);
        break;
    default:
        return (int)cudaErrorInvalidValue;
    }
    return (int)cudaGetLastError();
}

int dsv4_comm_launch_allgather(
    uint64_t input_addr,
    uint64_t output_addr,
    uint32_t shard_packs,
    uint32_t nbytes,
    uint32_t row_packs,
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
    uint32_t grid_blocks,
    uint32_t threads,
    uint64_t stream_raw) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    roce_oneshot_allgather_kernel<<<grid_blocks, threads, 0, stream>>>(
        input_addr, output_addr, shard_packs, nbytes, row_packs, world_size, rank, hca_count,
        recv_base, flag_base, send_base, ctrl_base, slot_bytes, epoch_addr,
        stage_counter_addr, tail_counter_addr, poison_addr, spin_limit);
    return (int)cudaGetLastError();
}

int dsv4_comm_launch_allgather_bytes(
    uint64_t input_addr,
    uint64_t output_addr,
    uint32_t raw_bytes,
    uint32_t padded_bytes,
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
    uint32_t grid_blocks,
    uint32_t threads,
    uint64_t stream_raw) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    roce_oneshot_allgather_bytes_kernel<<<grid_blocks, threads, 0, stream>>>(
        input_addr, output_addr, raw_bytes, padded_bytes, world_size, rank, hca_count,
        recv_base, flag_base, send_base, ctrl_base, slot_bytes, epoch_addr,
        stage_counter_addr, tail_counter_addr, poison_addr, spin_limit);
    return (int)cudaGetLastError();
}

int dsv4_comm_launch_pipelined_allreduce(
    int dtype,
    uint64_t input_addr,
    uint64_t output_addr,
    uint32_t size_packs,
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
    uint64_t poison_addr,
    uint32_t spin_limit,
    uint32_t grid_blocks,
    uint32_t threads,
    uint64_t stream_raw) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    switch (dtype) {
    case kDtypeBf16:
        roce_pipelined_allreduce_kernel<kDtypeBf16><<<grid_blocks, threads, 0, stream>>>(
            input_addr, output_addr, size_packs, world_size, rank, hca_count,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, epoch_addr,
            stage_counters_base, tail_counter_addr, poison_addr, spin_limit);
        break;
    case kDtypeF16:
        roce_pipelined_allreduce_kernel<kDtypeF16><<<grid_blocks, threads, 0, stream>>>(
            input_addr, output_addr, size_packs, world_size, rank, hca_count,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, epoch_addr,
            stage_counters_base, tail_counter_addr, poison_addr, spin_limit);
        break;
    case kDtypeF32:
        roce_pipelined_allreduce_kernel<kDtypeF32><<<grid_blocks, threads, 0, stream>>>(
            input_addr, output_addr, size_packs, world_size, rank, hca_count,
            recv_base, flag_base, send_base, ctrl_base, slot_bytes, epoch_addr,
            stage_counters_base, tail_counter_addr, poison_addr, spin_limit);
        break;
    default:
        return (int)cudaErrorInvalidValue;
    }
    return (int)cudaGetLastError();
}

int dsv4_comm_launch_pipelined_allgather(
    uint64_t input_addr,
    uint64_t output_addr,
    uint32_t shard_packs,
    uint32_t row_packs,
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
    uint64_t poison_addr,
    uint32_t spin_limit,
    uint32_t grid_blocks,
    uint32_t threads,
    uint64_t stream_raw) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    roce_pipelined_allgather_kernel<<<grid_blocks, threads, 0, stream>>>(
        input_addr, output_addr, shard_packs, row_packs, world_size, rank, hca_count,
        recv_base, flag_base, send_base, ctrl_base, slot_bytes, epoch_addr,
        stage_counters_base, tail_counter_addr, poison_addr, spin_limit);
    return (int)cudaGetLastError();
}

int dsv4_comm_launch_pipelined_allgather_bytes(
    uint64_t input_addr,
    uint64_t output_addr,
    uint64_t raw_bytes,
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
    uint64_t poison_addr,
    uint32_t spin_limit,
    uint32_t grid_blocks,
    uint32_t threads,
    uint64_t stream_raw) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    roce_pipelined_allgather_bytes_kernel<<<grid_blocks, threads, 0, stream>>>(
        input_addr, output_addr, raw_bytes, world_size, rank, hca_count,
        recv_base, flag_base, send_base, ctrl_base, slot_bytes, epoch_addr,
        stage_counters_base, tail_counter_addr, poison_addr, spin_limit);
    return (int)cudaGetLastError();
}

int dsv4_comm_launch_broadcast_i32(
    uint64_t buf_addr,
    uint32_t count,
    uint32_t padded_bytes,
    int root_rank,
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
    uint32_t grid_blocks,
    uint32_t threads,
    uint64_t stream_raw) {
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    roce_oneshot_broadcast_i32_kernel<<<grid_blocks, threads, 0, stream>>>(
        reinterpret_cast<int32_t *>(buf_addr), count, padded_bytes, root_rank, world_size, rank,
        hca_count, recv_base, flag_base, send_base, ctrl_base, slot_bytes, epoch_addr,
        stage_counter_addr, tail_counter_addr, poison_addr, spin_limit);
    return (int)cudaGetLastError();
}

int dsv4_comm_preload_collectives(void) {
    const void *funcs[] = {
        reinterpret_cast<const void *>(roce_oneshot_allreduce_kernel<kDtypeBf16>),
        reinterpret_cast<const void *>(roce_oneshot_allreduce_kernel<kDtypeF16>),
        reinterpret_cast<const void *>(roce_oneshot_allreduce_kernel<kDtypeF32>),
        reinterpret_cast<const void *>(roce_oneshot_allgather_kernel),
        reinterpret_cast<const void *>(roce_oneshot_allgather_bytes_kernel),
        reinterpret_cast<const void *>(roce_pipelined_allreduce_kernel<kDtypeBf16>),
        reinterpret_cast<const void *>(roce_pipelined_allreduce_kernel<kDtypeF16>),
        reinterpret_cast<const void *>(roce_pipelined_allreduce_kernel<kDtypeF32>),
        reinterpret_cast<const void *>(roce_pipelined_allgather_kernel),
        reinterpret_cast<const void *>(roce_pipelined_allgather_bytes_kernel),
        reinterpret_cast<const void *>(roce_oneshot_broadcast_i32_kernel),
    };
    return preload_func_list(funcs, sizeof(funcs) / sizeof(funcs[0]));
}

} // extern "C"
