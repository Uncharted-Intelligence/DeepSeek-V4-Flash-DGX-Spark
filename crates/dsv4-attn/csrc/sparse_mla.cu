// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence
// Tensor-Core (sm_121a mma.sync.m16n8k16 bf16->f32 + ldmatrix + zero-FP32 BF16x2 FP8 dequant)
// Multi-Split Sparse MLA Decode/Verify and 1-Split Causal Prefill kernels for DeepSeek V4 Flash.
//
// Architecture:
// - 1 CTA = 4 warps (128 threads, 3-4 CTAs/SM on SM121) processing 16 Q heads.
// - D=512 is partitioned across the 4 warps (128 dims/warp):
//   * Q[16, 512] loads via coalesced 128-bit uint4 into k_smem -> ldmatrix.x4 -> `q_frag[8][4]`.
//   * O[16, 128] stays resident in 64 FP32 accumulator registers/thread, then stages through k_smem
//     for 100% coalesced 128-bit float4 (`partial_o[t, sp, h, 512]`) or uint4 (`direct_out`) stores.
//   * All 4 KV rows per warp issue 128-bit uint4 DRAM loads up front (4x MLP) with fast bitshift
//     page decomposition for power-of-two `page_tokens` (`64`, `32`, `16`).
//   * Lossless zero-FP32 FP8*UE8M0 -> BF16x2 dequant (`cvt.rn.f16x2.e4m3x2` + bit-shift to
//     BF16*2^-112 + native single-cycle `__hmul2` by exact power-of-2 BF16 scale `2^(ue8m0-15)`,
//     with exact FP32 fallback for extreme `ue8m0 == 0 || ue8m0 > 142`).
//   * BMM1 uses `ldmatrix.x4` + `mma.sync.m16n8k16`; all 4 warps run parallel `exp2f` softmax;
//     BMM2 uses `ldmatrix.x2.trans` + `mma.sync.m16n8k16`.
//   * Mandatory `__syncthreads()` stage-release fences before every `k_smem` refill.
// - Strictly FP32 accumulation (NO TF32 override); deterministic split-order merge with FP32 attn_sink.

#include "attn_common.cuh"

using namespace dsv4_attn;

namespace {

constexpr int kMlaHeadsPerBlock = 16;   // 16 Q heads per CTA (decode / small-batch 4-warp kernel)
constexpr int kMlaThreads = 128;        // 4 warps, each owns 128 dims of D=512
constexpr int kMlaPrefillHeads = 32;    // 32 Q heads per CTA (prefill 8-warp kernel, 2x KV reuse)
constexpr int kMlaPrefillThreads = 256; // 8 warps = 2 head-groups x 4 dim-warps, 2 CTAs/SM
constexpr int kMlaTileK = 16;           // 16 keys per stage (decode 4-warp kernel)
constexpr int kMlaPrefillTileK = 32;    // 32 keys per stage (prefill 8-warp kernel: 2x fewer tiles/barriers)
constexpr int kSmemStride = 520;        // 512 + 8 bf16 padding => 0 bank conflicts on ldmatrix
constexpr int kScoreStride = 17;        // 16 + 1 float padding => 0 bank conflicts on score reduce
constexpr float kLog2E = 1.4426950408889634074f;

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t &r0, uint32_t &r1, uint32_t &r2, uint32_t &r3, const void *smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
}

// Conflict-free XOR swizzle for 32-column float `smem_scores[2][4][16][32]` (0 bank conflicts
// on both BMM1 stores `(r=0..7, c=2*tid)` and Softmax reads `(r=4*w+0..3, c=sub+8*k)`!).
__device__ __forceinline__ int score32_swz(int r, int c) {
    return c ^ (((r & 3) << 3) | ((r >> 2) & 1));
}

__device__ __forceinline__ uint32_t pack_two_bf16_f32(float a, float b) {
    __nv_bfloat162 h2 = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t *>(&h2);
}

// Fast zero-FP32 bit-exact FP8x2 E4M3 * UE8M0 -> BF16x2 for ue8m0 in [1..142]:
// Every non-zero finite FP8 E4M3 value is normal in FP16 (exp_f16 in [6..23], bits 6..0 == 0).
// `(h2 & 0x80008000u) | ((h2 >> 3) & 0x0FFF0FFFu)` reinterprets both lanes as exact BF16
// scaled by `2^-112` (preserving ±0.0 branchlessly!); a single native `mul.rn.bf16x2` by
// `2^(ue8m0 - 15)` (`bf16_exp = ue8m0 + 112 <= 254`) produces the 100% bit-exact BF16x2 result!
__device__ __forceinline__ uint32_t fp8x2_fast_bf16x2(uint16_t fp8x2, __nv_bfloat162 sc2_p112) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(fp8x2));
    uint32_t raw_bf2 = (h2 & 0x80008000u) | ((h2 >> 3) & 0x0FFF0FFFu);
    __nv_bfloat162 out = __hmul2(*reinterpret_cast<const __nv_bfloat162 *>(&raw_bf2), sc2_p112);
    return *reinterpret_cast<const uint32_t *>(&out);
}

__device__ __forceinline__ uint32_t fp8x2_f32_bf16x2(uint16_t fp8x2, float scale) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(fp8x2));
    __half2 hh = *reinterpret_cast<__half2 *>(&h2);
    float2 f2 = __half22float2(hh);
    return pack_two_bf16_f32(f2.x * scale, f2.y * scale);
}

__device__ __forceinline__ void dequant_fp8x16_to_bf16x16(
    const uint4 &raw, uint8_t ue8m0, uint4 &out0, uint4 &out1) {
    if (ue8m0 >= 1u && ue8m0 <= 142u) {
        const uint32_t sc_lane = static_cast<uint32_t>(ue8m0 + 112u) << 7;
        const uint32_t sc_pair = sc_lane | (sc_lane << 16);
        const __nv_bfloat162 sc2 = *reinterpret_cast<const __nv_bfloat162 *>(&sc_pair);
        out0.x = fp8x2_fast_bf16x2(static_cast<uint16_t>(raw.x & 0xFFFFu), sc2);
        out0.y = fp8x2_fast_bf16x2(static_cast<uint16_t>(raw.x >> 16), sc2);
        out0.z = fp8x2_fast_bf16x2(static_cast<uint16_t>(raw.y & 0xFFFFu), sc2);
        out0.w = fp8x2_fast_bf16x2(static_cast<uint16_t>(raw.y >> 16), sc2);
        out1.x = fp8x2_fast_bf16x2(static_cast<uint16_t>(raw.z & 0xFFFFu), sc2);
        out1.y = fp8x2_fast_bf16x2(static_cast<uint16_t>(raw.z >> 16), sc2);
        out1.z = fp8x2_fast_bf16x2(static_cast<uint16_t>(raw.w & 0xFFFFu), sc2);
        out1.w = fp8x2_fast_bf16x2(static_cast<uint16_t>(raw.w >> 16), sc2);
    } else {
        const float scale = ue8m0_to_f32(ue8m0);
        out0.x = fp8x2_f32_bf16x2(static_cast<uint16_t>(raw.x & 0xFFFFu), scale);
        out0.y = fp8x2_f32_bf16x2(static_cast<uint16_t>(raw.x >> 16), scale);
        out0.z = fp8x2_f32_bf16x2(static_cast<uint16_t>(raw.y & 0xFFFFu), scale);
        out0.w = fp8x2_f32_bf16x2(static_cast<uint16_t>(raw.y >> 16), scale);
        out1.x = fp8x2_f32_bf16x2(static_cast<uint16_t>(raw.z & 0xFFFFu), scale);
        out1.y = fp8x2_f32_bf16x2(static_cast<uint16_t>(raw.z >> 16), scale);
        out1.z = fp8x2_f32_bf16x2(static_cast<uint16_t>(raw.w & 0xFFFFu), scale);
        out1.w = fp8x2_f32_bf16x2(static_cast<uint16_t>(raw.w >> 16), scale);
    }
}

// Fast page/row decomposition avoiding integer division for `page_tokens == 64` or `32`.
__device__ __forceinline__ void decompose_slot(
    int32_t slot, int32_t page_tokens, int32_t &page_out, int32_t &row_out) {
    if (page_tokens == 64) {
        page_out = slot >> 6;
        row_out = slot & 63;
    } else if (page_tokens == 32) {
        page_out = slot >> 5;
        row_out = slot & 31;
    } else {
        page_out = slot / page_tokens;
        row_out = slot - page_out * page_tokens;
    }
}

__device__ __forceinline__ int32_t compose_slot(int32_t blk, int32_t rw, int32_t page_tokens) {
    if (page_tokens == 64) return (blk << 6) | rw;
    if (page_tokens == 32) return (blk << 5) | rw;
    return blk * page_tokens + rw;
}

// Cooperative 128-thread pipelined 128-bit uint4 load & lossless zero-FP32 FP8*UE8M0 -> BF16
// dequant of kMlaTileK=16 paged 528 B/tok KV rows into `k_smem[16][520]`.
__device__ __forceinline__ void stage_kv_tile_528b_bf16(
    const uint8_t *cache,
    const int32_t slot_ids[4],
    int32_t page_tokens,
    int64_t page_stride_bytes,
    int warp,
    int lane,
    uint16_t k_smem[kMlaTileK][kSmemStride],
    uint8_t tile_valid[kMlaTileK]) {
    const int d_off = lane * 16;
    const int group = lane >> 1;
    const int64_t scale_base_off = static_cast<int64_t>(page_tokens) * kHeadDim;

    uint4 raw[4];
    uint8_t sc_byte[4];

    // Phase 1: Issue all 4 128-bit DRAM loads + scale loads up front (4x MLP).
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int32_t slot = slot_ids[step];
        if (lane == 0) {
            tile_valid[warp * 4 + step] = (slot >= 0) ? 1u : 0u;
        }
        if (slot >= 0) {
            int32_t page, row;
            decompose_slot(slot, page_tokens, page, row);
            const uint8_t *page_base = cache + static_cast<int64_t>(page) * page_stride_bytes;
            const uint8_t *data_row = page_base + static_cast<int64_t>(row) * kHeadDim;
            const uint8_t *scale_row = page_base + scale_base_off + static_cast<int64_t>(row) * kKvNumGroups;
            raw[step] = *reinterpret_cast<const uint4 *>(data_row + d_off);
            sc_byte[step] = scale_row[group];
        } else {
            raw[step] = make_uint4(0u, 0u, 0u, 0u);
            sc_byte[step] = 1u;
        }
    }

    // Phase 2: Fast zero-FP32 BF16x2 dequant & coalesced 128-bit stores to k_smem.
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int r = warp * 4 + step;
        uint4 *dst_u4 = reinterpret_cast<uint4 *>(&k_smem[r][d_off]);
        if (slot_ids[step] < 0) {
            dst_u4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst_u4[1] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            uint4 out0, out1;
            dequant_fp8x16_to_bf16x16(raw[step], sc_byte[step], out0, out1);
            dst_u4[0] = out0;
            dst_u4[1] = out1;
        }
    }
}

// Cooperative 256-thread (8-warp) pipelined 128-bit uint4 load & lossless zero-FP32 FP8*UE8M0 -> BF16
// dequant of kMlaPrefillTileK=32 paged 528 B/tok KV rows into `k_smem[32][520]` (4 rows/warp).
// Runs in two 2-row micro-batches so register usage stays <= 128 regs/thread (0 spills, 2 CTAs/SM).
__device__ __forceinline__ void stage_kv_tile_528b_bf16_8w_tk32(
    const uint8_t *__restrict__ cache,
    const int32_t slot_ids[4],
    int32_t page_tokens,
    int64_t page_stride_bytes,
    int warp,
    int lane,
    uint16_t (*k_smem)[kSmemStride],
    uint8_t tile_valid[kMlaPrefillTileK]) {
    const int d_off = lane * 16;
    const int group = lane >> 1;
    const int64_t scale_base_off = static_cast<int64_t>(page_tokens) * kHeadDim;

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        uint4 raw[2];
        uint8_t sc_byte[2];
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int step = half * 2 + s;
            const int32_t slot = slot_ids[step];
            if (lane == 0) {
                tile_valid[warp * 4 + step] = (slot >= 0) ? 1u : 0u;
            }
            if (slot >= 0) {
                int32_t page, row;
                decompose_slot(slot, page_tokens, page, row);
                const uint8_t *page_base = cache + static_cast<int64_t>(page) * page_stride_bytes;
                const uint8_t *data_row = page_base + static_cast<int64_t>(row) * kHeadDim;
                const uint8_t *scale_row =
                    page_base + scale_base_off + static_cast<int64_t>(row) * kKvNumGroups;
                raw[s] = *reinterpret_cast<const uint4 *>(data_row + d_off);
                sc_byte[s] = scale_row[group];
            } else {
                raw[s] = make_uint4(0u, 0u, 0u, 0u);
                sc_byte[s] = 1u;
            }
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int step = half * 2 + s;
            const int r = warp * 4 + step;
            uint4 *dst_u4 = reinterpret_cast<uint4 *>(&k_smem[r][d_off]);
            if (slot_ids[step] < 0) {
                dst_u4[0] = make_uint4(0u, 0u, 0u, 0u);
                dst_u4[1] = make_uint4(0u, 0u, 0u, 0u);
            } else {
                uint4 out0, out1;
                dequant_fp8x16_to_bf16x16(raw[s], sc_byte[s], out0, out1);
                dst_u4[0] = out0;
                dst_u4[1] = out1;
            }
        }
    }
}

__device__ __forceinline__ void cp_async16_smem(void *smem_dst, const void *gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<uint4 *>(smem_dst) = *reinterpret_cast<const uint4 *>(gmem_src);
#endif
}

// Disjoint 4-warp head-group barrier (`bar.sync 1/2, 128`) letting warps 0..3 (`hb_local=0`)
// and warps 4..7 (`hb_local=1`) proceed independently through BMM1 -> softmax -> BMM2.
__device__ __forceinline__ void bar_sync_headgroup_128(int hb_local) {
    if (hb_local == 0) {
        asm volatile("bar.sync 1, 128;\n" ::: "memory");
    } else {
        asm volatile("bar.sync 2, 128;\n" ::: "memory");
    }
}

__device__ __forceinline__ void cp_async_commit_group() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_group0() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void prefetch_global_l1(const void *ptr) {
    asm volatile("prefetch.global.L1 [%0];\n" :: "l"(ptr));
}

// Overlapped next-tile KV prefetch issued BEFORE BMM2 (0 extra SMEM bytes, 0 extra live payload
// regs across BMM2 -> guaranteed 2 CTAs/SM, <= 128 regs, 0/0 spills on SM121):
// Reuses the 2 x 6,144 B of `smem_scores[0..1][1..3]` that are 100% dead after softmax's
// `__syncthreads()` (`mla_bmm2_tk32` only reads `smem_scores[0..1][0]`):
// - Rows 0..1 stream asynchronously via `cp.async.cg.shared.global` (bypassing L1) directly into
//   `pref_buf0` / `pref_buf1` (4,096 B FP8 data + 128 B UE8M0 scales per half, + 128 B next_slots).
// - Rows 2..3 issue exact 128B cache-line `prefetch.global.L1` hints (8.25 KiB/CTA -> 16.5 KiB for
//   2 CTAs/SM <= 30 KiB remaining L1, zero L1 thrashing).
__device__ __forceinline__ void prefetch_kv_tile_528b_cpasync_8w_tk32(
    const uint8_t *__restrict__ cache,
    const int32_t slot_ids[4],
    int32_t page_tokens,
    int64_t page_stride_bytes,
    int warp,
    int lane,
    uint8_t *pref_buf0,
    uint8_t *pref_buf1) {
    const int d_off = lane * 16;
    const int64_t scale_base_off = static_cast<int64_t>(page_tokens) * kHeadDim;

    int32_t *smem_next_slots = reinterpret_cast<int32_t *>(pref_buf0 + 4096 + 128);
    if (lane == 0) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            smem_next_slots[warp * 4 + s] = slot_ids[s];
        }
    }

    // Row 0 -> pref_buf0 via 16B hardware async copy (data + 16B scales).
    if (slot_ids[0] >= 0) {
        int32_t page, row;
        decompose_slot(slot_ids[0], page_tokens, page, row);
        const uint8_t *page_base = cache + static_cast<int64_t>(page) * page_stride_bytes;
        cp_async16_smem(
            pref_buf0 + warp * kHeadDim + d_off,
            page_base + static_cast<int64_t>(row) * kHeadDim + d_off);
        if (lane == 0) {
            cp_async16_smem(
                pref_buf0 + 4096 + warp * kKvNumGroups,
                page_base + scale_base_off + static_cast<int64_t>(row) * kKvNumGroups);
        }
    }

    // Row 1 -> pref_buf1 via 16B hardware async copy (data + 16B scales).
    if (slot_ids[1] >= 0) {
        int32_t page, row;
        decompose_slot(slot_ids[1], page_tokens, page, row);
        const uint8_t *page_base = cache + static_cast<int64_t>(page) * page_stride_bytes;
        cp_async16_smem(
            pref_buf1 + warp * kHeadDim + d_off,
            page_base + static_cast<int64_t>(row) * kHeadDim + d_off);
        if (lane == 0) {
            cp_async16_smem(
                pref_buf1 + 4096 + warp * kKvNumGroups,
                page_base + scale_base_off + static_cast<int64_t>(row) * kKvNumGroups);
        }
    }

    cp_async_commit_group();

    // Rows 2..3 -> L1 prefetch (4 x 128B data lines + 1 x 16B scale line per row).
    #pragma unroll
    for (int s = 2; s < 4; ++s) {
        if (slot_ids[s] >= 0) {
            int32_t page, row;
            decompose_slot(slot_ids[s], page_tokens, page, row);
            const uint8_t *page_base = cache + static_cast<int64_t>(page) * page_stride_bytes;
            if ((lane & 7) == 0) {
                prefetch_global_l1(page_base + static_cast<int64_t>(row) * kHeadDim + d_off);
            }
            if (lane == 0) {
                prefetch_global_l1(
                    page_base + scale_base_off + static_cast<int64_t>(row) * kKvNumGroups);
            }
        }
    }
}

// Commit prefetched KV tile into `k_smem[32][520]` AFTER `cp_async_wait_group0()` and mandatory
// stage-release `__syncthreads()`: interleaves L1-hit loads for rows 2..3 with zero-FP32 BF16x2
// dequant of SMEM-staged rows 0..1 while keeping peak live raw KV regs at 8 (matching
// `stage_kv_tile_528b_bf16_8w_tk32`, 0/0 spills, bit-identical output).
__device__ __forceinline__ void commit_kv_tile_528b_cpasync_bf16_8w_tk32(
    const uint8_t *__restrict__ cache,
    int32_t page_tokens,
    int64_t page_stride_bytes,
    int warp,
    int lane,
    const uint8_t *pref_buf0,
    const uint8_t *pref_buf1,
    uint16_t (*k_smem)[kSmemStride],
    uint8_t tile_valid[kMlaPrefillTileK]) {
    const int d_off = lane * 16;
    const int group = lane >> 1;
    const int64_t scale_base_off = static_cast<int64_t>(page_tokens) * kHeadDim;

    const int32_t *smem_next_slots = reinterpret_cast<const int32_t *>(pref_buf0 + 4096 + 128);
    const int32_t slot0 = smem_next_slots[warp * 4 + 0];
    const int32_t slot1 = smem_next_slots[warp * 4 + 1];
    const int32_t slot2 = smem_next_slots[warp * 4 + 2];
    const int32_t slot3 = smem_next_slots[warp * 4 + 3];

    if (lane == 0) {
        tile_valid[warp * 4 + 0] = (slot0 >= 0) ? 1u : 0u;
        tile_valid[warp * 4 + 1] = (slot1 >= 0) ? 1u : 0u;
        tile_valid[warp * 4 + 2] = (slot2 >= 0) ? 1u : 0u;
        tile_valid[warp * 4 + 3] = (slot3 >= 0) ? 1u : 0u;
    }

    // 1. Read cp.async-staged rows 0 & 1 from SMEM (zero bank conflicts).
    uint4 raw0 = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sc0 = 1u;
    if (slot0 >= 0) {
        raw0 = *reinterpret_cast<const uint4 *>(pref_buf0 + warp * kHeadDim + d_off);
        sc0 = pref_buf0[4096 + warp * kKvNumGroups + group];
    }
    uint4 raw1 = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sc1 = 1u;
    if (slot1 >= 0) {
        raw1 = *reinterpret_cast<const uint4 *>(pref_buf1 + warp * kHeadDim + d_off);
        sc1 = pref_buf1[4096 + warp * kKvNumGroups + group];
    }

    // 2. Dequant & store row 0 (releases raw0 regs before loading row 2).
    {
        uint4 *dst_u4 = reinterpret_cast<uint4 *>(&k_smem[warp * 4 + 0][d_off]);
        if (slot0 < 0) {
            dst_u4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst_u4[1] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            uint4 out0, out1;
            dequant_fp8x16_to_bf16x16(raw0, sc0, out0, out1);
            dst_u4[0] = out0;
            dst_u4[1] = out1;
        }
    }

    // 3. Issue L1-hit load for row 2 while row 1 dequant executes immediately below.
    uint4 raw2 = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sc2 = 1u;
    if (slot2 >= 0) {
        int32_t page, row;
        decompose_slot(slot2, page_tokens, page, row);
        const uint8_t *page_base = cache + static_cast<int64_t>(page) * page_stride_bytes;
        const uint8_t *data_row = page_base + static_cast<int64_t>(row) * kHeadDim;
        const uint8_t *scale_row =
            page_base + scale_base_off + static_cast<int64_t>(row) * kKvNumGroups;
        raw2 = *reinterpret_cast<const uint4 *>(data_row + d_off);
        sc2 = scale_row[group];
    }

    // 4. Dequant & store row 1 (hides L1 latency of raw2, releases raw1 regs before loading row 3).
    {
        uint4 *dst_u4 = reinterpret_cast<uint4 *>(&k_smem[warp * 4 + 1][d_off]);
        if (slot1 < 0) {
            dst_u4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst_u4[1] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            uint4 out0, out1;
            dequant_fp8x16_to_bf16x16(raw1, sc1, out0, out1);
            dst_u4[0] = out0;
            dst_u4[1] = out1;
        }
    }

    // 5. Issue L1-hit load for row 3 while row 2 dequant executes immediately below.
    uint4 raw3 = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sc3 = 1u;
    if (slot3 >= 0) {
        int32_t page, row;
        decompose_slot(slot3, page_tokens, page, row);
        const uint8_t *page_base = cache + static_cast<int64_t>(page) * page_stride_bytes;
        const uint8_t *data_row = page_base + static_cast<int64_t>(row) * kHeadDim;
        const uint8_t *scale_row =
            page_base + scale_base_off + static_cast<int64_t>(row) * kKvNumGroups;
        raw3 = *reinterpret_cast<const uint4 *>(data_row + d_off);
        sc3 = scale_row[group];
    }

    // 6. Dequant & store rows 2 and 3.
    {
        uint4 *dst_u4 = reinterpret_cast<uint4 *>(&k_smem[warp * 4 + 2][d_off]);
        if (slot2 < 0) {
            dst_u4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst_u4[1] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            uint4 out0, out1;
            dequant_fp8x16_to_bf16x16(raw2, sc2, out0, out1);
            dst_u4[0] = out0;
            dst_u4[1] = out1;
        }
    }
    {
        uint4 *dst_u4 = reinterpret_cast<uint4 *>(&k_smem[warp * 4 + 3][d_off]);
        if (slot3 < 0) {
            dst_u4[0] = make_uint4(0u, 0u, 0u, 0u);
            dst_u4[1] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            uint4 out0, out1;
            dequant_fp8x16_to_bf16x16(raw3, sc3, out0, out1);
            dst_u4[0] = out0;
            dst_u4[1] = out1;
        }
    }
}

template <bool kDisjointExitBar = true>
__device__ __forceinline__ void mla_bmm1_and_softmax_tk32(
    const uint32_t q_frag[8][4],
    const uint16_t (*k_smem)[kSmemStride],
    const uint8_t tile_valid[kMlaPrefillTileK],
    float bmm1_scale_log2,
    int sub_warp,
    int lane,
    int valid_heads_in_sub,
    int hb_local,
    float smem_scores[4][kMlaHeadsPerBlock][kMlaPrefillTileK],
    float smem_m[kMlaHeadsPerBlock],
    float smem_l[kMlaHeadsPerBlock],
    float smem_alpha[kMlaHeadsPerBlock]) {
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int warp_d_base = sub_warp * 128;
    const int ld_bmm1_row = ((lane >> 4) << 3) | (lane & 7);
    const int ld_bmm1_col_off = ((lane >> 3) & 1) << 3;

    // 1. BMM1 over 32 keys (two 16-key halves keeping accumulator regs at 8, 1 barrier total!).
    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        const int k_base = kh * 16;
        float s00 = 0.f, s01 = 0.f, s02 = 0.f, s03 = 0.f;
        float s10 = 0.f, s11 = 0.f, s12 = 0.f, s13 = 0.f;

        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const void *b_ptr = &k_smem[k_base + ld_bmm1_row][warp_d_base + kt * 16 + ld_bmm1_col_off];
            uint32_t b0_0, b0_1, b1_0, b1_1;
            ldmatrix_x4(b0_0, b0_1, b1_0, b1_1, b_ptr);

            mma_m16n8k16_bf16_f32(
                s00, s01, s02, s03,
                q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                b0_0, b0_1, s00, s01, s02, s03);
            mma_m16n8k16_bf16_f32(
                s10, s11, s12, s13,
                q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
                b1_0, b1_1, s10, s11, s12, s13);
        }

        const int r0 = group_id;
        const int r1 = group_id + 8;
        const int c0 = k_base + 2 * tid_in_grp;
        smem_scores[sub_warp][r0][score32_swz(r0, c0)] = s00;
        smem_scores[sub_warp][r0][score32_swz(r0, c0 + 1)] = s01;
        smem_scores[sub_warp][r1][score32_swz(r1, c0)] = s02;
        smem_scores[sub_warp][r1][score32_swz(r1, c0 + 1)] = s03;
        smem_scores[sub_warp][r0][score32_swz(r0, c0 + 8)] = s10;
        smem_scores[sub_warp][r0][score32_swz(r0, c0 + 9)] = s11;
        smem_scores[sub_warp][r1][score32_swz(r1, c0 + 8)] = s12;
        smem_scores[sub_warp][r1][score32_swz(r1, c0 + 9)] = s13;
    }
    bar_sync_headgroup_128(hb_local);

    // 2. Online softmax over all 32 keys (4 heads/warp, 8 lanes/head, 4 keys/lane).
    //    Writes BF16 P[r][0..31] in-place into row r's exclusive `smem_scores[0][r]` slot
    //    after `__syncwarp()` — zero extra shared memory for `smem_p`!
    {
        const int r = sub_warp * 4 + (lane >> 3);
        const int sub = lane & 7;
        const bool head_ok = (r < valid_heads_in_sub);

        float sc[4];
        bool val[4];
        float local_max = -INFINITY;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = sub + k * 8;
            val[k] = head_ok && (tile_valid[col] != 0u);
            if (val[k]) {
                const int sw = score32_swz(r, col);
                float sum = smem_scores[0][r][sw] + smem_scores[1][r][sw] +
                            smem_scores[2][r][sw] + smem_scores[3][r][sw];
                sc[k] = sum * bmm1_scale_log2;
            } else {
                sc[k] = -INFINITY;
            }
            local_max = fmaxf(local_max, sc[k]);
        }

        // All 8 lanes owning row `r` have finished reading `smem_scores[0..3][r]`.
        __syncwarp();

        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 4));
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));

        float m_old = smem_m[r];
        float m_new = fmaxf(m_old, local_max);
        float alpha = (local_max == -INFINITY)
                          ? 1.0f
                          : ((m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new));

        uint16_t *p_row = reinterpret_cast<uint16_t *>(&smem_scores[0][r][0]);
        float local_sum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float p = (local_max == -INFINITY || !val[k]) ? 0.0f : exp2f(sc[k] - m_new);
            p_row[sub + k * 8] = __bfloat16_as_ushort(__float2bfloat16(p));
            local_sum += p;
        }

        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 4);
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 2);
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 1);

        if (sub == 0) {
            smem_alpha[r] = alpha;
            if (local_max > -INFINITY && head_ok) {
                smem_l[r] = smem_l[r] * alpha + local_sum;
                smem_m[r] = m_new;
            }
        }
    }
    if constexpr (kDisjointExitBar) {
        bar_sync_headgroup_128(hb_local);
    } else {
        __syncthreads();
    }
}

__device__ __forceinline__ void mla_bmm2_tk32(
    const uint16_t (*k_smem)[kSmemStride],
    int sub_warp,
    int lane,
    const float smem_scores[4][kMlaHeadsPerBlock][kMlaPrefillTileK],
    const float smem_alpha[kMlaHeadsPerBlock],
    float o_acc[16][4]) {
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int warp_d_base = sub_warp * 128;

    // 3. Single O-rescale per 32 keys + 2-stage BMM2 using 8x ldmatrix.x4.trans per 16-key half.
    const float alpha_lo = smem_alpha[group_id];
    const float alpha_hi = smem_alpha[group_id + 8];
    if (__any_sync(0xffffffffu, (alpha_lo != 1.0f) || (alpha_hi != 1.0f))) {
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= alpha_lo;
            o_acc[nt][1] *= alpha_lo;
            o_acc[nt][2] *= alpha_hi;
            o_acc[nt][3] *= alpha_hi;
        }
    }

    const uint16_t *p_lo = reinterpret_cast<const uint16_t *>(&smem_scores[0][group_id][0]);
    const uint16_t *p_hi = reinterpret_cast<const uint16_t *>(&smem_scores[0][group_id + 8][0]);
    const int ld_v_row = lane & 15;
    const int ld_v_col_off = (lane >> 4) << 3;

    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        const int k_base = kh * 16;
        const uint32_t p_a0 = *reinterpret_cast<const uint32_t *>(p_lo + k_base + 2 * tid_in_grp);
        const uint32_t p_a1 = *reinterpret_cast<const uint32_t *>(p_hi + k_base + 2 * tid_in_grp);
        const uint32_t p_a2 = *reinterpret_cast<const uint32_t *>(p_lo + k_base + 8 + 2 * tid_in_grp);
        const uint32_t p_a3 = *reinterpret_cast<const uint32_t *>(p_hi + k_base + 8 + 2 * tid_in_grp);

        #pragma unroll
        for (int nt2 = 0; nt2 < 8; ++nt2) {
            uint32_t vb0, vb1, vb2, vb3;
            ldmatrix_x4_trans(
                vb0, vb1, vb2, vb3,
                &k_smem[k_base + ld_v_row][warp_d_base + nt2 * 16 + ld_v_col_off]);

            const int n0 = nt2 * 2;
            mma_m16n8k16_bf16_f32(
                o_acc[n0][0], o_acc[n0][1], o_acc[n0][2], o_acc[n0][3],
                p_a0, p_a1, p_a2, p_a3,
                vb0, vb1,
                o_acc[n0][0], o_acc[n0][1], o_acc[n0][2], o_acc[n0][3]);
            mma_m16n8k16_bf16_f32(
                o_acc[n0 + 1][0], o_acc[n0 + 1][1], o_acc[n0 + 1][2], o_acc[n0 + 1][3],
                p_a0, p_a1, p_a2, p_a3,
                vb2, vb3,
                o_acc[n0 + 1][0], o_acc[n0 + 1][1], o_acc[n0 + 1][2], o_acc[n0 + 1][3]);
        }
    }
}

__device__ __forceinline__ void mla_process_tile_mma_tk32(
    const uint32_t q_frag[8][4],
    const uint16_t (*k_smem)[kSmemStride],
    const uint8_t tile_valid[kMlaPrefillTileK],
    float bmm1_scale_log2,
    int sub_warp,
    int lane,
    int valid_heads_in_sub,
    int hb_local,
    float smem_scores[4][kMlaHeadsPerBlock][kMlaPrefillTileK],
    float smem_m[kMlaHeadsPerBlock],
    float smem_l[kMlaHeadsPerBlock],
    float smem_alpha[kMlaHeadsPerBlock],
    float o_acc[16][4]) {
    mla_bmm1_and_softmax_tk32<true>(
        q_frag, k_smem, tile_valid, bmm1_scale_log2, sub_warp, lane,
        valid_heads_in_sub, hb_local, smem_scores, smem_m, smem_l, smem_alpha);
    mla_bmm2_tk32(k_smem, sub_warp, lane, smem_scores, smem_alpha, o_acc);
}

__device__ __forceinline__ void mla_process_tile_mma(
    const uint32_t q_frag[8][4],
    const uint16_t k_smem[kMlaTileK][kSmemStride],
    const uint8_t tile_valid[kMlaTileK],
    float bmm1_scale_log2,
    int warp,
    int lane,
    int valid_heads_in_blk,
    float smem_scores[4][kMlaHeadsPerBlock][kScoreStride],
    uint16_t smem_p[kMlaHeadsPerBlock][kMlaTileK],
    float smem_m[kMlaHeadsPerBlock],
    float smem_l[kMlaHeadsPerBlock],
    float smem_alpha[kMlaHeadsPerBlock],
    float o_acc[16][4]) {
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int warp_d_base = warp * 128;

    // 1. BMM1: S_partial[16 heads, 16 keys] = Q[16, 128] @ K[16, 128]^T
    float s00 = 0.f, s01 = 0.f, s02 = 0.f, s03 = 0.f;
    float s10 = 0.f, s11 = 0.f, s12 = 0.f, s13 = 0.f;

    const int ld_bmm1_row = ((lane >> 4) << 3) | (lane & 7);
    const int ld_bmm1_col_off = ((lane >> 3) & 1) << 3;

    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const void *b_ptr = &k_smem[ld_bmm1_row][warp_d_base + kt * 16 + ld_bmm1_col_off];
        uint32_t b0_0, b0_1, b1_0, b1_1;
        ldmatrix_x4(b0_0, b0_1, b1_0, b1_1, b_ptr);

        mma_m16n8k16_bf16_f32(
            s00, s01, s02, s03,
            q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
            b0_0, b0_1, s00, s01, s02, s03);
        mma_m16n8k16_bf16_f32(
            s10, s11, s12, s13,
            q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
            b1_0, b1_1, s10, s11, s12, s13);
    }

    smem_scores[warp][group_id][2 * tid_in_grp] = s00;
    smem_scores[warp][group_id][2 * tid_in_grp + 1] = s01;
    smem_scores[warp][group_id + 8][2 * tid_in_grp] = s02;
    smem_scores[warp][group_id + 8][2 * tid_in_grp + 1] = s03;
    smem_scores[warp][group_id][8 + 2 * tid_in_grp] = s10;
    smem_scores[warp][group_id][8 + 2 * tid_in_grp + 1] = s11;
    smem_scores[warp][group_id + 8][8 + 2 * tid_in_grp] = s12;
    smem_scores[warp][group_id + 8][8 + 2 * tid_in_grp + 1] = s13;
    __syncthreads();

    // 2. All-4-warp parallel online softmax (4 heads/warp, 8 lanes/head, 2 keys/lane, exp2f).
    {
        const int r = warp * 4 + (lane >> 3);
        const int sub = lane & 7;
        const int c0 = sub;
        const int c1 = sub + 8;

        const bool head_ok = (r < valid_heads_in_blk);
        const bool v0 = head_ok && (tile_valid[c0] != 0u);
        const bool v1 = head_ok && (tile_valid[c1] != 0u);

        float sc0 = -INFINITY;
        float sc1 = -INFINITY;
        if (v0) {
            float sum0 = smem_scores[0][r][c0] + smem_scores[1][r][c0] +
                         smem_scores[2][r][c0] + smem_scores[3][r][c0];
            sc0 = sum0 * bmm1_scale_log2;
        }
        if (v1) {
            float sum1 = smem_scores[0][r][c1] + smem_scores[1][r][c1] +
                         smem_scores[2][r][c1] + smem_scores[3][r][c1];
            sc1 = sum1 * bmm1_scale_log2;
        }

        float local_max = fmaxf(sc0, sc1);
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 4));
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 2));
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, 1));

        float m_old = smem_m[r];
        float m_new = fmaxf(m_old, local_max);
        float alpha = (local_max == -INFINITY)
                          ? 1.0f
                          : ((m_old == -INFINITY) ? 0.0f : exp2f(m_old - m_new));

        float p0 = (local_max == -INFINITY || !v0) ? 0.0f : exp2f(sc0 - m_new);
        float p1 = (local_max == -INFINITY || !v1) ? 0.0f : exp2f(sc1 - m_new);
        smem_p[r][c0] = __bfloat16_as_ushort(__float2bfloat16(p0));
        smem_p[r][c1] = __bfloat16_as_ushort(__float2bfloat16(p1));

        float local_sum = p0 + p1;
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 4);
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 2);
        local_sum += __shfl_xor_sync(0xffffffffu, local_sum, 1);

        if (sub == 0) {
            smem_alpha[r] = alpha;
            if (local_max > -INFINITY && head_ok) {
                smem_l[r] = smem_l[r] * alpha + local_sum;
                smem_m[r] = m_new;
            }
        }
    }
    __syncthreads();

    // 3. Rescale FP32 O accumulators (skipped when all lanes have alpha == 1.0) and run BMM2:
    //    O[16, 128] += P[16, 16] @ V[16, 128] using 8x ldmatrix.x4.trans (2x fewer smem loads).
    const float alpha_lo = smem_alpha[group_id];
    const float alpha_hi = smem_alpha[group_id + 8];
    const uint32_t p_a0 = *reinterpret_cast<const uint32_t *>(&smem_p[group_id][2 * tid_in_grp]);
    const uint32_t p_a1 = *reinterpret_cast<const uint32_t *>(&smem_p[group_id + 8][2 * tid_in_grp]);
    const uint32_t p_a2 = *reinterpret_cast<const uint32_t *>(&smem_p[group_id][8 + 2 * tid_in_grp]);
    const uint32_t p_a3 = *reinterpret_cast<const uint32_t *>(&smem_p[group_id + 8][8 + 2 * tid_in_grp]);

    if (__any_sync(0xffffffffu, (alpha_lo != 1.0f) || (alpha_hi != 1.0f))) {
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            o_acc[nt][0] *= alpha_lo;
            o_acc[nt][1] *= alpha_lo;
            o_acc[nt][2] *= alpha_hi;
            o_acc[nt][3] *= alpha_hi;
        }
    }

    const int ld_v_row = lane & 15;
    const int ld_v_col_off = (lane >> 4) << 3;

    #pragma unroll
    for (int nt2 = 0; nt2 < 8; ++nt2) {
        uint32_t vb0, vb1, vb2, vb3;
        ldmatrix_x4_trans(
            vb0, vb1, vb2, vb3,
            &k_smem[ld_v_row][warp_d_base + nt2 * 16 + ld_v_col_off]);

        const int n0 = nt2 * 2;
        mma_m16n8k16_bf16_f32(
            o_acc[n0][0], o_acc[n0][1], o_acc[n0][2], o_acc[n0][3],
            p_a0, p_a1, p_a2, p_a3,
            vb0, vb1,
            o_acc[n0][0], o_acc[n0][1], o_acc[n0][2], o_acc[n0][3]);
        mma_m16n8k16_bf16_f32(
            o_acc[n0 + 1][0], o_acc[n0 + 1][1], o_acc[n0 + 1][2], o_acc[n0 + 1][3],
            p_a0, p_a1, p_a2, p_a3,
            vb2, vb3,
            o_acc[n0 + 1][0], o_acc[n0 + 1][1], o_acc[n0 + 1][2], o_acc[n0 + 1][3]);
    }
}

__device__ __forceinline__ int64_t mla_out_head_offset(
    int t, int h, int num_tokens, int local_heads, int heads_per_group, int group_major) {
    if (group_major) {
        const int g = h / heads_per_group;
        const int h_in_g = h - g * heads_per_group;
        return ((static_cast<int64_t>(g) * num_tokens + t) * heads_per_group + h_in_g) * kHeadDim;
    }
    return (static_cast<int64_t>(t) * local_heads + h) * kHeadDim;
}

template <bool kFuseInvRope>
__global__ void __launch_bounds__(kMlaThreads, 3) sparse_mla_part_kernel(
    const __nv_bfloat16 *__restrict__ q,
    const uint8_t *__restrict__ swa_kv_cache,
    const int32_t *__restrict__ swa_indices,
    const int32_t *__restrict__ swa_lens,
    const uint8_t *__restrict__ cmp_kv_cache,
    const int32_t *__restrict__ cmp_indices,
    const int32_t *__restrict__ cmp_dense_lens,
    const int32_t *__restrict__ cmp_block_tbl,
    const int32_t *__restrict__ token_to_req,
    const float *__restrict__ attn_sink,
    float *__restrict__ partial_m,
    float *__restrict__ partial_l,
    float *__restrict__ partial_o,
    __nv_bfloat16 *__restrict__ direct_out,
    int32_t num_tokens,
    int32_t local_heads,
    int32_t num_splits,
    int32_t swa_stride,
    int32_t swa_page_tokens,
    int64_t swa_page_stride,
    int32_t cmp_stride,
    int32_t cmp_bt_stride,
    int32_t cmp_page_tokens,
    int64_t cmp_page_stride,
    int32_t cmp_indices_are_global,
    float bmm1_scale,
    const int64_t *__restrict__ positions,
    int32_t heads_per_group,
    int32_t group_major,
    RopeFreqs freqs) {
    const int t = blockIdx.x;
    const int hb = blockIdx.y;
    const int sp = blockIdx.z;
    if (t >= num_tokens) return;

    const int h0 = hb * kMlaHeadsPerBlock;
    const int valid_heads_in_blk = min(kMlaHeadsPerBlock, local_heads - h0);
    if (valid_heads_in_blk <= 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int warp_d_base = warp * 128;
    const float bmm1_scale_log2 = bmm1_scale * kLog2E;

    __shared__ alignas(16) uint16_t k_smem[kMlaTileK][kSmemStride];
    __shared__ float smem_scores[4][kMlaHeadsPerBlock][kScoreStride];
    __shared__ uint16_t smem_p[kMlaHeadsPerBlock][kMlaTileK];
    __shared__ float smem_m[kMlaHeadsPerBlock];
    __shared__ float smem_l[kMlaHeadsPerBlock];
    __shared__ float smem_alpha[kMlaHeadsPerBlock];
    __shared__ uint8_t tile_valid[kMlaTileK];

    // Coalesced 128-bit uint4 load of Q[h0..h0+16, 0..512] into k_smem -> ldmatrix.x4 -> q_frag[8][4].
    const __nv_bfloat16 *q_tok = q + static_cast<int64_t>(t) * local_heads * kHeadDim;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int r = warp * 4 + step;
        uint4 *dst4 = reinterpret_cast<uint4 *>(&k_smem[r][0]);
        if (r < valid_heads_in_blk) {
            const uint4 *src4 =
                reinterpret_cast<const uint4 *>(q_tok + static_cast<int64_t>(h0 + r) * kHeadDim);
            dst4[lane] = src4[lane];
            dst4[lane + 32] = src4[lane + 32];
        } else {
            dst4[lane] = make_uint4(0u, 0u, 0u, 0u);
            dst4[lane + 32] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (threadIdx.x < kMlaHeadsPerBlock) {
        smem_m[threadIdx.x] = -INFINITY;
        smem_l[threadIdx.x] = 0.0f;
        smem_alpha[threadIdx.x] = 1.0f;
    }
    __syncthreads();

    uint32_t q_frag[8][4];
    const int ld_q_row = lane & 15;
    const int ld_q_col_off = (lane >> 4) << 3;
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        ldmatrix_x4(
            q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
            &k_smem[ld_q_row][warp_d_base + kt * 16 + ld_q_col_off]);
    }
    __syncthreads(); // mandatory stage-release fence before k_smem is filled with KV tiles!

    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.f;
        o_acc[nt][1] = 0.f;
        o_acc[nt][2] = 0.f;
        o_acc[nt][3] = 0.f;
    }

    // 1. Walk this split's tiles of SWA keys.
    const int swa_len = (swa_lens != nullptr) ? max(0, min(swa_lens[t], swa_stride)) : 0;
    const int swa_tiles = (swa_len + kMlaTileK - 1) / kMlaTileK;
    const int32_t *swa_row = swa_indices + static_cast<int64_t>(t) * swa_stride;

    for (int tile = sp; tile < swa_tiles; tile += num_splits) {
        int32_t my_slots[4];
        const int base_j = tile * kMlaTileK + warp * 4;
        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            int j = base_j + step;
            my_slots[step] = (j < swa_len) ? swa_row[j] : -1;
        }
        stage_kv_tile_528b_bf16(
            swa_kv_cache, my_slots, swa_page_tokens, swa_page_stride, warp, lane, k_smem, tile_valid);
        __syncthreads();

        mla_process_tile_mma(
            q_frag, k_smem, tile_valid, bmm1_scale_log2, warp, lane, valid_heads_in_blk,
            smem_scores, smem_p, smem_m, smem_l, smem_alpha, o_acc);
        __syncthreads(); // mandatory stage-release fence before next k_smem refill!
    }

    // 2. Walk this split's tiles of compressed keys (sparse top-k OR contiguous dense C128).
    const bool is_sparse_cmp = (cmp_kv_cache != nullptr && cmp_indices != nullptr && cmp_stride > 0);
    const bool is_dense_cmp = (cmp_kv_cache != nullptr && cmp_indices == nullptr && cmp_dense_lens != nullptr);
    if (is_sparse_cmp || is_dense_cmp) {
        const int vis_len = is_dense_cmp ? max(0, cmp_dense_lens[t]) : cmp_stride;
        const int cmp_len = (is_dense_cmp && cmp_stride > 0) ? min(vis_len, cmp_stride) : vis_len;
        const int cmp_tiles = (cmp_len + kMlaTileK - 1) / kMlaTileK;
        const int32_t *cmp_row = is_sparse_cmp ? (cmp_indices + static_cast<int64_t>(t) * cmp_stride) : nullptr;
        const int req = (!cmp_indices_are_global && token_to_req != nullptr) ? token_to_req[t] : 0;
        const int32_t *bt_row =
            (!cmp_indices_are_global && cmp_block_tbl != nullptr)
                ? (cmp_block_tbl + static_cast<int64_t>(req) * cmp_bt_stride)
                : nullptr;

        for (int tile = sp; tile < cmp_tiles; tile += num_splits) {
            const int tile_j0 = tile * kMlaTileK;
            if (is_sparse_cmp) {
                int probe_j = tile_j0 + (lane & 15);
                bool lane_valid = (lane < 16) && (probe_j < cmp_len) && (cmp_row[probe_j] >= 0);
                if (__ballot_sync(0xffffffffu, lane_valid) == 0u) {
                    continue;
                }
            }

            int32_t my_slots[4];
            const int base_j = tile_j0 + warp * 4;
            #pragma unroll
            for (int step = 0; step < 4; ++step) {
                int j = base_j + step;
                int32_t slot = -1;
                if (j < cmp_len) {
                    int32_t idx = is_sparse_cmp ? cmp_row[j] : j;
                    if (idx >= 0) {
                        if (cmp_indices_are_global || bt_row == nullptr) {
                            slot = idx;
                        } else {
                            int32_t pg, rw;
                            decompose_slot(idx, cmp_page_tokens, pg, rw);
                            slot = compose_slot(bt_row[pg], rw, cmp_page_tokens);
                        }
                    }
                }
                my_slots[step] = slot;
            }
            stage_kv_tile_528b_bf16(
                cmp_kv_cache, my_slots, cmp_page_tokens, cmp_page_stride, warp, lane, k_smem, tile_valid);
            __syncthreads();

            mla_process_tile_mma(
                q_frag, k_smem, tile_valid, bmm1_scale_log2, warp, lane, valid_heads_in_blk,
                smem_scores, smem_p, smem_m, smem_l, smem_alpha, o_acc);
            __syncthreads(); // mandatory stage-release fence before next k_smem refill!
        }
    }

    // 3. Emit direct 1-split BF16 output OR coalesced per-split FP32 partials [t, sp, h, 512].
    const int r_lo = h0 + group_id;
    const int r_hi = h0 + group_id + 8;

    if (direct_out != nullptr) {
        float *smem_c = &smem_scores[0][0][0];
        float *smem_s = smem_c + kHalfRope;
        if constexpr (kFuseInvRope) {
            if (threadIdx.x < kHalfRope) {
                rope_cos_sin(positions[t], threadIdx.x, freqs, smem_c[threadIdx.x], smem_s[threadIdx.x]);
            }
            __syncthreads();
        }

        auto compute_inv_denom = [&](int head_local, int head_global) -> float {
            float m_i = smem_m[head_local];
            float l_i = smem_l[head_local];
            float sink_v = (attn_sink != nullptr) ? (attn_sink[head_global] * kLog2E) : -INFINITY;
            float m_final = fmaxf(m_i, sink_v);
            if (m_final == -INFINITY) return 0.0f;
            float scale_acc = (m_i == -INFINITY) ? 0.0f : exp2f(m_i - m_final);
            float denom = l_i * scale_acc + ((sink_v == -INFINITY) ? 0.0f : exp2f(sink_v - m_final));
            return (denom > 0.0f) ? (scale_acc / denom) : 0.0f;
        };

        if (r_lo < local_heads) {
            float inv_d = compute_inv_denom(group_id, r_lo);
            uint16_t *dst_lo = &k_smem[group_id][warp_d_base];
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int c = nt * 8 + 2 * tid_in_grp;
                float v0 = o_acc[nt][0] * inv_d;
                float v1 = o_acc[nt][1] * inv_d;
                if constexpr (kFuseInvRope) {
                    if (warp == 3 && nt >= 8) {
                        const int pair_idx = (c - 64) >> 1;
                        const float rc = smem_c[pair_idx];
                        const float rs = smem_s[pair_idx];
                        const float r0 = v0 * rc + v1 * rs;
                        const float r1 = v1 * rc - v0 * rs;
                        v0 = r0;
                        v1 = r1;
                    }
                }
                *reinterpret_cast<uint32_t *>(dst_lo + c) = pack_two_bf16_f32(v0, v1);
            }
        }
        if (r_hi < local_heads) {
            float inv_d = compute_inv_denom(group_id + 8, r_hi);
            uint16_t *dst_hi = &k_smem[group_id + 8][warp_d_base];
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int c = nt * 8 + 2 * tid_in_grp;
                float v0 = o_acc[nt][2] * inv_d;
                float v1 = o_acc[nt][3] * inv_d;
                if constexpr (kFuseInvRope) {
                    if (warp == 3 && nt >= 8) {
                        const int pair_idx = (c - 64) >> 1;
                        const float rc = smem_c[pair_idx];
                        const float rs = smem_s[pair_idx];
                        const float r0 = v0 * rc + v1 * rs;
                        const float r1 = v1 * rc - v0 * rs;
                        v0 = r0;
                        v1 = r1;
                    }
                }
                *reinterpret_cast<uint32_t *>(dst_hi + c) = pack_two_bf16_f32(v0, v1);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int step = 0; step < 4; ++step) {
            const int r = warp * 4 + step;
            if (r < valid_heads_in_blk) {
                const uint4 *src4 = reinterpret_cast<const uint4 *>(&k_smem[r][0]);
                uint4 *dst4 = reinterpret_cast<uint4 *>(
                    direct_out + mla_out_head_offset(
                                     t, h0 + r, num_tokens, local_heads, heads_per_group,
                                     kFuseInvRope ? group_major : 0));
                dst4[lane] = src4[lane];
                dst4[lane + 32] = src4[lane + 32];
            }
        }
        return;
    }

    if (warp == 0 && lane < valid_heads_in_blk) {
        int h = h0 + lane;
        int64_t ml_idx = (static_cast<int64_t>(t) * local_heads + h) * num_splits + sp;
        partial_m[ml_idx] = smem_m[lane];
        partial_l[ml_idx] = smem_l[lane];
    }

    float *o_smem = reinterpret_cast<float *>(k_smem);
    const int64_t po_sp_base = (static_cast<int64_t>(t) * num_splits + sp) * local_heads;

    if (r_lo < local_heads) {
        float *s_lo = o_smem + group_id * kHeadDim + warp_d_base;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int c = nt * 8 + 2 * tid_in_grp;
            *reinterpret_cast<float2 *>(s_lo + c) = make_float2(o_acc[nt][0], o_acc[nt][1]);
        }
    }
    __syncthreads();
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int r = warp * 2 + step;
        if (r < valid_heads_in_blk) {
            const float4 *src4 = reinterpret_cast<const float4 *>(o_smem + r * kHeadDim);
            float4 *dst4 =
                reinterpret_cast<float4 *>(partial_o + (po_sp_base + h0 + r) * kHeadDim);
            dst4[lane] = src4[lane];
            dst4[lane + 32] = src4[lane + 32];
            dst4[lane + 64] = src4[lane + 64];
            dst4[lane + 96] = src4[lane + 96];
        }
    }
    __syncthreads();

    if (valid_heads_in_blk > 8) {
        if (r_hi < local_heads) {
            float *s_hi = o_smem + group_id * kHeadDim + warp_d_base;
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                int c = nt * 8 + 2 * tid_in_grp;
                *reinterpret_cast<float2 *>(s_hi + c) = make_float2(o_acc[nt][2], o_acc[nt][3]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int step = 0; step < 2; ++step) {
            const int r = warp * 2 + step;
            if ((r + 8) < valid_heads_in_blk) {
                const float4 *src4 = reinterpret_cast<const float4 *>(o_smem + r * kHeadDim);
                float4 *dst4 =
                    reinterpret_cast<float4 *>(partial_o + (po_sp_base + h0 + 8 + r) * kHeadDim);
                dst4[lane] = src4[lane];
                dst4[lane + 32] = src4[lane + 32];
                dst4[lane + 64] = src4[lane + 64];
                dst4[lane + 96] = src4[lane + 96];
            }
        }
    }
}

// 1-split 32-head TILE_K=32 prefill kernel (8 warps = 256 threads, 2 CTAs/SM = 512 threads/SM):
// - Shares every dequantized KV tile across all 32 Q heads (2x fewer KV reads & FP8 dequants!).
// - TILE_K=32 halves total tiles, softmaxes, O-rescales, and CTA barriers (`20` tiles vs `40`).
// - Conflict-free XOR-swizzled `smem_scores[2][4][16][32]` overlays `smem_p` in-place via
//   `__syncwarp()`, keeping total smem = 50,080 B (48.9 KiB <= 49 KiB -> 2 CTAs/SM on SM121!).
constexpr int kPrefill32hDynSmemBytes = kMlaPrefillTileK * kSmemStride * sizeof(uint16_t); // 33,280 B

template <bool kFuseInvRope, bool kMultiSplit = false, bool kPrefetchKv = true>
__global__ void __launch_bounds__(kMlaPrefillThreads, 2) sparse_mla_prefill_32h_kernel(
    const __nv_bfloat16 *__restrict__ q,
    const uint8_t *__restrict__ swa_kv_cache,
    const int32_t *__restrict__ swa_indices,
    const int32_t *__restrict__ swa_lens,
    const uint8_t *__restrict__ cmp_kv_cache,
    const int32_t *__restrict__ cmp_indices,
    const int32_t *__restrict__ cmp_dense_lens,
    const int32_t *__restrict__ cmp_block_tbl,
    const int32_t *__restrict__ token_to_req,
    const float *__restrict__ attn_sink,
    float *__restrict__ partial_m,
    float *__restrict__ partial_l,
    float *__restrict__ partial_o,
    __nv_bfloat16 *__restrict__ direct_out,
    int32_t num_tokens,
    int32_t local_heads,
    int32_t num_splits,
    int32_t swa_stride,
    int32_t swa_page_tokens,
    int64_t swa_page_stride,
    int32_t cmp_stride,
    int32_t cmp_bt_stride,
    int32_t cmp_page_tokens,
    int64_t cmp_page_stride,
    int32_t cmp_indices_are_global,
    float bmm1_scale,
    const int64_t *__restrict__ positions,
    int32_t heads_per_group,
    int32_t group_major,
    RopeFreqs freqs) {
    const int t = blockIdx.x;
    const int hb = blockIdx.y;
    const int sp = kMultiSplit ? static_cast<int>(blockIdx.z) : 0;
    const int sp_stride = kMultiSplit ? num_splits : 1;
    if (t >= num_tokens) return;

    const int h0 = hb * kMlaPrefillHeads;
    const int valid_heads_in_cta = min(kMlaPrefillHeads, local_heads - h0);
    if (valid_heads_in_cta <= 0) return;

    const int warp = threadIdx.x >> 5;       // 0..7
    const int lane = threadIdx.x & 31;       // 0..31
    const int hb_local = warp >> 2;          // 0 -> heads h0..h0+15, 1 -> heads h0+16..h0+31
    const int sub_warp = warp & 3;           // 0..3 -> 128 dims/warp
    const int group_id = lane >> 2;
    const int tid_in_grp = lane & 3;
    const int warp_d_base = sub_warp * 128;
    const int valid_heads_in_sub =
        min(kMlaHeadsPerBlock, max(0, valid_heads_in_cta - hb_local * kMlaHeadsPerBlock));
    const float bmm1_scale_log2 = bmm1_scale * kLog2E;

    extern __shared__ uint4 k_smem_raw[];
    auto k_smem = reinterpret_cast<uint16_t (*)[kSmemStride]>(k_smem_raw);
    __shared__ alignas(16) float smem_scores[2][4][kMlaHeadsPerBlock][kMlaPrefillTileK];
    static_assert(
        3 * kMlaHeadsPerBlock * kMlaPrefillTileK * sizeof(float) >= 4096 + 128 + 128,
        "smem_scores dead tail must hold 8-warp cp.async KV stage + scales + next_slots");
    __shared__ float smem_m[2][kMlaHeadsPerBlock];
    __shared__ float smem_l[2][kMlaHeadsPerBlock];
    __shared__ float smem_alpha[2][kMlaHeadsPerBlock];
    __shared__ uint8_t tile_valid[kMlaPrefillTileK];

    // Load all 32 Q heads into k_smem[0..31] in one parallel pass (4 rows/warp).
    const __nv_bfloat16 *q_tok = q + static_cast<int64_t>(t) * local_heads * kHeadDim;
    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int r32 = warp * 4 + step;
        uint4 *dst4 = reinterpret_cast<uint4 *>(&k_smem[r32][0]);
        if (r32 < valid_heads_in_cta) {
            const uint4 *src4 =
                reinterpret_cast<const uint4 *>(q_tok + static_cast<int64_t>(h0 + r32) * kHeadDim);
            dst4[lane] = src4[lane];
            dst4[lane + 32] = src4[lane + 32];
        } else {
            dst4[lane] = make_uint4(0u, 0u, 0u, 0u);
            dst4[lane + 32] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    if (threadIdx.x < kMlaPrefillHeads) {
        const int b = threadIdx.x >> 4;
        const int r = threadIdx.x & 15;
        smem_m[b][r] = -INFINITY;
        smem_l[b][r] = 0.0f;
        smem_alpha[b][r] = 1.0f;
    }
    __syncthreads();

    uint32_t q_frag[8][4];
    const int ld_q_row = hb_local * 16 + (lane & 15);
    const int ld_q_col_off = (lane >> 4) << 3;
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        ldmatrix_x4(
            q_frag[kt][0], q_frag[kt][1], q_frag[kt][2], q_frag[kt][3],
            &k_smem[ld_q_row][warp_d_base + kt * 16 + ld_q_col_off]);
    }
    __syncthreads(); // mandatory stage-release fence before k_smem is filled with KV tiles!

    float o_acc[16][4];
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        o_acc[nt][0] = 0.f;
        o_acc[nt][1] = 0.f;
        o_acc[nt][2] = 0.f;
        o_acc[nt][3] = 0.f;
    }

    // Unified 2-phase tile walk (phase 0 = SWA keys, phase 1 = compressed sparse top-k keys)
    // so `mla_process_tile_mma_tk32` is instantiated once (smaller I-cache, 0 register spills).
    const int swa_len = (swa_lens != nullptr) ? max(0, min(swa_lens[t], swa_stride)) : 0;
    const int swa_tiles = (swa_len + kMlaPrefillTileK - 1) / kMlaPrefillTileK;
    const int32_t *swa_row = swa_indices + static_cast<int64_t>(t) * swa_stride;

    const bool is_sparse_cmp = (cmp_kv_cache != nullptr && cmp_indices != nullptr && cmp_stride > 0);
    const bool is_dense_cmp = (cmp_kv_cache != nullptr && cmp_indices == nullptr && cmp_dense_lens != nullptr);
    const bool has_cmp = is_sparse_cmp || is_dense_cmp;
    const int vis_len = is_dense_cmp ? max(0, cmp_dense_lens[t]) : cmp_stride;
    const int cmp_len = (is_dense_cmp && cmp_stride > 0) ? min(vis_len, cmp_stride) : vis_len;
    const int cmp_tiles = has_cmp ? ((cmp_len + kMlaPrefillTileK - 1) / kMlaPrefillTileK) : 0;
    const int32_t *cmp_row = is_sparse_cmp ? (cmp_indices + static_cast<int64_t>(t) * cmp_stride) : nullptr;
    const int req = (has_cmp && !cmp_indices_are_global && token_to_req != nullptr) ? token_to_req[t] : 0;
    const int32_t *bt_row =
        (has_cmp && !cmp_indices_are_global && cmp_block_tbl != nullptr)
            ? (cmp_block_tbl + static_cast<int64_t>(req) * cmp_bt_stride)
            : nullptr;

    if constexpr (kPrefetchKv) {
        auto advance_valid_tile = [&](int &ph, int &tl) -> bool {
            while (ph < 2) {
                const int nt = (ph == 0) ? swa_tiles : cmp_tiles;
                if (tl >= nt) {
                    ++ph;
                    tl = sp;
                    continue;
                }
                if (ph == 1 && is_sparse_cmp) {
                    const int probe_j = tl * kMlaPrefillTileK + lane;
                    const bool lane_valid = (probe_j < cmp_len) && (cmp_row[probe_j] >= 0);
                    if (__ballot_sync(0xffffffffu, lane_valid) == 0u) {
                        tl += sp_stride;
                        continue;
                    }
                }
                return true;
            }
            return false;
        };

        auto resolve_tile_slots = [&](int ph, int tl, int32_t out_slots[4]) {
            const int base_j = tl * kMlaPrefillTileK + warp * 4;
            if (ph == 0) {
                #pragma unroll
                for (int step = 0; step < 4; ++step) {
                    const int j = base_j + step;
                    out_slots[step] = (j < swa_len) ? swa_row[j] : -1;
                }
            } else {
                #pragma unroll
                for (int step = 0; step < 4; ++step) {
                    const int j = base_j + step;
                    int32_t slot = -1;
                    if (j < cmp_len) {
                        const int32_t idx = is_sparse_cmp ? cmp_row[j] : j;
                        if (idx >= 0) {
                            if (cmp_indices_are_global || bt_row == nullptr) {
                                slot = idx;
                            } else {
                                int32_t pg, rw;
                                decompose_slot(idx, cmp_page_tokens, pg, rw);
                                slot = compose_slot(bt_row[pg], rw, cmp_page_tokens);
                            }
                        }
                    }
                    out_slots[step] = slot;
                }
            }
        };

        int cur_phase = 0;
        int cur_tile = sp;
        if (advance_valid_tile(cur_phase, cur_tile)) {
            int32_t cur_slots[4];
            resolve_tile_slots(cur_phase, cur_tile, cur_slots);
            const uint8_t *kv_cache = (cur_phase == 0) ? swa_kv_cache : cmp_kv_cache;
            const int32_t page_tokens = (cur_phase == 0) ? swa_page_tokens : cmp_page_tokens;
            const int64_t page_stride = (cur_phase == 0) ? swa_page_stride : cmp_page_stride;
            stage_kv_tile_528b_bf16_8w_tk32(
                kv_cache, cur_slots, page_tokens, page_stride, warp, lane, k_smem, tile_valid);
            __syncthreads();

            uint8_t *pref_buf0 = reinterpret_cast<uint8_t *>(&smem_scores[0][1][0][0]);
            uint8_t *pref_buf1 = reinterpret_cast<uint8_t *>(&smem_scores[1][1][0][0]);

            #pragma unroll 1
            for (;;) {
                // Exit barrier stays full-CTA (`false`) when `kPrefetchKv` is active because
                // `prefetch_kv_tile_528b_cpasync_8w_tk32` writes BOTH `pref_buf0` and `pref_buf1`
                // (aliasing `smem_scores[0..1][1..3]`) from all 8 warps immediately after softmax.
                mla_bmm1_and_softmax_tk32<false>(
                    q_frag, k_smem, tile_valid, bmm1_scale_log2, sub_warp, lane,
                    valid_heads_in_sub, hb_local, smem_scores[hb_local],
                    smem_m[hb_local], smem_l[hb_local], smem_alpha[hb_local]);

                int next_phase = cur_phase;
                int next_tile = cur_tile + sp_stride;
                const bool has_next = advance_valid_tile(next_phase, next_tile);

                if (has_next) {
                    int32_t next_slots[4];
                    resolve_tile_slots(next_phase, next_tile, next_slots);
                    const uint8_t *next_cache = (next_phase == 0) ? swa_kv_cache : cmp_kv_cache;
                    const int32_t next_pt = (next_phase == 0) ? swa_page_tokens : cmp_page_tokens;
                    const int64_t next_ps = (next_phase == 0) ? swa_page_stride : cmp_page_stride;
                    prefetch_kv_tile_528b_cpasync_8w_tk32(
                        next_cache, next_slots, next_pt, next_ps, warp, lane,
                        pref_buf0, pref_buf1);
                }

                mla_bmm2_tk32(
                    k_smem, sub_warp, lane,
                    smem_scores[hb_local], smem_alpha[hb_local], o_acc);
                if (has_next) {
                    cp_async_wait_group0();
                }
                __syncthreads(); // mandatory stage-release fence before k_smem refill or epilogue!

                if (!has_next) break;
                cur_phase = next_phase;
                cur_tile = next_tile;

                const uint8_t *next_cache = (cur_phase == 0) ? swa_kv_cache : cmp_kv_cache;
                const int32_t next_pt = (cur_phase == 0) ? swa_page_tokens : cmp_page_tokens;
                const int64_t next_ps = (cur_phase == 0) ? swa_page_stride : cmp_page_stride;
                commit_kv_tile_528b_cpasync_bf16_8w_tk32(
                    next_cache, next_pt, next_ps, warp, lane,
                    pref_buf0, pref_buf1, k_smem, tile_valid);
                __syncthreads();
            }
        }
    } else {
        #pragma unroll 1
        for (int phase = 0; phase < 2; ++phase) {
            const int num_tiles = (phase == 0) ? swa_tiles : cmp_tiles;
            const uint8_t *kv_cache = (phase == 0) ? swa_kv_cache : cmp_kv_cache;
            const int32_t page_tokens = (phase == 0) ? swa_page_tokens : cmp_page_tokens;
            const int64_t page_stride = (phase == 0) ? swa_page_stride : cmp_page_stride;

            for (int tile = sp; tile < num_tiles; tile += sp_stride) {
                const int tile_j0 = tile * kMlaPrefillTileK;
                if (phase == 1 && is_sparse_cmp) {
                    const int probe_j = tile_j0 + lane;
                    const bool lane_valid = (probe_j < cmp_len) && (cmp_row[probe_j] >= 0);
                    if (__ballot_sync(0xffffffffu, lane_valid) == 0u) {
                        continue;
                    }
                }

                int32_t my_slots[4];
                const int base_j = tile_j0 + warp * 4;
                if (phase == 0) {
                    #pragma unroll
                    for (int step = 0; step < 4; ++step) {
                        const int j = base_j + step;
                        my_slots[step] = (j < swa_len) ? swa_row[j] : -1;
                    }
                } else {
                    #pragma unroll
                    for (int step = 0; step < 4; ++step) {
                        const int j = base_j + step;
                        int32_t slot = -1;
                        if (j < cmp_len) {
                            int32_t idx = is_sparse_cmp ? cmp_row[j] : j;
                            if (idx >= 0) {
                                if (cmp_indices_are_global || bt_row == nullptr) {
                                    slot = idx;
                                } else {
                                    int32_t pg, rw;
                                    decompose_slot(idx, cmp_page_tokens, pg, rw);
                                    slot = compose_slot(bt_row[pg], rw, cmp_page_tokens);
                                }
                            }
                        }
                        my_slots[step] = slot;
                    }
                }

                stage_kv_tile_528b_bf16_8w_tk32(
                    kv_cache, my_slots, page_tokens, page_stride, warp, lane, k_smem, tile_valid);
                __syncthreads();

                mla_process_tile_mma_tk32(
                    q_frag, k_smem, tile_valid, bmm1_scale_log2, sub_warp, lane,
                    valid_heads_in_sub, hb_local, smem_scores[hb_local],
                    smem_m[hb_local], smem_l[hb_local], smem_alpha[hb_local], o_acc);
                __syncthreads(); // mandatory stage-release fence before next k_smem refill!
            }
        }
    }

    if constexpr (kMultiSplit) {
        if (threadIdx.x < valid_heads_in_cta) {
            const int b = threadIdx.x >> 4;
            const int ri = threadIdx.x & 15;
            const int64_t ml_idx =
                (static_cast<int64_t>(t) * local_heads + (h0 + threadIdx.x)) * num_splits + sp;
            partial_m[ml_idx] = smem_m[b][ri];
            partial_l[ml_idx] = smem_l[b][ri];
        }
        float *o_smem = reinterpret_cast<float *>(k_smem); // 8,320 floats >= 16 x 512 FP32 rows!
        #pragma unroll
        for (int hb_out = 0; hb_out < 2; ++hb_out) {
            const int out_valid =
                min(kMlaHeadsPerBlock, max(0, valid_heads_in_cta - hb_out * kMlaHeadsPerBlock));
            if (out_valid <= 0) break;
            if (hb_local == hb_out) {
                if (group_id < out_valid) {
                    float *s_lo = o_smem + group_id * kHeadDim + warp_d_base;
                    #pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        const int c = nt * 8 + 2 * tid_in_grp;
                        *reinterpret_cast<float2 *>(s_lo + c) =
                            make_float2(o_acc[nt][0], o_acc[nt][1]);
                    }
                }
                if (group_id + 8 < out_valid) {
                    float *s_hi = o_smem + (group_id + 8) * kHeadDim + warp_d_base;
                    #pragma unroll
                    for (int nt = 0; nt < 16; ++nt) {
                        const int c = nt * 8 + 2 * tid_in_grp;
                        *reinterpret_cast<float2 *>(s_hi + c) =
                            make_float2(o_acc[nt][2], o_acc[nt][3]);
                    }
                }
            }
            __syncthreads();
            #pragma unroll
            for (int step = 0; step < 2; ++step) {
                const int r16 = warp * 2 + step;
                if (r16 < out_valid) {
                    const int hh = h0 + hb_out * kMlaHeadsPerBlock + r16;
                    const int64_t po_slot =
                        (static_cast<int64_t>(t) * num_splits + sp) * local_heads + hh;
                    const float4 *src4 = reinterpret_cast<const float4 *>(o_smem + r16 * kHeadDim);
                    float4 *dst4 = reinterpret_cast<float4 *>(partial_o + po_slot * kHeadDim);
                    dst4[lane] = src4[lane];
                    dst4[lane + 32] = src4[lane + 32];
                    dst4[lane + 64] = src4[lane + 64];
                    dst4[lane + 96] = src4[lane + 96];
                }
            }
            __syncthreads();
        }
        return;
    }

    float *smem_c = &smem_scores[0][0][0][0];
    float *smem_s = smem_c + kHalfRope;
    if constexpr (kFuseInvRope) {
        if (threadIdx.x < kHalfRope) {
            rope_cos_sin(positions[t], threadIdx.x, freqs, smem_c[threadIdx.x], smem_s[threadIdx.x]);
        }
        __syncthreads();
    }

    auto compute_inv_denom = [&](int head_local, int head_global) -> float {
        float m_i = smem_m[hb_local][head_local];
        float l_i = smem_l[hb_local][head_local];
        float sink_v = (attn_sink != nullptr) ? (attn_sink[head_global] * kLog2E) : -INFINITY;
        float m_final = fmaxf(m_i, sink_v);
        if (m_final == -INFINITY) return 0.0f;
        float scale_acc = (m_i == -INFINITY) ? 0.0f : exp2f(m_i - m_final);
        float denom = l_i * scale_acc + ((sink_v == -INFINITY) ? 0.0f : exp2f(sink_v - m_final));
        return (denom > 0.0f) ? (scale_acc / denom) : 0.0f;
    };

    // Pack all 32 heads into k_smem[0..31] in parallel, then stream out via coalesced uint4.
    const int h_sub0 = h0 + hb_local * kMlaHeadsPerBlock;
    const int r_lo = h_sub0 + group_id;
    const int r_hi = h_sub0 + group_id + 8;

    if (r_lo < local_heads) {
        float inv_d = compute_inv_denom(group_id, r_lo);
        uint16_t *dst_lo = &k_smem[hb_local * 16 + group_id][warp_d_base];
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int c = nt * 8 + 2 * tid_in_grp;
            float v0 = o_acc[nt][0] * inv_d;
            float v1 = o_acc[nt][1] * inv_d;
            if constexpr (kFuseInvRope) {
                if (sub_warp == 3 && nt >= 8) {
                    const int pair_idx = (c - 64) >> 1;
                    const float rc = smem_c[pair_idx];
                    const float rs = smem_s[pair_idx];
                    const float r0 = v0 * rc + v1 * rs;
                    const float r1 = v1 * rc - v0 * rs;
                    v0 = r0;
                    v1 = r1;
                }
            }
            *reinterpret_cast<uint32_t *>(dst_lo + c) = pack_two_bf16_f32(v0, v1);
        }
    }
    if (r_hi < local_heads) {
        float inv_d = compute_inv_denom(group_id + 8, r_hi);
        uint16_t *dst_hi = &k_smem[hb_local * 16 + group_id + 8][warp_d_base];
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            int c = nt * 8 + 2 * tid_in_grp;
            float v0 = o_acc[nt][2] * inv_d;
            float v1 = o_acc[nt][3] * inv_d;
            if constexpr (kFuseInvRope) {
                if (sub_warp == 3 && nt >= 8) {
                    const int pair_idx = (c - 64) >> 1;
                    const float rc = smem_c[pair_idx];
                    const float rs = smem_s[pair_idx];
                    const float r0 = v0 * rc + v1 * rs;
                    const float r1 = v1 * rc - v0 * rs;
                    v0 = r0;
                    v1 = r1;
                }
            }
            *reinterpret_cast<uint32_t *>(dst_hi + c) = pack_two_bf16_f32(v0, v1);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int step = 0; step < 4; ++step) {
        const int r32 = warp * 4 + step;
        if (r32 < valid_heads_in_cta) {
            const uint4 *src4 = reinterpret_cast<const uint4 *>(&k_smem[r32][0]);
            uint4 *dst4 = reinterpret_cast<uint4 *>(
                direct_out + mla_out_head_offset(
                                 t, h0 + r32, num_tokens, local_heads, heads_per_group,
                                 kFuseInvRope ? group_major : 0));
            dst4[lane] = src4[lane];
            dst4[lane + 32] = src4[lane + 32];
        }
    }
}

// Phase 2: vectorized deterministic split-order merge (sp = 0..num_splits-1) + FP32 attn_sink
// (+ optional fused inverse GPT-J/YaRN RoPE & group-major output) -> BF16.
// When `kFuseInvRope == true`, launches 512 threads = `kMergeHeadsPerCta = 4` heads IN PARALLEL
// per CTA (48 CTAs @ T=6, 192 CTAs @ T=24 on GB10) so `positions[t]` and FP64 `rope_cos_sin`
// are computed ONCE into SMEM and reused across all 4 parallel heads with full latency hiding!
constexpr int kMergeHeadsPerCta = 4;

template <bool kFuseInvRope>
__global__ void sparse_mla_merge_kernel(
    const float *partial_m,
    const float *partial_l,
    const float *partial_o,
    const float *attn_sink,
    __nv_bfloat16 *out_o,
    int32_t num_tokens,
    int32_t local_heads,
    int32_t num_splits,
    const int64_t *__restrict__ positions,
    int32_t heads_per_group,
    int32_t group_major,
    RopeFreqs freqs) {
    const int t = blockIdx.x;
    if (t >= num_tokens) return;

    const int tid = threadIdx.x;
    __shared__ float smem_c[kHalfRope];
    __shared__ float smem_s[kHalfRope];
    if constexpr (kFuseInvRope) {
        if (tid < kHalfRope) {
            rope_cos_sin(positions[t], tid, freqs, smem_c[tid], smem_s[tid]);
        }
        __syncthreads();
    }

    const int h = kFuseInvRope ? (static_cast<int>(blockIdx.y) * kMergeHeadsPerCta + (tid >> 7))
                               : static_cast<int>(blockIdx.y);
    if (h >= local_heads) return;

    const int d_base = (tid & 127) * 4;
    const int64_t ml_base = (static_cast<int64_t>(t) * local_heads + h) * num_splits;
    const float sink_v = (attn_sink != nullptr) ? (attn_sink[h] * kLog2E) : -INFINITY;

    float m_max = sink_v;
    for (int sp = 0; sp < num_splits; ++sp) {
        m_max = fmaxf(m_max, partial_m[ml_base + sp]);
    }

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float l_sum = (m_max > -INFINITY && sink_v > -INFINITY) ? exp2f(sink_v - m_max) : 0.0f;

    const int64_t po_t_base = static_cast<int64_t>(t) * num_splits * local_heads;
    for (int sp = 0; sp < num_splits; ++sp) {
        float m_sp = partial_m[ml_base + sp];
        if (m_sp == -INFINITY) continue;
        float a = exp2f(m_sp - m_max);
        l_sum += partial_l[ml_base + sp] * a;
        const int64_t po_slot = po_t_base + static_cast<int64_t>(sp) * local_heads + h;
        float4 val = *reinterpret_cast<const float4 *>(partial_o + po_slot * kHeadDim + d_base);
        acc0 += val.x * a;
        acc1 += val.y * a;
        acc2 += val.z * a;
        acc3 += val.w * a;
    }

    float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    float v0 = acc0 * inv_l;
    float v1 = acc1 * inv_l;
    float v2 = acc2 * inv_l;
    float v3 = acc3 * inv_l;
    if constexpr (kFuseInvRope) {
        if (d_base >= kNopeDim) {
            const int p0 = (d_base - kNopeDim) >> 1;
            const float c0 = smem_c[p0];
            const float s0 = smem_s[p0];
            const float c1 = smem_c[p0 + 1];
            const float s1 = smem_s[p0 + 1];
            const float r0 = v0 * c0 + v1 * s0;
            const float r1 = v1 * c0 - v0 * s0;
            const float r2 = v2 * c1 + v3 * s1;
            const float r3 = v3 * c1 - v2 * s1;
            v0 = r0;
            v1 = r1;
            v2 = r2;
            v3 = r3;
        }
    }
    uint32_t *out_u32 = reinterpret_cast<uint32_t *>(
        out_o +
        mla_out_head_offset(
            t, h, num_tokens, local_heads, heads_per_group, kFuseInvRope ? group_major : 0) +
        d_base);
    out_u32[0] = pack_two_bf16_f32(v0, v1);
    out_u32[1] = pack_two_bf16_f32(v2, v3);
}

} // namespace

extern "C" {

static bool g_prefill_32h_smem_configured = false;

int dsv4_attn_init_kernels(void) {
    if (g_prefill_32h_smem_configured) return 0;
    cudaError_t err = cudaFuncSetAttribute(
        sparse_mla_prefill_32h_kernel<false, false, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kPrefill32hDynSmemBytes);
    if (err != cudaSuccess) return (int)err;
    err = cudaFuncSetAttribute(
        sparse_mla_prefill_32h_kernel<true, false, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kPrefill32hDynSmemBytes);
    if (err != cudaSuccess) return (int)err;
    err = cudaFuncSetAttribute(
        sparse_mla_prefill_32h_kernel<false, true, true>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kPrefill32hDynSmemBytes);
    if (err != cudaSuccess) return (int)err;
    err = cudaFuncSetAttribute(
        sparse_mla_prefill_32h_kernel<false, true, false>,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        kPrefill32hDynSmemBytes);
    if (err == cudaSuccess) {
        g_prefill_32h_smem_configured = true;
    }
    return (int)err;
}

static int launch_sparse_mla_impl(
    uint64_t q,
    uint64_t swa_kv_cache,
    uint64_t swa_indices,
    uint64_t swa_lens,
    uint64_t cmp_kv_cache,
    uint64_t cmp_indices,
    uint64_t cmp_dense_lens,
    uint64_t cmp_block_tbl,
    uint64_t token_to_req,
    uint64_t attn_sink,
    uint64_t partial_m,
    uint64_t partial_l,
    uint64_t partial_o,
    uint64_t out_o,
    int32_t num_tokens,
    int32_t local_heads,
    int32_t num_splits,
    int32_t swa_stride,
    int32_t swa_page_tokens,
    int64_t swa_page_stride,
    int32_t cmp_stride,
    int32_t cmp_bt_stride,
    int32_t cmp_page_tokens,
    int64_t cmp_page_stride,
    int32_t cmp_indices_are_global,
    float bmm1_scale,
    bool fuse_inv_rope,
    uint64_t positions_ptr,
    int32_t heads_per_group,
    int32_t group_major,
    const double *inv_freq_32,
    int32_t multi_split_32h_min_tokens,
    bool prefetch_kv,
    uint64_t stream_raw) {
    if (num_tokens <= 0 || local_heads <= 0) return 0;
    if (num_splits < 1) num_splits = 1;
    RopeFreqs freqs{};
    if (fuse_inv_rope && inv_freq_32 != nullptr) {
        for (int i = 0; i < kHalfRope; ++i) {
            freqs.inv_freq[i] = inv_freq_32[i];
        }
    }
    const int64_t *positions = reinterpret_cast<const int64_t *>(positions_ptr);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_raw);
    const uint32_t part_head_blocks =
        static_cast<uint32_t>((local_heads + kMlaHeadsPerBlock - 1) / kMlaHeadsPerBlock);

    if (num_splits == 1) {
        if (local_heads > kMlaHeadsPerBlock && num_tokens >= 24) {
            if (!g_prefill_32h_smem_configured) {
                int init_err = dsv4_attn_init_kernels();
                if (init_err != 0) return init_err;
            }
            const uint32_t head_blocks_32 =
                static_cast<uint32_t>((local_heads + kMlaPrefillHeads - 1) / kMlaPrefillHeads);
            dim3 grid(static_cast<uint32_t>(num_tokens), head_blocks_32, 1);
            if (fuse_inv_rope) {
                sparse_mla_prefill_32h_kernel<true, false, false>
                    <<<grid, kMlaPrefillThreads, kPrefill32hDynSmemBytes, stream>>>(
                        reinterpret_cast<const __nv_bfloat16 *>(q),
                        reinterpret_cast<const uint8_t *>(swa_kv_cache),
                        reinterpret_cast<const int32_t *>(swa_indices),
                        reinterpret_cast<const int32_t *>(swa_lens),
                        reinterpret_cast<const uint8_t *>(cmp_kv_cache),
                        reinterpret_cast<const int32_t *>(cmp_indices),
                        reinterpret_cast<const int32_t *>(cmp_dense_lens),
                        reinterpret_cast<const int32_t *>(cmp_block_tbl),
                        reinterpret_cast<const int32_t *>(token_to_req),
                        reinterpret_cast<const float *>(attn_sink),
                        nullptr, nullptr, nullptr,
                        reinterpret_cast<__nv_bfloat16 *>(out_o),
                        num_tokens, local_heads, 1,
                        swa_stride, swa_page_tokens, swa_page_stride,
                        cmp_stride, cmp_bt_stride, cmp_page_tokens, cmp_page_stride,
                        cmp_indices_are_global, bmm1_scale,
                        positions, heads_per_group, group_major, freqs);
            } else {
                sparse_mla_prefill_32h_kernel<false, false, false>
                    <<<grid, kMlaPrefillThreads, kPrefill32hDynSmemBytes, stream>>>(
                        reinterpret_cast<const __nv_bfloat16 *>(q),
                        reinterpret_cast<const uint8_t *>(swa_kv_cache),
                        reinterpret_cast<const int32_t *>(swa_indices),
                        reinterpret_cast<const int32_t *>(swa_lens),
                        reinterpret_cast<const uint8_t *>(cmp_kv_cache),
                        reinterpret_cast<const int32_t *>(cmp_indices),
                        reinterpret_cast<const int32_t *>(cmp_dense_lens),
                        reinterpret_cast<const int32_t *>(cmp_block_tbl),
                        reinterpret_cast<const int32_t *>(token_to_req),
                        reinterpret_cast<const float *>(attn_sink),
                        nullptr, nullptr, nullptr,
                        reinterpret_cast<__nv_bfloat16 *>(out_o),
                        num_tokens, local_heads, 1,
                        swa_stride, swa_page_tokens, swa_page_stride,
                        cmp_stride, cmp_bt_stride, cmp_page_tokens, cmp_page_stride,
                        cmp_indices_are_global, bmm1_scale,
                        nullptr, 0, 0, freqs);
            }
            return (int)cudaGetLastError();
        }
        dim3 grid(static_cast<uint32_t>(num_tokens), part_head_blocks, 1);
        if (fuse_inv_rope) {
            sparse_mla_part_kernel<true><<<grid, kMlaThreads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16 *>(q),
                reinterpret_cast<const uint8_t *>(swa_kv_cache),
                reinterpret_cast<const int32_t *>(swa_indices),
                reinterpret_cast<const int32_t *>(swa_lens),
                reinterpret_cast<const uint8_t *>(cmp_kv_cache),
                reinterpret_cast<const int32_t *>(cmp_indices),
                reinterpret_cast<const int32_t *>(cmp_dense_lens),
                reinterpret_cast<const int32_t *>(cmp_block_tbl),
                reinterpret_cast<const int32_t *>(token_to_req),
                reinterpret_cast<const float *>(attn_sink),
                nullptr, nullptr, nullptr,
                reinterpret_cast<__nv_bfloat16 *>(out_o),
                num_tokens, local_heads, 1,
                swa_stride, swa_page_tokens, swa_page_stride,
                cmp_stride, cmp_bt_stride, cmp_page_tokens, cmp_page_stride,
                cmp_indices_are_global, bmm1_scale,
                positions, heads_per_group, group_major, freqs);
        } else {
            sparse_mla_part_kernel<false><<<grid, kMlaThreads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16 *>(q),
                reinterpret_cast<const uint8_t *>(swa_kv_cache),
                reinterpret_cast<const int32_t *>(swa_indices),
                reinterpret_cast<const int32_t *>(swa_lens),
                reinterpret_cast<const uint8_t *>(cmp_kv_cache),
                reinterpret_cast<const int32_t *>(cmp_indices),
                reinterpret_cast<const int32_t *>(cmp_dense_lens),
                reinterpret_cast<const int32_t *>(cmp_block_tbl),
                reinterpret_cast<const int32_t *>(token_to_req),
                reinterpret_cast<const float *>(attn_sink),
                nullptr, nullptr, nullptr,
                reinterpret_cast<__nv_bfloat16 *>(out_o),
                num_tokens, local_heads, 1,
                swa_stride, swa_page_tokens, swa_page_stride,
                cmp_stride, cmp_bt_stride, cmp_page_tokens, cmp_page_stride,
                cmp_indices_are_global, bmm1_scale,
                nullptr, 0, 0, freqs);
        }
        return (int)cudaGetLastError();
    }

    // Multi-split `32h, TILE_K=32` (2 CTAs/SM, 2x fewer KV dequants & softmax barriers, overlapped
    // cp.async + L1 KV prefetch) activates unconditionally for `T >= 6` (B=1..8 verify) with
    // prefetch gated strictly to decode/verify (`T <= 32`) so `2K+` L2-hot prefill stays on the
    // zero-overhead 1-split `kPrefetchKv=false` kernel (0 B stack, 0/0 spills across all entries).
    if (local_heads > kMlaHeadsPerBlock && num_tokens >= multi_split_32h_min_tokens) {
        if (!g_prefill_32h_smem_configured) {
            int init_err = dsv4_attn_init_kernels();
            if (init_err != 0) return init_err;
        }
        const uint32_t head_blocks_32 =
            static_cast<uint32_t>((local_heads + kMlaPrefillHeads - 1) / kMlaPrefillHeads);
        dim3 part_grid_32(
            static_cast<uint32_t>(num_tokens), head_blocks_32, static_cast<uint32_t>(num_splits));
        if (prefetch_kv && num_tokens <= 32) {
            sparse_mla_prefill_32h_kernel<false, true, true>
                <<<part_grid_32, kMlaPrefillThreads, kPrefill32hDynSmemBytes, stream>>>(
                    reinterpret_cast<const __nv_bfloat16 *>(q),
                    reinterpret_cast<const uint8_t *>(swa_kv_cache),
                    reinterpret_cast<const int32_t *>(swa_indices),
                    reinterpret_cast<const int32_t *>(swa_lens),
                    reinterpret_cast<const uint8_t *>(cmp_kv_cache),
                    reinterpret_cast<const int32_t *>(cmp_indices),
                    reinterpret_cast<const int32_t *>(cmp_dense_lens),
                    reinterpret_cast<const int32_t *>(cmp_block_tbl),
                    reinterpret_cast<const int32_t *>(token_to_req),
                    nullptr,
                    reinterpret_cast<float *>(partial_m),
                    reinterpret_cast<float *>(partial_l),
                    reinterpret_cast<float *>(partial_o),
                    nullptr,
                    num_tokens, local_heads, num_splits,
                    swa_stride, swa_page_tokens, swa_page_stride,
                    cmp_stride, cmp_bt_stride, cmp_page_tokens, cmp_page_stride,
                    cmp_indices_are_global, bmm1_scale,
                    nullptr, 0, 0, freqs);
        } else {
            sparse_mla_prefill_32h_kernel<false, true, false>
                <<<part_grid_32, kMlaPrefillThreads, kPrefill32hDynSmemBytes, stream>>>(
                    reinterpret_cast<const __nv_bfloat16 *>(q),
                    reinterpret_cast<const uint8_t *>(swa_kv_cache),
                    reinterpret_cast<const int32_t *>(swa_indices),
                    reinterpret_cast<const int32_t *>(swa_lens),
                    reinterpret_cast<const uint8_t *>(cmp_kv_cache),
                    reinterpret_cast<const int32_t *>(cmp_indices),
                    reinterpret_cast<const int32_t *>(cmp_dense_lens),
                    reinterpret_cast<const int32_t *>(cmp_block_tbl),
                    reinterpret_cast<const int32_t *>(token_to_req),
                    nullptr,
                    reinterpret_cast<float *>(partial_m),
                    reinterpret_cast<float *>(partial_l),
                    reinterpret_cast<float *>(partial_o),
                    nullptr,
                    num_tokens, local_heads, num_splits,
                    swa_stride, swa_page_tokens, swa_page_stride,
                    cmp_stride, cmp_bt_stride, cmp_page_tokens, cmp_page_stride,
                    cmp_indices_are_global, bmm1_scale,
                    nullptr, 0, 0, freqs);
        }
    } else {
        dim3 part_grid(
            static_cast<uint32_t>(num_tokens), part_head_blocks, static_cast<uint32_t>(num_splits));
        sparse_mla_part_kernel<false><<<part_grid, kMlaThreads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16 *>(q),
            reinterpret_cast<const uint8_t *>(swa_kv_cache),
            reinterpret_cast<const int32_t *>(swa_indices),
            reinterpret_cast<const int32_t *>(swa_lens),
            reinterpret_cast<const uint8_t *>(cmp_kv_cache),
            reinterpret_cast<const int32_t *>(cmp_indices),
            reinterpret_cast<const int32_t *>(cmp_dense_lens),
            reinterpret_cast<const int32_t *>(cmp_block_tbl),
            reinterpret_cast<const int32_t *>(token_to_req),
            nullptr,
            reinterpret_cast<float *>(partial_m),
            reinterpret_cast<float *>(partial_l),
            reinterpret_cast<float *>(partial_o),
            nullptr,
            num_tokens, local_heads, num_splits,
            swa_stride, swa_page_tokens, swa_page_stride,
            cmp_stride, cmp_bt_stride, cmp_page_tokens, cmp_page_stride,
            cmp_indices_are_global, bmm1_scale,
            nullptr, 0, 0, freqs);
    }
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return (int)err;

    if (fuse_inv_rope) {
        const uint32_t merge_head_blocks =
            static_cast<uint32_t>((local_heads + kMergeHeadsPerCta - 1) / kMergeHeadsPerCta);
        dim3 merge_grid(static_cast<uint32_t>(num_tokens), merge_head_blocks);
        sparse_mla_merge_kernel<true><<<merge_grid, kMergeHeadsPerCta * 128, 0, stream>>>(
            reinterpret_cast<const float *>(partial_m),
            reinterpret_cast<const float *>(partial_l),
            reinterpret_cast<const float *>(partial_o),
            reinterpret_cast<const float *>(attn_sink),
            reinterpret_cast<__nv_bfloat16 *>(out_o),
            num_tokens, local_heads, num_splits,
            positions, heads_per_group, group_major, freqs);
    } else {
        dim3 merge_grid(static_cast<uint32_t>(num_tokens), static_cast<uint32_t>(local_heads));
        sparse_mla_merge_kernel<false><<<merge_grid, 128, 0, stream>>>(
            reinterpret_cast<const float *>(partial_m),
            reinterpret_cast<const float *>(partial_l),
            reinterpret_cast<const float *>(partial_o),
            reinterpret_cast<const float *>(attn_sink),
            reinterpret_cast<__nv_bfloat16 *>(out_o),
            num_tokens, local_heads, num_splits,
            nullptr, 0, 0, freqs);
    }
    return (int)cudaGetLastError();
}

int dsv4_attn_sparse_mla_forward(
    uint64_t q,
    uint64_t swa_kv_cache,
    uint64_t swa_indices,
    uint64_t swa_lens,
    uint64_t cmp_kv_cache,
    uint64_t cmp_indices,
    uint64_t cmp_block_tbl,
    uint64_t token_to_req,
    uint64_t attn_sink,
    uint64_t partial_m,
    uint64_t partial_l,
    uint64_t partial_o,
    uint64_t out_o,
    int32_t num_tokens,
    int32_t local_heads,
    int32_t num_splits,
    int32_t swa_stride,
    int32_t swa_page_tokens,
    int64_t swa_page_stride,
    int32_t cmp_stride,
    int32_t cmp_bt_stride,
    int32_t cmp_page_tokens,
    int64_t cmp_page_stride,
    int32_t cmp_indices_are_global,
    float bmm1_scale,
    uint64_t stream_raw) {
    return launch_sparse_mla_impl(
        q, swa_kv_cache, swa_indices, swa_lens,
        cmp_kv_cache, cmp_indices, 0ULL, cmp_block_tbl, token_to_req,
        attn_sink, partial_m, partial_l, partial_o, out_o,
        num_tokens, local_heads, num_splits,
        swa_stride, swa_page_tokens, swa_page_stride,
        cmp_stride, cmp_bt_stride, cmp_page_tokens, cmp_page_stride,
        cmp_indices_are_global, bmm1_scale,
        false, 0ULL, 0, 0, nullptr, 6, num_tokens <= 32, stream_raw);
}

int dsv4_attn_sparse_mla_forward_with_inv_rope(
    uint64_t q,
    uint64_t swa_kv_cache,
    uint64_t swa_indices,
    uint64_t swa_lens,
    uint64_t cmp_kv_cache,
    uint64_t cmp_indices,
    uint64_t cmp_block_tbl,
    uint64_t token_to_req,
    uint64_t attn_sink,
    uint64_t partial_m,
    uint64_t partial_l,
    uint64_t partial_o,
    uint64_t out_o_rot,
    uint64_t positions,
    int32_t num_tokens,
    int32_t local_heads,
    int32_t heads_per_group,
    int32_t group_major,
    int32_t num_splits,
    int32_t swa_stride,
    int32_t swa_page_tokens,
    int64_t swa_page_stride,
    int32_t cmp_stride,
    int32_t cmp_bt_stride,
    int32_t cmp_page_tokens,
    int64_t cmp_page_stride,
    int32_t cmp_indices_are_global,
    float bmm1_scale,
    const double *inv_freq_32,
    uint64_t stream_raw) {
    return launch_sparse_mla_impl(
        q, swa_kv_cache, swa_indices, swa_lens,
        cmp_kv_cache, cmp_indices, 0ULL, cmp_block_tbl, token_to_req,
        attn_sink, partial_m, partial_l, partial_o, out_o_rot,
        num_tokens, local_heads, num_splits,
        swa_stride, swa_page_tokens, swa_page_stride,
        cmp_stride, cmp_bt_stride, cmp_page_tokens, cmp_page_stride,
        cmp_indices_are_global, bmm1_scale,
        true, positions, heads_per_group, group_major, inv_freq_32, 6, num_tokens <= 32, stream_raw);
}

// Test/benchmark-only A/B variant entrypoint allowing paired cold-L2 comparison of legacy
// (`multi_split_32h_min_tokens=16, prefetch_kv=0`) vs tuned (`8, 1`) in one binary.
int dsv4_attn_sparse_mla_bench_variant_with_inv_rope(
    uint64_t q,
    uint64_t swa_kv_cache,
    uint64_t swa_indices,
    uint64_t swa_lens,
    uint64_t cmp_kv_cache,
    uint64_t cmp_indices,
    uint64_t cmp_block_tbl,
    uint64_t token_to_req,
    uint64_t attn_sink,
    uint64_t partial_m,
    uint64_t partial_l,
    uint64_t partial_o,
    uint64_t out_o_rot,
    uint64_t positions,
    int32_t num_tokens,
    int32_t local_heads,
    int32_t heads_per_group,
    int32_t group_major,
    int32_t num_splits,
    int32_t swa_stride,
    int32_t swa_page_tokens,
    int64_t swa_page_stride,
    int32_t cmp_stride,
    int32_t cmp_bt_stride,
    int32_t cmp_page_tokens,
    int64_t cmp_page_stride,
    int32_t cmp_indices_are_global,
    float bmm1_scale,
    const double *inv_freq_32,
    int32_t multi_split_32h_min_tokens,
    int32_t prefetch_kv,
    uint64_t stream_raw) {
    return launch_sparse_mla_impl(
        q, swa_kv_cache, swa_indices, swa_lens,
        cmp_kv_cache, cmp_indices, 0ULL, cmp_block_tbl, token_to_req,
        attn_sink, partial_m, partial_l, partial_o, out_o_rot,
        num_tokens, local_heads, num_splits,
        swa_stride, swa_page_tokens, swa_page_stride,
        cmp_stride, cmp_bt_stride, cmp_page_tokens, cmp_page_stride,
        cmp_indices_are_global, bmm1_scale,
        true, positions, heads_per_group, group_major, inv_freq_32,
        multi_split_32h_min_tokens, prefetch_kv != 0, stream_raw);
}


int dsv4_attn_sparse_mla_forward_dense_cmp(
    uint64_t q,
    uint64_t swa_kv_cache,
    uint64_t swa_indices,
    uint64_t swa_lens,
    uint64_t cmp_kv_cache,
    uint64_t cmp_dense_lens,
    uint64_t cmp_block_tbl,
    uint64_t token_to_req,
    uint64_t attn_sink,
    uint64_t partial_m,
    uint64_t partial_l,
    uint64_t partial_o,
    uint64_t out_o,
    int32_t num_tokens,
    int32_t local_heads,
    int32_t num_splits,
    int32_t swa_stride,
    int32_t swa_page_tokens,
    int64_t swa_page_stride,
    int32_t cmp_stride,
    int32_t cmp_bt_stride,
    int32_t cmp_page_tokens,
    int64_t cmp_page_stride,
    int32_t cmp_indices_are_global,
    float bmm1_scale,
    uint64_t stream_raw) {
    return launch_sparse_mla_impl(
        q, swa_kv_cache, swa_indices, swa_lens,
        cmp_kv_cache, 0ULL, cmp_dense_lens, cmp_block_tbl, token_to_req,
        attn_sink, partial_m, partial_l, partial_o, out_o,
        num_tokens, local_heads, num_splits,
        swa_stride, swa_page_tokens, swa_page_stride,
        cmp_stride, cmp_bt_stride, cmp_page_tokens, cmp_page_stride,
        cmp_indices_are_global, bmm1_scale,
        false, 0ULL, 0, 0, nullptr, 6, num_tokens <= 32, stream_raw);
}

int dsv4_attn_sparse_mla_forward_dense_cmp_with_inv_rope(
    uint64_t q,
    uint64_t swa_kv_cache,
    uint64_t swa_indices,
    uint64_t swa_lens,
    uint64_t cmp_kv_cache,
    uint64_t cmp_dense_lens,
    uint64_t cmp_block_tbl,
    uint64_t token_to_req,
    uint64_t attn_sink,
    uint64_t partial_m,
    uint64_t partial_l,
    uint64_t partial_o,
    uint64_t out_o_rot,
    uint64_t positions,
    int32_t num_tokens,
    int32_t local_heads,
    int32_t heads_per_group,
    int32_t group_major,
    int32_t num_splits,
    int32_t swa_stride,
    int32_t swa_page_tokens,
    int64_t swa_page_stride,
    int32_t cmp_stride,
    int32_t cmp_bt_stride,
    int32_t cmp_page_tokens,
    int64_t cmp_page_stride,
    int32_t cmp_indices_are_global,
    float bmm1_scale,
    const double *inv_freq_32,
    uint64_t stream_raw) {
    return launch_sparse_mla_impl(
        q, swa_kv_cache, swa_indices, swa_lens,
        cmp_kv_cache, 0ULL, cmp_dense_lens, cmp_block_tbl, token_to_req,
        attn_sink, partial_m, partial_l, partial_o, out_o_rot,
        num_tokens, local_heads, num_splits,
        swa_stride, swa_page_tokens, swa_page_stride,
        cmp_stride, cmp_bt_stride, cmp_page_tokens, cmp_page_stride,
        cmp_indices_are_global, bmm1_scale,
        true, positions, heads_per_group, group_major, inv_freq_32, 6, num_tokens <= 32, stream_raw);
}

} // extern "C" 
