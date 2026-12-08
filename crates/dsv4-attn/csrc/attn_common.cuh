// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 Uncharted Intelligence
#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// Shared SM121 DeepSeek V4 Flash attention/KV/indexer geometry & FP8/UE8M0/RoPE helpers.
// NOTE: Indexer K-cache is strictly FP8 E4M3 + FP32 scale (132 B/row); MXFP4 is
// SM10x-only and forbidden on SM121.

namespace dsv4_attn {

constexpr int kHeadDim = 512;
constexpr int kNopeDim = 448;
constexpr int kRopeDim = 64;
constexpr int kHalfRope = 32;

// SM121 SWA & compressed KV record: 512 FP8 E4M3 + 16 UE8M0 scales (1 per 32 dims).
constexpr int kKvGroupSize = 32;
constexpr int kKvNumGroups = 16;
constexpr int kKvBytesPerTok = 528;
constexpr int kKvPageTokens = 64;
constexpr int kKvPageDataBytes = kKvPageTokens * kHeadDim;       // 32768
constexpr int kKvPageScaleBytes = kKvPageTokens * kKvNumGroups;  // 1024
constexpr int kKvDefaultPageStride = kKvPageTokens * kKvBytesPerTok; // 33792

// FP8 Sparse Indexer K-cache record: 128 FP8 E4M3 + 4 FP32 scale = 132 B/row.
constexpr int kIdxHeadDim = 128;
constexpr int kIdxNopeDim = 64;
constexpr int kIdxRopeDim = 64;
constexpr int kIdxBytesPerRow = 132;
constexpr int kIdxPageTokens = 64;
constexpr int kIdxPageDataBytes = kIdxPageTokens * kIdxHeadDim;      // 8192
constexpr int kIdxDefaultPageStride = kIdxPageTokens * kIdxBytesPerRow; // 8448

constexpr float kFp8E4m3Max = 448.0f;

struct RopeFreqs {
    double inv_freq[kHalfRope];
};

// Exact double-precision phase reduction keeps RoPE accurate up to 1M tokens.
__device__ __forceinline__ void rope_cos_sin(
    int64_t pos, int pair_idx, const RopeFreqs &freqs, float &c_out, float &s_out) {
    double angle = static_cast<double>(pos) * freqs.inv_freq[pair_idx];
    double s_d, c_d;
    sincos(angle, &s_d, &c_d);
    c_out = static_cast<float>(c_d);
    s_out = static_cast<float>(s_d);
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    }
    return v;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, d);
    }
    return v;
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
    v = fminf(fmaxf(v, -kFp8E4m3Max), kFp8E4m3Max);
    __nv_fp8_storage_t raw = __nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    return static_cast<uint8_t>(raw);
}

__device__ __forceinline__ float fp8_e4m3_to_f32(uint8_t raw) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(raw), __NV_E4M3);
    return __half2float(__half(hr));
}

// Compute power-of-two UE8M0 scale byte in [1, 254] (exponent in [-126, 127])
// so `ue8m0_to_f32` is exact via a single bit shift with zero subnormal/NaN edge cases.
__device__ __forceinline__ void quant_group_ue8m0(
    float amax, uint8_t &ue8m0_out, float &inv_scale_out) {
    if (amax <= 0.0f || isnan(amax)) {
        ue8m0_out = 1; // 2^-126; 0 * 2^126 = 0 -> exact 0.0 on dequant
        inv_scale_out = ldexpf(1.0f, 126);
        return;
    }
    float raw_scale = amax * (1.0f / kFp8E4m3Max);
    int exp_i = static_cast<int>(ceilf(log2f(raw_scale)));
    if (exp_i < -126) exp_i = -126;
    if (exp_i > 127) exp_i = 127;
    ue8m0_out = static_cast<uint8_t>(exp_i + 127);
    inv_scale_out = ldexpf(1.0f, -exp_i);
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t ue8m0) {
    if (ue8m0 == 0) return ldexpf(1.0f, -127);
    if (ue8m0 == 255) return NAN;
    uint32_t bits = static_cast<uint32_t>(ue8m0) << 23;
    return __uint_as_float(bits);
}

// Write one 512-dim FP32 vector into the 528 B/tok segregated paged KV cache
// (`page_tokens` rows of 512 FP8 data bytes followed by `page_tokens` rows of 16 UE8M0 bytes).
// Must be called by a 512-thread block (16 warps, 1 warp per 32-dim group).
__device__ __forceinline__ void store_528b_kv_row_block512(
    float val_f32,
    uint8_t *kv_cache,
    int64_t slot_id,
    int page_tokens,
    int64_t page_stride_bytes) {
    const int d = threadIdx.x;
    const int group = d >> 5;
    const int lane = d & 31;

    float v_bf16_rt = __bfloat162float(__float2bfloat16(val_f32));
    float amax = warp_reduce_max(fabsf(v_bf16_rt));
    uint8_t ue8m0 = 1;
    float inv_scale = 1.0f;
    quant_group_ue8m0(amax, ue8m0, inv_scale);
    uint8_t q = f32_to_fp8_e4m3(v_bf16_rt * inv_scale);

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
    uint8_t *page_base = kv_cache + page * page_stride_bytes;
    uint8_t *data_row = page_base + row * kHeadDim;
    uint8_t *scale_row = page_base + static_cast<int64_t>(page_tokens) * kHeadDim + row * kKvNumGroups;

    data_row[d] = q;
    if (lane == 0) {
        scale_row[group] = ue8m0;
    }
}

} // namespace dsv4_attn
